from pathlib import Path

import tensorrt as trt
import torch


class ACTTensorRTForward:
    """固定 batch=1 的串行 benchmark。返回的动作缓冲区在下次调用时复用。"""

    INPUT_KEYS = {
        "image_main": "observation.images.image",
        "image_wrist": "observation.images.image2",
        "state": "observation.state",
    }
    SHAPES = {
        "image_main": (1, 3, 256, 256),
        "image_wrist": (1, 3, 256, 256),
        "state": (1, 8),
        "actions": (1, 100, 7),
        "softmax_5": (8, 100, 130),
    }

    def __init__(self, plan_path, device):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError(f"TensorRT 需要 CUDA 设备，实际为 {device}")
        index = torch.cuda.current_device() if device.index is None else device.index
        self.device = torch.device("cuda", index)

        with torch.cuda.device(self.device):
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(
                Path(plan_path).read_bytes()
            )
            if self.engine is None:
                raise RuntimeError(f"无法加载 engine: {plan_path}")

            names = {
                self.engine.get_tensor_name(i)
                for i in range(self.engine.num_io_tensors)
            }
            if names != set(self.SHAPES):
                raise ValueError(f"engine 接口与双输出候选不符: {sorted(names)}")

            for name, shape in self.SHAPES.items():
                mode = (trt.TensorIOMode.INPUT if name in self.INPUT_KEYS
                        else trt.TensorIOMode.OUTPUT)
                dtype = trt.float16 if name == "softmax_5" else trt.float32
                if (self.engine.get_tensor_mode(name) != mode
                        or self.engine.get_tensor_dtype(name) != dtype
                        or tuple(self.engine.get_tensor_shape(name)) != shape
                        or self.engine.get_tensor_format(name) != trt.TensorFormat.LINEAR):
                    raise ValueError(f"engine 张量契约不符: {name}")

            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("无法创建 execution context，请核对 TF32 环境设置")

            self.actions = torch.empty(
                self.SHAPES["actions"], device=self.device, dtype=torch.float32
            )
            self.softmax = torch.empty(
                self.SHAPES["softmax_5"], device=self.device, dtype=torch.float16
            )
            for name, tensor in (("actions", self.actions), ("softmax_5", self.softmax)):
                if not self.context.set_tensor_address(name, tensor.data_ptr()):
                    raise RuntimeError(f"绑定输出失败: {name}")

    def predict_action_chunk(self, batch):
        # 局部引用保留到 enqueue 完成。输入准备与 TRT 使用同一 PyTorch stream。
        inputs = {}
        for name, key in self.INPUT_KEYS.items():
            tensor = batch[key]
            if (tensor.device != self.device or tensor.dtype != torch.float32
                    or tuple(tensor.shape) != self.SHAPES[name]):
                raise ValueError(f"输入 {key} 不符合 engine 契约")
            inputs[name] = tensor.contiguous()
            if not self.context.set_tensor_address(name, inputs[name].data_ptr()):
                raise RuntimeError(f"绑定输入失败: {name}")

        stream = torch.cuda.current_stream(self.device)
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT enqueue 失败")
        return self.actions