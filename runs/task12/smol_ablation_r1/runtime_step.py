"""Static B=1 TensorRT denoising step. One worker, one stream, one cache per observation."""
from pathlib import Path
import torch
import tensorrt as trt
from export_step import flatten, project_prefix


class Runner:
    def __init__(self, flow, mode):
        self.flow = flow
        self.mode = mode
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path('../'+mode+'.plan').read_bytes())
        if self.engine is None:
            raise RuntimeError('Could not load engine')
        self.context = self.engine.create_execution_context()
        self.names = {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}
        self.reset()

    def reset(self):
        self.source = None
        self.prefix = None

    def bind(self, name, tensor):
        types = {torch.float32:trt.float32, torch.bfloat16:trt.bfloat16, torch.bool:trt.bool}
        if tuple(self.engine.get_tensor_shape(name)) != tuple(tensor.shape):
            raise ValueError((name, tensor.shape, self.engine.get_tensor_shape(name)))
        if self.engine.get_tensor_dtype(name) != types[tensor.dtype] or not tensor.is_cuda:
            raise ValueError((name, tensor.dtype, tensor.device))
        if not self.context.set_tensor_address(name, tensor.data_ptr()):
            raise RuntimeError(name)

    def __call__(self, prefix_pad_masks, past_key_values, x_t, timestep):
        if self.source is not past_key_values:
            values = flatten(past_key_values)
            if self.mode == 'projected':
                values = project_prefix(self.flow, values)
            self.prefix = [x.contiguous() for x in values]
            expected = {'mask','x','t','velocity'} | {f'kv{i}' for i in range(len(values))}
            if self.names != expected:
                raise ValueError(self.names ^ expected)
            for i, value in enumerate(self.prefix):
                self.bind(f'kv{i}', value)
            self.bind('mask', prefix_pad_masks)
            self.source = past_key_values
        x, t = x_t.contiguous(), timestep.contiguous()
        velocity = torch.empty_like(x)
        self.bind('x', x)
        self.bind('t', t)
        self.bind('velocity', velocity)
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT enqueue failed')
        return velocity
