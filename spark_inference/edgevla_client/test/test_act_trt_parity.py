import json
import os
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch

from edgevla_client.test.test_act_export_wrapper import (
    MAIN_KEY,
    STATE_KEY,
    WRIST_KEY,
    prepare_batch,
    runtime,
    sample_paths,
)


OUT = Path("runs/task4/trt_fp16_r1")
PLAN = OUT / "act_task0_fp16_tf32off.plan"

# AutoCast 使用了 --keep_io_types，所以 engine 的外部缓冲区仍用 FP32。
SHAPES = {
    "image_main": (1, 3, 256, 256),
    "image_wrist": (1, 3, 256, 256),
    "state": (1, 8),
    "actions": (1, 100, 7),
}


@torch.no_grad()
def test_trt_raw_actions(runtime, sample_paths):
    assert os.environ.get("NVIDIA_TF32_OVERRIDE") == "0", (
        "请用 NVIDIA_TF32_OVERRIDE=0 启动，与 Task 4 的 PyTorch 参考路径一致"
    )
    count = int(os.environ.get("ACT_SAMPLE_COUNT", "1"))
    assert count in (1, 20)
    assert len(sample_paths) == 20

    policy, wrapper, device = runtime
    torch.cuda.set_device(torch.device(device).index or 0)

    # 每次测试只加载一次 engine，20 帧共用同一个 execution context。
    logger = trt.Logger(trt.Logger.WARNING)
    trt_runtime = trt.Runtime(logger)
    engine = trt_runtime.deserialize_cuda_engine(PLAN.read_bytes())
    assert engine is not None, f"无法加载 {PLAN}"

    names = {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)}
    assert names == set(SHAPES), names

    for name, shape in SHAPES.items():
        expected_mode = (
            trt.TensorIOMode.OUTPUT if name == "actions" else trt.TensorIOMode.INPUT
        )
        assert engine.get_tensor_mode(name) == expected_mode, name
        assert tuple(engine.get_tensor_shape(name)) == shape, name
        assert engine.get_tensor_dtype(name) == trt.float32, name
        assert engine.get_tensor_format(name) == trt.TensorFormat.LINEAR, name

    context = engine.create_execution_context()
    assert context is not None

    stream = torch.cuda.current_stream(device)
    output = torch.empty(SHAPES["actions"], device=device, dtype=torch.float32)
    assert context.set_tensor_address("actions", output.data_ptr())

    # 首轮用 1e-4 作参照，便于与 FP32 ONNX 报告比较。
    # 这个值不代表项目已经确定了 FP16 的业务验收阈值。
    atol = 1e-4
    rtol = 1e-4
    rows = []

    for path in sample_paths[:count]:
        batch = prepare_batch(policy, device, path)
        inputs = {
            "image_main": batch[MAIN_KEY].contiguous(),
            "image_wrist": batch[WRIST_KEY].contiguous(),
            "state": batch[STATE_KEY].contiguous(),
        }

        # 同一份预处理输入，先算 PyTorch FP32 参考动作。
        ref_tensor = wrapper(**inputs)
        assert tuple(ref_tensor.shape) == SHAPES["actions"]
        assert ref_tensor.dtype == torch.float32
        reference = ref_tensor.cpu().numpy()

        # 按名称绑定设备地址，避免两张形状相同的相机图像接反。
        for name, tensor in inputs.items():
            assert tensor.device == output.device, name
            assert tensor.dtype == torch.float32, name
            assert tuple(tensor.shape) == SHAPES[name], name
            assert context.set_tensor_address(name, tensor.data_ptr()), name

        assert context.execute_async_v3(stream.cuda_stream), path.name
        # 同一 CUDA stream 上取回本帧结果，然后才复用 output 缓冲区。
        actual = output.cpu().numpy()

        assert np.isfinite(reference).all(), f"{path.name}: PyTorch 有 NaN/Inf"
        assert np.isfinite(actual).all(), f"{path.name}: TensorRT 有 NaN/Inf"

        delta = actual.astype(np.float64) - reference.astype(np.float64)
        abs_error = np.abs(delta)
        worst = np.unravel_index(abs_error.argmax(), abs_error.shape)
        close = np.isclose(actual, reference, atol=atol, rtol=rtol)

        row = {
            "sample": path.name,
            "max_abs": float(abs_error.max()),
            "mean_abs": float(abs_error.mean()),
            "relative_l2": float(
                np.linalg.norm(delta) / max(np.linalg.norm(reference), 1e-12)
            ),
            "outside_fp32_tolerance": int(np.count_nonzero(~close)),
            "worst_step": int(worst[1]),
            "worst_action_dim": int(worst[2]),
            "torch_at_worst": float(reference[worst]),
            "trt_at_worst": float(actual[worst]),
        }
        rows.append(row)
        print(
            f"{path.name}  max_abs={row['max_abs']:.8g}  "
            f"mean_abs={row['mean_abs']:.8g}  relative_l2={row['relative_l2']:.8g}  "
            f"outside_fp32_tol={row['outside_fp32_tolerance']}/700"
        )

    worst_row = max(rows, key=lambda row: row["max_abs"])
    report = {
        "engine": PLAN.name,
        "tensorrt": trt.__version__,
        "NVIDIA_TF32_OVERRIDE": "0",
        "frames": len(rows),
        "comparison_atol": atol,
        "comparison_rtol": rtol,
        "total_components": 700 * len(rows),
        "total_outside_fp32_tolerance": sum(r["outside_fp32_tolerance"] for r in rows),
        "worst_sample": worst_row["sample"],
        "worst_max_abs": worst_row["max_abs"],
        "samples": rows,
    }
    report_path = OUT / f"trt_vs_torch_{count}frames.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n最坏帧详情：{worst_row}")
    print(f"报告：{report_path}")