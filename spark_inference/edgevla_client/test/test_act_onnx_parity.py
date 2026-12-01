from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from edgevla_client.test.test_act_export_wrapper import (
    MAIN_KEY,
    STATE_KEY,
    WRIST_KEY,
    prepare_batch,
    runtime,
    sample_paths,
)


def test_act_onnx_single_frame(runtime, sample_paths):
    policy, wrapper, device = runtime
    sample = sample_paths[0]
    assert sample.name == "frame_000000.npz"

    #一帧只做一次预处理。两条推理路径共用这一份输入。
    batch = prepare_batch(policy, device, sample)
    inputs = {
        "image_main": batch[MAIN_KEY],
        "image_wrist": batch[WRIST_KEY],
        "state": batch[STATE_KEY],
    }

    out_dir = Path("runs/task4/onnx_r1")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "act_task0.onnx"

    # 保存当前 PyTorch wrapper 对这三个输入的参考答案，再导出固定形状的图。
    with torch.no_grad():
        reference = wrapper(**inputs).detach().cpu().numpy()
        torch.onnx.export(
            wrapper,
            (inputs["image_main"], inputs["image_wrist"], inputs["state"]),
            str(model_path),
            input_names=["image_main", "image_wrist", "state"],
            output_names=["actions"],
            opset_version=18,
            dynamo=True,
            report=True,
            artifacts_dir=str(out_dir),
        )

    onnx.checker.check_model(str(model_path))

    # 查看 ORT 实际读取到的接口。
    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    expected_inputs = {
        "image_main": [1, 3, 256, 256],
        "image_wrist": [1, 3, 256, 256],
        "state": [1, 8],
    }
    assert {item.name: item.shape for item in session.get_inputs()} == expected_inputs
    assert all(item.type == "tensor(float)" for item in session.get_inputs())

    outputs = session.get_outputs()
    assert len(outputs) == 1
    assert outputs[0].name == "actions"
    assert outputs[0].shape == [1, 100, 7]
    assert outputs[0].type == "tensor(float)"

    #按名字绑定相机。两路图像形状相同，仅检查 shape 无法发现接反。
    feed = {
        name: tensor.detach().cpu().contiguous().numpy()
        for name, tensor in inputs.items()
    }
    actual = session.run(["actions"], feed)[0]

    #在官方 postprocessor 之前比较原始动作。
    assert reference.shape == actual.shape == (1, 100, 7)
    assert reference.dtype == actual.dtype == np.float32
    assert np.isfinite(reference).all()
    assert np.isfinite(actual).all()

    delta = actual.astype(np.float64) - reference.astype(np.float64)
    abs_error = np.abs(delta)
    relative_l2 = np.linalg.norm(delta) / max(np.linalg.norm(reference), 1e-12)
    worst = np.unravel_index(abs_error.argmax(), abs_error.shape)

    print(f"\nsample={sample.name}  provider={session.get_providers()}")
    print(f"max_abs={abs_error.max():.8g}  mean_abs={abs_error.mean():.8g}")
    print(f"relative_l2={relative_l2:.8g}")
    print(f"worst_index={worst}  torch={reference[worst]:.8g}  ort={actual[worst]:.8g}")

    # FP32 数值检查的暂定容差
    np.testing.assert_allclose(actual, reference, atol=1e-4, rtol=1e-4)

@torch.no_grad()
def test_act_onnx_all_20_frames(runtime, sample_paths):
    import json
    import os

    assert os.environ.get("NVIDIA_TF32_OVERRIDE") == "0", (
        "请使用 NVIDIA_TF32_OVERRIDE=0 运行，与已通过的单帧测试保持一致"
    )

    policy, wrapper, device = runtime
    assert len(sample_paths) == 20

    model_path = Path("runs/task4/onnx_r1/act_task0.onnx")
    assert model_path.is_file(), f"找不到单帧测试导出的模型：{model_path}"

    # 20 帧共用同一份 ONNX 和同一个 session。
    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    atol = 1e-4
    rtol = 1e-4
    rows = []

    for path in sample_paths:
        # 每帧只预处理一次，两边使用相同的输入数值。
        batch = prepare_batch(policy, device, path)
        inputs = {
            "image_main": batch[MAIN_KEY],
            "image_wrist": batch[WRIST_KEY],
            "state": batch[STATE_KEY],
        }

        reference = wrapper(**inputs).detach().cpu().numpy()
        feed = {
            name: tensor.detach().cpu().contiguous().numpy()
            for name, tensor in inputs.items()
        }
        actual = session.run(["actions"], feed)[0]

        assert reference.shape == actual.shape == (1, 100, 7), path.name
        assert reference.dtype == actual.dtype == np.float32, path.name
        assert np.isfinite(reference).all(), f"{path.name}: PyTorch 出现 NaN/Inf"
        assert np.isfinite(actual).all(), f"{path.name}: ONNX 出现 NaN/Inf"

        delta = actual.astype(np.float64) - reference.astype(np.float64)
        abs_error = np.abs(delta)
        # reference 放第二个参数，与单帧 assert_allclose 的容差方向一致。
        close = np.isclose(actual, reference, atol=atol, rtol=rtol)
        row = {
            "sample": path.name,
            "max_abs": float(abs_error.max()),
            "mean_abs": float(abs_error.mean()),
            "relative_l2": float(
                np.linalg.norm(delta) / max(np.linalg.norm(reference), 1e-12)
            ),
            "mismatched": int(np.count_nonzero(~close)),
        }
        rows.append(row)
        print(
            f"{path.name}  max_abs={row['max_abs']:.8g}  "
            f"mean_abs={row['mean_abs']:.8g}  mismatched={row['mismatched']}/700"
        )

    # 先汇总，再断言。即使某一帧超出容差，也能看到全部 20 帧的数值结果。
    worst = max(rows, key=lambda row: row["max_abs"])
    failed = [row["sample"] for row in rows if row["mismatched"]]
    report = {
        "model": model_path.name,
        "providers": session.get_providers(),
        "NVIDIA_TF32_OVERRIDE": "0",
        "atol": atol,
        "rtol": rtol,
        "frames": len(rows),
        "passed_frames": len(rows) - len(failed),
        "failed_frames": failed,
        "worst_sample_by_max_abs": worst["sample"],
        "worst_max_abs": worst["max_abs"],
        "samples": rows,
    }
    report_path = model_path.parent / "parity_20frames.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n通过 {report['passed_frames']}/{len(rows)} 帧，"
        f"最大绝对误差 {worst['max_abs']:.8g}，样本 {worst['sample']}"
    )
    print(f"报告：{report_path}")
    assert not failed, f"以下样本超出容差：{failed}"