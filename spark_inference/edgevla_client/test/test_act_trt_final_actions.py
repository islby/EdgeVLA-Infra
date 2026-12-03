import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from edgevla_client.benchmarking.sample_store import ObservationSampleStore
from edgevla_client.benchmarking.trt_forward import ACTTensorRTForward
from edgevla_client.test.test_act_export_wrapper import runtime, sample_paths
from edgevla_client.transport.protocol_codec import ProtocolCodec


@torch.no_grad()
def test_final_actions_20frames(runtime, sample_paths):
    assert os.environ.get("NVIDIA_TF32_OVERRIDE") == "0"

    policy, _, device = runtime
    device = torch.device(device)
    debug = Path("runs/task4/trt_fp16_debug")
    plan = debug / "act_task0_fp16_softmax_only.plan"
    runner = ACTTensorRTForward(plan, device)

    rows = []
    errors = []

    for path in sample_paths:
        _, obs = ObservationSampleStore.load(path)

        # 两条路径各自执行完整策略调用，各自得到后处理后的 CPU 动作。
        def predict():
            inputs = ProtocolCodec.prepare_for_model(obs, device=device)
            return policy.predict_action_chunk(inputs)

        reference = predict()
        with patch.object(policy.model, "predict_action_chunk", runner.predict_action_chunk):
            actual = predict()

        for name, actions in (("torch", reference), ("trt", actual)):
            assert isinstance(actions, np.ndarray), (path.name, name)
            assert actions.shape == (100, 7), (path.name, name, actions.shape)
            assert actions.dtype == np.float32, (path.name, name, actions.dtype)
            assert np.isfinite(actions).all(), (path.name, name, "NaN/Inf")

        ref64 = reference.astype(np.float64)
        delta = actual.astype(np.float64) - ref64
        abs_error = np.abs(delta)
        step, dim = map(int, np.unravel_index(abs_error.argmax(), abs_error.shape))
        ref_norm = np.linalg.norm(ref64)
        row = {
            "sample": path.name,
            "mean_abs": float(abs_error.mean()),
            "max_abs": float(abs_error[step, dim]),
            "relative_l2": float(np.linalg.norm(delta) / ref_norm) if ref_norm else None,
            "worst_step": step,
            "worst_dim": dim,
            "torch_at_worst": float(reference[step, dim]),
            "trt_at_worst": float(actual[step, dim]),
        }
        rows.append(row)
        errors.append(abs_error)
        print(f"{path.name}  mean_abs={row['mean_abs']:.7f}  "
              f"max_abs={row['max_abs']:.7f}  worst=({step}, {dim})")

    # [20 帧, 100 步, 7 维]；沿帧和步聚合，保留各动作维度的结果。
    all_errors = np.stack(errors)
    assert all_errors.shape == (20, 100, 7)
    worst = max(rows, key=lambda row: row["max_abs"])

    summary = {
        "frames": len(rows),
        "action_components": int(all_errors.size),
        "overall_mean_abs": float(all_errors.mean()),
        "overall_p99_abs": float(np.percentile(all_errors, 99)),
        "overall_max_abs": worst["max_abs"],
        "worst_sample": worst["sample"],
        "worst_step": worst["worst_step"],
        "worst_dim": worst["worst_dim"],
        "torch_at_worst": worst["torch_at_worst"],
        "trt_at_worst": worst["trt_at_worst"],
        "mean_abs_by_dim": all_errors.mean(axis=(0, 1)).tolist(),
        "max_abs_by_dim": all_errors.max(axis=(0, 1)).tolist(),
    }
    report = {
        "engine": plan.name,
        "reference": "PyTorch FP32",
        "NVIDIA_TF32_OVERRIDE": "0",
        "boundary": "CPU actions after official postprocessor",
        "summary": summary,
        "samples": rows,
    }
    out = debug / "final_actions_softmax_only_vs_torch_20frames.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== 20 帧最终动作 ===")
    print(json.dumps(summary, indent=2))
    print("报告：", out)