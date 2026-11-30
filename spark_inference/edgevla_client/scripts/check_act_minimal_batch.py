import argparse
import json
from pathlib import Path

import torch

from edgevla_client.benchmarking.sample_store import ObservationSampleStore
from edgevla_client.policies.act_policy import ACTPolicyWrapper
from edgevla_client.scripts.benchmark_policy import resolve_checkpoint
from edgevla_client.transport.protocol_codec import ProtocolCodec
from edgevla_runtime import load_runtime_config

"""
python -m edgevla_client.scripts.check_act_minimal_batch   --config ./edgevla_client/config/runtime.yaml   --samples "$TASK2/samples20_r1"   --manifest "$TASK2/benchmark_r1/manifest.json"
"""
ACT_INPUT_KEYS = (
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
)


def predict_raw(model, batch):
    # 每次传入独立字典和张量，避免一次调用原地修改下一次的输入。
    inputs = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }
    return model.predict_action_chunk(inputs).detach().clone()


def check_sample(policy, path, device, atol, rtol):
    _, obs = ObservationSampleStore.load(path)

    # 与线上 wrapper 对齐：codec → 官方 preprocessor → 张量移至模型设备。
    # 对每帧只运行一次 preprocessor，两个分支都取这一次的结果。
    codec_inputs = ProtocolCodec.prepare_for_model(obs, device=device)
    processed = policy.preprocessor(codec_inputs)
    full_batch = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in processed.items()
    }
    minimal_batch = {key: full_batch[key] for key in ACT_INPUT_KEYS}

    model = policy.model
    actions_ref = predict_raw(model, full_batch)
    actions_repeat = predict_raw(model, full_batch)
    actions_min = predict_raw(model, minimal_batch)

    expected_shape = (1, model.config.chunk_size, 7)
    for label, actions in (
        ("full", actions_ref),
        ("full_repeat", actions_repeat),
        ("minimal", actions_min),
    ):
        if tuple(actions.shape) != expected_shape:
            raise ValueError(
                f"{path.name}: {label} shape={tuple(actions.shape)}, "
                f"expected={expected_shape}"
            )
        if not torch.isfinite(actions).all().item():
            raise ValueError(f"{path.name}: {label} contains NaN or Inf")

    # 先确认参考路径可重复，再比较完整 batch 与最小 batch。
    try:
        torch.testing.assert_close(actions_repeat, actions_ref, atol=atol, rtol=rtol)
    except AssertionError as exc:
        raise AssertionError(f"{path.name}: full → full 重复性检查失败\n{exc}") from exc

    diff = (actions_min - actions_ref).abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    print(
        f"{path.name}  obs_id={obs.observation_id}  "
        f"shape={tuple(actions_min.shape)}  "
        f"max_abs={max_abs:.9g}  mean_abs={mean_abs:.9g}"
    )

    try:
        torch.testing.assert_close(actions_min, actions_ref, atol=atol, rtol=rtol)
    except AssertionError as exc:
        raise AssertionError(f"{path.name}: full → minimal 数值检查失败\n{exc}") from exc

    return max_abs, mean_abs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True, help="一个 NPZ 或样本目录")
    parser.add_argument("--manifest", type=Path, required=True, help="Task 2 基线 manifest")
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    args = parser.parse_args()

    cfg = load_runtime_config(args.config)
    settings = cfg.data["policy"]
    baseline = json.loads(args.manifest.read_text())

    if settings["checkpoint"] != baseline["checkpoint"]:
        parser.error("当前配置的 checkpoint 与 Task 2 基线不同")

    paths = sorted(args.samples.glob("*.npz")) if args.samples.is_dir() else [args.samples]
    if not paths or not all(p.is_file() for p in paths):
        parser.error(f"找不到 NPZ 样本：{args.samples}")

    snapshot, revision = resolve_checkpoint(settings["checkpoint"], baseline["revision"])
    device = settings["device"]
    policy = ACTPolicyWrapper(str(snapshot), device=device)
    policy.load()
    policy.model.eval()

    print(f"revision={revision}  device={device}  samples={len(paths)}")
    print(f"atol={args.atol}  rtol={args.rtol}")

    with torch.no_grad():
        errors = [
            check_sample(policy, path, device, args.atol, args.rtol)
            for path in paths
        ]

    print(
        f"PASS: {len(paths)} samples  "
        f"worst_max_abs={max(e[0] for e in errors):.9g}  "
        f"average_mean_abs={sum(e[1] for e in errors) / len(errors):.9g}"
    )


if __name__ == "__main__":
    main()