from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from edgevla_runtime import load_runtime_config
from edgevla_client.benchmarking.sample_store import ObservationSampleStore
from edgevla_client.policies.act_export_wrapper import ACTExportWrapper
from edgevla_client.policies.act_policy import ACTPolicyWrapper
from edgevla_client.scripts.benchmark_policy import resolve_checkpoint
from edgevla_client.transport.protocol_codec import ProtocolCodec


# 当前文件：<repo>/spark_inference/edgevla_client/test/test_act_export_wrapper.py
ROOT = Path(__file__).resolve().parents[3]
TASK2 = ROOT / "spark_inference" / "runs" / "task2"
SAMPLES_DIR = TASK2 / "samples20_r1"
MANIFEST_PATH = TASK2 / "benchmark_r1" / "manifest.json"
CONFIG_PATH = ROOT / "config" / "runtime.yaml"

MAIN_KEY = "observation.images.image"
WRIST_KEY = "observation.images.image2"
STATE_KEY = "observation.state"


@pytest.fixture(scope="module")
def runtime():
    """整个测试模块共用同一份已加载的 ACT 权重。"""
    cfg = load_runtime_config(CONFIG_PATH)
    settings = cfg.data["policy"]
    manifest = json.loads(MANIFEST_PATH.read_text())

    assert settings["checkpoint"] == manifest["checkpoint"], (
        "当前 runtime.yaml 的 checkpoint 与 Task 2 基线不一致"
    )
    assert settings["backend"] == manifest["backend"] == "pytorch"

    snapshot, revision = resolve_checkpoint(
        settings["checkpoint"], manifest["revision"]
    )
    assert revision == manifest["revision"]

    device = settings["device"]
    policy = ACTPolicyWrapper(str(snapshot), device=device)
    policy.load()
    policy.model.eval()

    # 注意传入 policy.model，它是 LeRobot 的 ACT 模型。
    wrapper = ACTExportWrapper(policy.model).eval()

    print(f"\ncheckpoint={settings['checkpoint']}")
    print(f"revision={revision}, device={device}")
    return policy, wrapper, device


@pytest.fixture(scope="module")
def sample_paths():
    """按 Task 2 manifest 校验文件名和内容，避免同名样本被替换。"""
    manifest = json.loads(MANIFEST_PATH.read_text())
    expected = manifest["samples"]
    actual = {p.name: p for p in SAMPLES_DIR.glob("*.npz")}

    assert len(expected) == 20
    assert actual.keys() == expected.keys(), "样本目录与 Task 2 manifest 不一致"

    for name, expected_hash in expected.items():
        actual_hash = sha256(actual[name].read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"样本内容不一致：{name}"

    return [actual[name] for name in sorted(expected)]


def prepare_batch(policy, device, path):
    """沿现有服务路径准备输入。每个样本只做一次官方预处理。"""
    _, obs = ObservationSampleStore.load(path)

    codec_inputs = ProtocolCodec.prepare_for_model(obs, device=device)
    processed = policy.preprocessor(codec_inputs)

    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in processed.items()
    }


def predict_reference(policy, batch):
    """参考路径：完整 batch → 原有 LeRobot 模型入口。"""
    inputs = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }
    return policy.model.predict_action_chunk(inputs).detach().clone()


def predict_wrapper(wrapper, batch):
    """待测路径：三个张量 → 新写的 ACTExportWrapper.forward()。"""
    return wrapper(
        image_main=batch[MAIN_KEY].clone(),
        image_wrist=batch[WRIST_KEY].clone(),
        state=batch[STATE_KEY].clone(),
    ).detach().clone()


def final_actions(policy, raw_actions):
    """复现线上 wrapper 的 .cpu()、官方后处理和移除 batch 维。"""
    result = policy.postprocessor({"action": raw_actions.cpu()})
    return result["action"][0].detach().clone()


def compare(actual, expected, shape, label):
    """检查形状、有限性、dtype、device 和逐元素数值。"""
    assert tuple(expected.shape) == shape, f"{label}: 参考输出 shape 错误"
    assert tuple(actual.shape) == shape, f"{label}: wrapper 输出 shape 错误"
    assert torch.isfinite(expected).all().item(), f"{label}: 参考输出有 NaN/Inf"
    assert torch.isfinite(actual).all().item(), f"{label}: wrapper 输出有 NaN/Inf"

    # 默认也检查 dtype 和 device。保持原设备比较，避免掩盖意外的 .cpu()。
    try:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    except AssertionError as exc:
        raise AssertionError(f"{label}\n{exc}") from exc

    return (actual - expected).abs().max().item()


@torch.no_grad()
def check_frame(runtime, path):
    policy, wrapper, device = runtime
    batch = prepare_batch(policy, device, path)
    horizon = policy.model.config.chunk_size

    # 边界一：GPU 上、官方 postprocessor 之前的原始动作。
    ref_raw = predict_reference(policy, batch)
    got_raw = predict_wrapper(wrapper, batch)
    raw_error = compare(
        got_raw, ref_raw, (1, horizon, 7), f"{path.name} / raw"
    )

    # 边界二：官方 postprocessor 之后，服务用于构造 ActionChunk 的动作。
    ref_final = final_actions(policy, ref_raw)
    got_final = final_actions(policy, got_raw)
    assert got_final.device.type == "cpu"
    final_error = compare(
        got_final, ref_final, (horizon, 7), f"{path.name} / final"
    )

    return raw_error, final_error


def test_single_frame(runtime, sample_paths):
    path = sample_paths[0]
    raw_error, final_error = check_frame(runtime, path)
    print(
        f"\n单帧 {path.name}: "
        f"raw_max_abs={raw_error:.9g}, final_max_abs={final_error:.9g}"
    )


def test_all_20_frames(runtime, sample_paths):
    errors = [check_frame(runtime, path) for path in sample_paths]
    print(
        f"\n{len(errors)} 帧: "
        f"worst_raw_max_abs={max(raw for raw, _ in errors):.9g}, "
        f"worst_final_max_abs={max(final for _, final in errors):.9g}"
    )


@torch.no_grad()
def test_a_b_a(runtime, sample_paths):
    policy, wrapper, device = runtime
    path_a, path_b = sample_paths[0], sample_paths[-1]
    batch_a = prepare_batch(policy, device, path_a)
    batch_b = prepare_batch(policy, device, path_b)

    # 确认 A 和 B 的模型输入确实不同。
    assert any(
        not torch.equal(batch_a[key], batch_b[key])
        for key in (MAIN_KEY, WRIST_KEY, STATE_KEY)
    )

    # 同一个 wrapper，连续三次调用；中间不 reset、不重载模型。
    a_first = predict_wrapper(wrapper, batch_a)
    predict_wrapper(wrapper, batch_b)
    a_second = predict_wrapper(wrapper, batch_a)

    error = compare(
        a_second,
        a_first,
        (1, policy.model.config.chunk_size, 7),
        "A → B → A",
    )
    print(f"\nA={path_a.name}, B={path_b.name}, A重复输出 max_abs={error:.9g}")