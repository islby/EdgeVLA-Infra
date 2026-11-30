import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from edgevla_client.benchmarking.sample_store import ObservationSampleStore
from edgevla_client.policies.act_policy import ACTPolicyWrapper
from edgevla_client.scripts.benchmark_policy import resolve_checkpoint, validate_actions
from edgevla_client.transport.protocol_codec import ProtocolCodec
from edgevla_runtime import load_runtime_config

"""
 python -m edgevla_client.scripts.inspect_act_io   --config ./edgevla_client/config/runtime.yaml   --sample "$TASK2/samples20_r1/frame_000000.npz"   --manifest "$TASK2/benchmark_r1/manifest.json"   --output "$PWD/runs/task3/act_io_frame_000000.json"
"""
def describe(value):
    """只读取元数据，不打印整张图或整个动作张量。"""
    if isinstance(value, torch.Tensor):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
    if isinstance(value, np.ndarray):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": "cpu",
        }
    if isinstance(value, Mapping):
        return {str(k): describe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [describe(v) for v in value]
    return {"type": type(value).__name__}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_runtime_config(args.config)
    baseline = json.loads(args.manifest.read_text())
    settings = cfg.data["policy"]

    if settings["checkpoint"] != baseline["checkpoint"]:
        raise ValueError("当前配置和 Task 2 基线使用了不同的 checkpoint")

    # 使用 Task 2 实际测过的 revision；模型和两个 processor 从同一目录加载。
    snapshot, revision = resolve_checkpoint(settings["checkpoint"], baseline["revision"])
    policy = ACTPolicyWrapper(str(snapshot), device=settings["device"])
    policy.load()

    _, obs = ObservationSampleStore.load(args.sample)
    stages = {}

    # 位置 1：线上 codec 输出，也是传给 ACTPolicyWrapper 的输入。
    inputs = ProtocolCodec.prepare_for_model(obs, device=settings["device"])
    stages["1_codec_output"] = describe(inputs)

    # 先保留原始 callable，包装函数内部继续调用它们。
    original_pre = policy.preprocessor
    original_predict = policy.model.predict_action_chunk
    original_post = policy.postprocessor

    def inspect_pre(batch):
        result = original_pre(batch)
        stages["2_preprocessor_output"] = describe(result)
        return result

    def inspect_model(batch):
        stages["3a_model_input"] = describe(batch)
        result = original_predict(batch)
        stages["3b_model_output"] = describe(result)
        return result

    def inspect_post(batch):
        stages["4a_postprocessor_input"] = describe(batch)
        result = original_post(batch)
        stages["4b_postprocessor_output"] = describe(result)
        return result

    with (
        patch.object(policy, "preprocessor", inspect_pre),
        patch.object(policy.model, "predict_action_chunk", inspect_model),
        patch.object(policy, "postprocessor", inspect_post),
    ):
        actions = policy.predict_action_chunk(inputs)

    # 单独记录公开接口的返回值，方便区分 batch 维在哪里被去掉。
    stages["wrapper_return"] = describe(actions)
    validate_actions(actions, policy.model.config.chunk_size)

    report = {
        "sample": args.sample.name,
        "observation_id": obs.observation_id,
        "checkpoint": settings["checkpoint"],
        "revision": revision,
        "chunk_size": policy.model.config.chunk_size,
        "stages": stages,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()