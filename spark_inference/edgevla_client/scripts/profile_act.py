import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from edgevla_runtime import load_runtime_config
from edgevla_client.benchmarking.manifest import file_digest
from edgevla_client.benchmarking.sample_store import ObservationSampleStore
from edgevla_client.policies.act_policy import ACTPolicyWrapper
from edgevla_client.scripts.benchmark_policy import resolve_checkpoint, validate_actions
from edgevla_client.transport.protocol_codec import ProtocolCodec


def mark(mode, name):
    if mode == "torch":
        return record_function(name)
    if mode == "nsys":
        return torch.cuda.nvtx.range(name)
    return nullcontext()

@torch.no_grad()
def run_one(policy, obs, device, mode):
    with mark(mode, "prepare_for_model"):
        batch = ProtocolCodec.prepare_for_model(obs, device=device)

    with mark(mode, "preprocessor"):
        batch = policy.preprocessor(dict(batch))
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)

    with mark(mode, "act_forward"):
        raw_actions = policy.model.predict_action_chunk(batch)

    with mark(mode, "actions_to_cpu"):
        cpu_actions = raw_actions.cpu()

    with mark(mode, "postprocessor"):
        actions = policy.postprocessor({"action": cpu_actions})["action"]
        return actions[0].numpy()
    
def collect(policy, samples, device, mode, steps, out):
    def run_frames():
        for i in range(steps):
            with mark(mode, f"frame_{i:03d}"):
                run_one(policy, samples[i % len(samples)], device, mode)
        torch.cuda.synchronize(device)

    if mode == "torch":
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        ) as prof:
            run_frames()
        prof.export_chrome_trace(str(out / "torch_trace.json"))
        averages = prof.key_averages()
        tables = []
        for sort_key in ("self_cpu_time_total", "self_cuda_time_total"):
            tables.append(averages.table(sort_by=sort_key, row_limit=25))
        (out / "operators.txt").write_text("\n\n".join(tables))
        print("\n\n".join(tables))
    else:
        with torch.cuda.profiler.profile():
            run_frames()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["torch", "nsys"], required=True)
    parser.add_argument("--config", type=Path, default=Path("./edgevla_client/config/runtime.yaml"))
    parser.add_argument("--task2", type=Path, default=Path("./runs/task2"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 1 or args.steps < 1:
        parser.error("warmup and steps must be positive")
    cfg = load_runtime_config(args.config)
    settings = cfg.data["policy"]
    device = torch.device(settings["device"])
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("Run in the Spark CUDA inference environment")
    if device.index is not None:
        torch.cuda.set_device(device)

    baseline = json.loads((args.task2 / "benchmark_r1/manifest.json").read_text())
    assert settings["checkpoint"] == baseline["checkpoint"]
    assert settings["backend"] == baseline["backend"] == "pytorch"
    paths = sorted((args.task2 / "samples20_r1").glob("*.npz"))
    assert paths and {p.name: file_digest(p) for p in paths} == baseline["samples"]
    samples = [ObservationSampleStore.load(p)[1] for p in paths]
    snapshot, revision = resolve_checkpoint(settings["checkpoint"], baseline["revision"])
    assert revision == baseline["revision"]
    policy = ACTPolicyWrapper(str(snapshot), device=str(device))
    policy.load()

    ref = policy.predict_action_chunk(ProtocolCodec.prepare_for_model(samples[0], device))
    got = run_one(policy, samples[0], device, "off")
    validate_actions(got, policy.model.config.chunk_size)
    np.testing.assert_array_equal(ref, got)
    print(f"Parity passed: {got.shape}, revision={revision}")

    for i in range(args.warmup):
        run_one(policy, samples[i % len(samples)], device, "off")
    torch.cuda.synchronize(device)
    policy.reset()
    args.out.mkdir(parents=True, exist_ok=True)
    collect(policy, samples, device, args.mode, args.steps, args.out)


if __name__ == "__main__":
    main()

