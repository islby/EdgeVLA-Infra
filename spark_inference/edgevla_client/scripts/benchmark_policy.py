"""Replay fixed ACT observations without ZMQ, disk I/O or injected delay in timed stages."""
import argparse
import csv
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import torch

from edgevla_client.benchmarking.manifest import BenchmarkManifest, file_digest
from edgevla_client.benchmarking.sample_store import ObservationSampleStore, decode, verify_camera_order
from edgevla_client.benchmarking.timing import CudaStageTimer, quantiles
from edgevla_client.transport.protocol_codec import ProtocolCodec
from edgevla_runtime import load_runtime_config


def validate_actions(actions, horizon):
    if actions.shape != (horizon, 7) or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite ({horizon}, 7) actions, got {actions.shape}")


def resolve_checkpoint(reference, revision):
    local = Path(reference)
    if local.is_dir():
        # Identify weights and processors even if local files have no Git metadata.
        files = sorted(p for p in local.rglob("*") if p.is_file() and ".git" not in p.parts)
        from hashlib import sha256
        signature = sha256(json.dumps([(str(p.relative_to(local)), file_digest(p)) for p in files]).encode())
        return local.resolve(), "sha256:" + signature.hexdigest()
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(reference, revision=revision,
                                     allow_patterns=["*.json", "*.safetensors", "*.bin"]))
    return snapshot, snapshot.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--samples", type=Path, required=True, help="One .npz or a directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for CSV and manifest")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--revision", help="Hugging Face checkpoint commit or tag")
    parser.add_argument(
    "--trt-engine",
    type=Path,
    help="Use the dual-output ACT TensorRT engine for model forward",
)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("warmup must be nonnegative and iterations positive")
    if args.output.exists():
        parser.error("Use a new output directory")
    cfg = load_runtime_config(args.config)
    paths = sorted(args.samples.glob("*.npz")) if args.samples.is_dir() else [args.samples]
    if not paths:
        parser.error("No .npz samples found")
    samples = [ObservationSampleStore.load(p) for p in paths]
    for raw, _ in samples:
        verify_camera_order(raw)

    from edgevla_client.policies.act_policy import ACTPolicyWrapper
    settings = cfg.data["policy"]
    device = torch.device(settings["device"])
    snapshot, revision = resolve_checkpoint(settings["checkpoint"], args.revision)
    policy = ACTPolicyWrapper(str(snapshot), device=str(device))
    policy.load()
    horizon = policy.model.config.chunk_size
    
    backend = settings["backend"]
    precision = str(next(policy.model.parameters()).dtype)

    engine_path = args.trt_engine
    if engine_path is None and backend == "tensorrt":
        engine_path = cfg.engine_path
    if engine_path is not None:
        from edgevla_client.benchmarking.trt_forward import ACTTensorRTForward

        runner = ACTTensorRTForward(engine_path, device)
        policy.model.predict_action_chunk = runner.predict_action_chunk
        backend = "tensorrt"
        precision = "fp16_mixed_fp32_action_io"
        print(f"TensorRT engine: {engine_path}")
              
    def predict(obs):
        inputs = ProtocolCodec.prepare_for_model(obs, device=device)
        return policy.predict_action_chunk(inputs)

    # Mandatory one-frame gate, outside all benchmark statistics.
    actions = predict(samples[0][1])
    validate_actions(actions, horizon)
    print(f"Gate passed: raw round-trip, named camera mapping, finite ACT output {actions.shape}")
    for i in range(args.warmup):
        predict(samples[i % len(samples)][1])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    policy.reset()

    rows = []
    for i in range(args.iterations):
        j = i % len(samples)
        raw, _ = samples[j]
        start = perf_counter_ns()
        obs = decode(raw)
        decoded = perf_counter_ns()
        with CudaStageTimer(device) as timer:
            actions = predict(obs)
        end = perf_counter_ns()
        validate_actions(actions, horizon)
        rows.append(dict(iteration=i, sample=paths[j].name, observation_id=obs.observation_id,
                         observation_decode_ms=(decoded-start)/1e6,
                         policy_pipeline_ms=(end-decoded)/1e6, total_ms=(end-start)/1e6,
                         cuda_stream_elapsed_ms=timer.elapsed_ms))

    metrics = ["observation_decode_ms", "policy_pipeline_ms", "total_ms"]
    if device.type == "cuda":
        metrics.append("cuda_stream_elapsed_ms")
    summary = {name: quantiles([row[name] for row in rows]) for name in metrics}
    manifest = BenchmarkManifest(
        experiment=cfg.data["experiment"]["name"], config_sha256=cfg.digest,
        # backend=settings["backend"], checkpoint=settings["checkpoint"], revision=revision,
        # precision=str(next(policy.model.parameters()).dtype), device=str(device),
        backend=backend, checkpoint=settings["checkpoint"], revision=revision,
        precision=precision, device=str(device),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        warmup=args.warmup, iterations=args.iterations,
        samples={p.name: file_digest(p) for p in paths}, summary_ms=summary,
    )
    args.output.mkdir(parents=True)
    with (args.output / "iterations.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    manifest.save(args.output / "manifest.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
