"""Download a LIBERO policy checkpoint and smoke-test its Spark inference path."""
import argparse
from pathlib import Path


def check_checkpoint(config=None, revision=None, download_only=False):
    from edgevla_runtime import load_runtime_config

    if config:
        data = load_runtime_config(config).data
        policy = data["policy"]
        camera = data["libero"]["camera"]
        max_horizon = data["robot"]["max_chunk_horizon"]
    else:
        import torch
        # Preserve the original no-argument ACT check.
        policy = {"name": "act", "checkpoint": "AmberHyunKIM/act_libero_goal_task0",
                  "device": "cuda" if torch.cuda.is_available() else "cpu"}
        camera = {"height": 256, "width": 256}

    snapshot = Path(policy["checkpoint"]).expanduser()
    if snapshot.is_dir():
        if revision:
            raise ValueError("--revision only applies to a Hugging Face repository")
        snapshot = snapshot.resolve()
    else:
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download(policy["checkpoint"], revision=revision))
        print(f"Revision: {snapshot.name}")
    print(f"Checkpoint: {policy['checkpoint']}\nSnapshot: {snapshot}", flush=True)
    if download_only:
        return

    import numpy as np
    from edgevla_client.transport.protocol_codec import DecodedObservation, ProtocolCodec

    device = policy["device"]
    if policy["name"] == "smolvla":
        from edgevla_client.policies.smolvla_policy import SmolVLAPolicyWrapper
        wrapper = SmolVLAPolicyWrapper(str(snapshot), device, policy.get("n_action_steps"), max_horizon)
    else:
        from edgevla_client.policies.act_policy import ACTPolicyWrapper
        wrapper = ACTPolicyWrapper(str(snapshot), device=device)
    wrapper.load()
    cfg = wrapper.model.config
    print(f"policy={cfg.type} device={device} chunk_size={cfg.chunk_size} "
          f"checkpoint.n_action_steps={cfg.n_action_steps}")
    for features in (cfg.input_features, cfg.output_features):
        for name, feature in features.items():
            print(f"  {name}: {feature.type} {tuple(feature.shape)}")

    shape = (camera["height"], camera["width"], 3)
    observation = DecodedObservation(
        observation_id=0, timestamp_ns=0, task_instruction="open the middle drawer of the cabinet",
        images={name: np.full(shape, value, dtype=np.uint8)
                for name, value in (("camera_main", 32), ("camera_wrist", 192))},
        robot_state=np.zeros(8, dtype=np.float32),
    )
    inputs = ProtocolCodec.prepare_for_model(observation, device=device)
    if policy["name"] == "smolvla":
        inputs["task"] = observation.task_instruction
        horizon = wrapper.n_action_steps
    else:
        horizon = cfg.chunk_size
    actions = wrapper.predict_action_chunk(inputs)
    if actions.shape != (horizon, 7) or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite ({horizon}, 7) actions, got {actions.shape}")
    print(f"PASS: synthetic observation -> finite CPU actions {actions.shape} {actions.dtype}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Runtime YAML (default: original ACT checkpoint)")
    parser.add_argument("--revision", help="Hugging Face revision for a remote checkpoint")
    parser.add_argument("--download-only", action="store_true", help="Resolve/cache checkpoint without inference")
    args = parser.parse_args()
    check_checkpoint(args.config, args.revision, args.download_only)
