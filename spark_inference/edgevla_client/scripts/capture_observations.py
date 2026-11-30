"""Pack one raw protobuf, or run the normal Spark policy server for a capture episode."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from edgevla_client.benchmarking.sample_store import ObservationSampleStore, verify_camera_order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw", type=Path, help="One original serialized RobotObservation")
    source.add_argument("--config", help="Run a live capture with this runtime YAML")
    parser.add_argument("--output", type=Path, required=True, help="New sample directory")
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if args.count < 1 or (args.raw and args.count != 1):
        parser.error("--count must be positive; --raw packs exactly one sample")
    if args.output.exists():
        parser.error("Use a new output directory")
    with TemporaryDirectory() as tmp:
        records = []
        if args.raw:
            records.append(args.raw)
        else:
            from edgevla_client.main import run_server
            from edgevla_runtime import load_runtime_config
            cfg = load_runtime_config(args.config)
            if cfg.data["libero"]["num_episodes"] != 1:
                parser.error("Capture one episode per invocation")
            cfg.prepare_run("spark")

            def capture(raw):
                path = Path(tmp) / f"{len(records)}.pb"
                path.write_bytes(raw)
                records.append(path)
                return args.count == 1

            run_server(cfg, on_observation=capture)
        if len(records) < args.count:
            parser.error(f"Only {len(records)} accepted frames, requested {args.count}")
        args.output.mkdir(parents=True)
        for i in np.linspace(0, len(records)-1, args.count, dtype=int):
            raw = records[i].read_bytes()
            path = args.output / f"frame_{i:06d}.npz"
            ObservationSampleStore.save(path, raw)
            restored, _ = ObservationSampleStore.load(path)
            if restored != raw:
                raise ValueError(f"{path}: wire bytes changed")
            verify_camera_order(restored)
        print(f"Saved {args.count} verified samples from {len(records)} observations to {args.output}")


if __name__ == "__main__":
    main()
