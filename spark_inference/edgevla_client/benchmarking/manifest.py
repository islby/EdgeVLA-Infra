from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

import torch


def file_digest(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def versions():
    result = {"python": platform.python_version(), "cuda_build": torch.version.cuda}
    for package in ("torch", "lerobot", "onnx", "tensorrt", "numpy", "opencv-python"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


@dataclass
class BenchmarkManifest:
    experiment: str
    config_sha256: str
    backend: str
    checkpoint: str
    revision: str
    precision: str
    device: str
    hardware: str
    warmup: int
    iterations: int
    samples: dict
    summary_ms: dict

    def save(self, path):
        report = dict(asdict(self), versions=versions(),
                      timestamp=datetime.now().astimezone().isoformat())
        Path(path).write_text(json.dumps(report, indent=2) + "\n")
