import numpy as np
import torch


class CudaStageTimer:
    """Elapsed time between events on the selected stream (includes stream idle gaps)."""
    def __init__(self, device):
        self.device = torch.device(device)
        self.elapsed_ms = None

    def __enter__(self):
        if self.device.type == "cuda":
            self.stream = torch.cuda.current_stream(self.device)
            self.start = torch.cuda.Event(enable_timing=True)
            self.end = torch.cuda.Event(enable_timing=True)
            self.start.record(self.stream)
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None and self.device.type == "cuda":
            self.end.record(self.stream)
            self.end.synchronize()
            self.elapsed_ms = self.start.elapsed_time(self.end)


def quantiles(values):
    return dict(zip(("p50", "p95", "p99"), map(float, np.percentile(values, (50, 95, 99)))))
