# act_trace.py
"""
独立推理脚本：用 ResNet 模拟 ACT 的 Vision Backbone + Linear action head。

nsys 用法示例：
    nsys profile --trace=cuda,nvtx,osrt --output=act_profile \
        python act_trace.py --iters 200 --warmup 20

只采集正式计时区间（推荐，文件小很多）：
    nsys profile --trace=cuda,nvtx,osrt --output=act_profile \
        --capture-range=nvtx --nvtx-capture=benchmark \
        python act_trace.py --iters 200 --warmup 20

普通延迟统计：
    python act_trace.py --iters 1000 --warmup 30
"""

import argparse
import contextlib
import time
from typing import List

import torch
import torch.nn as nn


class ACTLikeModel(nn.Module):
    """简化版 ACT 推理路径：ResNet backbone + 全局池化 + Linear action head。"""

    def __init__(self, action_dim: int = 7, backbone: str = "resnet18", pretrained: bool = False):
        super().__init__()
        import torchvision.models as models

        if backbone == "resnet18":
            net = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
        elif backbone == "resnet50":
            net = models.resnet50(weights="IMAGENET1K_V1" if pretrained else None)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
        else:
            raise ValueError(f"不支持的 backbone: {backbone}")

        self.action_head = nn.Linear(feat_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        action = self.action_head(feat)
        return action


def nvtx_range(name: str, enabled: bool):
    """CUDA 可用且启用时返回 NVTX range，否则返回空上下文。"""
    if enabled and torch.cuda.is_available():
        return torch.cuda.nvtx.range(name)
    return contextlib.nullcontext()


def percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("空列表")
    if q <= 0:
        return sorted_vals[0]
    if q >= 100:
        return sorted_vals[-1]
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def summarize(latencies_ms: List[float]) -> None:
    vals = sorted(latencies_ms)
    n = len(vals)
    print("\n===== 延迟统计 (ms, 端到端含同步) =====")
    print(f"样本数     : {n}")
    print(f"Mean       : {sum(vals) / n:.3f}")
    print(f"Min        : {vals[0]:.3f}")
    print(f"P50        : {percentile(vals, 50):.3f}")
    print(f"P90        : {percentile(vals, 90):.3f}")
    print(f"P99        : {percentile(vals, 99):.3f}")
    print(f"P99.9      : {percentile(vals, 99.9):.3f}")
    print(f"Max        : {vals[-1]:.3f}")
    p50 = percentile(vals, 50)
    p99 = percentile(vals, 99)
    if p50 > 0:
        print(f"P99 / P50  : {p99 / p50:.2f}x")
    print("======================================\n")


@torch.no_grad()
def run_benchmark(model, x, iters: int, warmup: int, device: str, use_nvtx: bool) -> List[float]:
    # warmup：触发 cuBLAS 初始化、显存池分配、cudnn 选算法
    for _ in range(warmup):
        _ = model(x)
    if device == "cuda":
        torch.cuda.synchronize()

    latencies = []
    # 外层 NVTX range 叫 benchmark，配合 --nvtx-capture=benchmark 使用
    with nvtx_range("benchmark", use_nvtx):
        for _ in range(iters):
            if device == "cuda":
                torch.cuda.synchronize()
            with nvtx_range("infer", use_nvtx):
                t0 = time.perf_counter()
                _ = model(x)
                if device == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)
    return latencies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--backbone", choices=["resnet18", "resnet50"], default="resnet18")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--no-nvtx", action="store_true", help="关闭 NVTX 标记")
    parser.add_argument("--sleep-ms", type=float, default=0.0,
                        help="每次推理后模拟控制周期等待，用于观察长尾/抖动")
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 cuda，但当前环境不可用")

    use_nvtx = not args.no_nvtx

    print(f"Device      : {device}")
    print(f"Backbone    : {args.backbone}")
    print(f"Batch/Img   : {args.batch_size} / {args.img_size}x{args.img_size}")
    print(f"Warmup/Iters: {args.warmup} / {args.iters}")
    print(f"NVTX        : {use_nvtx}")

    model = ACTLikeModel(action_dim=args.action_dim, backbone=args.backbone).to(device).eval()
    x = torch.randn(args.batch_size, 3, args.img_size, args.img_size, device=device)

    if device == "cuda":
        print(f"GPU         : {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    lat = run_benchmark(model, x, args.iters, args.warmup, device, use_nvtx)
    summarize(lat)

    if args.sleep_ms > 0:
        print(f"提示：--sleep-ms 当前未接入计时循环，如需模拟周期请在 run_benchmark 内加 time.sleep。")


if __name__ == "__main__":
    main()