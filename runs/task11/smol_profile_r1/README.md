# Task 11 · SmolVLA 分阶段计时

在 Spark 的 GB10 上，用 [Task 10 固定观测](../../task10/buffer_arbiter_r1/README.md) 中同一条上层收碗轨迹的 40 个真实双相机包，每 4 步一帧。脚本按原 SHA-256 校验每帧，以 CPU Generator seed 11 逐帧生成显式噪声并提前传入 GPU。固定输入用于对比实现，样本来自同一轨迹。日志见 [profile.json](profile.json)。

运行环境为 PyTorch 2.14.1+cu130，LeRobot checkout d490e472a5d1a207cfe0255caaaf74b6d66e4656，checkpoint lerobot/smolvla_libero@1611e7bf8e0769ca05e39c7604fdee32a96dd82d。使用已安装项目依赖和缓存权重的 Spark 环境，在仓库根目录执行。

```bash
export PYTHONPATH="$PWD/spark_inference:$PWD/shared/edgevla_runtime:$PWD/runs/task11/smol_profile_r1:$PWD/runs/task12/smol_ablation_r1"
export HF_HUB_OFFLINE=1
python runs/task11/smol_profile_r1/profile_smol.py
```

| 区间 | P50 ms | 说明 |
|---|---:|---|
| 无探针策略管线 | 100.124 | 10 帧预热后计时，已解码观测到 CPU 前 10 步动作 |
| 输入准备和官方预处理 | 1.025 | 主机墙钟 |
| 两张图的视觉嵌入 | 12.608 | 包含在前缀嵌入中 |
| 全部前缀嵌入 | 13.591 | 视觉、语言和状态 |
| 前缀 Transformer | 7.879 | 首次 forward |
| 10 次动作专家 | 78.884 | 各步累计，每轮更新 50 个动作位置 |
| 交叉层 K / V 投影 | 2.251 / 2.105 | 各调用 80 次，均在专家区间内 |
| CPU 回传及等待 / 后处理 | 0.159 / 0.027 | 主机墙钟 |

探针轮独立执行。CUDA event 测量同一流的时间跨度，包括可能的发射间隙，区间嵌套且分位数无法直接相加。首轮已证实重复 K/V 投影存在，主要时间集中于整个动作专家，因此 [Task 12](../../task12/smol_ablation_r1/README.md) 同时评估缓存与单步专家编译。

## Euler 循环补测

双机实验结束、释放服务后，在相同的 40 帧上独立运行 `python runs/task11/smol_profile_r1/integration.py`。仅在积分器和单步专家外记录 CUDA events。整体积分区间 P50 为 79.582 ms。逐帧先减去十个专家区间再求中位数，余量为 0.286 ms，包含时间步生成、Euler 更新、发射间隙和探针开销。优化重点仍是每次速度场计算。[每轮时间](integration.json)
