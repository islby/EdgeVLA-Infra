# Task 2 · ACT PyTorch 离线延迟基线（已完成）

在 DGX Spark 的 NVIDIA GB10 上，ACT FP32 从解码后的观测生成 CPU 动作数组，用时 **P50 7.985 ms、P95 9.158 ms、P99 9.695 ms**。这组数字衡量固定样本上的本地推理管线。双机网络、动作发送和 LIBERO 执行都在计时范围之外。[逐次计时 CSV](benchmark_r1/iterations.csv)

模型为 `AmberHyunKIM/act_libero_goal_task0`，checkpoint revision 为 `4db937e8de09123dd9b5707ab7704710000b5f25`。环境为 PyTorch 2.14.1+cu130、LeRobot 0.7.1。单帧验收覆盖原始 Protobuf 回读、相机顺序调换后模型输入一致，以及真实 ACT 输出形状正确、数值有限。[单帧样本](one_r1/) · [单帧验收记录](gate_r1/manifest.json)

正式运行先预热 100 次，再循环回放 20 条固定观测，每条测量 50 次，共 1000 条记录。下表单位为毫秒，百分位数按各列的逐次记录分别计算。[固定样本](samples20_r1/) · [版本、样本 SHA-256 和统计摘要](benchmark_r1/manifest.json)

| 计时范围 | P50 | P95 | P99 |
|---|---:|---:|---:|
| 内存中的 Protobuf → RGB 和状态 | 0.351 | 0.412 | 0.424 |
| RGB 和状态 → CPU 动作数组 | 7.985 | 9.158 | 9.695 |
| 原始 Protobuf → CPU 动作数组 | 8.346 | 9.520 | 10.017 |

后续比较 TensorRT 时，复用本目录的 20 个 NPZ、相同 checkpoint revision、官方前后处理和计时边界。先逐帧验证动作，再比较两组的 `policy_pipeline_ms`。复跑命令见[仓库运行手册](../../../docs/runbook.md#task-2固定观测与-act-benchmark)。
