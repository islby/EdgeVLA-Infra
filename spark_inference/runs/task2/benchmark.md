# ACT 固定观测回放与样本采集

[分支首页](../../../README.md) · [双机运行手册](../../../docs/runbook.md) · [TensorRT 配对测试](../task4/readme.md)

本页保留 Task 2 的独立基线。计算 TensorRT 加速比时，请使用 Task 4 同轮测得的 PyTorch 基线。

#### 在 Spark 上复跑已有基线

已有样本可直接做离线回放，只需启动 Spark 上的 benchmark 进程。激活 ACT/LeRobot 推理环境，从仓库内执行：

```bash
cd "$(git rev-parse --show-toplevel)"
TASK2="$PWD/spark_inference/runs/task2"
python -m edgevla_client.scripts.benchmark_policy \
  --config config/runtime.yaml \
  --samples "$TASK2/samples20_r1" \
  --revision 4db937e8de09123dd9b5707ab7704710000b5f25 \
  --warmup 100 --iterations 1000 \
  --output "$TASK2/torch_fp32_r2"
```

`--output` 需要一个新目录。单帧冒烟测试可把 `--samples` 改为 `"$TASK2/one_r1"`，轮数改为 `--warmup 0 --iterations 1`，并另取输出目录。仓库中的 `gate_r1/` 保存了第一次单帧验收结果。

**已有实测（benchmark_r1）**。DGX Spark 的 NVIDIA GB10，ACT PyTorch FP32，PyTorch 2.14.1+cu130、LeRobot 0.7.1。100 次预热后，对 20 条固定样本各测量 50 次。下表从 1000 行正式记录计算，单位为 ms。[实验 manifest](benchmark_r1/manifest.json) · [逐次计时 CSV](benchmark_r1/iterations.csv)

| 指标 | 计时范围 | P50 | P95 | P99 |
|---|---|---:|---:|---:|
| `observation_decode_ms` | 内存中的 Protobuf → 解码的 RGB 和状态 | 0.351 | 0.412 | 0.424 |
| **`policy_pipeline_ms`** | **解码后的观测 → 预处理、模型、后处理 → CPU 动作** | **7.985** | **9.158** | **9.695** |
| `total_ms` | 同一轮的解码和动作管线合计 | 8.346 | 9.520 | 10.017 |

#### 后续接入 TensorRT FP16 时如何对照

当前 CLI 直接构造 `ACTPolicyWrapper`，配置校验也只接受 `act/pytorch`。后续需要在后端选择处加载 TensorRT engine，并让 benchmark 从同一 checkpoint 获取 chunk 长度、从 engine 记录实际精度。完成接入后按以下顺序对照：

1. **先验证动作。** 两个后端使用相同 checkpoint revision、相机映射、官方前后处理和同一批 `samples20_r1`。逐样本检查输出形状、有限值、动作范围，并记录相对 PyTorch 的最大及平均绝对误差；形状正确本身不能证明 FP16 输出一致。
2. **再测延迟。** 在同一台 Spark、相近后台负载下复跑上面的 PyTorch 命令。TensorRT 组沿用相同样本顺序、100 次预热和 1000 次正式迭代，指定接入后支持的 TensorRT 配置，写入独立目录，例如 `trt_fp16_r1/`。engine 加载与 buffer 分配放在计时前，返回 CPU 动作前须等待推理流完成。
3. **最后核对报告。** 两份 manifest 的 `samples`（文件名及 SHA-256）、`revision`、`hardware`、`warmup`、`iterations` 应一致，分别记录 backend 和 precision。TensorRT 组另记 engine 摘要、构建 profile、TensorRT/CUDA 版本。按同名指标和分位数计算，例如 **P95 加速比 = PyTorch 的 policy_pipeline_ms.P95 ÷ TensorRT 的 policy_pipeline_ms.P95**。这个比值衡量离线动作管线；闭环 RTT 和任务成功率需要另跑 LIBERO 对照。

#### 需要重新采集样本时

在 Spark 已有的 ACT/LeRobot 推理环境中，从仓库根目录运行。随仓库的
`spark_inference/tests/data/libero_goal_task0_reset.pb` 来自 Ubuntu 的真实
LIBERO Goal Task 0 reset 帧（两路 256×256 相机、8 维状态，指令来自任务元数据），
由项目的 JPEG/Protobuf serializer 写出。它是本机仿真样本，未经 ZMQ 传输。
所有输出目录都使用新路径；重新运行时换一个实验编号。

**先验收一帧**。第一条命令保存版本化 NPZ、回读并校验 raw 与 RGB/state/指令/ID，
并交换 wire 图像顺序核对模型输入。第二条用实际 checkpoint 检查
`(model.config.chunk_size, 7)` 及有限值；单次结果只用于验证运行路径。

```bash
python -m edgevla_client.scripts.capture_observations --raw spark_inference/tests/data/libero_goal_task0_reset.pb --output runs/task2/one_r1
python -m edgevla_client.scripts.benchmark_policy --config config/runtime.yaml --samples runs/task2/one_r1 --output runs/task2/gate_r1 --warmup 0 --iterations 1
```

**三项通过后**，用下列命令代替本轮普通的 Spark 服务入口。Ubuntu 照常启动 ROS 桥接，
等 READY 后跑 LIBERO，配置为单个 episode。等 Ubuntu 报告这个 episode 结束后在
Spark 按 Ctrl+C，采集器会从实际回复过的观测中按序号等距取 20 帧（含首尾）。
这是按 episode 时间进度覆盖早、中、晚阶段，任务成败需从 LIBERO 日志核对。
不要提前停止采集，否则所选帧只覆盖截至停止时的轨迹。采集会写临时数据，
该轮服务时延不作为正式 benchmark。

```bash
python -m edgevla_client.scripts.capture_observations --config config/runtime.yaml --count 20 --output runs/task2/samples20_r1
python -m edgevla_client.scripts.benchmark_policy --config config/runtime.yaml --samples runs/task2/samples20_r1 --warmup 100 --iterations 1000 --output runs/task2/benchmark_r1
```

正式计时在内存中循环回放样本。CSV 每行分别给出 raw 解码、从 RGB 到 CPU 动作的
管线耗时和同一轮的总耗时；CUDA Event 的 stream elapsed 包含事件之间的空闲时间。
模型加载、单帧验收、预热和文件读写均在计时之外。查看输出目录的
`iterations.csv` 和 `manifest.json`，后者记录模型版本、样本摘要和各项 P50/P95/P99。
后续重复对照可传 `--revision <第一次 manifest 中的 HF commit>` 固定远程模型版本。
