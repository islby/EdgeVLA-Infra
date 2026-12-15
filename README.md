# Embodied-AI-Infra-Journey · ACT TensorRT 推理优化

在 Ubuntu 上运行 LIBERO 仿真与 ROS 2 桥接，在 NVIDIA DGX Spark 上运行策略推理，构成双机控制闭环。

> 当前分支 `add/ACT_tensorRT_Backend` 保留了这一阶段的实验实现。[返回 main 查看最新架构与实验结果](https://github.com/islby/Embodied-AI-Infra-Journey/tree/main)

## 离线加速与精度验证

在 20 帧固定观测上，ACT 离线管线 P50 从 PyTorch FP32 的 19.132 ms 降至 TensorRT FP16 双输出引擎的 2.964 ms，**加速 6.45 倍**。计时不含跨机通信。

原始 FP16 引擎在部分帧出现较大偏差。将交叉注意力的 `softmax_5` 暴露为额外输出后，14,000 个最终动作分量的最大绝对误差降至 0.008202。具体的图优化原因仍待验证。

[ONNX 验证与 TensorRT 误差排查](spark_inference/runs/task4/readme.md) · [双机闭环配置](config/closed_loop_trt.yaml)

## 实验架构

<img width="760" height="1071" alt="框架" src="https://github.com/user-attachments/assets/88128542-91f4-459c-8cf2-242863844e91" />

## Ubuntu + DGX Spark 运行手册

当前闭环使用三个终端。Spark 运行 ACT 推理服务，Ubuntu 上的 ROS 2 桥接节点负责转发，LIBERO 产生观测并执行动作。两台机器使用同一版本的 [runtime.yaml](config/runtime.yaml)。先确认 `transport.spark.host` 是 Ubuntu 能访问的 Spark 地址，`bind_host` 是 Spark 本机可绑定的地址。默认握手端口为 5554，数据端口为 5555。

### 首次准备与 ROS 编译

以下命令可以从各自机器的仓库根目录或其子目录运行，例如 Ubuntu 的 `robotlab_ws/`。每段开头都会切换到本机仓库根目录。

**Ubuntu · ROS 2 Humble 终端**。首次搭建时安装包清单声明的依赖，然后构建。后续修改 C++ 或构建配置时，重新执行构建命令。仅调整 YAML 时直接重启进程即可。

```bash
cd "$(git rev-parse --show-toplevel)"
source /opt/ros/humble/setup.bash
(cd robotlab_ws && rosdep install --from-paths src --ignore-src -r -y)
(cd robotlab_ws && colcon build --symlink-install --packages-select panda_mock)
```

**Ubuntu · LIBERO 环境**。在已能运行 LIBERO 的环境中安装本仓库的模拟器和共享配置包。

```bash
cd "$(git rev-parse --show-toplevel)"
conda activate libero
python -m pip install -e ./shared/edgevla_runtime -e ./libero_ws
```

**Spark · 推理环境**。激活已安装匹配版本 PyTorch、LeRobot 的推理环境后执行一次。

```bash
cd "$(git rev-parse --show-toplevel)"
python -m pip install -e ./shared/edgevla_runtime -e ./spark_inference
```

### 日常启动：默认 0 ms 基线

下面三个终端各自设置本机的 `CFG`。做延迟实验时，将三处的 `runtime.yaml` 换成本轮的配置文件名。

**1. Spark 启动策略服务**（在推理环境中）。

```bash
cd "$(git rev-parse --show-toplevel)"
CFG="$PWD/config/runtime.yaml"
python -m edgevla_client.main --config "$CFG"
```

**2. Ubuntu 启动 ROS 桥接**（每个新 ROS 终端都要加载 overlay）。

```bash
cd "$(git rev-parse --show-toplevel)"
source /opt/ros/humble/setup.bash
source robotlab_ws/install/setup.bash
CFG="$PWD/config/runtime.yaml"
ros2 launch panda_mock bringup.launch.py config:="$CFG"
```

Spark 和桥接可以互换启动顺序。Spark 预热完成后，确认两个终端打印了相同的 `READY session=...`，再启动 LIBERO。这样等待握手的时间不会消耗 episode 步数。

**3. Ubuntu 启动 LIBERO**（另开终端）。

```bash
cd "$(git rev-parse --show-toplevel)"
conda activate libero
CFG="$PWD/config/runtime.yaml"
python -m libero_simulator.simulator_runner --config "$CFG"
```

SSH 无显示器时，在本轮配置里将 `libero.show_gui` 设为 `false`。轮数和单局步数分别由 `libero.num_episodes` 和 `libero.max_steps` 控制。

### SmolVLA PyTorch 闭环

三个终端均使用 `CFG="$PWD/config/closed_loop_smolvla.yaml"`，启动顺序和命令与上节相同。Spark 环境需要 LeRobot 的 SmolVLA 依赖，并能读取 checkpoint 和配套 tokenizer。Spark 加载 `lerobot/smolvla_libero` 后打印模型预测长度和本轮执行步数。首轮配置使用 `libero_goal` task 0、初态 1、seed 0，运行一个 episode。检查 READY 中的 `policy=smolvla backend=pytorch` 和 Spark 首帧的英文任务指令。

`policy.n_action_steps: 10` 表示 Spark 返回预测块的前 10 步，LIBERO 顺序执行完再请求新观测。等待回复时仿真暂停。省略该字段会使用 checkpoint 默认值。每步间隔由 `timing.action_hz` 决定。各端日志位于本机的 `runs/closed_loop_smolvla_r1/`。

### ACT 双输出 TensorRT 闭环（与 PyTorch 配对）

两台机器使用仓库内的 [TensorRT 闭环配置](config/closed_loop_trt.yaml)，实验名为 `closed_loop_trt_init00`。以下是该配置的 `policy` 段中与 engine 选择相关的两项。路径相对 YAML 所在目录解析，只有 Spark 需要本机的 plan 文件。若 YAML 位于 `spark_inference/edgevla_client/config/`，对应相对路径为 `../../runs/task4/trt_fp16_debug/act_task0_fp16_softmax_only.plan`。

```yaml
  backend: tensorrt
  engine_path: ../spark_inference/runs/task4/trt_fp16_debug/act_task0_fp16_softmax_only.plan
```

本次 engine 配套 checkpoint revision 为 `4db937e8de09123dd9b5707ab7704710000b5f25`。可将 Spark 的 `policy.checkpoint` 指向已缓存的该 revision snapshot 以固定官方前后处理器。确认 `libero.num_episodes: 1`、`spark.inject_delay_ms: 0`。各终端按上述方式激活环境，从仓库根目录设置 `CFG="$PWD/config/closed_loop_trt.yaml"` 后分别运行：

```bash
# Spark
NVIDIA_TF32_OVERRIDE=0 python -m edgevla_client.main --config "$CFG"

# Ubuntu ROS 终端（已 source overlay）
ros2 launch panda_mock bringup.launch.py config:="$CFG"

# Ubuntu LIBERO 终端（READY 握手成功后）
python -m libero_simulator.simulator_runner --config "$CFG"
```

LIBERO 每局从 YAML 读取同一组 `libero.init_state_id` 和 `libero.seed`。基线配置两项均为 `null`，沿用随机 reset；配对配置两项均为 `0`。旧配置可省略这两个键。显式传入 `--init-state-id` 或 `--seed` 会覆盖对应字段，runner 启动时打印生效值。

Spark 在启动时加载 engine 和官方处理器，预热完成后才启动 Ready 服务。双输出中的 `softmax_5` 留在 GPU，服务只返回经后处理的动作。PyTorch 对照局可复用同一个 YAML，设 `experiment.name: closed_loop_pt_init00`、`policy.backend: pytorch`，保留原来的 `engine_path` 即可；该路径仅在 TensorRT 模式下使用；使用相同的 checkpoint、频率、执行策略、初始状态和 seed，重启三个进程后运行。两局的 CSV 分别保存在各自实验目录下。

### 延迟测试：0 ms 与 50 ms 对照

旧命令 `INJECT_DELAY_MS=0 python3 -m edgevla_client.main` 会因缺少必填的 `--config` 退出。即使补上 `--config`，当前入口也只读取 YAML 的 `spark.inject_delay_ms`。默认配置已经是 0 ms。

要对照多档延迟，可在一台机器的已安装 PyYAML 的环境中运行下面的命令。它从同一份基线生成两份配置，只改变注入延迟和实验名。将生成的文件同步到另一台机器的 `config/` 目录，三端每轮选用同名文件。

```bash
cd "$(git rev-parse --show-toplevel)"
python - <<'PY'
from pathlib import Path
import yaml

base = Path("config/runtime.yaml")
for delay in (0, 50):
    cfg = yaml.safe_load(base.read_text())
    name = f"delay_{delay}ms_r1"
    cfg["experiment"]["name"] = name
    cfg["spark"]["inject_delay_ms"] = float(delay)
    base.with_name(f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
```

第一轮在三个启动命令中都使用 `CFG="$PWD/config/delay_0ms_r1.yaml"`。LIBERO 跑完后，用 Ctrl+C 停止 Spark 和桥接，使剩余指标写入磁盘。第二轮将三个终端的 `CFG` 改为 `"$PWD/config/delay_50ms_r1.yaml"`，按相同顺序重新启动。核对三端启动日志里的配置 SHA-256 以及 Spark 打印的注入延迟。

| 文件（以 50 ms 组为例） | 所在机器 | 看什么 |
|---|---|---|
| `runs/delay_50ms_r1/spark.csv` | Spark | `policy_pipeline_ms` 测推理管线，`simulated_total_ms` 还包含推理后的人工等待 |
| `runs/delay_50ms_r1/robot.csv` | Ubuntu | `rtt_ms` 测桥接发出观测到收到对应动作的往返耗时 |
| `runs/delay_50ms_r1/libero.csv` | Ubuntu | 各 episode 的步数、成功标志和墙钟耗时 |

重复实验时把实验名和文件名改为 `r2` 等新编号。复用同一输出目录会使 Spark 覆盖原 CSV，而 Ubuntu 两个进程会追加记录。更多协议细节见[运行配置与 READY 握手](docs/runtime-config.md)。

### Task 2：固定观测与 ACT benchmark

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

**已有实测（benchmark_r1）**。DGX Spark 的 NVIDIA GB10，ACT PyTorch FP32，PyTorch 2.14.1+cu130、LeRobot 0.7.1。100 次预热后，对 20 条固定样本各测量 50 次。下表从 1000 行正式记录计算，单位为 ms。[实验 manifest](spark_inference/runs/task2/benchmark_r1/manifest.json) · [逐次计时 CSV](spark_inference/runs/task2/benchmark_r1/iterations.csv)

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
