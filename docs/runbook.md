# Ubuntu + DGX Spark 运行手册

闭环使用三个终端，分别启动 Spark 推理服务、Ubuntu ROS 2 桥接和 LIBERO。三端选择同一份实验配置。启动前确认 `transport.spark.host` 是 Ubuntu 能访问的 Spark 地址，`bind_host` 是 Spark 本机可绑定的地址。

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

### Qwen 选择技能并观察执行

三个启动终端都设置 `CFG="$PWD/config/closed_loop_qwen_agent.yaml"`，沿用上面的启动命令。编辑 `libero.agent_goal` 设置用户原话，`libero.task_id` 单独选择仿真场景和成功条件。每次实验使用独立的 `experiment.name`。

执行中，Ubuntu 根据待执行动作数和策略补块状态决定何时发送视觉监控。默认阈值 0 沿用立即发送；正阈值默认同时要求补块已回复。实验可显式设置 `libero.qwen_defer_during_refill` 独立控制这个条件，一旦显式配置，各组都使用单待发槽、最多一个在途视觉请求和派发时采图。更新的周期请求覆盖旧待发项；已运行请求自然结束。用 `dispatch_step - scheduled_step` 查看调度延后，`reply_step - capture_step` 查看图像滞后。终帧单独保存，episode 结果写入 Ubuntu 的 `terminal_outbox`，Spark 在 `terminal_events` 持久化后才确认；未收到匹配 ACK 的事件保留为 `.pending`，使用同一实验目录重启时重试，再开始下一局。[固定负载消融](../runs/task10/arbiter_sweep_r1/README.md) · [30 局在线调度对照](../runs/task10/arbiter_online_sweep_r1/README.md) · [禁止开炉指令与规则兜底闭环实验](../runs/task8/prohibition_guard_r2/README.md)

Ubuntu 开局发送用户目标、主相机和腕相机图像。Spark 上的 Qwen 从共享技能表选择一个技能，再单独核对拟执行动作、物体与目的地是否符合用户目标。核对通过后回复带理由的 START，未通过时回复 ABORT。Ubuntu 校验回复后将对应英文指令交给 SmolVLA，后续由动作队列异步执行。没有匹配技能时，ABORT 结束本轮运行。任务 0 可测试“拉开中间那层抽屉”，任务 3 可测试“把桌上的碗收进柜子最上面的抽屉”。

执行期间，Qwen 按 `agent_capture_every` 读取第三视角，判断选中技能对应的抽屉开合。两张相邻采图均回答 open 时记录阶段事件，SmolVLA 继续当前技能。Ubuntu 的实验目录保存 `agent_decisions.csv` 和 `libero.csv`，其 `camera_agent_*` 子目录保存逐帧回答和触发时生成的 `phases.csv`。[示例配置](../config/closed_loop_qwen_agent.yaml) · [共享技能表](../shared/edgevla_runtime/edgevla_runtime/skills.py)

### SmolVLA PyTorch 闭环

十个固定初态的成功数、RTT、动作覆盖及队列等待见 [Task 6 基线报告](../experiments/smolvla_baseline/README.md)。

三个终端均使用 `CFG="$PWD/config/closed_loop_smolvla.yaml"`，启动顺序和命令与上节相同。Spark 环境需要 LeRobot 的 SmolVLA 依赖，并能读取 checkpoint 和配套 tokenizer。Spark 加载 `lerobot/smolvla_libero` 后打印模型预测长度和本轮执行步数。任务、初态和 seed 由本次 YAML 决定。检查 READY 中的 `policy=smolvla backend=pytorch` 和 Spark 首帧的英文任务指令。

`policy.n_action_steps: 10` 表示 Spark 返回 10 步动作。Ubuntu 每个控制周期检查剩余步数与最近收到的完整动作块长度之比。默认 `refill_fraction: 0.7`，10 步块剩 6 步时首次低于阈值。如果当前机械臂关节位置与上次请求的欧氏距离小于 `joint_distance_threshold`，会跳过近似重复观测。空队列会绕过相似度过滤。每次只跟踪一个请求，等待期间继续执行已有动作；队列耗尽时暂停仿真步进。每步间隔由 `timing.action_hz` 决定。[SmolVLA 论文 §3.3](https://arxiv.org/html/2506.01844v1#S3.SS3)

收到匹配回复后，Ubuntu 按请求后已执行的仿真步数跳过新块的过期前缀，对同一步的旧、新动作取等权平均，并追加新块尾部。日志中的 `elapsed_steps` 是推理往返期间实际执行的步数，`overlap` 是参与融合的步数。关节距离阈值 0.001 和等权平均是本项目的实现选择。日志路径由 `metrics.directory` 和 `experiment.name` 决定。

Ubuntu 在每局结束或 Ctrl+C 时，将 SmolVLA 指标追加到本次实验目录：

| 文件 | 每行记录 |
|---|---|
| `libero_replies.csv` | 一个匹配回复。`elapsed_steps = reply_step - request_step` 是推理往返期间推进的仿真步数，`overlap` 是合并时重叠的动作步数。 |
| `libero_waits.csv` | 一个 episode。`startup_wait_ms` 单列首次取不到动作到首次可执行动作的等待。`underflow_count` 和 `underflow_wait_ms` 记录之后连续空队列区间的次数和总墙钟毫秒数。Ctrl+C 会计入当前尚未结束的等待，并标记 `status=interrupted`。 |

正常结束（含达到步数上限）记为 `finished`，任务成功与否查看同局的 `libero.csv`。等待时间使用 Ubuntu 控制循环的单调时钟，在恢复执行的控制周期结束计时。

#### Qwen 在线观察中间抽屉

三端使用同一份 `config/closed_loop_smolvla.yaml`。`libero.qwen_observer: true` 让 Spark 加载 Qwen，Ubuntu 按 `libero.agent_capture_every` 将落盘的同一张 JPEG 发送到已有控制端口。SmolVLA 继续读取原来的双相机观测和任务指令。Qwen 的回答只写日志。首轮配对实验使用相同初态、seed 和采图间隔，两局分别设置 `qwen_observer: false` 和 `true`，各用独立的 `experiment.name`，每轮重启三端。

Ubuntu 的 `camera_agent_*/qwen_observations.csv` 记录每次采图的请求 ID、原图文件名、采图及收到回复时的 episode/step、原始回答、Spark 处理 JPEG 到取得文本的 `decision_ms` 和 Ubuntu 从发送到取回结果的 `rtt_ms`。`status=ok` 表示拿到了回答；`busy`、`not_sent_busy`、`timeout`、`disabled` 和 `error` 单独计数。按文件名与同目录 `frames.csv` 合并后即可对照抽屉关节位置。最后一个 episode 的计时结束后，runner 最多等待剩余请求的超时时间收齐结果。对比两局的 `robot.csv` 中动作 RTT 的 P50/P95/P99，以及 `libero_waits.csv` 中的启动等待和运行中队列耗尽次数、总时长。

### ACT 双输出 TensorRT 闭环（与 PyTorch 配对）

两台机器使用仓库内的 [TensorRT 闭环配置](../config/closed_loop_trt.yaml)，实验名为 `closed_loop_trt_init00`。以下是该配置的 `policy` 段中与 engine 选择相关的两项。路径相对 YAML 所在目录解析，只有 Spark 需要本机的 plan 文件。若 YAML 位于 `spark_inference/edgevla_client/config/`，对应相对路径为 `../../runs/task4/trt_fp16_debug/act_task0_fp16_softmax_only.plan`。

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

重复实验时把实验名和文件名改为 `r2` 等新编号。复用同一输出目录会使 Spark 覆盖原 CSV，而 Ubuntu 两个进程会追加记录。更多协议细节见[运行配置与 READY 握手](../docs/runtime-config.md)。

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

**已有实测（benchmark_r1）**。DGX Spark 的 NVIDIA GB10，ACT PyTorch FP32，PyTorch 2.14.1+cu130、LeRobot 0.7.1。100 次预热后，对 20 条固定样本各测量 50 次。下表从 1000 行正式记录计算，单位为 ms。[实验 manifest](../spark_inference/runs/task2/benchmark_r1/manifest.json) · [逐次计时 CSV](../spark_inference/runs/task2/benchmark_r1/iterations.csv)

| 指标 | 计时范围 | P50 | P95 | P99 |
|---|---|---:|---:|---:|
| `observation_decode_ms` | 内存中的 Protobuf → 解码的 RGB 和状态 | 0.351 | 0.412 | 0.424 |
| **`policy_pipeline_ms`** | **解码后的观测 → 预处理、模型、后处理 → CPU 动作** | **7.985** | **9.158** | **9.695** |
| `total_ms` | 同一轮的解码和动作管线合计 | 8.346 | 9.520 | 10.017 |

#### ACT TensorRT 配对复测

使用 [Task 4 构建与验证流程](../spark_inference/runs/task4/readme.md) 中的双输出 engine，按相同样本和 checkpoint 复核后处理动作。两组都设置 `NVIDIA_TF32_OVERRIDE=0`，预热 100 次后测 1000 次。按 manifest 核对配置、样本摘要和硬件。Task 2 的 7.985 ms 来自另一轮实验。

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
