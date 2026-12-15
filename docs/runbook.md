# Ubuntu + DGX Spark 运行手册

[分支首页](../README.md) · [ACT 基准测试与采样](../spark_inference/runs/task2/benchmark.md)

当前闭环使用三个终端。Spark 运行 ACT 推理服务，Ubuntu 上的 ROS 2 桥接节点负责转发，LIBERO 产生观测并执行动作。两台机器使用同一版本的 [runtime.yaml](../config/runtime.yaml)。先确认 `transport.spark.host` 是 Ubuntu 能访问的 Spark 地址，`bind_host` 是 Spark 本机可绑定的地址。默认握手端口为 5554，数据端口为 5555。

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

重复实验时把实验名和文件名改为 `r2` 等新编号。复用同一输出目录会使 Spark 覆盖原 CSV，而 Ubuntu 两个进程会追加记录。更多协议细节见[运行配置与 READY 握手](runtime-config.md)。

## 实验架构

<img width="760" height="1071" alt="框架" src="https://github.com/user-attachments/assets/88128542-91f4-459c-8cf2-242863844e91" />
