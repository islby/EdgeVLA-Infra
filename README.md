# Embodied-AI-Infra-Journey
这是一个从底层 C++ 并发、Linux 网络，到 ROS 2 机器人控制，再到 VLA 模型 TensorRT 部署的完整技术沉淀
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
