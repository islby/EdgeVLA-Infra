# Ubuntu 与 Spark 共用运行配置

编辑仓库根目录的 `config/runtime.yaml`。两台机器分别部署同一份 YAML 和 `shared/edgevla_runtime` 包，并在自己的文件系统中记录 metrics。启动时比较日志中的 SHA-256 即可核对配置。相对输出路径从 YAML 的真实路径解析，默认是 `runs/baseline/{robot,libero,spark}.csv`。每次独立实验使用新的 `experiment.name`，避免把多轮结果写入同一个目录。

## Ubuntu 启动

从仓库根目录运行。colcon 构建 panda_mock 时会一起安装共享 Python 配置模块。

```bash
source /opt/ros/humble/setup.bash
(cd robotlab_ws && colcon build --symlink-install --packages-select panda_mock)
source robotlab_ws/install/setup.bash
ros2 launch panda_mock bringup.launch.py config:="$PWD/config/runtime.yaml"
```

在另一个终端激活已有 LIBERO 环境，从仓库根目录运行以下命令。原来的轮数、步数、GUI 等命令行参数现在从 YAML 读取。

```bash
python -m pip install -e ./shared/edgevla_runtime -e ./libero_ws
python -m libero_simulator.simulator_runner --config "$PWD/config/runtime.yaml"
```

`timing.action_hz` 控制 LIBERO 主循环的墙钟节奏，也决定动作消息里的 `action_step_ns`。C++ 会拒绝周期不匹配的动作。仿真内部的物理步长、checkpoint 训练时的动作频率和 ros2_control 的 100 Hz 属于独立设置。跨机联调时对照两端配置摘要，确保动作周期一致。

## Spark 启动

在已有 torch 和 LeRobot 的 Spark 推理环境中，从仓库根目录执行：

```bash
python -m pip install -e ./shared/edgevla_runtime -e ./spark_inference
python -m edgevla_client.main --config "$PWD/config/runtime.yaml"
```

`read_spark_config()` 校验配置并保存实验快照。目前支持 ACT / PyTorch。
服务加载 checkpoint 后，按 `policy.warmup_count` 预热，再绑定 ZMQ 端口。
预热使用配置的相机尺寸和设备，不计入 CSV。每次正式回复的
`ActionChunk.action_step_ns` 由 `timing.action_hz` 派生。

## READY 握手

两台机器同步代码与 YAML 后，重新构建并加载 Ubuntu 工作区。启动顺序任意。控制通道为
`transport.spark.ready_port`（5554，REQ/ROUTER，同时可用于规则 Agent 决策），数据通道为 `port`（5555，DEALER/ROUTER）。
默认启动预热 1 次，可按模型和实验调整。模型加载、预热、数据 socket 绑定全部完成后，
Spark 才响应 Hello。Ubuntu 每 500 ms 探测一次，校验 Ready 中的 session、policy、backend
和动作周期，成功后打印 `READY session=...`。两端日志中的 session 应一致。

桥接等待时持续消费并丢弃 LIBERO 观测。连续 2 秒没有有效回复会关闭转发。
新 Spark 进程产生新的 session，桥接切换时清理待匹配的 RTT 和积压观测。
数据通道的两帧依次是 session 和原始 Protobuf payload，两个方向相同；
旧客户端和只监听 5555 的模拟服务需要升级。READY 控制的是桥接转发，
LIBERO 自身的仿真步数和 episode 计时仍从模拟器启动时开始。
