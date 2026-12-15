# 闭环通信与 C++ 桥接

[分支首页](../README.md) · [运行手册](runbook.md)

Ubuntu 上的 LIBERO 采集双相机图像、机器人状态和任务指令。ROS 2 节点 `traj_bridge` 在独立的 C++ 网络线程中通过 ZeroMQ 转发 Protobuf 消息。DGX Spark 加载配置指定的策略，将预测和后处理得到的动作块发回 Ubuntu。

| 通道 | 连接方式 | 用途 |
|---|---|---|
| Ubuntu 本机观测 | LIBERO PUB → 桥接 SUB，IPC | LIBERO 发布 `RobotObservation` |
| Ubuntu 本机动作 | 桥接 PUB → LIBERO SUB，IPC | 桥接发布已校验的 `ActionChunk` |
| 跨机控制 | 桥接和 LIBERO 各自以 REQ 连接 Spark ROUTER，默认 TCP 5554 | 桥接交换 `Hello/Ready`，启用规则 Agent 的 runner 交换 `AgentRequest/AgentDecision` |
| 跨机推理 | 桥接 DEALER ↔ Spark ROUTER，默认 TCP 5555 | 在当前会话中发送观测、接收动作块 |

两个 IPC 端点均由 C++ 桥接绑定，LIBERO 主动连接。两个 TCP 端口均由 Spark 绑定，桥接主动连接。地址、端口和动作频率由两端共用的 YAML 指定。[默认配置](../config/runtime.yaml) · [C++ ZeroMQ 实现](../robotlab_ws/src/panda_mock/src/transport/zmq_client.cpp)

**握手与重连。** Spark 加载模型并完成配置的预热后提供 READY 服务。桥接每 500 ms 发送一次协议版本为 1 的 `Hello`，收到非空 `session_id` 且策略名、backend、动作周期都匹配的 `Ready` 后开始转发。每次匹配续期 2 秒。到期后暂停向 Spark 转发。进入新会话时，桥接清空待匹配的观测 ID，并丢弃 IPC 中积压的观测。[握手实现](../spark_inference/edgevla_client/transport/ZmqPolicyServer.py) · [桥接主循环](../robotlab_ws/src/panda_mock/src/ros2/traj_bridge.cpp)

**规则 Agent 单技能验证。** 启动 SmolVLA 的 Spark 服务和 ROS 桥接后，使用 `config/closed_loop_smolvla.yaml` 启动 runner。其 `libero.rule_agent: true` 启用规则 Agent，`init_state_id` 和 `seed` 选择初态。

`libero.agent_capture_every: 10` 在第 0 步、每 10 步和终帧保存 Ubuntu 本地第三视角，设为 `null` 可关闭采集。命令行显式参数优先于 YAML（如 `--no-rule-agent`），有效配置保存在 `config.libero.yaml`。每局首次策略观测等待匹配的 `START(open_middle_drawer)`。规则支持的任务文本为 `open the middle drawer of the cabinet`。决策超时由 `libero.agent_timeout_s` 指定，默认 5 秒。出现超时、拒绝或未知技能时 runner 终止本次运行。Agent 工作线程计算决策期间，Spark 控制线程继续响应 READY。

**转发与计时。** 桥接成功发送观测后，按观测 ID 记录发送时间。收到一批积压的动作回复时，先过滤旧会话，只处理本轮最后收到的当前会话回复。匹配到 `observation_id` 后记录 `robot.csv` 的 `rtt_ms`，再校验动作块并发布给 LIBERO。这个 RTT 包含跨机收发、排队和 Spark 处理时间，终点在 LIBERO 执行动作之前。

**动作校验与超时。** 桥接要求每步 7 维、步数在 `1..robot.max_chunk_horizon` 内、元素数与形状相符、数值有限，且 `action_step_ns` 与配置一致。ROS 定时器检查两端看门狗。Spark 回复超时时，每次超时事件请求网络线程发送一次单步全零动作。LIBERO 观测超时时记录限频告警。

**执行与重新规划。** 何时发送下一帧由 LIBERO runner 决定。ACT 可以在执行已有动作时发送新观测，并融合重叠的动作块。SmolVLA 在动作队列低于阈值时提前请求，等待期间继续消费已有动作，按实际执行步数对齐并合并回复。两种方式共用上述通道，C++ 桥接收到观测即可在有效会话内转发，无须等待上一块执行完成。[LIBERO 控制循环](../libero_ws/libero_simulator/simulator_runner.py)
