# 通信协议与双抽屉实验

## 闭环通信与 C++ 桥接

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

## 双层 Agent 实验结果：Qwen 选技能，SmolVLA 执行

Spark 上的 Qwen2.5-VL-3B-Instruct 接收用户原话，从技能表中选择英文指令。Ubuntu 的 LIBERO runner 收到 `START(skill_id)` 后，用这条指令和主、腕双相机观测向 SmolVLA 请求动作。执行中，Qwen 可以通过独立的 `camera_agent` 视角观察现场。实验跑通了跨机下发、异步观察、同一局内的两次技能下发，以及对错误完成建议的拦截。开中层和上层放碗各自有成功记录，这两个抽屉技能的两种串联顺序均未完成复合目标。[单技能配置](../config/closed_loop_qwen_agent.yaml) · [有序双技能配置](../config/closed_loop_qwen_ordered.yaml)

### 跨机执行与技能交接

| 用户目标或实验 | 实测结果 |
|---|---|
| “把桌上的碗收进柜子最上面的抽屉” | Qwen 下发上层放碗技能，SmolVLA 在 180 步完成。单独请求“拉开中间那层抽屉”在 137 步完成；“把碗送进微波炉”在第 0 步被拒绝。[开局决策与结果](../runs/task8/qwen_skill_start_r1/summary.json) |
| 先开中层，再把碗放进上层 | 第 120 步，LIBERO 确认中层已打开；runner 清除旧动作，收到第二个 `START`。到第 500 步，上层放碗仍未完成。执行期间，第 10 步采集的监控图像在第 15 步收到回答，往返约 517 ms，这期间机械臂推进了 5 步。[决策、动作与监控记录](../runs/task8/qwen_ordered_drawers_r1/README.md) |
| 保持官方机械臂初态，只改变中层开度 | 同一初态、两个策略种子，中层关闭时，上层放碗分别在 180、174 步成功。中层预开约 14.4 cm 时，上层最多只拉出 3.17、8.41 cm，两局均未抬起碗。[配对对照](../runs/task8/middle_open_control_r1/README.md) |
| 先放碗，再开中层 | 两个种子均成功放碗。精确回放到各自的放碗终态后，直接向 SmolVLA 下发开中层指令；两次续跑各 500 步，碗始终在上层，中层位移均为 0 mm。[反向组合结果](../runs/task8/reverse_drawers_r1/summary.json) |

**同一局的技能交接与结束帧**（斜前方 `camera_agent` 视角）

| 第 120 步，中层打开，交接给上层技能 | 第 500 步，上层放碗超时 |
|---|---|
| ![中层打开时的技能交接帧](../runs/task8/qwen_ordered_drawers_r1/chinese/ep001_step000120.jpg) | ![同一局第500步的结束帧](../runs/task8/qwen_ordered_drawers_r1/chinese/ep001_step000500.jpg) |

### Agent 能判断什么

**视觉监控。** 下面两张图来自一局成功的上层放碗任务。第 20 至 60 步，上层抽屉实际向外移动了 16.09 cm。盲测给 Qwen 看第 20、40、60 步三帧，只问上层是否拉出，它回答了 `UNCHANGED`。全部 25 个窗口中，有位移的 3 个全部漏报，静止的 22 个全部判对；3 个移动窗口来自同一次动作。另一轮停滞监控的 30 个窗口全部得到 `CONTINUE`，失败轨迹直到超时前也没有告警。[位移盲测](../runs/task8/qwen_top_motion_r1/README.md) · [停滞盲测](../runs/task8/qwen_stall_replay_r1/README.md)

| 第 20 步，上层关闭 | 第 60 步，上层已拉出 |
|---|---|
| ![成功轨迹第20步的上层抽屉](../runs/task8/qwen_stall_replay_r1/top_20.jpg) | ![同一轨迹第60步的上层抽屉](../runs/task8/qwen_stall_replay_r1/top_60.jpg) |

**完成判定。** 即使直接提供仿真状态，Qwen 在 4 个目标未达成的到期回放样本里仍全部建议 `FINISH`。在线复验时，第 220 步碗在上层、中层仍关闭，Spark 返回 `FINISH`；Ubuntu 按两个目标条件执行检查，记录 `decision=ABORT`、`missing=["middle_drawer_open"]` 和 `success=0`。这是 LIBERO 仿真谓词提供的保障。[离线决策对照](../runs/task8/qwen_execution_feedback_r1/README.md) · [在线判定原始日志](../runs/task8/online_completion_guard_r1/completion_guard.jsonl)

**中文指令与澄清。** 两组离线实验各有 12 个手工设计情景。单轮技能选择中，Qwen 答对 9 个，关键词规则答对 10 个。允许一次澄清时，按完整对话评分，简单规则从 4/12 提高到 10/12，Qwen 为 4/12；在收到 6 条澄清回复后，Qwen 有 4 次重复追问。当前结果支持在这个两技能接口中显式管理对话状态，并由执行器核验完成条件。大模型对更广泛请求的收益仍需独立样本验证。[单轮选择对照](../runs/task8/qwen_goal_vs_rule_r1/README.md) · [澄清对照](../runs/task8/qwen_clarification_r1/README.md)
