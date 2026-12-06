# Task 7 · 规则 Agent 与 SmolVLA 的启动握手

Ubuntu 的 LIBERO runner 已能在每局开始时请求高层决策，收到匹配的 `START(open_middle_drawer)` 后才发送第一条策略观测。Spark 上的规则根据任务文本和执行状态选技能，随后由 SmolVLA 执行。首局跨机验证使用 `libero_goal / task_id=0 / init_state_id=0 / seed=0`。

## 接口与端口

- **5554 控制通道。** Spark 的 ROUTER 同时接收 C++ 桥接的 `Hello` 和 runner 的两帧消息 `[agent.v1, AgentRequest]`。控制线程负责收发，Agent 工作线程计算决策。因此等待决策期间仍能回复 READY。5555 继续传输策略观测与动作块。[Spark 服务](../../spark_inference/edgevla_client/transport/ZmqPolicyServer.py)
- **请求与回复。** `AgentRequest.task_instruction` 保存整局目标，`active_skill_id` 表示当前技能，首次请求为空。`AgentDecision.skill_id` 指定启动技能，`request_id` 回填请求的 `header.message_id`。Ubuntu 客户端核对 ID、命令与本地技能表后才接受 START。[协议](../../robotlab_ws/protocol/proto/agent.proto) · [AgentClient](../../libero_ws/libero_simulator/agent_client.py)
- **超时。** READY 有效期为 2 秒。Agent 决策有独立的截止时间，runner 通过 `--rule-agent` 启用，`--agent-timeout-s` 默认 5 秒。等待首次 START 时控制循环继续轮询，仿真等待；决策超时后本次 runner 退出。[控制循环](../../libero_ws/libero_simulator/simulator_runner.py)

## 验收记录

| 场景 | 结果与依据 |
|---|---|
| 跨机正常启动 | runner 收到与请求 1 匹配的 START。单局 137 步成功，最终奖励 1.0，墙钟 13.99 秒。[episode CSV](../agent_smolvla_async_goal0_init0_seed0_r1/libero.csv) |
| 跨机决策超时 | 实验者在终端确认 Spark 规则延迟 3 秒、Ubuntu 的 1 秒决策期限触发，期间桥接 READY 保持有效。该轮 episode 和桥接 RTT 文件均只有表头。CSV 只能佐证未记录完成局或匹配的策略回复。[episode CSV](../agent_smolvla_timeout3s_goal0_init0_seed0_r1/libero.csv) · [桥接 CSV](../agent_smolvla_timeout3s_goal0_init0_seed0_r1/robot.csv) |
| 迟到回复隔离 | 本机真实 REQ 与可控 ROUTER 覆盖同局新 attempt、跨 episode 两种情况。请求 2 发出后才送达请求 1 的 START，客户端继续等待，直到收到请求 2 的匹配回复。线上超时退出与这里主动发起新请求是两个独立场景。[客户端测试](../../libero_ws/tests/test_agent_client.py) |
| READY 兼容性 | 本机覆盖 Agent 决策挂起期间的 READY 回复，以及 C++ 桥接的会话重连和动作往返。[并发测试](../../spark_inference/tests/test_agent_control.py) · [桥接测试](../../spark_inference/tests/test_runtime_ready.py) |

沿用原 SmolVLA Spark 服务与 ROS 桥接的启动方式。Ubuntu 激活 LIBERO 环境后，在原 runner 命令末尾追加 `--rule-agent`。Task 8 将用配对图像验证高层的视觉技能选择；第二技能的动作执行与同局技能切换仍待验证。
