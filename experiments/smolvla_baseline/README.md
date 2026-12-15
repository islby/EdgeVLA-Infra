# Task 6 · SmolVLA System 1 远程闭环基线

在 LIBERO-Goal task 0「打开柜子中间的抽屉」上，Ubuntu 与 Spark 的异步闭环在固定初态 0–9 中成功 **9/10**。初态 4 达到 500 步上限。当前以这组数据作为后续引入 System 2 前的远程基线。官方本地执行路径在同一组初态上的配对回归已暂缓，原计划的 10 个百分点差异门槛尚待验证。

## 配置与执行路径

| 项目 | 本轮设置 |
|---|---|
| 模型 | `lerobot/smolvla_libero`，PyTorch / CUDA。Spark 单帧检查确认的 revision 为 `1611e7bf8e0769ca05e39c7604fdee32a96dd82d`；各局 YAML 记录的是 Hub 名称。 |
| 观测和动作 | 主相机和腕部相机各 256 × 256 RGB，8 维状态，真实任务文本。使用 checkpoint 的前后处理器，预测 50 步，每次返回前 10 步，每步 7 维。 |
| 环境 | `libero_goal`，`task_id=0`，每个初态一次，`seed=0`，单局上限 500 步。 |
| 时序 | Ubuntu 控制周期 100 ms，Spark 预热 1 次，人工延迟 0 ms。补块阈值 0.7，关节距离阈值 0.001。 |

Ubuntu 在 10 步队列剩余少于 7 步且关节位置变化达到阈值时发送新观测。队列为空时跳过相似度过滤。等待回复期间继续执行已有动作。新块到达后，按已执行步数裁去过期前缀，对齐的重叠动作取等权平均，再追加尾部。episode reset 时清除队列和待匹配请求。[Ubuntu 执行器](../../libero_ws/libero_simulator/action_executor/prefix_executor.py) · [Spark 策略](../../spark_inference/edgevla_client/policies/smolvla_policy.py) · [三端启动方法](../../docs/runbook.md#smolvla-pytorch-闭环)

## 十个固定初态

每行链接指向该次运行的配置快照、episode 结果、动作回复、RTT 和等待记录。

| 初态 | 成功 | 执行步数 | 初态 | 成功 | 执行步数 |
|---:|:---:|---:|---:|:---:|---:|
| [0](../../runs/smolvla_async_goal0_init0_seed0_r1/) | 是 | 137 | [5](../../runs/smolvla_async_goal0_init5_seed0_r1/) | 是 | 120 |
| [1](../../runs/smolvla_async_goal0_init1_seed0_r1/) | 是 | 167 | [6](../../runs/smolvla_async_goal0_init6_seed0_r1/) | 是 | 121 |
| [2](../../runs/smolvla_async_goal0_init2_seed0_r1/) | 是 | 117 | [7](../../runs/smolvla_async_goal0_init7_seed0_r1/) | 是 | 123 |
| [3](../../runs/smolvla_async_goal0_init3_seed0_r1/) | 是 | 127 | [8](../../runs/smolvla_async_goal0_init8_seed0_r1/) | 是 | 134 |
| [4](../../runs/smolvla_async_goal0_init4_seed0_r1/) | 否 | 500 | [9](../../runs/smolvla_async_goal0_init9_seed0_r1/) | 是 | 124 |

## 时序结果与统计口径

- **桥接 RTT**。将每个正式 episode 的 `libero_replies.csv` 与同轮 `robot.csv` 按 `obs_id` 匹配，去掉每局首块，得到 403 个稳态回复。合并样本计算 P50 **111.34 ms**、P95 **118.85 ms**、P99 **154.58 ms**。计时从 C++ 发出观测到收到对应回复，包含通信与 Spark 处理。
- **推理与执行重叠**。403 个稳态回复中，402 次往返期间仿真推进 2 步，1 次推进 1 步。这里读取 `elapsed_steps`；CSV 中的 `overlap` 单独表示合并时参与融合的动作步数。
- **动作覆盖**。对连续匹配的请求，用最近完整块长度 10 减去两次 `request_step` 之差，重建本组数据的请求时队列余量。397/403 次剩余 6 步，相当于 600 ms。这项是从日志推算的值。
- **队列耗尽**。按 `libero_waits.csv` 中的 `finished` 行汇总，各局首块等待单列。正式十局只有初态 4 出现 1 次运行中耗尽，共 **100.942 ms**。这一次等待与单局失败之间的因果关系尚未确定。

初态 4 目录还包含一次在 107 步手动中断的尝试。成功数、步数和等待统计采用随后完成的 500 步 episode，逐回复记录按重新从 1 开始的观测 ID 分段。初态 9 的首块等待为 51.48 秒，随后 124 步成功、运行中耗尽为零。旧 `closed_loop_smolvla_r1` 目录包含多次追加的实验，未纳入本组。[初态 4 等待明细](../../runs/smolvla_async_goal0_init4_seed0_r1/libero_waits.csv) · [初态 9 等待明细](../../runs/smolvla_async_goal0_init9_seed0_r1/libero_waits.csv)

## 向 Task 7 交接

System 1 已能独立完成从任务文本和双相机观测到动作执行、结束和 reset 的闭环。Task 7 将在端口 5556 增加事件驱动的 AgentClient，首先用模拟服务验证超时期间控制循环可继续运行，以及旧 episode 或旧 attempt 的回复会被拒绝。当前协议已定义请求、决策及枚举；决策与发起请求的关联规则仍需落实。Task 8 再接入 Qwen 和受限状态机。[现有 Agent 协议](../../robotlab_ws/protocol/proto/agent.proto)

后续实现将 Agent 与 READY 合并到 5554 控制端口。接口与验证结果见 [Task 7 实验记录](../../runs/task7/README.md)。
