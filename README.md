# SmolVLA 双机闭环推理与调度

Ubuntu 上的 LIBERO 仿真机械臂要把黑碗放进上层抽屉。DGX Spark 上的 SmolVLA 负责生成动作，Qwen2.5-VL-3B 定期看图检查进度。两个模型共用一张 GPU 时，**怎样让机械臂及时拿到下一段动作，同时让 Qwen 跟得上执行进度？**

在 40 局双机对照中，保持 Qwen 监控请求立即派发，只将 SmolVLA 的单步动作专家换成 TensorRT，策略往返延迟 **P99 从 346.07 ms 降至 174.90 ms（−49.5%）**。两组都在相同的 7 个初态完成任务，监控滞后 P95 均为 5 个控制步。

[实验分支导航](#实验分支导航) · [复算已有结果](#复算已有结果) · [双机启动](#双机启动) · [完整实验报告](docs/experiments.md) · [通信协议与技能交接](docs/bridge-and-agent.md)

## 动作如何连续执行

[![SmolVLA 双机闭环、监控调度与动作块融合示例](docs/smolvla-architecture.png)](docs/smolvla-architecture.svg)

图中端口采用 [Task 13 实验配置](runs/task13/smol_online_r1/configs.py)，常规配置使用 5555 / 5554。运行时，[Ubuntu 监控调度器](libero_ws/libero_simulator/drawer_observer.py)决定何时发送第三视角图像。[Spark 策略推理](runs/task13/smol_online_r1/serve.py)与 [Qwen 视觉监控](spark_inference/edgevla_client/main.py)使用不同的 CUDA 流，共享同一张 GPU。

仿真目标频率为 10 Hz，每步预算 100 ms。一次策略请求可能跨越多个控制步，因此 [SmolVLA](spark_inference/edgevla_client/policies/smolvla_policy.py) 每次返回 10 步动作。

1. **提前请求。** [执行器](libero_ws/libero_simulator/action_executor/prefix_executor.py)在队列剩 6 步时首次低于 70% 阈值，会检查关节位置变化，过滤近似重复的观测。
2. **边等边执行。** [C++ 桥](robotlab_ws/src/panda_mock/src/ros2/traj_bridge.cpp)通过 ZeroMQ 和 Protobuf 收发数据并校验回复。等待期间继续执行旧动作，收到新块后裁掉过期前缀，平均融合重叠动作，再追加剩余部分。
3. **单独记录停顿。** 队列耗尽时暂停仿真步进。首块等待和运行中耗尽等待分开统计。因此，单次往返超过 100 ms 仍可能连续执行。

## 换推理后端，还是推迟监控？

固定 LIBERO goal 3、初态 0–9、seed 0，每局最多 500 步。每个初态轮换运行四种组合。Qwen 每 10 步计划观察一次。「等补块」仅在策略请求尚未返回时推迟新监控，已开始的监控继续运行。

| 单步动作专家 | Qwen 派发时机 | 策略 RTT P99 | 监控滞后 P95 | 成功局数 |
|---|---|---:|---:|---:|
| PyTorch | 立即 | 346.07 ms | 5 步 | 7/10 |
| TensorRT | 立即 | **174.90 ms** | 5 步 | 7/10 |
| PyTorch | 等补块 | 272.53 ms | 7 步 | 6/10 |
| TensorRT | 等补块 | 170.97 ms | 6 步 | 6/10 |

策略 RTT 从桥接提交观测计到解析并匹配动作回复，按组汇总所有回复，较长的局权重更高。监控滞后从计划观察时刻计到收到回答。

**对这组负载，优先换动作专家。** 使用 TensorRT 后，再推迟监控只让策略 P99 缩短约 4 ms，监控滞后 P95 却多了 1 步。两种后端在推迟监控后都失去了初态 8 的成功记录。每个组合在每个初态只跑了一局，无法据此判断超时原因或推断普遍成功率。

[40 局实验设计](runs/task13/smol_online_r1/README.md) · [逐局记录](runs/task13/smol_online_r1/records.json) · [分组与配对统计](runs/task13/smol_online_r1/summary.json)

### 为什么选用 TensorRT `plain`

[分阶段计时](runs/task11/smol_profile_r1/README.md)显示，SmolVLA 采样时要调用动作专家 10 次，累计耗时中位数为 78.88 ms。项目只用 TensorRT 编译单步速度场计算，视觉语言前缀、Euler 更新和前后处理仍由 PyTorch 完成。

在 40 帧固定观测与噪声下，`plain` 将本地推理管线 P50 从 **103.66 ms 降至 48.83 ms（2.12×）**，40 帧全部通过数值检查。提前计算交叉注意力 K/V 的 `projected` 更快（46.86 ms），但有一帧的完整动作相对 L2 误差超过 1%，因此未进入双机对照。这里的计时不含网络传输。[四组离线消融](runs/task12/smol_ablation_r1/README.md) · [逐帧误差](runs/task12/smol_ablation_r1/gate.json)

## 复算已有结果

只需 Python 3 和 NumPy，无需 GPU、模型权重或仿真环境。在仓库根目录运行以下命令，两个脚本会分别重写所在目录的 `summary.json`。

```bash
python -X utf8 runs/task12/smol_ablation_r1/score.py
python -X utf8 runs/task13/smol_online_r1/score.py
```

在[离线汇总](runs/task12/smol_ablation_r1/summary.json)中比较 `base` 和 `plain` 的 `p50`。在[在线汇总](runs/task13/smol_online_r1/summary.json)中比较 `groups` 下 `base_immediate` 和 `plain_immediate` 的 `pooled.p99`，再核对 `success_ids`。

## 双机启动

1. 按[运行手册](docs/runbook.md)准备 Ubuntu 的 LIBERO、ROS 2 Humble 和 Spark 的 PyTorch、LeRobot 环境。模型权重与 TensorRT 引擎需另行准备。若使用 ZIP 解压目录，手册中的 `git rev-parse` 命令可替换为直接进入项目根目录。
2. 两机使用同一份 [SmolVLA 配置](config/closed_loop_smolvla.yaml)，修改 `transport.spark.host` 和实验名。按[配置说明](docs/runtime-config.md)核对任务和初态。
3. 启动 Spark 策略服务和 Ubuntu ROS 桥，确认两端打印相同的 `READY session=...`，再启动 [LIBERO 仿真](libero_ws/libero_simulator/simulator_runner.py)。[三端命令与检查项](docs/runbook.md#smolvla-pytorch-闭环)

常规入口使用 PyTorch。复现上表需要先[构建 plain.plan](runs/task12/smol_ablation_r1/README.md)，再按照[双机实验步骤](runs/task13/smol_online_r1/README.md)启动独立服务。以首帧日志 `ACTIVE base` 或 `ACTIVE plain` 确认实际专家。

## 其他实验

- [ACT 推理加速](spark_inference/runs/task4/readme.md)记录了 FP16 大幅偏差的定位过程，以及双输出引擎在固定观测下的 6.45× 离线加速。
- [30 局 PyTorch 调度对照](runs/task10/arbiter_online_sweep_r1/README.md)比较立即派发、等待补块和增加队列余量门槛三种策略。
- [Qwen 规划与禁止条件校验](runs/task8/prohibition_guard_r2/README.md)展示了规则如何减少违规、增加拒绝，以及哪些否定表达仍能绕过检查。
- [双抽屉技能交接](docs/bridge-and-agent.md)记录了指令切换成功后，机械臂仍未能从交接姿态完成放碗的案例。

## 实验分支导航

各分支保留了不同阶段的代码和运行说明。复现某项实验时，请使用对应分支的配置和脚本。

| 实验主题 | 分支 | 主要内容 |
|---|---|---|
| 双机闭环延迟实验 | [`experiment/latency-curve`](https://github.com/islby/Embodied-AI-Infra-Journey/tree/experiment/latency-curve) | 注入 0–150 ms 延迟，比较任务成功率和动作回复延迟 |
| ACT TensorRT 推理优化 | [`add/ACT_tensorRT_Backend`](https://github.com/islby/Embodied-AI-Infra-Journey/tree/add/ACT_tensorRT_Backend) | 对照 PyTorch 与 TensorRT，定位 FP16 动作偏差 |
| SmolVLA 异步动作执行 | [`add/SmolVLA`](https://github.com/islby/Embodied-AI-Infra-Journey/tree/add/SmolVLA) | 提前请求动作块，裁剪过期动作并融合重叠部分 |
| Qwen 技能规划与执行监控 | [`add/Qwen-VL_agent`](https://github.com/islby/Embodied-AI-Infra-Journey/tree/add/Qwen-VL_agent) | 检查中文指令解析、技能交接和第三视角监控 |
| 共享 GPU 推理与调度 | `main`（当前） | 比较动作专家后端与监控派发时机对策略 RTT 的影响 |
