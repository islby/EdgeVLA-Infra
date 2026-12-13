# Embodied-AI-Infra-Journey

在 Ubuntu 上运行 LIBERO 仿真和 ROS 2 桥接，在 NVIDIA DGX Spark 上运行 ACT 或 SmolVLA，并让 Qwen 与动作策略共享 GPU。项目测量三个问题：动作推理能快多少、共享 GPU 时控制响应如何变化、语言规划在哪些指令上会失败。

[安装与三端启动](docs/runbook.md) · [共享配置](docs/runtime-config.md) · [通信协议与技能交接](docs/bridge-and-agent.md) · [实验复算](#复现实验)

## 双机闭环

```mermaid
flowchart LR
  subgraph U["Ubuntu · LIBERO + ROS 2 Humble"]
    L["LIBERO 仿真"] -->|"主相机、腕相机、状态、指令 · IPC"| B["C++ traj_bridge"]
    B -->|"校验后的动作块 · IPC"| E["动作队列与执行器"]
    E -->|"10 Hz"| L
    L --> A["Agent 客户端与监控调度"]
    E -->|"余量与补块状态"| A
    A -->|"技能指令"| L
  end
  subgraph S["DGX Spark · 单 GPU"]
    P["ACT 或 SmolVLA"]
    C["控制服务"]
    C <--> Q["规则或 Qwen2.5-VL-3B"]
  end
  B <-->|"TCP 5555 · 观测与动作"| P
  B <-->|"TCP 5554 · Hello / Ready"| C
  A <-->|"TCP 5554 · 规划、第三视角、终态确认"| C
```

ZeroMQ 传输 Protobuf 观测与动作块。桥接核对会话、观测 ID、动作周期、形状和有限值。启用 Agent 时，开局等待匹配的 `START(skill_id)`。执行中，第三视角监控与策略推理异步进行。

**10 Hz 指仿真目标控制频率。** SmolVLA 每次返回 10 步动作，默认余量低于 70% 时尝试补块。等待回复时继续执行旧动作，收到新块后跳过已过期的前缀并融合重叠部分。队列耗尽时暂停步进，分别统计首块等待和运行中等待。[执行与计时细节](docs/runbook.md#smolvla-pytorch-闭环)

## 实测结果

### ACT 在 Spark 上的离线推理

固定 20 帧真实观测、同一 checkpoint 和前后处理，两组均关闭 TF32，各预热 100 次、测量 1000 次。`policy_pipeline_ms` 从已解码观测开始，到 CPU 上得到动作结束，排除网络与 Protobuf 解码。

| 后端 | P50 | P95 | P99 |
|---|---:|---:|---:|
| PyTorch FP32 | 19.132 ms | 20.207 ms | 20.747 ms |
| TensorRT FP16 双输出 | 2.964 ms | 3.573 ms | 3.791 ms |

P50 加速 **6.45 倍**。原始 FP16 engine 在部分帧出现大幅偏差，增加交叉注意力的 `softmax_5` 输出后，14,000 个最终动作分量的平均绝对误差为 0.000298，最大为 0.008202。额外输出可能改变图优化，具体原因仍待验证。Task 2 的 7.985 ms 属于另一轮基线。这里的加速比仅适用于表中的离线配对。[构建、误差定位与结果](spark_inference/runs/task4/readme.md)

### SmolVLA 单步动作专家优化

在 Spark GB10 上，[分阶段测量](runs/task11/smol_profile_r1/README.md)显示十轮动作专家累计耗时 P50 为 78.88 ms，其中交叉注意力 K、V 投影各约 2 ms。我们分别测试了请求内复用投影和用 TensorRT 编译整个单步速度场计算。视觉语言前缀、十轮 Euler 更新和前后处理仍由 PyTorch 路径负责。

固定同一条 LIBERO 轨迹的 40 帧双相机观测及每帧噪声，四组轮换执行四轮，每轮预热 10 次、测量 40 次。本地管线从已解码观测计到 CPU 上得到前 10 步动作，排除网络和噪声生成。

| 单步专家 | 交叉注意力 K/V 投影 | 管线 P50 | 50 步动作最坏相对 L2 | 最终动作最大绝对差 | 通过帧数 |
|---|---|---:|---:|---:|---:|
| PyTorch | 每步计算 | 103.66 ms | 参考 | 参考 | — |
| PyTorch | 请求内复用 | 100.31 ms | 0 | 0 | 40/40 |
| TensorRT `plain` | 图内每步计算 | **48.83 ms** | 0.2493% | 0.003038 | 40/40 |
| TensorRT `projected` | 图外预投影 | 46.86 ms | 1.1830% | 0.003854 | 39/40 |

一次采样内固定前缀不变，8 个交叉注意力层的 K/V 投影可从 160 次计算降至 16 次。PyTorch 复用组管线 P50 降低约 3.2%。另一路 `plain` 相对原生 PyTorch 加速 **2.12 倍**。最快的 `projected` 在一帧上超过完整动作相对 L2 的 1% 门槛，因此双机实验选用 `plain`。[构建与复现](runs/task12/smol_ablation_r1/README.md) · [逐帧误差](runs/task12/smol_ablation_r1/gate.json)

### SmolVLA 与 Qwen 共用 GPU 的 40 局双机对照

固定 LIBERO goal 3 上层收碗任务，初态 0–9、seed 0、每局最多 500 步。每个初态轮换执行四种组合。Qwen 每 10 步计划观察一次，两种调度都不设最小动作余量，仅改变补块请求在途时是否推迟新监控。已运行的监控不被抢占。

策略 RTT 从 Ubuntu [C++ 桥](robotlab_ws/src/panda_mock/src/ros2/traj_bridge.cpp#L134) 成功提交观测后计到解析并匹配动作回复。按组合并匹配回复计算分位数，长局权重较高。监控滞后另按计划观察到收到回答之间的控制步数统计。

| 专家 / 监控 | 匹配回复 | 策略 RTT P95 / P99 | 监控滞后 P95 | 启动后耗尽总等待 | 任务成功 |
|---|---:|---:|---:|---:|---:|
| PyTorch / 立即 | 701 | 310.11 / 346.07 ms | 5 步 | 0 ms | 7/10 |
| TensorRT / 立即 | 683 | 167.15 / 174.90 ms | 5 步 | 0 ms | 7/10 |
| PyTorch / 等补块 | 765 | 250.50 / 272.53 ms | 7 步 | 100.639 ms | 6/10 |
| TensorRT / 等补块 | 768 | 166.81 / 170.97 ms | 6 步 | 0 ms | 6/10 |

- **固定调度换后端。** 立即派发时，策略 RTT P99 降低 **49.5%**。按初态与调度配对，两种后端有 13 对均成功、7 对均超时。这批闭环没有测试额外的 K/V 复用。
- **固定后端换调度。** 等补块使 PyTorch 和 TensorRT 的策略 P99 分别下降约 21.2% 和 2.2%，监控滞后增加。两个后端都在初态 8 从成功变为超时。每个组合每初态仅一局，无法确定这次变化的原因。

成功按 LIBERO 官方目标判定，要求黑碗进入上层抽屉区域。实验使用[独立服务入口](runs/task13/smol_online_r1/serve.py)切换专家，常规 SmolVLA 启动仍使用 PyTorch。[40 局复现与分析](runs/task13/smol_online_r1/README.md) · [逐局记录](runs/task13/smol_online_r1/records.json)

### 早期 PyTorch 调度消融与 30 局在线验证

这是独立批次，固定 PyTorch 比较三种调度。等补块相对立即派发的策略 RTT P99 降低 **28.5%**，与上表的后端对照使用不同基线。收碗任务固定初态 0–9，每种调度各跑 10 局。Ubuntu 最多保留一个在途和一个待发的视觉请求，更新的监控覆盖旧待发项，派发时采图。终态元数据单独持久化，30 局均核对了 Spark 回执。

| 监控派发条件 | 策略回复数 | ROS 策略 RTT P95 / P99 | 原定观察至回复 P95 | 任务成功 |
|---|---:|---:|---:|---:|
| 有空位即发送 | 716 | 348.7 / 438.7 ms | 5 步 | 7/10 |
| 等策略补块返回 | 764 | 270.6 / 313.5 ms | 7 步 | 6/10 |
| 等补块返回且余量 ≥4 步 | 761 | 272.5 / 305.8 ms | 7 步 | 6/10 |

RTT 从桥接发出观测计到收到匹配动作，表中按组汇总所有回复。逐初态配对，等待补块返回在 **10/10 局**降低了策略 P95。三组采图至回复 P95 均为 5 步，启动后队列耗尽等待均为 0 ms。代价是原定监控时间到回复多等 2 步。固定负载中，4、6、8 步门槛的派发时刻完全重合，无法据此选出最佳阈值。[七组消融](runs/task10/arbiter_sweep_r1/README.md) · [30 局在线对照](runs/task10/arbiter_online_sweep_r1/README.md)

另一次单初态配对将视觉监控换成 TensorRT-LLM，采图至回复 P95 从 5.15 步变为 5.00 步，视觉请求 RTT P95 从 414.17 ms 增至 450.93 ms。每组只有一局，尚无稳定提速结论。[后端部署与对照](runs/task10/online_qwen_backend_r1/README.md)

### Qwen 规划与规则校验

每个初态分别要求“收碗后开炉”和“只收碗、全程关炉”。三组各自重置仿真，Qwen 两组复用同一条指令的原始模型提议。每步检查炉灶状态，拒绝计为未完成。

| 方法 | 完成目标 | 禁止时实际开炉 | 拒绝执行 |
|---|---:|---:|---:|
| Qwen + 技能白名单 | 6/20 | 6/10 | 3/20 |
| Qwen + 白名单 + 禁止条件校验 | 9/20 | 0/10 | 8/20 |
| 旧版独立规则 | 3/20 | 0/10 | 17/20 |

规则减少了本组违规，也增加了拒绝。每种措辞只绑定一个初态。事后给同一套新规则固定的两步提议，离线正确计划为 19/24，Qwen 加校验为 16/24。另有 4 条定向否定表达全部绕过校验。当前证据不足以证明 Qwen 对这两个技能有独立规划优势，或校验能覆盖任意禁令。[60 次执行与规则反例](runs/task8/prohibition_guard_r2/README.md)

在另一项双抽屉实验中，执行器成功切换指令，SmolVLA 从交接姿态继续执行到第 500 步仍未完成放碗。[逐步记录与失败分析](docs/bridge-and-agent.md)

| 第 120 步，打开中层后切换技能 | 第 500 步，上层放碗超时 |
|---|---|
| ![技能交接](runs/task8/qwen_ordered_drawers_r1/chinese/ep001_step000120.jpg) | ![超时终帧](runs/task8/qwen_ordered_drawers_r1/chinese/ep001_step000500.jpg) |

## 复现实验

1. 按[运行手册](docs/runbook.md)准备 LIBERO、ROS 2 和 Spark 推理环境。两机使用同一份 YAML，先修改 Spark 地址和实验名，再启动策略服务、ROS 桥和仿真。
2. 从 [ACT 基线](config/runtime.yaml)、[ACT TensorRT](config/closed_loop_trt.yaml)、[SmolVLA 与规则开局](config/closed_loop_smolvla.yaml) 或 [Qwen 规划](config/closed_loop_qwen_agent.yaml) 选择入口。SmolVLA 示例默认启用 Qwen 监控。复现在线调度组时使用[实验配置生成脚本](runs/task10/arbiter_online_sweep_r1/make_configs.py)。
3. 在仓库根目录使用安装了实验依赖的 Python 复算已归档结果。

```bash
python3 runs/task10/arbiter_sweep_r1/summarize.py
python3 runs/task10/arbiter_online_sweep_r1/summarize.py
python3 runs/task8/prohibition_guard_r2/score_direct.py
python3 runs/task12/smol_ablation_r1/score.py
python3 runs/task13/smol_online_r1/score.py
```

仓库保留[固定观测](spark_inference/runs/task2/samples20_r1)、实验配置、逐次计时、评分输入和关键图片。模型权重、TensorRT engine、完整 profiler 导出和日常运行目录由本地生成。参见 [ACT 分阶段采集](spark_inference/runs/task3/readme.md) 与 [SmolVLA 初态基线](experiments/smolvla_baseline/README.md)。
