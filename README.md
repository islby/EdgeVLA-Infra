# Embodied-AI-Infra-Journey · SmolVLA 异步动作执行

在 Ubuntu 上运行 LIBERO 仿真与 ROS 2 桥接，在 NVIDIA DGX Spark 上运行策略推理，构成双机控制闭环。

> 当前分支 `add/SmolVLA` 保留了这一阶段的实验实现。[返回 main 查看最新架构与实验结果](https://github.com/islby/Embodied-AI-Infra-Journey/tree/main)

## 等待推理时如何保持动作连续？

[SmolVLA](spark_inference/edgevla_client/policies/smolvla_policy.py) 每次返回 10 步动作。[执行器](libero_ws/libero_simulator/action_executor/prefix_executor.py)在队列剩余低于 7 步时检查关节位移，按需提前请求下一块。每次只允许一个请求在途，等待时继续执行已有动作。

以[队列测试](libero_ws/tests/test_prefix_executor.py)为例，发出请求时还剩 6 步，等待期间执行了 2 步。新块到达后，执行器裁去前 2 步，将接下来的 4 步与旧动作等权融合，再追加 4 步，队列最终剩 8 步。

## 10 局闭环结果

LIBERO Goal 任务 0，初态 0–9，seed 0，每个初态统计一局正常结束的记录（含超时）。初态 4 的日志还包含一次第 107 步中断的运行，未计入统计。**9/10 局成功**。首块等待单独统计，运行中只有初态 4 出现一次队列耗尽，等待 100.942 ms。该局在第 500 步超时，单局记录无法确定超时原因。

[初态 4 任务结果](runs/smolvla_async_goal0_init4_seed0_r1/libero.csv) · [等待记录](runs/smolvla_async_goal0_init4_seed0_r1/libero_waits.csv) · [逐次补块记录](runs/smolvla_async_goal0_init4_seed0_r1/libero_replies.csv)

## 快速复现

两机使用 [SmolVLA 配置](config/closed_loop_smolvla.yaml)，按[运行手册](docs/runbook.md#smolvla-pytorch-闭环)启动三端。复跑单局时对齐任务、初态和种子，检查回复中的 `elapsed_steps` 与 `overlap`。[通信协议与计时边界](docs/bridge-and-agent.md)
