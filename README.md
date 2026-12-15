# Embodied-AI-Infra-Journey · Qwen 技能规划与执行监控

在 Ubuntu 上运行 LIBERO 仿真与 ROS 2 桥接，在 NVIDIA DGX Spark 上运行策略推理，构成双机控制闭环。

> 当前分支 `add/Qwen-VL_agent` 保留了这一阶段的实验实现。[返回 main 查看最新架构与实验结果](https://github.com/islby/Embodied-AI-Infra-Journey/tree/main)

## 从中文指令到技能交接

Qwen2.5-VL-3B-Instruct 从技能表中选择英文指令，SmolVLA 根据双相机观测生成动作。执行期间，[视觉监控模块](libero_ws/libero_simulator/drawer_observer.py)通过第三视角观察进度。Ubuntu 端依据 LIBERO 的任务条件核验完成状态。

## 单技能与双技能对照

| 指令 | 本次执行结果 |
|---|---|
| 拉开中层抽屉 | 第 137 步完成 |
| 把碗放进上层抽屉 | 第 180 步完成 |
| 先开中层，再把碗放进上层 | 第 120 步切换技能，第 500 步超时 |

两条单技能指令各有成功记录，但串联后未完成放碗。[双抽屉实验](runs/task8/qwen_ordered_drawers_r1/README.md)记录了交接姿态和后续动作。[完整实验报告](docs/agent-experiments.md)还包括反向执行、视觉盲测与错误完成建议的核验。

## 快速复现

先用[单技能配置](config/closed_loop_qwen_agent.yaml)检查开局决策，再用[双技能配置](config/closed_loop_qwen_ordered.yaml)验证两次 `START` 的顺序。按[运行手册](docs/runbook.md#qwen-选择技能并观察执行)启动三端，结合[通信与桥接说明](docs/bridge-and-agent.md)核对请求与回复。
