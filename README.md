# Embodied-AI-Infra-Journey · 双机闭环延迟实验

在 Ubuntu 上运行 LIBERO 仿真与 ROS 2 桥接，在 NVIDIA DGX Spark 上运行策略推理，构成双机控制闭环。

> 当前分支 `experiment/latency-curve` 保留了这一阶段的实验实现。[返回 main 查看最新架构与实验结果](https://github.com/islby/Embodied-AI-Infra-Journey/tree/main)

## 延迟对任务成功率的影响

额外注入延迟后，机械臂还能完成任务吗？四组各运行 10 局，0 ms 和 50 ms 组均成功 9 局，150 ms 组成功 3 局。样本量有限，结果仅描述这次实验。

| 注入延迟 | 成功局数 | 实验记录 |
|---|---:|---|
| 0 ms | 9/10 | [查看报告](evaluate/delay0/experiment_report_delay0.md) |
| 50 ms | 9/10 | [查看报告](evaluate/delay50/experiment_report_delay50.md) |
| 100 ms | 6/10 | [查看报告](evaluate/delay100/experiment_report_delay100.md) |
| 150 ms | 3/10 | [查看报告](evaluate/delay150/experiment_report_delay150.md) |

![注入延迟、任务成功率与积压丢帧数](evaluate/latency_vs_success.png)

[指标分析脚本](evaluate/analyze_metrics.py) · [绘图脚本](evaluate/darw.py) · [C++ 通信桥](robotlab_ws/src/panda_mock/src/ros2/traj_bridge.cpp)

## 实验架构

<img width="760" height="1071" alt="框架" src="https://github.com/user-attachments/assets/88128542-91f4-459c-8cf2-242863844e91" />
