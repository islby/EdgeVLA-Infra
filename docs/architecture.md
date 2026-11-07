# 架构与实现边界

## 当前机器人端

```text
模拟推理 / 网络线程（每次等待 500 ms）
    → BoundedQueue<TrajChunk>
    → TrajBridge 10 ms 定时器
    → 序列号、非有限值与关节位置范围检查
    → 异步 FollowJointTrajectory Goal
    → Joint Trajectory Controller
    → Mock Hardware → joint_states / RViz
```

`robotlab_ws/src/panda_mock` 是机器人端主工程，后续模型接入和故障处理继续在这里演进。

`controller_manager.update_rate = 100` 是控制器更新频率配置；TrajBridge 的 10 ms 定时器是消费与转发频率配置。两者不是同一个循环，均需实际测量调度与运行表现。轨迹桥接也不等同于已实现独立的硬实时动作执行器。

## 目标双机架构

- **Ubuntu 22.04 / ROS 2 Humble**：观测聚合、策略客户端、动作缓冲、时效校验、控制、Watchdog、指标采集。
- **DGX Spark**：Dummy / ACT / SmolVLA 策略服务、预处理与后处理、PyTorch / ONNX Runtime / TensorRT 后端。
- **传输**：计划采用 ZeroMQ/TCP，明确序列号、时间戳、有效期和动作语义。
- **接口原则**：模型切换不要求修改控制器核心逻辑；网络或推理等待不进入控制更新路径。

目标架构尚未全部实现。ACT 是动作分块策略，SmolVLA 是后续 VLA 路线；当前 Mock 演示不代表真实任务成功率。

## 当前限制与收尾事项

- 当前桥接线程本地产生轨迹并模拟阻塞，尚未连接真实远程策略服务。
- 现有序列号检查不能替代基于时间戳的动作有效期检查。
- Watchdog、安全回退、完整 Goal 结果处理和故障恢复仍需完善。
- 现有正弦轨迹以零为中心生成，需核对 Panda 各关节限位；轨迹被拒绝时应检查日志，不能仅凭 Goal 发送日志判断执行成功。
- ROS 包依赖声明仍需收尾：CMake 使用的 `control_msgs`、`rclcpp_action`，以及运行所需的 RViz、控制器和模型资源，应在干净环境核对。
- 尚未收录持续运行、jitter、deadline miss 或端到端延迟的测量证据。

本次整理只调整发布结构和文档，未修改这些代码行为。
