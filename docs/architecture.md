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

`ros2_control` 的核心是一个**三层解耦的架构**：**Controller（控制器）** 负责“算法”，**Resource Manager（资源管理器）** 负责“硬件”，而 **Controller Manager（控制器管理器）** 是连接两者的中枢，也是整个系统的“心脏”。

为了让你彻底理解，我们可以用一个**“机器人大脑”**的比喻来拆解这三个层次：

### 🧠 第一层：Controller Manager (CM) - 系统的心脏与大脑

`Controller Manager` 是你通过 `ros2 run` 或 `launch` 文件启动的**唯一一个真正的 ROS 2 节点**。它的核心职责是：

*   **运行硬实时控制循环**：这是它最核心的工作。CM 会以你配置的 `update_rate`（如 100Hz）为频率，运行一个严格的 `read -> update -> write` 循环。
*   **管理控制器生命周期**：它负责加载、配置、激活、停用和卸载所有的控制器插件。
*   **提供 ROS 接口**：它是用户与 `ros2_control` 框架交互的入口，提供了一系列服务（Services）供外部调用，例如加载控制器、切换控制器等。
*   **保证实时性**：为了减少抖动，CM 会尝试将主线程设置为 `SCHED_FIFO` 实时调度策略，并给予较高的优先级。

### 🤖 第二层：Resource Manager (RM) & Hardware Interface - 机器人的躯干

`Resource Manager` 是 CM 内部的一个模块，负责管理所有硬件资源。它抽象了物理硬件，让你可以像操作软件一样操作硬件。

*   **硬件插件化**：真实的电机、编码器、传感器都被封装成独立的 **Hardware Component（硬件组件）** 插件。RM 通过 `pluginlib` 加载它们，并管理其生命周期。
*   **定义接口**：硬件组件暴露两种接口：
    *   **State Interface (状态接口)**：用于**读取**硬件状态（如 `position`, `velocity`, `effort`）。
    *   **Command Interface (命令接口)**：用于**写入**控制指令（如 `position`, `velocity`, `effort`）。
*   **统一读写**：在控制循环中，RM 负责调用所有硬件组件的 `read()` 和 `write()` 方法，完成与真实硬件的通信。

### ⚙️ 第三层：Controllers - 灵活的算法执行者

**Controllers（控制器）** 是负责具体控制算法的插件。它们**不直接与硬件通信**，而是通过 RM 提供的接口来读写数据。

*   **即插即用**：它们被编译成动态库（`.so`），由 CM 在运行时加载，可以随时替换或更新，无需重启整个系统。
*   **遵循标准接口**：所有控制器都继承自 `ControllerInterface`，并实现 `update()` 方法。这个方法就是控制器算法的核心，在每次控制循环中被 CM 调用。
*   **你问的两个控制器**：
    *   **`joint_state_broadcaster`**：它是一个**状态广播器**。在 `update()` 中，它读取 RM 的**状态接口**（关节角度），然后打包成 `sensor_msgs/msg/JointState` 消息，发布到 `/joint_states` 话题上。
    *   **`joint_trajectory_controller`**：它是一个**轨迹跟踪控制器**。它订阅 `FollowJointTrajectory` Action，接收一条带有时间戳的轨迹。在 `update()` 中，它会根据当前时间，对轨迹进行**插值**，计算出这一时刻期望的关节位置，然后通过 RM 的**命令接口**写给硬件。

### 🔄 串联起来：一个 100Hz 的控制循环

现在，把这些概念串起来，看看你那台跑在 100Hz 的 Panda 机械臂是如何工作的：

1.  **启动**：你运行 `ros2 launch panda_mock bringup.launch.py`。`Controller Manager` 节点启动，它读取 YAML 配置文件，加载 `mock_components` 硬件插件和两个控制器插件。
2.  **循环开始**：CM 的 100Hz 循环开始运转。
3.  **`read()`**：CM 调用 RM 的 `read()`，从 `mock_components`（你的假硬件）读取当前所有关节的位置，存入 **State Interface**。
4.  **`update()`**：CM 依次调用所有**激活**的控制器的 `update()` 方法。
    *   `joint_state_broadcaster` 读取 State Interface，发布 `/joint_states` 话题。
    *   `joint_trajectory_controller` 根据收到的 Action 目标，进行插值计算，将结果写入 **Command Interface**。
5.  **`write()`**：CM 调用 RM 的 `write()`，将 Command Interface 中的指令发送给 `mock_components` 硬件。
6.  **循环继续**：等待下一个 10ms 周期，重复步骤 3-5。

### 💎 总结：节点、话题、服务与 Action

最后，把你在终端里看到的东西对号入座：

| 你看到的东西 | 类型 | 它在框架中的角色 |
| :--- | :--- | :--- |
| `/controller_manager` | **Node** | CM 节点本身，是框架的核心 |
| `/joint_state_broadcaster` | **Node** | 广播器**控制器**，发布 `/joint_states` 话题 |
| `/joint_trajectory_controller` | **Node** | 轨迹**控制器**，提供 Action 接口 |
| `/joint_states` | **Topic** | 广播器发布关节状态的通道 |
| `/controller_manager/load_controller` | **Service** | CM 提供的服务，用于加载控制器 |
| `/joint_trajectory_controller/follow_joint_trajectory` | **Action** | 轨迹控制器提供的接口，用于接收轨迹目标 |

希望这个从官方架构出发的拆解，能帮你理清 `ros2_control` 的全貌。现在再看你写的 `traj_bridge`，它就是在这个框架之上，优雅地充当了“高级决策层”和“底层执行层”之间的桥梁。