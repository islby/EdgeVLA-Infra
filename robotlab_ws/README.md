# 机器人端 ROS 2 工作区

持续演进的 Ubuntu 端主工程，当前包为 `panda_mock`。使用 Mock Hardware，不连接真机。

## 环境与依赖

目标：Ubuntu 22.04、ROS 2 Humble、支持 C++20 的编译器、colcon、rosdep。

除 ROS 2 基础环境外，源码使用 `rclcpp_action`、`control_msgs`、`ros2_control`、`ros2_controllers`、`robot_state_publisher`、`xacro`、`rviz2` 和 `moveit_resources_panda_description`。`display.launch.py` 还使用 `joint_state_publisher_gui`。当前 `package.xml` 尚未完整声明所有依赖，需要在目标机确认这些包已安装。

## 构建

从本目录运行：

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-select panda_mock
source install/setup.bash
```

这些命令依据源码整理，本次发布整理未重新执行 ROS 构建；`rosdep` 不会补齐未声明的依赖。

## 启动 Mock 控制器与 RViz

```bash
ros2 launch panda_mock bringup.launch.py
```

新终端进入本目录并加载环境，然后选择一种轨迹来源运行：

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run panda_mock traj_bridge_node
```

独立正弦轨迹示例为 `ros2 run panda_mock sine_traj_pub`。不要同时运行两个轨迹源向同一个控制器发送 Goal。

## 检查运行状态

```bash
ros2 control list_controllers
ros2 topic hz /joint_states
ros2 action list
```

上述检查只能观察相应状态，不能单独证明低抖动或硬实时性能。`TrajBridge` 使用 500 ms 模拟阻塞；实际运动还取决于轨迹校验与控制器接受结果。

## 目录

- `src/`：轨迹桥接实现、节点入口、正弦示例。
- `include/panda_mock/`：队列、轨迹结构和关节限位。
- `config/`：控制器和 RViz 配置；`runtime.yaml` 当前为空。
- `launch/`：显示与 Mock 控制启动入口。
- `urdf/`：机器人描述及 Mock 接口。

已知限制见 [架构说明](../docs/architecture.md)。构建产物 `build/`、`install/`、`log/` 应在本机生成，不纳入源码发布。
