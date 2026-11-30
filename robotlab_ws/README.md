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

## 启动桥接节点

构建并加载工作区后，在 `robotlab_ws` 目录运行以下命令。共享配置模块由 colcon 一起安装。

```bash
ros2 launch panda_mock bringup.launch.py config:="$PWD/../config/runtime.yaml"
```

该 launch 启动一个桥接节点，连接 Spark 并绑定本机 LIBERO 的两个 IPC 端点。单独运行正弦轨迹示例可用 `ros2 run panda_mock sine_traj_pub`。LIBERO 启动命令和 Spark 接入代码见[运行配置说明](../docs/runtime-config.md)。

## 目录

- `src/`：轨迹桥接实现、节点入口、正弦示例。
- `include/panda_mock/`：队列、轨迹结构和关节限位。
- `config/`：控制器和 RViz 配置；`runtime.yaml` 链接到仓库根目录的配置。
- `launch/`：显示与 Mock 控制启动入口。
- `urdf/`：机器人描述及 Mock 接口。

已知限制见 [架构说明](../docs/architecture.md)。构建产物 `build/`、`install/`、`log/` 应在本机生成，不纳入源码发布。
