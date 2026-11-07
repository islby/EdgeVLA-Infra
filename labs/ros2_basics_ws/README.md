# ROS 2 基础实验

学习工作区，与主项目 `robotlab_ws` 分离。当前 Python 包：`my_robot_lab`。

## 构建与运行

目标环境为 ROS 2 Humble。从本目录运行：

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select my_robot_lab
source install/setup.bash
ros2 run my_robot_lab minimal_node
```

另一个加载相同工作区环境的终端可运行 `minimal_sub_node`。

## 实验入口

- `minimal_node` / `minimal_sub_node`：发布与订阅。
- `reset_server` / `reset_client`：Service。
- `exp1_deadlock`：死锁示例。
- `exp3_multi_grouped`：多线程 Executor 与 Callback Group。
- `exp4_best_practice`：异步处理示例。

`exp2_multi_ungrouped.py` 保留在源码中，但当前没有注册为 `setup.py` 的 console script，不应使用同名 `ros2 run` 命令。

部分实验有意演示阻塞或死锁。此目录用于理解行为，机器人主工程位于仓库根目录的 `robotlab_ws/`。
