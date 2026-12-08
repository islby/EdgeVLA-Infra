# Task 8 · 上层抽屉完整指令配对对照

固定 libero_goal 任务 3、初态 1、环境 seed 0，向 SmolVLA 提供完整指令 `open the top drawer and put the bowl inside`。两路使用 lerobot/smolvla_libero 的 revision `1611e7bf8e0769ca05e39c7604fdee32a96dd82d`，动作步数参数为 10，episode 上限为 500。初态向量 SHA-256 为 `acd41999401211210e0f72397b0675d42bf32cd44f1a92fe0ca1a187d034b1e4`。

| 单局指标 | Spark 上 LeRobot 同步 rollout | Ubuntu → ROS → Spark 异步闭环 |
| --- | ---: | ---: |
| 首次记录手指与把手接触 | 第 30 步，左指 | 两指均未记录到 |
| LIBERO 首次判定上层抽屉打开 | 第 55 步 | 全程未打开 |
| 最大向外开度（关节负方向） | 15.21 cm | 0 cm |
| 末端到把手中心最近距离 | 5.44 cm，第 33 步 | 4.92 cm，第 31 步 |
| 任务结果 | 第 169 步成功，奖励 1 | 第 500 步达上限，奖励 0 |

这里的接触指每个控制步结束时采样的几何接触。跨机局启动等待 201.563 ms，运行中队列耗尽 0 次。两局初态向量相同，但第一个动作前测得的末端到把手中心距离分别为 29.22 cm 和 28.24 cm。官方环境 reset 包含稳定步，此外两边 MuJoCo 版本分别为 3.3.1 和 2.3.7，图像传输及动作块执行方式也不同。环境 seed 没有配对固定策略采样噪声。本轮每条路径各跑一次，可确认该 checkpoint 在官方路径上完成过这条完整指令。各项差异的因果影响仍需单独验证。

[官方 rollout 脚本](direct/run_eval.py) · [官方结果](direct/summary.json) · [官方逐步轨迹](direct/top_drawer_trace.csv) · [跨机逐步轨迹](project/top_drawer_trace.csv) · [跨机队列等待](project/libero_waits.csv)
