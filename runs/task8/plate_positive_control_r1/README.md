# SmolVLA 官方放盘正对照

Ubuntu 运行原始 LIBERO Goal 任务 8（put the bowl on the plate），初态 0、seed 0。Spark 离线加载缓存的 `lerobot/smolvla_libero`，沿用跨机 ROS/ZMQ 链路、10 Hz 和 10 步动作前缀。两个 Agent 均关闭，场景沿用本任务原始 reset。评分条件为 LIBERO 的 `On(akita_black_bowl_1, plate_1)`。本实验的只读采样入口为 [run_with_trace.py](run_with_trace.py)，采样包括 reset 与每次成功执行的仿真步。

单局达到 500 步上限，耗时 50.55 秒，奖励 0，运行中动作队列耗尽 0 次。夹爪抓取参考点到碗中心最近 5.65 cm（第 48 步）。以第 10 步重置沉降后的碗中心高度为参考，最大升高 12.69 cm（第 69 步）。第 79 步碗、盘中心水平距离为 2.13 cm。终帧水平距离为 2.81 cm，碗中心仍高出盘中心 10.86 cm。501 次记录的成功谓词均为假。碗已抬起并搬至盘上方；本局未观察到成功放置。高度差按物体中心计算，不能直接解释为表面间隙。

[逐步轨迹](grasp_trace.csv) · [终帧](camera_agent_thh755hl/ep001_step000500.jpg) · [episode 结果](libero.csv) · [动作队列等待](libero_waits.csv) · [Spark 配置](config.spark.yaml)
