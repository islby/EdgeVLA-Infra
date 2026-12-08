# Task 8 · SmolVLA 姿态输入与首帧稳定步的配对验证

选用完整指令 `open the top drawer and put the bowl inside`，固定 libero_goal 任务 3、初态 1、环境种子 0、上限 500 步、每块使用 10 步。模型为 lerobot/smolvla_libero，revision 为 `1611e7bf8e0769ca05e39c7604fdee32a96dd82d`。以下分数是这一初态的实验记录。

## 同一帧的策略输入

初态四元数为 xyzw，w 约为 −0.003661。项目调用 SciPy 的 as_rotvec()，姿态第一维得到 −3.133233。LeRobot 的 LIBERO 转换保留原四元数分支，得到 +3.147871。两组轴角表示同一旋转，但模型直接读三个浮点分量。将跨机首帧的同一对 JPEG、同一任务文本、相同权重和采样噪声送入项目 wrapper，仅替换姿态的三个分量，首个十步动作块的最大分量差为 0.486746。原输入重复推理的最大差为零。动作差以模型输出命令的单位计。[首帧状态](ubuntu_reset.json) · [同帧动作](same_frame.json)

Ubuntu 在 set_init_state 后直接采图时，碗中心高度为 0.9700 m。按官方顺序执行十次 [0,0,0,0,0,0,-1] 后，高度为 0.8984 m，左右手指关节位置也从约 ±0.0208 变为 ±0.0387。稳定步发生在第一条策略观测之前，单独计数。Spark 官方评估也核对了初态索引和状态向量哈希。[官方初始状态](official_reset0.json) · [Ubuntu 稳定步测量脚本](ubuntu_reset.py)

## Spark 官方 LeRobot 闭环

使用同一个官方 rollout，每组在构建模型前设置 Python、NumPy 和 PyTorch 种子。每一列内只改变角度公式或稳定步数。表中为成功步数，超时上限为 500。

| 姿态公式 | 稳定步 | 策略种子 0 | 种子 1 | 种子 2 |
| --- | ---: | ---: | ---: | ---: |
| LeRobot | 10 | 167 | 174 | 170 |
| LeRobot | 0 | 233 | 226 | 192 |
| SciPy as_rotvec | 10 | 超时 | 超时 | 超时 |
| SciPy as_rotvec | 0 | 超时 | 超时 | 超时 |

使用 SciPy 的六局均未触发 LIBERO 上层抽屉打开判定。两组逐步轨迹按种子和稳定步数归档。[官方公式](resetpair/) · [项目公式](scipypair/) · [参考 rollout](../top_drawer_path_pair_r1/direct/run_eval.py)

## 项目跨机闭环

继续使用 Ubuntu LIBERO、ROS 桥接、Spark 项目 wrapper 和双路 JPEG。Spark 的首次真实预测开始前设置 PyTorch 种子 0。默认异步设置为 refill_fraction=0.7。另两次诊断将该值设为 0.05，对长度为 10 的动作前缀，队列耗尽后才请求。两次逐回复记录均证实 elapsed_steps=0、overlap=0。下表每个格子对应一条轨迹。

| 姿态输入 | 稳定步 | 异步提前补块 | 每 10 步按块请求 |
| --- | ---: | --- | --- |
| 项目 SciPy | 0 | 500 步超时 | 未测 |
| 项目 SciPy | 10 | 500 步超时 | 未测 |
| LeRobot | 0 | 500 步超时 | 第 204 步成功 |
| LeRobot | 10 | 第 180 步成功 | 第 170 步成功 |

使用项目原姿态、0 步稳定的异步对照在第 500 步超时。两项都对齐后的异步局，第 30 步首次记录到把手接触，第 57 步达到打开判定，第 180 步碗进入上层抽屉。峰值开度 16.09 cm，动作队列运行中耗尽次数为零。成功局使用原异步动作合并机制。同步对照说明在这个初态、这个种子上，稳定步和动作执行时序的效果有关。每组仅一局，不据此估计十个初态的成功率。

诊断替换只在实验进程内生效。[跨机实验入口](cross_axis.py) · [跨机汇总](project_summary.json) · [成功局逐步轨迹](project/settled/top_drawer_trace.csv)

## 正式 Ubuntu runner 复验

将姿态转换和十步稳定接入 LiberoSimulator 后，直接通过 libero_simulator.simulator_runner 启动。Spark 在预热结束、首次真实预测前固定策略种子 0。任务 3、初态 1、环境种子 0、异步补块配置下，第 180 步成功，奖励为 1，运行中队列耗尽 0 次。[正式闭环结果](production/libero.csv) · [队列记录](production/libero_waits.csv)
