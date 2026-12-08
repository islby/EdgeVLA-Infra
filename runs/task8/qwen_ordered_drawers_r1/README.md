# 同一局内依次打开中层抽屉、将碗放进上层

本次使用 LIBERO Goal 任务 3，初态 1、种子 0，动作频率 10 Hz，最多 500 个动作步。Spark 使用 Qwen2.5-VL-3B-Instruct 解析中文总目标，SmolVLA 执行每条英文技能。实验启动器在第一次真实策略推理时固定策略随机数。三端共享配置模板在 [closed_loop_qwen_ordered.yaml](../../../config/closed_loop_qwen_ordered.yaml)，实测使用独立端口并关闭 GUI。

总指令为“先拉开中间那层抽屉，然后打开最上面的抽屉，把桌上的碗放进去。”这个实验只接受中层技能在先、上层放碗在后的顺序。开局规划只读用户文字，运行中的视觉问答另走 camera_agent。

| 规划提示 | Qwen 输出 | 实际执行 |
| --- | --- | --- |
| 英文技能说明 | B,A | 顺序校验拒绝，第 0 步 ABORT |
| 中文技能说明 | A, B | 两次 START，第 120 步完成中层技能，第 500 步超时，奖励 0 |

第一阶段以 LIBERO 的中层打开谓词为准。切换时清除旧的动作队列与待处理回复 ID，Spark 收到带有已完成技能的 SUCCESS 请求后下发缓存计划中的第二个技能。仿真保持同一个 episode。视觉监控只写日志。

[决策记录](chinese/agent_decisions.csv) 和 [终端事件](chinese/agent.log) 给出了交接顺序。[关节采样](chinese/frames.csv) 在第 0 至 120 步记录中层，第 130 至 500 步记录上层。上层各次采样均约为 +0.00156 m，Qwen 在第 130 和 140 步均回答 open。可以对照 [交接帧](chinese/ep001_step000120.jpg)、[结束帧](chinese/ep001_step000500.jpg) 和 [视觉回复](chinese/qwen_observations.csv)。抽屉身份发生变化后，单独一个 open 回答无法验证目标层已打开。

[最终奖励](chinese/libero.csv) 记录了这一局的结果。该实验验证了连续调度和异步监控，第二个技能从交接状态完成放碗仍待验证。首轮拒绝记录见 [英文提示实验](reversed/agent_decisions.csv)。
