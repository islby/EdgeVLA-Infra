# 中间抽屉放碗与开局技能选择

总目标是把桌上的黑碗放进柜子的中间抽屉。低层试验直接向 SmolVLA 发送 `put the black bowl in the middle drawer of the cabinet`。基于 `libero_goal` 的 task 0、init 0、seed 0 重置，按 `drawer_pair_r2` 平移碗和盘子后将抽屉预开 0.15 m。仿真目标替换为 LIBERO 的 `In(akita_black_bowl_1, wooden_cabinet_1_middle_region)`，终止和奖励均使用这个条件。单独的评分器测试验证了起始状态为假、将碗中心移入目标区域后为真。策略试验仅在 reset 设置场景，后续运动均由 SmolVLA 驱动。

| 低层闭环 | 步数 | 奖励 | 运行中队列耗尽 | episode 墙钟 |
|---|---:|---:|---:|---:|
| 第一次 | 500 | 0 | 0 | 50.54 s |
| 重复试验 | 500 | 0 | 0 | 50.55 s |

重复试验记录了含初始帧在内的 501 个碗中心和抽屉目标中心世界坐标。从第 10 步到第 500 步，碗中心相对第 10 步的最大三维位移约 0.36 mm。各步的入屉条件均为假。两次使用同一仿真初态，没有锁定 Spark 的 flow sampling 噪声。[逐步轨迹](smolvla_preopened_bowl_goal0_init0_seed0_r2/camera_agent__njrhguq/placement_trace.csv)

三端都可使用 [放碗配置](../../../config/closed_loop_bowl_placement.yaml)，按项目 README 的 SmolVLA 三终端命令启动。初始条件和声明的总目标相同，图像/状态真值只用于 Ubuntu 评分。本次跨机测试使用独立端口、IPC 和临时日志目录；每局的配置快照、相机图像、Spark、ROS、LIBERO 日志随报告保留。

## 独立的开局选择测试

Qwen 使用固定 revision 和本项目已采集的斜前方 768×768 图像。每张图单独评估，交换候选顺序再测一次。直接选技能的原始提示在 init 0 的开关两张图、两种顺序下均返回开抽屉。增加抽屉状态提问后，init 0 和 init 1 的四张独立图片均正确判断开合；第二问要求返回技能 ID 时，八次均回答开抽屉。[直接选择](initial_choice.json) · [先判状态再输出技能 ID](grounded_choice.json)

从仓库根目录、在 Spark 的推理环境中可运行下面的对照。输出路径需为新文件。

```bash
python -m edgevla_client.scripts.evaluate_drawer_skill_start \
  --images runs/task8/oblique768_validation_XV76IA \
  --initial-states 0 1 --answer-format id --output /tmp/qwen_skill_ids_r1.json
```

实验中 ROS 和 Spark 沿用原有的动作通路。运行中的技能切换以低层放碗成功为前置验收条件。

使用 `--answer-format letter` 时，第二问给出两个自然语言动作、明确碗在桌上，并让模型返回 A/B。四张图在两种顺序下均选对语义动作。最初严格要求裸字母，八次均因句点或复述选项被拒绝；保留原始输出后按有限格式重评，得到 8/8。解析接受裸字母、字母加句点，以及字母加对应选项的完整原文。此结果是四张静态端点图片上的开局选择，运行中半开和遮挡仍需另测。[原始严格格式评分](letter_choice.json) · [相同输出的格式归一化评分](letter_choice_rescored.json)
