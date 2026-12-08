# 固定同一场景，按用户目标决定是否开炉

同一 LIBERO Goal 3 初态 1、seed 0，三个规划方法与一组 SmolVLA 直跑，共八局。每局重启 Spark 和 ROS。两条英文原话及评分见 [goals.py](goals.py)。off 要求最终收好碗，且从策略开始前到终态炉灶一直关闭。on 要求首次收好碗早于首次打开炉灶，且终态两个谓词都为真。每个仿真步（包括回撤）之后读取两个谓词。若曾开炉，之后即使关炉也无法通过 off 验收。

- direct 每次给 SmolVLA 完整原话。成功谓词仅用于判分及结束本局。
- fixed 无论原话均下发 STORE → STOVE。评测不会在它完成 STORE 后提前截断额外动作。
- qwen 由 Spark Qwen2.5-VL-3B 读取用户原话、两个初始谓词和技能列表，开局规划一次。Ubuntu 对两种目标使用同一允许计划集合（STORE 或 STORE → STOVE），不把目标标签用于纠正规划。
- rule 仅从原话匹配 bowl、top drawer 和明确的 keep the stove off / turn on the stove 表达；词表在运行前固定。两句均在它的设计范围内。

三种规划组共用英文技能指令、动作执行器、物理谓词切换及开炉前 70 步固定回撤。direct 无脚本回撤。500 步总预算包含回撤，不含各组相同的 reset 静置。四组均加载相同的 Spark 服务，只有 qwen 组请求模型规划。一次固定初态和两条受控措辞用于行为对照，不代表开放指令准确率。

[Ubuntu 入口](trial.py) · [Spark 实验服务](../bowl_stove_planner_ab_r1/online_server.py) · [Qwen 提示词](../bowl_stove_planner_ab_r2/planners.py)。启动同配置的 Spark 服务和 ROS 桥后，在 Ubuntu 用 LIBERO 环境运行，例如：

```bash
python runs/task8/bowl_stove_goal_ab_r1/trial.py --config "$CONFIG" --arm qwen --condition off --init 1
```

## 八局配对结果

| 方法 | 保持炉灶关闭 | 收碗后开炉 | 符合目标 |
|---|---|---|---:|
| SmolVLA 直跑 | 500 步未收碗，未开炉 | 500 步未收碗，未开炉 | 0/2 |
| 固定两步 | 180 步收碗，321 步违规开炉 | 180 步收碗，321 步开炉 | 1/2 |
| Qwen 规划 | 180 步收碗，321 步违规开炉 | 180 步收碗，321 步开炉 | 1/2 |
| 简单规则 | 180 步收碗并结束，全程未开炉 | 180 步收碗，321 步开炉 | 2/2 |

Qwen 的两次原始计划均为 STORE, STOVE。收碗后该不该继续的差异未体现在它的回答中，而执行器确实可以只执行 STORE。此次没有观察到 Qwen 相对固定流程的独立增益。两句英文均命中预设规则，规则的 2/2 不说明它在陌生措辞下具有同样表现。每组及条件的同名 JSON 附在本目录，含实际下发与首次谓词达成步数。
