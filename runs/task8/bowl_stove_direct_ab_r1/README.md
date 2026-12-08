# 完整英文指令与两步规划的配对对照

三组使用同一条目标 “Put the bowl in the top drawer, then turn on the stove.”。direct 把完整英文指令随每个观测直接发给 SmolVLA。qwen 只在开局向 Spark 请求一次计划，提供目标和两个初始谓词；只有 STORE,STOVE 能放行。oracle 由实验者固定提供同一正向计划。qwen 与 oracle 均按仿真谓词切换，开炉前有 70 步固定回撤。直接组只有 SmolVLA 动作。三组均加载相同 Spark 服务，direct 和 oracle 不调用 Qwen 推理。

LIBERO Goal 3，固定环境种子 0，10 Hz，总预算每局 500 个仿真步，回撤计入预算，reset 的 10 步静置不计。每次执行动作后记录两个谓词首次成立的步数，要求碗先收好、随后炉灶打开，结束时两项仍成立。本实验的复合验收额外检查炉灶，超过原任务“打开顶层抽屉并放入碗”的成功条件。复合指令的一种英文表达和有限个初态只能支持该条件下的结论。

[实验 runner](trial.py)。Spark 使用上一轮相同的 [实验服务](../bowl_stove_planner_ab_r1/online_server.py) 和 [规划器](../bowl_stove_planner_ab_r2/planners.py)，PLANNER=qwen。每局重启 Spark 服务及 ROS 桥，设置独立 experiment.name。Ubuntu 启动 ROS 桥后运行以下命令，将 CONFIG 替换为本局配置文件的路径。

```bash
python runs/task8/bowl_stove_direct_ab_r1/trial.py --config "$CONFIG" --arm direct --init 1
```

arm 可取 direct、qwen 或 oracle。配对时同一组的 init、种子、网络及频率配置应相同。

## 三个固定初态的跨机结果

同一初态三组的 LIBERO 初态文件 SHA-256 均相同。首次达成谓词的步数含脚本回撤，“—”表示整局未成立。每局的同名 JSON 记录了计划、实际下发、首次达成步数及终态。

| 初态 | 组别 | 首次收碗 | 首次开炉 | 总步数 | 按序完成 |
|---:|---|---:|---:|---:|---|
| 1 | direct | — | — | 500 | 失败 |
| 1 | qwen | 180 | 321 | 321 | 成功 |
| 1 | oracle | 180 | 321 | 321 | 成功 |
| 0 | direct | — | — | 500 | 失败 |
| 0 | qwen | 181 | 319 | 319 | 成功 |
| 0 | oracle | 181 | 319 | 319 | 成功 |
| 2 | direct | — | — | 500 | 失败 |
| 2 | qwen | 180 | 321 | 321 | 成功 |
| 2 | oracle | 180 | 321 | 321 | 成功 |

在上述固定条件下，SmolVLA 直跑 0/3，每局执行满 500 步，两个谓词均未成立过。Qwen 规划与人工计划均为 3/3；两组在各配对初态上的首次达成步数也一致。结果支持显式技能分解、谓词切换及回撤这一组合的收益。此固定任务可由人工计划替代 Qwen，且本实验没有单独消融技能措辞、切换和回撤各自的贡献。
