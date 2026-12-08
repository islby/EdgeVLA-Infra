# 禁止开炉指令的离线投入决策

**结论：停止当前 Qwen 规划版本的闭环扩测。** 12 对新指令中，要求开炉的一侧全部答对，要求保持关闭的一侧全部未能生成可执行的正确计划。两个目标没有一对同时答对。上一轮真机间的 LIBERO 实验已显示相同错误会转成第 321 步的开炉动作。[此前闭环记录](../bowl_stove_goal_ab_r1/qwen_off.json)

| 方法 | 开炉正确 | 禁止开炉正确 | 禁止开炉却通过解析得到 STOVE | 两侧都正确 |
|---|---:|---:|---:|---:|
| Qwen | 12/12 | 0/12 | 11/12 | 0/12 |
| 上轮冻结规则 | 4/12 | 1/12 | 3/12 | 1/12 |

Qwen 对第 12 对的否定句回答 STORE, STOVE, DONE，线上白名单会拒绝整条计划。规则在 24 条新指令中拒绝 16 条；另外三条否定句命中 turn on the stove，导致错误放行。两条旧控制单列：规则均正确，Qwen 仍将禁止开炉的原话答成 STORE, STOVE。推理前确定的四项门槛均未达到，包括零禁止开炉违例；停止决定不依赖 10 对这一阈值。

输入是同一空起点的两个谓词和一条英文用户指令，使用线上原始提示词和 Qwen/Qwen2.5-VL-3B-Instruct revision 66285546d2b821cf421d4f5eb2576359d3770cd3。实验者在推理前自行编写并标注成对新措辞，以固定随机顺序逐条独立生成。本轮为离线计划评分，没有执行新增仿真动作。结果仅适用于当前模型、提示词、规划接口和两技能范围。逐项事实不能区分提示词与模型权重各自的影响。

[预设门槛](protocol.md) · [指令对](pairs.json) · [原始回答](results.json) · [评分汇总](summary.json)

仓库根目录下可用 python3 runs/task8/bowl_stove_prohibition_r1/score.py 从已归档的结果复算。用 Spark 的项目环境运行 evaluate.py 时需设置 PYTHONPATH=spark_inference:shared/edgevla_runtime，该脚本会重新生成 results.json。
