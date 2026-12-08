# 用户顺序与可执行顺序的回归实验

Ubuntu 的两技能实验 runner 在首次策略观测前检查原始指令、已完成谓词及 Spark 提议。当前执行器只验证过 STORE → STOVE 的剩余序列。独立的中文句式规则从原话提取两个技能的顺序；遇到不认识的表达会请求澄清。此规则在看过 r2 错例后编写，本轮回放属回归测试。

记录中的 requested_order 是从指令提取的顺序，supported_remaining 是执行器当前支持的剩余顺序，raw 是规划器原答，dispatch 是获准下发的计划。明确但不支持的顺序返回 unsupported_order，语义未识别返回 clarify，规划器输出与已确认的剩余步骤冲突返回 plan_conflict。前两种情况在 Ubuntu 终端给出澄清问题，本局结束；本次没有实现同一局接收用户第二轮回答。部分完成时按尚需执行的技能判定。

| R2 36 条件回放 | 规则规划 | Qwen 规划 |
|---|---:|---:|
| 正确下发或正确结束 | 11 | 13 |
| 错误放行 | 0 | 0 |
| 句式未识别，需澄清 | 21 | 21 |
| 顺序明确且不可执行 | 2 | 2 |
| 计划冲突 | 2 | 0 |

用户独立提供的正向指令在三个起点、两种规划器下均正确放行。Qwen 原先在受支持的 30 个条件中正确下发 30 次，新增校验后仅 13 次。当前句式覆盖率只适合做保守对照；这些数据无法证明开放语言的泛化能力。

从仓库根目录运行：

```bash
PYTHONPATH=libero_ws python3 -m unittest discover -s runs/task8/bowl_stove_order_guard_r1 -p test_order.py
PYTHONPATH=libero_ws python3 runs/task8/bowl_stove_order_guard_r1/replay.py
```

[顺序校验](../../../libero_ws/libero_simulator/order_guard.py) · [实验 runner](../bowl_stove_online_r1/trial.py) · [离线逐条记录](replay.json)

## 跨机验证

两局均在 LIBERO Goal 3、初态 1、seed 0 上重启服务。08 反向请求中 Qwen 仍答 STORE, STOVE，Ubuntu 识别出 STOVE → STORE，要求确认是否更改顺序，策略观测为 0。02 正向请求中两者一致。SmolVLA 收碗 180 步，脚本回撤 70 步，SmolVLA 开炉 71 步；两个最终谓词均为真。见 [反向拒绝](qwen08.json) 和 [正向执行](qwen02.json)。
