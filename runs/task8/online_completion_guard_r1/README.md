# 跨机完成判定验收

Ubuntu 使用 reverse_drawers_r1/run_trial.py 的 middle 模式，回放种子 0 的放碗动作，精确匹配成功终态与策略观测。Spark 运行 SmolVLA 和固定 revision 的 Qwen。启用 libero.guard_bowl_and_middle，将 max_steps 设为 220，不提供重试。两端通过 READY 所用 ROUTER 上独立的 supervise.v1 消息进行终局审查。

第 220 步的实时谓词为碗在上层、中层关闭。Spark 真实返回 FINISH；Ubuntu 根据本地谓词拒绝完成并以 ABORT 结束，写入 success=0、reward=0。详见 completion_guard.jsonl 和 libero.csv。终局等待模型回复的时间包含在 wall_time 中。该分支只支持 LIBERO Goal 3 的“碗在上层且中层打开”复合目标，在线验收覆盖错误完成分支；两个条件均满足的正例由单元测试覆盖。
