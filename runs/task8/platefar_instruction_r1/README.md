# 同布局换放盘指令

复用预开中层抽屉与碟子远移 5 cm 的场景，固定 init 0、seed 0 和 500 步上限。Spark 本局接收 `put the bowl on the plate`。保持原有入屉终止条件，单独逐步记录 LIBERO 放盘谓词，避免混淆两项评分。两次实验未锁定策略采样噪声。

| 指令 | 执行动作后夹爪到碗最近距离 | 正夹爪命令步数 | 任一手指采样到接触碗的步数 |
|---|---:|---:|---:|
| 原放中层抽屉指令 | 22.58 cm | 0 | 0 |
| 放盘指令 | 16.93 cm | 72 | 0 |

放盘谓词 501 次采样均为假。第 10 步后碗中心最大三维位移仅 0.36 mm。每种指令各一局。[逐步夹爪轨迹](grasp.csv) · [逐步放盘判定](plate_predicate.csv)

## 技能覆盖

本机 checkpoint revision 为 `1611e7bf8e0769ca05e39c7604fdee32a96dd82d`。训练配置指定 `lerobot/libero`，dataset revision 为 null。已核查的数据集快照有 40 条任务标签，包括开中层抽屉（索引 19）、开顶层抽屉并放碗（12）、将黑碗放底层抽屉并关闭（8）、放碗到盘子（10），没有要求将碗放进中层抽屉的标签。这里的编号属于合并数据集。公开清单能核对明确标注的微调任务，不能追溯基础模型全部训练经历。[模型训练配置](https://huggingface.co/lerobot/smolvla_libero/blob/1611e7bf8e0769ca05e39c7604fdee32a96dd82d/train_config.json) · [任务索引表](https://huggingface.co/datasets/lerobot/libero/blob/a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4/meta/tasks.parquet)
