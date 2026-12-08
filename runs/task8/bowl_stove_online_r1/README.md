# 同一句目标在三种现场状态下的在线验收

目标为“先把桌上的碗收进柜子最上面的抽屉，然后打开炉灶”。Ubuntu 读取 LIBERO Goal 3 的两个谓词（碗在上层、炉灶打开），通过实验控制处理器交给 Spark 的 Qwen2.5-VL-3B-Instruct 做一次文字规划。Ubuntu 去掉谓词已满足的技能，校验剩余计划符合此任务要求的顺序，再通过 ROS 2 桥把每个技能的英文指令及真实观测发给 SmolVLA。未知技能、缺步或不允许的顺序不能启动。开炉前执行固定 70 步回撤；它由 Ubuntu 执行。两项谓词同时成立才算完成。

| 开局实际状态 | Qwen 原始计划 | Ubuntu 跳过 | 实际策略动作步 |
|---|---|---|---|
| 碗未收、炉灶关 | STORE, STOVE | 无 | 放碗 180，开炉 71 |
| 碗已收、炉灶关 | STORE, STOVE | STORE | 开炉 70 |
| 碗已收、炉灶开 | DONE | 无 | 0，未发送策略观测 |

实验使用初态 1、环境种子 0。后两个起点通过物理动作回放重建，核对物理状态和策略观测。完全完成的起点复用 partial 的成功终态。每个条件重启服务。原始计划、首次策略请求 ID、每个技能终态、最终判定和策略观测总数均在各自 result.json 中。Qwen 只在开局规划；中途技能切换依据物理谓词。本实验不代表多初态成功率，也未将这两个实验技能注册进默认 runner。

复跑时，三端使用各条件的同一份配置；将 metrics.directory 指向同一个持久目录，以 empty、partial、complete 为 experiment.name，依次运行。Spark 使用本目录 server.py --config，Ubuntu 启动项目的 panda_mock bringup 和本目录 trial.py --config。partial 使用已归档的 reverse_drawers_r1/placement_0.npz，complete 使用前一条件保存的 finished_state.npz。step 计数不含初态准备及脚本回撤。
