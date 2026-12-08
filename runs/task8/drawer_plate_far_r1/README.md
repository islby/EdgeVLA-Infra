# 碟子远移 5 cm 的单局布局对照

Ubuntu 在预开抽屉场景 reset 后，仅沿桌面上从抽屉目标区域中心指向碟子中心的方向平移碟子 5 cm（世界坐标 Δx=4.61 cm，Δy=1.93 cm）。两中心水平距离从 22.75 cm 增至 27.75 cm。校验了其余 qpos 一致、碟子各几何体仍在桌面投影内、reset 时没有非桌面接触。沿用 task 0、init 0、seed 0、500 步上限、SmolVLA 和原放碗指令。运行入口为 run_plate_far.py；位置变换由此脚本应用，单独使用 YAML 启动普通 runner 会使用原布局。

两局均超时，奖励 0。执行动作后的夹爪至碗最近距离从 22.70 cm 变为 22.58 cm。每个控制步末均未检测到任一手指接触碗，500 个夹爪命令全部为负。第 10 步后，碗中心相对第 10 步最大移动约 0.36 mm。本局执行中队列耗尽 1 次，共等待 100.90 ms。每种布局各一局，Spark 采样噪声未固定。

[Ubuntu 逐步轨迹](grasp.csv) · [Spark 实际双相机输入索引](policy_inputs.csv) · [原布局](../drawer_grasp_diagnostic_r1/README.md)
