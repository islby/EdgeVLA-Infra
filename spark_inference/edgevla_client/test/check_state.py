from lerobot.datasets.lerobot_dataset import LeRobotDataset
import numpy as np

dataset = LeRobotDataset("lerobot/libero")

for i in range(3):
    state = dataset[i]["observation.state"].numpy()
    print(f"\n--- 第 {i} 帧 State (共 {len(state)} 维) ---")
    print(f"全部数值: {state}")
    print(f"前3维 (位置?): {state[0:3]}")
    print(f"中间3维 (姿态?): {state[3:6]}")
    print(f"后2维 (夹爪?): {state[6:8]}")