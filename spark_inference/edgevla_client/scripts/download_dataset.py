from datasets import load_dataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# 直接加载元数据
dataset = LeRobotDataset("lerobot/libero")

# 直接打印 episode 数量！
print(f"Episode nums: {dataset.num_episodes}")
print(f"frames nums: {dataset.num_frames}")

sample = dataset[0]
print('图像形状:', sample['observation.images.image'].shape)
print('动作形状:', sample['action'].shape)
print('数据集完美加载！')



