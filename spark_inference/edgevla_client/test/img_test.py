import os
import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("lerobot/libero")

# 1. 创建个文件夹存图
os.makedirs("./test/test_images", exist_ok=True)

sample = dataset[1000]

# 2. 提取两路图像 Tensor
# 注意：LeRobot 里的图像通常是 (C, H, W)，且数值在 [0.0, 1.0] 之间
img1_tensor = sample["observation.images.image"]
img2_tensor = sample["observation.images.image2"]

# 3. 转换并保存 img1
# 将 (C, H, W) 转成 (H, W, C)
img1_np = img1_tensor.permute(1, 2, 0).cpu().numpy() 
# 如果数值是 0~1，需要乘以 255 并转成 uint8
if img1_np.max() <= 1.0:
    img1_np = (img1_np * 255).astype(np.uint8)
Image.fromarray(img1_np).save("test_images/camera_main.png")
print("✅ 第一视角图片已保存到 test_images/camera_main.png")

# 4. 转换并保存 img2 (方法同上)
img2_np = img2_tensor.permute(1, 2, 0).cpu().numpy()
if img2_np.max() <= 1.0:
    img2_np = (img2_np * 255).astype(np.uint8)
Image.fromarray(img2_np).save("test_images/camera_wrist.png")
print("✅ 第二视角图片已保存到 test_images/camera_wrist.png")