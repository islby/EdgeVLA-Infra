import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from edgevla_client.policies.act_policy import ACTPolicyWrapper
from edgevla_client.transport.protocol_codec import ProtocolCodec

def test_single_frame():
    # 1. 加载模型和数据集
    print("加载模型中...")
    policy = ACTPolicyWrapper("AmberHyunKIM/act_libero_goal_task0")
    policy.load()
    
    print("加载数据集中...")
    dataset = LeRobotDataset("lerobot/libero")
    # 随便取一帧，比如第 10 帧，或者第一集的第一帧
    sample = dataset[10] 

    # 2. 构造 observation (智能对齐维度)
    # 先打印一下原始形状，让你心里有数
    print(f"原始图像 Shape: {sample['observation.images.image'].shape}")
    print(f"原始 State Shape: {sample['observation.state'].shape}")

    # 使用 squeeze() 和 unsqueeze() 确保维度正确
    img1 = sample["observation.images.image"].numpy()
    img2 = sample["observation.images.image2"].numpy()
    state = sample["observation.state"].numpy()

    # 如果图像已经是 [1, 3, 256, 256]，squeeze 会去掉最前面的 1 变成 [3, 256, 256]
    # 然后在前面加上 [None, ...] 变回标准的 [1, 3, 256, 256]
    if img1.ndim == 4:
        img1 = img1.squeeze(0)
    if img2.ndim == 4:
        img2 = img2.squeeze(0)
        
    # State 同理，确保是 [8]
    if state.ndim == 2:
        state = state.squeeze(0)

    obs_dict = {
        "observation.images.image": sample["observation.images.image"].numpy(),
        "observation.images.image2": sample["observation.images.image2"].numpy(),
        "observation.state": sample["observation.state"].numpy()
    }
    print("\n🔍 检查输入数据范围：")
    print(f"Image 1 Max: {obs_dict['observation.images.image'].max()}")
    print(f"Image 2 Max: {obs_dict['observation.images.image2'].max()}")
    print(f"State Max: {obs_dict['observation.state'].max()}")
    # 获取数据集里的真实动作 (Ground Truth)
    gt_action = sample["action"].numpy()
    
    print("\n" + "="*40)
    print("📊 【真实动作 Ground Truth】")
    print(f"Shape: {gt_action.shape}")
    print(f"数值: {gt_action}")
    print("\n🔍 深度探查 Policy 内部属性：")


    
    print("\nRunning local inference...")
    action_local = policy.predict_action_chunk(obs_dict) # 形状 (1, 100, 7)
    
    # 取第一个 Batch 的第一个 Chunk 的前 5 步
    pred_chunk = action_local[0] 
    
    print("\n" + "="*40)
    print("🤖 【模型预测动作 Prediction】")
    print(f"Shape: {pred_chunk.shape}")
    
    # 打印前 5 步动作看看范围
    print("前 5 步动作:")
    for i in range(5):
        print(f"  Step {i}: {pred_chunk[i]}")
        
    print("\n" + "="*40)
    
    # 检查输出的最大值和最小值，判断是否被归一化
    print(f"预测值 Max: {pred_chunk.max():.4f}, Min: {pred_chunk.min():.4f}")
    if pred_chunk.max() <= 1.0 and pred_chunk.min() >= -1.0:
        print("⚠️ 警告: 预测值全都在 [-1, 1] 之间，极有可能【没有做反归一化】！")
        print("   (真实的 EEF 增量 / 关节角通常会有大于 1 的数值，比如 2.5 弧度)")
    else:
        print("✅ 预测值范围看起来很正常（超出了 [-1, 1]），说明反归一化已生效。")

if __name__ == "__main__":
    test_single_frame()