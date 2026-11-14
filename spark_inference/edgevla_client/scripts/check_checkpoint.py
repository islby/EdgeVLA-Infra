import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.configuration_act import ACTConfig

CHECKPOINT_ID = "AmberHyunKIM/act_libero_goal_task0"

def check_checkpoint():
    print(f"🔍 正在检查 Checkpoint: {CHECKPOINT_ID}")
    try:
        # 1. 加载 Policy
        policy = ACTPolicy.from_pretrained(CHECKPOINT_ID)
        print("✅ 模型加载成功！")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 2. 检查配置 (ACTConfig)
    cfg: ACTConfig = policy.config
    
    print("\n--- 核心配置 (ACTConfig) ---")
    print(f"  chunk_size: {cfg.chunk_size}")
    print(f"  n_action_steps: {cfg.n_action_steps}")
    
    # 3. 检查输入特征 (关键！核对图像路数、State 维度)
    print("\n--- 输入特征 (Input Features) ---")
    input_features = cfg.input_features
    for name, feature in input_features.items():
        print(f"  {name}: {feature.type} {feature.shape}")
    
    # 4. 检查输出特征 (Action 维度)
    print("\n--- 输出特征 (Output Features) ---")
    output_features = cfg.output_features
    for name, feature in output_features.items():
        print(f"  {name}: {feature.type} {feature.shape}")

    # 5. 跳过 Processor 检查（新版 LeRobot 改了架构）
    print("\n--- Processor 配置 ---")
    print("  (注：新版 LeRobot 的 Processor 可能通过 pipeline 管理，直接跑前向验证即可)")

    # 6. 用假数据进行一次前向传播 (Quick Sanity Check)
    print("\n--- 快速前向传播测试 (Dummy Forward Pass) ---")
    policy.eval()
    device = next(policy.parameters()).device
    batch = {}
    for name, feature in input_features.items():
        # 创建一个符合 shape 的随机张量 (batch_size=1)
        # 图像是 (3, 256, 256)，我们造一个 (1, 3, 256, 256) 的 Tensor
        # state 是 (8,)，我们造一个 (1, 8) 的 Tensor
        shape = (1, *feature.shape)
        batch[name] = torch.randn(*shape).to(device=device)
    
    try:
        with torch.no_grad():
            # predict_action_chunk 会返回 [batch, chunk_size, action_dim] 的预测
            action_chunk = policy.predict_action_chunk(batch)
        print(f"  ✅ 前向传播成功！")
        print(f"  输出 Action Chunk 的形状: {action_chunk.shape}")
        
        # 预期输出应该是 [1, 100, 7]
        action_dim = output_features["action"].shape[0]
        if action_chunk.shape == (1, cfg.chunk_size, action_dim):
            print(f"  🎉 完美匹配！模型输出完全符合预期 ({action_chunk.shape})")
        else:
            print(f"  ⚠️ 形状与预期不完全匹配，预期: (1, {cfg.chunk_size}, {action_dim})")
            
    except Exception as e:
        print(f"  ❌ 前向传播失败: {e}")

if __name__ == "__main__":
    check_checkpoint()