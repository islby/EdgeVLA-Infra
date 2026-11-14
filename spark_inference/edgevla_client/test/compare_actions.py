import numpy as np

# 1. 读取 Python 端原始的 Numpy 数组 (100, 7)
golden_actions = np.load("golden_action_local.npy")

# 把它展平成一维，变成 700 个元素，与 C++ 端的 txt 对齐
golden_flat = golden_actions.flatten()

# 2. 读取 C++ 端解析出来的 txt 文件
# 这里 dtype 必须要用 float32，因为 Protobuf 里的 float 是单精度
cpp_actions = np.loadtxt("cpp_received_action.txt", dtype=np.float32)

print("="*40)
print("📊 对比报告")
print("="*40)

# 检查长度
if len(golden_flat) != len(cpp_actions):
    print(f"❌ 维度不匹配！Python: {len(golden_flat)}, C++: {len(cpp_actions)}")
else:
    print(f"✅ 长度匹配: 都是 {len(cpp_actions)} 个数据点")

    # 计算最大绝对误差和均方误差 (MSE)
    max_error = np.max(np.abs(golden_flat - cpp_actions))
    mse = np.mean((golden_flat - cpp_actions)**2)
    
    print(f"📉 最大绝对误差: {max_error:.8f}")
    print(f"📉 均方误差 (MSE): {mse:.8e}")

    # 判定标准：因为 Python 默认是 float64，转成 protobuf 的 float32 会有截断
    # 只要误差在 1e-6 到 1e-5 级别，就代表数据无损（只是精度截断，没有逻辑错误）
    if max_error < 1e-5:
        print("\n🎉 完美！C++ 和 Python 数据互通，没有任何数值溢出或错位！")
    else:
        print("\n⚠️ 警告：误差过大，可能是传参错位、未做类型转换或字节对齐问题。")

    # 打印前 5 个数据，肉眼看一眼
    print("\n🔍 抽样对比 (前 5 个动作):")
    for i in range(5):
        print(f"  [{i}] Python: {golden_flat[i]:.8f} | C++: {cpp_actions[i]:.8f}")