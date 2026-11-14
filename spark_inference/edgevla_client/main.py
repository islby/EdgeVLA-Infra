import time
from edgevla_client.transport.ZmqPolicyServer import ZmqPolicyServer
from edgevla_client.policies.act_policy import ACTPolicyWrapper  # 修复拼写
from edgevla_client.transport.protocol_codec import ProtocolCodec

def main():
    # 1. 初始化组件
    server = ZmqPolicyServer(port=5555)
    policy = ACTPolicyWrapper("AmberHyunKIM/act_libero_goal_task0")
    codec = ProtocolCodec()
    
    # 2. 加载模型
    print("正在加载 ACT 模型...")
    policy.load()
    print("模型加载完成，启动 ZMQ 服务...")
    server.start()

    try:
        # 3. 进入死循环，持续提供服务
        while server.is_running:
            # 阻塞等待 C++ 发来新的 Observation
            client_id, payload = server.receive_observation()
            
            # 解码
            obs = codec.decode_observation(payload)
            if obs is None:
                print("⚠️ 解析 Observation 失败，跳过...")
                continue
            
            # --- 开始推理计时 ---
            start_time = time.perf_counter()
            
            try:
                # 预处理 + 推理
                model_inputs = codec.prepare_for_model(obs)
                actions = policy.predict_action_chunk(model_inputs)
                
                # 计算推理耗时（毫秒）
                inference_ms = (time.perf_counter() - start_time) * 1000.0
                
                # 编码回复
                reply_bytes = codec.encode_action_chunk(
                    observation_id=obs.observation_id,
                    actions=actions,
                    inference_ms=inference_ms # 把耗时塞进 Protobuf 传给 C++
                )
                
                # 发送
                server.send_action(client_id, reply_bytes)
                
                # 打印日志（使用 \r 覆盖行，避免刷屏）
                print(f"\r✅ Obs_ID: {obs.observation_id} | 推理耗时: {inference_ms:.1f} ms | 动作维度: {actions.shape}", end="", flush=True)

            except Exception as e:
                # 如果模型推理崩溃，不要退出整个进程，打印错误并继续等待下一帧
                print(f"\n❌ 推理发生异常: {e}")
                continue

    except KeyboardInterrupt:
        print("\n收到中断信号 (Ctrl+C)...")
    finally:
        # 4. 优雅关闭
        server.stop()
        print("Server 已关闭。")

if __name__ == "__main__":
    main()