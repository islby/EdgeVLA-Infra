import cv2
import torch
import time
from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np
import edgevla_client.transport.common_pb2 as common_pb2
import edgevla_client.transport.observation_pb2 as observation_pb2
import edgevla_client.transport.action_chunk_pb2 as action_chunk_pb2

@dataclass
class DecodedObservation:
    observation_id: int
    timestamp_ns: int
    task_instruction: str
    images: Dict[str, np.ndarray]    # 解码后的图像 (H, W, 3) RGB格式
    robot_state: np.ndarray     # 形状 (8,)

class ProtocolCodec:
    # 全局动作块序列号，确保严格单调递增
    _chunk_seq = 0

    @staticmethod
    def decode_observation(binary_data: bytes) -> Optional[DecodedObservation]:
        """将收到的二进制字节流解析为 Python 数据结构"""
        proto_obs = observation_pb2.RobotObservation()
        try:
            proto_obs.ParseFromString(binary_data)
        except Exception as e:
            print(f"❌ Protobuf 解析失败: {e}")
            return None

        # 1. 提取基础信息
        obs_id = proto_obs.header.message_id
        ts = proto_obs.header.timestamp_ns
        instruction = proto_obs.task_instruction

        # 2. 解析图像 (JPEG bytes -> Numpy Array)
        decoded_images = {}
        for img_frame in proto_obs.images:
            name = img_frame.camera_name
            if name not in ("camera_main", "camera_wrist") or name in decoded_images or not img_frame.data:
                print(f"Observation {obs_id}: invalid or duplicate camera {name!r}")
                return None
            np_arr = np.frombuffer(img_frame.data, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) 
            if img is not None:
                # cv2 默认是 BGR，VLA 模型通常需要 RGB
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 
                decoded_images[name] = img_rgb

        if set(decoded_images) != {"camera_main", "camera_wrist"}:
            print(f"Observation {obs_id}: missing or undecodable camera, got {list(decoded_images)}")
            return None

        # 3. 解析关节状态
        robot_state = np.array(proto_obs.robot_state, dtype=np.float32)

        return DecodedObservation(
            observation_id=obs_id,
            timestamp_ns=ts,
            task_instruction=instruction,
            images=decoded_images,
            robot_state=robot_state
        )

    @staticmethod
    def encode_action_chunk(
        observation_id: int,
        actions: np.ndarray,          # 形状必须是 (horizon, action_dim)
        policy_name: str = "ACT",
        inference_ms: float = 0.0,
        *,
        action_step_ns: int,
    ) -> bytes:
        """将模型预测出的动作数组打包为 Protobuf 字节流"""
        ProtocolCodec._chunk_seq += 1 # 保证每次递增
        
        chunk = action_chunk_pb2.ActionChunk()

        # 1. 填充 Header (用于 C++ 端防丢包)
        chunk.header.protocol_version = 1
        # chunk.header.message_id = ProtocolCodec._chunk_seq # ✅ 使用递增的 chunk_id
        chunk.header.message_id = observation_id # ✅ 使用递增的 chunk_id
        chunk.header.timestamp_ns = time.time_ns()
        
        # 2. 填充元数据 (用于告诉 C++ 这是对哪个请求的回应)
        chunk.observation_id = observation_id             # ✅ 原样回传
        chunk.policy_name = policy_name
        chunk.model_version = "v1.0"
        
        # 3. 填充动作维度信息
        horizon, action_dim = actions.shape
        chunk.horizon = horizon
        chunk.action_dim = action_dim
        chunk.action_step_ns = action_step_ns
        chunk.inference_duration_ns = int(inference_ms * 1_000_000)
        
        # 4. 枚举赋值
        chunk.action_space = action_chunk_pb2.LIBERO_EEF_DELTA_GRIPPER_V1
        
        # 5. 将 2D 动作数组展平
        chunk.actions.extend(actions.flatten().tolist())
        
        return chunk.SerializeToString()
    
    @staticmethod
    def prepare_for_model(obs, device="cuda"):
        # 1. 处理主视角
        img1 = obs.images["camera_main"].astype(np.float32) / 255.0
        img1 = np.transpose(img1, (2, 0, 1))
        img1_tensor = torch.from_numpy(img1).unsqueeze(0).to(device)

        # 2. 处理手腕视角
        img2 = obs.images["camera_wrist"].astype(np.float32) / 255.0
        img2 = np.transpose(img2, (2, 0, 1))
        img2_tensor = torch.from_numpy(img2).unsqueeze(0).to(device)

        # 3. 处理 State
        state_tensor = torch.from_numpy(obs.robot_state).unsqueeze(0).to(device)

        # 字典的键名必须和模型 config 里的特征名严格一致
        # 之前你检查模型时，输出的输入特征名是：
        # 'observation.images.image' 和 'observation.images.image2'
        return {
            "observation.images.image": img1_tensor,
            "observation.images.image2": img2_tensor,
            "observation.state": state_tensor
        }