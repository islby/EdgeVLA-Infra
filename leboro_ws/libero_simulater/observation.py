import cv2
import numpy as np
import libero_simulater.proto.common_pb2 as common_pb2
import libero_simulater.proto.observation_pb2 as observation_pb2

class ObservationSerializer:
    @staticmethod
    def serialize(obs_dict, obs_id, timestamp_ns) -> bytes:
        proto_obs = observation_pb2.RobotObservation()
        
        # Header
        proto_obs.header.message_id = obs_id
        proto_obs.header.protocol_version = 1
        proto_obs.header.timestamp_ns = timestamp_ns
        
        proto_obs.robot_type = "libero_panda"
        proto_obs.state_schema = "libero_8d"
        proto_obs.task_instruction = "do the task"

        # 填充 State
        for val in obs_dict["state"]:
            proto_obs.robot_state.append(float(val))

        # 填充 Image (转为 JPEG 字节流，节省带宽)
        image_rgb = obs_dict["image"] # LIBERO 输出是 RGB
        # 将 RGB 转为 BGR 供 cv2 使用
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        success, jpeg_bytes = cv2.imencode('.jpg', image_bgr)
        
        if success:
            img_frame = proto_obs.images.add()
            img_frame.camera_name = "agentview"
            img_frame.width = 256
            img_frame.height = 256
            img_frame.encoding = "jpeg"
            img_frame.data = jpeg_bytes.tobytes()
            
        return proto_obs.SerializeToString()