import cv2
import numpy as np
import libero_simulator.proto.common_pb2 as common_pb2
import libero_simulator.proto.observation_pb2 as observation_pb2

class ObservationSerializer:
    @staticmethod
    def serialize(obs_dict, obs_id, timestamp_ns, task_instruction="do the task", jpeg_quality=80) -> bytes:
        proto_obs = observation_pb2.RobotObservation()
        
        # Header
        proto_obs.header.message_id = obs_id
        proto_obs.header.protocol_version = 1
        proto_obs.header.timestamp_ns = timestamp_ns
        
        proto_obs.robot_type = "libero_panda"
        proto_obs.state_schema = "libero_8d"
        proto_obs.task_instruction = task_instruction # 参数化

        # 填充 State
        for val in obs_dict["state"]:
            proto_obs.robot_state.append(float(val))

         # 定义一个内部小函数来打包图像
        def add_image_to_proto(img_rgb, cam_name):
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
            success, jpeg_bytes = cv2.imencode('.jpg', img_bgr, encode_params)
            if success:
                img_frame = proto_obs.images.add()
                img_frame.camera_name = cam_name
                img_frame.height = img_rgb.shape[0]
                img_frame.width = img_rgb.shape[1]
                img_frame.encoding = "jpeg"
                img_frame.data = jpeg_bytes.tobytes()
            else:
                        raise RuntimeError("JPEG encoding failed!")

        # 调用小函数打包两张图
        add_image_to_proto(obs_dict["image_main"], "camera_main")
        add_image_to_proto(obs_dict["image_wrist"], "camera_wrist")
            
        return proto_obs.SerializeToString()