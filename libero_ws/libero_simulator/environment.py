import numpy as np
import gym
import cv2
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from scipy.spatial.transform import Rotation as R
import os

class LiberoSimulator:
    def __init__(self, task_suite_name="libero_goal", show_gui=False, camera_height=256, camera_width=256):
        self.benchmark_dict = benchmark.get_benchmark_dict()
        self.task_suite = self.benchmark_dict[task_suite_name]()
        self.env = None
        self.task_id = None
        self.show_gui = show_gui
        self.camera_height = camera_height
        self.camera_width = camera_width
        self.bddl_folder = get_libero_path("bddl_files") # 获取 bddl 文件根目录

    def reset(self, task_id=0):
        """初始化任务环境"""
        self.task_id = task_id
        task = self.task_suite.get_task(task_id)
        
        # 拼接完整的 bddl 文件路径
        task_bddl_file = os.path.join(self.bddl_folder, task.problem_folder, task.bddl_file)
        
        # 使用离屏渲染
        if self.env is not None:
            self.env.close()
        self.env = OffScreenRenderEnv(
            bddl_file_name=task_bddl_file,
            camera_heights=self.camera_height,
            camera_widths=self.camera_width,
        )
        
        self.env.reset()
        
        # 闭环里重置后必须立刻拿到一帧图
        return self.get_observation()

    def get_observation(self):
        """获取图像和关节状态"""
        if self.env is None:
            return None
        
        # 从 LIBERO 环境提取原始观测数据
        obs = self.env.env._get_observations()
        
        # 1. 处理图像
        # LIBERO 渲染默认是上下倒着的，只需要上下翻转
        image_main = obs["agentview_image"][::-1,:,:] 
        image_wrist = obs["robot0_eye_in_hand_image"][::-1, :, :]
        
        if self.show_gui:
            img_bgr = cv2.cvtColor(image_main, cv2.COLOR_RGB2BGR)
            cv2.imshow("LIBERO AgentView", img_bgr)
            cv2.waitKey(1)

        # ========================================================
        # 2. 核心修复：处理 State (严格对齐数据集的 8 维)
        # ========================================================
        # (1) 位置 (3维)
        pos = obs["robot0_eef_pos"]
        
        # (2) 姿态 (4维四元数 -> 3维欧拉角)
        quat = obs["robot0_eef_quat"]
        euler = R.from_quat(quat).as_euler('xyz', degrees=False)
        
        # (3) 夹爪状态 (2维，左右手指分别的 qpos)
        gripper_qpos = obs["robot0_gripper_qpos"]
        
        # 拼装成真正的 8 维: 3(pos) + 3(euler) + 2(gripper_qpos)
        state = np.concatenate([
            pos,
            euler,
            gripper_qpos
        ]).astype(np.float32)
        
        return {
            "image_main": image_main, 
            "image_wrist": image_wrist, 
            "state": state
        }

    def step(self, action):
        """执行一步动作 (7维 EEF 增量)"""
        if self.env is None:
            raise RuntimeError("Environment not initialized")
        obs, reward, done, info = self.env.step(np.array(action, dtype=np.float32))
        return obs, reward, done, info