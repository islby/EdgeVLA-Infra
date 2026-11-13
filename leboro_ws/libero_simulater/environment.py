import numpy as np
import gym
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

class LiberoSimulator:
    def __init__(self,task_suite_name="libero_goal"):
        self.benchmark_dict = benchmark.get_benchmark_dict()
        self.task_suite = self.benchmark_dict[task_suite_name]
        self.env = None
        self.task_id = None

    def reset(self, task_id=0):
        """初始化任务环境"""
        self.task_id = task_id
        task = self.task_suite.get_task(task_id)
        task_bddl_file = task.bddl_file
        
        # 使用离屏渲染
        self.env = OffScreenRenderEnv(
            bddl_file_name=task_bddl_file,
            camera_heights=256,
            camera_widths=256,
        )
        self.env.reset()
        return True
    def get_observation(self):
        """获取图像和关节状态"""
        if self.env is None:
            return None
        
        # 从 LIBERO 环境提取原始观测数据
        obs = self.env.env._get_observations()
        
        # LIBERO 通常提供 agentview_image 和 robot0_eef_pos 等
        image = obs["agentview_image"] 
        # 翻转一下图像以符合正常视觉 (LIBERO 渲染默认是倒着的)
        image = image[::-1, ::-1] 
        
        # 提取 7 维/8 维状态 (位置 + 姿态 + 夹爪)
        state = np.concatenate([
            obs["robot0_eef_pos"],
            obs["robot0_eef_quat"],
            obs["robot0_gripper_qpos"]
        ]).astype(np.float32)
        
        return {"image": image, "state": state}

    def step(self, action):
        """执行一步动作 (7维 EEF 增量)"""
        if self.env is None:
            raise RuntimeError("Environment not initialized")
            
        # LIBERO 的 step 接收 7 维 action: [dx, dy, dz, drx, dry, drz, gripper]
        obs, reward, done, info = self.env.step(np.array(action, dtype=np.float32))
        return obs, reward, done, info