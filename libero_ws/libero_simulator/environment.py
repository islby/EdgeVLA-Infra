import numpy as np
import gym
import cv2
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from scipy.spatial.transform import Rotation as R
import os
import hashlib
import torch
import random
from xml.etree import ElementTree


def _smolvla_axis_angle(quat):
    """Match LeRobot's LIBERO encoding of an xyzw quaternion."""
    quat = np.asarray(quat, dtype=np.float32)
    w = np.clip(quat[3], -1.0, 1.0)
    sin_half_angle = np.sqrt(max(0.0, 1.0 - w * w))
    if sin_half_angle <= 1e-10:
        return np.zeros(3, dtype=np.float32)
    return quat[:3] * (2.0 * np.arccos(w) / sin_half_angle)


def _add_agent_camera(xml):
    root = ElementTree.fromstring(xml)
    # Fixed world pose from runs/task8/drawer_pair_oblique_r1/manifest.json.
    ElementTree.SubElement(root.find("worldbody"), "camera", name="camera_agent",
                           pos="0.30 0.24 1.33", fovy="45",
                           quat="0.2543957601839517 0.1387719353165743 0.4583325671645018 0.8402121190778667")
    return ElementTree.tostring(root, encoding="unicode")


class LiberoSimulator:
    def __init__(self, task_suite_name="libero_goal", show_gui=False, camera_height=256, camera_width=256, smolvla_observation=False, agent_camera=False):
        self.benchmark_dict = benchmark.get_benchmark_dict()
        self.task_suite = self.benchmark_dict[task_suite_name]()
        self.env = None
        self.task_id = None
        self.smolvla_observation = smolvla_observation
        self.agent_camera = agent_camera
        self.observed_drawer = "middle"
        self.show_gui = show_gui
        self.camera_height = camera_height
        self.camera_width = camera_width
        self.bddl_folder = get_libero_path("bddl_files") # 获取 bddl 文件根目录

    def reset(self, task_id=0, init_state_id=None,seed=None, preopened_bowl_test=False):
        """初始化任务环境"""
        self.task_id = task_id
        task = self.task_suite.get_task(task_id)
        self.task_instruction = task.language
        
        # 拼接完整的 bddl 文件路径
        task_bddl_file = os.path.join(self.bddl_folder, task.problem_folder, task.bddl_file)
        
        # 使用离屏渲染
        if self.env is not None:
            self.env.close()
        if seed is not None:
            random.seed(seed)      
            np.random.seed(seed)
        self.env = OffScreenRenderEnv(
            bddl_file_name=task_bddl_file,
            camera_heights=self.camera_height,
            camera_widths=self.camera_width,
        )
        
        if self.agent_camera:
            self.env.env.set_xml_processor(_add_agent_camera)
        self.env.reset()
        if init_state_id is not None:
            # 当前 LIBERO 的本地初始状态文件保存的是 NumPy float64 数组。
            numpy_types = [
                np.core.multiarray._reconstruct,
                np.ndarray,
                np.dtype,
                type(np.dtype("float64")),
            ]
            with torch.serialization.safe_globals(numpy_types):
                states = self.task_suite.get_task_init_states(task_id)

            if not 0 <= init_state_id < len(states):
                raise ValueError(
                    f"init_state_id={init_state_id} 超出范围，"
                    f"任务 {task_id} 有 {len(states)} 个初始状态"
                )

            state = np.ascontiguousarray(states[init_state_id])
            self.env.set_init_state(state)
            digest = hashlib.sha256(state.tobytes()).hexdigest()
            print(
                f"task_id={task_id} init_state_id={init_state_id} "
                f"state_sha256={digest}"
            )
        if self.smolvla_observation:
            # LeRobot lets gravity and the open gripper settle before policy step 0.
            for _ in range(10):
                self.env.step([0, 0, 0, 0, 0, 0, -1])
        if preopened_bowl_test:
            from libero_simulator.drawer_placement import INSTRUCTION, prepare_preopened_drawer
            prepare_preopened_drawer(self.env)
            self.task_instruction = INSTRUCTION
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
        
        if self.smolvla_observation:
            # LeRobot LIBERO policy inputs rotate both raw views by 180 degrees.
            image_main = image_main[:, ::-1]
            image_wrist = image_wrist[:, ::-1]

        if self.show_gui:
            img_bgr = cv2.cvtColor(image_main, cv2.COLOR_RGB2BGR)
            cv2.imshow("LIBERO AgentView", img_bgr)
            cv2.waitKey(1)

        # ========================================================
        # 2. 核心修复：处理 State (严格对齐数据集的 8 维)
        # ========================================================
        # (1) 位置 (3维)
        pos = obs["robot0_eef_pos"]
        
        # ACT 使用 XYZ 欧拉角，SmolVLA 使用 LIBERO 的轴角向量。
        quat = obs["robot0_eef_quat"]
        if self.smolvla_observation:
            orientation = _smolvla_axis_angle(quat)
        else:
            orientation = R.from_quat(quat).as_euler('xyz')
        
        # (3) 夹爪状态 (2维，左右手指分别的 qpos)
        gripper_qpos = obs["robot0_gripper_qpos"]
        
        # 8 维状态：位置、姿态和两个夹爪关节位置。
        state = np.concatenate([
            pos,
            orientation,
            gripper_qpos
        ]).astype(np.float32)
        
        observation = {
            "image_main": image_main, 
            "image_wrist": image_wrist, 
            "state": state
        }

        if self.smolvla_observation:
            observation["joint_positions"] = np.asarray(obs["robot0_joint_pos"]).copy()
        return observation

    def get_agent_observation(self):
        """Render a native RGB frame and read the joint at the same simulation step."""
        if not self.agent_camera or self.env is None:
            raise RuntimeError("Enable the agent camera and reset before capturing")
        sim = self.env.sim
        address = sim.model.get_joint_qpos_addr(f"wooden_cabinet_1_{self.observed_drawer}_level")
        frame = sim.render(camera_name="camera_agent", width=768, height=768)
        return np.ascontiguousarray(frame[::-1, ::-1]), float(sim.data.qpos[address])

    def step(self, action):
        """执行一步动作 (7维 EEF 增量)"""
        if self.env is None:
            raise RuntimeError("Environment not initialized")
        obs, reward, done, info = self.env.step(np.array(action, dtype=np.float32))
        return obs, reward, done, info
