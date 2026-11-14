import numpy as np
from collections import deque
import threading

class ActionExecutor:
    def __init__(self, action_dim=7):
        self.action_dim = action_dim
        # 使用双端队列存储待执行的动作
        self.action_queue = deque()
        # 线程锁，防止网络接收线程和仿真执行线程同时修改队列
        self.lock = threading.Lock()
        
        # 兜底动作：如果没有动作了，就保持不动
        self.safe_action = np.zeros(action_dim, dtype=np.float32)
        # 记录当前是否在执行有效动作
        self.is_active = False

    def push_chunk(self, actions_2d: np.ndarray):
        """
        接收模型发来的动作块并放入队列。
        使用 Latest-Only 策略：如果新动作来了，直接清空旧的，只执行最新的。
        """
        with self.lock:
            # 如果你想要严格按顺序执行，可以注释掉 self.action_queue.clear()
            # 在 VLA 高频推理下，Latest-Only 能防止系统积压过期动作
            self.action_queue.clear() 
            
            # 将 (horizon, action_dim) 拆解存入队列
            for action in actions_2d:
                self.action_queue.append(action)
            
            self.is_active = True
            print(f"[Executor] 收到新 Chunk，队列已更新，包含 {len(self.action_queue)} 步动作。")

    def get_next_action(self) -> np.ndarray:
        """
        仿真引擎每次 step 时调用，取出下一步动作。
        """
        with self.lock:
            if self.is_active and len(self.action_queue) > 0:
                return self.action_queue.popleft()
            else:
                # 队列空了，触发 Watchdog，返回保持原地的安全动作
                if self.is_active:
                    print("[Watchdog] 动作队列耗尽！保持安全动作。")
                    self.is_active = False
                return self.safe_action

    def reset(self):
        """重置环境时清空所有缓存"""
        with self.lock:
            self.action_queue.clear()
            self.is_active = False