from .base import BaseActionExecutor
import numpy as np
from collections import deque

class ACTExecutor(BaseActionExecutor):
    def __init__(self, action_dim=7, chunk_size=100, k=0.01):
        super().__init__(action_dim)
        self.chunk_size = chunk_size
        self.action_queue = deque(maxlen=chunk_size)
        self.k = k # 时序集成系数，越小越平滑
        self.t = 0

    def push_chunk(self, actions_2d: np.ndarray):
        if len(self.action_queue) == 0:
            for action in actions_2d:
                self.action_queue.append(action.copy())
            self.t = 0
            return

        # ACT 的核心：Temporal Ensembling
        for i in range(min(len(self.action_queue), len(actions_2d))):
            weight_old = np.exp(-self.k * (self.t + i)) 
            weight_new = 1.0 - weight_old
            self.action_queue[i] = weight_old * self.action_queue[i] + weight_new * actions_2d[i]

    def get_next_action(self) -> np.ndarray:
        if not self.action_queue:
            return np.zeros(self.action_dim, dtype=np.float32)
        action = self.action_queue.popleft()
        self.t += 1
        return action
        
    def clear(self):
        self.action_queue.clear()
        self.t = 0