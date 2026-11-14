from abc import ABC, abstractmethod
import numpy as np

class BaseActionExecutor(ABC):
    def __init__(self, action_dim=7):
        self.action_dim = action_dim

    @abstractmethod
    def push_chunk(self, actions_2d: np.ndarray):
        """将新收到的动作块推入执行器 (horizon, action_dim)"""
        pass

    @abstractmethod
    def get_next_action(self) -> np.ndarray:
        """获取下一步要执行的单一动作 (action_dim,)"""
        pass

    @abstractmethod
    def clear(self):
        """清空当前队列 (环境重置时调用)"""
        pass