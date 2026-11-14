from abc import ABC,abstractmethod

class BasePolicy(ABC):
    """
    VLA/ACT 模型策略的抽象基类。
    所有具体的模型(如 ACT, SmolVLA, DummyPolicy)都必须继承并实现这些方法。
    """
    @abstractmethod
    def load(self):
        """
        加载模型权重、Processor、以及将模型移动到指定设备
        通常在 Server 启动时调用一次。
        """
        pass

    @abstractmethod
    def predict_action_chunk(self, observation):
        """
        输入 Observation 字典，输出预测的动作序列 (Action Chunk)。
        
        Args:
            observation: 包含预处理后 Tensor 的字典 (如 'image', 'state')。
            
        Returns:
            np.ndarray: 形状为 (horizon, action_dim) 的 numpy 数组。
                        注意：必须返回反归一化（真实物理单位）后的动作！
        """
        pass

    @abstractmethod
    def reset(self):
        """
        重置模型内部状态。
        非常重要！如果模型有内部缓存（如 RNN 隐藏层、时序历史、动作队列），
        每当机器人重新启动或发生故障恢复时，必须调用此方法清空状态。
        """
        pass

    @abstractmethod
    def get_metadata(self):
        """
        返回模型的元数据，用于监控和校验。
        例如：{'model_name': 'ACT', 'action_dim': 7, 'chunk_size': 100, 'fps': 10}
        """
        pass