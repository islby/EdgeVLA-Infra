import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
# 👇 引入官方的新版处理管线 API 👇
from lerobot.processor import PolicyProcessorPipeline 
from edgevla_client.policies.base_policy import BasePolicy

class ACTPolicyWrapper(BasePolicy):
    def __init__(self, checkpoint_path: str, device: str = "cuda"):
        super().__init__()
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model = None
        self.preprocessor = None
        self.postprocessor = None

    def load(self, dataset=None, *, forward_model=None):
        try:
            print(f"loading: {self.checkpoint_path}")
            if forward_model is None:
                self.model = ACTPolicy.from_pretrained(self.checkpoint_path)
                self.model.eval()
                self.model.to(self.device)
            else:
                self.model = forward_model
            
            print("✅ 加载官方 Preprocessor 和 Postprocessor...")
            # 👇 【修复点】：直接加载，去掉后面的 .to(self.device)
            self.preprocessor = PolicyProcessorPipeline.from_pretrained(
                pretrained_model_name_or_path=self.checkpoint_path,
                config_filename="policy_preprocessor.json"
            )

            self.postprocessor = PolicyProcessorPipeline.from_pretrained(
                pretrained_model_name_or_path=self.checkpoint_path,
                config_filename="policy_postprocessor.json"
            )
            
            print("✅ 官方 Processor 加载成功！")
            
        except Exception as e:
            print(f"loading model/processor failed: {e}")
            raise

    def predict_action_chunk(self, observation) -> np.ndarray:
        model_inputs = {}
        for k, v in observation.items():
            #把遇到的 NumPy 数组转成 float32 的 PyTorch 张量，并在特定形状下补上 batch 维
            if isinstance(v, np.ndarray):
                tensor = torch.from_numpy(v).float() # 先留在 CPU
                
                if k.startswith("observation.images") and tensor.ndim == 3:
                    tensor = tensor.unsqueeze(0)
                elif k.startswith("observation.state") and tensor.ndim == 1:
                    tensor = tensor.unsqueeze(0)
                    
                model_inputs[k] = tensor
            else:
                model_inputs[k] = v

        # 1. 自动预处理
        if self.preprocessor is not None:
            model_inputs = self.preprocessor(model_inputs)
            
        # 👇 【关键修复】：预处理完后，手动把 Tensor 搬到 GPU
        for k, v in model_inputs.items():
            if isinstance(v, torch.Tensor):
                model_inputs[k] = v.to(self.device)

        # 2. 模型推理
        with torch.no_grad():
            action_tensor = self.model.predict_action_chunk(model_inputs)
            
            # 3. 自动后处理
            if self.postprocessor is not None:
                # 注意：传进去之前先 .cpu()，因为 Processor 通常在 CPU 上处理
                action_tensor = self.postprocessor({"action": action_tensor.cpu()})["action"]

            actions_np = action_tensor[0].numpy() # 已经转成 CPU Tensor，直接 .numpy()
        
        return actions_np

    def reset(self):
        pass
        
    def get_metadata(self):
        return {
            "model_name": "ACT-LIBERO",
            "action_space": "LIBERO_EEF_DELTA_GRIPPER_V1",  
            "action_dim": 7, 
            "chunk_size": 100
        }