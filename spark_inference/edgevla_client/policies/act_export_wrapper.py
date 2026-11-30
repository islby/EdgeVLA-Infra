import torch
from torch import nn


class ACTExportWrapper(nn.Module):
    def __init__(self, act_model: nn.Module):
        super().__init__()
        self.act_model = act_model

    def forward(
        self,
        image_main: torch.Tensor, #[1, 3, 256, 256]
        image_wrist: torch.Tensor, #[1, 3, 256, 256]
        state: torch.Tensor, #[1, 8]
    ) -> torch.Tensor:
        batch = {
            "observation.images.image": image_main,
            "observation.images.image2": image_wrist,
            "observation.state": state,
        }
        return self.act_model.predict_action_chunk(batch) #[1, 100, 7]