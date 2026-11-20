import torch
import torch.onnx

class ACTVisionEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
    def forward(self, x):
        return self.pool(self.conv(x))

model = ACTVisionEncoder().cuda().eval()
dummy_input = torch.randn(1, 3, 256, 256, device="cuda")
torch.onnx.export(
model, dummy_input, "act_vision.onnx",
    opset_version=17,
    input_names=["images"],
    output_names=["features"],
    dynamic_axes=None # 固定shape 追求极致性能
)