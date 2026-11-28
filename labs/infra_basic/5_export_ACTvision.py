import torch
import torch.onnx

class ACTVisionEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
    def forward(self, x):
        return self.pool(self.conv(x))
# 1. 模型转为 FP16，并放到 GPU 上
model = ACTVisionEncoder().cuda().half().eval()
# 2. 输入数据也必须是 FP16
dummy_input = torch.randn(1, 3, 256, 256, device="cuda",dtype=torch.float16)

torch.onnx.export(
model, dummy_input, "act_vision_fp16.onnx",
    opset_version=18,
    input_names=["images"],
    output_names=["features"],
    dynamic_axes=None # 固定shape 追求极致性能
)
print("FP16 ONNX 导出成功！")