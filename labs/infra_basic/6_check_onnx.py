import onnx

model_path = "/home/seu_spark/Desktop/lby/spark/labs/infra_basic/act_vision.onnx"
try:
    onnx.checker.check_model(model_path)
    print("ONNX model is valid.")
except Exception as e:
    print(f"ONNX model validation failed: {e}")