import tensorrt as trt

def build_engine(onnx_file_path, engine_file_path):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    
    # TensorRT 11.x 中，create_network() 默认就是强类型网络
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)

    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('ERROR: Failed to parse the ONNX file.')
            return

    config = builder.create_builder_config()
    # ⚠️ 注意：这里不再需要 config.set_flag(trt.BuilderFlag.FP16)
    # 精度完全由 act_vision_fp16.onnx 决定

    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * (1024**3))

    print("Building engine... (This may take a while)")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("Failed to build engine!")
        return

    with open(engine_file_path, "wb") as f:
        f.write(serialized_engine)
    print(f"Engine built successfully: {engine_file_path}")

if __name__ == "__main__":
    build_engine("act_vision_fp16.onnx", "act_vision_fp16.engine") # 输入使用转换后的 ONNX