#!/usr/bin/env bash
# Run as the ordinary Spark user. Only docker itself needs administrator access.
set -eu
revision=66285546d2b821cf421d4f5eb2576359d3770cd3
model_cache="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct"
test -r "$model_cache/snapshots/$revision/config.json"
image=nvcr.io/nvidia/tensorrt-llm/release:spark-single-gpu-dev
exec sudo docker run --rm --gpus all --shm-size=2g \
  -p 127.0.0.1:18321:8000 \
  -v "$model_cache:/model-cache:ro" -e HF_HUB_OFFLINE=1 \
  "$image" trtllm-serve "/model-cache/snapshots/$revision" \
  --backend pytorch --host 0.0.0.0 --port 8000 --max_batch_size 1
