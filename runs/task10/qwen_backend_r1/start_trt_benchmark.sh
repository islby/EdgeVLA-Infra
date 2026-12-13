#!/usr/bin/env bash
# Run as the ordinary Spark user. Only docker itself needs administrator access.
set -eu
revision=66285546d2b821cf421d4f5eb2576359d3770cd3
model_cache="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct"
snapshot="$model_cache/snapshots/$revision"
container_model="/model-cache/snapshots/$revision"
# Some snapshot links resolve to shared blobs outside the per-model cache.
# Bind each resolved file under its checkpoint name.
mounts=()
for required in config.json model.safetensors.index.json model-0000{1,2}-of-00002.safetensors; do
  test -s "$snapshot/$required" || { echo "Missing checkpoint file: $snapshot/$required" >&2; exit 1; }
done
for file in "$snapshot"/*; do
  source_file=$(realpath -e -- "$file")
  test -f "$source_file" && test -r "$source_file" || exit 1
  mounts+=(--mount "type=bind,src=$source_file,dst=$container_model/${file##*/},readonly")
done
image=nvcr.io/nvidia/tensorrt-llm/release:spark-single-gpu-dev
exec sudo docker run --rm --gpus all --shm-size=2g \
  -p 127.0.0.1:18321:8000 \
  "${mounts[@]}" -e HF_HUB_OFFLINE=1 \
  "$image" trtllm-serve "$container_model" \
  --backend pytorch --host 0.0.0.0 --port 8000 --max_batch_size 1
