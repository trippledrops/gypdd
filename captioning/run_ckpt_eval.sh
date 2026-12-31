source /opt/swift-env/bin/activate   # or /workspace/venv/bin/activate
export USE_HF=1
export HF_HOME=/workspace/hf_cache
export FORCE_QWENVL_VIDEO_READER=torchcodec
export VIDEO_MAX_PIXELS=131072
export VIDEO_MAX_TOKEN_NUM=128       # 与训练时保持视觉分辨率一致
# export FPS_MAX_FRAMES=768
# 不再限制帧数（注释或删掉 FPS_MAX_FRAMES=64），只保留必要基础变量
unset FPS_MAX_FRAMES

CKPT="/workspace/abc130k/ckpt/sft_lora/checkpoint-400"
TAG="$(basename "$CKPT")"
TMP_MERGED="/tmp/${TAG}_merged"
OUT_PRED="/workspace/abc130k/preds_${TAG}.jsonl"

# 1. 纯 CPU 合并 LoRA（0 GPU 显存，不影响训练）
rm -rf "$TMP_MERGED"
CUDA_VISIBLE_DEVICES="0" swift export \
  --adapters "$CKPT" \
  --merge_lora true \
  --output_dir "$TMP_MERGED"

# 2. 限显存 vLLM 推理（35% = ~28GB；若该卡当前完全空闲可调回 0.75）
CUDA_VISIBLE_DEVICES=0 swift infer \
  --model "$TMP_MERGED" \
  --val_dataset /workspace/abc130k/datasets/val.jsonl \
  --infer_backend vllm \
  --vllm_gpu_memory_utilization 0.35 \
  --vllm_enforce_eager true \
  --vllm_max_model_len 32768 \
  --vllm_engine_kwargs '{"max_num_batched_tokens": 32768}' \
  --vllm_limit_mm_per_prompt '{"video": 1}' \
  --max_new_tokens 4096 \
  --write_batch_size 8 \
  --result_path "$OUT_PRED"

# 3. 清理临时目录，纯 CPU 算分（0 GPU 显存）
rm -rf "$TMP_MERGED"
CUDA_VISIBLE_DEVICES="" python3 /workspace/gypdd/captioning/eval_predictions.py \
  --val-jsonl /workspace/abc130k/datasets/val.jsonl \
  --predictions "$OUT_PRED"
