source /opt/swift-env/bin/activate   # or /workspace/venv/bin/activate
export USE_HF=1
export HF_HOME=/workspace/hf_cache
export FORCE_QWENVL_VIDEO_READER=torchcodec
export VIDEO_MAX_PIXELS=131072
export FPS_MAX_FRAMES=64

CKPT="/workspace/abc130k/ckpt/sft_lora/checkpoint-200"   # <-- pick your checkpoint
TAG="$(basename "$CKPT")"
TMP_MERGED="/tmp/${TAG}_merged"
OUT_PRED="/workspace/abc130k/preds_${TAG}.jsonl"

# 1. Merge LoRA + aligner into temp local NVMe (~20s)
rm -rf "$TMP_MERGED"
CUDA_VISIBLE_DEVICES=0 swift export \
  --adapters "$CKPT" \
  --merge_lora true \
  --output_dir "$TMP_MERGED"

# 2. Fast vLLM inference on val.jsonl
CUDA_VISIBLE_DEVICES=0 swift infer \
  --model "$TMP_MERGED" \
  --val_dataset /workspace/abc130k/datasets/val.jsonl \
  --infer_backend vllm \
  --vllm_max_model_len 16384 \
  --vllm_limit_mm_per_prompt '{"video": 1}' \
  --max_new_tokens 1024 \
  --result_path "$OUT_PRED"

# 3. Clean up temp merged weights & score predictions
rm -rf "$TMP_MERGED"
python3 captioning/eval_predictions.py \
  --val-jsonl /workspace/abc130k/datasets/val.jsonl \
  --predictions "$OUT_PRED"