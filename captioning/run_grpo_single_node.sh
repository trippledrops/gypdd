source /opt/swift-env/bin/activate
unset PYTORCH_CUDA_ALLOC_CONF VIDEO_MIN_TOKEN_NUM MODEL_SEQ_LEN VIDEO_TOTAL_PIXELS
export PYTHONUNBUFFERED=1
export USE_HF=1
export FORCE_QWENVL_VIDEO_READER=torchcodec
export VIDEO_MAX_PIXELS=131072
export FPS_MAX_FRAMES=768
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/workspace/hf_cache
export HF_TOKEN="$(tr -d '[:space:]' < /workspace/hf_token.txt)"

# 1. Merge SFT LoRA checkpoint-400 (~30s)
rm -rf /workspace/abc130k/ckpt/sft_merged
CUDA_VISIBLE_DEVICES=0 swift export \
  --adapters /workspace/abc130k/ckpt/sft_lora/checkpoint-400 \
  --merge_lora true \
  --output_dir /workspace/abc130k/ckpt/sft_merged

# 2. Single-H100 GRPO smoke test (2 steps, colocate + sleep_level 1)
CUDA_VISIBLE_DEVICES=0 swift rlhf \
  --rlhf_type grpo \
  --model /workspace/abc130k/ckpt/sft_merged \
  --tuner_type lora \
  --lora_rank 32 \
  --lora_alpha 64 \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner true \
  --dataset /workspace/abc130k/datasets/grpo.jsonl \
  --use_vllm true \
  --vllm_mode colocate \
  --sleep_level 0 \
  --vllm_tensor_parallel_size 1 \
  --vllm_gpu_memory_utilization 0.35 \
  --vllm_max_model_len 32768 \
  --vllm_limit_mm_per_prompt '{"video": 1}' \
  --vllm_engine_kwargs '{"max_num_batched_tokens": 32768}' \
  --external_plugins /workspace/gypdd/captioning/abc_rewards.py \
  --reward_funcs abc_format abc_temporal_iou abc_semantic \
  --reward_weights 0.2 0.4 0.4 \
  --num_generations 4 \
  --max_completion_length 4096 \
  --torch_dtype bfloat16 \
  --attn_impl flash_attn \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --max_steps 2 \
  --learning_rate 1e-5 \
  --beta 0.04 \
  --gradient_checkpointing true \
  --logging_steps 1 \
  --save_steps 2 \
  --add_version false \
  --output_dir /workspace/abc130k/ckpt/grpo_smoke_test

