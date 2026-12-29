# Phase C — Stage 1: LoRA SFT (Both GPUs — DDP)

CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 swift sft \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --train_type lora \
  --lora_rank 32 \
  --lora_alpha 64 \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner false \
  --dataset /workspace/abc130k/datasets/sft.jsonl \
  --val_dataset /workspace/abc130k/datasets/val.jsonl \
  --torch_dtype bfloat16 \
  --attn_impl flash_attn \
  --num_train_epochs 2 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --warmup_ratio 0.05 \
  --max_length 8192 \
  --gradient_checkpointing true \
  --save_steps 500 \
  --eval_steps 500 \
  --output_dir /workspace/abc130k/ckpt/sft_lora

## Merge SFT LoRA into a Standalone Checkpoint
# Replace checkpoint-XXXX with your best checkpoint folder
swift export \
  --adapters /workspace/abc130k/ckpt/sft_lora/checkpoint-XXXX \
  --merge_lora true \
  --output_dir /workspace/abc130k/ckpt/sft_merged

# Phase D — Stage 2: LoRA GRPO (GPU 0 = vLLM Rollout, GPU 1 = Trainer)
# Terminal 1 — Launch vLLM rollout server on GPU 0:
CUDA_VISIBLE_DEVICES=0 swift rollout \
  --model /workspace/abc130k/ckpt/sft_merged \
  --vllm_tensor_parallel_size 1 \
  --vllm_gpu_memory_utilization 0.85 \
  --host 127.0.0.1 \
  --port 8000

# Terminal 2 — Launch LoRA GRPO trainer on GPU 1:
CUDA_VISIBLE_DEVICES=1 swift rlhf \
  --rlhf_type grpo \
  --model /workspace/abc130k/ckpt/sft_merged \
  --train_type lora \
  --lora_rank 32 \
  --lora_alpha 64 \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner true \
  --dataset /workspace/abc130k/datasets/grpo.jsonl \
  --val_dataset /workspace/abc130k/datasets/val.jsonl \
  --use_vllm true \
  --vllm_mode server \
  --vllm_server_host 127.0.0.1 \
  --vllm_server_port 8000 \
  --vllm_server_timeout 240 \
  --external_plugins /workspace/abc130k/abc_rewards.py \
  --reward_funcs abc_format abc_temporal_iou abc_semantic \
  --num_generations 4 \
  --max_completion_length 1024 \
  --torch_dtype bfloat16 \
  --attn_impl flash_attn \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-5 \
  --beta 0.04 \
  --gradient_checkpointing true \
  --save_steps 200 \
  --output_dir /workspace/abc130k/ckpt/grpo_lora

# Phase E — Merge Final Model & Run Validation Inference
swift export \
  --adapters /workspace/abc130k/ckpt/grpo_lora/checkpoint-XXXX \
  --merge_lora true \
  --output_dir /workspace/abc130k/ckpt/final_merged

CUDA_VISIBLE_DEVICES=0 swift infer \
  --model /workspace/abc130k/ckpt/final_merged \
  --val_dataset /workspace/abc130k/datasets/val.jsonl \
  --infer_backend vllm \
  --max_new_tokens 1024 \
  --result_path /workspace/abc130k/val_predictions.jsonl
