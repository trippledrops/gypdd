#!/usr/bin/env bash
# End-to-end Qwen3-VL-8B fine-tuning pipeline (LoRA SFT -> Merge -> LoRA GRPO
# -> Merge -> Validation Inference) on ABC-130k for a 2x H100 80GB RunPod pod.
#
# Usage:
#   bash run_training.sh
#   SKIP_SFT=1 bash run_training.sh    # Resume from Stage 2 (GRPO) using sft_merged
#   SKIP_SFT=1 SFT_CKPT=/workspace/abc130k/ckpt/sft_lora/checkpoint-400 bash run_training.sh
#   SKIP_SFT=1 GRPO_BETA=0.0 bash run_training.sh  # Skip ref-model forward (~30% faster)
#   SKIP_GRPO=1 bash run_training.sh   # Run SFT + merge only

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace/abc130k}"
VENV_DIR="${VENV_DIR:-/opt/swift-env}"
DATASETS_DIR="${WORKSPACE_DIR}/datasets"
CKPT_DIR="${WORKSPACE_DIR}/ckpt"
TB_DIR="${TB_DIR:-${WORKSPACE_DIR}/tensorboard}"
REWARDS_PY="${REWARDS_PY:-${SCRIPT_DIR}/abc_rewards.py}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-VL-8B-Instruct}"
SFT_CKPT="${SFT_CKPT:-}"
SKIP_SFT="${SKIP_SFT:-0}"
SKIP_GRPO="${SKIP_GRPO:-0}"
AUTO_RESUME="${AUTO_RESUME:-1}"

# vLLM & GRPO settings (57344 covers FPS_MAX_FRAMES=768 at 640x600 + 4096 completion)
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-57344}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.55}"
GRPO_BS="${GRPO_BS:-1}"
GRPO_GEN_BS="${GRPO_GEN_BS:-16}"
GRPO_MAX_COMPLETION_LEN="${GRPO_MAX_COMPLETION_LEN:-4096}"
GRPO_MAX_PROMPT_LEN="${GRPO_MAX_PROMPT_LEN:-$((VLLM_MAX_MODEL_LEN - GRPO_MAX_COMPLETION_LEN))}"
GRPO_TRUNCATION_STRATEGY="${GRPO_TRUNCATION_STRATEGY:-left}"
GRPO_NUM_ITERATIONS="${GRPO_NUM_ITERATIONS:-2}"
GRPO_BETA="${GRPO_BETA:-0.04}"
GRPO_VLLM_ENABLE_LORA="${GRPO_VLLM_ENABLE_LORA:-false}"
GRPO_IS_LEVEL="${GRPO_IS_LEVEL:-token}"
GRPO_ROLLOUT_IS_MODE="${GRPO_ROLLOUT_IS_MODE:-token_truncate}"
GRPO_ROLLOUT_IS_THRESHOLD="${GRPO_ROLLOUT_IS_THRESHOLD:-2.0}"
VLLM_ENGINE_KWARGS="${VLLM_ENGINE_KWARGS:-}"
if [[ -z "${VLLM_ENGINE_KWARGS}" ]]; then
  VLLM_ENGINE_KWARGS="{\"max_num_batched_tokens\": ${VLLM_MAX_MODEL_LEN}}"
fi

if [[ -f "${VENV_DIR}/bin/activate" ]]; then
  set +u
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  set -u
fi

export PYTHONUNBUFFERED=1
export USE_HF=1
export FORCE_QWENVL_VIDEO_READER=torchcodec
export VIDEO_MAX_PIXELS="${VIDEO_MAX_PIXELS:-131072}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-768}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

if [[ -z "${HF_TOKEN:-}" && -f /workspace/hf_token.txt ]]; then
  export HF_TOKEN="$(tr -d '[:space:]' < /workspace/hf_token.txt)"
fi
if [[ -n "${HF_TOKEN:-}" && ! -f "${HF_HOME}/token" ]]; then
  HF_HOME="${HF_HOME}" hf auth login --token "${HF_TOKEN}" >/dev/null 2>&1 || true
fi

# Auto-select attention backend: flash_attn if installed, otherwise PyTorch SDPA.
if [[ -z "${ATTN_IMPL:-}" ]]; then
  if python3 -c "import flash_attn" >/dev/null 2>&1; then
    ATTN_IMPL="flash_attn"
  else
    ATTN_IMPL="sdpa"
  fi
fi
echo "Using attention implementation: ${ATTN_IMPL}"

# Auto-enable Liger kernel for GRPO when liger-kernel >= 0.7.0 is installed.
if [[ -z "${GRPO_USE_LIGER:-}" ]]; then
  if python3 -c "import importlib.metadata as m; from packaging.version import parse; raise SystemExit(0 if parse(m.version('liger-kernel')) >= parse('0.7.0') else 1)" >/dev/null 2>&1; then
    GRPO_USE_LIGER="true"
  else
    GRPO_USE_LIGER="false"
  fi
fi
echo "GRPO use_liger_kernel: ${GRPO_USE_LIGER}"

find_latest_ckpt() {
  local dir="$1"
  local ckpt
  ckpt="$(ls -td "${dir}"/checkpoint-* 2>/dev/null | head -n 1 || true)"
  if [[ -z "${ckpt}" ]]; then
    echo "ERROR: No checkpoint-* found under ${dir}" >&2
    exit 1
  fi
  echo "${ckpt}"
}

mkdir -p "${CKPT_DIR}" "${TB_DIR}"
echo "TensorBoard logs: ${TB_DIR}"
echo "  View with: tensorboard --logdir ${TB_DIR} --host 0.0.0.0 --port 6006"

# ------------------------------------------------------------------
# Stage 1: LoRA SFT (Both GPUs — DDP) + Merge
# ------------------------------------------------------------------
if [[ "${SKIP_SFT}" != "1" ]]; then
  NUM_GPUS="$(nvidia-smi -L | wc -l)"
  SFT_BS="${SFT_BS:-2}"
  SFT_GRAD_CKPT="${SFT_GRAD_CKPT:-true}"
  USE_LIGER="${USE_LIGER:-true}"
  if [[ "${NUM_GPUS}" -ge 2 ]]; then
    SFT_ENV=(CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 MASTER_ADDR=127.0.0.1)
    SFT_NPROC=2
    SFT_GRAD_ACCUM=4
  else
    # On 1 GPU, omit NPROC_PER_NODE to avoid torch.distributed.run rendezvous hangs.
    SFT_ENV=(CUDA_VISIBLE_DEVICES=0)
    SFT_NPROC=1
    SFT_GRAD_ACCUM=8
  fi
  SFT_RESUME_ARGS=()
  if [[ "${AUTO_RESUME}" == "1" ]]; then
    EXISTING_SFT_CKPT="$(ls -td "${CKPT_DIR}/sft_lora"/checkpoint-* 2>/dev/null | head -n 1 || true)"
    if [[ -n "${EXISTING_SFT_CKPT}" ]]; then
      echo "Auto-resuming SFT from ${EXISTING_SFT_CKPT}"
      SFT_RESUME_ARGS=(--resume_from_checkpoint "${EXISTING_SFT_CKPT}")
    fi
  fi
  echo "============================================================"
  echo " Stage 1: LoRA SFT (${SFT_NPROC}x GPU, bs=${SFT_BS}, grad_accum=${SFT_GRAD_ACCUM}, attn=${ATTN_IMPL}, liger=${USE_LIGER}, grad_ckpt=${SFT_GRAD_CKPT})"
  echo "============================================================"
  env "${SFT_ENV[@]}" swift sft \
    "${SFT_RESUME_ARGS[@]}" \
    --model "${MODEL_ID}" \
    --use_hf true \
    --tuner_type lora \
    --lora_rank 32 \
    --lora_alpha 64 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner false \
    --dataset "${DATASETS_DIR}/sft.jsonl" \
    --split_dataset_ratio 0.05 \
    --torch_dtype bfloat16 \
    --attn_impl "${ATTN_IMPL}" \
    --use_liger_kernel "${USE_LIGER}" \
    --num_train_epochs 2 \
    --per_device_train_batch_size "${SFT_BS}" \
    --gradient_accumulation_steps "${SFT_GRAD_ACCUM}" \
    --dataloader_num_workers 4 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --max_length 32768 \
    --gradient_checkpointing "${SFT_GRAD_CKPT}" \
    --save_strategy steps \
    --save_steps 100 \
    --eval_strategy steps \
    --eval_steps 100 \
    --logging_steps 10 \
    --report_to tensorboard \
    --logging_dir "${TB_DIR}/sft" \
    --save_total_limit 3 \
    --add_version false \
    --output_dir "${CKPT_DIR}/sft_lora"

  SFT_CKPT="$(find_latest_ckpt "${CKPT_DIR}/sft_lora")"
  echo "Merging SFT LoRA checkpoint: ${SFT_CKPT} -> ${CKPT_DIR}/sft_merged"
  rm -rf "${CKPT_DIR}/sft_merged"
  CUDA_VISIBLE_DEVICES=0 swift export \
    --adapters "${SFT_CKPT}" \
    --merge_lora true \
    --output_dir "${CKPT_DIR}/sft_merged"
else
  if [[ -n "${SFT_CKPT}" ]]; then
    echo "Skipping Stage 1 (SKIP_SFT=1). Merging explicit SFT_CKPT=${SFT_CKPT} -> ${CKPT_DIR}/sft_merged"
    rm -rf "${CKPT_DIR}/sft_merged"
    CUDA_VISIBLE_DEVICES=0 swift export \
      --adapters "${SFT_CKPT}" \
      --merge_lora true \
      --output_dir "${CKPT_DIR}/sft_merged"
  elif [[ ! -d "${CKPT_DIR}/sft_merged" ]]; then
    SFT_CKPT="$(find_latest_ckpt "${CKPT_DIR}/sft_lora")"
    echo "Skipping Stage 1 (SKIP_SFT=1). Merging latest ${SFT_CKPT} -> ${CKPT_DIR}/sft_merged"
    CUDA_VISIBLE_DEVICES=0 swift export \
      --adapters "${SFT_CKPT}" \
      --merge_lora true \
      --output_dir "${CKPT_DIR}/sft_merged"
  else
    echo "Skipping Stage 1 (SKIP_SFT=1). Reusing existing ${CKPT_DIR}/sft_merged."
  fi
fi

# ------------------------------------------------------------------
# Stage 2: LoRA GRPO (2x GPU Colocate: DDP Training + DP vLLM Rollout) + Merge
# ------------------------------------------------------------------
if [[ "${SKIP_GRPO}" != "1" ]]; then
  if [[ ! -f "${REWARDS_PY}" ]]; then
    echo "ERROR: Missing reward plugin ${REWARDS_PY}" >&2
    exit 1
  fi

  NUM_GPUS="$(nvidia-smi -L | wc -l)"
  if [[ "${NUM_GPUS}" -ge 2 ]]; then
    GRPO_ENV=(CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 MASTER_ADDR=127.0.0.1)
    GRPO_NPROC=2
    GRPO_GRAD_ACCUM="${GRPO_GRAD_ACCUM:-4}"
  else
    GRPO_ENV=(CUDA_VISIBLE_DEVICES=0)
    GRPO_NPROC=1
    GRPO_GRAD_ACCUM="${GRPO_GRAD_ACCUM:-8}"
  fi

  GRPO_RESUME_ARGS=()
  if [[ "${AUTO_RESUME}" == "1" ]]; then
    EXISTING_GRPO_CKPT="$(ls -td "${CKPT_DIR}/grpo_lora"/checkpoint-* 2>/dev/null | head -n 1 || true)"
    if [[ -n "${EXISTING_GRPO_CKPT}" ]]; then
      echo "Auto-resuming GRPO from ${EXISTING_GRPO_CKPT}"
      GRPO_RESUME_ARGS=(--resume_from_checkpoint "${EXISTING_GRPO_CKPT}")
    fi
  fi

  GRPO_IS_ARGS=(--importance_sampling_level "${GRPO_IS_LEVEL}")
  if [[ -n "${GRPO_ROLLOUT_IS_MODE}" ]]; then
    GRPO_IS_ARGS+=(
      --rollout_importance_sampling_mode "${GRPO_ROLLOUT_IS_MODE}"
      --rollout_importance_sampling_threshold "${GRPO_ROLLOUT_IS_THRESHOLD}"
    )
  fi

  echo "============================================================"
  echo " Stage 2: LoRA GRPO (${GRPO_NPROC}x GPU colocate, bs=${GRPO_BS}, grad_accum=${GRPO_GRAD_ACCUM}, gen_bs=${GRPO_GEN_BS}, num_iter=${GRPO_NUM_ITERATIONS}, max_model_len=${VLLM_MAX_MODEL_LEN}, liger=${GRPO_USE_LIGER}, beta=${GRPO_BETA}, rollout_is=${GRPO_ROLLOUT_IS_MODE:-off})"
  echo "============================================================"

  # Unset PYTORCH_CUDA_ALLOC_CONF so expandable_segments:True does not conflict
  # with vLLM's CuMemAllocator during colocate sleep/wake_up.
  env -u PYTORCH_CUDA_ALLOC_CONF "${GRPO_ENV[@]}" swift rlhf \
    "${GRPO_RESUME_ARGS[@]}" \
    --rlhf_type grpo \
    --model "${CKPT_DIR}/sft_merged" \
    --tuner_type lora \
    --lora_rank 32 \
    --lora_alpha 64 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --dataset "${DATASETS_DIR}/grpo.jsonl" \
    --use_vllm true \
    --vllm_mode colocate \
    --sleep_level 1 \
    --vllm_tensor_parallel_size 1 \
    --vllm_gpu_memory_utilization "${VLLM_GPU_MEM_UTIL}" \
    --vllm_max_model_len "${VLLM_MAX_MODEL_LEN}" \
    --vllm_limit_mm_per_prompt '{"video": 1}' \
    --vllm_engine_kwargs "${VLLM_ENGINE_KWARGS}" \
    --vllm_enable_prefix_caching true \
    --vllm_mm_processor_cache_gb 8 \
    --vllm_enable_lora "${GRPO_VLLM_ENABLE_LORA}" \
    --external_plugins "${REWARDS_PY}" \
    --reward_funcs abc_format abc_temporal_iou abc_semantic \
    --reward_weights 0.2 0.4 0.4 \
    --num_generations 4 \
    --num_iterations "${GRPO_NUM_ITERATIONS}" \
    --generation_batch_size "${GRPO_GEN_BS}" \
    --max_length "${GRPO_MAX_PROMPT_LEN}" \
    --truncation_strategy "${GRPO_TRUNCATION_STRATEGY}" \
    --max_completion_length "${GRPO_MAX_COMPLETION_LEN}" \
    "${GRPO_IS_ARGS[@]}" \
    --torch_dtype bfloat16 \
    --attn_impl "${ATTN_IMPL}" \
    --use_liger_kernel "${GRPO_USE_LIGER}" \
    --num_train_epochs 1 \
    --per_device_train_batch_size "${GRPO_BS}" \
    --gradient_accumulation_steps "${GRPO_GRAD_ACCUM}" \
    --dataloader_num_workers 4 \
    --learning_rate 1e-5 \
    --beta "${GRPO_BETA}" \
    --gradient_checkpointing true \
    --save_steps 25 \
    --logging_steps 5 \
    --report_to tensorboard \
    --logging_dir "${TB_DIR}/grpo" \
    --save_total_limit 2 \
    --add_version false \
    --output_dir "${CKPT_DIR}/grpo_lora"

  GRPO_CKPT="$(find_latest_ckpt "${CKPT_DIR}/grpo_lora")"
  echo "Merging GRPO LoRA checkpoint: ${GRPO_CKPT} -> ${CKPT_DIR}/final_merged"
  rm -rf "${CKPT_DIR}/final_merged"
  CUDA_VISIBLE_DEVICES=0 swift export \
    --adapters "${GRPO_CKPT}" \
    --merge_lora true \
    --output_dir "${CKPT_DIR}/final_merged"
else
  echo "Skipping Stage 2 (SKIP_GRPO=1)."
fi

# ------------------------------------------------------------------
# Stage 3: Validation Inference (GPU 0 via vLLM)
# ------------------------------------------------------------------
EVAL_MODEL="${CKPT_DIR}/final_merged"
if [[ ! -d "${EVAL_MODEL}" ]]; then
  EVAL_MODEL="${CKPT_DIR}/sft_merged"
fi

echo "============================================================"
echo " Stage 3: Validation Inference (${EVAL_MODEL})"
echo "============================================================"
env -u PYTORCH_CUDA_ALLOC_CONF CUDA_VISIBLE_DEVICES=0 swift infer \
  --model "${EVAL_MODEL}" \
  --val_dataset "${DATASETS_DIR}/val.jsonl" \
  --infer_backend vllm \
  --vllm_max_model_len "${VLLM_MAX_MODEL_LEN}" \
  --vllm_limit_mm_per_prompt '{"video": 1}' \
  --vllm_engine_kwargs "${VLLM_ENGINE_KWARGS}" \
  --max_new_tokens 4096 \
  --result_path "${WORKSPACE_DIR}/val_predictions.jsonl"

echo "Done! Predictions saved to ${WORKSPACE_DIR}/val_predictions.jsonl"

