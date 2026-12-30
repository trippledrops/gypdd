#!/usr/bin/env bash
# End-to-end Qwen3-VL-8B fine-tuning pipeline (LoRA SFT -> Merge -> LoRA GRPO
# -> Merge -> Validation Inference) on ABC-130k for a 2x H100 80GB RunPod pod.
#
# Usage:
#   bash run_training.sh
#   SKIP_SFT=1 bash run_training.sh    # Resume from Stage 2 (GRPO)
#   SKIP_GRPO=1 bash run_training.sh   # Run SFT + merge only

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace/abc130k}"
VENV_DIR="${VENV_DIR:-/workspace/venv}"
DATASETS_DIR="${WORKSPACE_DIR}/datasets"
CKPT_DIR="${WORKSPACE_DIR}/ckpt"
TB_DIR="${TB_DIR:-${WORKSPACE_DIR}/tensorboard}"
REWARDS_PY="${REWARDS_PY:-${SCRIPT_DIR}/abc_rewards.py}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-VL-8B-Instruct}"
ROLLOUT_PORT="${ROLLOUT_PORT:-8000}"
SKIP_SFT="${SKIP_SFT:-0}"
SKIP_GRPO="${SKIP_GRPO:-0}"
AUTO_RESUME="${AUTO_RESUME:-1}"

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
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-64}"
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

ROLLOUT_PID=""
cleanup() {
  if [[ -n "${ROLLOUT_PID}" ]] && kill -0 "${ROLLOUT_PID}" 2>/dev/null; then
    echo "Stopping vLLM rollout server (PID ${ROLLOUT_PID})..."
    kill "${ROLLOUT_PID}" 2>/dev/null || true
    wait "${ROLLOUT_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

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
    --max_length 16384 \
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
  echo "Skipping Stage 1 (SKIP_SFT=1). Expecting ${CKPT_DIR}/sft_merged."
fi

# ------------------------------------------------------------------
# Stage 2: LoRA GRPO (GPU 0 = vLLM Rollout, GPU 1 = Trainer) + Merge
# ------------------------------------------------------------------
if [[ "${SKIP_GRPO}" != "1" ]]; then
  NUM_GPUS="$(nvidia-smi -L | wc -l)"
  if [[ "${NUM_GPUS}" -lt 2 ]]; then
    echo "ERROR: Stage 2 GRPO requires >=2 GPUs (GPU 0 rollout + GPU 1 trainer), found ${NUM_GPUS}." >&2
    exit 1
  fi
  echo "============================================================"
  echo " Stage 2: LoRA GRPO (GPU 0 rollout, GPU 1 trainer)"
  echo "============================================================"
  if [[ ! -f "${REWARDS_PY}" ]]; then
    echo "ERROR: Missing reward plugin ${REWARDS_PY}" >&2
    exit 1
  fi

  ROLLOUT_LOG="${WORKSPACE_DIR}/rollout.log"
  echo "Launching vLLM rollout server on GPU 0 (port ${ROLLOUT_PORT})..."
  CUDA_VISIBLE_DEVICES=0 swift rollout \
    --model "${CKPT_DIR}/sft_merged" \
    --vllm_tensor_parallel_size 1 \
    --vllm_gpu_memory_utilization 0.85 \
    --vllm_max_model_len 16384 \
    --vllm_limit_mm_per_prompt '{"video": 1}' \
    --host 127.0.0.1 \
    --port "${ROLLOUT_PORT}" \
    > "${ROLLOUT_LOG}" 2>&1 &
  ROLLOUT_PID=$!

  echo "Waiting for vLLM rollout server (log: ${ROLLOUT_LOG})..."
  READY=0
  for _ in $(seq 1 150); do
    if ! kill -0 "${ROLLOUT_PID}" 2>/dev/null; then
      echo "ERROR: vLLM rollout server exited early. Last 40 lines of ${ROLLOUT_LOG}:" >&2
      tail -n 40 "${ROLLOUT_LOG}" >&2
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${ROLLOUT_PORT}/health/" >/dev/null 2>&1 \
      || curl -sf "http://127.0.0.1:${ROLLOUT_PORT}/health" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 2
  done
  if [[ "${READY}" != "1" ]]; then
    echo "ERROR: vLLM rollout server timed out after 300s." >&2
    tail -n 40 "${ROLLOUT_LOG}" >&2
    exit 1
  fi
  echo "vLLM rollout server is READY (PID ${ROLLOUT_PID})."

  GRPO_RESUME_ARGS=()
  if [[ "${AUTO_RESUME}" == "1" ]]; then
    EXISTING_GRPO_CKPT="$(ls -td "${CKPT_DIR}/grpo_lora"/checkpoint-* 2>/dev/null | head -n 1 || true)"
    if [[ -n "${EXISTING_GRPO_CKPT}" ]]; then
      echo "Auto-resuming GRPO from ${EXISTING_GRPO_CKPT}"
      GRPO_RESUME_ARGS=(--resume_from_checkpoint "${EXISTING_GRPO_CKPT}")
    fi
  fi

  CUDA_VISIBLE_DEVICES=1 swift rlhf \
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
    --vllm_mode server \
    --vllm_server_host 127.0.0.1 \
    --vllm_server_port "${ROLLOUT_PORT}" \
    --vllm_server_timeout 240 \
    --external_plugins "${REWARDS_PY}" \
    --reward_funcs abc_format abc_temporal_iou abc_semantic \
    --reward_weights 0.2 0.4 0.4 \
    --num_generations 4 \
    --max_completion_length 1024 \
    --torch_dtype bfloat16 \
    --attn_impl "${ATTN_IMPL}" \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-5 \
    --beta 0.04 \
    --gradient_checkpointing true \
    --save_steps 200 \
    --logging_steps 5 \
    --report_to tensorboard \
    --logging_dir "${TB_DIR}/grpo" \
    --save_total_limit 2 \
    --add_version false \
    --output_dir "${CKPT_DIR}/grpo_lora"

  # Free GPU 0 before final merge & validation inference.
  cleanup
  ROLLOUT_PID=""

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
CUDA_VISIBLE_DEVICES=0 swift infer \
  --model "${EVAL_MODEL}" \
  --val_dataset "${DATASETS_DIR}/val.jsonl" \
  --infer_backend vllm \
  --vllm_max_model_len 16384 \
  --vllm_limit_mm_per_prompt '{"video": 1}' \
  --max_new_tokens 1024 \
  --result_path "${WORKSPACE_DIR}/val_predictions.jsonl"

echo "Done! Predictions saved to ${WORKSPACE_DIR}/val_predictions.jsonl"

