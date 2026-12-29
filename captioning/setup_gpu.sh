#!/usr/bin/env bash
# RunPod GPU pod setup & validation script for Qwen3-VL-8B (LoRA SFT + GRPO)
# on ABC-130k (/workspace/abc130k).
#
# Usage:
#   bash captioning/setup_gpu.sh                 # Install deps + validate
#   SKIP_INSTALL=1 bash captioning/setup_gpu.sh  # Validation only (fast)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace/abc130k}"
VENV_DIR="${VENV_DIR:-/workspace/venv}"
REWARDS_PY="${REWARDS_PY:-${SCRIPT_DIR}/abc_rewards.py}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"

echo "============================================================"
echo " ABC-130k Qwen3-VL GPU Setup & Validation"
echo " Workspace: ${WORKSPACE_DIR}"
echo " Venv:      ${VENV_DIR}"
echo "============================================================"

# 1. Ensure uv is installed and activate persistent venv on Network Volume.
export PATH="${HOME}/.local/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "Creating persistent venv at ${VENV_DIR} with uv (--system-site-packages)..."
  uv venv --system-site-packages "${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
echo "Active python: $(which python3) ($(python3 --version)) | uv $(uv --version)"

# 2. Install Python dependencies.
if [[ "${SKIP_INSTALL}" != "1" ]]; then
  echo ""
  echo "Installing Python packages with uv..."
  uv pip install -U wheel setuptools packaging ninja
  uv pip install -U vllm
  uv pip install -U \
    ms-swift \
    qwen-vl-utils \
    av \
    huggingface_hub \
    accelerate \
    peft \
    deepspeed

  # Optional decord (no wheel on Python 3.12+; PyAV handles video fallback).
  if ! python3 -c "import decord" >/dev/null 2>&1; then
    uv pip install decord || uv pip install eva-decord || \
      echo "INFO: decord/eva-decord unavailable; using PyAV."
  fi

  # Prebuilt flash-attn wheel only (never compile from source; PyTorch SDPA is used otherwise).
  if ! python3 -c "import flash_attn" >/dev/null 2>&1; then
    uv pip install --only-binary=flash-attn flash-attn || \
      echo "INFO: no prebuilt flash-attn wheel for this torch/CUDA; will use PyTorch SDPA."
  fi
else
  echo "Skipping package install (SKIP_INSTALL=1)."
fi

# 3. Hardware summary & Python validation suite.
echo ""
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
python3 "${SCRIPT_DIR}/validate_gpu_env.py" \
  --workspace-dir "${WORKSPACE_DIR}" \
  --rewards-py "${REWARDS_PY}"

# 4. Freeze tested environment lockfile.
mkdir -p "${WORKSPACE_DIR}"
uv pip freeze > "${WORKSPACE_DIR}/requirements-gpu.lock.txt"

echo ""
echo "============================================================"
echo " Setup & Validation Complete!"
echo " Saved lockfile: ${WORKSPACE_DIR}/requirements-gpu.lock.txt"
echo " To activate later: source ${VENV_DIR}/bin/activate"
echo "============================================================"

