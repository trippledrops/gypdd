#!/usr/bin/env bash
# RunPod GPU pod setup & validation script for Qwen3-VL-8B (LoRA SFT + GRPO)
# on ABC-130k (/workspace/abc130k).
#
# Uses the proven isolated cu130 + uv + torch-constraint + Astral prebuilt
# flash-attn + torchcodec stack (no source compilation, no decord deadlocks).
#
# Usage:
#   bash captioning/setup_gpu.sh                   # Full install + validate
#   RECREATE_VENV=1 bash captioning/setup_gpu.sh   # Wipe & rebuild /workspace/venv
#   SKIP_INSTALL=1 bash captioning/setup_gpu.sh    # Validation only (fast)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace/abc130k}"
VENV_DIR="${VENV_DIR:-/workspace/venv}"
REWARDS_PY="${REWARDS_PY:-${SCRIPT_DIR}/abc_rewards.py}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-VL-8B-Instruct}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"
RECREATE_VENV="${RECREATE_VENV:-0}"

echo "============================================================"
echo " ABC-130k Qwen3-VL GPU Setup & Validation (cu130 + uv)"
echo " Workspace: ${WORKSPACE_DIR}"
echo " Venv:      ${VENV_DIR}"
echo "============================================================"

# 1. System dependencies (ffmpeg for torchcodec, tmux for long runs).
if [[ "${SKIP_INSTALL}" != "1" ]]; then
  if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
    echo "Installing system dependencies (ffmpeg, git, tmux, ninja-build)..."
    DEBIAN_FRONTEND=noninteractive apt-get update && \
      DEBIAN_FRONTEND=noninteractive apt-get install -y ffmpeg git tmux ninja-build
  fi
fi

# 2. Ensure uv is installed.
export PATH="${HOME}/.local/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if [[ -f "${HOME}/.local/bin/env" ]]; then
  set +u
  # shellcheck disable=SC1091
  source "${HOME}/.local/bin/env"
  set -u
fi

# 3. Create/activate clean isolated Python 3.12 venv (NO --system-site-packages,
#    so RunPod's older system torch/cu129 never leaks in).
if [[ "${RECREATE_VENV}" == "1" && -d "${VENV_DIR}" ]]; then
  echo "Removing existing venv at ${VENV_DIR} (RECREATE_VENV=1)..."
  rm -rf "${VENV_DIR}"
fi
if [[ ! -d "${VENV_DIR}" ]]; then
  echo "Creating isolated Python 3.12 venv at ${VENV_DIR}..."
  uv venv "${VENV_DIR}" --python 3.12 --seed
fi
set +u
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
set -u
echo "Active python: $(which python3) ($(python3 --version)) | uv $(uv --version)"

# 4. Install proven cu130 stack with strict torch constraint.
if [[ "${SKIP_INSTALL}" != "1" ]]; then
  echo ""
  echo "Installing vLLM + matching cu130 PyTorch..."
  uv pip install "vllm==0.33.0" --torch-backend=cu130

  # Pin exact torch version so no later package silently upgrades/downgrades it.
  python3 -c 'import torch; print("torch==" + torch.__version__.split("+")[0])' > /tmp/torch-constraint.txt
  echo "Pinned torch constraint: $(cat /tmp/torch-constraint.txt)"

  echo "Installing ms-swift, transformers, qwen-vl-utils, and training deps..."
  uv pip install -c /tmp/torch-constraint.txt \
    "ms-swift==4.6.2" \
    "transformers>=5.17,<5.21" \
    "qwen-vl-utils>=0.0.14" \
    av \
    tensorboard \
    peft \
    liger-kernel \
    deepspeed \
    einops \
    packaging \
    ninja


  echo "Installing prebuilt flash-attn & causal-conv1d from Astral cu130 index..."
  uv pip install -c /tmp/torch-constraint.txt \
    --index https://wheels.astral.sh/simple/cu130/ \
    causal-conv1d \
    flash-attn

  echo "Configuring deadlock-free video reader (torchcodec instead of decord)..."
  uv pip uninstall decord || true
  uv pip install -c /tmp/torch-constraint.txt "torchcodec>=0.11"
else
  echo "Skipping package install (SKIP_INSTALL=1)."
fi

# 5. Export runtime env vars (and persist in ~/.bashrc if not already present).
export FORCE_QWENVL_VIDEO_READER=torchcodec
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

grep -qxF "source ${VENV_DIR}/bin/activate" ~/.bashrc 2>/dev/null || \
  echo "source ${VENV_DIR}/bin/activate" >> ~/.bashrc
grep -qxF "export FORCE_QWENVL_VIDEO_READER=torchcodec" ~/.bashrc 2>/dev/null || \
  echo "export FORCE_QWENVL_VIDEO_READER=torchcodec" >> ~/.bashrc
grep -qxF "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" ~/.bashrc 2>/dev/null || \
  echo "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" >> ~/.bashrc

uv pip install sentence-transformers scipy

# 6. Hardware summary & Python validation suite.
echo ""
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
python3 "${SCRIPT_DIR}/validate_gpu_env.py" \
  --workspace-dir "${WORKSPACE_DIR}" \
  --rewards-py "${REWARDS_PY}" \
  --model-id "${MODEL_ID}"

# 7. Freeze tested environment lockfile.
mkdir -p "${WORKSPACE_DIR}"
uv pip freeze > "${WORKSPACE_DIR}/requirements-gpu.lock.txt"

echo ""
echo "============================================================"
echo " Setup & Validation Complete!"
echo " Saved lockfile: ${WORKSPACE_DIR}/requirements-gpu.lock.txt"
echo "============================================================"


