#!/usr/bin/env bash
# RunPod GPU pod setup & validation script for Qwen3-VL-8B (LoRA SFT + GRPO)
# on ABC-130k (/workspace/abc130k).
#
# Usage:
#   bash setup_gpu.sh              # Install deps + run all validations
#   SKIP_INSTALL=1 bash setup_gpu.sh  # Validation only (fast)

set -euo pipefail

WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace/abc130k}"
DATASETS_DIR="${WORKSPACE_DIR}/datasets"
REWARDS_PY="${WORKSPACE_DIR}/abc_rewards.py"
SKIP_INSTALL="${SKIP_INSTALL:-0}"

echo "============================================================"
echo " ABC-130k Qwen3-VL GPU Setup & Validation"
echo " Workspace: ${WORKSPACE_DIR}"
echo "============================================================"

# ------------------------------------------------------------------
# 1. Install dependencies
# ------------------------------------------------------------------
if [[ "${SKIP_INSTALL}" != "1" ]]; then
  echo ""
  echo "[1/5] Installing Python packages (ms-swift, vllm, qwen-vl-utils, flash-attn)..."
  python3 -m pip install -U pip wheel setuptools packaging ninja
  python3 -m pip install -U \
    ms-swift \
    vllm \
    qwen-vl-utils \
    decord \
    av \
    huggingface_hub \
    accelerate \
    peft \
    deepspeed

  # Install flash-attn (uses prebuilt wheel if available, otherwise builds).
  if ! python3 -c "import flash_attn" >/dev/null 2>&1; then
    echo "Installing flash-attn..."
    python3 -m pip install flash-attn --no-build-isolation
  else
    echo "flash-attn already installed."
  fi
else
  echo "[1/5] Skipping pip install (SKIP_INSTALL=1)."
fi

# ------------------------------------------------------------------
# 2. GPU & CUDA Hardware Check
# ------------------------------------------------------------------
echo ""
echo "[2/5] Checking GPUs, CUDA, and bf16 support..."
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

python3 - <<'EOF'
import sys
import torch

assert torch.cuda.is_available(), "CUDA is not available!"
n_gpus = torch.cuda.device_count()
print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | GPUs: {n_gpus}")

for i in range(n_gpus):
    props = torch.cuda.get_device_properties(i)
    vram_gb = props.total_memory / (1024 ** 3)
    print(f"  GPU {i}: {props.name} ({vram_gb:.1f} GB VRAM, cc {props.major}.{props.minor})")
    if vram_gb < 70:
        print(f"  WARNING: GPU {i} has <70 GB VRAM; 8B video GRPO may OOM.", file=sys.stderr)

assert torch.cuda.is_bf16_supported(), "bf16 not supported on this GPU!"
if n_gpus < 2:
    print("WARNING: <2 GPUs detected. Recommended setup is 2x H100 80GB for GRPO.", file=sys.stderr)
print("GPU hardware check PASSED.")
EOF

# ------------------------------------------------------------------
# 3. Core ML Stack Verification (ms-swift, vllm, flash-attn, decord)
# ------------------------------------------------------------------
echo ""
echo "[3/5] Verifying ms-swift, vllm, flash-attn, qwen_vl_utils, and decord..."
python3 - <<'EOF'
import importlib

for pkg in ("swift", "vllm", "flash_attn", "qwen_vl_utils", "decord", "av", "peft", "deepspeed"):
    mod = importlib.import_module(pkg)
    ver = getattr(mod, "__version__", "installed")
    print(f"  OK: {pkg} ({ver})")
EOF

swift --help >/dev/null && echo "  OK: swift CLI reachable"

# ------------------------------------------------------------------
# 4. Validate GRPO Reward Plugin (abc_rewards.py)
# ------------------------------------------------------------------
echo ""
echo "[4/5] Validating GRPO reward plugin (${REWARDS_PY})..."
if [[ -f "${REWARDS_PY}" ]]; then
  python3 "${REWARDS_PY}"
  python3 - "${REWARDS_PY}" <<'EOF'
import importlib.util
import sys

plugin_path = sys.argv[1]
spec = importlib.util.spec_from_file_location("abc_rewards", plugin_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

try:
    from swift.rewards import orms
except ImportError:
    from swift.plugin import orms

for key in ("abc_format", "abc_temporal_iou", "abc_semantic"):
    assert key in orms, f"Reward '{key}' not registered in ms-swift orms!"
print("  OK: abc_format, abc_temporal_iou, abc_semantic registered in ms-swift.")
EOF
else
  echo "  WARNING: ${REWARDS_PY} not found yet. Copy abc_rewards.py into ${WORKSPACE_DIR}/ before GRPO."
fi

# ------------------------------------------------------------------
# 5. Validate Prepared ABC-130k Datasets & Video Readability
# ------------------------------------------------------------------
echo ""
echo "[5/5] Validating datasets under ${DATASETS_DIR}..."
python3 - "${DATASETS_DIR}" <<'EOF'
import json
from pathlib import Path
import sys
import decord

datasets_dir = Path(sys.argv[1])
if not datasets_dir.exists():
    print(f"  WARNING: {datasets_dir} does not exist yet. Run prepare_abc130k_qwen3vl.py first.")
    sys.exit(0)

for split in ("sft", "grpo", "val"):
    path = datasets_dir / f"{split}.jsonl"
    if not path.exists():
        print(f"  WARNING: Missing {path}")
        continue

    n_lines = 0
    checked_videos = 0
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            n_lines += 1
            if idx < 5:  # Spot-check first 5 records per split
                rec = json.loads(line)
                assert "messages" in rec and "videos" in rec, f"{path}:{idx} missing messages/videos"
                if split in ("grpo", "val"):
                    assert "solution" in rec, f"{path}:{idx} missing solution"
                    sol = json.loads(rec["solution"])
                    assert "subtask-annotation" in sol and len(sol["subtask-annotation"]) > 0
                    assert "data" in sol["subtask-annotation"][0]
                for vpath in rec["videos"]:
                    vp = Path(vpath)
                    assert vp.exists(), f"Missing video referenced in {path}:{idx}: {vp}"
                    vr = decord.VideoReader(str(vp))
                    assert len(vr) >= 2, f"Video too short ({len(vr)} frames): {vp}"
                    checked_videos += 1

    print(f"  OK: {split}.jsonl -> {n_lines} samples (spot-checked {checked_videos} readable MP4s)")
EOF

echo ""
echo "============================================================"
echo " Setup & Validation Complete!"
echo "============================================================"

