#!/usr/bin/env python3
"""Validate RunPod GPU environment, Qwen3-VL stack, GRPO rewards, and ABC-130k datasets.

Usage:
  python3 captioning/validate_gpu_env.py \
      --workspace-dir /workspace/abc130k \
      --rewards-py captioning/abc_rewards.py
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def check_gpus() -> None:
  print("\n[1/4] Checking GPUs, CUDA, and bf16 support...")
  import torch

  assert torch.cuda.is_available(), "CUDA is not available!"
  n_gpus = torch.cuda.device_count()
  print(f"  PyTorch {torch.__version__} | CUDA {torch.version.cuda} | GPUs: {n_gpus}")

  for i in range(n_gpus):
    props = torch.cuda.get_device_properties(i)
    vram_gb = props.total_memory / (1024**3)
    print(
        f"  GPU {i}: {props.name} ({vram_gb:.1f} GB VRAM, cc {props.major}.{props.minor})"
    )
    if vram_gb < 70:
      print(
          f"  WARNING: GPU {i} has <70 GB VRAM; 8B video GRPO may OOM.",
          file=sys.stderr,
      )

  assert torch.cuda.is_bf16_supported(), "bf16 is not supported on this GPU!"
  if n_gpus < 2:
    print(
        "  WARNING: <2 GPUs detected. Recommended setup is 2x H100 80GB for GRPO.",
        file=sys.stderr,
    )
  print("  OK: GPU hardware check passed.")


def check_ml_stack(model_id: str) -> None:
  print("\n[2/4] Verifying ms-swift, vllm, flash-attn, torchcodec, and model config...")
  required = (
      "swift",
      "vllm",
      "flash_attn",
      "torchcodec",
      "qwen_vl_utils",
      "av",
      "peft",
      "deepspeed",
      "transformers",
  )
  for pkg in required:
    mod = importlib.import_module(pkg)
    ver = getattr(mod, "__version__", "installed")
    print(f"  OK: {pkg} ({ver})")

  print(f"  VIDEO_READER: {os.environ.get('FORCE_QWENVL_VIDEO_READER')}")
  try:
    import decord  # noqa: F401
    print("  WARNING: decord is still installed; uninstall it to avoid video deadlocks.", file=sys.stderr)
  except ImportError:
    print("  OK: decord not installed (using torchcodec)")

  from transformers import AutoConfig
  cfg = AutoConfig.from_pretrained(model_id)
  print(f"  OK: {model_id} config loaded (model_type={cfg.model_type})")

  assert shutil.which("swift") is not None, "'swift' CLI not found on PATH!"
  print("  OK: swift CLI reachable")


def check_rewards(rewards_py: Path) -> None:
  print(f"\n[3/4] Validating GRPO reward plugin ({rewards_py})...")
  if not rewards_py.exists():
    print(f"  WARNING: {rewards_py} not found.", file=sys.stderr)
    return

  subprocess.run([sys.executable, str(rewards_py)], check=True)

  spec = importlib.util.spec_from_file_location("abc_rewards", str(rewards_py))
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)

  try:
    from swift.rewards import orms
  except ImportError:
    from swift.plugin import orms

  for key in ("abc_format", "abc_temporal_iou", "abc_semantic"):
    assert key in orms, f"Reward '{key}' not registered in ms-swift orms!"
  print("  OK: abc_format, abc_temporal_iou, abc_semantic registered in ms-swift.")


def check_datasets(datasets_dir: Path, spot_check: int = 5) -> None:
  print(f"\n[4/4] Validating datasets under {datasets_dir}...")
  if not datasets_dir.exists():
    print(
        f"  WARNING: {datasets_dir} does not exist yet. Run prepare_abc130k_qwen3vl.py first."
    )
    return

  import av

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
        if idx >= spot_check:
          continue
        rec = json.loads(line)
        assert (
            "messages" in rec and "videos" in rec
        ), f"{path}:{idx} missing messages/videos"
        roles = [m["role"] for m in rec["messages"]]
        if split == "sft":
          assert (
              "assistant" in roles
          ), f"{path}:{idx} SFT sample missing assistant message"
        else:
          assert "solution" in rec, f"{path}:{idx} missing solution"
          sol = json.loads(rec["solution"])
          assert (
              "subtask-annotation" in sol and len(sol["subtask-annotation"]) > 0
          ), f"{path}:{idx} solution missing non-empty 'subtask-annotation'"
          assert (
              "data" in sol["subtask-annotation"][0]
          ), f"{path}:{idx} subtask-annotation item missing 'data'"
        for vpath in rec["videos"]:
          vp = Path(vpath)
          assert vp.exists(), f"Missing video referenced in {path}:{idx}: {vp}"
          with av.open(str(vp)) as container:
            n_frames = sum(1 for _ in container.decode(video=0))
          assert n_frames >= 2, f"Video too short ({n_frames} frames): {vp}"
          checked_videos += 1

    print(
        f"  OK: {split}.jsonl -> {n_lines} samples "
        f"(spot-checked {checked_videos} readable MP4s)"
    )


def main() -> None:
  script_dir = Path(__file__).resolve().parent
  parser = argparse.ArgumentParser(
      description="Validate GPU env, ms-swift/vLLM stack, rewards, and datasets."
  )
  parser.add_argument("--workspace-dir", type=Path, default=Path("/workspace/abc130k"))
  parser.add_argument("--rewards-py", type=Path, default=script_dir / "abc_rewards.py")
  parser.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Instruct")
  args = parser.parse_args()

  check_gpus()
  check_ml_stack(args.model_id)
  check_rewards(args.rewards_py)
  check_datasets(args.workspace_dir / "datasets")


if __name__ == "__main__":
  main()

