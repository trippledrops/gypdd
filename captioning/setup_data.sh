# Phase A — Data Prep (on a 16 vCPU pod)

pip install -U huggingface_hub hf_xet mcap mcap-protobuf-support av numpy tqdm
# Optional if XDOF/ABC-130k needs auth or higher rate limits:
export HF_TOKEN=$(cat /workspace/hf_token.txt)

# 1a. Sanity-check MCAP topics on 1 episode first
python3 /workspace/gypdd/captioning/prepare_abc130k_qwen3vl.py --inspect-only

# 1b. Generate SFT (5k) + GRPO (1.5k) + Val (500) -> /workspace/abc130k/datasets/*.jsonl
# Use --tier pilot for a quick test, or --keyframes-only for max speed.
# Add --tile-width 448 to match VIDEO_MAX_PIXELS=131072 in run_training.sh.
python3 /workspace/gypdd/captioning/prepare_abc130k_qwen3vl.py \
  --tier sweet_spot \
  --num-workers 15 \
  --download-workers 6 \
  --keyframe-snap-sec 0.2

