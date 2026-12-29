# Phase A — Data Prep (on the CPU pod)

pip install huggingface_hub mcap mcap-protobuf-support av numpy tqdm
# Optional if XDOF/ABC-130k needs auth or higher rate limits:
export HF_TOKEN=$(cat /workspace/hf_token.txt)

# 1a. Sanity-check MCAP topics on 1 episode first
python3 /workspace/gypdd/captioning/prepare_abc130k_qwen3vl.py --inspect-only

# 1b. Generate SFT (5k) + GRPO (1.5k) + Val (500) -> /workspace/abc130k/datasets/*.jsonl
# (Use --tier pilot for a quick 1k/400/200 test run first)
python3 /workspace/gypdd/captioning/prepare_abc130k_qwen3vl.py --tier sweet_spot --num-workers 16

# Optional: reclaim ~85% disk space once videos/ and datasets/ are built
# rm -rf /workspace/abc130k/raw_mcap

