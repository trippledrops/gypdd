# Qwen3.5 Temporal Grounding

## Charades (Streaming)

Run temporal grounding on the first 5 Charades `test` (`480p`) videos using on-demand HTTP Range streaming (no full dataset download required):

```bash
python3 /workspace/gypdd/src/qwen/qwen_35/run_qwen35_temporal_grounding.py \
  --dataset_source HuggingFaceM4/charades \
  --dataset_config 480p \
  --split test \
  --streaming \
  --max_samples 5 \
  --output_file /workspace/charades_test_5_results.jsonl
```

## ActivityNet Captions

```bash
python /workspace/run_qwen35_temporal_grounding.py \
  --model_id "Qwen/Qwen3.5-9B" \
  --video_dir "/workspace/ActivityNet_Captions/Activity_Videos" \
  --dataset_source "friedrichor/ActivityNet_Captions" \
  --split "val3" \
  --max_samples 20 \
  --nframes 64 \
  --output_file "/workspace/val1_grounding_results.jsonl"
```
