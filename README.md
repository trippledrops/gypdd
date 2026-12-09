# gypdd

## Qwen3.5 Temporal Grounding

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

