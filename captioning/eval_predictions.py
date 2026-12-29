#!/usr/bin/env python3
"""Evaluate swift infer predictions on ABC-130k val.jsonl using abc_rewards.py.

Scores predictions with the exact GRPO reward functions (abc_format,
abc_temporal_iou, abc_semantic, plus weighted total), breaks down Overall vs.
Seen Tasks vs. Unseen Tasks to expose overfitting, and optionally compares
SFT vs. GRPO side-by-side.

Usage:
  # Score a single prediction file:
  python3 captioning/eval_predictions.py \
      --val-jsonl /workspace/abc130k/datasets/val.jsonl \
      --predictions /workspace/abc130k/val_predictions.jsonl

  # Compare SFT baseline vs. GRPO model:
  python3 captioning/eval_predictions.py \
      --val-jsonl /workspace/abc130k/datasets/val.jsonl \
      --baseline /workspace/abc130k/sft_val_predictions.jsonl \
      --predictions /workspace/abc130k/val_predictions.jsonl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import statistics
from typing import Any


def _load_rewards_module(rewards_py: Path) -> Any:
  spec = importlib.util.spec_from_file_location("abc_rewards", str(rewards_py))
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
  rows: list[dict[str, Any]] = []
  with path.open("r", encoding="utf-8") as f:
    for line in f:
      line = line.strip()
      if line:
        rows.append(json.loads(line))
  return rows


def _extract_response(rec: dict[str, Any]) -> str:
  for key in ("response", "prediction", "output", "text"):
    if key in rec and isinstance(rec[key], str):
      return rec[key]
  msgs = rec.get("messages")
  if isinstance(msgs, list) and msgs and msgs[-1].get("role") == "assistant":
    return str(msgs[-1].get("content", ""))
  return ""


def score_predictions(
    val_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    rewards_mod: Any,
    weights: tuple[float, float, float] = (0.2, 0.4, 0.4),
) -> list[dict[str, Any]]:
  n = min(len(val_rows), len(pred_rows))
  if len(val_rows) != len(pred_rows):
    print(
        f"WARNING: val.jsonl has {len(val_rows)} rows, predictions has "
        f"{len(pred_rows)} rows; evaluating first {n}."
    )

  completions = [_extract_response(pred_rows[i]) for i in range(n)]
  solutions = [str(val_rows[i]["solution"]) for i in range(n)]

  fmt_scores = rewards_mod.ABCFormatReward()(completions)
  tiou_scores = rewards_mod.ABCTemporalIoUReward()(completions, solution=solutions)
  sem_scores = rewards_mod.ABCSemanticReward()(completions, solution=solutions)

  w_fmt, w_tiou, w_sem = weights
  results: list[dict[str, Any]] = []
  for i in range(n):
    meta = val_rows[i].get("metadata", {})
    total = w_fmt * fmt_scores[i] + w_tiou * tiou_scores[i] + w_sem * sem_scores[i]
    results.append({
        "idx": i,
        "episode_id": meta.get("episode_id", f"ep_{i}"),
        "task": meta.get("task", "unknown"),
        "is_unseen_task": bool(meta.get("is_unseen_task", False)),
        "fmt": fmt_scores[i],
        "tiou": tiou_scores[i],
        "sem": sem_scores[i],
        "total": round(total, 4),
        "response": completions[i],
        "solution": solutions[i],
    })
  return results


def _summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
  if not rows:
    return {"n": 0, "fmt": 0.0, "tiou": 0.0, "sem": 0.0, "total": 0.0}
  return {
      "n": len(rows),
      "fmt": statistics.mean(r["fmt"] for r in rows),
      "tiou": statistics.mean(r["tiou"] for r in rows),
      "sem": statistics.mean(r["sem"] for r in rows),
      "total": statistics.mean(r["total"] for r in rows),
  }


def _print_table(title: str, results: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
  groups = {
      "Overall": results,
      "Seen tasks": [r for r in results if not r["is_unseen_task"]],
      "Unseen tasks": [r for r in results if r["is_unseen_task"]],
  }
  summaries = {name: _summarize(rows) for name, rows in groups.items()}

  print(f"\n=== {title} ===")
  print(f"{'Split':<15} {'N':>5} {'Format':>9} {'TempIoU':>9} {'Semantic':>9} {'Total':>9}")
  print("-" * 60)
  for name, s in summaries.items():
    if s["n"] == 0:
      continue
    print(
        f"{name:<15} {int(s['n']):>5} {s['fmt']:>9.4f} {s['tiou']:>9.4f} "
        f"{s['sem']:>9.4f} {s['total']:>9.4f}"
    )
  return summaries


def main() -> None:
  script_dir = Path(__file__).resolve().parent
  p = argparse.ArgumentParser(description="Score ABC-130k val predictions.")
  p.add_argument(
      "--val-jsonl",
      type=Path,
      default=Path("/workspace/abc130k/datasets/val.jsonl"),
  )
  p.add_argument("--predictions", type=Path, required=True)
  p.add_argument(
      "--baseline",
      type=Path,
      default=None,
      help="Optional baseline predictions (e.g. SFT) to compute delta vs. GRPO.",
  )
  p.add_argument(
      "--rewards-py",
      type=Path,
      default=script_dir / "abc_rewards.py",
  )
  p.add_argument(
      "--show-worst",
      type=int,
      default=3,
      help="Print N lowest-scoring examples for qualitative inspection.",
  )
  args = p.parse_args()

  rewards_mod = _load_rewards_module(args.rewards_py)
  val_rows = _load_jsonl(args.val_jsonl)
  pred_rows = _load_jsonl(args.predictions)

  cur_results = score_predictions(val_rows, pred_rows, rewards_mod)
  cur_summary = _print_table(f"Predictions ({args.predictions.name})", cur_results)

  if args.baseline is not None:
    base_rows = _load_jsonl(args.baseline)
    base_results = score_predictions(val_rows, base_rows, rewards_mod)
    base_summary = _print_table(f"Baseline ({args.baseline.name})", base_results)

    print("\n=== Delta (Predictions - Baseline) ===")
    print(f"{'Split':<15} {'dFormat':>9} {'dTempIoU':>9} {'dSemantic':>9} {'dTotal':>9}")
    print("-" * 54)
    for name in ("Overall", "Seen tasks", "Unseen tasks"):
      cs, bs = cur_summary[name], base_summary[name]
      if cs["n"] == 0 or bs["n"] == 0:
        continue
      print(
          f"{name:<15} {cs['fmt']-bs['fmt']:>+9.4f} {cs['tiou']-bs['tiou']:>+9.4f} "
          f"{cs['sem']-bs['sem']:>+9.4f} {cs['total']-bs['total']:>+9.4f}"
      )

  if args.show_worst > 0 and cur_results:
    print(f"\n=== Worst {args.show_worst} Examples ===")
    for r in sorted(cur_results, key=lambda x: x["total"])[: args.show_worst]:
      print(
          f"  [{r['episode_id']}] task={r['task']} unseen={r['is_unseen_task']} "
          f"total={r['total']:.3f} (fmt={r['fmt']:.2f}, tiou={r['tiou']:.2f}, sem={r['sem']:.2f})"
      )
      print(f"    PRED: {r['response'][:200]}")
      print(f"    GT:   {r['solution'][:200]}")


if __name__ == "__main__":
  main()

