#!/usr/bin/env python3
"""Custom ms-swift GRPO reward plugin for ABC-130k dense video captioning.

Aligned with the actual `annotation.mcap` schema (`/subtask-annotation` with
`timestamp` + `data`), expecting JSON of the form:
  {"subtask-annotation": [{"start": 0.0, "end": 4.2, "data": "..."}, ...]}

Registers three verifiable rewards:
  - `abc_format`:       JSON schema (`subtask-annotation` list of
                        {start, end, data}), valid intervals (0 <= start < end),
                        and chronological ordering.
  - `abc_temporal_iou`: 1-to-1 matched Temporal IoU penalized for missed or
                        hallucinated segments (F1-weighted tIoU).
  - `abc_semantic`:     F1-weighted token/sequence similarity of matched `data`
                        strings.

Usage with ms-swift:
  swift rlhf --rlhf_type grpo \
      --external_plugins /workspace/abc130k/abc_rewards.py \
      --reward_funcs abc_format abc_temporal_iou abc_semantic \
      --reward_weights 0.2 0.4 0.4 \
      ...

Run directly to execute built-in self-tests:
  python3 /workspace/abc130k/abc_rewards.py
"""

from __future__ import annotations

from difflib import SequenceMatcher
import json
import re
from typing import Any

try:
  from swift.rewards import ORM, orms
except ImportError:
  try:
    from swift.plugin import ORM, orms
  except ImportError:
    # Allows running standalone unit tests before ms-swift is installed.
    class ORM:  # type: ignore[no-redef]
      pass

    orms: dict[str, Any] = {}


_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _extract_json_obj(text: str) -> dict[str, Any] | None:
  """Extract and parse a JSON object from model output."""
  if not isinstance(text, str):
    return None
  stripped = text.strip()
  match = _CODE_FENCE_RE.search(stripped)
  if match:
    stripped = match.group(1).strip()

  # Fall back to outermost {...} if extra prose surrounds JSON.
  if not stripped.startswith("{"):
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first == -1 or last == -1 or last <= first:
      return None
    stripped = stripped[first : last + 1]

  try:
    obj = json.loads(stripped)
  except (json.JSONDecodeError, TypeError):
    return None
  return obj if isinstance(obj, dict) else None


def _parse_subtasks(
    obj: dict[str, Any] | None,
) -> list[tuple[float, float, str]]:
  """Parse [(start, end, data), ...] from `obj['subtask-annotation']`."""
  if not obj:
    return []

  raw_subtasks = obj.get("subtask-annotation")
  if not isinstance(raw_subtasks, list):
    return []

  parsed: list[tuple[float, float, str]] = []
  for item in raw_subtasks:
    if not isinstance(item, dict):
      continue
    try:
      start = float(item["start"])
      end = float(item["end"])
    except (KeyError, TypeError, ValueError):
      continue
    data = item.get("data", "")
    if not isinstance(data, str) or not data.strip():
      continue
    if end > start and start >= 0.0:
      parsed.append((start, end, data.strip()))
  return parsed


def _temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
  inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
  union = max(a[1], b[1]) - min(a[0], b[0])
  return inter / union if union > 1e-6 else 0.0


def _text_similarity(a: str, b: str) -> float:
  """Blend token F1 and character SequenceMatcher ratio in [0, 1]."""
  a_norm = a.lower().strip()
  b_norm = b.lower().strip()
  if not a_norm or not b_norm:
    return 0.0
  if a_norm == b_norm:
    return 1.0

  toks_a = set(_TOKEN_RE.findall(a_norm))
  toks_b = set(_TOKEN_RE.findall(b_norm))
  if toks_a and toks_b:
    inter = len(toks_a & toks_b)
    tok_f1 = 2.0 * inter / (len(toks_a) + len(toks_b))
  else:
    tok_f1 = 0.0
  seq_ratio = SequenceMatcher(None, a_norm, b_norm).ratio()
  return 0.6 * tok_f1 + 0.4 * seq_ratio


def _match_segments(
    preds: list[tuple[float, float, str]],
    gts: list[tuple[float, float, str]],
) -> list[tuple[int, int, float, float]]:
  """Greedy 1-to-1 matching by combined (tIoU, text_sim) score.

  Returns list of (pred_idx, gt_idx, tiou, text_sim).
  """
  if not preds or not gts:
    return []

  candidates: list[tuple[float, int, int, float, float]] = []
  for pi, (ps, pe, pl) in enumerate(preds):
    for gi, (gs, ge, gl) in enumerate(gts):
      tiou = _temporal_iou((ps, pe), (gs, ge))
      tsim = _text_similarity(pl, gl)
      score = 0.6 * tiou + 0.4 * tsim
      if tiou > 0.0 or tsim > 0.3:
        candidates.append((score, pi, gi, tiou, tsim))

  candidates.sort(key=lambda x: x[0], reverse=True)
  used_p: set[int] = set()
  used_g: set[int] = set()
  matched: list[tuple[int, int, float, float]] = []
  for _score, pi, gi, tiou, tsim in candidates:
    if pi in used_p or gi in used_g:
      continue
    used_p.add(pi)
    used_g.add(gi)
    matched.append((pi, gi, tiou, tsim))
  return matched


class ABCFormatReward(ORM):
  """Verifies JSON structure (`subtask-annotation`), valid timestamps, and order."""

  def __call__(self, completions: list[str], **kwargs: Any) -> list[float]:
    del kwargs
    rewards: list[float] = []
    for text in completions:
      obj = _extract_json_obj(text)
      if obj is None:
        rewards.append(0.0)
        continue

      raw_subtasks = obj.get("subtask-annotation")
      if not isinstance(raw_subtasks, list) or not raw_subtasks:
        rewards.append(0.1)
        continue

      score = 0.5
      parsed = _parse_subtasks(obj)
      valid_ratio = len(parsed) / len(raw_subtasks)
      score += 0.25 * valid_ratio

      # Reward chronological monotonicity without backward jumps.
      if len(parsed) >= 2:
        mono_pairs = sum(
            1
            for i in range(1, len(parsed))
            if parsed[i][0] >= parsed[i - 1][0]
            and parsed[i][1] >= parsed[i - 1][1]
        )
        score += 0.25 * (mono_pairs / (len(parsed) - 1))
      elif len(parsed) == 1:
        score += 0.25

      rewards.append(round(min(1.0, score), 4))
    return rewards


class ABCTemporalIoUReward(ORM):
  """F1-weighted Temporal IoU between predicted and ground-truth segments."""

  def __call__(
      self,
      completions: list[str],
      solution: list[str] | None = None,
      **kwargs: Any,
  ) -> list[float]:
    solutions = solution if solution is not None else kwargs.get("solution", [])
    rewards: list[float] = []
    for pred_text, gt_text in zip(completions, solutions):
      preds = _parse_subtasks(_extract_json_obj(pred_text))
      gts = _parse_subtasks(_extract_json_obj(gt_text))
      if not preds or not gts:
        rewards.append(0.0)
        continue

      matched = _match_segments(preds, gts)
      total_tiou = sum(tiou for _, _, tiou, _ in matched)
      f1_tiou = (2.0 * total_tiou) / (len(preds) + len(gts))
      rewards.append(round(min(1.0, max(0.0, f1_tiou)), 4))
    return rewards


class ABCSemanticReward(ORM):
  """F1-weighted semantic match of `data` strings across matched segments."""

  def __call__(
      self,
      completions: list[str],
      solution: list[str] | None = None,
      **kwargs: Any,
  ) -> list[float]:
    solutions = solution if solution is not None else kwargs.get("solution", [])
    rewards: list[float] = []
    for pred_text, gt_text in zip(completions, solutions):
      preds = _parse_subtasks(_extract_json_obj(pred_text))
      gts = _parse_subtasks(_extract_json_obj(gt_text))
      if not preds or not gts:
        rewards.append(0.0)
        continue

      matched = _match_segments(preds, gts)
      weighted_sim = sum(
          tsim * (1.0 if tiou >= 0.2 else 0.5) for _, _, tiou, tsim in matched
      )
      subtask_f1 = (2.0 * weighted_sim) / (len(preds) + len(gts))
      rewards.append(round(min(1.0, max(0.0, subtask_f1)), 4))
    return rewards


# Register rewards into ms-swift's global ORM registry.
orms["abc_format"] = ABCFormatReward
orms["abc_temporal_iou"] = ABCTemporalIoUReward
orms["abc_semantic"] = ABCSemanticReward


def _run_self_test() -> None:
  gt = json.dumps({
      "subtask-annotation": [
          {"start": 0.0, "end": 4.0, "data": "Hold the whiteboard at the center of the board."},
          {"start": 4.0, "end": 9.0, "data": "Wipe the left half of the whiteboard."},
          {"start": 9.0, "end": 12.0, "data": "Place the eraser back on the table."},
      ],
  })
  good_pred = json.dumps({
      "subtask-annotation": [
          {"start": 0.2, "end": 4.1, "data": "Hold the whiteboard at the center of the board."},
          {"start": 4.1, "end": 8.8, "data": "Wipe the left side of the whiteboard."},
          {"start": 8.8, "end": 12.0, "data": "Place the eraser back on the table."},
      ],
  })
  bad_pred = "not valid json"

  fmt = ABCFormatReward()([good_pred, bad_pred])
  tiou = ABCTemporalIoUReward()([good_pred, bad_pred], solution=[gt, gt])
  sem = ABCSemanticReward()([good_pred, bad_pred], solution=[gt, gt])

  assert fmt[0] == 1.0 and fmt[1] == 0.0, f"Unexpected fmt: {fmt}"
  assert tiou[0] > 0.85 and tiou[1] == 0.0, f"Unexpected tiou: {tiou}"
  assert sem[0] > 0.85 and sem[1] == 0.0, f"Unexpected sem: {sem}"
  print(f"abc_rewards self-test PASSED: fmt={fmt}, tiou={tiou}, sem={sem}")


if __name__ == "__main__":
  _run_self_test()

