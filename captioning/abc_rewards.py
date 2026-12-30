#!/usr/bin/env python3
"""ms-swift GRPO reward plugin for ABC-130k dense video captioning (Qwen3-VL, no-thinking).

Aligned with `annotation.mcap` schema (`/subtask-annotation`):
  {"subtask-annotation": [{"start": 0.0, "end": 4.2, "data": "..."}, ...]}

Registers three verifiable rewards:
  - `abc_format`:       JSON schema (`subtask-annotation` list of {start, end, data}),
                        clean/fenced JSON (no prose penalty for ```json```), valid
                        timestamps within duration, non-overlapping chronological order.
  - `abc_temporal_iou`: Hungarian 1-to-1 matched F1-weighted Temporal IoU.
  - `abc_semantic`:     Mandatory CPU BGE semantic similarity (baseline-calibrated,
                        no F1 fallback) with robotics left/right & antonym hard gate
                        and smooth temporal gating (`min(1.0, tiou / 0.5)`).

Requirements:
  pip install sentence-transformers scipy

Usage with ms-swift:
  swift rlhf --rlhf_type grpo \
      --external_plugins /workspace/abc130k/abc_rewards.py \
      --reward_funcs abc_format abc_temporal_iou abc_semantic \
      --reward_weights 0.2 0.4 0.4 \
      ...
"""

from __future__ import annotations

from functools import lru_cache
import json
import os
import re
from typing import Any, Optional

from scipy.optimize import linear_sum_assignment
from sentence_transformers import SentenceTransformer

try:
  from swift.rewards import ORM, orms
except ImportError:
  try:
    from swift.plugin import ORM, orms
  except ImportError:
    class ORM:  # type: ignore[no-redef]
      pass

    orms: dict[str, Any] = {}


_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_LEFT_WORDS = frozenset({"left"})
_RIGHT_WORDS = frozenset({"right"})

# 机器人高频反义动作对（命中完全相反方向时施加强惩罚）
_ANTONYM_PAIRS = (
    (
        frozenset({"pick", "pickup", "grasp", "grab", "lift", "take", "hold"}),
        frozenset({"place", "put", "drop", "release", "set", "lay"}),
    ),
    (
        frozenset({"open", "unzip", "unscrew", "uncap"}),
        frozenset({"close", "shut", "zip", "screw", "cap"}),
    ),
    (
        frozenset({"fold"}),
        frozenset({"unfold", "flatten", "spread"}),
    ),
    (
        frozenset({"insert", "plug", "push"}),
        frozenset({"pull", "remove", "extract", "unplug"}),
    ),
)

_SEM_MODEL_NAME = os.environ.get("ABC_SEM_MODEL", "BAAI/bge-small-en-v1.5")
_SEM_BASELINE = float(os.environ.get("ABC_SEM_BASELINE", "0.55"))
_SEM_ENCODER: Optional[SentenceTransformer] = None
MAX_SUBTASK_NUM = 150

def _get_sem_encoder() -> SentenceTransformer:
  """强制加载 CPU 语义向量模型；加载失败直接抛异常（Fail-Fast）。"""
  global _SEM_ENCODER
  if _SEM_ENCODER is None:
    _SEM_ENCODER = SentenceTransformer(_SEM_MODEL_NAME, device="cpu")
  return _SEM_ENCODER


def _to_text(completion: Any) -> Any:
  if isinstance(completion, (str, dict)):
    return completion
  if isinstance(completion, list) and completion:
    last = completion[-1]
    if isinstance(last, dict):
      return str(last.get("content", ""))
  return str(completion)


def _extract_json_obj(raw: Any) -> tuple[Optional[dict[str, Any]], str]:
  """返回 (json_obj, cleanliness)，cleanliness 为 'clean' | 'fenced' | 'prose' | 'invalid'."""
  raw = _to_text(raw)
  if isinstance(raw, dict):
    return raw, "clean"
  if not isinstance(raw, str):
    return None, "invalid"

  stripped = raw.strip()

  # 1) 纯净 JSON
  if stripped.startswith("{") and stripped.endswith("}"):
    try:
      obj = json.loads(stripped)
      if isinstance(obj, dict):
        return obj, "clean"
    except (json.JSONDecodeError, TypeError):
      pass

  # 2) ```json ... ``` 代码块包裹（合法且不扣分）
  match = _CODE_FENCE_RE.match(stripped)
  if match:
    candidate = match.group(1).strip()
    cleanliness = "fenced"
  else:
    # 3) 前后夹杂废话时回退提取最外层 {...}
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first == -1 or last == -1 or last <= first:
      return None, "invalid"
    candidate = stripped[first : last + 1]
    cleanliness = "prose"

  try:
    obj = json.loads(candidate)
  except (json.JSONDecodeError, TypeError):
    return None, "invalid"
  return (obj, cleanliness) if isinstance(obj, dict) else (None, "invalid")


def _parse_subtasks(
    obj: Optional[dict[str, Any]],
) -> tuple[tuple[float, float, str], ...]:
  """解析 [(start, end, data), ...]，不截断越界时间戳以保留 tIoU 自然惩罚。"""
  if not obj:
    return ()
  raw_subtasks = obj.get("subtask-annotation")
  if not isinstance(raw_subtasks, list):
    return ()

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
  return tuple(parsed)


def _temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
  inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
  union = (a[1] - a[0]) + (b[1] - b[0]) - inter
  return inter / union if union > 1e-6 else 0.0


def _robotics_polarity_multiplier(a_norm: str, b_norm: str) -> float:
  """对左右手写反、核心操作反义（pick vs place / open vs close 等）施加硬惩罚。"""
  toks_a = set(_TOKEN_RE.findall(a_norm))
  toks_b = set(_TOKEN_RE.findall(b_norm))

  a_l, a_r = bool(toks_a & _LEFT_WORDS), bool(toks_a & _RIGHT_WORDS)
  b_l, b_r = bool(toks_b & _LEFT_WORDS), bool(toks_b & _RIGHT_WORDS)
  if (a_l and not a_r and b_r and not b_l) or (a_r and not a_l and b_l and not b_r):
    return 0.15

  for grp_pos, grp_neg in _ANTONYM_PAIRS:
    a_p, a_n = bool(toks_a & grp_pos), bool(toks_a & grp_neg)
    b_p, b_n = bool(toks_b & grp_pos), bool(toks_b & grp_neg)
    if (a_p and not a_n and b_n and not b_p) or (a_n and not a_p and b_p and not b_n):
      return 0.15

  return 1.0


@lru_cache(maxsize=8192)
def _encode_sentence_cached(text_norm: str) -> tuple[float, ...]:
  vec = _get_sem_encoder().encode(
      text_norm, normalize_embeddings=True, show_progress_bar=False
  )
  return tuple(float(x) for x in vec)


@lru_cache(maxsize=16384)
def _text_similarity(a: str, b: str) -> float:
  """纯 BGE 去基线语义相似度 × 机器人左右手/反义动作硬门控。"""
  a_norm = a.lower().strip()
  b_norm = b.lower().strip()
  if not a_norm or not b_norm:
    return 0.0
  if a_norm == b_norm:
    return 1.0

  polarity = _robotics_polarity_multiplier(a_norm, b_norm)
  va = _encode_sentence_cached(a_norm)
  vb = _encode_sentence_cached(b_norm)
  cos = sum(x * y for x, y in zip(va, vb))
  bge_sim = max(0.0, (cos - _SEM_BASELINE) / max(1e-6, 1.0 - _SEM_BASELINE))
  return float(min(1.0, max(0.0, bge_sim * polarity)))


@lru_cache(maxsize=4096)
def _match_segments(
    preds: tuple[tuple[float, float, str], ...],
    gts: tuple[tuple[float, float, str], ...],
) -> tuple[tuple[int, int, float, float], ...]:
  """Hungarian 全局最优 1-to-1 匹配，强制要求 tiou > 0（结果缓存供多 reward 复用）。"""
  if not preds or not gts:
    return ()

  n_p, n_g = len(preds), len(gts)
  tiou_mat = [[0.0] * n_g for _ in range(n_p)]
  tsim_mat = [[0.0] * n_g for _ in range(n_p)]
  cost = [[0.0] * n_g for _ in range(n_p)]

  for pi, (ps, pe, pl) in enumerate(preds):
    for gi, (gs, ge, gl) in enumerate(gts):
      tiou = _temporal_iou((ps, pe), (gs, ge))
      if tiou <= 0.0:
        continue
      tsim = _text_similarity(pl, gl)
      tiou_mat[pi][gi] = tiou
      tsim_mat[pi][gi] = tsim
      joint = 0.5 * tiou + 0.5 * (tsim * min(1.0, tiou / 0.5))
      cost[pi][gi] = -joint

  row_ind, col_ind = linear_sum_assignment(cost)
  matched = [
      (int(pi), int(gi), tiou_mat[pi][gi], tsim_mat[pi][gi])
      for pi, gi in zip(row_ind, col_ind)
      if tiou_mat[pi][gi] > 0.0
  ]
  return tuple(matched)


class ABCFormatReward(ORM):
  """校验 JSON 结构（clean/fenced 均不扣分）、非越界时间戳、顺序非重叠分段及条数上限。"""

  def __call__(
      self,
      completions: list[Any],
      duration: Optional[list[float]] = None,
      **kwargs: Any,
  ) -> list[float]:
    durs = duration if duration is not None else kwargs.get("duration")
    if durs is None:
      durs = [None] * len(completions)

    rewards: list[float] = []
    for text, dur in zip(completions, durs):
      obj, cleanliness = _extract_json_obj(text)
      if obj is None:
        rewards.append(0.0)
        continue

      raw_subtasks = obj.get("subtask-annotation")
      if (
          not isinstance(raw_subtasks, list)
          or not raw_subtasks
          or len(raw_subtasks) > MAX_SUBTASK_NUM
      ):
        rewards.append(0.1)
        continue

      # 1) 纯净 JSON 与 ```json``` 均给满分 0.4；夹杂多余废话扣分
      score = {"clean": 0.4, "fenced": 0.4, "prose": 0.15}.get(cleanliness, 0.0)

      # 2) 条目有效率 + duration 越界检查
      parsed = _parse_subtasks(obj)
      valid_cnt = sum(
          1 for _, e, _ in parsed if dur is None or e <= float(dur) + 1.0
      )
      score += 0.3 * (valid_cnt / len(raw_subtasks))

      # 3) 时间顺序且不严重重叠（允许 0.5s 轻微交界容差）
      if len(parsed) >= 2:
        non_overlap_pairs = sum(
            1
            for i in range(1, len(parsed))
            if parsed[i][0] >= parsed[i - 1][1] - 0.5
            and parsed[i][1] > parsed[i - 1][1]
        )
        score += 0.3 * (non_overlap_pairs / (len(parsed) - 1))
      elif len(parsed) == 1:
        score += 0.3

      rewards.append(round(min(1.0, score), 4))
    return rewards


class ABCTemporalIoUReward(ORM):
  """Hungarian 1-to-1 匹配后的 Soft-F1 Temporal IoU。"""

  def __call__(
      self,
      completions: list[Any],
      solution: Optional[list[Any]] = None,
      **kwargs: Any,
  ) -> list[float]:
    solutions = solution if solution is not None else kwargs.get("solution", [])
    rewards: list[float] = []
    for pred_text, gt_text in zip(completions, solutions):
      preds = _parse_subtasks(_extract_json_obj(pred_text)[0])
      gts = _parse_subtasks(_extract_json_obj(gt_text)[0])
      if not preds or not gts:
        rewards.append(0.0)
        continue

      matched = _match_segments(preds, gts)
      total_tiou = sum(tiou for _, _, tiou, _ in matched)
      f1_tiou = (2.0 * total_tiou) / (len(preds) + len(gts))
      rewards.append(round(min(1.0, max(0.0, f1_tiou)), 4))
    return rewards


class ABCSemanticReward(ORM):
  """平滑时间门控的 Soft-F1 语义匹配（强制 BGE，堵死 tiou==0 白嫖，重罚左右手/反义动作）。"""

  def __call__(
      self,
      completions: list[Any],
      solution: Optional[list[Any]] = None,
      **kwargs: Any,
  ) -> list[float]:
    solutions = solution if solution is not None else kwargs.get("solution", [])
    rewards: list[float] = []
    for pred_text, gt_text in zip(completions, solutions):
      preds = _parse_subtasks(_extract_json_obj(pred_text)[0])
      gts = _parse_subtasks(_extract_json_obj(gt_text)[0])
      if not preds or not gts:
        rewards.append(0.0)
        continue

      matched = _match_segments(preds, gts)
      weighted_sim = sum(
          tsim * min(1.0, tiou / 0.5) for _, _, tiou, tsim in matched
      )
      subtask_f1 = (2.0 * weighted_sim) / (len(preds) + len(gts))
      rewards.append(round(min(1.0, max(0.0, subtask_f1)), 4))
    return rewards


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
          {"start": 8.8, "end": 12.0, "data": "Put the eraser onto the table."},
      ],
  })
  fenced_pred = f"```json\n{good_pred}\n```"
  # 反例 1：左右手和动作方向全写反
  wrong_polarity_pred = json.dumps({
      "subtask-annotation": [
          {"start": 0.0, "end": 4.0, "data": "Release the whiteboard at the center of the board."},
          {"start": 4.0, "end": 9.0, "data": "Wipe the right half of the whiteboard."},
          {"start": 9.0, "end": 12.0, "data": "Pick up the eraser from the table."},
      ],
  })
  # 反例 2：文字全对但时间完全错位（tiou == 0）
  zero_iou_pred = json.dumps({
      "subtask-annotation": [
          {"start": 50.0, "end": 54.0, "data": "Hold the whiteboard at the center of the board."},
          {"start": 54.0, "end": 59.0, "data": "Wipe the left half of the whiteboard."},
          {"start": 59.0, "end": 62.0, "data": "Place the eraser back on the table."},
      ],
  })

  preds = [good_pred, fenced_pred, wrong_polarity_pred, zero_iou_pred, "not valid json"]
  gts = [gt] * len(preds)
  durs = [12.0] * len(preds)

  fmt = ABCFormatReward()(preds, duration=durs)
  tiou = ABCTemporalIoUReward()(preds, solution=gts)
  sem = ABCSemanticReward()(preds, solution=gts)

  print(f"model={_SEM_MODEL_NAME} | baseline={_SEM_BASELINE}")
  print(f"fmt ={fmt}\ntiou={tiou}\nsem ={sem}")
  assert fmt[0] == 1.0 and fmt[1] == 1.0 and fmt[4] == 0.0
  assert tiou[0] > 0.85 and tiou[3] == 0.0
  assert sem[0] > 0.70 and sem[2] < 0.25 and sem[3] == 0.0
  print("abc_rewards self-test PASSED!")


if __name__ == "__main__":
  _run_self_test()
