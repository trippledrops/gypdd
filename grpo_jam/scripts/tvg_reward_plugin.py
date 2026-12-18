import json
import re
from typing import Any, List, Optional, Tuple

try:
    from  swift.rewards import ORM, orms
except ImportError:
    from swift.plugin import ORM, orms

FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
JSON_OBJ_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
BRACKET_RE = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")
RANGE_SEC_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?\s*(?:to|-|–|~)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?",
    re.IGNORECASE,
)
MMSS_RANGE_RE = re.compile(
    r"(\d{1,2}):(\d{2}(?:\.\d+)?)\s*(?:to|-|–|~)\s*(\d{1,2}):(\d{2}(?:\.\d+)?)",
    re.IGNORECASE,
)


def _to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    return str(completion)


def _extract_final_part(text: str) -> str:
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1]
    return text


def _parse_strict_json(raw: str) -> Optional[Tuple[float, float]]:
    try:
        obj = json.loads(raw.strip())
    except Exception:
        return None
    if not isinstance(obj, dict) or set(obj.keys()) != {"start", "end"}:
        return None
    try:
        s, e = float(obj["start"]), float(obj["end"])
    except (TypeError, ValueError):
        return None
    if e <= s:
        return None
    return s, e


def _parse_interval_loose(final_text: str) -> Optional[Tuple[float, float]]:
    """宽松提取区间，保证 GRPO 初期即使格式略有偏差也能拿到 tIoU 梯度"""
    s_text = final_text.strip()
    m_fence = FENCE_RE.match(s_text)
    if m_fence:
        s_text = m_fence.group(1).strip()

    # 1) 优先标准 JSON
    iv = _parse_strict_json(s_text)
    if iv is not None:
        return iv

    # 2) 正文中嵌入的 JSON 对象
    for chunk in reversed(JSON_OBJ_RE.findall(final_text)):
        iv = _parse_strict_json(chunk)
        if iv is not None:
            return iv

    # 3) 方括号 [s, e]
    m = BRACKET_RE.findall(final_text)
    if m:
        s, e = float(m[-1][0]), float(m[-1][1])
        if e > s:
            return s, e

    # 4) 兜底 MM:SS - MM:SS
    m_mmss = MMSS_RANGE_RE.findall(final_text)
    if m_mmss:
        m1, s1, m2, s2 = m_mmss[-1]
        s, e = int(m1) * 60 + float(s1), int(m2) * 60 + float(s2)
        if e > s:
            return s, e

    # 5) 兜底 "12.5 to 34.0" / "12.5s - 34.0s"
    m_sec = RANGE_SEC_RE.findall(final_text)
    if m_sec:
        s, e = float(m_sec[-1][0]), float(m_sec[-1][1])
        if e > s:
            return s, e

    return None


class VtgFormatORM(ORM):
    """要求闭合 </think> 且输出合法 JSON（纯 JSON=1.0，带 ```json 代码块=0.5，其他=0.0）"""

    def __call__(
        self,
        completions: List[Any],
        duration: Optional[List[float]] = None,
        **kwargs,
    ) -> List[float]:
        rewards: List[float] = []
        durs = duration if duration is not None else [None] * len(completions)
        for comp, dur in zip(completions, durs):
            text = _to_text(comp)
            if "</think>" not in text:
                rewards.append(0.0)
                continue
            tail = _extract_final_part(text).strip()

            iv = _parse_strict_json(tail)
            score = 1.0
            if iv is None:
                m_fence = FENCE_RE.match(tail)
                if m_fence:
                    iv = _parse_strict_json(m_fence.group(1))
                    score = 0.5

            if iv is None:
                rewards.append(0.0)
                continue
            s, e = iv
            if s < 0.0 or e <= s or (dur is not None and e > float(dur) + 1.0):
                rewards.append(0.0)
                continue
            rewards.append(score)
        return rewards


class VtgTiouORM(ORM):
    """宽松解析后的连续 Temporal IoU (0.0 ~ 1.0)"""

    def __call__(
        self,
        completions: List[Any],
        solution: List[List[float]],
        duration: Optional[List[float]] = None,
        **kwargs,
    ) -> List[float]:
        rewards: List[float] = []
        durs = duration if duration is not None else [None] * len(completions)
        for comp, gt, dur in zip(completions, solution, durs):
            text = _to_text(comp)
            if "</think>" not in text or not gt or len(gt) != 2:
                rewards.append(0.0)
                continue
            iv = _parse_interval_loose(_extract_final_part(text))
            if iv is None:
                rewards.append(0.0)
                continue

            ps, pe = iv
            gs, ge = float(gt[0]), float(gt[1])
            if dur is not None:
                ps = max(0.0, min(ps, float(dur)))
                pe = max(0.0, min(pe, float(dur)))
            if pe <= ps or ge <= gs:
                rewards.append(0.0)
                continue

            inter = max(0.0, min(pe, ge) - max(ps, gs))
            union = (pe - ps) + (ge - gs) - inter
            tiou = inter / union if union > 0.0 else 0.0
            rewards.append(float(tiou))
        return rewards


orms["vtg_format"] = VtgFormatORM
orms["vtg_tiou"] = VtgTiouORM
