import re
from typing import Any, List
try:
    from  swift.rewards import ORM, orms
except ImportError:
    from swift.plugin import ORM, orms

THINK_ANS_RE = re.compile(
    r"^\s*<think>.*?</think>\s*<answer>(.*?)</answer>\s*$",
    re.DOTALL,
)
ANS_ONLY_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
INTERVAL_RE = re.compile(
    r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)


def _to_text(completion: Any) -> str:
    """兼容 str 或多轮 chat list[dict] 输出"""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    return str(completion)


def _parse_interval(text: str):
    m_ans = ANS_ONLY_RE.search(text)
    if not m_ans:
        return None
    m_iv = INTERVAL_RE.search(m_ans.group(1))
    if not m_iv:
        return None
    try:
        s, e = float(m_iv.group(1)), float(m_iv.group(2))
    except ValueError:
        return None
    if e <= s:
        return None
    return s, e


class VtgFormatORM(ORM):
    """严格检查 <think>...</think><answer>[start, end]</answer> 及合法区间"""

    def __call__(self, completions: List[Any], duration: List[float] | None = None, **kwargs) -> List[float]:
        rewards = []
        durs = duration if duration is not None else [None] * len(completions)
        for comp, dur in zip(completions, durs):
            text = _to_text(comp)
            m_full = THINK_ANS_RE.match(text)
            if not m_full:
                rewards.append(0.0)
                continue
            iv = _parse_interval(text)
            if iv is None:
                rewards.append(0.0)
                continue
            s, e = iv
            if s < 0.0 or (dur is not None and e > float(dur) + 1.0):
                rewards.append(0.0)
                continue
            rewards.append(1.0)
        return rewards


class VtgTiouORM(ORM):
    """计算连续 Temporal IoU (0.0 ~ 1.0)"""

    def __call__(
        self,
        completions: List[Any],
        solution: List[List[float]],
        duration: List[float] | None = None,
        **kwargs,
    ) -> List[float]:
        rewards = []
        durs = duration if duration is not None else [None] * len(completions)
        for comp, gt, dur in zip(completions, solution, durs):
            text = _to_text(comp)
            iv = _parse_interval(text)
            if iv is None or not gt or len(gt) != 2:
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


class VtgLengthPenaltyORM(ORM):
    """软性长度惩罚：
    理想生成长度（含思考）控制在 300 tokens 内。
    超过 300 词的部分线性扣分，最多扣 0.4 分，倒逼模型精简思考。
    """

    def __call__(self, completions: List[Any], **kwargs) -> List[float]:
        rewards = []
        for comp in completions:
            text = _to_text(comp)
            # 粗略估计 Token 数量 (按空格切分)
            token_len = len(text.split())
            if token_len <= 300:
                rewards.append(0.0)
            else:
                # 每多出 50 个 token 扣除 0.05 分，惩罚上限为 0.4 分
                penalty = min(0.4, (token_len - 300) / 50 * 0.05)
                rewards.append(-float(penalty))
        return rewards


orms["vtg_format"] = VtgFormatORM
orms["vtg_tiou"] = VtgTiouORM
orms["vtg_length_penalty"] = VtgLengthPenaltyORM

