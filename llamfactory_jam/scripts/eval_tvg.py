import json
import re
import sys


def extract_interval(text: str):
    if "</think>" in text:
        text = text.split("</think>")[-1]
    m = re.search(r"\{[^{}]*\}", text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        s, e = float(obj["start"]), float(obj["end"])
        return (s, e) if (0.0 <= s < e) else None
    except Exception:
        return None


def tiou(ps, pe, gs, ge):
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 0 else 0.0


def main(pred_jsonl: str):
    ious = []
    valid = 0
    total = 0
    with open(pred_jsonl) as f:
        for line in f:
            row = json.loads(line)
            gt = extract_interval(row["label"])
            if gt is None:
                continue
            total += 1
            pred = extract_interval(row["predict"])
            if pred is None:
                ious.append(0.0)
            else:
                valid += 1
                ious.append(tiou(pred[0], pred[1], gt[0], gt[1]))

    r03 = sum(x >= 0.3 for x in ious) / total
    r05 = sum(x >= 0.5 for x in ious) / total
    r07 = sum(x >= 0.7 for x in ious) / total
    miou = sum(ious) / total
    print(f"Samples: {total} | Valid JSON: {valid/total:.2%}")
    print(f"R@1 IoU@0.3: {r03:.4f} | IoU@0.5: {r05:.4f} | IoU@0.7: {r07:.4f} | mIoU: {miou:.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
