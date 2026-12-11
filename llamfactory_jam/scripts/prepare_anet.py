import json
import random
from pathlib import Path
from datasets import load_dataset

HF_REPO = "/workspace/ActivityNet_Captions"          # ← 改成你的 HF 数据集名或本地路径
VIDEO_DIR = Path("/workspace/ActivityNet_Captions/Activity_Videos")    # ← 改成你本地 mp4 目录
OUT_DIR = Path("/workspace/ActivityNet_Captions/inputs")

PROMPT_TMPL = (
    '<video>Find the exact start and end timestamps (in seconds) of the event: '
    '"{query}". Reply strictly in JSON format: {{"start": float, "end": float}}.'
)


def find_video(vid: str) -> Path | None:
    for ext in (".mp4", ".mkv", ".webm"):
        for name in (vid, f"v_{vid}"):
            p = VIDEO_DIR / f"{name}{ext}"
            if p.exists() and p.stat().st_size > 10_000:
                return p
    return None


def convert_split(split_data, out_file: Path):
    records = []
    skipped = 0
    for row in split_data:
        vid = str(row["video_id"])           # ← 按你的 HF 字段名核对
        vp = find_video(vid)
        if vp is None:
            skipped += 1
            continue
        duration = float(row["duration"])
        for sent, (s, e) in zip(row["sentences"], row["timestamps"]):
            s = max(0.0, float(s))
            e = min(duration, float(e))
            if e - s < 0.5:
                continue
            records.append({
                "conversations": [
                    {"from": "human", "value": PROMPT_TMPL.format(query=sent.strip())},
                    {"from": "gpt", "value": json.dumps({"start": round(s, 1), "end": round(e, 1)})},
                ],
                "videos": [str(vp)],
            })
    out_file.write_text(json.dumps(records, ensure_ascii=False, indent=2))
    print(f"[{out_file.name}] saved {len(records)} samples (skipped {skipped} missing videos)")
    return records


def main():
    ds = load_dataset(HF_REPO)
    train_recs = convert_split(ds["train"], OUT_DIR / "anet_tvg_train.json")
    val1_recs = convert_split(ds["val1"], OUT_DIR / "anet_tvg_val1.json")   # 若叫 val1 请改键名
    convert_split(ds["val2"], OUT_DIR / "anet_tvg_val2.json")               # 若叫 val2 请改键名

    # 抽 500 条 val_1 用于训练期间快速评测；抽 10,000 条 train 用于后续 DPO 采负样本
    rng = random.Random(42)
    (OUT_DIR / "anet_tvg_val1_500.json").write_text(
        json.dumps(rng.sample(val1_recs, min(500, len(val1_recs))), ensure_ascii=False, indent=2)
    )
    (OUT_DIR / "anet_tvg_train_10k.json").write_text(
        json.dumps(rng.sample(train_recs, min(10000, len(train_recs))), ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
