import argparse
import json
import os
import random
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROMPT_TMPL = (
    "<video>This video is {duration:.1f} seconds long. "
    'Find the exact start and end timestamps (in seconds) when the following event happens: "{query}" '
    "Return ONLY a valid JSON object with start and end times in seconds (1 decimal place, do NOT use MM:SS format, "
    'no markdown code blocks, no extra text), e.g., {{"start": 12.5, "end": 34.0}}.'
)

# 仅在你做 SFT 时用到；直接跳过 SFT 跑 GRPO 时此模板不会生效
COLDSTART_RESP_TMPL = (
    "<think>\nLooking at the video timeline (0.0s to {duration:.1f}s), "
    "the described event begins at {start:.1f}s and ends at {end:.1f}s.\n</think>\n\n"
    '{{"start": {start:.1f}, "end": {end:.1f}}}'
)

def ffprobe_duration(path: Path) -> Optional[float]:
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            stderr=subprocess.DEVNULL,
            timeout=20,
        ).decode().strip()
        val = float(out)
        return val if val > 0 else None
    except Exception:
        return None


def transcode_one(args_tuple: Tuple[Path, Path, float, int]) -> Tuple[str, Optional[float], str]:
    src, dst, fps, short_side = args_tuple
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    orig_dur = ffprobe_duration(src)
    if orig_dur is None:
        return src.stem, None, "bad_src"

    if not dst.exists():
        vf_filter = (
            "fps={fps},scale='if(gt(iw,ih),-2,{s})':'if(gt(iw,ih),{s},-2)'"
        ).format(fps=fps, s=short_side)
        cmd = [
            "ffmpeg", "-y", "-i", str(src),
            "-vf", vf_filter,
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
            str(dst),
        ]
        ret = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if ret.returncode != 0:
            dst.unlink(missing_ok=True)
            return src.stem, None, "ffmpeg_fail"

    new_dur = ffprobe_duration(dst)
    if new_dur is None or abs(new_dur - orig_dur) > 0.8:
        dst.unlink(missing_ok=True)
        return src.stem, None, "dur_drift({}->{})".format(orig_dur, new_dur)

    return src.stem, new_dur, "ok"


def index_videos(video_dir: Path) -> Dict[str, Path]:
    """扫描本地视频，同时兼容 v_xxx.mp4 和 xxx.mp4 两种命名"""
    mapping: Dict[str, Path] = {}
    for ext in ("*.mp4", "*.mkv", "*.webm", "*.avi"):
        for p in video_dir.rglob(ext):
            stem = p.stem
            mapping[stem] = p
            if stem.startswith("v_"):
                mapping[stem[2:]] = p
            else:
                mapping["v_" + stem] = p
    return mapping


def load_anet_annotations(ann_path: Path) -> List[Dict[str, Any]]:
    """
    兼容标准 ActivityNet JSON ({vid: {duration, timestamps, sentences}})
    如果本地是 HF parquet/arrow，可改成 datasets.load_dataset 读取后映射到同样结构。
    """
    with open(ann_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    records: List[Dict[str, Any]] = []
    if isinstance(raw, dict):
        for vid, info in raw.items():
            records.append({
                "video_id": vid,
                "duration": float(info.get("duration", 0.0)),
                "timestamps": info["timestamps"],
                "sentences": info["sentences"],
            })
    elif isinstance(raw, list):
        for item in raw:
            vid = item.get("video_id") or item.get("video") or item.get("id")
            starts = item.get("captions_starts")
            ends = item.get("captions_ends")
            if starts is not None and ends is not None:
                ts = list(zip(starts, ends))
            else:
                ts = item["timestamps"]
            sents = item.get("sentences") or item.get("en_captions")
            records.append({
                "video_id": Path(str(vid)).stem,
                "duration": float(item.get("duration", 0.0)),
                "timestamps": ts,
                "sentences": sents,
            })
    return records


def build_samples(
    records: List[Dict[str, Any]],
    valid_durations: Dict[str, float],
    video_rel_prefix: str,
    max_duration: float = 300.0,
    max_span_ratio: float = 0.85,
    is_train: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    sft_rows: List[Dict[str, Any]] = []
    grpo_rows: List[Dict[str, Any]] = []
    for rec in records:
        vid = rec["video_id"]
        if vid not in valid_durations:
            continue
        dur = valid_durations[vid]
        if dur <= 2.0 or (is_train and dur > max_duration):
            continue

        rel_video = "{}/{}.mp4".format(video_rel_prefix, vid)
        for (s, e), sent in zip(rec["timestamps"], rec["sentences"]):
            sent = " ".join(str(sent).strip().split())
            if not sent:
                continue
            s = max(0.0, min(float(s), dur))
            e = max(0.0, min(float(e), dur))
            span = e - s
            if span < 0.5:
                continue
            if is_train and (span / dur) > max_span_ratio:
                continue

            prompt = PROMPT_TMPL.format(duration=dur, query=sent)
            grpo_rows.append({
                "videos": [rel_video],
                "messages": [{"role": "user", "content": prompt}],
                "solution": [round(s, 1), round(e, 1)],
                "duration": round(dur, 1),
                "video_id": vid,
            })
            if is_train:
                sft_rows.append({
                    "videos": [rel_video],
                    "messages": [
                        {"role": "user", "content": prompt},
                        {
                            "role": "assistant",
                            "content": COLDSTART_RESP_TMPL.format(duration=dur, start=s, end=e),
                        },
                    ],
                })
    return sft_rows, grpo_rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_video_dir", type=Path, required=True)
    parser.add_argument("--train_ann", type=Path, required=True)
    parser.add_argument("--val_ann", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--short_side", type=int, default=360)
    parser.add_argument("--workers", type=int, default=max(4, (os.cpu_count() or 8) // 2))
    parser.add_argument("--coldstart_size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_video_dir = args.out_dir / "videos_360p_2fps"

    train_recs = load_anet_annotations(args.train_ann)
    val_recs = load_anet_annotations(args.val_ann)
    video_map = index_videos(args.raw_video_dir)

    jobs: Dict[str, Tuple[Path, Path, float, int]] = {}
    for rec in train_recs + val_recs:
        vid = rec["video_id"]
        if vid in video_map and vid not in jobs:
            jobs[vid] = (video_map[vid], out_video_dir / "{}.mp4".format(vid), args.fps, args.short_side)

    print("匹配到本地视频 {} 个，开始 {} 进程转码与校验...".format(len(jobs), args.workers))
    valid_durations: Dict[str, float] = {}
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(transcode_one, job) for job in jobs.values()]
        for i, fut in enumerate(as_completed(futs), 1):
            vid, dur, status = fut.result()
            if status == "ok" and dur is not None:
                valid_durations[vid] = dur
            else:
                failed += 1
            if i % 500 == 0 or i == len(futs):
                print("进度 {}/{} | 成功: {} | 剔除损坏/漂移: {}".format(i, len(futs), len(valid_durations), failed))

    sft_all, grpo_train = build_samples(
        train_recs, valid_durations, str(out_video_dir), is_train=True
    )
    _, grpo_val = build_samples(
        val_recs, valid_durations, str(out_video_dir), is_train=False
    )

    rng = random.Random(args.seed)
    rng.shuffle(sft_all)
    rng.shuffle(grpo_train)
    sft_coldstart = sft_all[: args.coldstart_size]

    write_jsonl(args.out_dir / "anet_vtg_sft_coldstart.jsonl", sft_coldstart)
    write_jsonl(args.out_dir / "anet_vtg_grpo_train.jsonl", grpo_train)
    write_jsonl(args.out_dir / "anet_vtg_val.jsonl", grpo_val)
    print(
        "完成！coldstart_sft={}, grpo_train={}, val={}".format(
            len(sft_coldstart), len(grpo_train), len(grpo_val)
        )
    )


if __name__ == "__main__":
    main()
