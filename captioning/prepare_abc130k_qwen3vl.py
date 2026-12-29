#!/usr/bin/env python3
"""Download annotated XDOF/ABC-130k episodes from Hugging Face and build 3
Qwen3-VL datasets (SFT, GRPO, Validation) in ms-swift JSONL format.

Key features:
  1. Scans XDOF/ABC-130k on Hugging Face and keeps ONLY episodes that have
     both `episode.mcap` and `annotation.mcap`.
  2. Performs deterministic, task-stratified splitting into 3 disjoint sets
     (SFT, GRPO, Validation) BEFORE downloading, with optional unseen-task
     holdout for validation.
  3. Downloads only the selected episodes to `--output-dir/raw_mcap`.
  4. Decodes synchronized multi-view cameras (top + left/right wrist) from
     `episode.mcap` into a 3-view tiled MP4 (top on top, left/right wrist
     side-by-side below) at a configurable FPS.
  5. Extracts `/instruction` and timestamped `/subtask-annotation` segments
     from `annotation.mcap` (using self-describing MCAP protobuf schemas).
  6. Exports:
       - `<output-dir>/datasets/sft.jsonl`  (full-episode + optional clip SFT)
       - `<output-dir>/datasets/grpo.jsonl` (prompt + structured `solution`)
       - `<output-dir>/datasets/val.jsonl`  (prompt + structured `solution`)

Dependencies (install in your local venv, outside google3):
  pip install huggingface_hub mcap mcap-protobuf-support av numpy tqdm
  (ffmpeg CLI optional; PyAV handles both decoding and MP4 encoding.)

Example:
  # Recommended sweet spot (default: 5k SFT / 1.5k GRPO / 500 val, w/ clips):
  python3 prepare_abc130k_qwen3vl.py --output-dir /workspace/abc130k/qwen3vl

  # Fast pilot (1k SFT / 400 GRPO / 200 val):
  python3 prepare_abc130k_qwen3vl.py --tier pilot --output-dir /workspace/abc130k/pilot

  # High-accuracy scale (15k SFT / 3.5k GRPO / 1k val):
  python3 prepare_abc130k_qwen3vl.py --tier scale --output-dir /workspace/abc130k/scale
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import dataclasses
import json
import logging
import math
from pathlib import Path
import random
import re
from typing import Any, Iterable

import av
from huggingface_hub import HfApi, hf_hub_download
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
import numpy as np
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("abc130k_prep")

DEFAULT_REPO_ID = "XDOF/ABC-130k"
OUTPUT_DIR_PREFIX = Path("/workspace/abc130k")

TIER_PRESETS: dict[str, dict[str, int]] = {
    "pilot": {
        "sft_episodes": 1000,
        "grpo_episodes": 400,
        "val_episodes": 200,
        "holdout_val_tasks": 10,
        "max_clips_per_episode": 3,
    },
    "sweet_spot": {
        "sft_episodes": 5000,
        "grpo_episodes": 1500,
        "val_episodes": 500,
        "holdout_val_tasks": 10,
        "max_clips_per_episode": 3,
    },
    "scale": {
        "sft_episodes": 15000,
        "grpo_episodes": 3500,
        "val_episodes": 1000,
        "holdout_val_tasks": 10,
        "max_clips_per_episode": 2,
    },
}

SYSTEM_PROMPT = (
    "You are an expert bimanual robot manipulation video analyst. "
    "The video shows a synchronized 3-view composite: top exocentric view on "
    "the top half, and left/right wrist cameras on the bottom-left and "
    "bottom-right. Describe manipulation subtasks accurately with precise "
    "start and end timestamps in seconds."
)

EPISODE_USER_PROMPT = (
    "<video>\n"
    "Watch this robot manipulation episode (duration: {duration:.1f}s) and "
    "segment it into chronological subtasks. Return ONLY a JSON object with "
    'keys "instruction" (overall task) and "subtasks" (list of objects with '
    '"start", "end", and "label").'
)

CLIP_USER_PROMPT = (
    "<video>\n"
    "What specific manipulation subtask is the robot performing in this clip? "
    "Reply with a concise subtask description."
)


@dataclasses.dataclass(frozen=True)
class EpisodeRef:
  """Reference to an annotated episode in the Hugging Face repo."""

  episode_id: str
  task: str
  episode_mcap_path: str
  annotation_mcap_path: str


@dataclasses.dataclass
class SubtaskSegment:
  """Contiguous subtask interval in seconds relative to episode start."""

  start: float
  end: float
  label: str

  def to_dict(self) -> dict[str, Any]:
    return {
        "start": round(self.start, 2),
        "end": round(self.end, 2),
        "label": self.label,
    }


# ---------------------------------------------------------------------------
# 1. Hugging Face discovery & stratified splitting
# ---------------------------------------------------------------------------


def _infer_task_from_path(rel_dir: str) -> str:
  """Extract task name from path like `data/train/task=fold_box/episode_001`."""
  match = re.search(r"task=([^/]+)", rel_dir)
  if match:
    return match.group(1)
  parts = Path(rel_dir).parts
  return parts[-2] if len(parts) >= 2 else "unknown"


def discover_annotated_episodes(
    repo_id: str,
    revision: str,
    token: str | None,
    path_prefix: str | None = None,
) -> list[EpisodeRef]:
  """List repo files and keep only episodes containing both MCAP files."""
  api = HfApi(token=token)
  logger.info("Listing files in Hugging Face dataset repo %s ...", repo_id)
  all_files = api.list_repo_files(
      repo_id=repo_id,
      repo_type="dataset",
      revision=revision,
  )

  by_dir: dict[str, set[str]] = defaultdict(set)
  for fpath in all_files:
    if path_prefix and not fpath.startswith(path_prefix):
      continue
    name = Path(fpath).name
    if name in ("episode.mcap", "annotation.mcap"):
      parent = str(Path(fpath).parent)
      by_dir[parent].add(name)

  annotated: list[EpisodeRef] = []
  for parent, files in sorted(by_dir.items()):
    if "episode.mcap" in files and "annotation.mcap" in files:
      task = _infer_task_from_path(parent)
      episode_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", parent).strip("_")
      annotated.append(
          EpisodeRef(
              episode_id=episode_id,
              task=task,
              episode_mcap_path=f"{parent}/episode.mcap",
              annotation_mcap_path=f"{parent}/annotation.mcap",
          )
      )

  logger.info(
      "Found %d annotated episodes across %d tasks (out of %d episode dirs).",
      len(annotated),
      len({e.task for e in annotated}),
      len(by_dir),
  )
  return annotated


def _stratified_sample(
    by_task: dict[str, list[EpisodeRef]],
    target_count: int,
    rng: random.Random,
) -> list[EpisodeRef]:
  """Round-robin sample across tasks for balanced task diversity."""
  if target_count <= 0:
    return []
  selected: list[EpisodeRef] = []
  tasks = [t for t, eps in by_task.items() if eps]
  rng.shuffle(tasks)

  while len(selected) < target_count and tasks:
    next_tasks: list[str] = []
    for task in tasks:
      if len(selected) >= target_count:
        break
      if by_task[task]:
        selected.append(by_task[task].pop())
        if by_task[task]:
          next_tasks.append(task)
    tasks = next_tasks
  return selected


def split_episodes(
    episodes: list[EpisodeRef],
    sft_count: int,
    grpo_count: int,
    val_count: int,
    holdout_val_tasks: int,
    seed: int,
) -> dict[str, list[tuple[EpisodeRef, bool]]]:
  """Create disjoint (sft, grpo, val) splits, stratified by task.

  Returns a dict mapping split name -> list of (EpisodeRef, is_unseen_task).
  """
  rng = random.Random(seed)
  by_task: dict[str, list[EpisodeRef]] = defaultdict(list)
  for ep in episodes:
    by_task[ep.task].append(ep)
  for eps in by_task.values():
    rng.shuffle(eps)

  all_tasks = sorted(by_task.keys())
  rng.shuffle(all_tasks)

  val_unseen: list[tuple[EpisodeRef, bool]] = []
  if holdout_val_tasks > 0 and len(all_tasks) > holdout_val_tasks:
    unseen_tasks = set(all_tasks[:holdout_val_tasks])
    unseen_pool = {t: by_task.pop(t) for t in unseen_tasks}
    # Cap unseen-task episodes to at most half of val_count so val tests both
    # seen-task and unseen-task generalization.
    unseen_budget = max(1, val_count // 2)
    for ep in _stratified_sample(unseen_pool, unseen_budget, rng):
      val_unseen.append((ep, True))
    logger.info(
        "Held out %d unseen tasks (%d episodes) exclusively for validation.",
        len(unseen_tasks),
        len(val_unseen),
    )

  remaining_val = max(0, val_count - len(val_unseen))
  val_seen = [
      (ep, False) for ep in _stratified_sample(by_task, remaining_val, rng)
  ]
  grpo_eps = [(ep, False) for ep in _stratified_sample(by_task, grpo_count, rng)]
  sft_eps = [(ep, False) for ep in _stratified_sample(by_task, sft_count, rng)]

  splits = {
      "sft": sft_eps,
      "grpo": grpo_eps,
      "val": val_unseen + val_seen,
  }
  for name, items in splits.items():
    n_tasks = len({ep.task for ep, _ in items})
    logger.info(
        "Split %-4s: %d episodes across %d tasks", name, len(items), n_tasks
    )
  return splits


# ---------------------------------------------------------------------------
# 2. Download selected MCAP files
# ---------------------------------------------------------------------------


def download_episode(
    ep: EpisodeRef,
    repo_id: str,
    revision: str,
    raw_dir: Path,
    token: str | None,
) -> tuple[Path, Path]:
  """Download episode.mcap and annotation.mcap for a single episode."""
  ep_local = Path(
      hf_hub_download(
          repo_id=repo_id,
          filename=ep.episode_mcap_path,
          repo_type="dataset",
          revision=revision,
          local_dir=str(raw_dir),
          token=token,
      )
  )
  ann_local = Path(
      hf_hub_download(
          repo_id=repo_id,
          filename=ep.annotation_mcap_path,
          repo_type="dataset",
          revision=revision,
          local_dir=str(raw_dir),
          token=token,
      )
  )
  return ep_local, ann_local


# ---------------------------------------------------------------------------
# 3. MCAP parsing (annotations + synchronized 3-view video)
# ---------------------------------------------------------------------------


def _extract_text_field(proto_msg: Any) -> str:
  """Extract the text payload from a protobuf message defensively."""
  for attr in ("data", "text", "label", "annotation", "instruction", "value"):
    if hasattr(proto_msg, attr):
      val = getattr(proto_msg, attr)
      if isinstance(val, str) and val.strip():
        return val.strip()
  # Fallback: inspect protobuf descriptor fields for any non-empty string.
  if hasattr(proto_msg, "ListFields"):
    for field_desc, value in proto_msg.ListFields():
      if isinstance(value, str) and value.strip():
        return value.strip()
  return str(proto_msg).strip()


def inspect_mcap_topics(mcap_path: Path) -> None:
  """Print topics, schema names, and sample counts for debugging."""
  with mcap_path.open("rb") as f:
    reader = make_reader(f, decoder_factories=[DecoderFactory()])
    summary = reader.get_summary()
    logger.info("=== MCAP summary for %s ===", mcap_path)
    if summary and summary.channels:
      for cid, ch in summary.channels.items():
        schema = summary.schemas.get(ch.schema_id)
        schema_name = schema.name if schema else "unknown"
        count = (
            summary.statistics.channel_message_counts.get(cid, 0)
            if summary.statistics
            else "?"
        )
        logger.info(
            "  topic=%-40s schema=%-35s count=%s", ch.topic, schema_name, count
        )


def parse_annotations(
    annotation_mcap: Path,
    t0_ns: int,
    duration_sec: float,
    min_segment_sec: float = 0.25,
) -> tuple[str, list[SubtaskSegment]]:
  """Parse /instruction and /subtask-annotation from annotation.mcap."""
  instruction = ""
  raw_events: list[tuple[float, str]] = []

  with annotation_mcap.open("rb") as f:
    reader = make_reader(f, decoder_factories=[DecoderFactory()])
    for _schema, channel, message, proto_msg in reader.iter_decoded_messages():
      topic = channel.topic.lower()
      rel_t = max(0.0, (message.log_time - t0_ns) / 1e9)

      if "instruction" in topic and not instruction:
        instruction = _extract_text_field(proto_msg)
      elif "subtask" in topic or "annotation" in topic:
        # Handle either structured (start/end/label) or per-frame string msgs.
        if hasattr(proto_msg, "start_time") and hasattr(proto_msg, "end_time"):
          label = _extract_text_field(proto_msg)
          if label:
            raw_events.append((rel_t, label))
        else:
          label = _extract_text_field(proto_msg)
          if label:
            raw_events.append((rel_t, label))

  raw_events.sort(key=lambda x: x[0])

  # Collapse consecutive identical labels into contiguous (start, end, label).
  segments: list[SubtaskSegment] = []
  for idx, (t_sec, label) in enumerate(raw_events):
    if segments and segments[-1].label == label:
      continue
    if segments:
      segments[-1].end = min(duration_sec, t_sec)
    segments.append(SubtaskSegment(start=t_sec, end=duration_sec, label=label))

  if segments:
    segments[-1].end = max(segments[-1].end, duration_sec)
    segments = [
        s for s in segments if (s.end - s.start) >= min_segment_sec and s.label
    ]

  return instruction, segments


def _classify_camera_topic(topic: str) -> str | None:
  """Map an MCAP camera topic name to 'top', 'left', or 'right'."""
  t = topic.lower()
  if "info" in t or "calib" in t or "depth" in t:
    return None
  if "camera" not in t and "image" not in t and "video" not in t:
    return None
  if "top" in t or "head" in t or "exo" in t:
    return "top"
  if "left" in t:
    return "left"
  if "right" in t:
    return "right"
  return None


def _decode_camera_packets(
    packets: list[tuple[int, bytes, str]],
    target_times_ns: list[int],
) -> list[np.ndarray]:
  """Decode H.264/H.265/JPEG packets and sample frames at target_times_ns."""
  if not packets:
    return []

  # Detect codec from format field (e.g. 'h264', 'h265'/'hevc', 'jpeg').
  fmt = packets[0][2].lower()
  if "265" in fmt or "hevc" in fmt:
    codec_name = "hevc"
  elif "264" in fmt or "avc" in fmt:
    codec_name = "h264"
  elif "jpg" in fmt or "jpeg" in fmt:
    codec_name = "mjpeg"
  elif "png" in fmt:
    codec_name = "png"
  else:
    codec_name = "h264"

  codec = av.CodecContext.create(codec_name, "r")
  decoded_frames: list[tuple[int, np.ndarray]] = []

  for ts_ns, payload, _fmt in packets:
    packet = av.Packet(payload)
    packet.pts = ts_ns
    try:
      for frame in codec.decode(packet):
        decoded_frames.append(
            (frame.pts if frame.pts is not None else ts_ns, frame.to_ndarray(format="rgb24"))
        )
    except av.AVError:
      continue

  # Flush decoder
  try:
    for frame in codec.decode(None):
      decoded_frames.append(
          (
              frame.pts if frame.pts is not None else packets[-1][0],
              frame.to_ndarray(format="rgb24"),
          )
      )
  except av.AVError:
    pass

  if not decoded_frames:
    return []

  decoded_frames.sort(key=lambda x: x[0])
  frame_ts = np.array([t for t, _ in decoded_frames], dtype=np.int64)

  sampled: list[np.ndarray] = []
  for t_target in target_times_ns:
    idx = int(np.searchsorted(frame_ts, t_target))
    if idx >= len(decoded_frames):
      idx = len(decoded_frames) - 1
    elif idx > 0 and abs(frame_ts[idx - 1] - t_target) < abs(
        frame_ts[idx] - t_target
    ):
      idx -= 1
    sampled.append(decoded_frames[idx][1])
  return sampled


def _resize_rgb(img: np.ndarray, width: int, height: int) -> np.ndarray:
  """Resize an RGB uint8 numpy array using PyAV/swscale."""
  frame = av.VideoFrame.from_ndarray(img, format="rgb24")
  resized = frame.reformat(width=width, height=height, format="rgb24")
  return resized.to_ndarray(format="rgb24")


def _write_mp4(frames: list[np.ndarray], out_path: Path, fps: float) -> None:
  """Encode a list of RGB frames into an H.264 MP4 file."""
  out_path.parent.mkdir(parents=True, exist_ok=True)
  h, w, _ = frames[0].shape
  # H.264 yuv420p requires even dimensions.
  w_even = w - (w % 2)
  h_even = h - (h % 2)

  container = av.open(str(out_path), mode="w")
  try:
    stream = container.add_stream("libx264", rate=int(round(fps)) or 1)
    stream.width = w_even
    stream.height = h_even
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "fast"}

    for img in frames:
      if img.shape[0] != h_even or img.shape[1] != w_even:
        img = img[:h_even, :w_even]
      frame = av.VideoFrame.from_ndarray(img, format="rgb24")
      for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode(None):
      container.mux(packet)
  finally:
    container.close()


def extract_tiled_video(
    episode_mcap: Path,
    out_mp4: Path,
    fps: float,
    max_frames: int,
    tile_width: int = 640,
    tile_height: int = 480,
) -> tuple[int, float, list[np.ndarray], list[float]]:
  """Extract synced 3-view composite video from episode.mcap.

  Layout (tile_width x tile_height):
    - Top half: top/exocentric camera
    - Bottom-left: left wrist camera
    - Bottom-right: right wrist camera

  Returns: (t0_ns, duration_sec, composite_frames, frame_rel_times_sec)
  """
  cam_packets: dict[str, list[tuple[int, bytes, str]]] = defaultdict(list)

  with episode_mcap.open("rb") as f:
    reader = make_reader(f, decoder_factories=[DecoderFactory()])
    for _schema, channel, message, proto_msg in reader.iter_decoded_messages():
      cam_key = _classify_camera_topic(channel.topic)
      if cam_key is None:
        continue
      payload = getattr(proto_msg, "data", None)
      if not payload:
        continue
      fmt = getattr(proto_msg, "format", "h264") or "h264"
      cam_packets[cam_key].append((message.log_time, bytes(payload), str(fmt)))

  if not cam_packets:
    raise RuntimeError(f"No camera topics found in {episode_mcap}")

  all_ts = [ts for pkts in cam_packets.values() for ts, _, _ in pkts]
  t0_ns = min(all_ts)
  t1_ns = max(all_ts)
  duration_sec = max(0.1, (t1_ns - t0_ns) / 1e9)

  # Dynamic frame budget: sample at `fps`, capped at `max_frames`.
  num_frames = min(max_frames, max(2, int(math.ceil(duration_sec * fps))))
  eff_fps = num_frames / duration_sec
  target_times_ns = [
      int(t0_ns + i * (t1_ns - t0_ns) / max(1, num_frames - 1))
      for i in range(num_frames)
  ]
  frame_rel_times = [(t - t0_ns) / 1e9 for t in target_times_ns]

  decoded_views: dict[str, list[np.ndarray]] = {}
  for cam_key, pkts in cam_packets.items():
    pkts.sort(key=lambda x: x[0])
    frames = _decode_camera_packets(pkts, target_times_ns)
    if frames:
      decoded_views[cam_key] = frames

  if not decoded_views:
    raise RuntimeError(f"Failed to decode any camera frames in {episode_mcap}")

  half_h = tile_height // 2
  half_w = tile_width // 2
  blank_top = np.zeros((half_h, tile_width, 3), dtype=np.uint8)
  blank_wrist = np.zeros((half_h, half_w, 3), dtype=np.uint8)

  composite_frames: list[np.ndarray] = []
  for i in range(num_frames):
    top_img = (
        _resize_rgb(decoded_views["top"][i], tile_width, half_h)
        if "top" in decoded_views
        else blank_top
    )
    left_img = (
        _resize_rgb(decoded_views["left"][i], half_w, half_h)
        if "left" in decoded_views
        else blank_wrist
    )
    right_img = (
        _resize_rgb(decoded_views["right"][i], half_w, half_h)
        if "right" in decoded_views
        else blank_wrist
    )
    bottom = np.concatenate([left_img, right_img], axis=1)
    composite = np.concatenate([top_img, bottom], axis=0)
    composite_frames.append(composite)

  _write_mp4(composite_frames, out_mp4, fps=max(1.0, eff_fps))
  return t0_ns, duration_sec, composite_frames, frame_rel_times


# ---------------------------------------------------------------------------
# 4. Build SFT / GRPO / Validation JSONL records
# ---------------------------------------------------------------------------


def process_single_episode(
    split: str,
    ep: EpisodeRef,
    is_unseen_task: bool,
    args: argparse.Namespace,
    raw_dir: Path,
    videos_dir: Path,
) -> list[dict[str, Any]]:
  """Download, decode, and format one episode into JSONL record(s)."""
  ep_mcap, ann_mcap = download_episode(
      ep=ep,
      repo_id=args.repo_id,
      revision=args.revision,
      raw_dir=raw_dir,
      token=args.hf_token,
  )

  out_mp4 = videos_dir / split / f"{ep.episode_id}.mp4"
  t0_ns, duration_sec, composite_frames, frame_times = extract_tiled_video(
      episode_mcap=ep_mcap,
      out_mp4=out_mp4,
      fps=args.fps,
      max_frames=args.max_frames,
      tile_width=args.tile_width,
      tile_height=args.tile_height,
  )

  instruction, segments = parse_annotations(
      annotation_mcap=ann_mcap,
      t0_ns=t0_ns,
      duration_sec=duration_sec,
  )
  if not instruction:
    instruction = ep.task.replace("_", " ")
  if not segments:
    logger.warning("Skipping %s: no valid subtask segments.", ep.episode_id)
    return []

  solution_obj = {
      "instruction": instruction,
      "subtasks": [s.to_dict() for s in segments],
  }
  solution_json = json.dumps(solution_obj, ensure_ascii=False)
  user_prompt = EPISODE_USER_PROMPT.format(duration=duration_sec)
  abs_video = str(out_mp4.resolve())

  records: list[dict[str, Any]] = []

  if split == "sft":
    # 1) Full-episode dense timestamped captioning record
    records.append({
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": solution_json},
        ],
        "videos": [abs_video],
        "metadata": {
            "episode_id": ep.episode_id,
            "task": ep.task,
            "granularity": "episode",
            "duration_sec": round(duration_sec, 2),
        },
    })

    # 2) Optional cropped subtask clip SFT records (dual-granularity training)
    if args.include_clip_sft:
      clip_indices = list(range(len(segments)))
      if len(clip_indices) > args.max_clips_per_episode:
        rng = random.Random(hash(ep.episode_id))
        clip_indices = rng.sample(clip_indices, args.max_clips_per_episode)

      for seg_idx in clip_indices:
        seg = segments[seg_idx]
        seg_frames = [
            f
            for f, t in zip(composite_frames, frame_times)
            if seg.start <= t <= seg.end
        ]
        if len(seg_frames) < 2:
          continue
        clip_mp4 = (
            videos_dir / "sft_clips" / f"{ep.episode_id}_seg{seg_idx:02d}.mp4"
        )
        _write_mp4(seg_frames, clip_mp4, fps=max(1.0, args.fps))
        records.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": CLIP_USER_PROMPT},
                {"role": "assistant", "content": seg.label},
            ],
            "videos": [str(clip_mp4.resolve())],
            "metadata": {
                "episode_id": ep.episode_id,
                "task": ep.task,
                "granularity": "clip",
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
            },
        })

  else:
    # GRPO and Validation: prompt-only messages + structured `solution` for
    # verifiable rewards (Temporal IoU + semantic match + JSON format).
    records.append({
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "videos": [abs_video],
        "solution": solution_json,
        "metadata": {
            "episode_id": ep.episode_id,
            "task": ep.task,
            "is_unseen_task": is_unseen_task,
            "duration_sec": round(duration_sec, 2),
            "num_subtasks": len(segments),
        },
    })

  return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
  path.parent.mkdir(parents=True, exist_ok=True)
  count = 0
  with path.open("w", encoding="utf-8") as f:
    for rec in records:
      f.write(json.dumps(rec, ensure_ascii=False) + "\n")
      count += 1
  return count


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(
      description="Prepare SFT, GRPO, and Val Qwen3-VL datasets from ABC-130k."
  )
  p.add_argument(
      "--output-dir",
      type=Path,
      default=OUTPUT_DIR_PREFIX,
      help=(
          "Local directory (always prefixed with /workspace/abc130k) for "
          "downloaded MCAPs, tiled MP4s, and JSONLs."
      ),
  )
  p.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="HF dataset repo.")
  p.add_argument("--revision", default="main", help="HF repo revision.")
  p.add_argument("--hf-token", default=None, help="Optional HF auth token.")
  p.add_argument(
      "--path-prefix",
      default=None,
      help="Optional subpath prefix inside HF repo (e.g. 'data/train/').",
  )
  p.add_argument(
      "--tier",
      choices=tuple(TIER_PRESETS.keys()),
      default="sweet_spot",
      help=(
          "Dataset size preset for Qwen3-VL-8B LoRA SFT + GRPO: "
          "pilot (1k/400/200), sweet_spot (5k/1.5k/500, default), "
          "or scale (15k/3.5k/1k). Explicit count flags override the preset."
      ),
  )
  p.add_argument(
      "--sft-episodes",
      type=int,
      default=None,
      help="Override SFT episode count from --tier.",
  )
  p.add_argument(
      "--grpo-episodes",
      type=int,
      default=None,
      help="Override GRPO episode count from --tier.",
  )
  p.add_argument(
      "--val-episodes",
      type=int,
      default=None,
      help="Override validation episode count from --tier.",
  )
  p.add_argument(
      "--holdout-val-tasks",
      type=int,
      default=None,
      help="Override number of unseen tasks held out exclusively for validation.",
  )
  p.add_argument("--seed", type=int, default=42)
  p.add_argument(
      "--fps",
      type=float,
      default=2.0,
      help="Target sampling FPS for tiled videos.",
  )
  p.add_argument(
      "--max-frames",
      type=int,
      default=64,
      help="Max frames per episode video.",
  )
  p.add_argument("--tile-width", type=int, default=640)
  p.add_argument("--tile-height", type=int, default=480)
  p.add_argument(
      "--include-clip-sft",
      action=argparse.BooleanOptionalAction,
      default=True,
      help=(
          "Also generate cropped single-subtask clip SFT samples "
          "(default: enabled; pass --no-include-clip-sft to disable)."
      ),
  )
  p.add_argument(
      "--max-clips-per-episode",
      type=int,
      default=None,
      help="Override max cropped clip SFT samples per episode from --tier.",
  )
  p.add_argument("--num-workers", type=int, default=8)
  p.add_argument(
      "--inspect-only",
      action="store_true",
      help="Download 1 annotated episode, print its MCAP topics, and exit.",
  )
  args = p.parse_args()
  preset = TIER_PRESETS[args.tier]
  for key, val in preset.items():
    if getattr(args, key) is None:
      setattr(args, key, val)
  return args


def _resolve_output_dir(output_dir: Path) -> Path:
  """Ensure output_dir is prefixed with /workspace/abc130k."""
  if output_dir == OUTPUT_DIR_PREFIX or OUTPUT_DIR_PREFIX in output_dir.parents:
    return output_dir
  rel = str(output_dir).lstrip("/")
  return OUTPUT_DIR_PREFIX / rel if rel else OUTPUT_DIR_PREFIX


def main() -> None:
  args = parse_args()
  args.output_dir = _resolve_output_dir(args.output_dir)
  logger.info("Using output directory: %s", args.output_dir)
  raw_dir = args.output_dir / "raw_mcap"
  videos_dir = args.output_dir / "videos"
  datasets_dir = args.output_dir / "datasets"
  args.output_dir.mkdir(parents=True, exist_ok=True)

  annotated = discover_annotated_episodes(
      repo_id=args.repo_id,
      revision=args.revision,
      token=args.hf_token,
      path_prefix=args.path_prefix,
  )
  if not annotated:
    raise SystemExit("No annotated episodes (with annotation.mcap) found.")

  if args.inspect_only:
    ep = annotated[0]
    logger.info("Inspecting first annotated episode: %s", ep)
    ep_mcap, ann_mcap = download_episode(
        ep, args.repo_id, args.revision, raw_dir, args.hf_token
    )
    inspect_mcap_topics(ep_mcap)
    inspect_mcap_topics(ann_mcap)
    return

  splits = split_episodes(
      episodes=annotated,
      sft_count=args.sft_episodes,
      grpo_count=args.grpo_episodes,
      val_count=args.val_episodes,
      holdout_val_tasks=args.holdout_val_tasks,
      seed=args.seed,
  )

  # Save deterministic split manifest for reproducibility.
  manifest = {
      split: [
          {"episode_id": ep.episode_id, "task": ep.task, "unseen_task": unseen}
          for ep, unseen in items
      ]
      for split, items in splits.items()
  }
  (args.output_dir / "manifest.json").write_text(
      json.dumps(manifest, indent=2), encoding="utf-8"
  )

  for split_name in ("sft", "grpo", "val"):
    items = splits[split_name]
    all_records: list[dict[str, Any]] = []
    failed = 0

    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
      futures = {
          pool.submit(
              process_single_episode,
              split_name,
              ep,
              unseen,
              args,
              raw_dir,
              videos_dir,
          ): ep.episode_id
          for ep, unseen in items
      }
      for fut in tqdm(
          as_completed(futures),
          total=len(futures),
          desc=f"Building {split_name}",
      ):
        ep_id = futures[fut]
        try:
          all_records.extend(fut.result())
        except Exception as exc:  # pylint: disable=broad-except
          failed += 1
          logger.warning("Failed episode %s: %s", ep_id, exc)

    out_jsonl = datasets_dir / f"{split_name}.jsonl"
    n_written = write_jsonl(out_jsonl, all_records)
    logger.info(
        "Wrote %d records to %s (%d episodes failed).",
        n_written,
        out_jsonl,
        failed,
    )


if __name__ == "__main__":
  main()

