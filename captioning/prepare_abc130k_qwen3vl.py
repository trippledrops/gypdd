#!/usr/bin/env python3
"""Download annotated XDOF/ABC-130k episodes from Hugging Face and build 3
Qwen3-VL datasets (SFT, GRPO, Validation) in ms-swift JSONL format.

Optimized for high-throughput multi-core CPU pods (16–32 vCPUs):
  - Uses ProcessPoolExecutor (true multi-core, bypasses Python GIL).
  - Filters MCAP channels via `topics=...` so non-camera topics (high-rate
    joint states, actions, IMU, depth) are never deserialized.
  - Streams H.264/H.265 decode with `NONREF` frame skipping, keeping only
    the <=64 target frames resized directly to tile size (~100 MB RAM/worker).
  - Encodes tiled MP4s with `libx264 -preset ultrafast -threads 1`.
  - Downloads raw `.mcap` files to fast local `--tmp-dir` (default `/tmp`),
    writes only the compact MP4s + JSONLs to `/workspace/abc130k`, and
    deletes each episode's raw `.mcap` immediately after processing.
  - Streams JSONL output as episodes finish (resumable, low RAM).

Dependencies (install in your local venv, outside google3):
  pip install huggingface_hub hf_transfer mcap mcap-protobuf-support av numpy tqdm

Example:
  export HF_HUB_ENABLE_HF_TRANSFER=1
  python3 prepare_abc130k_qwen3vl.py --tier sweet_spot --num-workers 14
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import dataclasses
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
from typing import Any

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
    "segment it into chronological subtask annotations. Return ONLY a JSON "
    'object with key "subtask-annotation" mapping to a list of objects, each '
    'with "start", "end" (in seconds), and "data" (the subtask description).'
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
  """Contiguous /subtask-annotation interval in seconds relative to episode start."""

  start: float
  end: float
  data: str

  def to_dict(self) -> dict[str, Any]:
    return {
        "start": round(self.start, 2),
        "end": round(self.end, 2),
        "data": self.data,
    }


@dataclasses.dataclass(frozen=True)
class WorkerConfig:
  """Picklable configuration passed to ProcessPoolExecutor workers."""

  repo_id: str
  revision: str
  hf_token: str | None
  fps: float
  max_frames: int
  tile_width: int
  tile_height: int
  include_clip_sft: bool
  max_clips_per_episode: int
  keyframes_only: bool
  keep_raw_mcap: bool
  tmp_dir: str
  videos_dir: str


# ---------------------------------------------------------------------------
# 1. Hugging Face discovery & stratified splitting
# ---------------------------------------------------------------------------


def _infer_task_from_path(rel_dir: str) -> str:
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
    if fpath.endswith("/episode.mcap") or fpath == "episode.mcap":
      by_dir[str(Path(fpath).parent)].add("episode.mcap")
    elif fpath.endswith("/annotation.mcap") or fpath == "annotation.mcap":
      by_dir[str(Path(fpath).parent)].add("annotation.mcap")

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
  """Create disjoint (sft, grpo, val) splits, stratified by task."""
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
    dest_dir: Path,
    token: str | None,
) -> tuple[Path, Path]:
  """Download episode.mcap and annotation.mcap into dest_dir."""
  ep_local = Path(
      hf_hub_download(
          repo_id=repo_id,
          filename=ep.episode_mcap_path,
          repo_type="dataset",
          revision=revision,
          local_dir=str(dest_dir),
          token=token,
      )
  )
  ann_local = Path(
      hf_hub_download(
          repo_id=repo_id,
          filename=ep.annotation_mcap_path,
          repo_type="dataset",
          revision=revision,
          local_dir=str(dest_dir),
          token=token,
      )
  )
  return ep_local, ann_local


# ---------------------------------------------------------------------------
# 3. Fast MCAP parsing (topic-filtered + streaming decode)
# ---------------------------------------------------------------------------


def _extract_text_field(proto_msg: Any) -> str:
  for attr in ("data", "text", "label", "annotation", "value"):
    if hasattr(proto_msg, attr):
      val = getattr(proto_msg, attr)
      if isinstance(val, str) and val.strip():
        return val.strip()
  if hasattr(proto_msg, "ListFields"):
    for _field_desc, value in proto_msg.ListFields():
      if isinstance(value, str) and value.strip():
        return value.strip()
  return str(proto_msg).strip()


def _extract_msg_time_ns(proto_msg: Any, fallback_log_time_ns: int) -> int:
  ts = getattr(proto_msg, "timestamp", None)
  if ts is not None:
    sec = getattr(ts, "seconds", 0)
    nanos = getattr(ts, "nanos", 0)
    total = int(sec) * 1_000_000_000 + int(nanos)
    if total > 0:
      return total
  return fallback_log_time_ns


def inspect_mcap_topics(mcap_path: Path) -> None:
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
) -> list[SubtaskSegment]:
  """Parse /subtask-annotation messages (timestamp + data) from annotation.mcap."""
  raw_events: list[tuple[float, str]] = []

  with annotation_mcap.open("rb") as f:
    reader = make_reader(f, decoder_factories=[DecoderFactory()])
    for _schema, _channel, message, proto_msg in reader.iter_decoded_messages(
        topics=["/subtask-annotation"]
    ):
      msg_ns = _extract_msg_time_ns(proto_msg, message.log_time)
      rel_t = max(0.0, (msg_ns - t0_ns) / 1e9)
      data_str = _extract_text_field(proto_msg)
      if data_str:
        raw_events.append((rel_t, data_str))

  raw_events.sort(key=lambda x: x[0])

  segments: list[SubtaskSegment] = []
  for t_sec, data_str in raw_events:
    if segments and segments[-1].data == data_str:
      continue
    if segments:
      segments[-1].end = min(duration_sec, t_sec)
    segments.append(SubtaskSegment(start=t_sec, end=duration_sec, data=data_str))

  if segments:
    segments[-1].end = max(segments[-1].end, duration_sec)
    segments = [
        s for s in segments if (s.end - s.start) >= min_segment_sec and s.data
    ]

  return segments


def _classify_camera_topic(topic: str) -> str | None:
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
    out_width: int,
    out_height: int,
    keyframes_only: bool = False,
) -> list[np.ndarray]:
  """Stream-decode compressed packets, keeping only target frames resized."""
  if not packets or not target_times_ns:
    return []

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
  # Single-threaded per worker process to avoid thread contention across cores.
  codec.thread_count = 1
  if codec_name in ("h264", "hevc"):
    codec.skip_frame = "NONKEY" if keyframes_only else "NONREF"

  sampled: list[np.ndarray] = []
  t_idx = 0
  n_targets = len(target_times_ns)
  prev_ts: int | None = None
  prev_frame: av.VideoFrame | None = None

  def _to_resized_rgb(vframe: av.VideoFrame) -> np.ndarray:
    """Proportionally resize to fit (out_width, out_height) with zero distortion."""
    src_w, src_h = vframe.width, vframe.height
    scale = min(out_width / src_w, out_height / src_h)
    new_w = max(2, min(out_width, int(round(src_w * scale))))
    new_h = max(2, min(out_height, int(round(src_h * scale))))
    rgb = vframe.reformat(
        width=new_w, height=new_h, format="rgb24"
    ).to_ndarray(format="rgb24")
    if new_w == out_width and new_h == out_height:
      return rgb
    canvas = np.zeros((out_height, out_width, 3), dtype=np.uint8)
    y0 = (out_height - new_h) // 2
    x0 = (out_width - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = rgb
    return canvas

  def _handle_frame(cur_ts: int, cur_frame: av.VideoFrame) -> None:
    nonlocal t_idx, prev_ts, prev_frame
    while t_idx < n_targets and cur_ts >= target_times_ns[t_idx]:
      target = target_times_ns[t_idx]
      if (
          prev_frame is not None
          and prev_ts is not None
          and abs(prev_ts - target) <= abs(cur_ts - target)
      ):
        sampled.append(_to_resized_rgb(prev_frame))
      else:
        sampled.append(_to_resized_rgb(cur_frame))
      t_idx += 1
    prev_ts = cur_ts
    prev_frame = cur_frame

  for ts_ns, payload, _fmt in packets:
    if t_idx >= n_targets:
      break
    packet = av.Packet(payload)
    packet.pts = ts_ns
    try:
      for frame in codec.decode(packet):
        cur_ts = frame.pts if frame.pts is not None else ts_ns
        _handle_frame(cur_ts, frame)
    except av.AVError:
      continue

  if t_idx < n_targets:
    try:
      for frame in codec.decode(None):
        cur_ts = frame.pts if frame.pts is not None else packets[-1][0]
        _handle_frame(cur_ts, frame)
    except av.AVError:
      pass

  if prev_frame is not None and t_idx < n_targets:
    last_rgb = _to_resized_rgb(prev_frame)
    while t_idx < n_targets:
      sampled.append(last_rgb)
      t_idx += 1

  return sampled


def _write_mp4(frames: list[np.ndarray], out_path: Path, fps: float) -> None:
  """Encode a list of RGB frames into a compact H.264 MP4 quickly."""
  out_path.parent.mkdir(parents=True, exist_ok=True)
  h, w, _ = frames[0].shape
  w_even = w - (w % 2)
  h_even = h - (h % 2)

  container = av.open(str(out_path), mode="w")
  try:
    stream = container.add_stream("libx264", rate=int(round(fps)) or 1)
    stream.width = w_even
    stream.height = h_even
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "25", "preset": "ultrafast", "threads": "1"}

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
    keyframes_only: bool = False,
) -> tuple[int, float, list[np.ndarray], list[float]]:
  """Extract synced 3-view composite video from episode.mcap (topic-filtered)."""
  cam_packets: dict[str, list[tuple[int, bytes, str]]] = defaultdict(list)

  with episode_mcap.open("rb") as f:
    reader = make_reader(f, decoder_factories=[DecoderFactory()])
    summary = reader.get_summary()

    # Pre-filter to ONLY the 3 camera topics so high-rate robot state/action
    # messages are completely skipped at the MCAP chunk level.
    topic_to_cam: dict[str, str] = {}
    if summary and summary.channels:
      for ch in summary.channels.values():
        cam_key = _classify_camera_topic(ch.topic)
        if cam_key is not None and cam_key not in topic_to_cam.values():
          topic_to_cam[ch.topic] = cam_key

    filter_topics = list(topic_to_cam.keys()) if topic_to_cam else None
    for _schema, channel, message, proto_msg in reader.iter_decoded_messages(
        topics=filter_topics
    ):
      cam_key = topic_to_cam.get(channel.topic) or _classify_camera_topic(
          channel.topic
      )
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

  num_frames = min(max_frames, max(2, int(math.ceil(duration_sec * fps))))
  eff_fps = num_frames / duration_sec
  target_times_ns = [
      int(t0_ns + i * (t1_ns - t0_ns) / max(1, num_frames - 1))
      for i in range(num_frames)
  ]
  frame_rel_times = [(t - t0_ns) / 1e9 for t in target_times_ns]

  # Proportional slots: 16:9 top camera (e.g. 640x360) over two 4:3 wrist
  # cameras (e.g. 320x240 each) -> 640x600 total; each stream is also
  # aspect-ratio-preserved (letterbox/pillarbox) so no camera is ever stretched.
  top_h = ((tile_width * 9) // 16) & ~1
  wrist_h = ((tile_width * 3) // 8) & ~1
  half_w = (tile_width // 2) & ~1

  decoded_views: dict[str, list[np.ndarray]] = {}
  for cam_key in list(cam_packets.keys()):
    pkts = cam_packets.pop(cam_key)
    pkts.sort(key=lambda x: x[0])
    cam_w = tile_width if cam_key == "top" else half_w
    cam_h = top_h if cam_key == "top" else wrist_h
    frames = _decode_camera_packets(
        pkts, target_times_ns, cam_w, cam_h, keyframes_only=keyframes_only
    )
    del pkts
    if frames:
      decoded_views[cam_key] = frames

  if not decoded_views:
    raise RuntimeError(f"Failed to decode any camera frames in {episode_mcap}")

  blank_top = np.zeros((top_h, tile_width, 3), dtype=np.uint8)
  blank_wrist = np.zeros((wrist_h, half_w, 3), dtype=np.uint8)

  composite_frames: list[np.ndarray] = []
  for i in range(num_frames):
    top_img = decoded_views["top"][i] if "top" in decoded_views else blank_top
    left_img = (
        decoded_views["left"][i] if "left" in decoded_views else blank_wrist
    )
    right_img = (
        decoded_views["right"][i] if "right" in decoded_views else blank_wrist
    )
    bottom = np.concatenate([left_img, right_img], axis=1)
    composite = np.concatenate([top_img, bottom], axis=0)
    composite_frames.append(composite)

  del decoded_views
  _write_mp4(composite_frames, out_mp4, fps=max(1.0, eff_fps))
  return t0_ns, duration_sec, composite_frames, frame_rel_times


# ---------------------------------------------------------------------------
# 4. Worker function (runs in ProcessPoolExecutor, cleans up raw MCAPs)
# ---------------------------------------------------------------------------


def _process_episode_worker(
    split: str,
    ep: EpisodeRef,
    is_unseen_task: bool,
    cfg: WorkerConfig,
) -> tuple[str, list[dict[str, Any]], str | None]:
  """Download to tmp_dir, tile MP4 into videos_dir, delete raw MCAPs."""
  # Silence verbose libav warnings inside worker processes.
  av.logging.set_level(av.logging.ERROR)

  videos_dir = Path(cfg.videos_dir)
  ep_tmp_dir = Path(cfg.tmp_dir) / ep.episode_id
  ep_tmp_dir.mkdir(parents=True, exist_ok=True)

  try:
    ep_mcap, ann_mcap = download_episode(
        ep=ep,
        repo_id=cfg.repo_id,
        revision=cfg.revision,
        dest_dir=ep_tmp_dir,
        token=cfg.hf_token,
    )

    out_mp4 = videos_dir / split / f"{ep.episode_id}.mp4"
    t0_ns, duration_sec, composite_frames, frame_times = extract_tiled_video(
        episode_mcap=ep_mcap,
        out_mp4=out_mp4,
        fps=cfg.fps,
        max_frames=cfg.max_frames,
        tile_width=cfg.tile_width,
        tile_height=cfg.tile_height,
        keyframes_only=cfg.keyframes_only,
    )

    segments = parse_annotations(
        annotation_mcap=ann_mcap,
        t0_ns=t0_ns,
        duration_sec=duration_sec,
    )
    if not segments:
      if out_mp4.exists():
        out_mp4.unlink()
      return ep.episode_id, [], "no valid /subtask-annotation segments"

    solution_obj = {
        "subtask-annotation": [s.to_dict() for s in segments],
    }
    solution_json = json.dumps(solution_obj, ensure_ascii=False)
    user_prompt = EPISODE_USER_PROMPT.format(duration=duration_sec)
    abs_video = str(out_mp4.resolve())

    records: list[dict[str, Any]] = []

    if split == "sft":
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

      if cfg.include_clip_sft:
        clip_indices = list(range(len(segments)))
        if len(clip_indices) > cfg.max_clips_per_episode:
          rng = random.Random(hash(ep.episode_id))
          clip_indices = rng.sample(clip_indices, cfg.max_clips_per_episode)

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
              videos_dir
              / "sft_clips"
              / f"{ep.episode_id}_seg{seg_idx:02d}.mp4"
          )
          _write_mp4(seg_frames, clip_mp4, fps=max(1.0, cfg.fps))
          records.append({
              "messages": [
                  {"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": CLIP_USER_PROMPT},
                  {"role": "assistant", "content": seg.data},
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

    return ep.episode_id, records, None

  except Exception as exc:  # pylint: disable=broad-except
    return ep.episode_id, [], str(exc)

  finally:
    if not cfg.keep_raw_mcap:
      shutil.rmtree(ep_tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
  default_workers = max(1, (os.cpu_count() or 4) - 2)
  p = argparse.ArgumentParser(
      description="Prepare SFT, GRPO, and Val Qwen3-VL datasets from ABC-130k."
  )
  p.add_argument(
      "--output-dir",
      type=Path,
      default=OUTPUT_DIR_PREFIX,
      help=(
          "Local directory (always prefixed with /workspace/abc130k) for "
          "tiled MP4s and JSONLs."
      ),
  )
  p.add_argument(
      "--tmp-dir",
      type=Path,
      default=Path(tempfile.gettempdir()) / "abc130k_raw_mcap",
      help=(
          "Fast local scratch dir for temporary .mcap downloads (deleted "
          "immediately after each episode's MP4 is generated)."
      ),
  )
  p.add_argument(
      "--keep-raw-mcap",
      action="store_true",
      help="Keep downloaded raw .mcap files instead of deleting them.",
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
  p.add_argument("--sft-episodes", type=int, default=None)
  p.add_argument("--grpo-episodes", type=int, default=None)
  p.add_argument("--val-episodes", type=int, default=None)
  p.add_argument("--holdout-val-tasks", type=int, default=None)
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--fps", type=float, default=2.0)
  p.add_argument("--max-frames", type=int, default=64)
  p.add_argument("--tile-width", type=int, default=640)
  p.add_argument("--tile-height", type=int, default=480)
  p.add_argument(
      "--keyframes-only",
      action="store_true",
      help=(
          "Decode only H.264/H.265 keyframes (~5-10x faster decode; effective "
          "temporal resolution equals the video's keyframe/GOP rate, ~1 FPS)."
      ),
  )
  p.add_argument(
      "--include-clip-sft",
      action=argparse.BooleanOptionalAction,
      default=True,
      help=(
          "Also generate cropped single-subtask clip SFT samples "
          "(default: enabled; pass --no-include-clip-sft to disable)."
      ),
  )
  p.add_argument("--max-clips-per-episode", type=int, default=None)
  p.add_argument(
      "--num-workers",
      type=int,
      default=default_workers,
      help=f"Parallel worker processes (default: {default_workers}).",
  )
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
  if output_dir == OUTPUT_DIR_PREFIX or OUTPUT_DIR_PREFIX in output_dir.parents:
    return output_dir
  rel = str(output_dir).lstrip("/")
  return OUTPUT_DIR_PREFIX / rel if rel else OUTPUT_DIR_PREFIX


def _load_existing_episode_ids(jsonl_path: Path) -> set[str]:
  """Load already-processed episode_ids from an existing JSONL for resume."""
  done: set[str] = set()
  if not jsonl_path.exists():
    return done
  with jsonl_path.open("r", encoding="utf-8") as f:
    for line in f:
      try:
        rec = json.loads(line)
        ep_id = rec.get("metadata", {}).get("episode_id")
        if ep_id:
          done.add(ep_id)
      except json.JSONDecodeError:
        continue
  return done


def main() -> None:
  args = parse_args()
  args.output_dir = _resolve_output_dir(args.output_dir)
  logger.info(
      "Output dir: %s | Temp MCAP dir: %s | Workers: %d (processes)",
      args.output_dir,
      args.tmp_dir,
      args.num_workers,
  )
  videos_dir = args.output_dir / "videos"
  datasets_dir = args.output_dir / "datasets"
  args.output_dir.mkdir(parents=True, exist_ok=True)
  datasets_dir.mkdir(parents=True, exist_ok=True)
  args.tmp_dir.mkdir(parents=True, exist_ok=True)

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
    ep_tmp = args.tmp_dir / ep.episode_id
    ep_mcap, ann_mcap = download_episode(
        ep, args.repo_id, args.revision, ep_tmp, args.hf_token
    )
    inspect_mcap_topics(ep_mcap)
    inspect_mcap_topics(ann_mcap)
    if not args.keep_raw_mcap:
      shutil.rmtree(ep_tmp, ignore_errors=True)
    return

  splits = split_episodes(
      episodes=annotated,
      sft_count=args.sft_episodes,
      grpo_count=args.grpo_episodes,
      val_count=args.val_episodes,
      holdout_val_tasks=args.holdout_val_tasks,
      seed=args.seed,
  )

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

  cfg = WorkerConfig(
      repo_id=args.repo_id,
      revision=args.revision,
      hf_token=args.hf_token,
      fps=args.fps,
      max_frames=args.max_frames,
      tile_width=args.tile_width,
      tile_height=args.tile_height,
      include_clip_sft=args.include_clip_sft,
      max_clips_per_episode=args.max_clips_per_episode,
      keyframes_only=args.keyframes_only,
      keep_raw_mcap=args.keep_raw_mcap,
      tmp_dir=str(args.tmp_dir),
      videos_dir=str(videos_dir),
  )

  for split_name in ("sft", "grpo", "val"):
    out_jsonl = datasets_dir / f"{split_name}.jsonl"
    done_ids = _load_existing_episode_ids(out_jsonl)
    items = [
        (ep, unseen)
        for ep, unseen in splits[split_name]
        if ep.episode_id not in done_ids
    ]
    if done_ids:
      logger.info(
          "Resuming %s: %d already done, %d remaining.",
          split_name,
          len(done_ids),
          len(items),
      )
    if not items:
      continue

    written = 0
    failed = 0
    with (
        out_jsonl.open("a", encoding="utf-8") as fout,
        ProcessPoolExecutor(max_workers=args.num_workers) as pool,
    ):
      futures = {
          pool.submit(_process_episode_worker, split_name, ep, unseen, cfg): (
              ep.episode_id
          )
          for ep, unseen in items
      }
      for fut in tqdm(
          as_completed(futures),
          total=len(futures),
          desc=f"Building {split_name}",
      ):
        ep_id, records, err = fut.result()
        if err is not None:
          failed += 1
          logger.warning("Failed episode %s: %s", ep_id, err)
          continue
        for rec in records:
          fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
          written += 1
        fout.flush()

    logger.info(
        "Split %s: appended %d records to %s (%d failed).",
        split_name,
        written,
        out_jsonl,
        failed,
    )


if __name__ == "__main__":
  main()

