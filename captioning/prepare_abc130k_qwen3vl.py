#!/usr/bin/env python3
"""Download annotated XDOF/ABC-130k episodes from Hugging Face and build
SFT, GRPO, and Validation datasets for Qwen3-VL in ms-swift JSONL format.

Key optimizations for 16-32 vCPU RunPod pods:
  - Decoupled download ThreadPool (1 shared hf_xet runtime) -> bounded queue ->
    single spawn ProcessPoolExecutor shared across all 3 splits.
  - HF tuning: disables 10 GiB Xet chunk cache, pins revision SHA, caches repo
    file listing locally, auto-uses /dev/shm when ample RAM is free.
  - Downloads tiny annotation.mcap first; skips episode.mcap if unannotated.
  - Official mcap reader APIs with O(1) topic set filter & log_time_order=False.
  - Annex-B NAL indexing + GOP-selective decode (skips empty GOPs & GOP tails;
    supports --keyframe-snap-sec and --keyframes-only) + Flags2.fast/nokey loop filter.
  - End-to-end YUV420p scaling/compositing (cached SwsContext, zero RGB copies),
    in-memory H.264 encode (`preset=ultrafast`, `tune=fastdecode`), atomic writes.

Dependencies:
  pip install -U huggingface_hub hf_xet mcap mcap-protobuf-support av numpy tqdm
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

# Configure before importing huggingface_hub / hf_xet.
os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_XET_CACHE", str(Path(tempfile.gettempdir()) / "abc130k_xet_cache"))
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
import dataclasses
from fractions import Fraction
import io
import json
import logging
import math
import multiprocessing
import random
import re
import shutil
import threading
import time
from typing import Any

import av
from av.codec.context import Flags2
from av.video.reformatter import VideoReformatter
from huggingface_hub import HfApi, hf_hub_download
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("abc130k_prep")

DEFAULT_REPO_ID = "XDOF/ABC-130k"
OUTPUT_DIR_PREFIX = Path("/workspace/abc130k")

TIER_PRESETS: dict[str, dict[str, int]] = {
    "pilot": {"sft_episodes": 1000, "grpo_episodes": 400, "val_episodes": 200, "holdout_val_tasks": 10},
    "sweet_spot": {"sft_episodes": 5000, "grpo_episodes": 1500, "val_episodes": 500, "holdout_val_tasks": 10},
    "scale": {"sft_episodes": 15000, "grpo_episodes": 3500, "val_episodes": 1000, "holdout_val_tasks": 10},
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

_SC3, _SC4 = b"\x00\x00\x01", b"\x00\x00\x00\x01"
_ANN_PARSE_LOCK = threading.Lock()


@dataclasses.dataclass(frozen=True)
class EpisodeRef:
  episode_id: str
  task: str
  episode_mcap_path: str
  annotation_mcap_path: str


@dataclasses.dataclass
class SubtaskSegment:
  start: float
  end: float
  data: str

  def to_dict(self) -> dict[str, Any]:
    return {"start": round(self.start, 2), "end": round(self.end, 2), "data": self.data}


@dataclasses.dataclass(frozen=True)
class WorkerConfig:
  fps: float
  max_frames: int
  tile_width: int
  tile_height: int
  crf: int
  keyframes_only: bool
  keyframe_snap_sec: float
  fast_decode: bool
  keep_raw_mcap: bool
  videos_dir: str


# ---------------------------------------------------------------------------
# 1. Hugging Face discovery (cached), splitting, and retrying downloads
# ---------------------------------------------------------------------------


def _atomic_write_bytes(path: Path, data: bytes) -> None:
  tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
  try:
    tmp.write_bytes(data)
    os.replace(tmp, path)
  except BaseException:
    tmp.unlink(missing_ok=True)
    raise


def _infer_task_from_path(rel_dir: str) -> str:
  m = re.search(r"task=([^/]+)", rel_dir)
  if m:
    return m.group(1)
  parts = rel_dir.strip("/").split("/")
  return parts[-2] if len(parts) >= 2 else "unknown"


def discover_annotated_episodes(
    repo_id: str,
    revision: str,
    token: str | None,
    path_prefix: str | None = None,
    cache_path: Path | None = None,
    refresh_index: bool = False,
) -> tuple[list[EpisodeRef], str]:
  """Resolve revision SHA, list repo files (with disk cache), return annotated episodes."""
  api = HfApi(token=token)
  try:
    resolved_rev = api.dataset_info(repo_id=repo_id, revision=revision).sha or revision
  except Exception:  # pylint: disable=broad-except
    resolved_rev = revision

  cache_key = {"repo_id": repo_id, "revision": resolved_rev, "path_prefix": path_prefix}
  if cache_path and not refresh_index and cache_path.exists():
    try:
      cached = json.loads(cache_path.read_text(encoding="utf-8"))
      if cached.get("key") == cache_key and isinstance(cached.get("episodes"), list):
        eps = [EpisodeRef(*row) for row in cached["episodes"]]
        logger.info("Loaded %d cached annotated episodes from %s", len(eps), cache_path)
        return eps, resolved_rev
    except Exception:  # pylint: disable=broad-except
      pass

  logger.info("Listing files in %s@%s ...", repo_id, resolved_rev[:12])
  t0 = time.perf_counter()
  by_dir: dict[str, int] = defaultdict(int)
  for fpath in api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=resolved_rev):
    if path_prefix and not fpath.startswith(path_prefix):
      continue
    if fpath.endswith("/episode.mcap") or fpath == "episode.mcap":
      by_dir[fpath[:-13] if "/" in fpath else "."] |= 1
    elif fpath.endswith("/annotation.mcap") or fpath == "annotation.mcap":
      by_dir[fpath[:-16] if "/" in fpath else "."] |= 2

  ep_re = re.compile(r"[^a-zA-Z0-9_.-]+")
  annotated = [
      EpisodeRef(
          episode_id=ep_re.sub("_", parent).strip("_"),
          task=_infer_task_from_path(parent),
          episode_mcap_path="episode.mcap" if parent == "." else f"{parent}/episode.mcap",
          annotation_mcap_path="annotation.mcap" if parent == "." else f"{parent}/annotation.mcap",
      )
      for parent in sorted(by_dir)
      if by_dir[parent] == 3
  ]
  logger.info("Found %d annotated episodes across %d tasks in %.1fs.", len(annotated), len({e.task for e in annotated}), time.perf_counter() - t0)

  if cache_path:
    try:
      payload = {"key": cache_key, "episodes": [list(dataclasses.astuple(e)) for e in annotated]}
      _atomic_write_bytes(cache_path, json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    except OSError as exc:
      logger.warning("Could not write episode cache %s: %s", cache_path, exc)
  return annotated, resolved_rev


def _stratified_sample(by_task: dict[str, list[EpisodeRef]], target_count: int, rng: random.Random) -> list[EpisodeRef]:
  selected: list[EpisodeRef] = []
  tasks = [t for t, eps in by_task.items() if eps]
  rng.shuffle(tasks)
  while len(selected) < target_count and tasks:
    next_tasks: list[str] = []
    for task in tasks:
      if len(selected) >= target_count:
        break
      selected.append(by_task[task].pop())
      if by_task[task]:
        next_tasks.append(task)
    tasks = next_tasks
  return selected


def split_episodes(
    episodes: list[EpisodeRef], sft_count: int, grpo_count: int, val_count: int, holdout_val_tasks: int, seed: int
) -> dict[str, list[tuple[EpisodeRef, bool]]]:
  rng = random.Random(seed)
  by_task: dict[str, list[EpisodeRef]] = defaultdict(list)
  for ep in episodes:
    by_task[ep.task].append(ep)
  for eps in by_task.values():
    rng.shuffle(eps)

  all_tasks = sorted(by_task)
  rng.shuffle(all_tasks)
  val_unseen: list[tuple[EpisodeRef, bool]] = []
  if holdout_val_tasks > 0 and len(all_tasks) > holdout_val_tasks:
    unseen_pool = {t: by_task.pop(t) for t in all_tasks[:holdout_val_tasks]}
    val_unseen = [(ep, True) for ep in _stratified_sample(unseen_pool, max(1, val_count // 2), rng)]

  val_seen = [(ep, False) for ep in _stratified_sample(by_task, max(0, val_count - len(val_unseen)), rng)]
  grpo_eps = [(ep, False) for ep in _stratified_sample(by_task, grpo_count, rng)]
  sft_eps = [(ep, False) for ep in _stratified_sample(by_task, sft_count, rng)]
  splits = {"sft": sft_eps, "grpo": grpo_eps, "val": val_unseen + val_seen}
  for name, items in splits.items():
    logger.info("Split %-4s: %d episodes across %d tasks", name, len(items), len({ep.task for ep, _ in items}))
  return splits


def _hf_download_with_retry(repo_id: str, filename: str, revision: str, dest_dir: Path, token: str | None, attempts: int = 4) -> Path:
  for i in range(attempts):
    try:
      return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", revision=revision, local_dir=str(dest_dir), token=token))
    except Exception:
      if i + 1 >= attempts:
        raise
      time.sleep(min(30.0, (2.0**i) + random.uniform(0.0, 1.0)))
  raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# 2. MCAP reading (official mcap + mcap-protobuf APIs)
# ---------------------------------------------------------------------------


def _extract_text_field(proto_msg: Any) -> str:
  for attr in ("data", "text", "label", "annotation", "value"):
    val = getattr(proto_msg, attr, None)
    if isinstance(val, str) and val.strip():
      return val.strip()
  if hasattr(proto_msg, "ListFields"):
    for _, val in proto_msg.ListFields():
      if isinstance(val, str) and val.strip():
        return val.strip()
  return str(proto_msg).strip()


def _extract_msg_time_ns(proto_msg: Any, fallback_ns: int) -> int:
  ts = getattr(proto_msg, "timestamp", None)
  if ts is not None:
    total = int(getattr(ts, "seconds", 0)) * 1_000_000_000 + int(getattr(ts, "nanos", 0))
    if total > 0:
      return total
  return fallback_ns


def inspect_mcap_topics(mcap_path: Path) -> None:
  with mcap_path.open("rb") as f:
    summary = make_reader(f, validate_crcs=False).get_summary()
    logger.info("=== MCAP summary for %s ===", mcap_path)
    if summary and summary.channels:
      for cid, ch in sorted(summary.channels.items()):
        schema = summary.schemas.get(ch.schema_id)
        cnt = summary.statistics.channel_message_counts.get(cid, 0) if summary.statistics else "?"
        logger.info("  topic=%-40s schema=%-35s count=%s", ch.topic, schema.name if schema else "unknown", cnt)


def extract_raw_annotation_events(annotation_mcap: Path) -> list[tuple[int, str]]:
  events: list[tuple[int, str]] = []
  with annotation_mcap.open("rb") as f:
    reader = make_reader(f, validate_crcs=False, decoder_factories=[DecoderFactory()])
    for _, _, msg, proto in reader.iter_decoded_messages(topics={"/subtask-annotation"}, log_time_order=False):
      text = _extract_text_field(proto)
      if text:
        events.append((_extract_msg_time_ns(proto, msg.log_time), text))
  return events


def build_subtask_segments(raw_events: list[tuple[int, str]], t0_ns: int, duration_sec: float, min_segment_sec: float = 0.25) -> list[SubtaskSegment]:
  rel = sorted((max(0.0, (ns - t0_ns) / 1e9), txt) for ns, txt in raw_events)
  segs: list[SubtaskSegment] = []
  for t_sec, txt in rel:
    if segs and segs[-1].data == txt:
      continue
    if segs:
      segs[-1].end = min(duration_sec, t_sec)
    segs.append(SubtaskSegment(start=t_sec, end=duration_sec, data=txt))
  if segs:
    segs[-1].end = max(segs[-1].end, duration_sec)
    segs = [s for s in segs if (s.end - s.start) >= min_segment_sec and s.data]
  return segs


def _classify_camera_topic(topic: str) -> str | None:
  t = topic.lower()
  if any(k in t for k in ("info", "calib", "depth")) or not any(k in t for k in ("camera", "image", "video")):
    return None
  if any(k in t for k in ("top", "head", "exo")):
    return "top"
  if "left" in t:
    return "left"
  if "right" in t:
    return "right"
  return None


def extract_camera_packets(episode_mcap: Path) -> tuple[dict[str, list[tuple[int, bytes]]], dict[str, str]]:
  """Extract ONLY the 3 camera streams via official mcap reader APIs."""
  cam_packets: dict[str, list[tuple[int, bytes]]] = defaultdict(list)
  cam_formats: dict[str, str] = {}
  with episode_mcap.open("rb", buffering=4 * 1024 * 1024) as f:
    reader = make_reader(f, validate_crcs=False, decoder_factories=[DecoderFactory()])
    summary = reader.get_summary()
    topic_to_cam: dict[str, str] = {}
    if summary and summary.channels:
      seen: set[str] = set()
      for ch in sorted(summary.channels.values(), key=lambda c: c.topic):
        cam = _classify_camera_topic(ch.topic)
        if cam and cam not in seen:
          seen.add(cam)
          topic_to_cam[ch.topic] = cam

    filter_topics = set(topic_to_cam) if topic_to_cam else None
    seen_cams = set(topic_to_cam.values())
    for _, ch, msg, proto in reader.iter_decoded_messages(topics=filter_topics, log_time_order=False):
      cam = topic_to_cam.get(ch.topic)
      if cam is None:
        cam = _classify_camera_topic(ch.topic)
        if cam is None or cam in seen_cams:
          continue
        seen_cams.add(cam)
        topic_to_cam[ch.topic] = cam
      raw = getattr(proto, "data", None)
      if not raw:
        continue
      if cam not in cam_formats:
        cam_formats[cam] = str(getattr(proto, "format", "h264") or "h264")
      cam_packets[cam].append((msg.log_time, bytes(raw)))

  for cam in cam_packets:
    cam_formats.setdefault(cam, "h264")
  return cam_packets, cam_formats


# ---------------------------------------------------------------------------
# 3. Annex-B NAL indexing + unified GOP-selective decoder -> YUV420p tiles
# ---------------------------------------------------------------------------


def _resolve_codec_name(fmt: str) -> str:
  f = fmt.lower()
  if "265" in f or "hevc" in f:
    return "hevc"
  if "jpg" in f or "jpeg" in f:
    return "mjpeg"
  if "png" in f:
    return "png"
  return "h264"


def _index_annexb_keyframes(packets: list[tuple[int, bytes]], is_hevc: bool) -> tuple[list[int], dict[int, tuple[bool, bytes]]]:
  """Locate H.264 IDR / HEVC IRAP keyframes and track latest VPS/SPS/PPS."""
  kf_indices: list[int] = []
  kf_info: dict[int, tuple[bool, bytes]] = {}
  latest = [b"", b"", b""]  # [vps, sps, pps]

  for i, (_, payload) in enumerate(packets):
    n = len(payload)
    idx = payload.find(_SC3, 0) if n >= 5 else -1
    if idx < 0 or idx > 4:
      continue
    is_kf = False
    inline = [False, False, False]
    while idx >= 0 and (hdr := idx + 3) < n:
      if is_hevc:
        nt = (payload[hdr] >> 1) & 0x3F
        if nt <= 31:
          is_kf = 16 <= nt <= 21
          break
        nxt = payload.find(_SC3, hdr)
        if nt in (32, 33, 34):
          end = nxt - 1 if (nxt > hdr and payload[nxt - 1] == 0) else (nxt if nxt >= 0 else n)
          slot = nt - 32
          latest[slot] = _SC4 + payload[hdr:end]
          inline[slot] = True
      else:
        nt = payload[hdr] & 0x1F
        if nt == 5:
          is_kf = True
          break
        if 1 <= nt <= 4:
          break
        nxt = payload.find(_SC3, hdr)
        if nt in (7, 8):
          end = nxt - 1 if (nxt > hdr and payload[nxt - 1] == 0) else (nxt if nxt >= 0 else n)
          slot = nt - 6  # 1=sps, 2=pps
          latest[slot] = _SC4 + payload[hdr:end]
          inline[slot] = True
      idx = nxt
    if is_kf:
      kf_indices.append(i)
      has_inline = all(inline) if is_hevc else (inline[1] and inline[2])
      params = b"".join(latest if is_hevc else latest[1:])
      kf_info[i] = (has_inline, params)
  return kf_indices, kf_info


def _nearest_index(times: list[int], target: int) -> int:
  pos = bisect_left(times, target)
  if pos == 0:
    return 0
  if pos >= len(times):
    return len(times) - 1
  return pos - 1 if abs(times[pos - 1] - target) <= abs(times[pos] - target) else pos


def plan_target_packet_indices(
    packet_times: list[int], target_times_ns: list[int], keyframe_indices: list[int],
    keyframes_only: bool = False, keyframe_snap_sec: float = 0.0,
) -> list[int]:
  if not packet_times or not target_times_ns:
    return []
  if keyframes_only and keyframe_indices:
    kf_times = [packet_times[k] for k in keyframe_indices]
    return [keyframe_indices[_nearest_index(kf_times, t)] for t in target_times_ns]
  snap_ns = int(round(max(0.0, keyframe_snap_sec) * 1e9))
  kf_times = [packet_times[k] for k in keyframe_indices] if (snap_ns > 0 and keyframe_indices) else None
  out: list[int] = []
  for target in target_times_ns:
    if kf_times is not None:
      kp = _nearest_index(kf_times, target)
      if abs(kf_times[kp] - target) <= snap_ns:
        out.append(keyframe_indices[kp])
        continue
    out.append(_nearest_index(packet_times, target))
  return out


def _scale_to_yuv420p_tile(vframe: av.VideoFrame, ref: VideoReformatter, out_w: int, out_h: int) -> tuple[av.VideoFrame, int, int]:
  scale = min(out_w / vframe.width, out_h / vframe.height)
  new_w = max(2, min(out_w, int(round(vframe.width * scale)) & ~1))
  new_h = max(2, min(out_h, int(round(vframe.height * scale)) & ~1))
  x0, y0 = ((out_w - new_w) // 2) & ~1, ((out_h - new_h) // 2) & ~1
  return ref.reformat(vframe, width=new_w, height=new_h, format="yuv420p", interpolation="FAST_BILINEAR"), x0, y0


def _decode_camera_packets(
    packets: list[tuple[int, bytes]], codec_fmt: str, target_times_ns: list[int],
    out_width: int, out_height: int, keyframes_only: bool = False,
    keyframe_snap_sec: float = 0.0, fast_decode: bool = True,
) -> tuple[list[tuple[av.VideoFrame, int, int]], int]:
  """Unified GOP-selective / keyframe-only / intra decoder -> YUV420p tiles."""
  if not packets or not target_times_ns:
    return [], 0

  codec_name = _resolve_codec_name(codec_fmt)
  pkt_times = [ts for ts, _ in packets]
  n_pkts = len(packets)
  intra_only = codec_name in ("mjpeg", "png")

  kf_indices, kf_info = ([], {}) if intra_only else _index_annexb_keyframes(packets, codec_name == "hevc")
  target_indices = plan_target_packet_indices(
      pkt_times, target_times_ns, kf_indices,
      keyframes_only=(keyframes_only and not intra_only),
      keyframe_snap_sec=0.0 if intra_only else keyframe_snap_sec,
  )

  # Build minimal contiguous decode spans: (start, limit, extra_end, prefix, needed_set, flush_after).
  spans: list[tuple[int, int, int, bytes, set[int], bool]] = []
  if intra_only or (keyframes_only and kf_indices):
    for idx in sorted(set(target_indices)):
      has_in, params = kf_info.get(idx, (True, b""))
      spans.append((idx, idx + 1, idx + 1, b"" if has_in else params, {idx}, True))
  elif kf_indices:
    gops: dict[int, set[int]] = defaultdict(set)
    for idx in set(target_indices):
      gops[bisect_right(kf_indices, idx) - 1].add(idx)
    for g in sorted(gops):
      k_start = 0 if g < 0 else kf_indices[g]
      k_end = kf_indices[g + 1] if g + 1 < len(kf_indices) else n_pkts
      max_need = max(gops[g])
      has_in, params = kf_info.get(k_start, (True, b""))
      spans.append((k_start, min(k_end, max_need + 1), min(k_end, max_need + 17), b"" if has_in else params, gops[g], False))
  else:
    need = set(target_indices)
    max_need = max(need)
    spans.append((0, min(n_pkts, max_need + 1), min(n_pkts, max_need + 17), b"", need, False))

  codec = av.CodecContext.create(codec_name, "r")
  codec.thread_count = 1
  try:
    codec.thread_type = "NONE"
  except Exception:  # pylint: disable=broad-except
    pass
  if not intra_only:
    if fast_decode:
      codec.flags2 |= Flags2.fast
      codec.options = {"skip_loop_filter": "nokey"}
    if keyframes_only:
      codec.skip_frame = "NONKEY"

  reformatter = VideoReformatter()
  decoded: dict[int, tuple[av.VideoFrame, int, int]] = {}
  frames_decoded = 0
  last_fed = -2

  for start, limit, extra_end, prefix, needed, flush_each in spans:
    jumped = last_fed + 1 != start
    if jumped and last_fed >= 0:
      codec.flush_buffers()
    remaining = set(needed)

    def _consume(frames: list[av.VideoFrame], fallback_idx: int) -> None:
      nonlocal frames_decoded
      for fr in frames:
        frames_decoded += 1
        fr_idx = int(fr.pts) if fr.pts is not None else fallback_idx
        if fr_idx in remaining:
          decoded[fr_idx] = _scale_to_yuv420p_tile(fr, reformatter, out_width, out_height)
          remaining.discard(fr_idx)

    for pkt_idx in range(start, extra_end):
      if pkt_idx >= limit and not remaining:
        break
      payload = (prefix + packets[pkt_idx][1]) if (jumped and pkt_idx == start and prefix) else packets[pkt_idx][1]
      pkt = av.Packet(payload)
      pkt.pts = pkt_idx
      last_fed = pkt_idx
      try:
        _consume(codec.decode(pkt), pkt_idx)
      except av.AVError:
        continue
      if not remaining:
        break

    if remaining or flush_each:
      if remaining:
        try:
          _consume(codec.decode(None), limit - 1)
        except av.AVError:
          pass
      codec.flush_buffers()
      last_fed = -2

  if not decoded:
    return [], frames_decoded
  avail = sorted(decoded)
  tiles = [decoded.get(i) or decoded[avail[_nearest_index(avail, i)]] for i in target_indices]
  return tiles, frames_decoded


# ---------------------------------------------------------------------------
# 4. YUV420p compositing + in-memory H.264 encode
# ---------------------------------------------------------------------------


def _plane_2d(plane: Any) -> np.ndarray:
  return np.frombuffer(memoryview(plane), dtype=np.uint8).reshape(plane.height, abs(plane.line_size))[:, : plane.width]


def _encode_mp4_bytes(
    views: dict[str, list[tuple[av.VideoFrame, int, int]]], num_frames: int, fps: float,
    tile_w: int, top_h: int, wrist_h: int, half_w: int, crf: int,
) -> bytes:
  """Composite on-the-fly in YUV420p and encode H.264 MP4 into memory."""
  total_h = top_h + wrist_h
  buf = io.BytesIO()
  container = av.open(buf, mode="w", format="mp4")
  try:
    rate = Fraction(fps).limit_denominator(1000)
    if rate <= 0:
      rate = Fraction(1, 1)
    stream = container.add_stream("libx264", rate=rate)
    stream.width, stream.height, stream.pix_fmt = tile_w, total_h, "yuv420p"
    stream.options = {"crf": str(crf), "preset": "ultrafast", "tune": "fastdecode", "threads": "1"}
    slots = (("top", 0, 0), ("left", 0, top_h), ("right", half_w, top_h))

    for i in range(num_frames):
      comp = av.VideoFrame(tile_w, total_h, "yuv420p")
      dy, du, dv = (_plane_2d(comp.planes[p]) for p in range(3))
      dy.fill(16)
      du.fill(128)
      dv.fill(128)
      for cam, sx, sy in slots:
        if cam not in views:
          continue
        src_fr, x0, y0 = views[cam][i]
        x, y, w, h = sx + x0, sy + y0, src_fr.width, src_fr.height
        dy[y : y + h, x : x + w] = _plane_2d(src_fr.planes[0])
        du[y // 2 : (y + h) // 2, x // 2 : (x + w) // 2] = _plane_2d(src_fr.planes[1])
        dv[y // 2 : (y + h) // 2, x // 2 : (x + w) // 2] = _plane_2d(src_fr.planes[2])
      comp.pts = i
      for pkt in stream.encode(comp):
        container.mux(pkt)
    for pkt in stream.encode(None):
      container.mux(pkt)
  finally:
    container.close()
  return buf.getvalue()


# ---------------------------------------------------------------------------
# 5. Pure-CPU worker & decoupled producer-consumer pipeline
# ---------------------------------------------------------------------------


def _worker_init() -> None:
  av.logging.set_level(av.logging.ERROR)


def _process_episode_cpu(
    split: str, ep: EpisodeRef, is_unseen: bool, ep_mcap_str: str, ep_tmp_str: str,
    raw_ann: list[tuple[int, str]], dl_s: float, cfg: WorkerConfig,
) -> tuple[str, str, list[dict[str, Any]], str | None, dict[str, float]]:
  ep_mcap, ep_tmp, videos_dir = Path(ep_mcap_str), Path(ep_tmp_str), Path(cfg.videos_dir)
  stats = {"dl": dl_s, "mcap": 0.0, "dec": 0.0, "enc": 0.0, "f_dec": 0.0, "f_tot": 0.0}
  try:
    t0 = time.perf_counter()
    cam_packets, cam_formats = extract_camera_packets(ep_mcap)
    stats["mcap"] = time.perf_counter() - t0
    if not cfg.keep_raw_mcap:
      shutil.rmtree(ep_tmp, ignore_errors=True)
    if not cam_packets:
      return split, ep.episode_id, [], f"no camera topics in {ep_mcap.name}", stats

    for pkts in cam_packets.values():
      pkts.sort(key=lambda x: x[0])
    stats["f_tot"] = float(sum(len(p) for p in cam_packets.values()))
    t0_ns = min(p[0][0] for p in cam_packets.values())
    t1_ns = max(p[-1][0] for p in cam_packets.values())
    duration_sec = max(0.1, (t1_ns - t0_ns) / 1e9)

    segments = build_subtask_segments(raw_ann, t0_ns, duration_sec)
    if not segments:
      return split, ep.episode_id, [], "no valid /subtask-annotation segments", stats

    uncapped_frames = max(2, int(round(duration_sec * cfg.fps)))
    if cfg.max_frames > 0 and uncapped_frames > cfg.max_frames:
      num_frames = cfg.max_frames
      ep_fps = num_frames / duration_sec
      target_ns = [int(t0_ns + i * (t1_ns - t0_ns) / max(1, num_frames - 1)) for i in range(num_frames)]
    else:
      num_frames = uncapped_frames
      ep_fps = cfg.fps
      step_ns = 1e9 / cfg.fps
      target_ns = [min(t1_ns, t0_ns + int(round(i * step_ns))) for i in range(num_frames)]

    half_w = max(2, (cfg.tile_width // 2) & ~1)
    tile_w, top_h, wrist_h = half_w * 2, max(2, ((half_w * 2 * 9) // 16) & ~1), max(2, ((half_w * 2 * 3) // 8) & ~1)

    t0 = time.perf_counter()
    views: dict[str, list[tuple[av.VideoFrame, int, int]]] = {}
    for cam in list(cam_packets):
      pkts = cam_packets.pop(cam)
      tiles, n_dec = _decode_camera_packets(
          pkts, cam_formats.get(cam, "h264"), target_ns,
          tile_w if cam == "top" else half_w, top_h if cam == "top" else wrist_h,
          cfg.keyframes_only, cfg.keyframe_snap_sec, cfg.fast_decode,
      )
      del pkts
      stats["f_dec"] += n_dec
      if tiles:
        views[cam] = tiles
    stats["dec"] = time.perf_counter() - t0
    if not views:
      return split, ep.episode_id, [], f"failed to decode any frames in {ep_mcap.name}", stats

    t0 = time.perf_counter()
    ep_bytes = _encode_mp4_bytes(views, num_frames, ep_fps, tile_w, top_h, wrist_h, half_w, cfg.crf)
    del views
    stats["enc"] = time.perf_counter() - t0

    out_mp4 = videos_dir / split / f"{ep.episode_id}.mp4"
    _atomic_write_bytes(out_mp4, ep_bytes)

    solution_json = json.dumps({"subtask-annotation": [s.to_dict() for s in segments]}, ensure_ascii=False)
    user_prompt = EPISODE_USER_PROMPT.format(duration=duration_sec)
    abs_video = str(out_mp4.resolve())

    if split == "sft":
      records = [{
          "messages": [
              {"role": "system", "content": SYSTEM_PROMPT},
              {"role": "user", "content": user_prompt},
              {"role": "assistant", "content": solution_json},
          ],
          "videos": [abs_video],
          "metadata": {
              "episode_id": ep.episode_id, "task": ep.task,
              "granularity": "episode", "duration_sec": round(duration_sec, 2),
          },
      }]
    else:
      records = [{
          "messages": [
              {"role": "system", "content": SYSTEM_PROMPT},
              {"role": "user", "content": user_prompt},
          ],
          "videos": [abs_video],
          "solution": solution_json,
          "metadata": {
              "episode_id": ep.episode_id, "task": ep.task,
              "is_unseen_task": is_unseen,
              "duration_sec": round(duration_sec, 2),
              "num_subtasks": len(segments),
          },
      }]
    return split, ep.episode_id, records, None, stats
  except Exception as exc:  # pylint: disable=broad-except
    return split, ep.episode_id, [], str(exc), stats
  finally:
    if not cfg.keep_raw_mcap and ep_tmp.exists():
      shutil.rmtree(ep_tmp, ignore_errors=True)


def _download_episode_for_worker(
    ep: EpisodeRef, repo_id: str, revision: str, token: str | None, tmp_dir: Path, keep_raw: bool
) -> tuple[str | None, str, list[tuple[int, str]], float]:
  """Download tiny annotation.mcap first; only fetch episode.mcap if annotated."""
  ep_tmp = tmp_dir / ep.episode_id
  ep_tmp.mkdir(parents=True, exist_ok=True)
  t0 = time.perf_counter()
  try:
    ann = _hf_download_with_retry(repo_id, ep.annotation_mcap_path, revision, ep_tmp, token)
    with _ANN_PARSE_LOCK:
      raw_ann = extract_raw_annotation_events(ann)
    if not keep_raw:
      ann.unlink(missing_ok=True)
    if not raw_ann:
      if not keep_raw:
        shutil.rmtree(ep_tmp, ignore_errors=True)
      return None, str(ep_tmp), [], time.perf_counter() - t0
    ep_mcap = _hf_download_with_retry(repo_id, ep.episode_mcap_path, revision, ep_tmp, token)
    return str(ep_mcap), str(ep_tmp), raw_ann, time.perf_counter() - t0
  except BaseException:
    if not keep_raw:
      shutil.rmtree(ep_tmp, ignore_errors=True)
    raise


def _run_pipelined(
    work_items: list[tuple[str, EpisodeRef, bool]], repo_id: str, revision: str, token: str | None,
    tmp_dir: Path, datasets_dir: Path, cfg: WorkerConfig,
    num_workers: int, download_workers: int, prefetch: int,
) -> None:
  """Bounded download ThreadPool -> spawn CPU ProcessPool with zero lock/queue boilerplate."""
  max_in_flight = max(num_workers + prefetch, download_workers)
  fouts = {s: (datasets_dir / f"{s}.jsonl").open("a", encoding="utf-8") for s in ("sft", "grpo", "val")}
  written: dict[str, int] = defaultdict(int)
  failed: dict[str, int] = defaultdict(int)
  dirty: dict[str, int] = defaultdict(int)
  totals = {"dl": 0.0, "mcap": 0.0, "dec": 0.0, "enc": 0.0, "f_dec": 0.0, "f_tot": 0.0}
  ok, completed, last_flush = 0, 0, time.monotonic()
  wall_t0 = time.perf_counter()

  def _record(split: str, ep_id: str, recs: list[dict[str, Any]], err: str | None, st: dict[str, float]) -> None:
    nonlocal ok, completed, last_flush
    completed += 1
    for k in totals:
      totals[k] += st.get(k, 0.0)
    if err is not None:
      failed[split] += 1
      logger.warning("Failed %s (%s): %s", ep_id, split, err)
    else:
      ok += 1
      for rec in recs:
        fouts[split].write(json.dumps(rec, ensure_ascii=False) + "\n")
        written[split] += 1
      dirty[split] += 1
    now = time.monotonic()
    if dirty[split] >= 20 or (now - last_flush) >= 5.0:
      for s, c in list(dirty.items()):
        if c:
          fouts[s].flush()
          dirty[s] = 0
      last_flush = now
    pbar.update(1)
    if completed % 5 == 0 or completed == len(work_items):
      d = max(1, ok)
      skip = 100.0 * (1.0 - totals["f_dec"] / totals["f_tot"]) if totals["f_tot"] else 0.0
      pbar.set_postfix_str(
          f"dl={totals['dl']/d:.1f}s mcap={totals['mcap']/d:.2f}s "
          f"dec={totals['dec']/d:.2f}s enc={totals['enc']/d:.2f}s skip={skip:.0f}%",
          refresh=False,
      )

  it = iter(work_items)
  exhausted = False
  pending_dl: dict[Future[Any], tuple[str, EpisodeRef, bool]] = {}
  pending_cpu: dict[Future[Any], tuple[str, str]] = {}
  pbar = tqdm(total=len(work_items), desc="Processing ABC-130k", unit="ep")
  try:
    with (
        ProcessPoolExecutor(max_workers=num_workers, mp_context=multiprocessing.get_context("spawn"), initializer=_worker_init) as cpu_pool,
        ThreadPoolExecutor(max_workers=download_workers) as dl_pool,
    ):
      while not exhausted or pending_dl or pending_cpu:
        while not exhausted and len(pending_dl) + len(pending_cpu) < max_in_flight:
          item = next(it, None)
          if item is None:
            exhausted = True
            break
          pending_dl[dl_pool.submit(_download_episode_for_worker, item[1], repo_id, revision, token, tmp_dir, cfg.keep_raw_mcap)] = item

        done, _ = wait(set(pending_dl) | set(pending_cpu), return_when=FIRST_COMPLETED)
        for fut in done:
          if fut in pending_dl:
            split, ep, is_unseen = pending_dl.pop(fut)
            try:
              ep_mcap_str, ep_tmp_str, raw_ann, dl_s = fut.result()
            except Exception as exc:  # pylint: disable=broad-except
              _record(split, ep.episode_id, [], f"download failed: {exc}", {})
              continue
            if ep_mcap_str is None:
              _record(split, ep.episode_id, [], "no valid /subtask-annotation segments", {"dl": dl_s})
            else:
              fut_cpu = cpu_pool.submit(
                  _process_episode_cpu, split, ep, is_unseen,
                  ep_mcap_str, ep_tmp_str, raw_ann, dl_s, cfg,
              )
              pending_cpu[fut_cpu] = (split, ep.episode_id)
          else:
            split, ep_id = pending_cpu.pop(fut)
            try:
              _record(*fut.result())
            except Exception as exc:  # pylint: disable=broad-except
              _record(split, ep_id, [], str(exc), {})
  finally:
    pbar.close()
    for fout in fouts.values():
      fout.flush()
      fout.close()

  wall_s = max(1e-6, time.perf_counter() - wall_t0)
  for s in ("sft", "grpo", "val"):
    logger.info("Split %-4s: appended %d records (%d failed).", s, written[s], failed[s])
  if ok:
    skip = 100.0 * (1.0 - totals["f_dec"] / totals["f_tot"]) if totals["f_tot"] else 0.0
    logger.info(
        "Throughput: %.2f ep/s (%.1fs wall) | avg dl=%.2fs mcap=%.2fs "
        "dec=%.2fs enc=%.2fs | %.1f%% frames skipped.",
        ok / wall_s, wall_s, totals["dl"] / ok, totals["mcap"] / ok,
        totals["dec"] / ok, totals["enc"] / ok, skip,
    )


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def _choose_default_tmp_dir(max_in_flight: int) -> Path:
  shm = Path("/dev/shm")
  if shm.is_dir() and os.access(shm, os.W_OK):
    try:
      if shutil.disk_usage(shm).free >= max(8 * 1024**3, max_in_flight * 512 * 1024**2):
        return shm / "abc130k_raw_mcap"
    except OSError:
      pass
  return Path(tempfile.gettempdir()) / "abc130k_raw_mcap"


def _resolve_output_dir(output_dir: Path) -> Path:
  if output_dir == OUTPUT_DIR_PREFIX or OUTPUT_DIR_PREFIX in output_dir.parents:
    return output_dir
  rel = str(output_dir).lstrip("/")
  return OUTPUT_DIR_PREFIX / rel if rel else OUTPUT_DIR_PREFIX


def _load_existing_episode_ids(jsonl_path: Path) -> set[str]:
  done: set[str] = set()
  if not jsonl_path.exists():
    return done
  with jsonl_path.open("r", encoding="utf-8") as f:
    for line in f:
      try:
        ep_id = json.loads(line).get("metadata", {}).get("episode_id")
        if ep_id:
          done.add(ep_id)
      except json.JSONDecodeError:
        continue
  return done


def parse_args() -> argparse.Namespace:
  cpus = os.cpu_count() or 4
  p = argparse.ArgumentParser(description="Prepare SFT, GRPO, and Val Qwen3-VL datasets from ABC-130k.")
  p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_PREFIX)
  p.add_argument("--tmp-dir", type=Path, default=None, help="Temp MCAP dir (defaults to /dev/shm when ample RAM is free).")
  p.add_argument("--keep-raw-mcap", action="store_true")
  p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
  p.add_argument("--revision", default="main")
  p.add_argument("--hf-token", default=None)
  p.add_argument("--path-prefix", default=None)
  p.add_argument("--episode-ids", nargs="+", default=None, help="Process only specific episode_id(s) (space- or comma-separated).")
  p.add_argument("--refresh-index", action="store_true", help="Ignore cached episode index and re-list HF repo.")
  p.add_argument("--tier", choices=tuple(TIER_PRESETS), default="sweet_spot")
  p.add_argument("--sft-episodes", type=int, default=None)
  p.add_argument("--grpo-episodes", type=int, default=None)
  p.add_argument("--val-episodes", type=int, default=None)
  p.add_argument("--holdout-val-tasks", type=int, default=None)
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--fps", type=float, default=2.0)
  p.add_argument("--max-frames", type=int, default=0, help="Optional frame count cap (0 = no cap, sample entire episode at --fps).")
  p.add_argument("--tile-width", type=int, default=640)
  p.add_argument("--tile-height", type=int, default=480)
  p.add_argument("--crf", type=int, default=25)
  p.add_argument("--keyframes-only", action="store_true", help="Decode only selected IDR/IRAP keyframes (~20-50x faster).")
  p.add_argument("--keyframe-snap-sec", type=float, default=0.0, help="Snap targets within +/-Ns of a keyframe (e.g. 0.25).")
  p.add_argument("--fast-decode", action=argparse.BooleanOptionalAction, default=True, help="Enable Flags2.fast + skip_loop_filter=nokey.")
  p.add_argument("--num-workers", type=int, default=max(1, cpus - 1))
  p.add_argument("--download-workers", type=int, default=min(8, max(4, cpus // 2)))
  p.add_argument("--prefetch", type=int, default=None)
  p.add_argument("--inspect-only", action="store_true")
  args = p.parse_args()
  for k, v in TIER_PRESETS[args.tier].items():
    if getattr(args, k) is None:
      setattr(args, k, v)
  if args.prefetch is None:
    args.prefetch = max(4, args.num_workers // 2)
  if args.tmp_dir is None:
    args.tmp_dir = (
        Path(tempfile.gettempdir()) / "abc130k_raw_mcap"
        if args.keep_raw_mcap
        else _choose_default_tmp_dir(args.num_workers + args.prefetch)
    )
  return args


def main() -> None:
  args = parse_args()
  args.output_dir = _resolve_output_dir(args.output_dir)
  videos_dir, datasets_dir = args.output_dir / "videos", args.output_dir / "datasets"
  for d in (args.output_dir, datasets_dir, args.tmp_dir, *(videos_dir / s for s in ("sft", "grpo", "val"))):
    d.mkdir(parents=True, exist_ok=True)

  logger.info(
      "Out: %s | Tmp: %s | CPU: %d | DL: %d | Prefetch: %d | KF-only: %s | Snap: %.2fs | FastDec: %s",
      args.output_dir, args.tmp_dir, args.num_workers, args.download_workers, args.prefetch, args.keyframes_only, args.keyframe_snap_sec, args.fast_decode,
  )

  cache_path = args.output_dir / "annotated_episodes_cache.json"
  shared_cache = OUTPUT_DIR_PREFIX / "annotated_episodes_cache.json"
  if not cache_path.exists() and shared_cache.exists():
    cache_path = shared_cache

  annotated, resolved_rev = discover_annotated_episodes(
      args.repo_id, args.revision, args.hf_token, args.path_prefix,
      cache_path=cache_path, refresh_index=args.refresh_index,
  )
  if not annotated:
    raise SystemExit("No annotated episodes (with annotation.mcap) found.")

  if args.inspect_only:
    ep = annotated[0]
    ep_tmp = args.tmp_dir / ep.episode_id
    ep_tmp.mkdir(parents=True, exist_ok=True)
    inspect_mcap_topics(_hf_download_with_retry(args.repo_id, ep.episode_mcap_path, resolved_rev, ep_tmp, args.hf_token))
    inspect_mcap_topics(_hf_download_with_retry(args.repo_id, ep.annotation_mcap_path, resolved_rev, ep_tmp, args.hf_token))
    if not args.keep_raw_mcap:
      shutil.rmtree(ep_tmp, ignore_errors=True)
    return

  if args.episode_ids:
    wanted = {eid.strip() for raw in args.episode_ids for eid in raw.split(",") if eid.strip()}
    matched = [ep for ep in annotated if ep.episode_id in wanted]
    missing = wanted - {ep.episode_id for ep in matched}
    if missing:
      logger.warning("Requested episode_ids not found: %s", sorted(missing))
    if not matched:
      raise SystemExit("None of the requested --episode-ids were found.")
    splits = {"sft": [(ep, False) for ep in matched], "grpo": [], "val": []}
  else:
    splits = split_episodes(annotated, args.sft_episodes, args.grpo_episodes, args.val_episodes, args.holdout_val_tasks, args.seed)
    manifest = {s: [{"episode_id": ep.episode_id, "task": ep.task, "unseen_task": u} for ep, u in items] for s, items in splits.items()}
    _atomic_write_bytes(args.output_dir / "manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))

  work_items: list[tuple[str, EpisodeRef, bool]] = []
  for s in ("sft", "grpo", "val"):
    done_ids = _load_existing_episode_ids(datasets_dir / f"{s}.jsonl")
    rem = [(s, ep, u) for ep, u in splits[s] if ep.episode_id not in done_ids]
    if done_ids:
      logger.info("Resuming %s: %d done, %d remaining.", s, len(done_ids), len(rem))
    work_items.extend(rem)
  if not work_items:
    logger.info("All splits already complete!")
    return

  cfg = WorkerConfig(
      fps=args.fps, max_frames=args.max_frames, tile_width=args.tile_width, tile_height=args.tile_height,
      crf=args.crf, keyframes_only=args.keyframes_only, keyframe_snap_sec=args.keyframe_snap_sec,
      fast_decode=args.fast_decode, keep_raw_mcap=args.keep_raw_mcap, videos_dir=str(videos_dir),
  )
  _run_pipelined(
      work_items, args.repo_id, resolved_rev, args.hf_token, args.tmp_dir,
      datasets_dir, cfg,
      min(args.num_workers, len(work_items)),
      min(args.download_workers, len(work_items)),
      args.prefetch,
  )


if __name__ == "__main__":
  main()

