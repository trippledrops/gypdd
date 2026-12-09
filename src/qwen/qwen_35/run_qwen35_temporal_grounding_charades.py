import argparse
import csv
import io
import json
import os
import re
import tempfile
import urllib.request
import zipfile
from collections import OrderedDict
from typing import Dict, Iterator, List, Optional, Tuple

import torch
from datasets import load_dataset
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForImageTextToText, AutoProcessor

CHARADES_ANNOTATIONS_URL = (
    "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades.zip"
)
CHARADES_VIDEOS_URLS = {
    "default": (
        "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/"
        "Charades_v1.zip"
    ),
    "480p": (
        "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/"
        "Charades_v1_480.zip"
    ),
}
DEFAULT_ACTIVITYNET_VIDEO_DIR = "/workspace/ActivityNet_Captions/ActivityNet_Videos"


def normalize_and_clamp_interval(
    pred: Optional[Tuple[float, float]],
    duration: float,
    allow_normalized: bool = True,
) -> Optional[Tuple[float, float]]:
  if not pred:
    return None
  start, end = pred

  if (
      allow_normalized
      and duration > 5.0
      and 0.0 <= start <= 1.0
      and 0.0 <= end <= 1.0
  ):
    start = round(start * duration, 2)
    end = round(end * duration, 2)

  if duration > 0.0:
    start = max(0.0, min(start, duration))
    end = max(start, min(end, duration))
  else:
    start = max(0.0, start)
    end = max(start, end)
  return (round(start, 2), round(end, 2))


def parse_time_interval(
    response_text: str, duration: float
) -> Optional[Tuple[float, float]]:
  cleaned = response_text
  if "</think>" in response_text:
    cleaned = response_text.split("</think>")[-1].strip()
  else:
    cleaned = re.sub(
        r"<think>.*?</think>", "", response_text, flags=re.DOTALL
    ).strip()

  def to_seconds(val) -> float:
    s = str(val).strip()
    parts = [float(p) for p in s.split(":")]
    if len(parts) == 3:
      return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    elif len(parts) == 2:
      return parts[0] * 60.0 + parts[1]
    return float(parts[0])

  # Match HH:MM:SS or MM:SS format: e.g. [00:00 - 00:18], [00:38 - 00:48]
  time_str_pattern = (
      r"((?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?)\s*(?:,|to|-|–)\s*"
      r"((?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?)"
  )
  matches = re.findall(time_str_pattern, cleaned)
  if matches:
    try:
      last_pair = matches[-1]
      start = to_seconds(last_pair[0])
      end = to_seconds(last_pair[1])
      return normalize_and_clamp_interval(
          (start, end), duration, allow_normalized=False
      )
    except Exception:
      pass

  # Match raw numeric seconds: e.g. [10.5, 39.8]
  sec_pattern = (
      r"\[?\s*(\d+(?:\.\d+)?)\s*(s)?\s*(?:,|to|-|–)\s*"
      r"(\d+(?:\.\d+)?)\s*(s)?\s*\]?"
  )
  sec_matches = re.findall(sec_pattern, cleaned)
  if sec_matches:
    try:
      last_sec = sec_matches[-1]
      start = float(last_sec[0])
      end = float(last_sec[2])
      has_unit = bool(last_sec[1] or last_sec[3])
      return normalize_and_clamp_interval(
          (start, end), duration, allow_normalized=not has_unit
      )
    except Exception:
      pass

  return None


def calculate_iou(pred: Tuple[float, float], gt: Tuple[float, float]) -> float:
  if not pred or not gt:
    return 0.0
  start = max(pred[0], gt[0])
  end = min(pred[1], gt[1])
  intersection = max(0.0, end - start)
  union = (pred[1] - pred[0]) + (gt[1] - gt[0]) - intersection
  return intersection / union if union > 0 else 0.0


def is_charades_source(dataset_source: str) -> bool:
  lowered = dataset_source.lower()
  if "charades" in lowered:
    return True
  if os.path.isdir(dataset_source):
    for rel in (
        "Charades_v1_test.csv",
        "Charades_v1_train.csv",
        os.path.join("Charades", "Charades_v1_test.csv"),
        os.path.join("Charades", "Charades_v1_train.csv"),
    ):
      if os.path.isfile(os.path.join(dataset_source, rel)):
        return True
  return False


def download_file_with_progress(url: str, dest_path: str) -> None:
  if os.path.isfile(dest_path):
    print(f"Already downloaded: {dest_path}")
    return

  os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
  tmp_path = f"{dest_path}.part"
  print(f"Downloading {url} -> {dest_path}")

  with urllib.request.urlopen(url) as resp, open(tmp_path, "wb") as out_f:
    total_bytes = int(resp.headers.get("Content-Length", "0") or 0)
    downloaded = 0
    last_report_mb = -1
    chunk_size = 1024 * 1024  # 1 MiB
    while True:
      chunk = resp.read(chunk_size)
      if not chunk:
        break
      out_f.write(chunk)
      downloaded += len(chunk)
      mb = downloaded // (1024 * 1024)
      if mb >= last_report_mb + 100 or (total_bytes and downloaded >= total_bytes):
        last_report_mb = mb
        if total_bytes > 0:
          pct = 100.0 * downloaded / total_bytes
          total_mb = total_bytes / (1024 * 1024)
          print(f"  {downloaded / (1024 * 1024):.1f} / {total_mb:.1f} MiB ({pct:.1f}%)")
        else:
          print(f"  {downloaded / (1024 * 1024):.1f} MiB downloaded")

  os.replace(tmp_path, dest_path)


def download_charades_local(
    target_dir: str, config: str = "480p"
) -> Tuple[str, str]:
  """Downloads official Charades annotations and videos (same URLs as HuggingFaceM4/charades)."""
  if config not in CHARADES_VIDEOS_URLS:
    raise ValueError(
        f"Unsupported Charades config '{config}'. Choose from:"
        f" {list(CHARADES_VIDEOS_URLS.keys())}"
    )

  os.makedirs(target_dir, exist_ok=True)

  ann_zip = os.path.join(target_dir, "Charades.zip")
  ann_dir = os.path.join(target_dir, "Charades")
  if not os.path.isfile(os.path.join(ann_dir, "Charades_v1_test.csv")):
    download_file_with_progress(CHARADES_ANNOTATIONS_URL, ann_zip)
    print(f"Extracting {ann_zip} -> {target_dir}")
    with zipfile.ZipFile(ann_zip, "r") as zf:
      zf.extractall(target_dir)

  video_zip_name = (
      "Charades_v1_480.zip" if config == "480p" else "Charades_v1.zip"
  )
  video_folder_name = "Charades_v1_480" if config == "480p" else "Charades_v1"
  video_zip = os.path.join(target_dir, video_zip_name)
  video_dir = os.path.join(target_dir, video_folder_name)

  if not os.path.isdir(video_dir):
    download_file_with_progress(CHARADES_VIDEOS_URLS[config], video_zip)
    print(f"Extracting {video_zip} -> {target_dir}")
    with zipfile.ZipFile(video_zip, "r") as zf:
      zf.extractall(target_dir)

  if not os.path.isdir(video_dir):
    alt_dir = os.path.join(target_dir, "Charades_v1")
    if os.path.isdir(alt_dir):
      video_dir = alt_dir

  return ann_dir, video_dir


def load_charades_classes_from_lines(lines: Iterator[str]) -> Dict[str, str]:
  mapping: Dict[str, str] = {}
  for line in lines:
    line = line.strip()
    if not line:
      continue
    parts = line.split(" ", 1)
    if len(parts) == 2:
      mapping[parts[0].strip()] = parts[1].strip()
  return mapping


def load_charades_classes(classes_path: Optional[str]) -> Dict[str, str]:
  if not classes_path or not os.path.isfile(classes_path):
    return {}
  with open(classes_path, "r", encoding="utf-8") as f:
    return load_charades_classes_from_lines(f)


def iter_charades_csv_rows(
    csv_stream: io.TextIOBase, class_map: Dict[str, str]
) -> Iterator[dict]:
  reader = csv.DictReader(csv_stream)
  for row in reader:
    video_id = (row.get("id") or row.get("video_id") or "").strip()
    if not video_id:
      continue

    raw_length = (row.get("length") or row.get("duration") or "").strip()
    try:
      duration = float(raw_length) if raw_length else 0.0
    except ValueError:
      duration = 0.0

    sentences: List[str] = []
    timestamps: List[List[float]] = []
    raw_actions = (row.get("actions") or "").strip()
    if raw_actions:
      for action_entry in raw_actions.split(";"):
        action_entry = action_entry.strip()
        if not action_entry:
          continue
        parts = action_entry.split()
        if len(parts) < 3:
          continue
        code = parts[0]
        try:
          start = float(parts[1])
          end = float(parts[2])
        except ValueError:
          continue
        sentences.append(class_map.get(code, code))
        timestamps.append([start, end])

    yield {
        "video_id": video_id,
        "video": f"{video_id}.mp4",
        "duration": duration,
        "sentences": sentences,
        "timestamps": timestamps,
    }


def parse_charades_csv(
    csv_path: str, classes_path: Optional[str] = None
) -> Iterator[dict]:
  resolved_classes = classes_path
  if not resolved_classes:
    for candidate in (
        os.path.join(os.path.dirname(csv_path), "Charades_v1_classes.txt"),
        os.path.join(
            os.path.dirname(os.path.dirname(csv_path)),
            "Charades_v1_classes.txt",
        ),
    ):
      if os.path.isfile(candidate):
        resolved_classes = candidate
        break

  class_map = load_charades_classes(resolved_classes)
  if not class_map:
    print(
        "Warning: Charades_v1_classes.txt not found; falling back to raw action"
        " class codes (e.g. c000). Pass --charades_classes_file to map to text."
    )

  with open(csv_path, "r", encoding="utf-8") as f:
    yield from iter_charades_csv_rows(f, class_map)


class HttpRangeFile:
  """Seekable read-only file backed by HTTP Range requests (for remote ZIP streaming)."""

  def __init__(self, url: str, buffer_size: int = 2 * 1024 * 1024):
    self.url = url
    self.buffer_size = buffer_size
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req) as resp:
      accept_ranges = (resp.headers.get("Accept-Ranges") or "").lower()
      content_length = resp.headers.get("Content-Length")
      if not content_length:
        raise RuntimeError(f"Server did not return Content-Length for {url}")
      if accept_ranges != "bytes":
        raise RuntimeError(
            f"Server does not support HTTP Range requests for {url}"
        )
      self.size = int(content_length)
    self.pos = 0
    self._buf_start = 0
    self._buf = b""

  def seekable(self) -> bool:
    return True

  def readable(self) -> bool:
    return True

  def tell(self) -> int:
    return self.pos

  def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
    if whence == os.SEEK_SET:
      new_pos = offset
    elif whence == os.SEEK_CUR:
      new_pos = self.pos + offset
    elif whence == os.SEEK_END:
      new_pos = self.size + offset
    else:
      raise ValueError(f"Unsupported whence: {whence}")
    self.pos = max(0, min(new_pos, self.size))
    return self.pos

  def read(self, size: int = -1) -> bytes:
    if self.pos >= self.size:
      return b""
    if size is None or size < 0:
      size = self.size - self.pos
    else:
      size = min(size, self.size - self.pos)
    if size == 0:
      return b""

    buf_end = self._buf_start + len(self._buf)
    if self._buf_start <= self.pos and self.pos + size <= buf_end:
      rel = self.pos - self._buf_start
      self.pos += size
      return self._buf[rel : rel + size]

    fetch_size = max(size, self.buffer_size)
    end_byte = min(self.size - 1, self.pos + fetch_size - 1)
    req = urllib.request.Request(
        self.url, headers={"Range": f"bytes={self.pos}-{end_byte}"}
    )
    with urllib.request.urlopen(req) as resp:
      data = resp.read()
    self._buf_start = self.pos
    self._buf = data
    out = data[:size]
    self.pos += len(out)
    return out

  def close(self) -> None:
    self._buf = b""


def stream_charades_samples(
    split: str, config: str = "480p"
) -> Iterator[dict]:
  """Streams Charades annotations in memory and fetches videos on-demand via HTTP Range."""
  if config not in CHARADES_VIDEOS_URLS:
    raise ValueError(
        f"Unsupported Charades config '{config}'. Choose from:"
        f" {list(CHARADES_VIDEOS_URLS.keys())}"
    )

  if split in ("val", "val1", "validation"):
    print(
        f"Split '{split}' is not in Charades (only 'train' and 'test'); using"
        " 'test'."
    )
    split = "test"

  print(f"Streaming Charades annotations from {CHARADES_ANNOTATIONS_URL}...")
  with urllib.request.urlopen(CHARADES_ANNOTATIONS_URL) as resp:
    ann_bytes = resp.read()

  ann_zf = zipfile.ZipFile(io.BytesIO(ann_bytes))
  csv_member = None
  classes_member = None
  target_csv_name = f"Charades_v1_{split}.csv"
  for name in ann_zf.namelist():
    base = os.path.basename(name)
    if base == target_csv_name:
      csv_member = name
    elif base == "Charades_v1_classes.txt":
      classes_member = name

  if not csv_member:
    raise FileNotFoundError(
        f"{target_csv_name} not found inside {CHARADES_ANNOTATIONS_URL}"
    )

  class_map: Dict[str, str] = {}
  if classes_member:
    classes_text = ann_zf.read(classes_member).decode("utf-8")
    class_map = load_charades_classes_from_lines(classes_text.splitlines())

  csv_text = ann_zf.read(csv_member).decode("utf-8")
  ann_zf.close()

  video_url = CHARADES_VIDEOS_URLS[config]
  print(f"Indexing remote Charades video archive via HTTP Range: {video_url}...")
  range_file = HttpRangeFile(video_url)
  video_zf = zipfile.ZipFile(range_file)
  try:
    member_by_id: Dict[str, str] = {}
    for name in video_zf.namelist():
      if name.lower().endswith(".mp4"):
        stem = os.path.splitext(os.path.basename(name))[0]
        member_by_id[stem] = name

    for sample in iter_charades_csv_rows(io.StringIO(csv_text), class_map):
      vid = sample["video_id"]
      member = member_by_id.get(vid)
      if member:
        sample["_remote_zip_fetcher"] = (video_zf, member)
      yield sample
  finally:
    video_zf.close()
    range_file.close()


def parse_charades_sta_txt(txt_path: str) -> Iterator[dict]:
  grouped: "OrderedDict[str, dict]" = OrderedDict()
  with open(txt_path, "r", encoding="utf-8") as f:
    for line in f:
      line = line.strip()
      if not line or "##" not in line:
        continue
      meta_part, sentence = line.split("##", 1)
      parts = meta_part.strip().split()
      if len(parts) < 3:
        continue
      video_id = parts[0]
      try:
        start = float(parts[1])
        end = float(parts[2])
      except ValueError:
        continue
      entry = grouped.setdefault(
          video_id,
          {
              "video_id": video_id,
              "video": f"{video_id}.mp4",
              "duration": 0.0,
              "sentences": [],
              "timestamps": [],
          },
      )
      entry["sentences"].append(sentence.strip())
      entry["timestamps"].append([start, end])

  for item in grouped.values():
    yield item


def normalize_dataset_sample(
    row: dict, label_names: Optional[List[str]] = None
) -> dict:
  video_id = str(row.get("video_id") or row.get("id") or "")
  video_filename = row.get("video") or f"{video_id}.mp4"
  raw_duration = row.get("duration")
  if raw_duration is None:
    raw_duration = row.get("length", 0.0)
  try:
    duration = float(raw_duration) if raw_duration is not None else 0.0
  except (TypeError, ValueError):
    duration = 0.0

  sentences = row.get("sentences")
  timestamps = row.get("timestamps")

  if (not sentences or not timestamps) and "action_timings" in row:
    labels = row.get("labels") or []
    action_timings = row.get("action_timings") or []
    sentences = []
    timestamps = []
    for lbl, timing in zip(labels, action_timings):
      if not timing or len(timing) < 2:
        continue
      if isinstance(lbl, int) and label_names and 0 <= lbl < len(label_names):
        query_text = label_names[lbl]
      else:
        query_text = str(lbl)
      sentences.append(query_text)
      timestamps.append([float(timing[0]), float(timing[1])])
  elif not sentences and "caption" in row:
    sentences = [row["caption"]]
    timestamps = [[0.0, duration]]

  return {
      "video_id": video_id,
      "video": video_filename,
      "duration": duration,
      "sentences": list(sentences or []),
      "timestamps": list(timestamps or []),
  }


def find_video_file(
    video_dir: Optional[str], video_id: str, video_filename: str
) -> Optional[str]:
  base_id = video_id[2:] if video_id.startswith("v_") else video_id
  basename = os.path.basename(video_filename) if video_filename else f"{video_id}.mp4"

  candidates: List[str] = []
  if video_dir:
    search_dirs = [
        video_dir,
        os.path.join(video_dir, "Charades_v1_480"),
        os.path.join(video_dir, "Charades_v1"),
    ]
    for d in search_dirs:
      candidates.extend([
          os.path.join(d, basename),
          os.path.join(d, f"{video_id}.mp4"),
          os.path.join(d, f"{video_id}.mkv"),
          os.path.join(d, f"{video_id}.webm"),
          os.path.join(d, f"v_{base_id}.mp4"),
          os.path.join(d, f"{base_id}.mp4"),
      ])

  if video_filename:
    candidates.append(video_filename)
    # Work around HuggingFaceM4/charades charades.py hardcoding "Charades_v1"
    # even when the "480p" archive extracts into "Charades_v1_480".
    if "/Charades_v1/" in video_filename:
      candidates.append(
          video_filename.replace("/Charades_v1/", "/Charades_v1_480/")
      )
    elif "/Charades_v1_480/" in video_filename:
      candidates.append(
          video_filename.replace("/Charades_v1_480/", "/Charades_v1/")
      )

  for c in candidates:
    if c and os.path.isfile(c):
      return c
  return None


def get_video_duration(
    video_path: str, video_metadatas: Optional[list] = None
) -> float:
  if video_metadatas:
    meta = video_metadatas[0]
    if isinstance(meta, dict):
      total_frames = meta.get("total_num_frames")
      fps = meta.get("fps")
    else:
      total_frames = getattr(meta, "total_num_frames", None)
      fps = getattr(meta, "fps", None)
    if total_frames and fps and float(fps) > 0:
      return float(total_frames) / float(fps)

  try:
    import decord  # pylint: disable=g-import-not-at-top

    vr = decord.VideoReader(video_path)
    fps = float(vr.get_avg_fps())
    if fps > 0:
      return len(vr) / fps
  except Exception:
    pass

  try:
    import av  # pylint: disable=g-import-not-at-top

    with av.open(video_path) as container:
      if container.duration is not None:
        return float(container.duration) / 1_000_000.0
      stream = container.streams.video[0]
      if stream.duration and stream.time_base:
        return float(stream.duration * stream.time_base)
  except Exception:
    pass

  try:
    import cv2  # pylint: disable=g-import-not-at-top

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if fps and fps > 0 and frame_count and frame_count > 0:
      return float(frame_count) / float(fps)
  except Exception:
    pass

  return 0.0


def resolve_local_charades_csv(dataset_dir: str, split: str) -> Optional[str]:
  split_candidates = [split]
  if split in ("val", "val1", "validation"):
    split_candidates.append("test")
  for s in split_candidates:
    for rel in (
        f"Charades_v1_{s}.csv",
        os.path.join("Charades", f"Charades_v1_{s}.csv"),
    ):
      candidate = os.path.join(dataset_dir, rel)
      if os.path.isfile(candidate):
        if s != split:
          print(
              f"Split '{split}' not found in {dataset_dir}; using '{s}' split:"
              f" {candidate}"
          )
        return candidate
  return None


def load_dataset_samples(
    dataset_source: str,
    split: str,
    dataset_config: Optional[str] = None,
    streaming: Optional[bool] = None,
    charades_classes_file: Optional[str] = None,
) -> Iterator[dict]:
  if os.path.isdir(dataset_source):
    csv_path = resolve_local_charades_csv(dataset_source, split)
    if csv_path:
      print(f"Loading local Charades annotations: {csv_path}")
      yield from parse_charades_csv(csv_path, charades_classes_file)
      return
    raise FileNotFoundError(
        f"No Charades_v1_{split}.csv found inside directory: {dataset_source}"
    )

  if os.path.isfile(dataset_source):
    lower = dataset_source.lower()
    if lower.endswith(".csv"):
      print(f"Loading local Charades CSV: {dataset_source}")
      yield from parse_charades_csv(dataset_source, charades_classes_file)
      return
    if lower.endswith(".txt"):
      print(f"Loading local Charades-STA TXT: {dataset_source}")
      yield from parse_charades_sta_txt(dataset_source)
      return
    if lower.endswith(".jsonl"):
      with open(dataset_source, "r", encoding="utf-8") as f:
        for line in f:
          line = line.strip()
          if line:
            yield normalize_dataset_sample(json.loads(line))
      return

    with open(dataset_source, "r", encoding="utf-8") as f:
      data = json.load(f)
    if isinstance(data, dict):
      for vid_key, val in data.items():
        val = dict(val)
        val["video_id"] = vid_key
        val["video"] = f"{vid_key}.mp4"
        yield normalize_dataset_sample(val)
    elif isinstance(data, list):
      for row in data:
        yield normalize_dataset_sample(row)
    return

  charades_repo = is_charades_source(dataset_source)
  use_streaming = True if streaming is None else streaming
  config_name = dataset_config
  if charades_repo and config_name is None:
    config_name = "480p"

  if charades_repo and split in ("val", "val1", "validation"):
    print(
        f"Split '{split}' is not in HuggingFaceM4/charades (only 'train' and"
        " 'test'); using 'test'."
    )
    split = "test"

  if charades_repo and use_streaming:
    yield from stream_charades_samples(split=split, config=config_name)
    return

  load_kwargs = {
      "split": split,
      "streaming": use_streaming,
  }
  if config_name:
    load_kwargs["name"] = config_name

  print(
      f"Loading Hugging Face dataset: {dataset_source} (config={config_name},"
      f" split={split}, streaming={use_streaming})..."
  )
  try:
    if charades_repo:
      try:
        ds = load_dataset(
            dataset_source, trust_remote_code=True, **load_kwargs
        )
      except TypeError:
        ds = load_dataset(dataset_source, **load_kwargs)
    else:
      ds = load_dataset(dataset_source, **load_kwargs)
  except RuntimeError as e:
    if "Dataset scripts are no longer supported" in str(e) and charades_repo:
      raise RuntimeError(
          "Your installed `datasets` version (>=4.0) no longer supports"
          " legacy Python dataset scripts like `HuggingFaceM4/charades`.\n"
          "Either:\n"
          "  1. Use `--streaming` (default) to stream videos on demand via"
          " HTTP Range requests without downloading the full archive, OR\n"
          "  2. Re-run with `--download_charades --charades_dir"
          " /workspace/Charades` to download the full Charades archive"
          " locally."
      ) from e
    raise

  label_names = None
  features = getattr(ds, "features", None)
  if features and "labels" in features:
    label_feat = getattr(features["labels"], "feature", None)
    label_names = getattr(label_feat, "names", None)

  for row in ds:
    yield normalize_dataset_sample(row, label_names=label_names)


def main():
  parser = argparse.ArgumentParser(
      description="Run Qwen3.5-9B Temporal Grounding (ActivityNet & Charades)"
  )
  parser.add_argument("--model_id", type=str, default="Qwen/Qwen3.5-9B")
  parser.add_argument(
      "--video_dir",
      type=str,
      default=None,
      help=(
          "Path to unzipped video directory. Optional when using"
          " HuggingFaceM4/charades (HF-cached videos) or --download_charades."
      ),
  )
  parser.add_argument(
      "--dataset_source",
      type=str,
      default="friedrichor/ActivityNet_Captions",
      help=(
          "Hugging Face repo name (e.g. friedrichor/ActivityNet_Captions or"
          " HuggingFaceM4/charades) or local json/csv/txt file or Charades dir"
      ),
  )
  parser.add_argument(
      "--dataset_config",
      type=str,
      default=None,
      help=(
          "Optional Hugging Face dataset config name (for"
          " HuggingFaceM4/charades: '480p' or 'default'; defaults to '480p')"
      ),
  )
  parser.add_argument(
      "--split",
      type=str,
      default=None,
      help="Dataset split (defaults to 'test' for Charades, 'val1' otherwise)",
  )
  parser.add_argument(
      "--streaming",
      action=argparse.BooleanOptionalAction,
      default=None,
      help=(
          "Use streaming mode (defaults to True; for HuggingFaceM4/charades,"
          " streams only requested videos on demand via HTTP Range requests)"
      ),
  )
  parser.add_argument(
      "--charades_classes_file",
      type=str,
      default=None,
      help="Optional path to Charades_v1_classes.txt for local Charades CSVs",
  )
  parser.add_argument(
      "--download_charades",
      action="store_true",
      help=(
          "Download official Charades annotations & videos locally into"
          " --charades_dir (same source archives as HuggingFaceM4/charades)"
      ),
  )
  parser.add_argument(
      "--download_only",
      action="store_true",
      help="Exit after downloading Charades locally without running inference",
  )
  parser.add_argument(
      "--charades_dir",
      type=str,
      default="/workspace/Charades",
      help="Target directory for --download_charades",
  )
  parser.add_argument("--max_samples", type=int, default=20)
  parser.add_argument("--nframes", type=int, default=64)
  parser.add_argument("--max_pixels", type=int, default=360 * 420)
  parser.add_argument(
      "--output_file", type=str, default="/workspace/val1_grounding_results.jsonl"
  )
  args = parser.parse_args()

  dataset_source = args.dataset_source
  video_dir = args.video_dir
  dataset_config = args.dataset_config

  if args.download_charades or args.download_only:
    charades_cfg = dataset_config or "480p"
    ann_dir, downloaded_video_dir = download_charades_local(
        args.charades_dir, config=charades_cfg
    )
    print(f"Charades ready locally:\n  Annotations: {ann_dir}\n  Videos: {downloaded_video_dir}")
    if args.download_only:
      return
    dataset_source = ann_dir
    if video_dir is None:
      video_dir = downloaded_video_dir

  charades_mode = is_charades_source(dataset_source)
  split = args.split
  if split is None:
    split = "test" if charades_mode else "val1"

  if video_dir is None:
    if os.path.isdir(dataset_source):
      for candidate in (
          os.path.join(dataset_source, "Charades_v1_480"),
          os.path.join(dataset_source, "Charades_v1"),
          os.path.join(os.path.dirname(os.path.abspath(dataset_source)), "Charades_v1_480"),
          os.path.join(os.path.dirname(os.path.abspath(dataset_source)), "Charades_v1"),
      ):
        if os.path.isdir(candidate):
          video_dir = candidate
          break
    elif os.path.isfile(dataset_source) and charades_mode:
      parent = os.path.dirname(os.path.abspath(dataset_source))
      grandparent = os.path.dirname(parent)
      for candidate in (
          os.path.join(parent, "Charades_v1_480"),
          os.path.join(parent, "Charades_v1"),
          os.path.join(grandparent, "Charades_v1_480"),
          os.path.join(grandparent, "Charades_v1"),
      ):
        if os.path.isdir(candidate):
          video_dir = candidate
          break
    elif not charades_mode:
      video_dir = DEFAULT_ACTIVITYNET_VIDEO_DIR

  if video_dir is not None and not os.path.isdir(video_dir):
    raise FileNotFoundError(f"Video directory does not exist: {video_dir}")

  print(f"Loading Model & Processor: {args.model_id}...")
  attn_impl = (
      "flash_attention_2"
      if torch.cuda.get_device_capability()[0] >= 8
      else "sdpa"
  )

  processor = AutoProcessor.from_pretrained(args.model_id)
  model = AutoModelForImageTextToText.from_pretrained(
      args.model_id,
      torch_dtype=torch.bfloat16,
      attn_implementation=attn_impl,
      device_map="auto",
  )
  model.eval()

  samples = load_dataset_samples(
      dataset_source=dataset_source,
      split=split,
      dataset_config=dataset_config,
      streaming=args.streaming,
      charades_classes_file=args.charades_classes_file,
  )

  processed_videos = 0
  total_queries = 0
  total_iou = 0.0

  out_dir = os.path.dirname(os.path.abspath(args.output_file))
  if out_dir:
    os.makedirs(out_dir, exist_ok=True)

  with open(args.output_file, "w", encoding="utf-8") as out_f:
    for sample in samples:
      if processed_videos >= args.max_samples:
        break

      video_id = sample.get("video_id", "")
      video_filename = sample.get("video", f"{video_id}.mp4")
      duration = float(sample.get("duration", 0.0))

      sentences = sample.get("sentences", [])
      timestamps = sample.get("timestamps", [])
      if not sentences or not timestamps:
        continue

      video_path = find_video_file(video_dir, video_id, video_filename)
      tmp_video_path: Optional[str] = None
      if not video_path and sample.get("_remote_zip_fetcher"):
        remote_zf, remote_member = sample["_remote_zip_fetcher"]
        video_bytes = remote_zf.read(remote_member)
        with tempfile.NamedTemporaryFile(
            prefix=f"charades_{video_id}_", suffix=".mp4", delete=False
        ) as tmp_f:
          tmp_f.write(video_bytes)
          tmp_video_path = tmp_f.name
        video_path = tmp_video_path

      if not video_path:
        print(
            f"Skipping {video_id}: File not found (video_dir={video_dir},"
            f" video={video_filename})"
        )
        continue

      try:
        video_content = {
            "type": "video",
            "video": video_path,
            "nframes": args.nframes,
            "max_pixels": args.max_pixels,
        }
        video_only_messages = [{"role": "user", "content": [video_content]}]

        try:
          image_inputs, video_inputs, video_kwargs = process_vision_info(
              video_only_messages,
              return_video_kwargs=True,
              return_video_metadata=True,
              image_patch_size=16,
          )
          if video_inputs and isinstance(video_inputs[0], tuple):
            video_inputs, video_metadatas = zip(*video_inputs)
            video_inputs = list(video_inputs)
            video_metadatas = list(video_metadatas)
          else:
            video_metadatas = None
        except TypeError:
          image_inputs, video_inputs, video_kwargs = process_vision_info(
              video_only_messages, return_video_kwargs=True
          )
          video_metadatas = None

        if duration <= 0.0:
          duration = get_video_duration(video_path, video_metadatas)

        dur_m = int(duration // 60)
        dur_s = int(duration % 60)
        dur_str = f"{dur_m:02d}:{dur_s:02d}"

        print(
            f"\n[{processed_videos + 1}/{args.max_samples}] Video: {video_id} |"
            f" Duration: {dur_str} ({duration:.1f}s) | Events: {len(sentences)}"
        )

        for caption_query, gt_timestamp in zip(sentences, timestamps):
          prompt = (
              f"Task: Video Temporal Grounding\n"
              f"Video Duration: {dur_str} ({duration:.1f} seconds)\n"
              f'Query: "{caption_query}"\n'
              f"Find the start and end timestamps where this event occurs in the"
              f" video.\n"
              f"Output the answer strictly in the format: [MM:SS - MM:SS]"
          )

          messages = [{
              "role": "user",
              "content": [
                  video_content,
                  {"type": "text", "text": prompt},
              ],
          }]

          prompt_text = processor.apply_chat_template(
              messages,
              tokenize=False,
              add_generation_prompt=True,
              enable_thinking=False,
          )

          proc_kwargs = dict(video_kwargs) if video_kwargs else {}
          if "fps" in proc_kwargs and isinstance(proc_kwargs["fps"], list):
            proc_kwargs["fps"] = (
                proc_kwargs["fps"][0] if len(proc_kwargs["fps"]) > 0 else 1.0
            )

          proc_call = {
              "text": [prompt_text],
              "images": image_inputs,
              "videos": list(video_inputs) if video_inputs is not None else None,
              "return_tensors": "pt",
              "do_resize": False,
          }
          if video_metadatas is not None:
            proc_call["video_metadata"] = [
                dict(m) if isinstance(m, dict) else m for m in video_metadatas
            ]
          proc_call.update(proc_kwargs)

          inputs = processor(**proc_call).to(model.device)

          with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
            )

          trimmed_ids = [
              out[len(inp) :] for inp, out in zip(inputs.input_ids, generated_ids)
          ]
          response = processor.batch_decode(
              trimmed_ids, skip_special_tokens=True
          )[0]

          pred_interval = parse_time_interval(response, duration)
          iou = calculate_iou(pred_interval, tuple(gt_timestamp))

          total_iou += iou
          total_queries += 1

          record = {
              "video_id": video_id,
              "duration": duration,
              "query": caption_query,
              "gt": gt_timestamp,
              "pred": pred_interval,
              "iou": round(iou, 4),
              "raw_output": response.strip(),
          }

          print(f'  Query: "{caption_query}"')
          print(f"  Raw Output: {response.strip()}")
          print(f"  GT: {gt_timestamp} | Pred: {pred_interval} | IoU: {iou:.3f}")

          out_f.write(json.dumps(record) + "\n")
          out_f.flush()

        processed_videos += 1
      finally:
        if tmp_video_path and os.path.exists(tmp_video_path):
          os.unlink(tmp_video_path)

  if total_queries > 0:
    print("\n" + "=" * 55)
    print(f"Processed Videos : {processed_videos}")
    print(f"Total Queries    : {total_queries}")
    print(f"Mean IoU (mIoU)  : {total_iou / total_queries:.4f}")
    print(f"Outputs saved to : {args.output_file}")
    print("=" * 55)


if __name__ == "__main__":
  main()
