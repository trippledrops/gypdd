import argparse
import json
import os
import re
from typing import Iterator, Optional, Tuple

import torch
from datasets import load_dataset
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForImageTextToText, AutoProcessor


def normalize_and_clamp_interval(
    pred: Optional[Tuple[float, float]], duration: float
) -> Optional[Tuple[float, float]]:
  if not pred:
    return None
  start, end = pred

  if duration > 5.0 and start <= 1.0 and end <= 1.0:
    start = round(start * duration, 2)
    end = round(end * duration, 2)

  start = max(0.0, min(start, duration))
  end = max(start, min(end, duration))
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

  # Match MM:SS format: e.g. [00:00 - 00:18], [00:38 - 00:48]
  time_str_pattern = (
      r"(\d{1,2}:\d{2}(?:\.\d+)?)\s*(?:,|to|-)\s*(\d{1,2}:\d{2}(?:\.\d+)?)"
  )
  matches = re.findall(time_str_pattern, cleaned)
  if matches:
    try:
      last_pair = matches[-1]
      start = to_seconds(last_pair[0])
      end = to_seconds(last_pair[1])
      return normalize_and_clamp_interval((start, end), duration)
    except Exception:
      pass

  # Match raw numeric seconds: e.g. [10.5, 39.8]
  sec_pattern = (
      r"\[?\s*(\d+(?:\.\d+)?)\s*s?\s*(?:,|to|-)\s*(\d+(?:\.\d+)?)\s*s?\s*\]?"
  )
  sec_matches = re.findall(sec_pattern, cleaned)
  if sec_matches:
    try:
      last_sec = sec_matches[-1]
      start = float(last_sec[0])
      end = float(last_sec[1])
      return normalize_and_clamp_interval((start, end), duration)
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


def find_video_file(
    video_dir: str, video_id: str, video_filename: str
) -> Optional[str]:
  base_id = video_id[2:] if video_id.startswith("v_") else video_id
  candidates = [
      os.path.join(video_dir, video_filename),
      os.path.join(video_dir, f"{video_id}.mp4"),
      os.path.join(video_dir, f"{video_id}.mkv"),
      os.path.join(video_dir, f"{video_id}.webm"),
      os.path.join(video_dir, f"v_{base_id}.mp4"),
      os.path.join(video_dir, f"{base_id}.mp4"),
  ]
  for c in candidates:
    if os.path.isfile(c):
      return c
  return None


def load_dataset_samples(dataset_source: str, split: str) -> Iterator[dict]:
  if os.path.isfile(dataset_source):
    with open(dataset_source, "r", encoding="utf-8") as f:
      data = json.load(f)
    if isinstance(data, dict):
      for vid_key, val in data.items():
        val["video_id"] = vid_key
        val["video"] = f"{vid_key}.mp4"
        yield val
    elif isinstance(data, list):
      for row in data:
        yield row
  else:
    ds = load_dataset(dataset_source, split=split, streaming=True)
    for row in ds:
      yield row


def main():
  parser = argparse.ArgumentParser(
      description="Run Qwen3.5-9B Temporal Grounding on RunPod"
  )
  parser.add_argument("--model_id", type=str, default="Qwen/Qwen3.5-9B")
  parser.add_argument(
      "--video_dir",
      type=str,
      default="/workspace/ActivityNet_Captions/ActivityNet_Videos",
      help="Path to unzipped video directory",
  )
  parser.add_argument(
      "--dataset_source",
      type=str,
      default="friedrichor/ActivityNet_Captions",
      help="Hugging Face repo name or local json file",
  )
  parser.add_argument("--split", type=str, default="val1")
  parser.add_argument("--max_samples", type=int, default=20)
  parser.add_argument("--nframes", type=int, default=64)
  parser.add_argument("--max_pixels", type=int, default=360 * 420)
  parser.add_argument(
      "--output_file", type=str, default="/workspace/val1_grounding_results.jsonl"
  )
  args = parser.parse_args()

  if not os.path.isdir(args.video_dir):
    raise FileNotFoundError(f"Video directory does not exist: {args.video_dir}")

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

  samples = load_dataset_samples(args.dataset_source, args.split)

  processed_videos = 0
  total_queries = 0
  total_iou = 0.0

  with open(args.output_file, "w", encoding="utf-8") as out_f:
    for sample in samples:
      if processed_videos >= args.max_samples:
        break

      video_id = sample.get("video_id", "")
      video_filename = sample.get("video", f"{video_id}.mp4")
      duration = float(sample.get("duration", 0.0))

      video_path = find_video_file(args.video_dir, video_id, video_filename)
      if not video_path:
        print(f"Skipping {video_id}: File not found in {args.video_dir}")
        continue

      sentences = sample.get("sentences", [])
      timestamps = sample.get("timestamps", [])
      if not sentences and "caption" in sample:
        sentences = [sample["caption"]]
        timestamps = [[0.0, duration]]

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
                {
                    "type": "video",
                    "video": video_path,
                    "nframes": args.nframes,
                    "max_pixels": args.max_pixels,
                },
                {"type": "text", "text": prompt},
            ],
        }]

        prompt_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        try:
          image_inputs, video_inputs, video_kwargs = process_vision_info(
              messages,
              return_video_kwargs=True,
              return_video_metadata=True,
              image_patch_size=16,
          )
          if video_inputs is not None and isinstance(video_inputs[0], tuple):
            video_inputs, video_metadatas = zip(*video_inputs)
            video_inputs = list(video_inputs)
            video_metadatas = list(video_metadatas)
          else:
            video_metadatas = None
        except TypeError:
          image_inputs, video_inputs, video_kwargs = process_vision_info(
              messages, return_video_kwargs=True
          )
          video_metadatas = None

        proc_kwargs = dict(video_kwargs)
        if "fps" in proc_kwargs and isinstance(proc_kwargs["fps"], list):
          proc_kwargs["fps"] = (
              proc_kwargs["fps"][0] if len(proc_kwargs["fps"]) > 0 else 1.0
          )

        proc_call = {
            "text": [prompt_text],
            "images": image_inputs,
            "videos": video_inputs,
            "return_tensors": "pt",
            "do_resize": False,
        }
        if video_metadatas is not None:
          proc_call["video_metadata"] = video_metadatas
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

  if total_queries > 0:
    print("\n" + "=" * 55)
    print(f"Processed Videos : {processed_videos}")
    print(f"Total Queries    : {total_queries}")
    print(f"Mean IoU (mIoU)  : {total_iou / total_queries:.4f}")
    print(f"Outputs saved to : {args.output_file}")
    print("=" * 55)


if __name__ == "__main__":
  main()
