"""Generate SAM 3 teacher masks in image mode and/or video mode for MOSE-style videos.

Resumable: a (mode, video) pair whose output file exists is skipped, and files are written atomically.
Shard across a SLURM array with --num-shards/--shard-index (or SLURM_ARRAY_TASK_ID / SLURM_ARRAY_TASK_COUNT).

Examples
  # smoke test of the pipeline with no model (CPU):
  python teacher/generate.py --data-root data/mose --out-dir outputs/teacher --teacher fake --max-videos 2
  # real run on 2 videos:
  python teacher/generate.py --data-root data/mose --out-dir outputs/teacher --checkpoint /path/sam3.pt \
      --prompts prompts.json --max-videos 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageFile

import io_utils as io

ImageFile.LOAD_TRUNCATED_IMAGES = True  # a few MOSE JPEGs are cut short


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True, help="folder containing JPEGImages/ and Annotations/")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--modes", nargs="+", default=["image", "video"], choices=["image", "video"])
    p.add_argument("--splits", nargs="+", default=None, choices=["train", "validation", "eval"],
                   help="with <data-root>/manifest.json: only these splits (default: all)")
    p.add_argument("--all-frames", action="store_true",
                   help="store/score every frame instead of only the manifest's selected frames")
    p.add_argument("--split-file", default=None, help="txt (one video per line) or json list of videos")
    p.add_argument("--prompts", default=None, help="json {video: text or [texts]}")
    p.add_argument("--default-prompt", default="object", help="used for videos missing from --prompts")
    p.add_argument("--teacher", choices=["sam3", "fake"], default="sam3")
    p.add_argument("--checkpoint", default=None, help="local sam3.pt (otherwise the library downloads it)")
    p.add_argument("--score-thr", type=float, default=0.5)
    p.add_argument("--max-videos", type=int, default=None)
    p.add_argument("--num-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    p.add_argument("--shard-index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--benchmark-only", action="store_true",
                   help="benchmark one mode on full eval clips, without saving masks")
    return p.parse_args()


def stack(mode: str, names: List[str], hw, rows: List[dict], prompts: List[str]) -> io.VideoPredictions:
    """rows: dicts with frame_idx, prompt_idx + Det fields."""
    if not rows:
        return io.VideoPredictions(mode, names, hw, np.zeros(0, int), np.zeros(0, int), np.zeros(0, int),
                                   np.zeros(0), np.zeros((0, 4)), np.zeros((0, 1, 1), bool), "binary", prompts)
    kinds = Counter(r["kind"] for r in rows)
    shapes = Counter(tuple(r["mask"].shape) for r in rows)
    if len(kinds) > 1 or len(shapes) > 1:
        raise ValueError(f"mixed mask kinds/shapes in one video: {dict(kinds)} {dict(shapes)}")
    kind = next(iter(kinds))
    data = np.stack([r["mask"] for r in rows])
    data = data.astype(bool) if kind == "binary" else data.astype(np.float16)
    return io.VideoPredictions(
        mode=mode, frame_names=names, frame_hw=hw,
        frame_idx=np.array([r["frame_idx"] for r in rows]),
        inst_id=np.array([r["inst_id"] for r in rows]),
        prompt_idx=np.array([r["prompt_idx"] for r in rows]),
        score=np.array([r["score"] for r in rows]),
        box_xyxy=np.array([r["box"] for r in rows], dtype=np.float32),
        mask_data=data, mask_kind=kind, prompts=prompts,
    )


def run_video(teacher, args, video: str, mode: str, prompts: List[str], selected=None) -> io.VideoPredictions:
    """`selected`: frame names to keep. Video mode still propagates over the whole clip (temporal context is
    the point); image mode only processes the selected frames. Output frame_idx indexes the full frame list."""
    names = io.frame_names(args.data_root, video)
    keep = {f for f, n in enumerate(names) if selected is None or n in selected}
    first = Image.open(io.frame_path(args.data_root, video, names[0]))
    hw = (first.size[1], first.size[0])
    rows: List[dict] = []
    if mode == "image":
        for f, n in enumerate(names):
            if f not in keep:
                continue
            fp = io.frame_path(args.data_root, video, n)
            for pi, pr in enumerate(prompts):
                for d in teacher.predict_image(video, n, fp, pr):
                    rows.append(dict(d, frame_idx=f, prompt_idx=pi))
    else:
        frame_dir = os.path.join(args.data_root, "JPEGImages", video)
        for pi, pr in enumerate(prompts):
            per_frame: Dict[int, List[dict]] = teacher.predict_video(video, frame_dir, names, pr, hw)
            if not keep <= per_frame.keys():
                raise ValueError(f"Missing video prediction frames: {video}/{pr}")
            for f, dets in per_frame.items():
                if f not in keep:
                    continue
                for d in dets:
                    rows.append(dict(d, frame_idx=f, prompt_idx=pi))
    return stack(mode, names, hw, rows, prompts)


def benchmark_teacher(teacher, args, videos, prompts):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from temporal_distillation.benchmark import measure, summarize_benchmark
    import torch

    mode = args.modes[0]
    device = "cuda:0" if args.teacher == "sam3" else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Real teacher benchmark requires CUDA")
    rows = []
    try:
        for i, video in enumerate(videos):
            def run():
                run_video(teacher, args, video, mode, prompts[video], selected=None)
            if i == 0:
                run()  # loads the lazy model and warms up the entire pipeline
            rows.append(dict(video=video, frames=len(io.frame_names(args.data_root, video)),
                             prompts=len(prompts[video]), **measure(run, device)))
    finally:
        if hasattr(teacher, "close"):
            teacher.close()
    report = dict(model=f"teacher_{mode}", teacher=args.teacher,
                  gpu=torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
                  precision="adapter defaults (image bf16 autocast; video SAM 3 defaults)" if args.teacher == "sam3" else "fake",
                  videos=rows, **summarize_benchmark(rows))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"teacher_{mode}_benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    args = parse_args()
    manifest = io.Manifest(args.data_root)
    if args.benchmark_only:
        if (not manifest.ok or args.splits not in (None, ["eval"]) or args.split_file
                or len(args.modes) != 1 or args.num_shards != 1 or args.shard_index != 0
                or (args.max_videos is not None and args.max_videos < 1)):
            raise ValueError("Benchmark requires one mode, unsharded manifest eval clips")
        args.splits = ["eval"]
    if manifest.ok and not args.split_file:
        videos = manifest.video_ids(args.splits)
    else:
        videos = io.list_videos(args.data_root, args.split_file)
    if args.max_videos:
        videos = videos[: args.max_videos]
    videos = videos[args.shard_index :: args.num_shards]
    prompts = io.load_prompts(args.prompts, videos, args.default_prompt)

    if args.teacher == "fake":
        from sam3_adapter import FakeTeacher
        teacher = FakeTeacher(args.data_root)
    else:
        from sam3_adapter import Sam3Teacher
        teacher = Sam3Teacher(args.checkpoint, args.score_thr)

    if args.benchmark_only:
        return benchmark_teacher(teacher, args, videos, prompts)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "prompts_used.json"), "a") as f:
        f.write(json.dumps(prompts) + "\n")

    gpu = "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    failures = []
    for video in videos:
        for mode in args.modes:
            path = io.pred_path(args.out_dir, mode, video)
            if os.path.exists(path) and not args.overwrite:
                print(f"skip {mode}/{video}")
                continue
            t0 = time.time()
            selected = set(manifest.selected(video)) if manifest.ok and not args.all_frames else None
            try:
                preds = run_video(teacher, args, video, mode, prompts[video], selected)
                preds.save(path)
            except Exception as e:  # one bad video must not kill the rest of the shard
                traceback.print_exc()
                failures.append((video, mode))
                with open(os.path.join(args.out_dir, "failures.jsonl"), "a") as f:
                    f.write(json.dumps(dict(video=video, mode=mode, error=f"{type(e).__name__}: {str(e)[:300]}")) + "\n")
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                continue
            dt = time.time() - t0
            rec = dict(video=video, mode=mode, frames=len(preds.frame_names), detections=int(len(preds.score)),
                       seconds=round(dt, 2), gpu=gpu, mask_kind=preds.mask_kind,
                       mask_shape=list(preds.mask_data.shape[1:]))
            with open(os.path.join(args.out_dir, "timing.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(rec, flush=True)

    if hasattr(teacher, "close"):
        teacher.close()
    if failures:
        print(f"FAILED {len(failures)} (video, mode) pairs (see failures.jsonl): {failures}", flush=True)
        sys.exit(1)  # nonzero so SLURM marks the task FAILED; rerun the same command to retry only these


if __name__ == "__main__":
    main()
