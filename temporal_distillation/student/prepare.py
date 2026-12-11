"""Prepare complete SAIL-VOS soft supervision from existing teacher predictions."""
import argparse
import json
import multiprocessing
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import yaml

from .dataset import BINS, _manifest, fixed_population, load_soft_predictions
from ..metrics import paired_video_bootstrap
from ..teacher import io_utils as io
from ..teacher.matching import evaluate_video


def prepare_video(data_root, teacher_root, video, gid, levels):
    names = io.frame_names(data_root, video)
    indices = {name: i for i, name in enumerate(names)}
    frames = sorted(levels)
    by_frame = {}
    for mode in ("image", "video"):
        pred = load_soft_predictions(teacher_root, mode, video)
        if pred.frame_names != names:
            raise ValueError(f"Frame names differ: {mode}/{video}")
        if len(pred.prompts) != 1:
            raise ValueError(f"Expected one fixed prompt: {mode}/{video}")
        if mode == "image":
            prompts = pred.prompts
        elif pred.prompts != prompts:
            raise ValueError(f"Teacher prompts differ for {video}")
        for frame in frames:
            i = indices[frame]
            gt = io.gt_masks(io.read_gt_ids(data_root, video, frame), gid)
            if gid not in gt or gt[gid].shape != pred.frame_hw:
                raise ValueError(f"Invalid target or dimensions: {video}/{frame}")
            rows = np.flatnonzero(pred.frame_idx == i)
            for row in rows:
                mask = pred.mask_data[row]
                if not np.isfinite(mask).all() or (pred.mask_kind == "prob" and
                                                  (mask.min() < 0 or mask.max() > 1)):
                    raise ValueError(f"Invalid soft mask: {mode}/{video}/{frame}, row {row}")
            masks = pred.binary_masks(rows)
            match, = evaluate_video({i: gt}, {i: (rows, masks)})
            if mode == "image":
                by_frame[frame] = dict(video=video, frame=frame, frame_idx=i, split="train",
                                       gt_id=gid, bin=levels[frame],
                                       gt_box_xyxy=io.mask_to_box(gt[gid]))
            by_frame[frame][f"det_{mode}"] = match["best_det"]
            by_frame[frame][f"iou_{mode}"] = match["best_iou"]
        del pred
    return list(by_frame.values())


def prepare(data_root, teacher_root, output, workers=1):
    if workers < 1:
        raise ValueError("workers must be positive")
    manifest = _manifest(data_root)
    expected = fixed_population(manifest, "train")
    jobs = []
    for video in manifest.video_ids(["train"]):
        gid = manifest.target_id(video)
        levels = {frame: expected[video, frame, gid] for frame in manifest.selected(video)}
        jobs.append((data_root, teacher_root, video, gid, levels))

    if workers == 1:
        results = [prepare_video(*job) for job in jobs]
    else:
        context = multiprocessing.get_context("spawn")
        with context.Pool(min(workers, len(jobs)), initializer=cv2.setNumThreads, initargs=(1,)) as pool:
            results = pool.starmap(prepare_video, jobs, chunksize=1)
    records = [record for video_records in results for record in video_records]

    keys = {(r["video"], r["frame"], r["gt_id"]): r["bin"] for r in records}
    if keys != expected or len(records) != len(expected):
        raise ValueError("Prepared records differ from the fixed training selection")
    diagnostics = supervision_diagnostics(records)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_output(output.with_name("train_target_diagnostics.json"), json.dumps(diagnostics, indent=2) + "\n")
    write_output(output, "".join(json.dumps(r, allow_nan=False) + "\n" for r in records))
    return diagnostics


def write_output(path, text):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    Path(tmp.name).replace(path)


def supervision_diagnostics(records):
    differences = [
        dict(video=r["video"], bin=r["bin"], best_iou=r["iou_video"] - r["iou_image"],
             coverage=int(r["det_video"] >= 0) - int(r["det_image"] >= 0))
        for r in records
    ]
    bootstrap = dict(unit="training_video", replicates=10000, seed=0)
    intervals = paired_video_bootstrap(differences, ("best_iou", "coverage"),
                                       n_boot=bootstrap["replicates"], seed=bootstrap["seed"])
    diagnostics = {"bootstrap": bootstrap}
    for group in ("overall", *BINS):
        rows = records if group == "overall" else [r for r in records if r["bin"] == group]
        n = len(rows)
        stats = {"count": n, "video_minus_image": intervals[group]}
        for mode in ("image", "video"):
            hits = sum(r[f"det_{mode}"] >= 0 for r in rows)
            stats[mode] = dict(hits=hits, coverage=hits / n if n else None, zeros=n - hits,
                               zero_rate=(n - hits) / n if n else None,
                               mean_iou=sum(r[f"iou_{mode}"] for r in rows) / n if n else None)
        stats["delta_iou"] = stats["video"]["mean_iou"] - stats["image"]["mean_iou"] if n else None
        both = sum(r["det_image"] >= 0 and r["det_video"] >= 0 for r in rows)
        image_only = stats["image"]["hits"] - both
        video_only = stats["video"]["hits"] - both
        stats["joint"] = dict(both=both, image_only=image_only, video_only=video_only,
                              neither=n - both - image_only - video_only)
        diagnostics[group] = stats

    return diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/student_sailvos.yaml")
    parser.add_argument("--workers", type=int, default=1, help="number of videos to process concurrently")
    args = parser.parse_args()
    paths = yaml.safe_load(Path(args.config).read_text())["paths"]
    manifest = _manifest(paths["data_root"])
    split_bins = {"train": (667, 666, 667), "validation": (167, 166, 167), "eval": (292, 291, 292)}
    for split, counts in split_bins.items():
        population = fixed_population(manifest, split)
        if Counter(population.values()) != dict(zip(BINS, counts)):
            raise ValueError(f"Unexpected {split} occlusion counts")
        if any(len(manifest.selected(v)) != 25 for v in manifest.video_ids([split])):
            raise ValueError(f"Expected 25 selected frames per {split} video")
    stats = prepare(paths["data_root"], paths["teacher_root"], paths["pairs"], workers=args.workers)
    print(paths["pairs"], json.dumps(stats["overall"], indent=2))


if __name__ == "__main__":
    main()
