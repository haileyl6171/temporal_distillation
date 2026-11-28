"""Teacher quality vs. GT, per mode, per occlusion bin, plus the student training pairs.

Reads outputs written by generate.py (<out-dir>/{image,video}/<video>.npz) and the GT annotations.

Reports
  * coverage (fraction of GT (frame, object) pairs matched at IoU >= --match-thr) per mode and bin
  * mean IoU over matched pairs, and over all pairs (misses count as 0)
  * how often the two modes disagree (IoU between their masks < --diff-thr) on pairs both matched
Writes
  * <out-dir>/teacher_eval.json
  * <out-dir>/student_pairs.jsonl  (--write-pairs): (video, frame, gt_id, det_image, det_video, gt_box)
    for pairs matched in BOTH modes with IoU-to-GT >= --pair-iou in both. Train both students on exactly
    these pairs so the two arms see identical data.

With <data-root>/manifest.json, only the selected frames are scored and bins are the per-frame occlusion
levels (low/medium/high). Without a manifest everything is one bin ("all").
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

import io_utils as io
import matching as mt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--splits", nargs="+", default=None, choices=["train", "validation", "eval"],
                   help="restrict to videos of these manifest splits")
    p.add_argument("--match-thr", type=float, default=0.5)
    p.add_argument("--diff-thr", type=float, default=0.9)
    p.add_argument("--pair-iou", type=float, default=0.5)
    p.add_argument("--write-pairs", action="store_true")
    p.add_argument("--final-eval", action="store_true",
                   help="strict held-out mask evaluation; writes per-instance JSONL, not training pairs")
    p.add_argument("--max-videos", type=int, default=None)
    return p.parse_args()


def load_mode(out_dir, mode, video):
    p = io.pred_path(out_dir, mode, video)
    return io.VideoPredictions.load(p) if os.path.exists(p) else None


def per_frame_masks(preds: io.VideoPredictions):
    """{frame_idx: (det_row_indices, full-res bool masks)} (all detections; no score filter here)."""
    out = {}
    for f in np.unique(preds.frame_idx):
        idx = np.where(preds.frame_idx == f)[0]
        out[int(f)] = (idx, preds.binary_masks(idx))
    return out


def final_eval(a, manifest):
    # Keep legacy script invocation (python teacher/evaluate_teacher.py) working.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from temporal_distillation.metrics import boundary_f1, summarize

    if not manifest.ok or a.write_pairs or a.max_videos is not None or a.splits not in (None, ["eval"]):
        raise ValueError("--final-eval requires a manifest and the complete eval split; no --write-pairs")
    videos = manifest.video_ids(["eval"])
    if not videos:
        raise ValueError("Empty eval split")
    results = {mode: [] for mode in ("image", "video")}
    for v in videos:
        names = io.frame_names(a.data_root, v)
        selected = set(manifest.selected(v))
        levels = manifest.levels(v)
        if not selected or not selected <= set(names):
            raise ValueError(f"Missing selected frames: {v}")
        gt_by_frame = {}
        for f, name in enumerate(names):
            if name in selected:
                gts = io.gt_masks(io.read_gt_ids(a.data_root, v, name))
                if gts:
                    gt_by_frame[f] = gts
        for mode, rows in results.items():
            preds = load_mode(a.out_dir, mode, v)
            if preds is None:
                raise FileNotFoundError(io.pred_path(a.out_dir, mode, v))
            if preds.mode != mode or preds.frame_names != names:
                raise ValueError(f"Prediction frame/mode mismatch: {mode}/{v}")
            # No 0.5 training-pair cutoff: positive-overlap assignments keep their IoU.
            masks = per_frame_masks(preds)
            for gts in gt_by_frame.values():
                if any(gt.shape != preds.frame_hw for gt in gts.values()):
                    raise ValueError(f"Mask shape mismatch: {mode}/{v}")
            for r in mt.evaluate_video(gt_by_frame, masks, thr=np.nextafter(0.0, 1.0)):
                f, gid = r["frame_idx"], r["gt_id"]
                score = 0.0
                if r["matched"]:
                    indices, frame_masks = masks[f]
                    pred = frame_masks[np.searchsorted(indices, r["det"])]
                    score = boundary_f1(pred, gt_by_frame[f][gid])
                rows.append(dict(model=f"teacher_{mode}", video=v, frame=names[f],
                                 gt_id=gid, bin=levels[names[f]], iou=r["iou"], boundary_f1=score))
    for mode, rows in results.items():
        if not rows:
            raise ValueError("No held-out GT objects")
        path = Path(a.out_dir) / f"teacher_{mode}_eval.jsonl"
        path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
        print(mode, json.dumps(summarize(rows)))


def main():
    a = parse_args()
    manifest = io.Manifest(a.data_root)
    if a.final_eval:
        return final_eval(a, manifest)
    videos = sorted(os.listdir(os.path.join(a.out_dir, "image")))
    videos = [v[:-4] for v in videos if v.endswith(".npz")]
    if manifest.ok and a.splits:
        keep = set(manifest.video_ids(a.splits))
        videos = [v for v in videos if v in keep]
    if a.max_videos:
        videos = videos[: a.max_videos]

    rows = {"image": defaultdict(list), "video": defaultdict(list)}
    diffs = defaultdict(lambda: dict(n=0, s=0.0, differ=0))
    pairs = []

    for v in videos:
        pi, pv = load_mode(a.out_dir, "image", v), load_mode(a.out_dir, "video", v)
        if pi is None or pv is None:
            print(f"skip {v}: need both modes")
            continue
        names = pi.frame_names
        if manifest.ok:
            sel = set(manifest.selected(v))
            lvl = manifest.levels(v)
        else:
            sel, lvl = set(names), {}
        gt_by_frame = {}
        for f, n in enumerate(names):
            if n not in sel:
                continue
            g = io.gt_masks(io.read_gt_ids(a.data_root, v, n))
            if g:
                gt_by_frame[f] = g
        mi, mv = per_frame_masks(pi), per_frame_masks(pv)
        ri_all = mt.evaluate_video(gt_by_frame, mi, a.match_thr)
        rv_all = mt.evaluate_video(gt_by_frame, mv, a.match_thr)

        def bin_of(r):
            return lvl.get(names[r["frame_idx"]], "all")

        def get_mask(preds, row):
            return preds.binary_masks(np.array([row["det"]]))[0]

        for b in sorted({bin_of(r) for r in ri_all}):
            ri = [r for r in ri_all if bin_of(r) == b]
            rv = [r for r in rv_all if bin_of(r) == b]
            rows["image"][b] += ri
            rows["video"][b] += rv
            d = mt.mode_difference(ri, rv, lambda r: get_mask(pi, r), lambda r: get_mask(pv, r), a.diff_thr)
            if d["n_both"]:
                diffs[b]["n"] += d["n_both"]
                diffs[b]["s"] += d["mean_iou_between_modes"] * d["n_both"]
                diffs[b]["differ"] += d["frac_differ"] * d["n_both"]

            if a.write_pairs:
                img = {(r["frame_idx"], r["gt_id"]): r for r in ri if r["matched"] and r["iou"] >= a.pair_iou}
                vid = {(r["frame_idx"], r["gt_id"]): r for r in rv if r["matched"] and r["iou"] >= a.pair_iou}
                for (f, gid) in sorted(set(img) & set(vid)):
                    box = io.mask_to_box(gt_by_frame[f][gid])
                    pairs.append(dict(video=v, split=manifest.videos[v]["split"] if manifest.ok else None,
                                      frame=names[f], frame_idx=f, gt_id=gid, bin=b, gt_box_xyxy=box,
                                      det_image=img[(f, gid)]["det"], det_video=vid[(f, gid)]["det"]))

    report = {}
    for b in sorted(set(rows["image"]) | set(rows["video"])):
        report[b] = {
            "image": mt.summarize(rows["image"][b]),
            "video": mt.summarize(rows["video"][b]),
            "modes_both_matched": dict(
                n=diffs[b]["n"],
                mean_iou_between_modes=diffs[b]["s"] / diffs[b]["n"] if diffs[b]["n"] else float("nan"),
                frac_differ=diffs[b]["differ"] / diffs[b]["n"] if diffs[b]["n"] else float("nan"),
            ),
        }
    all_i = [r for b in rows["image"] for r in rows["image"][b]]
    all_v = [r for b in rows["video"] for r in rows["video"][b]]
    report["_overall"] = {"image": mt.summarize(all_i), "video": mt.summarize(all_v)}

    with open(os.path.join(a.out_dir, "teacher_eval.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    if a.write_pairs:
        with open(os.path.join(a.out_dir, "student_pairs.jsonl"), "w") as f:
            for p in pairs:
                f.write(json.dumps(p) + "\n")
        print(f"wrote {len(pairs)} pairs")


if __name__ == "__main__":
    main()
