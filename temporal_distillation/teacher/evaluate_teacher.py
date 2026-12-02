"""Teacher quality vs. GT, per mode, per occlusion bin, plus the student training pairs.

Reads outputs written by generate.py (<out-dir>/{image,video}/<video>.npz) and the GT annotations.

Reports
  * coverage (fraction of GT (frame, object) pairs matched at IoU >= --match-thr) per mode and bin
  * mean IoU over matched pairs, and over all pairs (misses count as 0)
  * how often the two modes disagree (IoU between their masks < --diff-thr) on pairs both matched
Writes
  * <out-dir>/teacher_eval.json
  * <out-dir>/student_pairs.jsonl  (--write-pairs): (video, frame, gt_id, det_image, det_video, gt_box,
    iou_between_modes) for pairs matched in BOTH modes with IoU-to-GT >= --pair-iou in both. Train both
    students on exactly these pairs so the two arms see identical data. iou_between_modes is the IoU between
    the image-mode and the video-mode mask of the pair (1.0 = identical labels).
  * <out-dir>/per_object.csv: one row per (frame, GT object) with video, split, bin, GT area, prompts,
    whether the video was empty (no detections in either mode), and matched / IoU for each mode, for your
    own slicing. report["_diagnostics"] in teacher_eval.json summarises it by empty-video status and object size.

--exclude-empty skips videos in which neither mode produced any detection (prompt failures), so they do not
count as misses in the coverage numbers.

With <data-root>/manifest.json, only the selected frames are scored and bins are the per-frame occlusion
levels (low/medium/high). Without a manifest everything is one bin ("all").
"""
from __future__ import annotations

import argparse
import csv
import json
import os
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
    p.add_argument("--exclude-empty", action="store_true",
                   help="skip videos with no detections in either mode (prompt failures)")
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


def _cov(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else float("nan")


def diagnostics(objects):
    """Why does coverage differ across occlusion bins? Split by empty-video status and by object size."""
    areas = np.array([o["gt_area"] for o in objects])
    lo, hi = (float(x) for x in np.quantile(areas, [1 / 3, 2 / 3]))
    size = lambda o: "small" if o["gt_area"] <= lo else ("medium" if o["gt_area"] <= hi else "large")
    ne_all = [o for o in objects if not o["empty_video"]]
    out = {"area_tertile_edges_px": [lo, hi], "by_bin": {},
           "overall_excluding_empty_videos": {
               "n": len(ne_all), "n_empty_video_objects": len(objects) - len(ne_all),
               "coverage": {"image": _cov(ne_all, "matched_image"), "video": _cov(ne_all, "matched_video")},
               "iou_all": {"image": _cov(ne_all, "iou_image"), "video": _cov(ne_all, "iou_video")}}}
    for b in sorted({o["bin"] for o in objects}):
        ob = [o for o in objects if o["bin"] == b]
        ne = [o for o in ob if not o["empty_video"]]
        e = [o for o in ob if o["empty_video"]]
        out["by_bin"][b] = {
            "n_objects": len(ob), "median_gt_area_px": float(np.median([o["gt_area"] for o in ob])),
            "share_in_empty_videos": len(e) / len(ob),
            "coverage_all": {"image": _cov(ob, "matched_image"), "video": _cov(ob, "matched_video")},
            "coverage_excluding_empty_videos": {"image": _cov(ne, "matched_image"), "video": _cov(ne, "matched_video"), "n": len(ne)},
            "coverage_by_size_excluding_empty": {
                sz: {"n": len(g), "image": _cov(g, "matched_image"), "video": _cov(g, "matched_video")}
                for sz in ("small", "medium", "large") for g in [[o for o in ne if size(o) == sz]]},
        }
    return out


def main():
    a = parse_args()
    manifest = io.Manifest(a.data_root)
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
    objects = []   # one dict per (frame, GT object); written to per_object.csv

    for v in videos:
        pi, pv = load_mode(a.out_dir, "image", v), load_mode(a.out_dir, "video", v)
        if pi is None or pv is None:
            print(f"skip {v}: need both modes")
            continue
        empty = len(pi.score) == 0 and len(pv.score) == 0
        if empty and a.exclude_empty:
            print(f"skip {v}: no detections in either mode")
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

        for r_i, r_v in zip(ri_all, rv_all):    # same GT rows in the same order for both modes
            assert (r_i["frame_idx"], r_i["gt_id"]) == (r_v["frame_idx"], r_v["gt_id"])
            objects.append(dict(
                video=v, split=manifest.videos[v]["split"] if manifest.ok else "", frame=names[r_i["frame_idx"]],
                gt_id=r_i["gt_id"], bin=bin_of(r_i), gt_area=r_i["gt_area"], prompts="|".join(pi.prompts),
                empty_video=int(empty), matched_image=int(r_i["matched"]), iou_image=round(r_i["iou"], 4),
                matched_video=int(r_v["matched"]), iou_video=round(r_v["iou"], 4)))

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
                    between = mt.mask_iou(get_mask(pi, img[(f, gid)]), get_mask(pv, vid[(f, gid)]))
                    pairs.append(dict(video=v, split=manifest.videos[v]["split"] if manifest.ok else None,
                                      frame=names[f], frame_idx=f, gt_id=gid, bin=b, gt_box_xyxy=box,
                                      det_image=img[(f, gid)]["det"], det_video=vid[(f, gid)]["det"],
                                      iou_between_modes=round(between, 4)))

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

    if objects:
        with open(os.path.join(a.out_dir, "per_object.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(objects[0]))
            w.writeheader()
            w.writerows(objects)
        report["_diagnostics"] = diagnostics(objects)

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
