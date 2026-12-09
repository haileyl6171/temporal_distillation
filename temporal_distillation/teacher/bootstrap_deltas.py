"""Video-level cluster bootstrap for (video-mode minus image-mode) differences, per occlusion bin and size.

Resamples whole videos with replacement (objects within a video are correlated), so the intervals are honest about
having as many independent videos as the evaluated split has (35 for SAIL-VOS eval), not as many frames.

  python teacher/bootstrap_deltas.py --out-dir <teacher_outputs_dir> [--reps 2000]

Reads per_object.csv and teacher_eval.json (for the area-tertile edges) from --out-dir. Differences are in
percentage points: coverage, IoU on matched objects, IoU with misses counted as 0, and the raw best-overlap IoU.

--tau sets the IoU cutoff for "found" (repeat it for a sweep; default 0.5). With the best_iou_* columns written by
evaluate_teacher.py, "found" is best_iou >= tau, so tau can be changed here without re-running evaluation. The last
column, "best IoU (no tau)", is the mean best-overlap IoU with the target, threshold-free (no detection = 0): this is
the primary endpoint. Older per_object.csv files without those columns fall back to their matched/iou columns
(tau is then fixed at the --match-thr used when they were written). Rows from empty videos (no detection in either
mode) are dropped, as before.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

T = lambda x: str(x).strip().lower() in ("1", "true", "1.0")


def load(path, tau=0.5):
    rows = []
    for r in csv.DictReader(open(path)):
        if T(r.get("empty_video", "0")):
            continue
        if "best_iou_image" in r and r["best_iou_image"] != "":
            bi, bv = float(r["best_iou_image"] or 0), float(r["best_iou_video"] or 0)
            mi, mv = bi >= tau and bi > 0, bv >= tau and bv > 0
        else:                                   # legacy file: thresholded at write time
            mi, mv = T(r["matched_image"]), T(r["matched_video"])
            bi = float(r["iou_image"] or 0) if mi else 0.0
            bv = float(r["iou_video"] or 0) if mv else 0.0
        rows.append(dict(video=r["video"], bin=r["bin"], area=float(r["gt_area"]),
                         mi=mi, mv=mv, si=bi if mi else 0.0, sv=bv if mv else 0.0, bi=bi, bv=bv))
    return rows


def group_matrix(rows, videos, pred):
    """(V, 7) per-video sums: n, found_image, found_video, iou_sum_image, iou_sum_video, best_image, best_video."""
    idx = {v: i for i, v in enumerate(videos)}
    m = np.zeros((len(videos), 7))
    for r in rows:
        if pred(r):
            m[idx[r["video"]]] += (1, r["mi"], r["mv"], r["si"], r["sv"], r["bi"], r["bv"])
    return m


def deltas(s):
    n, mi, mv, si, sv, bi, bv = s
    if n == 0:
        return np.full(4, np.nan)
    matched = np.nan if mi == 0 or mv == 0 else sv / mv - si / mi
    return 100 * np.array([(mv - mi) / n, matched, (sv - si) / n, (bv - bi) / n])


def bootstrap(m, reps, rng):
    point = deltas(m.sum(0))
    out = np.empty((reps, 4))
    for b in range(reps):
        w = np.bincount(rng.integers(0, len(m), len(m)), minlength=len(m))
        out[b] = deltas(w @ m)
    lo, hi = np.nanpercentile(out, [2.5, 97.5], axis=0)
    return point, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, nargs="+", default=[0.5],
                    help="IoU cutoff(s) for 'found'; one table per value")
    ap.add_argument("--min-area", type=float, default=0,
                    help="drop GT objects smaller than this many pixels (IoU 0.5 is unreliable for tiny masks)")
    a = ap.parse_args()
    ev = json.load(open(os.path.join(a.out_dir, "teacher_eval.json")))
    e1, e2 = ev["_diagnostics"]["area_tertile_edges_px"]
    size = lambda r: "small" if r["area"] < e1 else ("medium" if r["area"] < e2 else "large")
    groups = {"overall": lambda r: True}
    for b in ("low", "medium", "high"):
        groups[b] = (lambda b: lambda r: r["bin"] == b)(b)
    for b in ("low", "medium", "high"):
        for s in ("small", "medium", "large"):
            groups[f"{b}/{s}"] = (lambda b, s: lambda r: r["bin"] == b and size(r) == s)(b, s)
    for tau in a.tau:
        rows = load(os.path.join(a.out_dir, "per_object.csv"), tau)
        total = len(rows)
        dropped = {b: sum(1 for r in rows if r["bin"] == b and r["area"] < a.min_area) for b in ("low", "medium", "high")}
        kept = {b: sum(1 for r in rows if r["bin"] == b and r["area"] >= a.min_area) for b in dropped}
        rows = [r for r in rows if r["area"] >= a.min_area]
        videos = sorted({r["video"] for r in rows})
        if a.min_area > 0:
            print("dropped per occlusion bin: " + ", ".join(
                f"{b} {dropped[b]} ({100 * dropped[b] / max(1, dropped[b] + kept[b]):.1f}%)" for b in dropped))
        rng = np.random.default_rng(a.seed)
        print(f"\ntau={tau:g}: {len(videos)} videos, {len(rows)} object-frames (min GT area {a.min_area:g}px drops "
              f"{total - len(rows)}), {a.reps} bootstrap reps; video minus image, points [95% CI]")
        print(f"{'group':14s}{'n':>6s}  {'coverage':>22s}  {'IoU matched':>22s}  {'IoU all(miss=0)':>22s}  {'best IoU (no tau)':>22s}")
        for name, pred in groups.items():
            m = group_matrix(rows, videos, pred)
            point, lo, hi = bootstrap(m, a.reps, rng)
            cells = "  ".join(f"{p:+6.2f} [{l:+6.2f},{h:+6.2f}]" for p, l, h in zip(point, lo, hi))
            print(f"{name:14s}{int(m[:, 0].sum()):6d}  {cells}")


if __name__ == "__main__":
    main()
