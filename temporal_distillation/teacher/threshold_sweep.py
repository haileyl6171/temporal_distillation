"""Threshold sweep: how many frames does each teacher mode find the target in, at several IoU cutoffs?

  python teacher/threshold_sweep.py --out-dir <teacher_outputs_dir> [--splits eval] [--taus 0.2 0.4 0.5 0.6]

Reads per_object.csv written by evaluate_teacher.py (one row per selected frame with the fixed target; the
best_iou_* columns are the best-overlap detection's IoU with the target, even below any cutoff, 0 if none).

"Found at tau" means best IoU >= tau. Nothing is dropped: a frame the mode misses counts as not found at every tau
and as IoU 0 in the means. For each split, occlusion bin and tau it reports, per mode, how many frames were found,
plus how the two modes overlap (both / image only / video only / neither). "both" is the size of the shared set a
student comparison would use at that tau. It also writes IoU histograms (10 bins, [0,0.1) ... [0.9,1.0]).

Outputs in --out-dir: threshold_sweep.csv, iou_hist.csv. Prints the same tables. Use bootstrap_deltas.py for
confidence intervals on the video-minus-image differences.

--drop-empty removes videos with no detection in either mode (prompt failures); by default they stay and count as
misses. (bootstrap_deltas.py always drops them; keep that in mind when comparing numbers.)
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

BINS = ("low", "medium", "high")


def load(path, drop_empty=False):
    rows = []
    for r in csv.DictReader(open(path)):
        if "best_iou_image" not in r or r["best_iou_image"] == "":
            raise SystemExit("per_object.csv has no best_iou_* columns; re-run evaluate_teacher.py (new version)")
        if drop_empty and str(r.get("empty_video", "0")).strip() in ("1", "true", "True", "1.0"):
            continue
        rows.append(dict(video=r["video"], split=r["split"], bin=r["bin"],
                         image=float(r["best_iou_image"] or 0), video_mode=float(r["best_iou_video"] or 0)))
    return rows


def found(iou, tau):
    return iou > 0 and iou >= tau


def sweep(rows, taus):
    out = []
    for split in sorted({r["split"] for r in rows}) + ["all"]:
        for b in list(BINS) + ["all"]:
            sub = [r for r in rows if (split == "all" or r["split"] == split) and (b == "all" or r["bin"] == b)]
            if not sub:
                continue
            for tau in taus:
                fi = np.array([found(r["image"], tau) for r in sub])
                fv = np.array([found(r["video_mode"], tau) for r in sub])
                n = len(sub)
                out.append(dict(split=split, bin=b, tau=tau, n=n, videos=len({r["video"] for r in sub}),
                                found_image=int(fi.sum()), found_video=int(fv.sum()),
                                cov_image=fi.mean(), cov_video=fv.mean(),
                                both=int((fi & fv).sum()), image_only=int((fi & ~fv).sum()),
                                video_only=int((~fi & fv).sum()), neither=int((~fi & ~fv).sum()),
                                mean_iou_image=np.mean([r["image"] for r in sub]),
                                mean_iou_video=np.mean([r["video_mode"] for r in sub])))
    return out


def histograms(rows):
    edges = np.linspace(0, 1, 11)
    out = []
    for split in sorted({r["split"] for r in rows}) + ["all"]:
        for b in list(BINS) + ["all"]:
            sub = [r for r in rows if (split == "all" or r["split"] == split) and (b == "all" or r["bin"] == b)]
            if not sub:
                continue
            for mode, key in (("image", "image"), ("video", "video_mode")):
                v = np.array([r[key] for r in sub])
                counts = np.histogram(np.clip(v, 0, 1), bins=edges)[0]
                zero = int((v == 0).sum())
                for k, c in enumerate(counts):
                    out.append(dict(split=split, bin=b, mode=mode, lo=round(edges[k], 1), hi=round(edges[k + 1], 1),
                                    count=int(c), exactly_zero=zero if k == 0 else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.2, 0.4, 0.5, 0.6])
    ap.add_argument("--splits", nargs="+", default=None, help="keep only these splits (default: all present)")
    ap.add_argument("--drop-empty", action="store_true")
    a = ap.parse_args()
    rows = load(os.path.join(a.out_dir, "per_object.csv"), a.drop_empty)
    if a.splits:
        rows = [r for r in rows if r["split"] in a.splits]
    if not rows:
        raise SystemExit("no rows to summarise")
    res = sweep(rows, a.taus)
    with open(os.path.join(a.out_dir, "threshold_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        for r in res:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    hist = histograms(rows)
    with open(os.path.join(a.out_dir, "iou_hist.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)

    by = defaultdict(list)
    for r in res:
        by[(r["split"], r["bin"])].append(r)
    for (split, b), rs in by.items():
        print(f"\n[{split} / {b}]  n={rs[0]['n']} frames, {rs[0]['videos']} videos; "
              f"mean best IoU image {rs[0]['mean_iou_image']:.3f}, video {rs[0]['mean_iou_video']:.3f}")
        print(f"  {'tau':>5s} {'image':>12s} {'video':>12s} {'both':>6s} {'img only':>9s} {'vid only':>9s} {'neither':>8s}")
        for r in rs:
            print(f"  {r['tau']:5.2f} {r['found_image']:5d} ({100 * r['cov_image']:4.1f}%) "
                  f"{r['found_video']:5d} ({100 * r['cov_video']:4.1f}%) {r['both']:6d} {r['image_only']:9d} "
                  f"{r['video_only']:9d} {r['neither']:8d}")
    print(f"\nwrote {os.path.join(a.out_dir, 'threshold_sweep.csv')} and iou_hist.csv")


if __name__ == "__main__":
    main()
