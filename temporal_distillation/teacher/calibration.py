"""Does the teacher's confidence mean the same thing in image mode and video mode?

For every GT (frame, object) matched by the teacher (Hungarian IoU >= --match-thr, same rule as
evaluate_teacher.py), take the matched detection's soft mask, turn it into probabilities, and compare to
the GT mask on the pixels inside the GT box expanded by --margin (so easy far-away background does not
flatter the numbers). By default only objects matched in BOTH modes are used, so both modes are scored on
identical pixels.

Reports per mode x occlusion bin (low / medium / high / all) on the report splits:
  ECE (equal-width probability bins), Brier, NLL, sharpness (fraction of pixels with 0.1 < p < 0.9, mean
  binary entropy in bits), plus the same after a per-mode temperature T fitted on the fit splits by
  minimising NLL:  p' = sigmoid(logit(p) / T).   (T > 1 = the mode was over-confident.)

Writes to --results-dir:
  calibration_table.csv      one row per (mode, bin, calibrated in {raw, temp}) with the metrics above
  calibration_reliability.json   per (mode, bin, calibrated): bin edges, count, mean confidence, observed freq
  calibration_temperatures.json  fitted T per mode (and the NLL before / after on fit and report splits)

Inputs: --out-dir/{image,video}/<video>.npz  (kind "prob" or "logit" are both fine; "binary" is skipped
with an error, since it carries no confidence).

Pixels are accumulated into a fine histogram over logit(p), so memory is constant and the temperature fit
is a cheap 1-D problem. Histogram width (0.0045 logit) is negligible next to everything else here.

Caveats: probabilities are clipped to [eps, 1-eps] (default 1e-4) before taking logits; image-mode probs
are stored in float16, whose spacing near 1 is ~5e-4, so image-mode confidence near 1 is quantised.
Soft masks are bilinearly resized to the frame (logits for kind "logit", probs for kind "prob"), as
io_utils.binary_masks does, which can give slightly different edge values for the two kinds.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Optional

import cv2
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import io_utils as io  # noqa: E402
import matching as mt  # noqa: E402

K = 4096                      # logit histogram bins
OCC = ("low", "medium", "high", "all")


# ----------------------------------------------------------------------------
# Accumulation
# ----------------------------------------------------------------------------
class Hist:
    """Pixel counts over logit(p) bins, split by GT label."""

    def __init__(self, zmax: float):
        self.zmax = zmax
        self.n0 = np.zeros(K)
        self.n1 = np.zeros(K)

    def add(self, p: np.ndarray, y: np.ndarray, eps: float) -> None:
        p = np.clip(p.astype(np.float64), eps, 1 - eps)
        z = np.log(p / (1 - p))
        idx = np.clip(((z + self.zmax) / (2 * self.zmax) * K).astype(int), 0, K - 1)
        self.n1 += np.bincount(idx[y], minlength=K)
        self.n0 += np.bincount(idx[~y], minlength=K)

    def centers(self) -> np.ndarray:
        return (np.arange(K) + 0.5) / K * 2 * self.zmax - self.zmax

    def total(self) -> float:
        return float(self.n0.sum() + self.n1.sum())


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def metrics(h: Hist, T: float = 1.0, n_bins: int = 15, eps: float = 1e-12) -> Optional[dict]:
    n = h.total()
    if n == 0:
        return None
    p = _sigmoid(h.centers() / T)
    n1, n0 = h.n1, h.n0
    cnt = n0 + n1
    brier = float(((p - 1) ** 2 @ n1 + p ** 2 @ n0) / n)
    nll = float(-(np.log(np.clip(p, eps, 1)) @ n1 + np.log(np.clip(1 - p, eps, 1)) @ n0) / n)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    bc = np.bincount(b, weights=cnt, minlength=n_bins)
    bp = np.bincount(b, weights=cnt * p, minlength=n_bins)
    by = np.bincount(b, weights=n1, minlength=n_bins)
    nz = bc > 0
    ece = float(np.abs(bp[nz] / bc[nz] - by[nz] / bc[nz]) @ (bc[nz] / n))
    ent = -(p * np.log2(np.clip(p, eps, 1)) + (1 - p) * np.log2(np.clip(1 - p, eps, 1)))
    mid = (p > 0.1) & (p < 0.9)
    rel = dict(edges=np.linspace(0, 1, n_bins + 1).tolist(), count=bc.tolist(),
               mean_conf=np.where(nz, bp / np.maximum(bc, 1), np.nan).tolist(),
               frac_pos=np.where(nz, by / np.maximum(bc, 1), np.nan).tolist())
    return dict(n_pixels=int(n), ece=ece, brier=brier, nll=nll,
                sharp_frac_mid=float(cnt[mid].sum() / n), sharp_entropy_bits=float(ent @ cnt / n),
                pos_rate=float(n1.sum() / n), reliability=rel)


def fit_temperature(h: Hist) -> float:
    """argmin_T NLL(h, T) over T in [0.05, 20] (log-parametrised, bounded; NLL is unimodal in 1/T)."""
    f = lambda lt: metrics(h, float(np.exp(lt)))["nll"]
    r = minimize_scalar(f, bounds=(np.log(0.05), np.log(20.0)), method="bounded", options=dict(xatol=1e-4))
    return float(np.exp(r.x))


# ----------------------------------------------------------------------------
# Per-video soft maps
# ----------------------------------------------------------------------------
def soft_prob(preds: io.VideoPredictions, i: int) -> np.ndarray:
    """Full-resolution probability map of detection i."""
    if preds.mask_kind == "binary":
        raise SystemExit(f"{preds.mode} outputs are binary (no confidence); nothing to calibrate. "
                         "Use the soft rerun directory (kind 'logit').")
    H, W = preds.frame_hw
    up = cv2.resize(preds.mask_data[i].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return _sigmoid(up.astype(np.float64)) if preds.mask_kind == "logit" else np.clip(up, 0.0, 1.0)


def _per_frame(preds: io.VideoPredictions):
    out = {}
    for f in np.unique(preds.frame_idx):
        idx = np.where(preds.frame_idx == f)[0]
        out[int(f)] = (idx, preds.binary_masks(idx))
    return out


def roi(gt: np.ndarray, margin: float) -> np.ndarray:
    """Bool mask of the GT box expanded by `margin` (fraction of box size) on each side."""
    x1, y1, x2, y2 = io.mask_to_box(gt)
    dw, dh = (x2 - x1) * margin, (y2 - y1) * margin
    H, W = gt.shape
    out = np.zeros((H, W), bool)
    out[max(0, int(np.floor(y1 - dh))):min(H, int(np.ceil(y2 + dh))),
        max(0, int(np.floor(x1 - dw))):min(W, int(np.ceil(x2 + dw)))] = True
    return out


def video_pixels(pi, pv, gt_by_frame, thr, margin, require_both=True):
    """Yield (mode, frame_idx, probs_in_roi, gt_in_roi) for matched objects."""
    ri = {(r["frame_idx"], r["gt_id"]): r for r in mt.evaluate_video(gt_by_frame, _per_frame(pi), thr)}
    rv = {(r["frame_idx"], r["gt_id"]): r for r in mt.evaluate_video(gt_by_frame, _per_frame(pv), thr)}
    for key in ri:
        a, b = ri[key], rv[key]
        if require_both and not (a["matched"] and b["matched"]):
            continue
        f, g = key
        gt = gt_by_frame[f][g]
        m = roi(gt, margin)
        for mode, r, preds in (("image", a, pi), ("video", b, pv)):
            if r["matched"]:
                yield mode, f, soft_prob(preds, r["det"])[m], gt[m]


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def collect(data_root, out_dir, splits_by_group: Dict[str, List[str]], margin, thr, eps, require_both,
            max_videos=None, zmax=None, image_dir=None, video_dir=None):
    """acc[(mode, group, occ)] -> Hist."""
    zmax = zmax or float(np.log((1 - eps) / eps))
    manifest = io.Manifest(data_root)
    if not manifest.ok:
        raise SystemExit("manifest.json required for splits / occlusion bins")
    acc: Dict[tuple, Hist] = {}
    done = 0
    for group, splits in splits_by_group.items():
        for v in manifest.video_ids(splits):
            pa = io.pred_path(image_dir or out_dir, "image", v)
            pb = io.pred_path(video_dir or out_dir, "video", v)
            if not (os.path.exists(pa) and os.path.exists(pb)):
                print(f"skip {v}: need both modes", flush=True)
                continue
            pi, pv = io.VideoPredictions.load(pa), io.VideoPredictions.load(pb)
            sel, lvl = set(manifest.selected(v)), manifest.levels(v)
            gt_by_frame = {}
            for f, n in enumerate(pi.frame_names):
                if n in sel:
                    g = io.gt_masks(io.read_gt_ids(data_root, v, n))
                    if g:
                        gt_by_frame[f] = g
            for mode, f, p, y in video_pixels(pi, pv, gt_by_frame, thr, margin, require_both):
                for occ in {lvl.get(pi.frame_names[f], "all"), "all"}:
                    acc.setdefault((mode, group, occ), Hist(zmax)).add(p, y, eps)
            done += 1
            print(f"[{group}] {v} ({done})", flush=True)
            if max_videos and done >= max_videos:
                return acc
    return acc


def summarize(acc, fit_group="fit", report_group="report", n_bins=15):
    temps, rows, rel = {}, [], {}
    for mode in ("image", "video"):
        h = acc.get((mode, fit_group, "all"))
        hr = acc.get((mode, report_group, "all"))
        if h is None or h.total() == 0:
            continue
        T = fit_temperature(h)
        temps[mode] = dict(T=T, fit_nll_before=metrics(h, 1.0)["nll"], fit_nll_after=metrics(h, T)["nll"],
                           report_nll_before=metrics(hr, 1.0)["nll"] if hr else None,
                           report_nll_after=metrics(hr, T)["nll"] if hr else None)
        for occ in OCC:
            hh = acc.get((mode, report_group, occ))
            if hh is None or hh.total() == 0:
                continue
            for cal, TT in (("raw", 1.0), ("temp", T)):
                m = metrics(hh, TT, n_bins)
                rel[f"{mode}|{occ}|{cal}"] = m.pop("reliability")
                rows.append(dict(mode=mode, occlusion=occ, calibrated=cal, T=TT, **m))
    return temps, rows, rel


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True, help="dir with image/ and video/ (soft outputs)")
    p.add_argument("--image-dir", default=None, help="override dir for image/ (default --out-dir)")
    p.add_argument("--video-dir", default=None, help="override dir for video/ (default --out-dir)")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--fit-splits", nargs="+", default=["validation"])
    p.add_argument("--report-splits", nargs="+", default=["eval"])
    p.add_argument("--margin", type=float, default=0.2, help="GT box expansion, fraction of box size per side")
    p.add_argument("--bins", type=int, default=15)
    p.add_argument("--match-thr", type=float, default=0.5)
    p.add_argument("--eps", type=float, default=1e-4)
    p.add_argument("--any-matched", action="store_true",
                   help="use objects matched in either mode (default: only objects matched in both)")
    p.add_argument("--max-videos", type=int, default=None, help="per run, for smoke tests")
    a = p.parse_args()

    acc = collect(a.data_root, a.out_dir, dict(fit=a.fit_splits, report=a.report_splits), a.margin,
                  a.match_thr, a.eps, not a.any_matched, a.max_videos, image_dir=a.image_dir, video_dir=a.video_dir)
    temps, rows, rel = summarize(acc, n_bins=a.bins)
    os.makedirs(a.results_dir, exist_ok=True)
    with open(os.path.join(a.results_dir, "calibration_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["empty"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.results_dir, "calibration_reliability.json"), "w") as f:
        json.dump(rel, f)
    with open(os.path.join(a.results_dir, "calibration_temperatures.json"), "w") as f:
        json.dump(temps, f, indent=2)
    print("\nTemperatures (T>1: over-confident):", json.dumps({m: round(t["T"], 3) for m, t in temps.items()}))
    for r in rows:
        if r["occlusion"] == "all":
            print(f"{r['mode']:5s} {r['calibrated']:4s} ECE {r['ece']:.4f} Brier {r['brier']:.4f} NLL {r['nll']:.4f} "
                  f"mid-frac {r['sharp_frac_mid']:.4f} ent {r['sharp_entropy_bits']:.4f}  (n={r['n_pixels']})")


if __name__ == "__main__":
    main()
