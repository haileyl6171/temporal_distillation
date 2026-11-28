"""Match teacher instances to ground-truth objects and compute coverage / IoU. Pure numpy/scipy."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(a, b).sum() / union)


def iou_matrix(gt: List[np.ndarray], pred: np.ndarray) -> np.ndarray:
    """IoU between each GT mask (list of HxW bool) and each prediction (N,H,W bool) -> (G, N)."""
    G, N = len(gt), len(pred)
    m = np.zeros((G, N), dtype=np.float64)
    for g in range(G):
        for n in range(N):
            m[g, n] = mask_iou(gt[g], pred[n])
    return m


def match_frame(
    gt: Dict[int, np.ndarray], pred: np.ndarray, thr: float = 0.5
) -> Dict[int, Tuple[int, float]]:
    """One-to-one Hungarian matching on IoU.

    Returns {gt_id: (pred_index, iou)} for pairs with IoU >= thr. GT objects without a match
    are absent from the result (the caller counts them as missed).
    """
    ids = list(gt.keys())
    if len(ids) == 0 or len(pred) == 0:
        return {}
    m = iou_matrix([gt[i] for i in ids], pred)
    rows, cols = linear_sum_assignment(-m)
    return {ids[r]: (int(c), float(m[r, c])) for r, c in zip(rows, cols) if m[r, c] >= thr}


def evaluate_video(
    gt_by_frame: Dict[int, Dict[int, np.ndarray]],
    preds_by_frame: Dict[int, Tuple[np.ndarray, np.ndarray]],
    thr: float = 0.5,
) -> List[dict]:
    """Per (frame, gt object) rows.

    gt_by_frame:    {frame_idx: {gt_id: bool mask}} (only frames/objects that exist in GT)
    preds_by_frame: {frame_idx: (det_indices (N,), masks (N,H,W) bool)}; det_indices are the
                    row numbers in the saved npz so that rows can be traced back to logits.
    Each row: frame_idx, gt_id, matched (bool), iou (float; matched IoU, else best-effort 0.0),
              det (row in npz, or -1), gt_area (pixels).
    """
    rows = []
    for f, gts in gt_by_frame.items():
        det_idx, masks = preds_by_frame.get(f, (np.zeros(0, dtype=int), np.zeros((0,) + next(iter(gts.values())).shape, dtype=bool)))
        res = match_frame(gts, masks, thr)
        for gid, gm in gts.items():
            if gid in res:
                k, iou = res[gid]
                rows.append(dict(frame_idx=f, gt_id=gid, matched=True, iou=iou, det=int(det_idx[k]), gt_area=int(gm.sum())))
            else:
                rows.append(dict(frame_idx=f, gt_id=gid, matched=False, iou=0.0, det=-1, gt_area=int(gm.sum())))
    return rows


def summarize(rows: List[dict]) -> dict:
    """Coverage and IoU summaries over rows from evaluate_video (possibly many videos)."""
    if not rows:
        return dict(n=0, coverage=float("nan"), iou_matched=float("nan"), iou_all=float("nan"))
    matched = np.array([r["matched"] for r in rows])
    iou = np.array([r["iou"] for r in rows])
    return dict(
        n=len(rows),
        coverage=float(matched.mean()),                       # fraction of GT (frame, object) pairs matched
        iou_matched=float(iou[matched].mean()) if matched.any() else float("nan"),
        iou_all=float(iou.mean()),                            # misses count as 0
    )


def mode_difference(rows_img: List[dict], rows_vid: List[dict], masks_img, masks_vid, diff_thr: float = 0.9) -> dict:
    """How often do the two modes disagree on the same (frame, gt object)?

    rows_*: output of evaluate_video for each mode, same GT keys.
    masks_*: callable (row) -> bool mask for the matched detection.
    Only pairs matched in both modes are compared.
    """
    img = {(r["frame_idx"], r["gt_id"]): r for r in rows_img if r["matched"]}
    vid = {(r["frame_idx"], r["gt_id"]): r for r in rows_vid if r["matched"]}
    both = sorted(set(img) & set(vid))
    ious = np.array([mask_iou(masks_img(img[k]), masks_vid(vid[k])) for k in both]) if both else np.zeros(0)
    return dict(
        n_both=len(both),
        mean_iou_between_modes=float(ious.mean()) if len(ious) else float("nan"),
        frac_differ=float((ious < diff_thr).mean()) if len(ious) else float("nan"),
    )
