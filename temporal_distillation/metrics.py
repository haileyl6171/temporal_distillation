"""Mask metrics and aggregation for held-out evaluation (CPU only)."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from .teacher.matching import mask_iou  # reuse the existing binary-mask IoU

BINS = ("low", "medium", "high")


def boundary_f1(pred, gt, tolerance=0.008):
    """Tolerance-based boundary F1, radius = 0.8% of image diagonal (rounded up).

    This is not the exact DAVIS contour implementation. GT instances are nonempty.
    """
    pred, gt = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    if pred.ndim != 2 or pred.shape != gt.shape:
        raise ValueError("Expected equally sized 2D masks")
    p = pred & ~binary_erosion(pred)
    g = gt & ~binary_erosion(gt)
    if not p.any() or not g.any():
        return 0.0
    radius = max(1, int(np.ceil(tolerance * np.hypot(*gt.shape))))
    precision = (distance_transform_edt(~g)[p] <= radius).mean()
    recall = (distance_transform_edt(~p)[g] <= radius).mean()
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def score_masks(pred, gt):
    return dict(iou=mask_iou(pred, gt), boundary_f1=boundary_f1(pred, gt))


def summarize(rows):
    result = {}
    for name in ("overall", *BINS):
        group = rows if name == "overall" else [r for r in rows if r["bin"] == name]
        stats = {"count": len(group)}
        for metric in ("iou", "boundary_f1"):
            values = [row[metric] for row in group]
            stats[metric] = float(np.mean(values)) if values else None
            stats[f"{metric}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else None
            )
        result[name] = stats
    return result


def bootstrap_ci(deltas_by_video, n_boot=10000, seed=42):
    """Percentile 95% CI for the instance-weighted mean paired difference.

    Resample whole videos with replacement to retain within-video dependence.
    """
    groups = [deltas_by_video[v] for v in sorted(deltas_by_video) if len(deltas_by_video[v])]
    if len(groups) < 2:
        return None
    sums = np.array([sum(g) for g in groups])
    counts = np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    means = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()
