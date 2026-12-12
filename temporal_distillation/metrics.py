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


DEFAULT_METRICS = ("iou", "boundary_f1")
FOREGROUND_METRICS = ("foreground_recall", "foreground_precision", "empty_mask",
                      "area_ratio", "catastrophic_failure")


def foreground_metrics(row):
    """Compute per-target metrics, assigning zero precision to empty predictions."""
    tp, fp, fn = (row[key] for key in ("tp", "fp", "fn"))
    if any(type(count) is not int or count < 0 for count in (tp, fp, fn)) or tp + fn == 0:
        raise ValueError("Invalid foreground pixel counts")
    predicted = tp + fp
    actual = tp + fn
    return dict(foreground_recall=tp / actual,
                foreground_precision=tp / predicted if predicted else 0.0,
                empty_mask=float(predicted == 0),
                area_ratio=predicted / actual,
                catastrophic_failure=float(row["iou"] < 0.1))


def summarize(rows, metrics=DEFAULT_METRICS):
    result = {}
    for name in ("overall", *BINS):
        group = rows if name == "overall" else [r for r in rows if r["bin"] == name]
        stats = {"count": len(group)}
        for metric in metrics:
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


def student_differences(image, video, bins, n_boot=10000, seed=0, metrics=DEFAULT_METRICS):
    rows = []
    for key, level in bins.items():
        differences = {metric: video[key][metric] - image[key][metric] for metric in metrics}
        rows.append(dict(video=key[0], bin=level, **differences))
    return paired_video_bootstrap(rows, metrics, n_boot, seed)


def paired_video_bootstrap(rows, metrics, n_boot=10000, seed=0):
    """Bootstrap mean per-instance differences, sharing whole-video draws across metrics and bins."""
    videos = {v: i for i, v in enumerate(sorted({row["video"] for row in rows}))}
    draws = np.random.default_rng(seed).integers(len(videos), size=(n_boot, len(videos)))
    report = {}
    for group in ("overall", *BINS):
        counts = np.zeros(len(videos), dtype=int)
        sums = np.zeros((len(videos), len(metrics)))
        for row in rows:
            if group == "overall" or row["bin"] == group:
                i = videos[row["video"]]
                counts[i] += 1
                for j, metric in enumerate(metrics):
                    sums[i, j] += row[metric]
        totals = counts[draws].sum(axis=1)
        valid = totals > 0
        stats = dict(instance_count=int(counts.sum()), video_count=int(np.count_nonzero(counts)),
                     valid_replicates=int(valid.sum()))
        for j, metric in enumerate(metrics):
            means = 100 * sums[:, j][draws[valid]].sum(axis=1) / totals[valid]
            stats[metric] = dict(delta_pp=100*sums[:, j].sum()/counts.sum() if counts.any() else None,
                                 ci95_pp=np.percentile(means, [2.5, 97.5]).tolist() if means.size else None)
        report[group] = stats
    return report
