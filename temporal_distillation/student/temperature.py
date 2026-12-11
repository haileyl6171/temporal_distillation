"""Per-mode temperature scaling for soft teacher targets (numpy only).

p' = sigmoid(logit(p) / T), the same transform teacher/calibration.py fits. T > 1 softens an
over-confident mode, T < 1 sharpens an under-confident one.
"""
from __future__ import annotations

import json
import math

import numpy as np

EPS = 1e-4                 # same clipping as teacher/calibration.py
T_MIN, T_MAX = 0.05, 20.0  # same bounds as fit_temperature


def load_temperatures(path):
    """Read calibration_temperatures.json -> {"image": T, "video": T}; both modes are required."""
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for mode in ("image", "video"):
        try:
            t = float(raw[mode]["T"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Calibration file lacks a temperature for {mode}: {path}") from None
        if not math.isfinite(t) or not T_MIN <= t <= T_MAX:
            raise ValueError(f"Temperature for {mode} outside [{T_MIN}, {T_MAX}]: {t}")
        out[mode] = t
    return out


def temper_logits(z, T):
    """sigmoid(z / T) for raw logits z (clipped to +-30 like the uncalibrated path)."""
    z = np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z / T))).astype(np.float32)


def temper_probs(p, T, eps=EPS):
    """sigmoid(logit(p) / T) for probabilities p, clipped to [eps, 1 - eps] first."""
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return temper_logits(np.log(p / (1.0 - p)), T)
