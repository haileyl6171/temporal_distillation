"""Temperature scaling of soft targets (numpy only)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from temporal_distillation.student.temperature import load_temperatures, temper_logits, temper_probs


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def test_temperature_one_is_identity_for_logits():
    z = np.linspace(-8, 8, 33).astype(np.float32)
    assert np.allclose(temper_logits(z, 1.0), sigmoid(z), atol=1e-6)


def test_temperature_direction_and_side():
    z = np.linspace(-6, 6, 25)
    soft, sharp = temper_logits(z, 2.0), temper_logits(z, 0.5)
    raw = sigmoid(z)
    # T > 1 pulls toward 0.5, T < 1 pushes away; the 0.5 threshold never moves
    assert np.all(np.abs(soft - 0.5) <= np.abs(raw - 0.5) + 1e-6)
    assert np.all(np.abs(sharp - 0.5) >= np.abs(raw - 0.5) - 1e-6)
    assert np.array_equal(soft > 0.5, raw > 0.5) and np.array_equal(sharp > 0.5, raw > 0.5)


def test_probs_match_logit_form():
    z = np.linspace(-5, 5, 21)
    p = sigmoid(z)
    for T in (0.69, 1.0, 1.76):
        assert np.allclose(temper_probs(p, T), sigmoid(z / T), atol=1e-4)


def test_probs_extremes_are_clipped_not_nan():
    out = temper_probs(np.array([0.0, 1.0, 0.5]), 1.76)
    assert np.isfinite(out).all() and out[0] < 0.5 < out[1] and np.isclose(out[2], 0.5)


def test_load_temperatures(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps(dict(image=dict(T=0.69, fit_nll_before=1.0), video=dict(T=1.76))))
    assert load_temperatures(path) == dict(image=0.69, video=1.76)
    path.write_text(json.dumps(dict(image=dict(T=0.69))))
    with pytest.raises(ValueError, match="video"):
        load_temperatures(path)
    path.write_text(json.dumps(dict(image=dict(T=0.69), video=dict(T=100.0))))
    with pytest.raises(ValueError, match="outside"):
        load_temperatures(path)
