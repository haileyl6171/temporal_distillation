"""Calibration script: histogram metrics, temperature fit, and an end-to-end run on synthetic outputs."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "teacher"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import calibration as cal  # noqa: E402
import io_utils as io  # noqa: E402
from test_pipeline import H, W, make_dataset  # noqa: E402


def hist_from(z, y, eps=1e-4):
    h = cal.Hist(float(np.log((1 - eps) / eps)))
    h.add(1 / (1 + np.exp(-z)), y, eps)
    return h


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2.0, 400_000)
    y = rng.random(z.size) < 1 / (1 + np.exp(-z))          # calibrated at T = 1
    assert cal.fit_temperature(hist_from(z, y)) == pytest.approx(1.0, abs=0.05)
    assert cal.fit_temperature(hist_from(3 * z, y)) == pytest.approx(3.0, abs=0.15)      # over-confident
    assert cal.fit_temperature(hist_from(z / 2, y)) == pytest.approx(0.5, abs=0.05)      # under-confident
    m1, m3 = cal.metrics(hist_from(z, y)), cal.metrics(hist_from(3 * z, y))
    assert m1["ece"] < 0.01 < m3["ece"] and m3["nll"] > m1["nll"]
    assert cal.metrics(hist_from(3 * z, y), T=3.0)["ece"] < 0.01
    assert m3["sharp_frac_mid"] < m1["sharp_frac_mid"]                                     # sharper


def test_metrics_exact_cases():
    # p = 0.9 everywhere, 90% positive: perfectly calibrated, Brier = .09, NLL = binary entropy of .9 (nats)
    n = 100_000
    y = np.arange(n) < 0.9 * n
    m = cal.metrics(hist_from(np.full(n, np.log(9)), y))
    assert m["ece"] < 1e-3 and m["brier"] == pytest.approx(0.09, abs=1e-3)
    assert m["nll"] == pytest.approx(-(0.9 * np.log(0.9) + 0.1 * np.log(0.1)), abs=2e-3)
    assert m["sharp_frac_mid"] == 0.0 or m["sharp_frac_mid"] == 1.0  # p=.9 sits on the (0.1, 0.9) edge
    assert cal.metrics(cal.Hist(9.0)) is None


def test_roi_margin():
    g = np.zeros((20, 20), bool)
    g[8:12, 8:12] = True
    r = cal.roi(g, 0.5)                                    # +2 px each side
    assert r[6:14, 6:14].all() and r.sum() == 64


def write_preds(out, mode, v, kind, scale, noise_flip=0.0):
    """One detection per GT object per frame; logits = +-scale (flip a fraction of pixels' sign)."""
    rng = np.random.default_rng(1)
    names = io.frame_names(out["root"], v)
    fi, ii, data = [], [], []
    for f, n in enumerate(names):
        for gid, m in io.gt_masks(io.read_gt_ids(out["root"], v, n)).items():
            z = np.where(m, scale, -scale).astype(np.float32)
            flip = rng.random(z.shape) < noise_flip
            z = np.where(flip, -z, z)
            fi.append(f), ii.append(gid), data.append(z if kind == "logit" else 1 / (1 + np.exp(-z)))
    N = len(fi)
    io.VideoPredictions(mode, names, (H, W), np.array(fi), np.array(ii), np.zeros(N, int), np.ones(N),
                        np.tile([0, 0, W, H], (N, 1)), np.stack(data).astype(np.float16), kind, ["x"]
                        ).save(io.pred_path(out["dir"], mode, v))


@pytest.fixture()
def synth(tmp_path):
    root = str(tmp_path / "mose")
    make_dataset(root, n_videos=4, n_frames=6)
    vids = {}
    for k, split in enumerate(["validation", "validation", "eval", "eval"]):
        v = f"vid{k}"
        vids[v] = dict(split=split, selected_frame_ids=[f"{f:05d}" for f in range(6)],
                       frames=[dict(frame_id=f"{f:05d}", level=["low", "medium", "high"][f % 3]) for f in range(6)])
    json.dump(dict(version=1, videos=vids), open(os.path.join(root, "manifest.json"), "w"))
    return dict(root=root, dir=str(tmp_path / "out"), res=str(tmp_path / "res"))


def run_cli(s, *extra):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "teacher", "calibration.py"), "--data-root", s["root"],
                        "--out-dir", s["dir"], "--results-dir", s["res"], *extra], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def table(s):
    import csv
    return [dict(r) for r in csv.DictReader(open(os.path.join(s["res"], "calibration_table.csv")))]


def test_same_information_gives_same_metrics_and_overconfidence_shows_up(synth):
    # image: stored as probs; video: stored as logits of the SAME confidence -> identical metrics.
    # 10% label noise -> a +-6 (p~.9975) map is badly over-confident, T should be ~ >1.
    for v in ("vid0", "vid1", "vid2", "vid3"):
        write_preds(synth, "image", v, "prob", 6.0, 0.1)
        write_preds(synth, "video", v, "logit", 6.0, 0.1)
    run_cli(synth, "--margin", "0.3")
    rows = {(r["mode"], r["occlusion"], r["calibrated"]): r for r in table(synth)}
    for occ in ("low", "medium", "high", "all"):
        a, b = rows[("image", occ, "raw")], rows[("video", occ, "raw")]
        assert float(a["ece"]) == pytest.approx(float(b["ece"]), abs=2e-3) and a["n_pixels"] == b["n_pixels"]
    T = json.load(open(os.path.join(synth["res"], "calibration_temperatures.json")))
    assert T["image"]["T"] > 1.5 and T["video"]["T"] > 1.5
    assert float(rows[("video", "all", "temp")]["nll"]) < float(rows[("video", "all", "raw")]["nll"])
    rel = json.load(open(os.path.join(synth["res"], "calibration_reliability.json")))
    assert set(rel) >= {"image|all|raw", "video|high|temp"} and len(rel["video|all|raw"]["count"]) == 15


def test_calibrated_mode_vs_overconfident_mode(synth):
    for v in ("vid0", "vid1", "vid2", "vid3"):
        write_preds(synth, "image", v, "prob", 1.0, 0.1)    # +-1 (p=.73) vs 10% noise -> ~calibrated-ish (under-confident)
        write_preds(synth, "video", v, "logit", 9.0, 0.1)   # very over-confident
    run_cli(synth)
    T = json.load(open(os.path.join(synth["res"], "calibration_temperatures.json")))
    assert T["video"]["T"] > T["image"]["T"]


def test_binary_outputs_are_rejected(synth):
    for v in ("vid0", "vid1", "vid2", "vid3"):
        write_preds(synth, "image", v, "prob", 6.0)
        write_preds(synth, "video", v, "logit", 6.0)
    p = io.VideoPredictions.load(io.pred_path(synth["dir"], "video", "vid0"))
    p.mask_data, p.mask_kind = p.mask_data > 0, "binary"
    p.save(io.pred_path(synth["dir"], "video", "vid0"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "teacher", "calibration.py"), "--data-root", synth["root"],
                        "--out-dir", synth["dir"], "--results-dir", synth["res"]], capture_output=True, text=True)
    assert r.returncode != 0 and "binary" in (r.stdout + r.stderr)


@pytest.mark.parametrize("dtype,tol", [("float16", 1e-3), ("uint8", 3e-3)])
def test_export_soft_roundtrip(synth, tmp_path, dtype, tol):
    for v in ("vid0", "vid1", "vid2", "vid3"):
        write_preds(synth, "image", v, "prob", 3.0, 0.05)
        write_preds(synth, "video", v, "logit", 3.0, 0.05)
    exp = str(tmp_path / "exp")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "teacher", "export_soft.py"), "--data-root", synth["root"],
                        "--out-dir", synth["dir"], "--export-dir", exp, "--splits", "eval", "--dtype", dtype],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    import export_soft
    z = export_soft.load_soft(os.path.join(exp, "masks", "vid2.npz"))
    assert z["matched_image"].all() and z["image_prob"].shape[1:] == (H, W)
    ref = io.VideoPredictions.load(io.pred_path(synth["dir"], "image", "vid2")).mask_data.astype(np.float32)
    assert np.abs(z["image_prob"] - ref).max() < tol                  # image copied as stored
    assert np.abs(z["video_prob"] - ref).max() < tol                  # video logits -> same probs
    assert len(open(os.path.join(exp, "rows.jsonl")).read().splitlines()) == 2 * z["gt_id"].size   # vid2 + vid3
