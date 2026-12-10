"""CPU-only tests: matching, I/O round trip, and the full generate -> evaluate pipeline with the fake teacher.

Run from the repo root:  python -m pytest tests -q
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEACHER = os.path.join(ROOT, "teacher")
sys.path.insert(0, TEACHER)

import io_utils as io  # noqa: E402
import matching as mt  # noqa: E402

H, W = 64, 96


def rect(y0, x0, y1, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def make_dataset(root, n_videos=2, n_frames=20):
    """MOSE-like layout: JPEGImages/<v>/%05d.jpg and palette PNG Annotations/<v>/%05d.png."""
    for v in range(n_videos):
        vid = f"vid{v}"
        os.makedirs(os.path.join(root, "JPEGImages", vid))
        os.makedirs(os.path.join(root, "Annotations", vid))
        for f in range(n_frames):
            name = f"{f:05d}"
            Image.fromarray(np.full((H, W, 3), 100 + f, np.uint8)).save(os.path.join(root, "JPEGImages", vid, name + ".jpg"))
            ids = np.zeros((H, W), np.uint8)
            ids[rect(8, 4 + (f % 5) * 4, 28, 28 + (f % 5) * 4)] = 1
            ids[rect(36, 40, 56, 76)] = 2
            im = Image.fromarray(ids, mode="P")
            im.putpalette([0, 0, 0, 255, 0, 0, 0, 255, 0] + [0] * (256 * 3 - 9))
            im.save(os.path.join(root, "Annotations", vid, name + ".png"))


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("mose"))
    make_dataset(root)
    return root


def test_gt_reading_keeps_object_ids(dataset):
    ids = io.read_gt_ids(dataset, "vid0", "00000")
    assert set(np.unique(ids)) == {0, 1, 2}
    g = io.gt_masks(ids)
    assert set(g) == {1, 2} and g[2].sum() == 20 * 36
    assert io.mask_to_box(g[2]) == [40.0, 36.0, 76.0, 56.0]
    assert io.mask_to_box(np.zeros((4, 4), bool)) is None


def test_matching_hungarian_and_threshold():
    gt = {1: rect(8, 4, 28, 28), 2: rect(36, 40, 56, 76)}
    # predictions in swapped order, plus a junk detection
    preds = np.stack([rect(36, 40, 56, 76), rect(8, 4, 28, 28), rect(0, 0, 4, 4)])
    res = mt.match_frame(gt, preds, 0.5)
    assert res[1][0] == 1 and res[2][0] == 0 and res[1][1] == pytest.approx(1.0)
    # a half-overlapping prediction falls under the threshold -> unmatched
    shifted = np.stack([rect(8, 16, 28, 40)])
    assert 1 not in mt.match_frame(gt, shifted, 0.5)
    # no predictions at all
    assert mt.match_frame(gt, np.zeros((0, H, W), bool)) == {}


def test_evaluate_video_keeps_best_overlap_below_threshold():
    gt = {7: rect(8, 4, 28, 28)}
    half = rect(8, 16, 28, 40)                       # overlaps the target, IoU well under 0.5
    far = rect(60, 60, 70, 70)                       # no overlap at all
    det_idx = np.array([10, 11])
    r, = mt.evaluate_video({0: gt}, {0: (det_idx, np.stack([far, half]))}, 0.5)
    assert not r["matched"] and r["iou"] == 0.0 and r["det"] == -1       # thresholded fields unchanged
    assert r["best_det"] == 11 and 0.0 < r["best_iou"] < 0.5             # near-miss is kept
    r, = mt.evaluate_video({0: gt}, {0: (det_idx, np.stack([far, half]))}, 0.1)
    assert r["matched"] and r["det"] == 11 and r["iou"] == pytest.approx(r["best_iou"])
    # nothing overlaps -> best_det -1, IoU 0
    r, = mt.evaluate_video({0: gt}, {0: (np.array([3]), np.stack([far]))}, 0.5)
    assert r["best_det"] == -1 and r["best_iou"] == 0.0 and not r["matched"]
    # no detections at all
    r, = mt.evaluate_video({0: gt}, {}, 0.5)
    assert r["best_det"] == -1 and r["best_iou"] == 0.0 and not r["matched"]


def test_summarize_counts_misses():
    rows = [dict(matched=True, iou=0.8), dict(matched=False, iou=0.0)]
    s = mt.summarize(rows)
    assert s["coverage"] == 0.5 and s["iou_matched"] == pytest.approx(0.8) and s["iou_all"] == pytest.approx(0.4)


@pytest.mark.parametrize("kind,dtype", [("logit", np.float16), ("binary", bool)])
def test_predictions_roundtrip(tmp_path, kind, dtype):
    data = (np.random.default_rng(0).normal(size=(3, 16, 24)) * 3).astype(dtype) if kind == "logit" else \
        np.random.default_rng(0).random((3, 16, 24)) > 0.5
    p = io.VideoPredictions("video", ["00000", "00001"], (H, W), np.array([0, 0, 1]), np.array([5, 6, 5]),
                            np.zeros(3, int), np.array([0.9, 0.8, 0.7]), np.zeros((3, 4)), data, kind, ["person"])
    path = str(tmp_path / "x" / "v.npz")
    p.save(path)
    q = io.VideoPredictions.load(path)
    assert q.mask_kind == kind and q.frame_hw == (H, W) and q.prompts == ["person"]
    assert q.mask_data.dtype == data.dtype and np.array_equal(q.mask_data, data)
    assert q.binary_masks(np.array([0, 2])).shape == (2, H, W)


def run(args):
    r = subprocess.run([sys.executable] + args, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_generate_resume_evaluate(dataset, tmp_path):
    out = str(tmp_path / "out")
    gen = [os.path.join(TEACHER, "generate.py"), "--data-root", dataset, "--out-dir", out, "--teacher", "fake"]
    run(gen)
    for mode in ("image", "video"):
        for v in ("vid0", "vid1"):
            assert os.path.exists(os.path.join(out, mode, v + ".npz"))
    first = os.path.getmtime(os.path.join(out, "video", "vid0.npz"))
    assert "skip video/vid0" in run(gen)                       # resumable
    assert os.path.getmtime(os.path.join(out, "video", "vid0.npz")) == first
    timing = [json.loads(l) for l in open(os.path.join(out, "timing.jsonl"))]
    assert len(timing) == 4 and all(t["mask_kind"] == "logit" for t in timing)

    # sharding: shard 1 of 2 only sees vid1
    out2 = str(tmp_path / "out2")
    run(gen[:-2] + ["--out-dir", out2, "--teacher", "fake", "--num-shards", "2", "--shard-index", "1"])
    assert os.listdir(os.path.join(out2, "video")) == ["vid1.npz"]

    run([os.path.join(TEACHER, "evaluate_teacher.py"), "--data-root", dataset, "--out-dir", out, "--write-pairs"])
    rep = json.load(open(os.path.join(out, "teacher_eval.json")))["_overall"]
    # fake teacher: image mode drops ~25% of objects, video ~5%  (pipeline check only, not a result)
    assert rep["video"]["coverage"] > rep["image"]["coverage"]
    assert 0.5 < rep["image"]["coverage"] < 0.95 and rep["video"]["coverage"] > 0.85
    pairs = [json.loads(l) for l in open(os.path.join(out, "student_pairs.jsonl"))]
    assert pairs and all(p["det_image"] >= 0 and p["det_video"] >= 0 for p in pairs)
    # every pair's GT box is the tight box of the GT mask
    p0 = pairs[0]
    gm = io.gt_masks(io.read_gt_ids(dataset, p0["video"], p0["frame"]))[p0["gt_id"]]
    assert p0["gt_box_xyxy"] == io.mask_to_box(gm)


def add_manifest(root, videos=("vid0", "vid1"), n_frames=20):
    """Manifest in Hailey's format: selected frames every other frame, levels cycle low/medium/high."""
    levels = ["low", "medium", "high"]
    vids = {}
    for k, v in enumerate(videos):
        vids[v] = dict(
            split="train" if k == 0 else "eval", jpeg_directory=f"JPEGImages/{v}", annotation_directory=f"Annotations/{v}",
            selected_frame_ids=[f"{f:05d}" for f in range(0, n_frames, 2)],
            frames=[dict(frame_id=f"{f:05d}", score=0.1, level=levels[f % 3], object_scores={"1": 0.1, "2": 0.1})
                    for f in range(n_frames)])
    json.dump(dict(version=1, seed=0, band_cutoffs=[0.2, 0.4, 0.6], videos=vids), open(os.path.join(root, "manifest.json"), "w"))


def test_manifest_selected_frames_levels_and_splits(tmp_path):
    root = str(tmp_path / "mose")
    os.makedirs(root)
    make_dataset(root)
    add_manifest(root)
    out = str(tmp_path / "out")
    gen = [os.path.join(TEACHER, "generate.py"), "--data-root", root, "--out-dir", out, "--teacher", "fake"]
    run(gen + ["--splits", "eval"])
    assert os.listdir(os.path.join(out, "video")) == ["vid1.npz"]          # split filter
    p = io.VideoPredictions.load(os.path.join(out, "video", "vid1.npz"))
    assert len(p.frame_names) == 20                                         # full clip kept for indexing
    assert set(p.frame_idx.tolist()) <= set(range(0, 20, 2))                # only selected frames stored
    assert set(io.VideoPredictions.load(os.path.join(out, "image", "vid1.npz")).frame_idx.tolist()) <= set(range(0, 20, 2))
    run(gen)
    run([os.path.join(TEACHER, "evaluate_teacher.py"), "--data-root", root, "--out-dir", out, "--write-pairs"])
    rep = json.load(open(os.path.join(out, "teacher_eval.json")))
    assert {"low", "medium", "high"} <= set(rep)                            # per-frame occlusion bins
    assert rep["_overall"]["image"]["n"] == 2 * 10 * 2                      # 2 videos x 10 selected frames x 2 objects
    pairs = [json.loads(l) for l in open(os.path.join(out, "student_pairs.jsonl"))]
    assert pairs and all(int(q["frame"]) % 2 == 0 and q["bin"] in ("low", "medium", "high") for q in pairs)
    assert {q["split"] for q in pairs} == {"train", "eval"}


def test_make_prompts_labels_objects(tmp_path):
    import make_prompts as mp
    root = str(tmp_path / "mose")
    os.makedirs(root)
    make_dataset(root)
    add_manifest(root)
    mp.MIN_AREA = 100                   # the synthetic objects are tiny
    cls = [c for c, _ in mp.CLASSES]
    # object 1 -> a cyclist class (prompt "person"), object 2 -> "tiger"
    cyclist, tiger = cls.index("cyclist riding a bicycle"), cls.index("tiger")

    def fake_clip(crops):               # crops come back in gt-id order
        out = np.full((len(crops), len(mp.CLASSES)), 0.001)
        for k in range(len(crops)):
            out[k, cyclist if k == 0 else tiger] = 0.9
        return out

    prompts, debug, sheet = mp.label_dataset(root, ["vid0", "vid1"], fake_clip, io.Manifest(root))
    assert prompts == {"vid0": ["person", "tiger"], "vid1": ["person", "tiger"]}
    assert debug["vid0"]["1"][0][0] == "person" and len(sheet) == 4
    mp.contact_sheet(sheet, str(tmp_path / "sheet.jpg"))
    assert os.path.exists(tmp_path / "sheet.jpg")
    assert set(mp.PROMPTS) >= {"person", "car", "parrot", "goose"} and "kite" not in mp.PROMPTS


def test_masked_crops_blank_the_background(tmp_path):
    import make_prompts as mp
    root = str(tmp_path / "mose")
    os.makedirs(root)
    make_dataset(root)
    add_manifest(root)
    mp.MIN_AREA = 100
    man = io.Manifest(root)
    sel = man.selected("vid0")
    gray = lambda im: int((np.array(im) == 128).all(-1).sum())
    box = mp.object_crops(root, "vid0", sel)
    msk = mp.object_crops(root, "vid0", sel, masked=True)
    assert set(box) == set(msk) and all(box[i].size == msk[i].size for i in box)
    assert sum(gray(msk[i]) for i in msk) > sum(gray(box[i]) for i in box)
    prompts, _, _ = mp.label_dataset(root, ["vid0"], lambda c: np.full((len(c), len(mp.CLASSES)), 1 / len(mp.CLASSES)),
                                     man, masked=True)
    assert "vid0" in prompts


def test_largest_views_prefer_visible_frames(tmp_path):
    import make_prompts as mp
    root = str(tmp_path / "mose")
    os.makedirs(root)
    make_dataset(root)
    add_manifest(root)
    mp.MIN_AREA = 50
    man = io.Manifest(root)
    sel = man.selected("vid0")
    first = mp.object_views(root, "vid0", sel, 1, "first")
    big = mp.object_views(root, "vid0", sel, 3, "largest")
    assert set(first) == set(big) and all(1 <= len(v) <= 3 for v in big.values())
    seen = []
    prompts, debug, sheet = mp.label_dataset(
        root, ["vid0"], lambda c: (seen.append(len(c)), np.full((len(c), len(mp.CLASSES)), 1 / len(mp.CLASSES)))[1],
        man, masked=True, views=3, pick="largest")
    assert seen[0] == sum(len(v) for v in big.values()) and len(sheet) == len(big)


def test_merge_prompts_only_adds_confident_labels():
    import merge_prompts as mg
    old = {"a": ["parrot"], "b": ["dog"], "c": ["cat"]}
    masked = {"a": {"1": [["person", 0.9]], "2": [["parrot", 0.99]]},   # confident new label + existing label
              "b": {"1": [["horse", 0.3]]},                            # low confidence -> ignored
              "c": {}}
    new, added = mg.merge(old, masked, 0.6)
    assert new == {"a": ["parrot", "person"], "b": ["dog"], "c": ["cat"]}
    assert list(added) == ["a"] and added["a"][0][:2] == ("person", 0.9)
    assert all(set(old[v]) <= set(new[v]) for v in old)


def test_manual_labels_are_appended_once():
    import merge_prompts as mg
    new = {"a": ["parrot"], "b": ["dog"]}
    out = mg.apply_manual(new, {"a": "person", "b": ["dog", "person"], "c": "lizard"})
    assert out == {"a": ["parrot", "person"], "b": ["dog", "person"], "c": ["lizard"]}
    assert new == {"a": ["parrot"], "b": ["dog"]}      # input untouched


def test_show_objects_writes_one_sheet_per_video(dataset, tmp_path):
    out = str(tmp_path / "objs")
    run([os.path.join(TEACHER, "show_objects.py"), "--data-root", dataset, "--out-dir", out, "--videos", "vid0", "vid1"])
    from PIL import Image as PILImage
    for v in ("vid0", "vid1"):
        w, h = PILImage.open(os.path.join(out, f"{v}_objects.jpg")).size
        assert w == 560 + 420 and h > 0


def test_bootstrap_deltas_runs_on_evaluation_output(dataset, tmp_path):
    out = str(tmp_path / "out")
    run([os.path.join(TEACHER, "generate.py"), "--data-root", dataset, "--out-dir", out, "--teacher", "fake"])
    run([os.path.join(TEACHER, "evaluate_teacher.py"), "--data-root", dataset, "--out-dir", out])
    res = subprocess.run([sys.executable, os.path.join(TEACHER, "bootstrap_deltas.py"), "--out-dir", out, "--reps", "50"],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "overall" in res.stdout and "low/small" in res.stdout
    res = subprocess.run([sys.executable, os.path.join(TEACHER, "bootstrap_deltas.py"), "--out-dir", out, "--reps", "20",
                          "--min-area", "1"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "min GT area 1px" in res.stdout


def test_failed_video_does_not_stop_the_shard(dataset, tmp_path):
    import shutil
    root = str(tmp_path / "bad")
    shutil.copytree(dataset, root)
    open(os.path.join(root, "Annotations", "vid0", "00002.png"), "wb").write(b"not a png")   # breaks the fake teacher
    out = str(tmp_path / "out")
    r = subprocess.run([sys.executable, os.path.join(TEACHER, "generate.py"), "--data-root", root, "--out-dir", out,
                        "--teacher", "fake"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 1                                              # task still reports the failure
    assert os.path.exists(os.path.join(out, "image", "vid1.npz"))         # the other video was processed
    assert os.path.exists(os.path.join(out, "video", "vid1.npz"))
    fails = [json.loads(l) for l in open(os.path.join(out, "failures.jsonl"))]
    assert {f["video"] for f in fails} == {"vid0"}


def test_export_pairs_roundtrip(tmp_path):
    import export_pairs as ex
    root = str(tmp_path / "mose")
    os.makedirs(root)
    make_dataset(root)
    add_manifest(root)
    out, exp = str(tmp_path / "out"), str(tmp_path / "export")
    run([os.path.join(TEACHER, "generate.py"), "--data-root", root, "--out-dir", out, "--teacher", "fake"])
    run([os.path.join(TEACHER, "evaluate_teacher.py"), "--data-root", root, "--out-dir", out, "--write-pairs"])
    run([os.path.join(TEACHER, "export_pairs.py"), "--data-root", root, "--out-dir", out, "--export-dir", exp,
         "--splits", "eval"])
    rows = [json.loads(l) for l in open(os.path.join(exp, "pairs.jsonl"))]
    assert rows and {r["split"] for r in rows} == {"eval"} and {r["video"] for r in rows} == {"vid1"}
    m = ex.load_masks(os.path.join(exp, "masks", "vid1.npz"))
    pi = io.VideoPredictions.load(io.pred_path(out, "image", "vid1"))
    pv = io.VideoPredictions.load(io.pred_path(out, "video", "vid1"))
    r = rows[0]
    assert np.array_equal(m["image_mask"][0], pi.binary_masks(np.array([r["det_image"]]))[0])
    assert np.array_equal(m["video_mask"][0], pv.binary_masks(np.array([r["det_video"]]))[0])
    assert m["frame"][0] == r["frame"] and int(m["gt_id"][0]) == r["gt_id"]
    assert os.path.exists(os.path.join(exp, "data", "JPEGImages", "vid1", "00000.jpg"))
    assert os.path.exists(os.path.join(exp, "data", "manifest.json")) and not os.path.exists(os.path.join(exp, "masks", "vid0.npz"))


def test_exclude_empty_per_object_and_pair_overlap(dataset, tmp_path):
    import csv
    import shutil
    root = str(tmp_path / "mose")
    shutil.copytree(dataset, root)
    # a third video whose annotations are all background: the teacher finds nothing -> an "empty" video
    shutil.copytree(os.path.join(root, "JPEGImages", "vid0"), os.path.join(root, "JPEGImages", "vid2"))
    os.makedirs(os.path.join(root, "Annotations", "vid2"))
    for f in range(20):
        Image.fromarray(np.zeros((H, W), np.uint8), mode="P").save(os.path.join(root, "Annotations", "vid2", f"{f:05d}.png"))
    out = str(tmp_path / "out")
    run([os.path.join(TEACHER, "generate.py"), "--data-root", root, "--out-dir", out, "--teacher", "fake"])
    ev = [os.path.join(TEACHER, "evaluate_teacher.py"), "--data-root", root, "--out-dir", out, "--write-pairs"]
    assert "skip vid2: no detections" in run(ev + ["--exclude-empty"])
    rows = list(csv.DictReader(open(os.path.join(out, "per_object.csv"))))
    assert rows and {r["video"] for r in rows} == {"vid0", "vid1"} and all(r["empty_video"] == "0" for r in rows)
    pairs = [json.loads(l) for l in open(os.path.join(out, "student_pairs.jsonl"))]
    assert pairs and all(0.0 <= p["iou_between_modes"] <= 1.0 for p in pairs)
    run(ev)                                                                 # without the flag: nothing is dropped
    diag = json.load(open(os.path.join(out, "teacher_eval.json")))["_diagnostics"]
    assert diag["overall_excluding_empty_videos"]["n"] == len(rows)
    assert diag["by_bin"]["all"]["n_objects"] == len(rows) and len(diag["area_tertile_edges_px"]) == 2


def test_overlay_writes_image(dataset, tmp_path):
    out = str(tmp_path / "out")
    run([os.path.join(TEACHER, "generate.py"), "--data-root", dataset, "--out-dir", out, "--teacher", "fake"])
    img = str(tmp_path / "o.jpg")
    run([os.path.join(TEACHER, "overlay.py"), "--data-root", dataset, "--out-dir", out, "--video", "vid0", "--out", img])
    from PIL import Image as PILImage
    w, h = PILImage.open(img).size
    assert w == 3 * 560 and h > 0


def test_final_teacher_eval_and_benchmark(tmp_path):
    root = str(tmp_path / "mose")
    os.makedirs(root)
    make_dataset(root, n_frames=4)
    add_manifest(root, n_frames=4)
    out = str(tmp_path / "out")
    gen = [os.path.join(TEACHER, "generate.py"), "--data-root", root, "--out-dir", out, "--teacher", "fake"]
    run(gen + ["--splits", "eval"])
    pred = io.VideoPredictions("image", io.frame_names(root, "vid1"), (H, W), np.array([0]),
                              np.array([1]), np.array([0]), np.array([.9]), np.zeros((1, 4)),
                              rect(8, 4, 28, 9)[None], "binary", ["object"])
    pred.save(io.pred_path(out, "image", "vid1"))
    cmd = [os.path.join(TEACHER, "evaluate_teacher.py"), "--data-root", root, "--out-dir", out, "--final-eval"]
    run(cmd)
    rows = [json.loads(l) for l in open(os.path.join(out, "teacher_image_eval.jsonl"))]
    assert len(rows) == 4 and {r["video"] for r in rows} == {"vid1"}
    assert rows[0]["iou"] == pytest.approx(5/24)
    assert all(r["iou"] == r["boundary_f1"] == 0 for r in rows[1:])
    assert not os.path.exists(os.path.join(out, "student_pairs.jsonl"))
    run(gen + ["--benchmark-only", "--modes", "image", "--max-videos", "1"])
    report = json.load(open(os.path.join(out, "teacher_image_benchmark.json")))
    assert report["frames"] == 4 and report["peak_gpu_memory_mib"] is None
    os.unlink(io.pred_path(out, "video", "vid1"))
    result = subprocess.run([sys.executable] + cmd, capture_output=True, text=True)
    assert result.returncode != 0 and "FileNotFoundError" in result.stderr


def test_final_teacher_eval_packed(tmp_path):
    root, archive, out = tmp_path / "mose", tmp_path / "archive", tmp_path / "out"
    make_dataset(root, n_frames=4)
    add_manifest(root, n_frames=4)
    (archive / "masks").mkdir(parents=True)
    bundle = archive / "masks" / "vid1.npz"
    frames = ["00002", "00002", "00000", "00000"]
    gids = [2, 1, 2, 1]
    masks = [io.read_gt_ids(root, "vid1", frame) == gid for frame, gid in zip(frames, gids)]
    packed = np.packbits(np.reshape(masks, (4, -1)), axis=1)
    data = dict(frame=frames, gt_id=gids, image_mask=packed, video_mask=packed,
                matched_image=[True] * 4, matched_video=[False, True, True, True])
    np.savez(bundle, hw=[H, W], **data)

    cmd = [os.path.join(TEACHER, "evaluate_teacher.py"), "--data-root", str(root),
           "--out-dir", str(out), "--final-eval", "--packed-root", str(archive)]
    run(cmd)
    for mode, expected in (("image", 1.0), ("video", 0.0)):
        rows = [json.loads(line) for line in (out / f"teacher_{mode}_eval.jsonl").read_text().splitlines()]
        assert len(rows) == 4
        assert rows[0] == dict(model=f"teacher_{mode}", video="vid1", frame="00002", gt_id=2,
                               bin="high", matching_protocol="archived assignments",
                               iou=expected, boundary_f1=expected)
        assert all(r["iou"] == r["boundary_f1"] == 1 for r in rows[1:])

    np.savez(bundle, hw=[H, W], **{name: values[:-1] for name, values in data.items()})
    result = subprocess.run([sys.executable] + cmd, capture_output=True, text=True)
    assert result.returncode != 0 and "Packed rows do not match held-out GT objects" in result.stderr
