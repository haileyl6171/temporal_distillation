"""CPU-only tests for the SAIL-VOS builder, on tiny synthetic archives in the official layout."""
import io
import json
import os
import sys
import tarfile
import zipfile

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from temporal_distillation import build_sailvos as bs  # noqa: E402
from temporal_distillation.mose_dataset import MoseDataset  # noqa: E402
from temporal_distillation.sailvos_compact_masks import compact, unpack  # noqa: E402
from temporal_distillation.reselect_sailvos_tracks import revised_manifest, repack_video  # noqa: E402
from temporal_distillation.sailvos_labels import selected_targets, selected_target_prompts  # noqa: E402

H, W = 16, 20


def npy_bytes(array):
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def png_bytes(mask):
    buffer = io.BytesIO()
    Image.fromarray((mask * 255).astype(np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def frame_masks(occlusion):
    """Object 300 has a 10x10 amodal box with `occlusion` of it hidden; object 7 is never occluded."""
    amodal = np.zeros((H, W), bool)
    amodal[2:12, 2:12] = True
    visible = np.zeros((H, W), np.int32)
    hidden_rows = round(occlusion * 10)
    visible[2 + hidden_rows:12, 2:12] = 300
    other = np.zeros((H, W), bool)
    other[13:15, 14:18] = True
    visible[other] = 7
    return visible, {300: amodal, 7: other}


def write_annotation_zip(path, videos):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for video, occlusions in videos.items():
            archive.writestr(f"{video}/visible/", b"")
            for i, occlusion in enumerate(occlusions):
                stem = f"{i:06d}"
                visible, amodal = frame_masks(occlusion)
                archive.writestr(f"{video}/visible/{stem}.npy", npy_bytes(visible))
                for object_id, mask in amodal.items():
                    archive.writestr(f"{video}/{object_id:04d}_Ped_00_{video}/{stem}.png", png_bytes(mask))


def write_image_tar(path, videos, inner="sailvos_train.zip"):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for video, count in videos.items():
            archive.writestr(f"{video}/images/", b"")
            for i in range(count):
                image = Image.new("RGB", (W, H), (i * 10 % 255, 40, 90))
                data = io.BytesIO()
                image.save(data, format="BMP")
                archive.writestr(f"{video}/images/{i:06d}.bmp", data.getvalue())
    payload = buffer.getvalue()
    with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as tar:
        info = tarfile.TarInfo(inner)
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))


def test_occlusion_score_and_levels():
    visible, amodal = frame_masks(0.5)
    scores, unusable = bs.frame_scores(visible, amodal)
    assert scores[300] == pytest.approx(0.5)
    assert scores[7] == 0 and unusable == []
    assert [bs.level(s) for s in (0.0, 0.199, 0.2, 0.399, 0.4, 0.599, 0.6, 1.0, None)] == [
        "low", "low", "medium", "medium", "high", "high", "excluded", "excluded", "empty"]

    records = {"v": [{"score": .25, "level": "low"}, {"score": .7, "level": "high"},
                     {"score": .3, "level": "invalid"}, {"score": None, "level": "empty"}]}
    assert [f["level"] for f in bs.reclassify(records)["v"]] == [
        "medium", "excluded", "invalid", "empty"]


def test_unreadable_amodal_mask_invalidates_frame(tmp_path):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("v/0300_Ped/000000.png", b"")
        archive.writestr("v/0300_Ped/000001.png", b"not a png")
    visible, amodal = frame_masks(0.5)
    with zipfile.ZipFile(path) as archive:
        assert bs.read_amodal(archive, "v/0300_Ped/000000.png") is None
        assert bs.read_amodal(archive, "v/0300_Ped/000001.png") is None
    record = bs.score_frame(visible, {300: None, 7: amodal[7]})
    assert record["level"] == "invalid" and record["unscored_object_ids"] == [300]
    assert record["object_scores"] == {"7": 0.0}
    assert bs.score_frame(visible, {7: amodal[7]})["level"] == "invalid"  # no amodal file at all


def test_write_annotations_skips_unreadable_masks(tmp_path):
    path = tmp_path / "a.zip"
    visible, amodal = frame_masks(0.5)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("v/visible/000000.npy", npy_bytes(visible))
        archive.writestr("v/0300_Ped/000000.png", b"")
        archive.writestr("v/0007_Ped/000000.png", png_bytes(amodal[7]))
    entry = bs.annotation_index(["v/visible/000000.npy", "v/0300_Ped/000000.png", "v/0007_Ped/000000.png"])["v"]
    entry = {"visible": entry["visible"], "objects": {k: dict(v) for k, v in entry["objects"].items()}}
    (tmp_path / "out" / "Amodal").mkdir(parents=True)
    bs.write_annotations((str(path), str(tmp_path / "out"), "v", ["000000"], entry))
    assert list(bs.read_amodal_masks(tmp_path / "out" / "Amodal" / "v.npz", "000000", W)) == [7]


def test_annotation_index_ignores_directories_and_other_files():
    names = ["v/visible/", "v/visible/000001.npy", "v/0012_Ped_x/000001.png", "v/images/000001.bmp", "v/readme.txt"]
    index = bs.annotation_index(names)
    assert index["v"]["visible"] == {"000001": "v/visible/000001.npy"}
    assert dict(index["v"]["objects"]) == {12: {"000001": "v/0012_Ped_x/000001.png"}}


def small_targets():
    return {"train": (2, (17, 16, 17)), "validation": (1, (9, 8, 8)), "eval": (1, (8, 9, 8))}


def test_selection_uses_only_prompt_eligible_frames():
    records = {"v": [{"frame_id": str(i), "level": bs.LEVELS[i % 3]}
                     for i in range(60)]}
    eligible = {"v": {str(i) for i in range(30, 60)}}
    picked = bs.stratify(records, 0, {"train": (1, (9, 8, 8))}, eligible=eligible)
    assert len(picked["v"][1]) == 25
    assert set(picked["v"][1]) <= eligible["v"]


def test_consistent_track_uses_its_own_occlusion():
    # Instance 7 is more occluded in every frame, but has no eligible scores;
    # instance 300 supplies all three bands with one consistent prompt.
    frames = [{"frame_id": f"{i:06d}", "score": .9, "level": "excluded",
               "object_scores": {"7": .9, "300": (.1, .3, .5)[i % 3]}}
              for i in range(30)]
    old = {"seed": 0, "videos": {"v": {"split": "train", "frames": frames}}}
    labels = {"v": {"7": {"prompt": "chair", "model_name": "chair"},
                    "300": {"prompt": "person", "model_name": "person"}}}
    m = revised_manifest(old, labels, {"train": (1, (8, 8, 9))})
    rows = selected_targets(m, labels)
    assert len(rows) == 25 and {r["target_object_id"] for r in rows} == {300}
    assert selected_target_prompts(m, labels) == {"v": ["person"]}
    assert m["videos"]["v"]["target_band_counts"] == {"low": 8, "medium": 8, "high": 9}
    assert all(r["occlusion_score"] in (.1, .3, .5) for r in rows)
    assert old["videos"]["v"]["frames"][0]["score"] == .9


def test_teacher_gt_filter():
    from temporal_distillation.teacher.io_utils import gt_masks
    ids = np.array([[0, 7, 300], [0, 7, 300]])
    assert set(gt_masks(ids)) == {7, 300}
    assert set(gt_masks(ids, 300)) == {300}
    assert not gt_masks(ids, 99)


def make_videos(n=6, frames=30):
    # Cycle through low / medium / high so every video can supply any 25-frame mix.
    return {f"vid_{k}": [(0.1, 0.3, 0.5)[(i + k) % 3] for i in range(frames)] for k in range(n)}


def test_end_to_end_build(tmp_path, monkeypatch):
    monkeypatch.setattr(bs, "TARGETS", small_targets())
    monkeypatch.setattr(bs.build_manifest, "__defaults__", (small_targets(),))
    monkeypatch.setattr(bs.stratify, "__defaults__", (small_targets(),))
    videos = make_videos()
    ann = tmp_path / "ann.zip"
    write_annotation_zip(ann, videos)
    scores = tmp_path / "scores.json"
    bs.score([ann], scores, workers=2)
    assert sorted(p.name for p in (tmp_path / "scores.parts").iterdir())[:2] == ["vid_0.json", "vid_1.json"]
    scores.unlink()
    bs.score([ann], scores, workers=2)  # resumes from the per-video parts
    saved = json.loads(scores.read_text())
    first = saved["videos"]["vid_0"]
    assert [f["level"] for f in first[:3]] == ["low", "medium", "high"]
    assert first[1]["object_scores"] == {"7": 0.0, "300": pytest.approx(0.3)}

    out = tmp_path / "sailvos"
    bs.prepare(scores, out, seed=0, workers=2)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["split_counts"] == {
        "train": {"low": 17, "medium": 16, "high": 17},
        "validation": {"low": 9, "medium": 8, "high": 8},
        "eval": {"low": 8, "medium": 9, "high": 8},
    }
    chosen = set(manifest["videos"])
    assert len(chosen) == 4

    # 16-bit ids survive the PNG round trip; amodal masks round-trip through the npz.
    video = sorted(chosen)[0]
    ids = np.array(Image.open(out / "Annotations" / video / "000001.png"))
    assert set(np.unique(ids)) == {0, 7, 300}
    amodal = bs.read_amodal_masks(out / "Amodal" / f"{video}.npz", "000001", W)
    assert amodal[300].sum() == 100 and amodal[7].sum() == 8

    tar_path = tmp_path / "images.tar"
    write_image_tar(tar_path, {v: 30 for v in videos})
    with pytest.raises(SystemExit):
        bs.verify(out)
    with open(tar_path, "rb") as stream:
        bs.extract_images(stream, out, workers=2)
    bs.verify(out)
    assert not (out / "JPEGImages" / sorted(set(videos) - chosen)[0]).exists()

    dataset = MoseDataset(out)
    selection = dataset.select_frames(video)
    assert len(selection) == 25
    assert selection[0].image_path.is_file() and selection[0].mask_path.is_file()
    assert [f.frame_index for f in dataset.get_video(video).frames] == list(range(30))

    staged = tmp_path / "staged"
    bs.prepare(scores, staged, seed=0, workers=2, reuse=out)
    bs.verify(staged)
    assert os.path.samefile(out / "Amodal" / f"{video}.npz", staged / "Amodal" / f"{video}.npz")
    assert os.path.samefile(selection[0].image_path,
                            staged / "JPEGImages" / video / selection[0].image_path.name)

    unselected = next(f for f in dataset.get_video(video).frames if f not in selection)
    pixels = unselected.read_mask()
    compact(out)
    bs.verify(out)
    assert not unselected.mask_path.exists()
    assert np.array_equal(unselected.read_mask(), pixels)
    assert all(f.mask_path.is_file() for f in selection)
    compact(out)  # idempotent
    unpack(out)
    bs.verify(out)
    assert unselected.mask_path.is_file()
    assert np.array_equal(unselected.read_mask(), pixels)

    exact = tmp_path / "exact"
    bs.materialize(out / "manifest.json", [ann], exact, workers=2)
    assert json.loads((exact / "manifest.json").read_text()) == manifest
    with open(tar_path, "rb") as stream:
        bs.extract_images(stream, exact, workers=2)
    bs.verify(exact)
    exact_frame = next(f for f in MoseDataset(exact).get_video(video).frames
                       if f.frame_id == unselected.frame_id)
    assert np.array_equal(exact_frame.read_mask(), pixels)


def test_extract_is_resumable_and_rejects_other_archives(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    frames = [{"frame_id": f"{i:06d}", "score": 0.1, "level": "low", "object_scores": {}} for i in range(3)]
    (out / "manifest.json").write_text(json.dumps({"videos": {"a": {"frames": frames}}}))
    tar_path = tmp_path / "images.tar"
    write_image_tar(tar_path, {"a": 3, "b": 2})
    with open(tar_path, "rb") as stream:
        bs.extract_images(stream, out, workers=1)
    target = out / "JPEGImages" / "a" / "000000.jpg"
    stamp = target.stat().st_mtime_ns
    with open(tar_path, "rb") as stream:
        bs.extract_images(stream, out, workers=1)
    assert target.stat().st_mtime_ns == stamp
    assert sorted(p.name for p in (out / "JPEGImages" / "a").iterdir()) == ["000000.jpg", "000001.jpg", "000002.jpg"]

    bad = tmp_path / "bad.tar"
    with tarfile.open(bad, "w", format=tarfile.USTAR_FORMAT) as tar:
        info = tarfile.TarInfo("notes.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    with open(bad, "rb") as stream, pytest.raises(ValueError):
        bs.extract_images(stream, out, workers=1)
