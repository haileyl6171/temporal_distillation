import json
import numpy as np
import pytest
import torch
from statistics import stdev
from temporal_distillation.metrics import boundary_f1, bootstrap_ci, foreground_metrics, score_masks
from temporal_distillation.benchmark import measure, summarize_benchmark
from temporal_distillation.compare import compare, markdown_report


def test_boundary_f1():
    mask = np.zeros((64, 64), bool)
    mask[10:30, 10:30] = True
    assert score_masks(mask, mask) == {'iou': 1.0, 'boundary_f1': 1.0}
    assert boundary_f1(mask, np.roll(mask, 1, axis=1)) == 1.0
    assert boundary_f1(mask, np.roll(mask, 30, axis=1)) == 0.0
    assert boundary_f1(np.zeros_like(mask), mask) == 0.0
    with pytest.raises(ValueError):
        boundary_f1(mask, mask[:10])


def test_aggregation_and_paired_deltas(tmp_path):
    paths = []
    for name, iou in (("teacher_image", .6), ("teacher_video", .8), ("student_image", .5), ("student_video", .6)):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps(dict(model=name, video="v", frame="f", gt_id=1, bin="high", iou=iou, boundary_f1=.7)) + "\n")
        paths.append(path)
    result = compare(paths)
    assert "| high | 1 | 1 | 0.2000 | — | 0.1000 | — |" in markdown_report(result)
    assert result["improvements"]["high"]["student_delta_iou_ci95"] is None
    assert result["improvements"]["low"]["video_count"] == 0
    assert result["improvements"]["overall"]["teacher_delta_iou"] == pytest.approx(.2)
    assert result["improvements"]["high"]["student_delta_iou"] == pytest.approx(.1)
    assert result["improvements"]["low"]["student_delta_iou"] is None
    for path in paths[:2]:
        row = json.loads(path.read_text())
        path.write_text(json.dumps(dict(row, matching_protocol="archived assignments")) + "\n")
    result = compare(paths)
    assert result["teacher_matching"] == dict.fromkeys(("teacher_image", "teacher_video"), "archived assignments")
    assert "`teacher_video` uses archived assignments." in markdown_report(result)
    row = json.loads(paths[-1].read_text())
    row["gt_id"] = 2
    paths[-1].write_text(json.dumps(row))
    with pytest.raises(ValueError, match="instances"):
        compare(paths)


def test_benchmark_math_and_cpu():
    result = measure(lambda: torch.ones(10), "cpu")
    assert result["seconds"] > 0 and result["peak_gpu_memory_mib"] is None
    result = summarize_benchmark([dict(frames=10, seconds=2, peak_gpu_memory_mib=4),
                                  dict(frames=20, seconds=3, peak_gpu_memory_mib=7)])
    assert result["fps"] == 6 and result["latency_ms_per_frame"] == pytest.approx(1000/6)
    assert result["peak_gpu_memory_mib"] == 7


def test_bootstrap_ci():
    assert bootstrap_ci({}) is None
    assert bootstrap_ci({"a": [.1, .2]}) is None
    assert bootstrap_ci({"a": [.2, .2], "b": [.2]}) == pytest.approx([.2, .2])
    groups = {"a": [0., 0., 0.], "b": [1.]}
    assert bootstrap_ci(groups) == [0., 1.]
    assert bootstrap_ci(groups, seed=7) == bootstrap_ci(dict(reversed(list(groups.items()))), seed=7)
    # With seed 1, one resample draws both videos once: instance mean = 1/4, not 1/2.
    assert bootstrap_ci(groups, n_boot=1, seed=1) == pytest.approx([.25, .25])


def test_comparison_bootstrap_report(tmp_path):
    paths = []
    for name, ious in (
        ("teacher_image", [.5, .5, .5]),
        ("teacher_video", [.5, .5, .8]),
        ("student_image", [.5, .5, .5]),
        ("student_video", [.4, .4, .7]),
    ):
        path = tmp_path / f"{name}.jsonl"
        rows = [dict(model=name, video=v, frame=str(i), gt_id=1, bin=b, iou=iou, boundary_f1=.7)
                for i, (v, b, iou) in enumerate(zip(("a", "a", "b"), ("high", "low", "high"), ious))]
        path.write_text("\n".join(json.dumps(r) for r in rows))
        paths.append(path)
    result = compare(paths)
    overall = result["improvements"]["overall"]
    assert overall["instance_count"] == 3 and overall["video_count"] == 2
    assert overall["teacher_delta_iou"] == pytest.approx(.1)
    assert overall["teacher_delta_iou_std"] == pytest.approx(stdev([0., 0., .3]))
    assert overall["teacher_delta_iou_ci95"] == pytest.approx([0., .3])
    assert overall["student_delta_iou_ci95"] == pytest.approx([-.1, .2])
    high = result["improvements"]["high"]
    assert high["instance_count"] == 2 and high["video_count"] == 2
    assert high["student_delta_iou"] == pytest.approx(.05)
    assert result["improvements"]["low"]["teacher_delta_iou_ci95"] is None
    assert "[0.0000, 0.3000]" in markdown_report(result)
    assert "[-0.1000, 0.2000]" in markdown_report(result)
    json.dumps(result, allow_nan=False)


def test_student_differences_common_draws():
    from temporal_distillation.metrics import student_differences
    bins = {("a", "0", 1): "low", ("a", "1", 1): "low", ("b", "0", 1): "high"}
    image = {k: dict(iou=0., boundary_f1=1.) for k in bins}
    video = {k: dict(iou=float(k[0] == "b"), boundary_f1=float(k[0] == "a")) for k in bins}
    stats = student_differences(image, video, bins, n_boot=1, seed=1)
    assert stats["overall"]["iou"]["ci95_pp"] == pytest.approx([100/3, 100/3])
    assert stats["overall"]["boundary_f1"]["ci95_pp"] == pytest.approx([-100/3, -100/3])
    assert stats["medium"]["valid_replicates"] == 0
    stats = student_differences(image, video, bins)
    assert stats["overall"]["iou"]["ci95_pp"] == [0, 100]
    assert 0 < stats["high"]["valid_replicates"] < 10000


@pytest.mark.parametrize("tp,fp,fn,precision,recall,ratio", [
    (2, 0, 0, 1, 1, 1),
    (0, 0, 2, 0, 0, 0),
    (1, 0, 1, 1, .5, .5),
    (2, 2, 0, .5, 1, 2),
    (0, 2, 2, 0, 0, 1),
    (1, 0, 9, 1, .1, .1),
])
def test_foreground_metrics(tp, fp, fn, precision, recall, ratio):
    stats = foreground_metrics(dict(tp=tp, fp=fp, fn=fn, iou=tp / (tp + fp + fn)))
    assert stats == dict(foreground_precision=precision, foreground_recall=recall,
                         area_ratio=ratio, empty_mask=float(tp + fp == 0),
                         catastrophic_failure=float(tp == 0))


@pytest.mark.parametrize("counts", [(0, 2, 0), (1, -1, 0), (1, None, 0)])
def test_invalid_counts(counts):
    with pytest.raises(ValueError, match="pixel counts"):
        foreground_metrics(dict(zip(("tp", "fp", "fn"), counts)))


def test_student_foreground_report(tmp_path):
    paths = [tmp_path / mode for mode in ("image", "video")]
    rows = [dict(model="student_" + path.name, video="v", frame="f", gt_id=1,
                 bin="low", iou=i, boundary_f1=i) for i, path in enumerate(paths)]
    for path, row in zip(paths, rows):
        path.write_text(json.dumps(row))
    original = compare(paths)
    assert "Foreground recovery" not in markdown_report(original)
    paths[0].write_text(json.dumps(dict(rows[0], tp=0, fp=0, fn=2)))
    for partial in ({}, {"tp": 2, "fp": 0}):
        paths[1].write_text(json.dumps(dict(rows[1], **partial)))
        with pytest.raises(ValueError, match="tp, fp and fn"):
            compare(paths)
    paths[1].write_text(json.dumps(dict(rows[1], tp=2, fp=0, fn=0)))
    report = compare(paths)
    assert "Foreground recovery" in markdown_report(report)
    for group in ("overall", "low"):
        stats = report["improvements"][group]
        assert stats["foreground_recall"] == dict(delta_pp=100, ci95_pp=[100, 100])
        for metric in ("iou", "boundary_f1"):
            assert stats[metric] == original["improvements"][group][metric]
