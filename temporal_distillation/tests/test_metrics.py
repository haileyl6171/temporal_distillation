import json
import numpy as np
import pytest
import torch
from temporal_distillation.metrics import boundary_f1, score_masks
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
    assert "| high | 0.2000 | 0.1000 |" in markdown_report(result)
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
