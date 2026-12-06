"""Aggregate per-instance held-out results and optionally compare full-clip benchmarks."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import stdev

from .metrics import BINS, bootstrap_ci, summarize

MODELS = ("teacher_image", "teacher_video", "student_pretrained", "student_image", "student_video")


def compare(paths):
    results, expected = {}, None
    teacher_matching = {}
    scores = {}
    for path in paths:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        if not rows:
            raise ValueError(f"Empty results: {path}")
        name = rows[0]["model"]
        protocol = rows[0].get("matching_protocol")
        keys = {(r["video"], r["frame"], r["gt_id"]): r["bin"] for r in rows}
        if (len(keys) != len(rows)
                or any(r["model"] != name or r.get("matching_protocol") != protocol for r in rows)
                or name not in MODELS or name in results):
            raise ValueError(f"Invalid or duplicate results: {path}")
        if expected is not None and keys != expected:
            raise ValueError(f"Evaluation instances or bins differ: {path}")
        expected = keys
        results[name] = summarize(rows)
        scores[name] = {(r["video"], r["frame"], r["gt_id"]): r["iou"] for r in rows}
        if name.startswith("teacher_") and protocol is not None:
            teacher_matching[name] = protocol
    required = set(MODELS) - {"student_pretrained"}
    if not required <= results.keys():
        raise ValueError(f"Missing models: {sorted(required - results.keys())}")
    improvements = {group: {} for group in ("overall", *BINS)}
    for prefix in ("teacher", "student"):
        image, video = scores[f"{prefix}_image"], scores[f"{prefix}_video"]
        deltas_by_bin = {group: [] for group in improvements}
        deltas_by_video = {group: defaultdict(list) for group in improvements}
        for key, bin_name in expected.items():
            delta = video[key] - image[key]
            deltas_by_bin["overall"].append(delta)
            deltas_by_video["overall"][key[0]].append(delta)
            if bin_name in BINS:
                deltas_by_bin[bin_name].append(delta)
                deltas_by_video[bin_name][key[0]].append(delta)
        for group, deltas in deltas_by_bin.items():
            a = results[f"{prefix}_image"][group]["iou"]
            b = results[f"{prefix}_video"][group]["iou"]
            improvements[group][f"{prefix}_delta_iou"] = b - a if a is not None else None
            improvements[group][f"{prefix}_delta_iou_std"] = stdev(deltas) if len(deltas) > 1 else None
            improvements[group][f"{prefix}_delta_iou_ci95"] = bootstrap_ci(deltas_by_video[group])
            improvements[group]["instance_count"] = len(deltas)
            improvements[group]["video_count"] = len(deltas_by_video[group])
    report = dict(accuracy=results, improvements=improvements)
    if teacher_matching:
        report["teacher_matching"] = teacher_matching
    return report


def compare_benchmarks(paths):
    reports, expected = {}, None
    for path in paths:
        r = json.loads(Path(path).read_text())
        signature = (r["gpu"], sorted((v["video"], v["frames"]) for v in r["videos"]))
        if expected is not None and signature != expected:
            raise ValueError("Benchmarks must use the same GPU model and full video sequences")
        expected = signature
        if r["model"] in reports:
            raise ValueError(f"Duplicate benchmark: {r['model']}")
        reports[r["model"]] = {k: r[k] for k in ("gpu", "precision", "frames", "latency_ms_per_frame", "fps", "peak_gpu_memory_mib")}
    return reports


def markdown_report(report):
    def fmt(value):
        return "—" if value is None else f"{value:.4f}"

    def fmt_mean_std(stats, metric):
        mean = fmt(stats[metric])
        std = stats.get(f"{metric}_std")
        return mean if std is None else f"{mean} ± {fmt(std)}"

    def fmt_ci(bounds):
        return "—" if bounds is None else f"[{fmt(bounds[0])}, {fmt(bounds[1])}]"

    lines = ["# Held-out evaluation", "", "## Segmentation accuracy", "",
             "Scores are shown as mean ± sample standard deviation where available.", "",
             "| Model | mIoU | Boundary F1 | Low IoU | Medium IoU | High IoU |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        if name in report["accuracy"]:
            r = report["accuracy"][name]
            values = [fmt_mean_std(r["overall"], "iou"),
                      fmt_mean_std(r["overall"], "boundary_f1"),
                      *(fmt_mean_std(r[b], "iou") for b in ("low", "medium", "high"))]
            lines.append("| " + " | ".join([name, *values]) + " |")
    for name, protocol in report.get("teacher_matching", {}).items():
        lines += ["", f"`{name}` uses {protocol}."]
    lines += ["", "## IoU improvement (video minus image)", "",
              "Gains are shown as mean ± sample standard deviation of paired IoU differences.", "",
              "95% confidence intervals use 10,000 paired video-level bootstrap resamples "
              "(instance-weighted mean, seed 42); groups with fewer than two videos have no interval. "
              "Intervals are pointwise and conditional on the evaluated checkpoints.", "",
              "| Occlusion | Instances | Videos | Teacher ΔIoU | Teacher 95% CI | Student ΔIoU | Student 95% CI |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for group, values in report["improvements"].items():
        lines.append(f"| {group} | {values.get('instance_count', '—')} | {values.get('video_count', '—')} | "
                     f"{fmt_mean_std(values, 'teacher_delta_iou')} | {fmt_ci(values.get('teacher_delta_iou_ci95'))} | "
                     f"{fmt_mean_std(values, 'student_delta_iou')} | {fmt_ci(values.get('student_delta_iou_ci95'))} |")
    if "efficiency" in report:
        lines += ["", "## Full-clip pipeline efficiency", "",
                  "| Model | ms/frame | FPS | Peak allocated GPU MiB |", "|---|---:|---:|---:|"]
        for name, values in report["efficiency"].items():
            lines.append("| " + " | ".join([name, *(fmt(values[k]) for k in
                         ("latency_ms_per_frame", "fps", "peak_gpu_memory_mib"))]) + " |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--benchmarks", nargs="+", default=[])
    p.add_argument("--output", required=True)
    a = p.parse_args()
    report = compare(a.results)
    if a.benchmarks:
        report["efficiency"] = compare_benchmarks(a.benchmarks)
    text = json.dumps(report, indent=2, allow_nan=False)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(text + "\n")
    Path(a.output).with_suffix(".md").write_text(markdown_report(report))
    print(text)


if __name__ == "__main__":
    main()
