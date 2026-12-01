"""Aggregate per-instance held-out results and optionally compare full-clip benchmarks."""
import argparse
import json
from pathlib import Path

from .metrics import summarize

MODELS = ("teacher_image", "teacher_video", "student_pretrained", "student_image", "student_video")


def compare(paths):
    results, expected = {}, None
    teacher_matching = {}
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
        if name.startswith("teacher_") and protocol is not None:
            teacher_matching[name] = protocol
    required = set(MODELS) - {"student_pretrained"}
    if not required <= results.keys():
        raise ValueError(f"Missing models: {sorted(required - results.keys())}")
    improvements = {}
    for group in results["teacher_image"]:
        improvements[group] = {}
        for prefix in ("teacher", "student"):
            a = results[f"{prefix}_image"][group]["iou"]
            b = results[f"{prefix}_video"][group]["iou"]
            improvements[group][f"{prefix}_delta_iou"] = b - a if a is not None else None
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

    def fmt_accuracy(stats, metric):
        mean = fmt(stats[metric])
        std = stats.get(f"{metric}_std")
        return mean if std is None else f"{mean} ± {fmt(std)}"

    lines = ["# Held-out evaluation", "", "## Segmentation accuracy", "",
             "Scores are shown as mean ± sample standard deviation where available.", "",
             "| Model | mIoU | Boundary F1 | Low IoU | Medium IoU | High IoU |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        if name in report["accuracy"]:
            r = report["accuracy"][name]
            values = [fmt_accuracy(r["overall"], "iou"),
                      fmt_accuracy(r["overall"], "boundary_f1"),
                      *(fmt_accuracy(r[b], "iou") for b in ("low", "medium", "high"))]
            lines.append("| " + " | ".join([name, *values]) + " |")
    for name, protocol in report.get("teacher_matching", {}).items():
        lines += ["", f"`{name}` uses {protocol}."]
    lines += ["", "## IoU improvement (video minus image)", "",
              "| Occlusion | Teacher ΔIoU | Student ΔIoU |", "|---|---:|---:|"]
    for group, values in report["improvements"].items():
        lines.append(f"| {group} | {fmt(values['teacher_delta_iou'])} | {fmt(values['student_delta_iou'])} |")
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
