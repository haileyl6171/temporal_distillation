"""Aggregate per-instance held-out results and optionally compare full-clip benchmarks."""
import argparse
import json
import yaml
from collections import defaultdict
from pathlib import Path
from statistics import stdev

from .metrics import (BINS, DEFAULT_METRICS, FOREGROUND_METRICS, bootstrap_ci,
                      foreground_metrics, summarize, student_differences)

MODELS = ("teacher_image", "teacher_video", "student_pretrained", "student_image", "student_video")


def compare(paths, expected_population=None):
    expected = None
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
                or name not in MODELS or name in scores):
            raise ValueError(f"Invalid or duplicate results: {path}")
        if expected_population is not None and keys != expected_population:
            raise ValueError(f"Evaluation instances differ from fixed selection: {path}")
        if any(not 0 <= r[m] <= 1 for r in rows for m in ("iou", "boundary_f1")):
            raise ValueError(f"Invalid metric values: {path}")
        if expected is not None and keys != expected:
            raise ValueError(f"Evaluation instances or bins differ: {path}")
        expected = keys
        scores[name] = {(r["video"], r["frame"], r["gt_id"]): r for r in rows}
        if name.startswith("teacher_") and protocol is not None:
            teacher_matching[name] = protocol
    metrics = DEFAULT_METRICS
    students_only = set(scores) == {"student_image", "student_video"}
    if students_only:
        rows = [row for model in scores.values() for row in model.values()]
        fields = {"tp", "fp", "fn"}
        if any(fields.intersection(row) for row in rows):
            if not all(fields.issubset(row) for row in rows):
                raise ValueError("Both students must supply tp, fp and fn for every target")
            for row in rows:
                row.update(foreground_metrics(row))
            metrics += FOREGROUND_METRICS

    results = {name: summarize(list(model.values()), metrics) for name, model in scores.items()}
    if students_only:
        if any(level not in BINS for level in expected.values()):
            raise ValueError("Invalid student occlusion bins")
        return dict(accuracy=results, bootstrap=dict(seed=0, replicates=10000),
                    improvements=student_differences(scores["student_image"], scores["student_video"],
                                                     expected, metrics=metrics))
    required = set(MODELS) - {"student_pretrained"}
    if not required <= results.keys():
        raise ValueError(f"Missing models: {sorted(required - results.keys())}")
    improvements = {group: {} for group in ("overall", *BINS)}
    for prefix in ("teacher", "student"):
        image, video = scores[f"{prefix}_image"], scores[f"{prefix}_video"]
        deltas_by_bin = {group: [] for group in improvements}
        deltas_by_video = {group: defaultdict(list) for group in improvements}
        for key, bin_name in expected.items():
            delta = video[key]["iou"] - image[key]["iou"]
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

    def population(counts):
        return f"{counts['video_count']:,} videos / {counts['instance_count']:,} targets"

    if "bootstrap" in report:
        teacher = report.get("teacher_supervision")
        lines = ["# Held-out student comparison", ""]
        if teacher is not None:
            test = population(report["improvements"]["overall"])
            lines = ["# SAIL-VOS experiment summary", "", f"## Student performance on the held-out test set ({test})", "",
                     "Both students receive a single frame and a ground-truth box.", ""]
        lines += [
                 "Video-minus-image differences and their pointwise 95% intervals are in percentage points. "
                 "Intervals use 10,000 paired video resamples (seed 0), conditional on the checkpoints.", "",
                 "| Group | Instances | Videos | Valid draws | Image mIoU | Video mIoU | ΔmIoU (95% CI) | "
                 "Image BF1 | Video BF1 | ΔBF1 (95% CI) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for group, stats in report["improvements"].items():
            cells = [group, str(stats["instance_count"]), str(stats["video_count"]), str(stats["valid_replicates"])]
            for metric in ("iou", "boundary_f1"):
                for mode in ("image", "video"):
                    cells.append(fmt(report["accuracy"]["student_" + mode][group][metric]))
                cells.append(fmt(stats[metric]["delta_pp"]) + " " + fmt_ci(stats[metric]["ci95_pp"]))
            lines.append("| " + " | ".join(cells) + " |")
        if "foreground_recall" in report["improvements"]["overall"]:
            lines += ["", "## Foreground recovery on held-out targets", "",
                      "Each target has equal weight. Empty predictions score zero precision. "
                      "Predicted area is a percentage of ground-truth area and can exceed 100%.", "",
                      "| Group | Metric | Image (%) | Video (%) | Δ pp (95% CI) |",
                      "|---|---|---:|---:|---:|"]
            labels = {"empty_mask": "Empty-mask rate", "area_ratio": "Predicted/GT area",
                      "catastrophic_failure": "IoU < 0.1 rate", "iou": "mIoU"}
            for group, stats in report["improvements"].items():
                for metric in (*FOREGROUND_METRICS, "iou"):
                    label = labels.get(metric, metric.replace("_", " ").capitalize())
                    cells = [group, label]
                    for mode in ("image", "video"):
                        value = report["accuracy"]["student_" + mode][group][metric]
                        cells.append(fmt(None if value is None else 100 * value))
                    delta = stats[metric]
                    cells.append(fmt(delta["delta_pp"]) + " " + fmt_ci(delta["ci95_pp"]))
                    lines.append("| " + " | ".join(cells) + " |")
        if teacher is not None:
            train = population(teacher["overall"]["video_minus_image"])
            bootstrap = teacher["bootstrap"]
            lines += ["", f"## Teacher supervision on the training set ({train})", "",
                      "IoU and boundary F1 use the best-overlap mask and count misses as zero. "
                      "Coverage is the fraction of targets with positive overlap. Scores are fractions. "
                      f"Video-minus-image differences are in percentage points, with pointwise 95% intervals "
                      f"from {bootstrap['replicates']:,} paired training-video resamples (seed {bootstrap['seed']}).", "",
                      "| Group | Targets | Videos | Valid draws | Image IoU | Video IoU | ΔIoU (95% CI) | "
                      "Image BF1 | Video BF1 | ΔBF1 (95% CI) | Image coverage | Video coverage | Δcoverage (95% CI) |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for group in ("overall", *BINS):
                stats = teacher[group]
                paired = stats["video_minus_image"]
                cells = [group, str(stats["count"]), str(paired["video_count"]), str(paired["valid_replicates"])]
                for metric, delta in (("mean_iou", "best_iou"), ("boundary_f1", "boundary_f1"), ("coverage", "coverage")):
                    cells.extend(fmt(stats[mode][metric]) for mode in ("image", "video"))
                    cells.append(fmt(paired[delta]["delta_pp"]) + " " + fmt_ci(paired[delta]["ci95_pp"]))
                lines.append("| " + " | ".join(cells) + " |")
            lines += ["", "### Training target counts by detection outcome", "",
                      "| Group | Both found | Image only | Video only | Neither found |",
                      "|---|---:|---:|---:|---:|"]
            for group in ("overall", *BINS):
                joint = teacher[group]["joint"]
                cells = [group, *(str(joint[k]) for k in ("both", "image_only", "video_only", "neither"))]
                lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"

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


def teacher_summary(paths):
    """Score the saved training assignments using the same video draws as IoU."""
    from .metrics import boundary_f1, paired_video_bootstrap
    from .student.dataset import load_soft_predictions
    from .teacher import io_utils as io

    manifest = Path(paths["pairs"])
    stats = json.loads(manifest.with_name("train_target_diagnostics.json").read_text())
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    by_video = defaultdict(list)
    for row in records:
        by_video[row["video"]].append(row)
    for video, rows in by_video.items():
        for mode in ("image", "video"):
            pred = load_soft_predictions(paths["teacher_root"], mode, video)
            for row in rows:
                det = row[f"det_{mode}"]
                score = 0.0
                if det >= 0:
                    if pred.frame_names[pred.frame_idx[det]] != row["frame"]:
                        raise ValueError(f"Teacher assignment mismatch: {mode}/{video}/{det}")
                    ids = io.read_gt_ids(paths["data_root"], video, row["frame"])
                    gt = io.gt_masks(ids, row["gt_id"])[row["gt_id"]]
                    score = boundary_f1(pred.binary_masks([det])[0], gt)
                row[f"bf1_{mode}"] = score
            del pred
    for row in records:
        row["boundary_f1"] = row["bf1_video"] - row["bf1_image"]
    bootstrap = stats["bootstrap"]
    intervals = paired_video_bootstrap(records, ["boundary_f1"], bootstrap["replicates"], bootstrap["seed"])
    for group, paired in intervals.items():
        subset = [r for r in records if group == "overall" or r["bin"] == group]
        for mode in ("image", "video"):
            total = sum(r[f"bf1_{mode}"] for r in subset)
            stats[group][mode]["boundary_f1"] = total / len(subset) if subset else None
        stats[group]["video_minus_image"]["boundary_f1"] = paired["boundary_f1"]
    return stats


def verify_training(root):
    """Verify the paired runs and return their common training paths."""
    paired = []
    for mode in ("image", "video"):
        folder = Path(root) / mode
        config = yaml.safe_load((folder / "config.yaml").read_text())
        if config.pop("teacher_mode") != mode or config.get("sample_policy") != "all":
            raise ValueError(f"Unexpected training config: {folder}")
        config["paths"].pop("output_root")
        provenance = json.loads((folder / "provenance.json").read_text())
        orders = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        if [r["epoch"] for r in orders] != list(range(1, config["training"]["epochs"] + 1)):
            raise ValueError(f"Incomplete training history: {folder}")
        paired.append((config, provenance["manifest_sha256"], provenance["initial_decoder_sha256"],
                       [r["order_sha256"] for r in orders]))
    if paired[0] != paired[1]:
        raise ValueError("Student settings, manifests, initialization or sample orders differ")
    return config["paths"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--benchmarks", nargs="+", default=[])
    p.add_argument("--output", required=True)
    p.add_argument("--student-root", help="verify paired all-instance training runs")
    p.add_argument("--data-root", help="check results against the fixed eval selection")
    a = p.parse_args()
    expected = None
    if a.data_root:
        from .student.dataset import fixed_population, _manifest
        expected = fixed_population(_manifest(a.data_root), "eval")
    report = compare(a.results, expected)
    if a.student_root:
        paths = verify_training(a.student_root)
        if "bootstrap" in report:
            report["teacher_supervision"] = teacher_summary(paths)
    if a.benchmarks:
        report["efficiency"] = compare_benchmarks(a.benchmarks)
    text = json.dumps(report, indent=2, allow_nan=False)
    markdown = markdown_report(report)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(text + "\n")
    Path(a.output).with_suffix(".md").write_text(markdown)
    print(text)


if __name__ == "__main__":
    main()
