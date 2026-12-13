"""Plot SAIL-VOS teacher diagnostics and held-out student metrics."""

import argparse
import json
from math import isclose
from pathlib import Path

from matplotlib.figure import Figure

GROUPS = ("overall", "low", "medium", "high")
MODES = ("image", "video")
STUDENT_METRICS = {
    "iou": "mIoU",
    "boundary_f1": "Boundary F1",
}
TEACHER_METRICS = {
    "mean_iou": "mIoU",
    "boundary_f1": "Boundary F1",
    "coverage": "Positive-overlap coverage",
}


def plot_accuracy(title, scores, metrics, output):
    columns = len(metrics)
    figure = Figure(figsize=(4.8 * columns, 4), layout="constrained")
    axes = figure.subplots(1, columns)
    positions = range(len(GROUPS))
    bars = []
    for (metric, label), axis in zip(metrics.items(), axes):
        bars = []
        for mode, color, offset in zip(MODES, ("#0072B2", "#D55E00"), (-0.19, 0.19)):
            values = [scores[mode][group][metric] for group in GROUPS]
            bars.append(axis.bar(
                [position + offset for position in positions],
                [100 * value if value is not None else float("nan") for value in values],
                width=0.36, color=color, label=f"{mode.capitalize()} teacher",
            ))
            axis.bar_label(bars[-1], fmt="%.1f", padding=3)
        axis.set_xticks(positions, [group.capitalize() for group in GROUPS])
        axis.set(title=label, xlabel="Occlusion group", ylabel="Score (%)")
        axis.set_ylim(0, 100)
    figure.suptitle(title)
    figure.legend(handles=bars, loc="outside lower center", ncols=2)
    figure.savefig(output, dpi=200)


def plot_differences(teacher, student_scores, improvements, output):
    groups = GROUPS[1:]
    rows = range(len(groups))
    figure = Figure(figsize=(12, 4.6), layout="constrained")
    gains, components = figure.subplots(1, 2)

    for axis in (gains, components):
        axis.set_yticks(rows, [group.capitalize() for group in groups])
        axis.set_ylim(len(groups) - 0.5, -0.5)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="0.92")
        axis.axvline(0, color="0.5", linestyle="--", linewidth=1)
        axis.spines[["top", "right"]].set_visible(False)

    series = (
        ("Teacher (training set)", "#0072B2", "s", -0.13,
         [teacher[group]["video_minus_image"]["best_iou"] for group in groups]),
        ("Student (test set)", "#D55E00", "o", 0.13,
         [improvements[group]["iou"] for group in groups]),
    )
    for label, color, marker, offset, results in series:
        gains.plot([], [], marker=marker, color=color, linestyle="none", label=label)
        for row, result in zip(rows, results):
            y = row + offset
            interval = result["ci95_pp"]
            if interval is not None:
                gains.hlines(y, *interval, color=color, linewidth=2)
                gains.vlines(interval, y - 0.07, y + 0.07, color=color, linewidth=1.5)
            if result["delta_pp"] is not None:
                gains.plot(result["delta_pp"], y, marker=marker, color=color)
    gains.set(title="(a) Teacher and student mIoU gains",
              xlabel="mIoU gain = video mIoU − image mIoU (pp)\n"
                     "Pointwise 95% paired video-bootstrap intervals",
              ylabel="Occlusion group")
    gains.legend(loc="lower left", bbox_to_anchor=(0, 1.08), frameon=False)

    for row, group in zip(rows, groups):
        image, video = (student_scores[mode][group] for mode in MODES)
        p_image, p_video = (1 - scores["empty_mask"] for scores in (image, video))
        q_image = image["iou"] / p_image if p_image else 0
        q_video = video["iou"] / p_video if p_video else 0
        nonempty = 50 * (p_video - p_image) * (q_video + q_image)
        conditional = 50 * (q_video - q_image) * (p_video + p_image)
        if not isclose(nonempty + conditional, improvements[group]["iou"]["delta_pp"],
                       abs_tol=1e-8):
            raise ValueError(f"{group}: student contributions do not sum to the mIoU gain")

        left = nonempty if nonempty * conditional > 0 else 0
        for value, start, color, text_color, label in (
            (nonempty, 0, "#237980", "white", "Nonempty prediction rate"),
            (conditional, left, "#D6A345", "#222222", "IoU given a nonempty prediction"),
        ):
            components.barh(row, value, left=start, height=0.46, color=color,
                            label=label if row == 0 else None)
            if abs(value) >= 0.35:
                components.text(start + value / 2, row, f"{value:.2f}", ha="center",
                                va="center", color=text_color, fontweight="bold")
            else:
                components.text(start + value / 2, row - 0.26, f"{value:.2f}", ha="center",
                                va="bottom", color="#222222")
    components.margins(x=0.1)
    components.set(title="(b) Contribution to student mIoU gain",
                   xlabel="Contribution (percentage points)")
    components.legend(loc="lower left", bbox_to_anchor=(0, 1.08), frameon=False)
    figure.savefig(output, dpi=200)


def plot_matching_outcomes(overall, output):
    counts = overall["joint"]
    total = overall["count"]
    outcomes = (
        ("both", "Both teachers", "#416789"),
        ("video_only", "Video only", "#237980"),
        ("image_only", "Image only", "#B85B23"),
        ("neither", "Neither teacher", "#D7DCE2"),
    )
    if total <= 0 or sum(counts[key] for key, _, _ in outcomes) != total:
        raise ValueError("Teacher matching counts must sum to the training target count")

    figure = Figure(figsize=(10, 2.8), layout="constrained")
    axis = figure.subplots()
    left = 0
    for key, label, color in outcomes:
        count = counts[key]
        axis.barh(0, count, left=left, height=0.38, color=color,
                  edgecolor="white", linewidth=0.5,
                  label=f"{label}  {count:,} ({count / total:.2%})")
        left += count
    axis.set(title="Teacher training data coverage", xlabel="Training targets",
             yticks=[], xlim=(0, total), ylim=(-0.4, 0.4))
    figure.legend(loc="outside lower center", ncols=4, frameon=False)
    ticks = [total * step / 4 for step in range(5)]
    axis.set_xticks(ticks, [f"{tick:,.0f}" for tick in ticks])
    axis.spines[:].set_visible(False)
    axis.tick_params(axis="x", length=0)
    figure.savefig(output, dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", nargs="?", type=Path,
                        default=Path("eval_outputs/sailvos/summary.json"))
    parser.add_argument("--output-dir", type=Path, help="default: plots/ beside the summary")
    args = parser.parse_args()
    report = json.loads(args.summary.read_text(encoding="utf-8"))
    teacher = report.get("teacher_supervision")
    if teacher is None:
        parser.error("summary must include teacher_supervision")

    student_scores = {mode: report["accuracy"][f"student_{mode}"] for mode in MODES}
    teacher_scores = {mode: {group: teacher[group][mode] for group in GROUPS}
                      for mode in MODES}

    output = args.output_dir or args.summary.parent / "plots"
    output.mkdir(parents=True, exist_ok=True)
    plot_accuracy("Test set student performance", student_scores, STUDENT_METRICS,
                  output / "student_accuracy.png")
    plot_accuracy("Training-set teacher supervision", teacher_scores, TEACHER_METRICS,
                  output / "teacher_accuracy.png")
    plot_differences(teacher, student_scores, report["improvements"],
                     output / "video_image_differences.png")
    plot_matching_outcomes(teacher["overall"], output / "teacher_matching_outcomes.png")
    print(output)


if __name__ == "__main__":
    main()
