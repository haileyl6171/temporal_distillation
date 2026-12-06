"""Plot overall teacher and student accuracy from an evaluation summary."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", nargs="?", type=Path,
                        default=Path("eval_outputs/scratch_2/summary.json"))
    parser.add_argument("--output", type=Path,
                        help="figure path (default: accuracy.png beside the summary)")
    args = parser.parse_args()

    accuracy = json.loads(args.summary.read_text(encoding="utf-8"))["accuracy"]
    groups = (("teacher", "iou"), ("teacher", "boundary_f1"),
              ("student", "iou"), ("student", "boundary_f1"))
    positions = range(len(groups))
    figure = Figure(figsize=(8, 5), layout="constrained")
    ax = figure.subplots()
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.9")

    for mode, color, offset in (("image", "#2563EB", -0.2), ("video", "#D55E00", 0.2)):
        scores = [100 * accuracy[f"{model}_{mode}"]["overall"][metric] for model, metric in groups]
        bars = ax.bar([position + offset for position in positions], scores,
                      width=0.37, color=color, label=mode.capitalize())
        ax.bar_label(bars, fmt="%.1f", padding=3)

    ax.set_xticks(positions, ["Teacher\nIoU", "Teacher\nBoundary F1",
                              "Student\nIoU", "Student\nBoundary F1"])
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.tick_params(length=0)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False)
    figure.savefig(args.output or args.summary.with_name("accuracy.png"), dpi=300)


if __name__ == "__main__":
    main()
