"""Plot paired video-minus-image IoU differences from an evaluation summary."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", nargs="?", type=Path,
                        default=Path("eval_outputs/scratch_2/summary.json"))
    parser.add_argument("--output", type=Path,
                        help="figure path (default: iou_deltas.png beside the summary)")
    args = parser.parse_args()

    improvements = json.loads(args.summary.read_text(encoding="utf-8"))["improvements"]
    groups = ("overall", "low", "medium", "high")
    rows = range(len(groups))
    figure = Figure(figsize=(8, 5), layout="constrained")
    ax = figure.subplots()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="0.9")
    ax.axvline(0, color="0.4", linestyle="--", linewidth=1)

    for mode, color, offset in (("teacher", "#2563EB", -0.16), ("student", "#D55E00", 0.16)):
        estimate_key = f"{mode}_delta_iou"
        interval_key = f"{estimate_key}_ci95"
        estimates, lower_errors, upper_errors = [], [], []
        for group in groups:
            result = improvements[group]
            interval = result.get(interval_key)
            estimate = result.get(estimate_key)
            if estimate is None or interval is None:
                parser.error(f"{args.summary}: missing {mode} estimate or interval for {group}")
            lower, upper = interval
            estimates.append(100 * estimate)
            lower_errors.append(100 * (estimate - lower))
            upper_errors.append(100 * (upper - estimate))

        ax.errorbar(estimates, [row + offset for row in rows],
                    xerr=[lower_errors, upper_errors], fmt="o", color=color,
                    capsize=4, elinewidth=2, label=mode.capitalize())

    ax.set_yticks(rows, ["Overall", "Low occlusion", "Medium occlusion", "High occlusion"])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xticks(range(-10, 9, 2))
    ax.set_xlabel("Video − image mean IoU (percentage points)")
    ax.set_title("Effect of temporal supervision on segmentation accuracy", pad=30)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)
    figure.savefig(args.output or args.summary.with_name("iou_deltas.png"), dpi=300)


if __name__ == "__main__":
    main()
