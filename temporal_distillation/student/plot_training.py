"""Plot validation IoU and training BCE for the two student runs."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", nargs="?", type=Path, default=Path("student_outputs/video"),
                        help="directory containing image/ and video/ run folders")
    parser.add_argument("--output", type=Path, help="figure path (default: RUN_ROOT/training_curves.png)")
    args = parser.parse_args()

    figure = Figure(figsize=(10, 4), layout="constrained")
    validation, training = figure.subplots(1, 2, sharex=True)
    for mode, color in (("image", "#0072B2"), ("video", "#D55E00")):
        path = args.run_root / mode / "metrics.jsonl"
        with path.open(encoding="utf-8") as log:
            rows = sorted((json.loads(line) for line in log if line.strip()),
                          key=lambda row: row["epoch"])
        if not rows:
            parser.error(f"no epoch metrics in {path}")

        epochs = [row["epoch"] for row in rows]
        validation.plot(epochs, [row["val_iou"] for row in rows], color=color,
                        label=f"{mode.capitalize()} teacher", linewidth=2)
        training.plot(epochs, [row["train_loss"] for row in rows], color=color, linewidth=2)
        best = max(rows, key=lambda row: row["val_iou"])
        validation.scatter(best["epoch"], best["val_iou"], s=55, color=color,
                           edgecolor="white", linewidth=1, zorder=3)

    validation.set(title="Validation mean IoU", ylabel="IoU")
    validation.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    validation.legend(title="Best epochs marked", frameon=False)
    training.set(title="Training loss", ylabel="Binary cross-entropy")
    training.set_ylim(bottom=0)
    for axis in (validation, training):
        axis.set_xlabel("Epoch")
        axis.grid(axis="y", alpha=0.25)
    validation.xaxis.set_major_locator(MaxNLocator(integer=True))

    output = args.output or args.run_root / "training_curves.png"
    figure.savefig(output, dpi=180)
    print(output)


if __name__ == "__main__":
    main()
