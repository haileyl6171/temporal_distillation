"""Summarize SAIL-VOS target-frame categories by split and occlusion level."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def main():
    manifest_dir = Path(__file__).resolve().parent / "manifests"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path,
                        default=manifest_dir / "sailvos_target_instances.json")
    parser.add_argument("--manifest", type=Path, default=manifest_dir / "sailvos.json")
    parser.add_argument("--output", type=Path,
                        default=manifest_dir / "sailvos_category_distribution.csv")
    args = parser.parse_args()

    targets = json.loads(args.targets.read_text(encoding="utf-8"))
    expected = json.loads(args.manifest.read_text(encoding="utf-8"))["split_counts"]
    splits = {"train": "train", "validation": "val", "eval": "test"}
    levels = ("low", "medium", "high")
    categories = sorted({target["text_prompt"] for target in targets})
    counts = Counter(
        (target["split"], target["level"], target["text_prompt"])
        for target in targets
    )

    rows = []
    for source_split, split in splits.items():
        for level in levels:
            total = sum(counts[source_split, level, category] for category in categories)
            if total != expected[source_split][level]:
                parser.error(f"{source_split}/{level}: expected "
                             f"{expected[source_split][level]} target frames, found {total}")
            for category in categories:
                count = counts[source_split, level, category]
                percent = 100 * count / total if total else 0
                rows.append((split, level, category, count, f"{percent:.4f}"))

    if sum(row[3] for row in rows) != len(targets):
        parser.error("target instances contain an unexpected split or occlusion level")

    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("split", "occlusion_level", "object_category", "target_frames",
                         "percent_within_split_level"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
