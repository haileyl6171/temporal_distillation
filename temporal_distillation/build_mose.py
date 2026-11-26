"""Prepare the stratified MOSE v1 subset used for the SAM 3 comparison."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import random
import shutil
import subprocess
from uuid import uuid4
import zipfile

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

if __package__:
    from .mose_pilot import LEVELS, REVISED_CUTOFFS, frame_key, inventory, open_tar, revised_level, score_video, stage_videos
else:
    from mose_pilot import LEVELS, REVISED_CUTOFFS, frame_key, inventory, open_tar, revised_level, score_video, stage_videos


DATA = Path(__file__).resolve().parent / "data"
PILOT_REVIEW = DATA / "occlusion_pilot_revised" / "review.json"
COMMITTED_PILOT = DATA.parent / "manifests" / "pilot.json"
FRAMES_PER_VIDEO = 25
TARGETS = {
    "train": (80, (667, 666, 667)),
    "validation": (20, (167, 166, 167)),
    "eval": (40, (333, 334, 333)),
}


def release_frames(source):
    with zipfile.ZipFile(source) as release:
        manifest = json.loads(release.read("MOSE_release/meta_train.json"))
    return {
        video_id: sorted((Path(name).stem for name in video["frames"]), key=int)
        for video_id, video in manifest["videos"].items()
    }


def score_annotated_video(task):
    annotation_dir, video, stems = task
    found = {p.stem for p in (annotation_dir / video).glob("*.png") if p.stem.isdecimal()}
    if found != set(stems):
        raise ValueError(f"Annotation stems differ from source inventory for {video}")
    paths = {("Annotations", video, stem): annotation_dir / video / f"{stem}.png" for stem in stems}
    return video, [
        {"frame_id": frame.stem, "score": frame.score, "level": revised_level(frame.score),
         "object_scores": frame.scores}
        for frame in score_video(video, stems, paths)
    ]


def score_annotations(annotation_dir, video_frames, workers):
    jobs = ((annotation_dir, video, stems) for video, stems in sorted(video_frames.items()))
    records = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for video, frames in pool.map(score_annotated_video, jobs, chunksize=4):
            records[video] = frames
            if len(records) % 100 == 0:
                print(f"Scored {len(records)}/{len(video_frames)} videos", flush=True)
    return records


def write_json(path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, separators=(",", ":"))


def score_release(source, annotation_dir, checkpoint, workers):
    video_frames = release_frames(source)
    records = score_annotations(annotation_dir, video_frames, workers)
    partial = checkpoint.with_suffix(".partial")
    write_json(partial, {"cutoffs": REVISED_CUTOFFS, "videos": records})
    partial.replace(checkpoint)
    print(f"Scored {sum(map(len, records.values())):,} frames in {len(records):,} videos", flush=True)


def solve_allocation(capacities, pilot, initial, targets, *, fixed, exact, seed):
    cost, upper, integral = [], [], []
    rows, columns, entries, lower, ceiling = [], [], [], [], []
    rng = random.Random(seed)

    def variable(limit, objective=0, integer=True):
        index = len(cost)
        cost.append(objective)
        upper.append(limit)
        integral.append(int(integer))
        return index

    def constraint(terms, low, high):
        for col, value in terms:
            rows.append(len(lower))
            columns.append(col)
            entries.append(value)
        lower.append(low)
        ceiling.append(high)

    split_videos, split_levels = defaultdict(list), defaultdict(list)
    assignments = {}
    # Keep the sum of all tie-break costs below one frame of holdout imbalance.
    tie_scale = 1 / (4 * len(capacities) * len(targets))
    for video, counts in capacities.items():
        video_choices = []
        for split in targets:
            if (split != "train" and video in pilot) or (fixed and initial.get(video) != split):
                continue
            prefer_initial = int(initial.get(video) != split)
            chosen = variable(1, (prefer_initial + rng.random() / len(capacities)) * tie_scale)
            amounts = []
            for level, count in enumerate(counts):
                amount = variable(min(count, FRAMES_PER_VIDEO))
                amounts.append(amount)
                split_levels[split, level].append((amount, 1))
            constraint([(i, 1) for i in amounts] + [(chosen, -FRAMES_PER_VIDEO)], 0, 0)
            split_videos[split].append((chosen, 1))
            video_choices.append((chosen, 1))
            assignments[video, split] = chosen, amounts
        if video_choices:
            constraint(video_choices, 0, 1)

    for split, (video_count, totals) in targets.items():
        constraint(split_videos[split], video_count, video_count)
        for level, total in enumerate(totals):
            terms = split_levels[split, level]
            if not exact and split != "train":
                terms = terms + [(variable(np.inf, 1, False), 1), (variable(np.inf, 1, False), -1)]
            constraint(terms, total, total)

    matrix = coo_matrix((entries, (rows, columns)), shape=(len(lower), len(cost))).tocsc()
    result = milp(cost, integrality=integral, bounds=Bounds(0, upper),
                  constraints=LinearConstraint(matrix, lower, ceiling))
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(f"Split allocation failed: {result.message}")
    return {
        video: (split, [round(result.x[i]) for i in amounts])
        for (video, split), (chosen, amounts) in assignments.items()
        if result.x[chosen] > 0.5
    }


def stratify(records, pilot, seed, targets=TARGETS):
    rng = random.Random(seed)
    pools = {
        video: {level: [f for f in frames if f["level"] == level] for level in LEVELS}
        for video, frames in records.items()
    }
    capacities = {
        video: [len(pools[video][level]) for level in LEVELS]
        for video in sorted(pools) if sum(map(len, pools[video].values())) >= FRAMES_PER_VIDEO
    }
    if len(capacities) < sum(count for count, _ in targets.values()):
        raise ValueError(f"Only {len(capacities)} videos have 25 frames in the revised bands")
    order = list(capacities)
    rng.shuffle(order)
    initial = {}
    for split, (count, _) in targets.items():
        candidates = [v for v in order if v not in initial and (split == "train" or v not in pilot)]
        initial.update((video, split) for video in candidates[:count])
    allocation = solve_allocation(capacities, pilot, initial, targets, fixed=True, exact=True, seed=seed)
    if allocation is None:
        allocation = solve_allocation(capacities, pilot, initial, targets, fixed=False, exact=False, seed=seed)
    if allocation is None:
        available = dict(zip(LEVELS, map(sum, zip(*capacities.values()))))
        raise ValueError(f"Cannot satisfy required split sizes and training quotas. Eligible frame counts: {available}")
    selected = {}
    for video, (split, amounts) in sorted(allocation.items()):
        ids = sorted(
            (frame["frame_id"] for level, n in zip(LEVELS, amounts) for frame in rng.sample(pools[video][level], n)),
            key=int,
        )
        selected[video] = (split, ids)
    return selected


def build_manifest(records, selected, pilot, seed, targets=TARGETS):
    summaries = {split: Counter() for split in targets}
    videos = {}
    for video, (split, ids) in selected.items():
        if split != "train" and video in pilot:
            raise ValueError(f"Pilot video {video} leaked into the {split} split")
        if len(ids) != FRAMES_PER_VIDEO or len(set(ids)) != FRAMES_PER_VIDEO:
            raise ValueError(f"Invalid selection size for {video}")
        frames = records[video]
        levels_by_id = {frame["frame_id"]: frame["level"] for frame in frames}
        levels = Counter(levels_by_id[i] for i in ids)
        if set(levels) - set(LEVELS):
            raise ValueError(f"Selection contains unclassified frames for {video}")
        summaries[split].update(levels)
        videos[video] = {
            "split": split,
            "jpeg_directory": f"JPEGImages/{video}",
            "annotation_directory": f"Annotations/{video}",
            "selected_frame_ids": ids,
            "frames": frames,
        }
    for split, (count, totals) in targets.items():
        actual = sum(v["split"] == split for v in videos.values())
        if actual != count:
            raise ValueError(f"{split} has {actual} videos, expected {count}")
        if split == "train" and tuple(summaries[split][level] for level in LEVELS) != totals:
            raise ValueError(f"Training quotas differ from target: {summaries[split]}")
    return {
        "version": 1, "seed": seed, "band_cutoffs": REVISED_CUTOFFS,
        "pilot_video_ids": sorted(pilot),
        "split_counts": {split: dict((level, counts[level]) for level in LEVELS) for split, counts in summaries.items()},
        "videos": videos,
    }


def extract_release(source, destination, *, image_list=None):
    # Windows tar supports both the outer ZIP and the streamed inner tar.gz.
    tar = shutil.which("tar.exe")
    if tar is None:
        return False
    selection = ["train/Annotations"] if image_list is None else ["-T", str(image_list)]
    with subprocess.Popen([tar, "-xOf", str(source), "MOSE_release/train.tar.gz"],
                          stdout=subprocess.PIPE) as outer:
        with outer.stdout:
            subprocess.run([tar, "-xf", "-", "-C", str(destination), "--exclude=*/._*",
                            "--exclude=*.DS_Store", *selection], stdin=outer.stdout, check=True)
        if outer.wait():
            raise RuntimeError("The MOSE ZIP stream failed")
    return True


def score_source(source, staging, workers):
    if source.is_dir():
        directory = source / "train" if (source / "train" / "Annotations").is_dir() else source
        return score_annotations(directory / "Annotations", inventory(source), workers), directory / "Annotations"
    if zipfile.is_zipfile(source) and extract_release(source, staging):
        annotations = staging / "train" / "Annotations"
        return score_annotations(annotations, release_frames(source), workers), annotations
    frames = inventory(source)
    annotations = staging / "Annotations"
    with open_tar(source) as archive:
        for entry in archive:
            key = frame_key(entry.name) if entry.isfile() else None
            if key is None or key[0] != "Annotations" or key[1] not in frames:
                continue
            _, video, stem = key
            path = annotations / video / f"{stem}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(entry) as stream, path.open("wb") as output:
                shutil.copyfileobj(stream, output)
    return score_annotations(annotations, frames, workers), annotations


def materialize(source, package, staging, annotations, manifest):
    frames = {
        video: [frame["frame_id"] for frame in record["frames"]]
        for video, record in manifest["videos"].items()
    }
    jpeg_root = None
    if source.is_dir():
        directory = source / "train" if (source / "train" / "JPEGImages").is_dir() else source
        jpeg_root = directory / "JPEGImages"
    elif zipfile.is_zipfile(source):
        members = staging / "selected_jpegs.txt"
        members.write_text("".join(f"train/JPEGImages/{video}\n" for video in frames), encoding="ascii")
        if extract_release(source, staging, image_list=members):
            jpeg_root = staging / "train" / "JPEGImages"
    if jpeg_root is None:
        stage_videos(source, staging, frames)
        jpeg_root = staging / "JPEGImages"

    for video, ids in frames.items():
        for kind, root, ext in (("JPEGImages", jpeg_root, "jpg"), ("Annotations", annotations, "png")):
            destination = package / kind / video
            destination.mkdir(parents=True)
            for stem in ids:
                filename = f"{stem}.{ext}"
                shutil.copyfile(root / video / filename, destination / filename)


@contextmanager
def build_directory(parent):
    parent = parent.resolve()
    # On Windows, TemporaryDirectory uses a private ACL that survives a rename.
    # Create the staging tree with the same inherited permissions as the final output.
    staging = parent / f".mose-build-{uuid4().hex}"
    staging.mkdir()
    try:
        yield staging
    finally:
        if staging.resolve() != staging or not staging.is_relative_to(parent):
            raise RuntimeError(f"Unexpected MOSE staging path: {staging}")
        shutil.rmtree(staging)


def prepare(source, output, prior_review, seed, workers, checkpoint=None, annotations=None):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pilot = set(json.loads(prior_review.read_text(encoding="utf-8"))["reviewed_video_ids"])
    with build_directory(output.parent) as staging:
        if checkpoint is None:
            records, annotations = score_source(source, staging, workers)
        else:
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            if saved["cutoffs"] != list(REVISED_CUTOFFS):
                raise ValueError("Score checkpoint uses different bands")
            records = saved["videos"]
            if any([f["frame_id"] for f in records[v]] != ids for v, ids in release_frames(source).items()):
                raise ValueError("Score checkpoint differs from release metadata")
        print(f"Allocating splits from {len(records):,} scored videos", flush=True)
        selected = stratify(records, pilot, seed)
        manifest = build_manifest(records, selected, pilot, seed)
        print(f"Extracting selected videos · {manifest['split_counts']}", flush=True)
        package = staging / "dataset"
        package.mkdir()
        materialize(source, package, staging, annotations, manifest)
        write_json(package / "manifest.json", manifest)
        if output.exists():
            raise FileExistsError(output)
        package.rename(output)
    print(f"Published dataset: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    score = subcommands.add_parser("score-release", help="Score extracted masks from the official ZIP")
    score.add_argument("source", type=Path)
    score.add_argument("annotations", type=Path)
    score.add_argument("checkpoint", type=Path)
    score.add_argument("--workers", type=int, default=6)
    build = subcommands.add_parser("prepare", help="Build the disjoint training, validation, and eval splits")
    build.add_argument("source", type=Path)
    build.add_argument("--output", type=Path, default=DATA / "mosev1")
    build.add_argument("--pilot", type=Path, default=COMMITTED_PILOT if COMMITTED_PILOT.is_file() else PILOT_REVIEW)
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--workers", type=int, default=6)
    build.add_argument("--checkpoint", type=Path)
    build.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    if args.command == "score-release":
        score_release(args.source, args.annotations, args.checkpoint, args.workers)
    else:
        if bool(args.checkpoint) != bool(args.annotations):
            parser.error("--checkpoint and --annotations must be supplied together")
        prepare(args.source, args.output, args.pilot, args.seed, args.workers, args.checkpoint, args.annotations)


if __name__ == "__main__":
    main()
