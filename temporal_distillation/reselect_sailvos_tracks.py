"""Select a single labeled GT track per existing SAIL-VOS video.

Keep video membership, split, frame sequences and exact split-level quotas.
Choose a track with as much per-video band coverage as possible (up to five
frames per band, or all available bands for videos without all three).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import random
import zipfile

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .build_sailvos import LEVELS, TARGETS, FRAMES_PER_VIDEO, level, verify, write_json
from .sailvos_labels import selected_targets, selected_target_prompts, save_json


def candidate_pools(manifest, labels):
    pools = {}
    for video, data in manifest["videos"].items():
        tracks = defaultdict(lambda: defaultdict(list))
        for frame in data["frames"]:
            for oid, score in frame["object_scores"].items():
                band = level(score)
                if band in LEVELS and labels[video][oid]["prompt"]:
                    tracks[oid][band].append(frame["frame_id"])
        pools[video] = {oid: {b: list(bands[b]) for b in LEVELS}
                        for oid, bands in tracks.items()
                        if sum(len(bands[b]) for b in LEVELS) >= FRAMES_PER_VIDEO}
    return pools


def solve_tracks(manifest, pools, targets=TARGETS, minimum=5):
    """Exactly balance global quotas, with one instance per existing video."""
    cols, rows, vals, lower, upper, ub = [], [], [], [], [], []
    assignment, splitvars, bandvars = {}, defaultdict(list), defaultdict(list)

    def var(bound):
        i = len(ub)
        ub.append(bound)
        return i

    def con(terms, low, high):
        r = len(lower)
        lower.append(low)
        upper.append(high)
        for i, val in terms:
            rows.append(r)
            cols.append(i)
            vals.append(val)

    for video, data in manifest["videos"].items():
        split = data["split"]
        objects = {oid: [len(bands[b]) for b in LEVELS] for oid, bands in pools[video].items()}
        if not objects:
            raise ValueError(f"No labeled track has 25 eligible frames in {video}")
        minband = min(minimum, max(min(c) for c in objects.values()))
        coverage = max(sum(x > 0 for x in c) for c in objects.values())
        # Deduplicate equivalent capacity vectors, then remove dominated choices.
        # Prefer the longer visible track when capacity vectors tie.
        by_capacity = {}
        for oid, c in sorted(objects.items(), key=lambda row: (-sum(row[1]), int(row[0]))):
            if min(c) >= minband and sum(x > 0 for x in c) == coverage:
                key = tuple(min(FRAMES_PER_VIDEO - 2 * minband, x) for x in c)
                by_capacity.setdefault(key, oid)
        opts = [(oid, c) for c, oid in by_capacity.items()
                if not any(c != d and all(a <= b for a, b in zip(c, d)) for d in by_capacity)]
        choices = []
        for oid, capacities in opts:
            chosen = var(1)
            amounts = [var(c) for c in capacities]
            choices.append(chosen)
            assignment[chosen] = (video, oid, amounts)
            splitvars[split].append((chosen, 1))
            for j, amount in enumerate(amounts):
                c = capacities[j]
                bandvars[split, j].append((amount, 1))
                con([(amount, 1), (chosen, -c)], -np.inf, 0)
                con([(amount, 1), (chosen, -max(minband, int(c > 0)))], 0, np.inf)
            con([(n, 1) for n in amounts] + [(chosen, -FRAMES_PER_VIDEO)], 0, 0)
        con([(x, 1) for x in choices], 1, 1)
    for split, (n, counts) in targets.items():
        con(splitvars[split], n, n)
        for j, count in enumerate(counts):
            con(bandvars[split, j], count, count)
    matrix = coo_matrix((vals, (rows, cols)), shape=(len(lower), len(ub))).tocsc()
    result = milp(np.zeros(len(ub)), integrality=np.ones(len(ub)), bounds=Bounds(0, ub),
                  constraints=LinearConstraint(matrix, lower, upper))
    if not result.success:
        raise ValueError(f"Exact consistent-track allocation infeasible: {result.message}")
    return {v: (oid, [round(result.x[n]) for n in amounts])
            for x, (v, oid, amounts) in assignment.items() if result.x[x] > .5}


def revised_manifest(old, labels, targets=TARGETS, minimum=5):
    pools = candidate_pools(old, labels)
    assignment = solve_tracks(old, pools, targets, minimum)
    manifest = copy.deepcopy(old)
    manifest["selection_protocol"] = "one_fixed_target_instance_per_video"
    manifest["score"] = "1 - visible_area / amodal_area for the fixed target object"
    manifest["selection_requires_text_prompt"] = True
    rng = random.Random(manifest["seed"])
    for video, data in manifest["videos"].items():
        oid, counts = assignment[video]
        data["target_object_id"] = int(oid)
        data["target_prompt"] = labels[video][oid]["prompt"]
        chosen = []
        for band, n in zip(LEVELS, counts):
            chosen += rng.sample(pools[video][oid][band], n)
        data["selected_frame_ids"] = sorted(chosen, key=int)
        data["target_band_counts"] = dict(zip(LEVELS, counts))
        for f in data["frames"]:
            score = f["object_scores"].get(oid)
            f["score"] = score
            f["level"] = ("invalid" if int(oid) in f.get("unscored_object_ids", [])
                          else level(score))
    validate_selection(manifest, labels, targets)
    return manifest


def validate_selection(manifest, labels, targets=TARGETS):
    rows = selected_targets(manifest, labels)
    for split, (n, counts) in targets.items():
        selected = [r for r in rows if r["split"] == split]
        if len({r["video_id"] for r in selected}) != n:
            raise ValueError(f"Incorrect video count in {split}")
        if tuple(Counter(r["level"] for r in selected)[b] for b in LEVELS) != tuple(counts):
            raise ValueError(f"Incorrect quotas in {split}")
    for video, data in manifest["videos"].items():
        vv = [r for r in rows if r["video_id"] == video]
        if len(vv) != FRAMES_PER_VIDEO or len({r["frame_id"] for r in vv}) != FRAMES_PER_VIDEO:
            raise ValueError(f"Incorrect frame count in {video}")
        if {r["target_object_id"] for r in vv} != {data["target_object_id"]}:
            raise ValueError(f"Changing target in {video}")
        if {r["text_prompt"] for r in vv} != {data["target_prompt"]} or not data["target_prompt"]:
            raise ValueError(f"Missing or changing prompt in {video}")
        if any(level(r["occlusion_score"]) != r["level"] or r["level"] not in LEVELS for r in vv):
            raise ValueError(f"Incorrect target occlusion in {video}")
    return rows


def repack_video(source, out, data):
    """Read each old PNG or ZIP member and write the new selected/packed layout."""
    out.mkdir(parents=True, exist_ok=True)
    chosen = {f + ".png" for f in data["selected_frame_ids"]}
    expected = {f["frame_id"] + ".png" for f in data["frames"]}
    destination = out / "unselected.zip"
    partial = out / "unselected.zip.partial"
    packed = source / "unselected.zip"
    from contextlib import nullcontext
    with (zipfile.ZipFile(packed) if packed.exists() else nullcontext()) as old_zip, \
         zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as new_zip:
        for name in sorted(expected):
            src = source / name
            payload = src.read_bytes() if src.is_file() else old_zip.read(name)
            if name in chosen:
                (out / name).write_bytes(payload)
            else:
                new_zip.writestr(name, payload)
    with zipfile.ZipFile(partial) as z:
        if set(z.namelist()) != expected - chosen or z.testzip() is not None:
            raise ValueError(f"Invalid packed mask archive: {partial}")
    partial.replace(destination)


def stage_revision(root, stage):
    root, stage = Path(root).resolve(), Path(stage).resolve()
    if stage == root or stage.exists():
        raise FileExistsError(stage)
    old = json.loads((root / "manifest.json").read_text())
    labels = json.loads((root / "object_labels.json").read_text())
    manifest = revised_manifest(old, labels)
    stage.mkdir(parents=True)
    for name in ("JPEGImages", "Amodal"):
        (stage / name).symlink_to(root / name, target_is_directory=True)
    for video, data in manifest["videos"].items():
        directory = data["annotation_directory"]
        repack_video(root / directory, stage / directory, data)
    write_json(stage / "manifest.json", manifest)
    save_json(stage / "object_labels.json", labels)
    save_json(stage / "target_instances.json", selected_targets(manifest, labels))
    save_json(stage / "prompts.json", selected_target_prompts(manifest, labels))
    verify(stage)
    rows = validate_selection(manifest, labels)
    print(f"Verified {len(rows):,} fixed-instance targets")
    print("Per-video band coverage:", dict(Counter(sum(x > 0 for x in d["target_band_counts"].values())
                                                   for d in manifest["videos"].values())))
    print("Minimum selected frames per band:", dict(Counter(min(d["target_band_counts"].values())
                                                          for d in manifest["videos"].values())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--stage", type=Path, required=True)
    args = p.parse_args()
    stage_revision(args.root, args.stage)


if __name__ == "__main__":
    main()
