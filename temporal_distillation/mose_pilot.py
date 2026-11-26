"""Generate a visual review of the MOSE v1 mask-area occlusion score."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from html import escape
from pathlib import Path, PurePosixPath
import json
import random
import shutil
import tarfile
import tempfile
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


KINDS = {"JPEGImages": ".jpg", "Annotations": ".png"}
LEVELS = ("low", "medium", "high")
REVISED_CUTOFFS = (0.2, 0.4, 0.6)


def revised_level(score):
    if score is None:
        return "empty"
    for level, upper in zip(LEVELS, REVISED_CUTOFFS):
        if score < upper:
            return level
    return "outside"


@dataclass
class Frame:
    video: str
    stem: str
    areas: dict[int, int]
    scores: dict[int, float]

    @property
    def score(self):
        return max(self.scores.values(), default=None)

    @property
    def object_id(self):
        return max(sorted(self.scores), key=self.scores.__getitem__)

    @property
    def level(self):
        return LEVELS[sum(self.score >= cutoff for cutoff in (1 / 3, 2 / 3))]


def frame_key(name):
    parts = PurePosixPath(name).parts
    if len(parts) < 3 or "__MACOSX" in parts or "valid" in parts or "test" in parts:
        return None
    kind, video, filename = parts[-3:]
    path = PurePosixPath(filename)
    if (KINDS.get(kind) == path.suffix.lower() and path.stem.isascii()
            and path.stem.isdecimal() and video not in (".", "..")
            and all(c.isascii() and (c.isalnum() or c in "_-") for c in video)):
        return kind, video, path.stem


@contextmanager
def open_tar(source):
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as release:
            entry, = [name for name in release.namelist() if name.endswith("/train.tar.gz")]
            with release.open(entry) as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
                yield archive
    else:
        with tarfile.open(source, mode="r|*") as archive:
            yield archive


def directory_index(source):
    if (source / "train" / "Annotations").is_dir():
        source = source / "train"
    return {
        key: path
        for kind in KINDS
        for path in (source / kind).glob("*/*")
        if path.is_file() and (key := frame_key(path.relative_to(source).as_posix()))
    }


def inventory(source):
    if source.is_dir():
        keys = directory_index(source)
    else:
        with open_tar(source) as archive:
            keys = {key for entry in archive if entry.isfile() and (key := frame_key(entry.name))}
    grouped = defaultdict(lambda: defaultdict(set))
    for kind, video, stem in keys:
        grouped[video][kind].add(stem)
    return {
        video: sorted(files["Annotations"], key=int)
        for video, files in grouped.items()
        if len(files["Annotations"]) >= 25 and files["Annotations"] == files["JPEGImages"]
    }


def stage_videos(source, staging, selected):
    if source.is_dir():
        return {key: path for key, path in directory_index(source).items() if key[1] in selected}
    paths = {}
    expected = 2 * sum(map(len, selected.values()))
    with open_tar(source) as archive:
        for entry in archive:
            key = frame_key(entry.name) if entry.isfile() else None
            if key is None or key[1] not in selected:
                continue
            kind, video, stem = key
            path = staging / kind / video / (stem + KINDS[kind])
            if key in paths:
                raise ValueError(f"Duplicate archive entry for {key}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(entry) as stream, path.open("wb") as output:
                shutil.copyfileobj(stream, output)
            paths[key] = path
            if len(paths) == expected:
                break
    if len(paths) != expected:
        raise ValueError(f"Expected {expected} pilot archive members, found {len(paths)}")
    return paths


def score_video(video, stems, paths):
    areas_by_object = defaultdict(list)
    frames = []
    for stem in stems:
        with Image.open(paths["Annotations", video, stem]) as mask:
            if mask.mode not in ("P", "L", "I", "I;16"):
                raise ValueError(f"Expected integer mask labels for {video}/{stem}, got {mask.mode}")
            counts = mask.histogram() if mask.mode in ("P", "L") else np.bincount(np.asarray(mask).ravel())
        areas = {i: int(area) for i, area in enumerate(counts) if i and area}
        for object_id, area in areas.items():
            areas_by_object[object_id].append(area)
        frames.append(Frame(video, stem, areas, {}))
    baselines = {i: float(np.percentile(areas, 95)) for i, areas in areas_by_object.items()}
    for frame in frames:
        frame.scores.update({i: 1 - min(1, area / baselines[i]) for i, area in frame.areas.items()})
    return frames


def choose_examples(frames, rng):
    rated = [frame for frame in frames if frame.scores]
    rng.shuffle(rated)
    chosen = {}

    def add(frame, note):
        chosen[(frame.video, frame.stem)] = (frame, note)

    for level in LEVELS:
        seen = set()
        pool = [frame for frame in rated if frame.level == level]
        diverse = []
        for frame in pool:
            if frame.video not in seen:
                diverse.append(frame)
                seen.add(frame.video)
        diverse_keys = {(frame.video, frame.stem) for frame in diverse}
        diverse.extend(frame for frame in pool if (frame.video, frame.stem) not in diverse_keys)
        for frame in diverse[:5]:
            add(frame, f"{level.title()} example")

    for cutoff in (1 / 3, 2 / 3):
        remaining = [frame for frame in rated if (frame.video, frame.stem) not in chosen]
        if remaining:
            add(min(remaining, key=lambda frame: abs(frame.score - cutoff)),
                f"Near the {cutoff:.2f} cutoff")

    tracks = defaultdict(list)
    for frame in rated:
        for object_id in frame.areas:
            tracks[frame.video, object_id].append(frame)
    contrasts = []
    for (_, object_id), track in tracks.items():
        small = min(track, key=lambda frame: frame.areas[object_id])
        large = max(track, key=lambda frame: frame.areas[object_id])
        if (small.video, small.stem) not in chosen and (large.video, large.stem) not in chosen:
            contrasts.append((large.areas[object_id] / small.areas[object_id], object_id, small, large))
    if contrasts:
        ratio, object_id, small, large = max(contrasts, key=lambda contrast: contrast[0])
        if ratio > 1:
            add(small, f"Object {object_id} size comparison: {ratio:.1f}× smaller than frame {large.stem}")
            add(large, f"Object {object_id} size comparison: {ratio:.1f}× larger than frame {small.stem}")
    for frame in rated:
        if len(chosen) == 20:
            break
        if (frame.video, frame.stem) not in chosen:
            add(frame, "Additional example")
    return list(chosen.values())


def render_example(frame, paths, destination):
    with Image.open(paths["JPEGImages", frame.video, frame.stem]) as source:
        original = source.convert("RGB")
    with Image.open(paths["Annotations", frame.video, frame.stem]) as source:
        labels = np.asarray(source)
    if labels.shape != (original.height, original.width):
        raise ValueError(f"Image and mask dimensions differ for {frame.video}/{frame.stem}")
    original.thumbnail((800, 500))
    overlay = original.copy()
    colors = ((83, 203, 255), (181, 130, 246), (82, 223, 171), (246, 145, 211))
    for position, object_id in enumerate(sorted(frame.scores)):
        color = (255, 176, 41) if object_id == frame.object_id else colors[position % len(colors)]
        mask = Image.fromarray(np.uint8(labels == object_id) * 255)
        mask = mask.resize(original.size, Image.Resampling.NEAREST)
        overlay.paste(color, mask=mask.point(lambda value: value * 0.32))
        if object_id == frame.object_id:
            boundary = mask.filter(ImageFilter.FIND_EDGES)
            overlay.paste(color, mask=boundary)
    composite = Image.new("RGB", (original.width * 2 + 12, original.height + 24), "#181c25")
    composite.paste(original, (0, 24))
    composite.paste(overlay, (original.width + 12, 24))
    draw = ImageDraw.Draw(composite)
    draw.text((8, 6), "Original", fill="white")
    draw.text((original.width + 20, 6), "Masks (rating object in orange)", fill="white")
    composite.save(destination, quality=90)


def choose_revised_examples(frames, prior, rng):
    fresh = [f for f in frames if (f.video, f.stem) not in prior and f.score is not None]
    rng.shuffle(fresh)
    used_by_video = Counter()
    examples = []

    def pick(lower, upper, count, note):
        pool = [f for f in fresh if lower <= f.score < upper]
        for _ in range(min(count, len(pool))):
            frame = min(pool, key=lambda f: used_by_video[f.video])
            pool.remove(frame)
            used_by_video[frame.video] += 1
            examples.append((frame, note))

    for lower, upper in ((0.4, 0.45), (0.45, 0.5), (0.5, 0.55), (0.55, 0.6)):
        pick(lower, upper, 4, f"High band · [{lower:g}, {upper:g})")
    pick(0, 0.2, 2, "Low comparison")
    pick(0.2, 0.4, 2, "Medium comparison")
    return examples


def write_review(output, examples, paths, seed, reviewed, frames, *, revised=False):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    cards = []
    for index, (frame, note) in enumerate(examples, 1):
        level = revised_level(frame.score) if revised else frame.level
        filename = f"{index:02d}-{frame.video}-{frame.stem}.jpg"
        render_example(frame, paths, output / filename)
        rows.append({"video_id": frame.video, "frame_id": frame.stem, "level": level,
                     "score": frame.score, "rating_object_id": frame.object_id,
                     "object_scores": frame.scores, "object_areas_px": frame.areas, "note": note})
        details = ", ".join(f"ID {i} = {value:.3f} ({frame.areas[i]:,} px)"
                            for i, value in sorted(frame.scores.items()))
        cards.append(f'<article><h2>{index:02d} · {level.title()} · {frame.score:.4f}</h2>'
                     f'<p>{escape(frame.video)} / {frame.stem} · {escape(note)}</p>'
                     f'<img src="{filename}" alt="Original image and segmentation overlay">'
                     f'<p>Rating object {frame.object_id} · {details}</p></article>')
    if revised:
        tally = Counter(revised_level(frame.score) for frame in frames)
        counts = {level: tally[level] for level in (*LEVELS, "outside", "empty")}
    else:
        tally = Counter(frame.level for frame in frames if frame.scores)
        counts = {level: tally[level] for level in LEVELS}
    manifest = {"seed": seed, "reviewed_video_ids": reviewed, "candidate_counts": counts, "frames": rows}
    band_description = ""
    if revised:
        manifest["band_cutoffs"] = REVISED_CUTOFFS
        band_description = ('<p>Low [0, 0.2) · Medium [0.2, 0.4) · High [0.4, 0.6). '
                            'Scores at or above 0.6 are outside the bands.</p>')
    (output / "review.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    count_text = " · ".join(f"{level}: {count}" for level, count in counts.items())
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>MOSE v1 occlusion pilot</title><style>'
        'body{font:16px system-ui;background:#121620;color:#f2f3f6;margin:24px auto;'
        'max-width:1100px;padding:0 16px}article{background:#202633;padding:16px;margin:20px 0;'
        'border-radius:8px}h2,p{margin:0 0 10px}img{width:100%;display:block;margin:12px 0}'
        '</style><h1>MOSE v1 occlusion pilot</h1>'
        f'<p>{len(rows)} examples from {len(reviewed)} scored videos</p>'
        f'{band_description}<p>Pilot frame counts · {count_text}</p>'
        '<p>Scores use visible mask area relative to the object’s 95th-percentile area across its video.</p>'
        + "".join(cards), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Training directory, train.tar.gz, or MOSE_release.zip")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--follow-up", type=Path, help="Prior review.json for a fresh revised-band review")
    args = parser.parse_args()
    if args.output is None:
        folder = "occlusion_pilot_revised" if args.follow_up else "occlusion_pilot"
        args.output = Path(__file__).parent / "data" / folder
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not args.source.exists():
        parser.error(f"Source does not exist: {args.source}")
    print("Indexing complete annotated videos", flush=True)
    eligible = inventory(args.source)
    rng = random.Random(args.seed)
    if args.follow_up:
        previous = json.loads(args.follow_up.read_text(encoding="utf-8"))
        reviewed = previous["reviewed_video_ids"]
        missing = sorted(set(reviewed) - eligible.keys())
        if missing:
            parser.error(f"Prior pilot videos missing or incomplete: {', '.join(missing)}")
        prior = {(row["video_id"], row["frame_id"]) for row in previous["frames"]}
        with tempfile.TemporaryDirectory(prefix="mose-pilot-") as temporary:
            paths = stage_videos(args.source, Path(temporary), {video: eligible[video] for video in reviewed})
            frames = [frame for video in reviewed for frame in score_video(video, eligible[video], paths)]
            examples = choose_revised_examples(frames, prior, rng)
            if not examples:
                parser.error("No fresh frames in the revised bands")
            write_review(args.output, examples, paths, args.seed, reviewed, frames, revised=True)
        print(f"Review ready: {args.output / 'index.html'}", flush=True)
        return
    ordered = sorted(eligible)
    rng.shuffle(ordered)
    candidates = ordered[:36]
    if not candidates:
        parser.error("No complete videos with at least 25 annotated frames were found")
    print(f"Loading up to {len(candidates)} candidate videos from {len(eligible)} eligible videos", flush=True)
    with tempfile.TemporaryDirectory(prefix="mose-pilot-") as temporary:
        paths = stage_videos(args.source, Path(temporary), {video: eligible[video] for video in candidates})
        frames = []
        reviewed = []
        for video in candidates:
            frames.extend(score_video(video, eligible[video], paths))
            reviewed.append(video)
            if len(reviewed) % 12 == 0:
                counts = {level: sum(frame.level == level for frame in frames if frame.scores)
                          for level in LEVELS}
                if min(counts.values()) >= 5:
                    break
        examples = choose_examples(frames, rng)
        if not examples:
            parser.error("Pilot videos have no visible object masks")
        write_review(args.output, examples, paths, args.seed, reviewed, frames)
    print(f"Review ready: {args.output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
