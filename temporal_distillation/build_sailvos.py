"""Prepare the stratified SAIL-VOS subset in the same layout as the prepared MOSE v1 folder.

Occlusion is measured directly from the amodal annotations. For each visible object, the score is
`1 - visible_area / amodal_area`. The frame level is set by its most occluded visible object:
low [0, 0.2), medium [0.2, 0.4), high [0.4, 0.6); higher scores are excluded.

Steps (see README):
  score            read the annotation ZIPs in place and record per-frame occlusion scores
  prepare          pick disjoint 80/20/35 video splits with equal low/medium/high counts and
                   write manifest.json, 16-bit Annotations/ and per-video Amodal/<video>.npz
  index-images     list the image archive members from the last bytes of its final tar part
  extract-images   read the official image archive (tar wrapping a ZIP) from stdin as a stream and
                   save only the chosen frames as JPEGs, so the full archive never touches disk
  verify           check that every manifest frame has a JPEG and an annotation
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import io
import json
import os
from pathlib import Path, PurePosixPath
import random
import shutil
import struct
import sys
import zipfile
import zlib

import numpy as np
from PIL import Image

if __package__:
    from .build_mose import FRAMES_PER_VIDEO, solve_allocation, write_json
    from .sailvos_labels import recover_labels, target_id
else:
    from build_mose import FRAMES_PER_VIDEO, solve_allocation, write_json
    from sailvos_labels import recover_labels, target_id


DATA = Path(__file__).resolve().parent / "data"
LEVELS = ("low", "medium", "high")
CUTOFFS = (0.2, 0.4, 0.6)
TARGETS = {
    "train": (80, (667, 666, 667)),
    "validation": (20, (167, 166, 167)),
    "eval": (35, (292, 291, 292)),
}
JPEG_QUALITY = 95


def level(score):
    if score is None:
        return "empty"
    if score < CUTOFFS[0]:
        return "low"
    if score < CUTOFFS[1]:
        return "medium"
    return "high" if score < CUTOFFS[2] else "excluded"


def reclassify(records):
    """Reuse continuous scores from older checkpoints without rereading masks."""
    for frames in records.values():
        for frame in frames:
            if frame["level"] != "invalid":
                frame["level"] = level(frame["score"])
    return records


def link_once(source, destination):
    """Resume a hard-link copy without replacing either dataset's existing files."""
    if not Path(destination).exists():
        os.link(source, destination)
    elif not os.path.samefile(source, destination):
        raise FileExistsError(destination)
    return destination


def stem_key(stem):
    return int(stem)


# --------------------------------------------------------------------------- scoring
def annotation_index(names):
    """{video: {"visible": {stem: name}, "objects": {object_id: {stem: name}}}} from ZIP member names."""
    index = defaultdict(lambda: {"visible": {}, "objects": defaultdict(dict)})
    for name in names:
        parts = PurePosixPath(name).parts
        if len(parts) != 3 or name.endswith("/"):
            continue
        video, folder, filename = parts
        stem, ext = filename.rsplit(".", 1) if "." in filename else (filename, "")
        if not stem.isdecimal():
            continue
        if folder == "visible" and ext == "npy":
            index[video]["visible"][stem] = name
        elif ext == "png" and folder[:4].isdecimal() and folder[4:5] == "_":
            index[video]["objects"][int(folder[:4])][stem] = name
    return index


def read_visible(archive, name):
    ids = np.load(io.BytesIO(archive.read(name)), allow_pickle=False)
    if ids.ndim != 2:
        raise ValueError(f"Visible map is not 2-D: {name}")
    return ids


def read_amodal(archive, name):
    """Bool amodal mask, or None when the archive member is empty or not a readable image."""
    data = archive.read(name)
    if not data:
        return None
    try:
        with Image.open(io.BytesIO(data)) as image:
            mask = np.asarray(image)
    except (OSError, ValueError):
        return None
    return (mask if mask.ndim == 2 else mask[..., 0]) > 0


def frame_scores(visible, amodal):
    """({object_id: occlusion}, [visible ids without a usable amodal mask]) for one frame."""
    if visible.min() < 0:
        raise ValueError("Visible map has negative object ids")
    counts = np.bincount(visible.ravel())
    scores, unusable = {}, []
    for object_id in np.flatnonzero(counts).tolist():
        if object_id == 0:
            continue
        mask = amodal.get(object_id)
        amodal_area = 0 if mask is None else int(np.count_nonzero(mask))
        if amodal_area == 0:
            unusable.append(object_id)
            continue
        scores[object_id] = min(1.0, max(0.0, 1 - int(counts[object_id]) / amodal_area))
    return scores, unusable


def score_frame(visible, amodal):
    """Manifest record fields. A frame with any unscorable visible object is `invalid` and never selected."""
    scores, unusable = frame_scores(visible, amodal)
    best = max(scores.values(), default=None)
    record = {"score": best, "level": "invalid" if unusable else level(best),
              "object_scores": {str(k): v for k, v in sorted(scores.items())}}
    if unusable:
        record["unscored_object_ids"] = unusable
    return record


def score_video(task):
    zip_path, video, entry, checkpoint = task
    records = []
    with zipfile.ZipFile(zip_path) as archive:
        for stem in sorted(entry["visible"], key=stem_key):
            visible = read_visible(archive, entry["visible"][stem])
            amodal = {
                object_id: read_amodal(archive, frames[stem])
                for object_id, frames in entry["objects"].items() if stem in frames
            }
            records.append({"frame_id": stem, **score_frame(visible, amodal)})
    partial = Path(checkpoint).with_suffix(".partial")
    write_json(partial, {"source": zip_path, "frames": records})
    partial.replace(checkpoint)
    return video


def score(zip_paths, output, workers):
    """Score every video. Per-video results go to <output>.parts/ so an interrupted run resumes."""
    output = Path(output)
    parts = output.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    jobs, seen = [], set()
    for zip_path in zip_paths:
        with zipfile.ZipFile(zip_path) as archive:
            index = annotation_index(archive.namelist())
        for video, entry in sorted(index.items()):
            if video in seen:
                raise ValueError(f"Video {video} appears in more than one annotation archive")
            seen.add(video)
            if (parts / f"{video}.json").exists():
                continue
            entry = {"visible": entry["visible"], "objects": {k: dict(v) for k, v in entry["objects"].items()}}
            jobs.append((str(Path(zip_path).resolve()), video, entry, str(parts / f"{video}.json")))
    jobs.sort(key=lambda job: -len(job[2]["visible"]))  # Longest videos first balances the pool.
    print(f"{len(seen) - len(jobs)} videos already scored; scoring {len(jobs)}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, video in enumerate(pool.map(score_video, jobs), 1):
            print(f"Scored {done}/{len(jobs)} videos ({video})", flush=True)
    videos, sources = {}, {}
    for video in sorted(seen):
        saved = json.loads((parts / f"{video}.json").read_text(encoding="utf-8"))
        videos[video], sources[video] = saved["frames"], saved["source"]
    partial = output.with_suffix(".partial")
    write_json(partial, {"cutoffs": list(CUTOFFS), "sources": sources, "videos": reclassify(videos)})
    partial.replace(output)
    totals = Counter(f["level"] for frames in videos.values() for f in frames)
    print(f"Scored {sum(map(len, videos.values())):,} frames in {len(videos)} videos: {dict(totals)}", flush=True)


# --------------------------------------------------------------------------- allocation
def stratify(records, seed, targets=TARGETS, *, preferred=None, eligible=None):
    """Assign whole videos to splits with exactly the target low/medium/high counts in every split."""
    rng = random.Random(seed)
    pools = {
        video: {name: [f for f in frames if f["level"] == name and
                       (eligible is None or f["frame_id"] in eligible[video])] for name in LEVELS}
        for video, frames in records.items()
    }
    capacities = {
        video: [len(pools[video][name]) for name in LEVELS]
        for video in sorted(pools) if sum(map(len, pools[video].values())) >= FRAMES_PER_VIDEO
    }
    needed = sum(count for count, _ in targets.values())
    if len(capacities) < needed:
        raise ValueError(f"Only {len(capacities)} videos have {FRAMES_PER_VIDEO} frames in the bands; need {needed}")
    order = list(capacities)
    rng.shuffle(order)
    initial, start = {}, 0
    if preferred is not None:
        initial = {v: s for v, s in preferred.items() if v in capacities}
    else:
        for split, (count, _) in targets.items():
            initial.update((video, split) for video in order[start:start + count])
            start += count
    allocation = None
    for fixed in (True, False):
        allocation = solve_allocation(capacities, set(), initial, targets, fixed=fixed, exact=True, seed=seed)
        if allocation is not None:
            break
    if allocation is None:
        available = dict(zip(LEVELS, map(sum, zip(*capacities.values()))))
        raise ValueError(f"No exactly balanced allocation exists. Eligible frame counts: {available}")
    selected = {}
    for video, (split, amounts) in sorted(allocation.items()):
        ids = sorted(
            (f["frame_id"] for name, n in zip(LEVELS, amounts) for f in rng.sample(pools[video][name], n)),
            key=stem_key,
        )
        selected[video] = (split, ids)
    return selected


def build_manifest(records, selected, seed, sources, targets=TARGETS):
    summaries = {split: Counter() for split in targets}
    videos = {}
    for video, (split, ids) in sorted(selected.items()):
        if len(ids) != FRAMES_PER_VIDEO or len(set(ids)) != FRAMES_PER_VIDEO:
            raise ValueError(f"Invalid selection size for {video}")
        levels = {f["frame_id"]: f["level"] for f in records[video]}
        chosen = Counter(levels[i] for i in ids)
        if set(chosen) - set(LEVELS):
            raise ValueError(f"Selection contains unclassified frames for {video}")
        summaries[split].update(chosen)
        videos[video] = {
            "split": split,
            "source": Path(sources[video]).name,
            "jpeg_directory": f"JPEGImages/{video}",
            "annotation_directory": f"Annotations/{video}",
            "amodal_file": f"Amodal/{video}.npz",
            "selected_frame_ids": ids,
            "frames": records[video],
        }
    for split, (count, totals) in targets.items():
        actual = sum(v["split"] == split for v in videos.values())
        if actual != count:
            raise ValueError(f"{split} has {actual} videos, expected {count}")
        if tuple(summaries[split][name] for name in LEVELS) != tuple(totals):
            raise ValueError(f"{split} level counts differ from target: {dict(summaries[split])}")
    return {
        "version": 1, "dataset": "SAIL-VOS", "seed": seed,
        "band_cutoffs": list(CUTOFFS),
        "score": "max over visible objects of 1 - visible_area / amodal_area",
        "pilot_video_ids": [],
        "split_counts": {s: {name: c[name] for name in LEVELS} for s, c in summaries.items()},
        "videos": videos,
    }


# --------------------------------------------------------------------------- annotations
def write_annotations(task):
    zip_path, output, video, stems, entry, *packed_selection = task
    output = Path(output)
    mask_dir = output / "Annotations" / video
    mask_dir.mkdir(parents=True, exist_ok=True)
    amodal_path = output / "Amodal" / f"{video}.npz"
    partial = amodal_path.with_suffix(".partial")
    selected = set(packed_selection[0]) if packed_selection else None
    mask_archive = mask_dir / "unselected.zip"
    mask_partial = mask_dir / "unselected.zip.partial"
    pack = selected is not None and set(stems) != selected
    with zipfile.ZipFile(zip_path) as archive, \
            zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as amodal_out, \
            (zipfile.ZipFile(mask_partial, "w", zipfile.ZIP_DEFLATED) if pack else nullcontext()) as packed:
        for stem in stems:
            visible = read_visible(archive, entry["visible"][stem])
            if visible.min() < 0 or visible.max() > np.iinfo(np.uint16).max:
                raise ValueError(f"Object ids do not fit 16-bit PNG: {video}/{stem}")
            image = Image.fromarray(visible.astype(np.uint16))
            if pack and stem not in selected:
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                packed.writestr(f"{stem}.png", buf.getvalue())
            else:
                image.save(mask_dir / f"{stem}.png")
            ids, masks = [], []
            for object_id in sorted(k for k, frames in entry["objects"].items() if stem in frames):
                name = entry["objects"][object_id][stem]
                mask = read_amodal(archive, name)
                if mask is None:
                    continue  # Unreadable in the release; the frame record lists it as unscored.
                if mask.shape != visible.shape:
                    raise ValueError(f"Amodal mask {name} is {mask.shape}, frame is {visible.shape}")
                ids.append(object_id)
                masks.append(mask)
            arrays = {
                f"{stem}_ids": np.asarray(ids, dtype=np.uint16),
                f"{stem}_masks": np.packbits(np.stack(masks), axis=-1) if masks
                else np.zeros((0, *visible.shape[:1], (visible.shape[1] + 7) // 8), np.uint8),
            }
            for key, array in arrays.items():
                with amodal_out.open(f"{key}.npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, array, allow_pickle=False)
    if pack:
        mask_partial.replace(mask_archive)
    partial.replace(amodal_path)
    return video


def materialize(manifest_path, archives, output, workers):
    """Rebuild precisely the specified manifest without rescoring or reallocating videos."""
    output = Path(output)
    manifest = json.loads(Path(manifest_path).read_text())
    if (output / "manifest.json").exists():
        if json.loads((output / "manifest.json").read_text()) != manifest:
            raise ValueError("Existing output has a different manifest")
        return
    output.mkdir(parents=True, exist_ok=True)
    (output / "Amodal").mkdir(exist_ok=True)
    sources = {Path(p).name: Path(p) for p in archives}
    indexes = {}
    for name, path in sources.items():
        with zipfile.ZipFile(path) as z:
            indexes[name] = annotation_index(z.namelist())
    jobs = []
    for video, data in manifest["videos"].items():
        if (output / data["amodal_file"]).is_file():
            continue
        source = data["source"]
        entry = indexes[source][video]
        entry = {"visible": entry["visible"], "objects": {k: dict(v) for k, v in entry["objects"].items()}}
        stems = [f["frame_id"] for f in data["frames"]]
        jobs.append((str(sources[source]), str(output), video, stems, entry, data["selected_frame_ids"]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, video in enumerate(pool.map(write_annotations, jobs), 1):
            print(f"Annotations {done}/{len(jobs)}: {video}", flush=True)
    write_json(output / "manifest.json", manifest)


def read_amodal_masks(npz_path, stem, width):
    """{object_id: bool (H, W) amodal mask} for one frame of a prepared Amodal/<video>.npz file."""
    with np.load(npz_path) as data:
        ids, packed = data[f"{stem}_ids"], data[f"{stem}_masks"]
    masks = np.unpackbits(packed, axis=-1, count=width).astype(bool)
    return dict(zip(ids.tolist(), masks))


def prepare(scores_path, output, seed, workers, images=None, reuse=None, preferred_manifest=None):
    output = Path(output)
    if (output / "manifest.json").exists():
        raise FileExistsError(output / "manifest.json")
    saved = json.loads(Path(scores_path).read_text(encoding="utf-8"))
    records, sources = reclassify(saved["videos"]), saved["sources"]
    if images is not None:
        available = json.loads(Path(images).read_text(encoding="utf-8"))
        for video, frames in records.items():
            if [f["frame_id"] for f in frames] != available.get(video):
                raise ValueError(f"Annotated frames of {video} differ from the image archive index")
    old = None
    if reuse is not None:
        reuse = Path(reuse)
        old = json.loads((reuse / "manifest.json").read_text(encoding="utf-8"))
    preferred_data = json.loads(Path(preferred_manifest).read_text()) if preferred_manifest else old
    preferred = {v: d["split"] for v, d in preferred_data["videos"].items()} if preferred_data else None
    source_manifest = {"videos": {v: {"source": Path(sources[v]).name, "frames": fs}
                                  for v, fs in records.items()}}
    labels = recover_labels(source_manifest, sorted(set(sources.values())))
    eligible = {v: {f["frame_id"] for f in fs if f["level"] in LEVELS and
                    labels[v][target_id(f)]["prompt"]} for v, fs in records.items()}
    selected = stratify(records, seed, preferred=preferred, eligible=eligible)
    manifest = build_manifest(records, selected, seed, sources)
    manifest["selection_requires_text_prompt"] = True
    print(f"Writing annotations for {len(selected)} videos · {manifest['split_counts']}", flush=True)
    (output / "Amodal").mkdir(parents=True, exist_ok=True)
    if old:
        reused = 0
        for video in sorted(set(selected) & set(old["videos"])):
            previous = old["videos"][video]
            current = manifest["videos"][video]
            if [f["frame_id"] for f in previous["frames"]] != [f["frame_id"] for f in current["frames"]]:
                continue
            packed_old = (reuse / previous["annotation_directory"] / "unselected.zip").is_file()
            reuse_masks = not packed_old or previous["selected_frame_ids"] == current["selected_frame_ids"]
            for key in ("jpeg_directory", "annotation_directory"):
                if key == "annotation_directory" and not reuse_masks:
                    continue
                source = reuse / previous[key]
                destination = output / current[key]
                if source.is_dir():
                    shutil.copytree(source, destination, copy_function=link_once, dirs_exist_ok=True)
            source = reuse / previous["amodal_file"]
            destination = output / current["amodal_file"]
            if reuse_masks and source.is_file() and not destination.exists():
                os.link(source, destination)
            reused += 1
        print(f"Reused {reused} existing videos via hard links", flush=True)
    indexes = {}
    for zip_path in sorted(set(sources[v] for v in selected)):
        with zipfile.ZipFile(zip_path) as archive:
            indexes[zip_path] = annotation_index(archive.namelist())
    jobs = []
    for video in selected:
        if (output / "Amodal" / f"{video}.npz").exists():
            continue  # Written last, so this video's annotations are complete.
        entry = indexes[sources[video]][video]
        entry = {"visible": entry["visible"], "objects": {k: dict(v) for k, v in entry["objects"].items()}}
        stems = [f["frame_id"] for f in records[video]]
        jobs.append((sources[video], str(output), video, stems, entry))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, video in enumerate(pool.map(write_annotations, jobs), 1):
            print(f"Annotations {done}/{len(jobs)}: {video}", flush=True)
    write_json(output / "manifest.json", manifest)
    print(f"Wrote {output / 'manifest.json'}", flush=True)


# --------------------------------------------------------------------------- image stream
class Stream:
    def __init__(self, raw):
        self.raw = raw
        self.offset = 0

    def read(self, size):
        chunks, remaining = [], size
        while remaining:
            chunk = self.raw.read(min(remaining, 1 << 22))
            if not chunk:
                raise EOFError(f"Stream ended at byte {self.offset + size - remaining}; expected {size} more bytes")
            chunks.append(chunk)
            remaining -= len(chunk)
        self.offset += size
        return b"".join(chunks)

    def skip(self, size):
        while size:
            step = min(size, 1 << 22)
            self.read(step)
            size -= step

    def drain(self):
        while self.raw.read(1 << 22):
            pass


def zip64_sizes(extra, compressed, uncompressed):
    offset = 0
    while offset + 4 <= len(extra):
        tag, length = struct.unpack("<HH", extra[offset:offset + 4])
        body = extra[offset + 4:offset + 4 + length]
        if tag == 0x0001:
            values = iter(struct.unpack(f"<{len(body) // 8}Q", body[:len(body) // 8 * 8]))
            if uncompressed == 0xFFFFFFFF:
                uncompressed = next(values)
            if compressed == 0xFFFFFFFF:
                compressed = next(values)
        offset += 4 + length
    return compressed, uncompressed


def zip_entries(stream):
    """Yield (name, method, compressed size, uncompressed size) from a ZIP read front to back.

    The caller must consume exactly `compressed size` bytes of each entry before the next one.
    """
    while True:
        signature = stream.read(4)
        if signature in (b"PK\x01\x02", b"PK\x05\x06", b"PK\x06\x06"):
            return
        if signature != b"PK\x03\x04":
            raise ValueError(f"Unexpected ZIP record {signature!r} at byte {stream.offset - 4}")
        (_, flags, method, _, _, _, compressed, uncompressed, name_length,
         extra_length) = struct.unpack("<HHHHHIIIHH", stream.read(26))
        name = stream.read(name_length).decode("utf-8" if flags & 0x800 else "cp437")
        extra = stream.read(extra_length)
        if flags & 0x8:
            raise ValueError(f"{name} uses a data descriptor; this archive cannot be streamed")
        compressed, uncompressed = zip64_sizes(extra, compressed, uncompressed)
        yield name, method, compressed, uncompressed


def save_jpeg(task):
    data, destination = task
    destination = Path(destination)
    with Image.open(io.BytesIO(data)) as image:
        partial = destination.with_name(destination.name + ".partial")
        image.convert("RGB").save(partial, format="JPEG", quality=JPEG_QUALITY)
    partial.replace(destination)
    return destination.parent.name


def extract_images(raw, output, workers):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    wanted = {
        (video, f["frame_id"]) for video, data in manifest["videos"].items() for f in data["frames"]
    }
    stream = Stream(raw)
    header = stream.read(512)
    tar_name = header[:100].rstrip(b"\0").decode()
    if header[257:262] != b"ustar" or header[156:157] not in (b"0", b"\0") or not tar_name.endswith(".zip"):
        raise ValueError(f"Expected a tar holding one ZIP, found {tar_name!r}")
    print(f"Streaming {tar_name}", flush=True)
    written = Counter()
    pending = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, method, compressed, _ in zip_entries(stream):
            parts = PurePosixPath(name).parts
            key = None
            if len(parts) == 3 and parts[1] == "images" and "." in parts[2]:
                key = (parts[0], parts[2].rsplit(".", 1)[0])
            destination = output / "JPEGImages" / key[0] / f"{key[1]}.jpg" if key else None
            if key not in wanted or destination.exists():
                stream.skip(compressed)
                continue
            data = stream.read(compressed)
            if method == 8:
                data = zlib.decompress(data, -15)
            elif method != 0:
                raise ValueError(f"Unsupported compression {method} for {name}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            pending.append(pool.submit(save_jpeg, (data, str(destination))))
            if len(pending) >= 4 * workers:
                written[pending.pop(0).result()] += 1
                if sum(written.values()) % 2000 == 0:
                    print(f"{sum(written.values()):,} JPEGs written · {stream.offset / 1e9:.1f} GB read", flush=True)
        for future in pending:
            written[future.result()] += 1
    stream.drain()
    print(f"Wrote {sum(written.values()):,} JPEGs for {len(written)} videos from {tar_name}", flush=True)


def central_directory_names(tail):
    """Member names from the central directory in the last bytes of a (possibly tar-padded) ZIP."""
    end = tail.rfind(b"PK\x05\x06")
    if end < 0:
        raise ValueError("No end-of-central-directory record in the tail")
    entries, size, offset = struct.unpack("<HIIH", tail[end + 10:end + 22])[:3]
    if 0xFFFFFFFF in (size, offset) or entries == 0xFFFF:
        start64 = tail.rfind(b"PK\x06\x06", 0, end)
        if start64 < 0:
            raise ValueError("ZIP64 end record missing from the tail")
        entries, _, size, _ = struct.unpack("<QQQQ", tail[start64 + 24:start64 + 56])
        end = start64
    start = end - size
    if start < 0:
        raise ValueError(f"Tail too short: central directory needs {size:,} bytes")
    names, position = [], start
    while position < end:
        if tail[position:position + 4] != b"PK\x01\x02":
            raise ValueError(f"Bad central directory record at {position - start}")
        name_length, extra_length, comment_length = struct.unpack("<HHH", tail[position + 28:position + 34])
        names.append(tail[position + 46:position + 46 + name_length].decode("utf-8", "replace"))
        position += 46 + name_length + extra_length + comment_length
    if len(names) != entries:
        raise ValueError(f"Read {len(names)} central directory records, expected {entries}")
    return names


def index_images(tails, output):
    frames = defaultdict(list)
    for tail in tails:
        for name in central_directory_names(Path(tail).read_bytes()):
            parts = PurePosixPath(name).parts
            if len(parts) == 3 and parts[1] == "images" and parts[2].endswith(".bmp"):
                frames[parts[0]].append(parts[2][:-4])
    frames = {video: sorted(stems, key=stem_key) for video, stems in sorted(frames.items())}
    write_json(Path(output), frames)
    print(f"Indexed {sum(map(len, frames.values())):,} images in {len(frames)} videos", flush=True)


def verify(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    missing = []
    fixed_tracks = manifest.get("selection_protocol") == "one_fixed_target_instance_per_video"
    for video, data in manifest["videos"].items():
        stems = [f["frame_id"] for f in data["frames"]]
        if fixed_tracks:
            selected = set(data["selected_frame_ids"])
            oid = str(data["target_object_id"])
            records = [f for f in data["frames"] if f["frame_id"] in selected]
            if len(selected) != FRAMES_PER_VIDEO or len(records) != FRAMES_PER_VIDEO or not data["target_prompt"]:
                missing.append(f"{video}: invalid fixed-track selection")
            elif any(oid not in f["object_scores"] or f["score"] != f["object_scores"][oid]
                     or f["level"] not in LEVELS or f["level"] != level(f["score"]) for f in records):
                missing.append(f"{video}: selected frame does not match fixed target occlusion")
        for kind, ext in (("JPEGImages", "jpg"), ("Annotations", "png")):
            directory = output / kind / video
            found = {p.stem for p in directory.glob(f"*.{ext}")} if directory.is_dir() else set()
            if kind == "Annotations":
                packed = directory / "unselected.zip"
                if packed.is_file():
                    selected = set(data["selected_frame_ids"])
                    if found != selected:
                        missing.append(f"{kind}/{video}: loose PNGs must match selected frames")
                    with zipfile.ZipFile(packed) as archive:
                        names = archive.namelist()
                        expected = {f"{stem}.png" for stem in set(stems) - selected}
                        if len(names) != len(expected) or set(names) != expected or archive.testzip() is not None:
                            missing.append(f"{kind}/{video}: invalid unselected-mask archive")
                        found |= {Path(name).stem for name in names}
            if found != set(stems):
                missing.append(f"{kind}/{video}: {len(set(stems) - found)} missing, {len(found - set(stems))} extra")
        if not (output / data["amodal_file"]).is_file():
            missing.append(data["amodal_file"])
    if missing:
        raise SystemExit("Incomplete dataset:\n" + "\n".join(missing[:50]))
    frames = sum(len(v["frames"]) for v in manifest["videos"].values())
    print(f"Verified {len(manifest['videos'])} videos, {frames:,} frames · {manifest['split_counts']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("score", help="Score occlusion from the annotation ZIPs")
    p.add_argument("annotations", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p = commands.add_parser("prepare", help="Choose splits and write manifest, Annotations and Amodal")
    p.add_argument("scores", type=Path)
    p.add_argument("--output", type=Path, default=DATA / "sailvos")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--images", type=Path, help="index-images output; checks every frame has an image")
    p.add_argument("--reuse", type=Path, help="Previous complete dataset; reuse matching videos and prefer their splits")
    p.add_argument("--preferred-manifest", type=Path, help="Prefer split assignments from this manifest")
    p = commands.add_parser("index-images", help="List image members from archive tail bytes")
    p.add_argument("tails", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("materialize", help="Recreate exact selected manifest from annotation ZIPs")
    p.add_argument("manifest", type=Path)
    p.add_argument("annotations", type=Path, nargs="+")
    p.add_argument("--output", type=Path, default=DATA / "sailvos")
    p.add_argument("--workers", type=int, default=8)
    p = commands.add_parser("extract-images", help="Stream one official image tar from stdin")
    p.add_argument("--output", type=Path, default=DATA / "sailvos")
    p.add_argument("--workers", type=int, default=8)
    p = commands.add_parser("verify", help="Check the prepared folder is complete")
    p.add_argument("--output", type=Path, default=DATA / "sailvos")
    args = parser.parse_args()
    if args.command == "score":
        score(args.annotations, args.output, args.workers)
    elif args.command == "prepare":
        prepare(args.scores, args.output, args.seed, args.workers, args.images, args.reuse, args.preferred_manifest)
    elif args.command == "index-images":
        index_images(args.tails, args.output)
    elif args.command == "materialize":
        materialize(args.manifest, args.annotations, args.output, args.workers)
    elif args.command == "extract-images":
        extract_images(sys.stdin.buffer, args.output, args.workers)
    else:
        verify(args.output)


if __name__ == "__main__":
    main()
