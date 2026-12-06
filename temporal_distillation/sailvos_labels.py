"""Recover SAIL-VOS object names and conservative text prompts from annotation ZIP filenames.

The release names are simulator asset identifiers, not human-written descriptions.
Keep the original name even when there is no reliable prompt translation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import zipfile

# Specific aliases precede generic ones. Match asset-name tokens, not arbitrary
# substrings (e.g. "car" should not match "carpet").
PROP_ALIASES = (
    ("office chair", r"offchair|office_chair"),
    ("crate pile", r"cratepile"),
    ("gold container", r"gold_cont"),
    ("necklace", r"lamarneck|necklace"),
    ("walking stick", r"walking_stick"),
    ("wall light", r"wall_light"),
    ("streetlight", r"streetlight"),
    ("chain link fence", r"fnclink"),
    ("wooden fence", r"fncwood"),
    ("potted plant", r"pot_plant"),
    ("trash bag", r"binbag"),
    ("trash can", r"trashcan|rub_bin|bin"),
    ("soda cup", r"sodacup"),
    ("soda can", r"sodacan"),
    ("beer bottle", r"beer_bot"),
    ("bottle", r"bottle"),
    ("wooden box", r"box_wood"),
    ("box pile", r"boxpile"),
    ("fire hydrant", r"fire_hydrant"),
    ("traffic cone", r"roadcone"),
    ("traffic light", r"traffic"),
    ("security camera", r"cctv"),
    ("yoga mat", r"yoga_mat"),
    ("garage door", r"garage_door"),
    ("front door", r"frontdoor"),
    ("door", r"door|backdoor|doorm|doordaughter|hicksdoor|trevtraildr"),
    ("oil pump", r"pjack"),
    ("roof vent", r"roofvent"),
    ("air conditioner", r"aircon"),
    ("remote control", r"remote"),
    ("phone", r"phone"),
    ("umbrella", r"parasol|umbrella"),
    ("sofa", r"sofa|couch"),
    ("chair", r"chair"),
    ("table", r"table"),
    ("dumpster", r"dumpster"),
    ("bollard", r"bollard"),
    ("barrel", r"barrel"),
    ("paper", r"paper"),
    ("camera", r"camera"),
    ("bench", r"bench"),
    ("plant", r"plant"),
    ("flag", r"flag"),
    ("lamp", r"lamp|oldlight"),
    ("pallet", r"pallet"),
    ("crate", r"crate"),
    ("keyboard", r"keyboard"),
    ("monitor", r"monitor"),
    ("ATM", r"atm"),
    ("bag", r"bag"),
    ("harness", r"harness"),
    ("lanyard", r"lanyard"),
    ("speaker", r"speaker"),
    ("gate", r"gate"),
    ("rope", r"rope"),
    ("pulley", r"rpulley|pulley"),
    ("laptop", r"laptop"),
    ("notepad", r"notepad"),
    ("tire", r"tyre|tire"),
    ("rock", r"rock"),
    ("ashtray", r"ashtray"),
    ("alarm", r"alarm"),
    ("oil can", r"oilcan"),
    ("rifle", r"advancedrifle"),
)


def describe_folder(folder):
    """Return source identifiers and an explicitly derived, possibly absent prompt."""
    object_id, kind, *rest = folder.split("_")
    if not object_id.isdecimal() or not rest:
        raise ValueError(f"Invalid annotation folder: {folder}")
    category = {"Ped": "person", "Vehicle": "vehicle", "Prop": "prop"}.get(kind, "unknown")
    # Props encode the asset name followed by a numeric simulator instance ID.
    # Ped/Vehicle carry numeric model hashes instead of readable model names.
    model = "_".join(rest[:-1]) if category == "prop" and rest[-1].isdecimal() else "_".join(rest)
    prompt = category if category in ("person", "vehicle") else None
    origin = "category" if prompt else None
    if category == "prop":
        for label, pattern in PROP_ALIASES:
            if re.search(rf"(?:^|_)(?:{pattern})(?=_|\d|$)", model, re.IGNORECASE):
                prompt, origin = label, "asset_name_heuristic"
                break
    return {"source_folder": folder, "category": category, "model_name": model,
            "prompt": prompt, "prompt_source": origin}


def recover_labels(manifest, archives):
    """Map every annotated object ID to its source metadata, scoped by video."""
    videos = manifest["videos"]
    folders = defaultdict(set)
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                parts = member.split("/")
                if (len(parts) == 3 and parts[0] in videos and
                    re.match(r"^\d{4}_", parts[1]) and parts[2].endswith(".png")):
                    if Path(path).name != videos[parts[0]]["source"]:
                        raise ValueError(f"{parts[0]} appears in an unexpected archive: {path}")
                    folders[parts[0]].add(parts[1])
    labels = {}
    for video, data in videos.items():
        entries = {}
        if not folders[video]:
            raise ValueError(f"No annotation folders found for {video}")
        for folder in sorted(folders[video]):
            oid = str(int(folder.split("_", 1)[0]))
            if oid in entries:
                raise ValueError(f"Ambiguous object ID {video}/{oid}")
            entries[oid] = describe_folder(folder)
        # A visible ID occasionally has no corresponding amodal folder in the release.
        for frame in data["frames"]:
            ids = set(frame["object_scores"]) | {str(i) for i in frame.get("unscored_object_ids", [])}
            for oid in ids:
                entries.setdefault(oid, {"source_folder": None, "category": "unknown",
                                         "model_name": None, "prompt": None, "prompt_source": None})
        labels[video] = entries
    return labels


def selected_target_prompts(manifest, labels):
    """Deduplicate known prompts for maximum-occlusion objects in selected frames."""
    prompts = {}
    for video, data in manifest["videos"].items():
        selected = set(data["selected_frame_ids"])
        names = set()
        for frame in data["frames"]:
            if frame["frame_id"] in selected and frame["object_scores"]:
                scores = frame["object_scores"]
                for oid, score in scores.items():
                    if score == max(scores.values()):
                        prompt = labels[video][oid]["prompt"]
                        if prompt:
                            names.add(prompt)
        prompts[video] = sorted(names)
    return prompts


def save_json(path, value):
    path = Path(path)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(path)


def build_labels(output, archives):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    labels = recover_labels(manifest, archives)
    prompts = selected_target_prompts(manifest, labels)
    save_json(output / "object_labels.json", labels)
    save_json(output / "prompts.json", prompts)
    counts = Counter(entry["prompt_source"] or "unmapped" for objects in labels.values()
                     for entry in objects.values())
    print(f"Recovered {sum(counts.values()):,} object IDs across {len(labels)} videos: {dict(counts)}")
    print(f"Generated prompts for {sum(bool(p) for p in prompts.values())}/{len(prompts)} videos")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data" / "sailvos")
    args = parser.parse_args()
    build_labels(args.output, args.annotations)


if __name__ == "__main__":
    main()
