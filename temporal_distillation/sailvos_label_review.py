"""Prepare representative target crops for manually mapping SAIL-VOS asset names."""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .sailvos_labels import recover_labels, target_id


def crop_example(root, video, frame, oid):
    jpeg = root / "JPEGImages" / video / (frame + ".jpg")
    png = root / "Annotations" / video / (frame + ".png")
    if not jpeg.is_file() or not png.is_file():
        return None
    try:
        with Image.open(jpeg) as im:
            image = np.array(im.convert("RGB"))
        with Image.open(png) as im:
            mask = np.array(im) == int(oid)
    except OSError:
        return None
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    pad = max(24, int(.35 * max(x1 - x0, y1 - y0)))
    box = (max(0, x0 - pad), max(0, y0 - pad),
           min(image.shape[1], x1 + pad), min(image.shape[0], y1 + pad))
    x0, y0, x1, y1 = box
    raw = image[y0:y1, x0:x1].copy()
    visible = mask[y0:y1, x0:x1]
    overlay = raw.copy()
    overlay[visible] = (.5 * raw[visible] + .5 * np.array([0, 235, 235])).astype(np.uint8)
    # Save one compact, side-by-side crop for the review interface.
    canvas = Image.new("RGB", (440, 220), (25, 30, 35))
    for n, pixels in enumerate((raw, overlay)):
        im = Image.fromarray(pixels)
        im.thumbnail((220, 220), Image.Resampling.LANCZOS)
        canvas.paste(im, (n * 220 + (220 - im.width)//2, (220 - im.height)//2))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=72, optimize=True)
    return int(mask.sum()), base64.b64encode(buf.getvalue()).decode("ascii")


def review_items(manifest, labels, root):
    """Group unknown selected targets by source model; find a clear available crop."""
    root = Path(root)
    groups = defaultdict(list)
    for vid, v in manifest["videos"].items():
        selected = set(v["selected_frame_ids"])
        for f in v["frames"]:
            if f["frame_id"] not in selected:
                continue
            oid = str(v["target_object_id"]) if "target_object_id" in v else target_id(f)
            label = labels[vid][oid]
            if label["prompt"] is None:
                groups[label["model_name"]].append((vid, f["frame_id"], oid, f["score"], v["split"]))
    # Find examples on any available frame of the same asset, even when the
    # selected target frame is highly occluded. This does not change targets.
    candidates = defaultdict(list)
    for vid, v in manifest["videos"].items():
        if not (root / "JPEGImages" / vid).is_dir():
            continue
        model_ids = {oid: label["model_name"] for oid, label in labels[vid].items()
                     if label["model_name"] in groups}
        for f in v["frames"]:
            for oid, score in f["object_scores"].items():
                if oid in model_ids:
                    candidates[model_ids[oid]].append((score, vid, f["frame_id"], oid))
    items = []
    for model, targets in sorted(groups.items(), key=lambda row: (-len(row[1]), str(row[0]))):
        if model is None:
            raise ValueError("Selected target has no source model identifier")
        # Sample candidates evenly over time rather than repeatedly decoding adjacent frames.
        opts = sorted(candidates[model])
        if len(opts) > 30:
            opts = [opts[int(i)] for i in np.linspace(0, len(opts)-1, 30)]
        best = None
        for score, vid, frame, oid in opts:
            result = crop_example(root, vid, frame, oid)
            if result:
                pixels, image = result
                quality = pixels * (1 - score)**2
                if best is None or quality > best[0]:
                    best = quality, vid, frame, oid, score, image
        item = {"model": model, "frames": len(targets),
                "instances": len({(v, oid) for v, _, oid, _, _ in targets}),
                "train": sum(split == "train" for *_, split in targets)}
        if best:
            _, vid, frame, oid, score, image = best
            item.update(video=vid, frame=frame, object_id=oid,
                        occlusion=round(score*100, 1), image=image)
        else:
            vid, frame, oid, score, _ = min(targets, key=lambda t: t[3])
            item.update(video=vid, frame=frame, object_id=oid,
                        occlusion=round(score*100, 1), image=None)
        items.append(item)
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--annotations", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--html", type=Path, help="Write a self-contained local labeling interface")
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    labels = recover_labels(manifest, args.annotations)
    items = review_items(manifest, labels, args.data_root)
    data = json.dumps(items, separators=(",", ":"))
    args.out.write_text(data)
    if args.html:
        template = Path(__file__).with_suffix(".html").read_text()
        args.html.write_text(template.replace("__REVIEW_DATA__", data.replace("<", "\\u003c")))
    print(f"{len(items)} asset names; {sum(bool(i['image']) for i in items)} have available images")


if __name__ == "__main__":
    main()
