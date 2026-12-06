"""Build prompts.json ({video: [category, ...]}) by labelling each GT object with CLIP zero-shot.

MOSE v1 ships no category names, so for every video we crop each GT object (from the first selected frame in
which it is clearly visible), classify the crop against a fixed vocabulary, and use the distinct labels as the
SAM 3 text prompts. The prompt text is identical for the image-mode and video-mode teachers.

  python teacher/make_prompts.py --data-root <root> --out prompts.json [--debug labels_debug.json --sheet sheet.jpg]
  python teacher/make_prompts.py ... --crop masked      # label each object from its own mask only (see below)

--crop box (default) classifies the padded GT box. That crop also contains neighbouring objects, so a hand next to
a parrot, a sailor in a boat or a rider on a horse often gets the neighbour's label and the object is then never
prompted. --crop masked blanks everything outside the object's mask (dilated slightly) to neutral gray first, so
CLIP sees only that object.

--pick largest --views 3 shows CLIP, per object, the 3 frames where its mask is largest (and averages the class
probabilities) instead of the first frame that clears MIN_AREA, which is often a heavily occluded sliver.

--debug stores every object's top-3 labels with probabilities; --sheet saves a contact sheet of crops with the
chosen label for a quick visual check. Edit prompts.json by hand where a label is wrong.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from typing import Callable, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

import io_utils as io

# The 36 MOSE v1 categories (Ding et al., ICCV 2023, Table 1) as (CLIP description, SAM 3 text prompt).
# Several people-with-a-vehicle/animal classes all map to the prompt "person"; "sedan" maps to "car".
CLASSES = [
    ("person", "person"), ("cyclist riding a bicycle", "person"), ("motorcyclist", "person"),
    ("driver in a car", "person"), ("person riding a horse", "person"),
    ("fish", "fish"), ("horse", "horse"), ("sheep", "sheep"), ("zebra", "zebra"), ("rabbit", "rabbit"),
    ("bird", "bird"), ("parrot", "parrot"), ("goose", "goose"), ("duck", "duck"), ("chicken", "chicken"),
    ("poultry", "poultry"), ("elephant", "elephant"), ("monkey", "monkey"), ("dog", "dog"), ("cat", "cat"),
    ("cow", "cow"), ("tiger", "tiger"), ("giraffe", "giraffe"), ("panda", "panda"), ("bear", "bear"),
    ("turtle", "turtle"), ("lizard", "lizard"),
    ("motorcycle", "motorcycle"), ("bicycle", "bicycle"), ("sedan car", "car"), ("bus", "bus"),
    ("truck", "truck"), ("airplane", "airplane"), ("boat", "boat"), ("vehicle", "vehicle"),
]
PROMPTS = sorted({p for _, p in CLASSES})
MIN_AREA = 600   # px; ignore tiny/occluded views when picking a crop (relaxed if a video has none)
FILL = (128, 128, 128)   # background colour for masked crops
DILATE = 2               # px; grow the mask a little so thin parts and edges are not clipped


def _crop(img: Image.Image, m: np.ndarray, masked: bool) -> Image.Image:
    from scipy.ndimage import binary_dilation
    x1, y1, x2, y2 = io.mask_to_box(m)
    pad = 0.15 * max(x2 - x1, y2 - y1)
    box = (int(max(0, x1 - pad)), int(max(0, y1 - pad)), int(min(img.width, x2 + pad)), int(min(img.height, y2 + pad)))
    crop = img.crop(box)
    if masked:
        keep = binary_dilation(m, iterations=DILATE)[box[1]:box[3], box[0]:box[2]]
        arr = np.array(crop)
        arr[~keep] = FILL
        crop = Image.fromarray(arr)
    return crop


def object_views(root: str, video: str, selected: List[str], k: int = 1, pick: str = "first",
                 masked: bool = False, min_area: int = None) -> Dict[int, List[Image.Image]]:
    """{gt_id: [up to k RGB crops]}.

    pick="first":   the first selected frame where the object's mask is >= min_area (original behaviour, k=1).
    pick="largest": the k selected frames where the mask is largest (the least occluded views).
    masked=True paints everything outside the object's (slightly dilated) mask with FILL."""
    min_area = MIN_AREA if min_area is None else min_area
    cand: Dict[int, List[Tuple[int, str]]] = {}
    for n in selected:
        for i, m in io.gt_masks(io.read_gt_ids(root, video, n)).items():
            a = int(m.sum())
            if a >= min_area:
                cand.setdefault(i, []).append((a, n))
    chosen: Dict[int, List[str]] = {}
    for i, lst in cand.items():
        lst = lst[:1] if pick == "first" else sorted(lst, key=lambda t: -t[0])[:k]
        chosen[i] = [n for _, n in lst]
    need: Dict[str, List[int]] = {}
    for i, ns in chosen.items():
        for n in ns:
            need.setdefault(n, []).append(i)
    views: Dict[int, List[Image.Image]] = {i: [] for i in chosen}
    for n in sorted(need):
        gts = io.gt_masks(io.read_gt_ids(root, video, n))
        img = Image.open(io.frame_path(root, video, n)).convert("RGB")
        for i in need[n]:
            views[i].append(_crop(img, gts[i], masked))
    return views


def object_crops(root: str, video: str, selected: List[str], min_area: int = None,
                 masked: bool = False) -> Dict[int, Image.Image]:
    """{gt_id: one RGB crop} (first sufficiently large view); see object_views."""
    return {i: v[0] for i, v in object_views(root, video, selected, 1, "first", masked, min_area).items()}


def clip_classifier(model_name: str, device: str) -> Callable[[List[Image.Image]], np.ndarray]:
    """Returns f(crops) -> (N, len(CLASSES)) probabilities."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    proc = CLIPProcessor.from_pretrained(model_name)
    text = proc(text=[f"a photo of a {c}." for c, _ in CLASSES], return_tensors="pt", padding=True).to(device)

    def f(crops):
        out = []
        with torch.no_grad():
            for i in range(0, len(crops), 16):
                x = proc(images=crops[i:i + 16], return_tensors="pt").to(device)
                # plain forward pass: logits_per_image is (images, texts) with CLIP's learned scale applied
                logits = model(input_ids=text["input_ids"], attention_mask=text["attention_mask"],
                               pixel_values=x["pixel_values"]).logits_per_image
                out.append(logits.softmax(-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(CLASSES)))
    return f


def prompt_probs(p: np.ndarray) -> Dict[str, float]:
    """Sum class probabilities per SAM prompt (so the person-like classes pool their evidence)."""
    out: Dict[str, float] = {}
    for (_, prompt), x in zip(CLASSES, p):
        out[prompt] = out.get(prompt, 0.0) + float(x)
    return out


def label_dataset(root: str, videos: List[str], classify, manifest: io.Manifest,
                  masked: bool = False, views: int = 1, pick: str = "first") -> Tuple[dict, dict, list]:
    prompts, debug, sheet = {}, {}, []
    for v in videos:
        sel = manifest.selected(v) if manifest.ok else io.frame_names(root, v)
        vw = object_views(root, v, sel, views, pick, masked) or object_views(root, v, sel, views, pick, masked, min_area=50)
        if not vw:
            continue
        ids = sorted(vw)
        flat = [c for i in ids for c in vw[i]]
        probs = classify(flat)
        labels, pos = [], 0
        debug[v] = {}
        for i in ids:
            n = len(vw[i])
            p = np.mean(probs[pos:pos + n], axis=0)       # average class probabilities over the object's views
            pos += n
            pp = prompt_probs(p)
            top = sorted(pp.items(), key=lambda kv: -kv[1])[:3]
            debug[v][str(i)] = [(k, round(x, 3)) for k, x in top]
            labels.append(top[0][0])
            sheet.append((vw[i][0], f"{v}:{i} {top[0][0]} {top[0][1]:.2f}"))
        prompts[v] = [c for c, _ in Counter(labels).most_common()]
    return prompts, debug, sheet


def contact_sheet(items, path, cols=6, size=160):
    rows = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * size, rows * (size + 14)), "white")
    d = ImageDraw.Draw(canvas)
    for k, (im, text) in enumerate(items):
        r, c = divmod(k, cols)
        t = im.copy()
        t.thumbnail((size, size))
        canvas.paste(t, (c * size, r * (size + 14)))
        d.text((c * size + 2, r * (size + 14) + size), text[:26], fill="black")
    canvas.save(path, quality=85)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--debug", default=None)
    p.add_argument("--sheet", default=None)
    p.add_argument("--crop", choices=["box", "masked"], default="box",
                   help="box: padded GT box (original behaviour); masked: only the object's own pixels")
    p.add_argument("--pick", choices=["first", "largest"], default="first",
                   help="first: first frame with a big enough mask; largest: the least occluded frames")
    p.add_argument("--views", type=int, default=1, help="views per object (class probabilities are averaged)")
    p.add_argument("--model", default="openai/clip-vit-large-patch14")
    p.add_argument("--device", default=None)
    p.add_argument("--max-videos", type=int, default=None)
    p.add_argument("--compare", default=None, help="older prompts.json: list the videos whose prompts changed")
    p.add_argument("--changed-out", default=None, help="write the changed video names here (one per line)")
    a = p.parse_args()
    manifest = io.Manifest(a.data_root)
    videos = manifest.video_ids() if manifest.ok else io.list_videos(a.data_root)
    if a.max_videos:
        videos = videos[: a.max_videos]
    device = a.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    prompts, debug, sheet = label_dataset(a.data_root, videos, clip_classifier(a.model, device), manifest,
                                            masked=(a.crop == "masked"), views=a.views, pick=a.pick)
    json.dump(prompts, open(a.out, "w"), indent=1, sort_keys=True)
    if a.debug:
        json.dump(debug, open(a.debug, "w"), indent=1, sort_keys=True)
    if a.sheet:
        contact_sheet(sheet, a.sheet)
    if a.compare:
        old = json.load(open(a.compare))
        changed = sorted(v for v in set(old) | set(prompts) if sorted(old.get(v, ["object"])) != sorted(prompts.get(v, ["object"])))
        print(f"{len(changed)} videos changed prompts vs {a.compare}")
        if a.changed_out:
            open(a.changed_out, "w").write("\n".join(changed) + "\n")
    counts = Counter(c for cs in prompts.values() for c in cs)
    print(f"{len(prompts)}/{len(videos)} videos labelled; top labels: {counts.most_common(20)}")
    print(f"prompts per video: {sorted(Counter(len(c) for c in prompts.values()).items())}")


if __name__ == "__main__":
    main()
