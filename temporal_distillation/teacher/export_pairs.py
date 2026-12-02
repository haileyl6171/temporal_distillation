"""Slim export of the student training pairs: binary masks only, ready to zip and send.

For every row of student_pairs.jsonl (restricted to --splits) this keeps the image-mode and the video-mode
binary mask (thresholded at 0.5 for image mode, already binary for video mode), bit-packed, plus the selected
frames and ground-truth PNGs of the exported videos. Everything else in the teacher outputs (all other
detections, probabilities) is left out.

  python teacher/export_pairs.py --data-root <root> --out-dir <teacher_outputs> --export-dir <dir> --splits train eval

Layout of <export-dir>:
  pairs.jsonl                  the filtered student_pairs.jsonl (row order = row order in the npz arrays)
  masks/<video>.npz            hw, frame (str), gt_id, image_mask, video_mask  (masks bit-packed, see load_masks)
  data/JPEGImages/<video>/, data/Annotations/<video>/   the selected frames and ground truth
  data/manifest.json           manifest restricted to the exported videos
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict

import numpy as np

import io_utils as io


def load_masks(path: str):
    """-> dict(frame, gt_id, image_mask, video_mask) with bool masks of shape (N, H, W)."""
    z = np.load(path, allow_pickle=False)
    H, W = (int(x) for x in z["hw"])

    def unpack(a):
        return np.unpackbits(a, axis=1, count=H * W).reshape(len(a), H, W).astype(bool)

    return dict(frame=[str(x) for x in z["frame"]], gt_id=z["gt_id"],
                image_mask=unpack(z["image_mask"]), video_mask=unpack(z["video_mask"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True, help="teacher outputs (image/, video/, student_pairs.jsonl)")
    p.add_argument("--export-dir", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "validation", "eval"])
    p.add_argument("--pairs", default=None, help="default: <out-dir>/student_pairs.jsonl")
    a = p.parse_args()

    manifest = io.Manifest(a.data_root)
    rows = [json.loads(l) for l in open(a.pairs or os.path.join(a.out_dir, "student_pairs.jsonl"))]
    rows = [r for r in rows if not manifest.ok or r["split"] in a.splits]
    by_video = defaultdict(list)
    for r in rows:
        by_video[r["video"]].append(r)

    os.makedirs(os.path.join(a.export_dir, "masks"), exist_ok=True)
    kept = []
    for v, rs in sorted(by_video.items()):
        pi = io.VideoPredictions.load(io.pred_path(a.out_dir, "image", v))
        pv = io.VideoPredictions.load(io.pred_path(a.out_dir, "video", v))
        mi = pi.binary_masks(np.array([r["det_image"] for r in rs]))
        mv = pv.binary_masks(np.array([r["det_video"] for r in rs]))
        H, W = pi.frame_hw
        np.savez_compressed(
            os.path.join(a.export_dir, "masks", v + ".npz"), hw=np.array([H, W]),
            frame=np.array([r["frame"] for r in rs]), gt_id=np.array([r["gt_id"] for r in rs]),
            image_mask=np.packbits(mi.reshape(len(rs), -1), axis=1),
            video_mask=np.packbits(mv.reshape(len(rs), -1), axis=1))
        kept += rs
        for kind, ext in (("JPEGImages", "jpg"), ("Annotations", "png")):
            dst = os.path.join(a.export_dir, "data", kind, v)
            os.makedirs(dst, exist_ok=True)
            frames = manifest.selected(v) if manifest.ok else sorted({r["frame"] for r in rs})
            for f in frames:
                src = os.path.join(a.data_root, kind, v, f"{f}.{ext}")
                if os.path.exists(src):
                    shutil.copy(src, dst)
        print(f"{v}: {len(rs)} pairs", flush=True)

    with open(os.path.join(a.export_dir, "pairs.jsonl"), "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    if manifest.ok:
        with open(os.path.join(a.export_dir, "data", "manifest.json"), "w") as f:
            json.dump(dict(version=1, videos={v: manifest.videos[v] for v in by_video}), f)
    print(f"exported {len(kept)} pairs from {len(by_video)} videos to {a.export_dir}")


if __name__ == "__main__":
    main()
