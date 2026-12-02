"""Export the teacher's binary mask for EVERY ground-truth object-frame of the chosen splits.

Unlike export_pairs.py (only object-frames matched in both modes), this keeps all rows of per_object.csv:
for each (video, frame, gt object) and each mode, the matched teacher mask (Hungarian, IoU >= --match-thr),
or an all-zero mask when the teacher missed that object.

  python teacher/export_full.py --data-root <root> --out-dir <teacher_outputs> --export-dir <dir> --splits eval

Layout of <export-dir>:
  rows.jsonl                   one row per object-frame: video, split, frame, gt_id, bin, gt_area,
                               matched_image, iou_image, matched_video, iou_video   (row order = array order)
  masks/<video>.npz            hw, frame (str), gt_id, matched_image, matched_video, image_mask, video_mask
                               (masks bit-packed, see load_full; unmatched -> all False)
  data/JPEGImages/<video>/, data/Annotations/<video>/   selected frames and ground truth
  data/manifest.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np

import io_utils as io
import matching as mt


def load_full(path: str):
    """-> dict(frame, gt_id, matched_image, matched_video, image_mask, video_mask); masks bool (N, H, W)."""
    z = np.load(path, allow_pickle=False)
    H, W = (int(x) for x in z["hw"])

    def unpack(a):
        return np.unpackbits(a, axis=1, count=H * W).reshape(len(a), H, W).astype(bool)

    return dict(frame=[str(x) for x in z["frame"]], gt_id=z["gt_id"], matched_image=z["matched_image"],
                matched_video=z["matched_video"], image_mask=unpack(z["image_mask"]), video_mask=unpack(z["video_mask"]))


def _per_frame(preds):
    out = {}
    for f in np.unique(preds.frame_idx):
        idx = np.where(preds.frame_idx == f)[0]
        out[int(f)] = (idx, preds.binary_masks(idx))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--export-dir", required=True)
    p.add_argument("--splits", nargs="+", default=["eval"])
    p.add_argument("--match-thr", type=float, default=0.5)
    a = p.parse_args()

    manifest = io.Manifest(a.data_root)
    os.makedirs(os.path.join(a.export_dir, "masks"), exist_ok=True)
    allrows, done = [], []
    for v in manifest.video_ids(a.splits):
        pi = io.VideoPredictions.load(io.pred_path(a.out_dir, "image", v)) if os.path.exists(io.pred_path(a.out_dir, "image", v)) else None
        pv = io.VideoPredictions.load(io.pred_path(a.out_dir, "video", v)) if os.path.exists(io.pred_path(a.out_dir, "video", v)) else None
        if pi is None or pv is None:
            print(f"skip {v}: need both modes", flush=True)
            continue
        names, sel, lvl = pi.frame_names, set(manifest.selected(v)), manifest.levels(v)
        gt_by_frame = {}
        for f, n in enumerate(names):
            if n in sel:
                g = io.gt_masks(io.read_gt_ids(a.data_root, v, n))
                if g:
                    gt_by_frame[f] = g
        ri = mt.evaluate_video(gt_by_frame, _per_frame(pi), a.match_thr)
        rv = mt.evaluate_video(gt_by_frame, _per_frame(pv), a.match_thr)
        H, W = pi.frame_hw
        n = len(ri)
        mi, mv = np.zeros((n, H, W), bool), np.zeros((n, H, W), bool)
        for k, (a_, b_) in enumerate(zip(ri, rv)):
            assert (a_["frame_idx"], a_["gt_id"]) == (b_["frame_idx"], b_["gt_id"])
            if a_["matched"]:
                mi[k] = pi.binary_masks(np.array([a_["det"]]))[0]
            if b_["matched"]:
                mv[k] = pv.binary_masks(np.array([b_["det"]]))[0]
            allrows.append(dict(video=v, split=manifest.videos[v]["split"], frame=names[a_["frame_idx"]],
                                gt_id=int(a_["gt_id"]), bin=lvl.get(names[a_["frame_idx"]], "all"), gt_area=a_["gt_area"],
                                matched_image=int(a_["matched"]), iou_image=round(a_["iou"], 4),
                                matched_video=int(b_["matched"]), iou_video=round(b_["iou"], 4)))
        np.savez_compressed(
            os.path.join(a.export_dir, "masks", v + ".npz"), hw=np.array([H, W]),
            frame=np.array([names[r["frame_idx"]] for r in ri]), gt_id=np.array([r["gt_id"] for r in ri]),
            matched_image=np.array([r["matched"] for r in ri]), matched_video=np.array([r["matched"] for r in rv]),
            image_mask=np.packbits(mi.reshape(n, -1), axis=1), video_mask=np.packbits(mv.reshape(n, -1), axis=1))
        for kind, ext in (("JPEGImages", "jpg"), ("Annotations", "png")):
            dst = os.path.join(a.export_dir, "data", kind, v)
            os.makedirs(dst, exist_ok=True)
            for f in manifest.selected(v):
                src = os.path.join(a.data_root, kind, v, f"{f}.{ext}")
                if os.path.exists(src):
                    shutil.copy(src, dst)
        done.append(v)
        print(f"{v}: {n} object-frames", flush=True)

    with open(os.path.join(a.export_dir, "rows.jsonl"), "w") as f:
        for r in allrows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(a.export_dir, "data", "manifest.json"), "w") as f:
        json.dump(dict(version=1, videos={v: manifest.videos[v] for v in done}), f)
    print(f"exported {len(allrows)} object-frames from {len(done)} videos to {a.export_dir}")


if __name__ == "__main__":
    main()
