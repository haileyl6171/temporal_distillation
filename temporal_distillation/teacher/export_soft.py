"""Export SOFT teacher masks (probabilities) for every ground-truth object-frame of the chosen splits.

Same rows and layout as export_full.py, but instead of bit-packed binary masks each mode stores the matched
detection's probability map at the teacher's native mask resolution (no resizing here). Video logits go
through a sigmoid; image-mode probabilities are copied as stored. Unmatched -> all zeros (check matched_*).
Matching is identical to export_full.py (Hungarian IoU >= --match-thr on the thresholded masks).

  python teacher/export_soft.py --data-root <root> --out-dir <teacher_outputs_soft> --export-dir <dir> \
      --splits train validation eval [--dtype float16|uint8]

<export-dir>/masks/<video>.npz  keys: frame (str), gt_id, matched_image, matched_video,
                                      image_prob (N, h_i, w_i), video_prob (N, h_v, w_v), frame_hw
                                (uint8 stores round(p*255); decode with load_soft)
<export-dir>/rows.jsonl, data/JPEGImages, data/Annotations, data/manifest.json   as in export_full.py
To use a prob map as a full-resolution target: cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import cv2  # noqa: F401  (kept so a missing cv2 fails here, not mid-export)
import numpy as np

import io_utils as io
import matching as mt
from export_full import _per_frame


def _prob(preds, i, dtype):
    m = preds.mask_data[i].astype(np.float32)
    if preds.mask_kind == "binary":
        raise SystemExit(f"{preds.mode} outputs are binary; point --out-dir at the soft rerun")
    p = 1.0 / (1.0 + np.exp(-m)) if preds.mask_kind == "logit" else np.clip(m, 0.0, 1.0)
    return np.round(p * 255).astype(np.uint8) if dtype == "uint8" else p.astype(np.float16)


def load_soft(path: str):
    """-> dict(frame, gt_id, matched_image, matched_video, image_prob, video_prob float32 in [0,1])."""
    z = np.load(path, allow_pickle=False)
    f = (lambda a: a.astype(np.float32) / 255.0) if z["image_prob"].dtype == np.uint8 else (lambda a: a.astype(np.float32))
    return dict(frame=[str(x) for x in z["frame"]], gt_id=z["gt_id"], matched_image=z["matched_image"],
                matched_video=z["matched_video"], image_prob=f(z["image_prob"]), video_prob=f(z["video_prob"]),
                frame_hw=tuple(int(x) for x in z["frame_hw"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--export-dir", required=True)
    p.add_argument("--splits", nargs="+", default=["eval"])
    p.add_argument("--match-thr", type=float, default=0.5)
    p.add_argument("--dtype", choices=["float16", "uint8"], default="float16")
    p.add_argument("--max-videos", type=int, default=None, help="smoke test")
    a = p.parse_args()

    manifest = io.Manifest(a.data_root)
    os.makedirs(os.path.join(a.export_dir, "masks"), exist_ok=True)
    allrows, done = [], []
    for v in manifest.video_ids(a.splits)[: a.max_videos]:
        pa, pb = io.pred_path(a.out_dir, "image", v), io.pred_path(a.out_dir, "video", v)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            print(f"skip {v}: need both modes", flush=True)
            continue
        pi, pv = io.VideoPredictions.load(pa), io.VideoPredictions.load(pb)
        names, sel, lvl = pi.frame_names, set(manifest.selected(v)), manifest.levels(v)
        gt_by_frame = {}
        for f, n in enumerate(names):
            if n in sel:
                g = io.gt_masks(io.read_gt_ids(a.data_root, v, n))
                if g:
                    gt_by_frame[f] = g
        ri = mt.evaluate_video(gt_by_frame, _per_frame(pi), a.match_thr)
        rv = mt.evaluate_video(gt_by_frame, _per_frame(pv), a.match_thr)
        n = len(ri)
        dt = np.uint8 if a.dtype == "uint8" else np.float16
        zi = np.zeros((n,) + pi.mask_data.shape[1:], dt) if len(pi.mask_data) else np.zeros((n, 1, 1), dt)
        zv = np.zeros((n,) + pv.mask_data.shape[1:], dt) if len(pv.mask_data) else np.zeros((n, 1, 1), dt)
        for k, (a_, b_) in enumerate(zip(ri, rv)):
            assert (a_["frame_idx"], a_["gt_id"]) == (b_["frame_idx"], b_["gt_id"])
            if a_["matched"]:
                zi[k] = _prob(pi, a_["det"], a.dtype)
            if b_["matched"]:
                zv[k] = _prob(pv, b_["det"], a.dtype)
            allrows.append(dict(video=v, split=manifest.videos[v]["split"], frame=names[a_["frame_idx"]],
                                gt_id=int(a_["gt_id"]), bin=lvl.get(names[a_["frame_idx"]], "all"), gt_area=a_["gt_area"],
                                matched_image=int(a_["matched"]), iou_image=round(a_["iou"], 4),
                                matched_video=int(b_["matched"]), iou_video=round(b_["iou"], 4)))
        np.savez_compressed(
            os.path.join(a.export_dir, "masks", v + ".npz"), frame_hw=np.array(pi.frame_hw),
            frame=np.array([names[r["frame_idx"]] for r in ri]), gt_id=np.array([r["gt_id"] for r in ri]),
            matched_image=np.array([r["matched"] for r in ri]), matched_video=np.array([r["matched"] for r in rv]),
            image_prob=zi, video_prob=zv)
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
