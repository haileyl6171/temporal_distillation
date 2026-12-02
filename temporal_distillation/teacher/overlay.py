"""Draw GT vs. teacher masks for one video, to see *why* a video has low coverage.

Each row is a selected frame; columns: GT objects (green, with ids) | image-mode detections (red) | video-mode
detections (blue). Detections are labelled with their score.

  python teacher/overlay.py --data-root <root> --out-dir <teacher_outputs> --video 6728528d --out overlay.jpg
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

import io_utils as io

GREEN, RED, BLUE = (0, 200, 0), (0, 0, 230), (230, 80, 0)   # BGR


def outline(img, masks, color, labels=None):
    for k, m in enumerate(masks):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, color, max(2, img.shape[1] // 300))
        if labels is not None and len(cs):
            x, y, _, _ = cv2.boundingRect(max(cs, key=cv2.contourArea))
            cv2.putText(img, str(labels[k]), (x + 4, y + 26), cv2.FONT_HERSHEY_SIMPLEX, max(0.7, img.shape[1] / 1600), color, 2)
    return img


def panel(frame_bgr, masks, color, title, labels=None, width=560):
    img = outline(frame_bgr.copy(), masks, color, labels)
    img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])))
    cv2.putText(img, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
    cv2.putText(img, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 1)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-frames", type=int, default=3)
    a = p.parse_args()

    pi = io.VideoPredictions.load(io.pred_path(a.out_dir, "image", a.video))
    pv = io.VideoPredictions.load(io.pred_path(a.out_dir, "video", a.video))
    man = io.Manifest(a.data_root)
    names = pi.frame_names
    sel = [n for n in (man.selected(a.video) if man.ok else names) if n in names]
    pick = [sel[int(i)] for i in np.linspace(0, len(sel) - 1, min(a.n_frames, len(sel)))]
    rows = []
    for n in pick:
        f = names.index(n)
        frame = cv2.imread(io.frame_path(a.data_root, a.video, n))
        gt = io.gt_masks(io.read_gt_ids(a.data_root, a.video, n))
        cols = [panel(frame, list(gt.values()), GREEN, f"GT {n} ids={sorted(gt)}", sorted(gt))]
        for preds, color, title in ((pi, RED, "image"), (pv, BLUE, "video")):
            idx = np.where(preds.frame_idx == f)[0]
            ms = preds.binary_masks(idx) if len(idx) else []
            cols.append(panel(frame, ms, color, f"{title} '{'|'.join(preds.prompts)}' n={len(idx)}", [f"{s:.2f}" for s in preds.score[idx]]))
        rows.append(np.hstack(cols))
    cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"wrote {a.out} ({len(rows)} frames)")


if __name__ == "__main__":
    main()
