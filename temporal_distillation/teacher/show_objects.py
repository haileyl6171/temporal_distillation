"""One image per video for checking/hand-labelling categories: every GT object in its least-occluded frame.

Each row: the full frame with that object outlined in green (id and area in the title) | the object's masked
crop (what CLIP sees).

  python teacher/show_objects.py --data-root <root> --out-dir objects/ --videos 92162474 055fca57 f9884439
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

import io_utils as io
import overlay

GRAY = 128


def masked_crop(frame, m, height=315):
    x1, y1, x2, y2 = (int(v) for v in io.mask_to_box(m))
    pad = int(0.15 * max(x2 - x1, y2 - y1))
    y1, x1, y2, x2 = max(0, y1 - pad), max(0, x1 - pad), min(frame.shape[0], y2 + pad), min(frame.shape[1], x2 + pad)
    out = np.full_like(frame, GRAY)
    out[m] = frame[m]
    out = out[y1:y2, x1:x2]
    s = height / out.shape[0]
    return cv2.resize(out, (max(1, int(out.shape[1] * s)), height))


def video_sheet(root, video, width=560, crop_w=420):
    man = io.Manifest(root)
    sel = man.selected(video) if man.ok else io.frame_names(root, video)
    best = {}                                    # gt_id -> (area, frame_name)
    for n in sel:
        for i, m in io.gt_masks(io.read_gt_ids(root, video, n)).items():
            a = int(m.sum())
            if i not in best or a > best[i][0]:
                best[i] = (a, n)
    rows = []
    for i in sorted(best):
        a, n = best[i]
        frame = cv2.imread(io.frame_path(root, video, n))
        m = io.gt_masks(io.read_gt_ids(root, video, n))[i]
        left = overlay.panel(frame, [m], overlay.GREEN, f"{video} obj {i}  frame {n}  {a}px", None, width)
        crop = masked_crop(frame, m, left.shape[0])
        canvas = np.full((left.shape[0], crop_w, 3), 255, np.uint8)
        c = crop[:, :crop_w]
        canvas[:, :c.shape[1]] = c
        rows.append(np.hstack([left, canvas]))
    return np.vstack(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--videos", nargs="+", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for v in a.videos:
        path = os.path.join(a.out_dir, f"{v}_objects.jpg")
        cv2.imwrite(path, video_sheet(a.data_root, v), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("wrote", path)


if __name__ == "__main__":
    main()
