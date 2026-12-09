"""Dataset reading and teacher-output I/O (no SAM 3 dependency; CPU only).

Assumed MOSE layout (DAVIS / YouTube-VOS style):
    <root>/JPEGImages/<video>/00000.jpg ...
    <root>/Annotations/<video>/00000.png ...   (palette PNG, pixel value = object id, 0 = background)
If <root>/manifest.json exists (the prepared MOSE v1 subset), it supplies the train/validation/eval split,
the 25 selected frames per video, and a low/medium/high occlusion level per frame.
"""
from __future__ import annotations

import json
import io
import os
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
def list_videos(root: str, split_file: Optional[str] = None) -> List[str]:
    """Video names under <root>/JPEGImages, optionally restricted to a text/JSON split file."""
    if split_file:
        with open(split_file) as f:
            txt = f.read().strip()
        if split_file.endswith(".json"):
            data = json.loads(txt)
            return list(data["videos"] if isinstance(data, dict) else data)
        return [l.strip() for l in txt.splitlines() if l.strip()]
    d = os.path.join(root, "JPEGImages")
    return sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)))


class Manifest:
    """<root>/manifest.json of the prepared MOSE v1 subset. `.ok` is False when the file is absent."""

    def __init__(self, root: str):
        p = os.path.join(root, "manifest.json")
        self.ok = os.path.exists(p)
        self.videos: Dict[str, dict] = {}
        if self.ok:
            with open(p) as f:
                m = json.load(f)
            if m.get("version") != 1:
                raise ValueError(f"Unsupported manifest version: {m.get('version')}")
            self.videos = m["videos"]

    def video_ids(self, splits: Optional[List[str]] = None) -> List[str]:
        return sorted(v for v, d in self.videos.items() if not splits or d["split"] in splits)

    def selected(self, video: str) -> List[str]:
        return list(self.videos[video]["selected_frame_ids"])

    def levels(self, video: str) -> Dict[str, str]:
        return {f["frame_id"]: f["level"] for f in self.videos[video]["frames"]}

    def target_id(self, video: str) -> Optional[int]:
        """Fixed track ID, or None for the legacy all-instance protocol."""
        value = self.videos.get(video, {}).get("target_object_id")
        return None if value is None else int(value)

    def gt_masks(self, root: str, video: str, name: str) -> Dict[int, np.ndarray]:
        return gt_masks(read_gt_ids(root, video, name), self.target_id(video))


def frame_names(root: str, video: str) -> List[str]:
    d = os.path.join(root, "JPEGImages", video)
    return sorted(os.path.splitext(x)[0] for x in os.listdir(d) if x.lower().endswith((".jpg", ".jpeg", ".png")))


def frame_path(root: str, video: str, name: str) -> str:
    d = os.path.join(root, "JPEGImages", video)
    for ext in (".jpg", ".jpeg", ".png"):
        p = os.path.join(d, name + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{video}/{name}")


def read_gt_ids(root: str, video: str, name: str) -> np.ndarray:
    """Return the (H, W) integer id map for a frame (0 = background)."""
    p = os.path.join(root, "Annotations", video, name + ".png")
    # PIL keeps palette indices (= object ids) for 'P' mode PNGs; do not convert to RGB.
    if os.path.isfile(p):
        with Image.open(p) as image:
            return np.array(image)
    packed = os.path.join(root, "Annotations", video, "unselected.zip")
    with zipfile.ZipFile(packed) as archive:
        with Image.open(io.BytesIO(archive.read(name + ".png"))) as image:
            return np.array(image)


def gt_masks(id_map: np.ndarray, target_id: Optional[int] = None) -> Dict[int, np.ndarray]:
    """{object_id: bool mask} for all objects present (non-empty) in a frame."""
    if target_id is not None:
        mask = id_map == target_id
        return {target_id: mask} if mask.any() else {}
    return {int(i): id_map == i for i in np.unique(id_map) if i != 0}


def mask_to_box(mask: np.ndarray) -> Optional[List[float]]:
    """Tight xyxy box (pixel coords, x1/y1 exclusive-end) or None for an empty mask."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def load_prompts(path: Optional[str], videos: List[str], default: str) -> Dict[str, List[str]]:
    """prompts.json: {video: "text"} or {video: ["text1", "text2"]}. Missing videos get `default`."""
    table: Dict[str, object] = {}
    if path:
        with open(path) as f:
            table = json.load(f)
    out = {}
    for v in videos:
        t = table.get(v, default)
        out[v] = [t] if isinstance(t, str) else list(t)
    return out


# ----------------------------------------------------------------------------
# Teacher outputs
# ----------------------------------------------------------------------------
@dataclass
class VideoPredictions:
    """All teacher detections for one video in one mode, stacked.

    mask_data: (N, h, w). dtype float16 for kind in {"logit", "prob"}, bool for kind == "binary".
    All N entries must share (h, w); frame_hw is the ORIGINAL frame size for later upsampling.
    """
    mode: str                  # "image" | "video"
    frame_names: List[str]
    frame_hw: tuple            # original (H, W)
    frame_idx: np.ndarray      # (N,) index into frame_names
    inst_id: np.ndarray        # (N,) track id (video) or per-frame detection index (image)
    prompt_idx: np.ndarray     # (N,) index into `prompts`
    score: np.ndarray          # (N,)
    box_xyxy: np.ndarray       # (N, 4) pixel coords on the original frame
    mask_data: np.ndarray      # (N, h, w)
    mask_kind: str             # "logit" | "prob" | "binary"
    prompts: List[str]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez_compressed(
            tmp,
            mode=self.mode,
            frame_names=np.array(self.frame_names),
            frame_hw=np.array(self.frame_hw, dtype=np.int32),
            frame_idx=self.frame_idx.astype(np.int32),
            inst_id=self.inst_id.astype(np.int32),
            prompt_idx=self.prompt_idx.astype(np.int16),
            score=self.score.astype(np.float32),
            box_xyxy=self.box_xyxy.astype(np.float32),
            mask_data=self.mask_data,
            mask_kind=self.mask_kind,
            prompts=np.array(self.prompts),
        )
        os.replace(tmp, path)  # atomic: a job killed mid-write never leaves a half file

    @staticmethod
    def load(path: str) -> "VideoPredictions":
        z = np.load(path, allow_pickle=False)
        return VideoPredictions(
            mode=str(z["mode"]),
            frame_names=[str(x) for x in z["frame_names"]],
            frame_hw=tuple(int(x) for x in z["frame_hw"]),
            frame_idx=z["frame_idx"],
            inst_id=z["inst_id"],
            prompt_idx=z["prompt_idx"],
            score=z["score"],
            box_xyxy=z["box_xyxy"],
            mask_data=z["mask_data"],
            mask_kind=str(z["mask_kind"]),
            prompts=[str(x) for x in z["prompts"]],
        )

    def binary_masks(self, idx: np.ndarray) -> np.ndarray:
        """Full-resolution bool masks for detections `idx`: (len(idx), H, W)."""
        H, W = self.frame_hw
        out = np.zeros((len(idx), H, W), dtype=bool)
        for k, i in enumerate(idx):
            m = self.mask_data[i]
            if self.mask_kind == "binary":
                if m.shape == (H, W):
                    out[k] = m
                else:
                    out[k] = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                continue
            up = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            out[k] = up > (0.0 if self.mask_kind == "logit" else 0.5)
        return out


def pred_path(out_dir: str, mode: str, video: str) -> str:
    return os.path.join(out_dir, mode, video + ".npz")
