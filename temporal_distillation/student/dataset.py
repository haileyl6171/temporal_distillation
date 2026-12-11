"""Paired teacher targets for training; independent GT instances for validation."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from ..teacher import io_utils as io
from .temperature import temper_logits, temper_probs

BINS = ("low", "medium", "high")


def _manifest(root):
    manifest = io.Manifest(str(root))
    if not manifest.ok:
        raise FileNotFoundError(f"Prepared MOSE manifest required: {root}/manifest.json")
    return manifest


def fixed_population(manifest, split):
    """Expected instance keys and occlusion bins, independent of teacher or GT reads."""
    expected = {}
    for video in manifest.video_ids([split]):
        gid = manifest.target_id(video)
        if gid is None or gid <= 0:
            raise ValueError(f"Missing fixed target for {video}")
        levels = manifest.levels(video)
        for frame in manifest.selected(video):
            key = (video, frame, gid)
            if key in expected or levels.get(frame) not in BINS:
                raise ValueError(f"Invalid selected frame: {key}")
            expected[key] = levels[frame]
    if not expected:
        raise ValueError(f"Empty {split} selection")
    return expected


def load_soft_predictions(root, mode, video):
    pred = io.VideoPredictions.load(io.pred_path(root, mode, video))
    if (pred.mode != mode or pred.mask_data.ndim != 3
            or pred.frame_idx.shape != (len(pred.mask_data),)
            or not np.issubdtype(pred.frame_idx.dtype, np.integer)
            or np.any((pred.frame_idx < 0) | (pred.frame_idx >= len(pred.frame_names)))):
        raise ValueError(f"Invalid prediction references: {mode}/{video}")
    if pred.mask_kind not in ("prob", "logit") and not (
            pred.mask_kind == "binary" and len(pred.mask_data) == 0):
        raise ValueError(f"Expected soft teacher predictions: {mode}/{video}")
    return pred


def _image(root, video, frame):
    with Image.open(io.frame_path(str(root), video, frame)) as image:
        return np.array(image.convert("RGB"))


def collate_samples(samples):
    """Keep native image/mask sizes; the model stacks only transformed images."""
    return samples


class DistillationDataset(Dataset):
    def __init__(self, data_root, teacher_root, pairs_path, teacher_mode, soft=False, sample_policy="paired",
                 temperatures=None):
        if teacher_mode not in ("image", "video"):
            raise ValueError("teacher_mode must be image or video")
        if sample_policy not in ("paired", "all") or (sample_policy == "all" and not soft):
            raise ValueError("All-instance supervision requires soft targets")
        self.all_instances = sample_policy == "all"
        if temperatures is not None and not soft:
            raise ValueError("Temperature scaling applies to soft targets only")
        # {"image": T, "video": T} or None (raw teacher output); only this arm's mode is used
        self.temperature = None if temperatures is None else float(temperatures[teacher_mode])
        self.soft = bool(soft)   # True: float32 probabilities in [0, 1] instead of thresholded bool masks
        self.root = str(data_root)
        self.teacher_root = str(teacher_root)
        self.mode = teacher_mode
        manifest = _manifest(self.root)
        selected = {v: set(manifest.selected(v)) for v in manifest.video_ids(["train"])}
        levels = {v: manifest.levels(v) for v in selected}
        self.records = []
        seen = set()
        min_det = -1 if self.all_instances else 0
        with open(pairs_path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                v = r["video"]
                if v not in manifest.videos or r["split"] != manifest.videos[v]["split"]:
                    raise ValueError(f"Pair/manifest split mismatch: {v}")
                if r["split"] != "train":
                    if self.all_instances:
                        raise ValueError("Expected training records only")
                    continue
                key = (v, r["frame"], r["gt_id"])
                if (r["frame"] not in selected[v] or r["bin"] not in BINS
                        or r["bin"] != levels[v][r["frame"]] or key in seen
                        or r["gt_id"] <= 0
                        or any(type(r[k]) is not int or r[k] < min_det for k in ("det_image", "det_video"))
                        or (manifest.target_id(v) is not None and r["gt_id"] != manifest.target_id(v))):
                    raise ValueError(f"Invalid or duplicate training pair: {key}")
                seen.add(key)
                self.records.append(r)
        if self.all_instances and seen != fixed_population(manifest, "train").keys():
            raise ValueError("Training instances differ from fixed selection")
        if not self.records:
            raise ValueError("No training pairs found")
        # Fail early on missing files in either arm (not silently use different samples).
        self.bundles = {}
        for v in sorted({r["video"] for r in self.records}):
            bundle = Path(self.teacher_root) / f"{v}.npz"
            if not self.all_instances and bundle.is_file():
                self.bundles[v] = bundle
                continue
            for mode in ("image", "video"):
                path = io.pred_path(self.teacher_root, mode, v)
                if not Path(path).is_file():
                    raise FileNotFoundError(path)

    @lru_cache(maxsize=2)
    def _predictions(self, video):
        if self.all_instances:
            return load_soft_predictions(self.teacher_root, self.mode, video)
        return io.VideoPredictions.load(io.pred_path(self.teacher_root, self.mode, video))

    @lru_cache(maxsize=2)
    def _packed_masks(self, video):
        with np.load(self.bundles[video], allow_pickle=False) as bundle:
            rows = {(frame, gid): i for i, (frame, gid) in
                    enumerate(zip(bundle["frame"], bundle["gt_id"]))}
            return tuple(bundle["hw"]), rows, bundle[f"{self.mode}_mask"]

    def _teacher_mask(self, r, hw):
        v, frame = r["video"], r["frame"]
        if v in self.bundles:
            if self.soft:
                raise ValueError("Soft targets need raw image/ and video/ teacher outputs, not a packed bundle")
            mask_hw, rows, masks = self._packed_masks(v)
            key = (frame, r["gt_id"])
            h, w = hw
            if (mask_hw != hw or key not in rows
                    or masks.shape != (len(rows), (h * w + 7) // 8)):
                raise ValueError(f"Invalid bundled teacher reference: {v}/{frame}/{r['gt_id']}")
            return np.unpackbits(masks[rows[key]], count=h * w, bitorder="big").reshape(hw).astype(bool)

        pred = self._predictions(v)
        det, fi = r[f"det_{self.mode}"], r["frame_idx"]
        if (pred.mode != self.mode or pred.mask_kind not in ("binary", "logit", "prob")
                or type(fi) is not int or not 0 <= fi < len(pred.frame_names)
                or pred.frame_names[fi] != frame
                or tuple(pred.frame_hw) != hw):
            raise ValueError(f"Invalid teacher reference: {v}/{frame}, {self.mode}, row {det}")
        if self.all_instances and det == -1:
            return np.zeros(hw, dtype=np.float32)
        if not 0 <= det < len(pred.mask_data) or pred.frame_idx[det] != fi:
            raise ValueError(f"Invalid teacher reference: {v}/{frame}, {self.mode}, row {det}")
        if self.soft:
            if pred.mask_kind == "binary":
                raise ValueError(f"Soft targets need logit or prob teacher outputs: {v}, {self.mode}")
            h, w = hw
            m = cv2.resize(pred.mask_data[det].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            if not np.isfinite(m).all():
                raise ValueError(f"Nonfinite soft target: {v}/{frame}")
            if self.temperature is not None:
                if pred.mask_kind == "logit":
                    return temper_logits(m, self.temperature)
                return temper_probs(m, self.temperature)
            if pred.mask_kind == "logit":
                m = 1.0 / (1.0 + np.exp(-np.clip(m, -30.0, 30.0)))
            return np.clip(m, 0.0, 1.0).astype(np.float32)
        return pred.binary_masks(np.array([det]))[0]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        v, frame = r["video"], r["frame"]
        image = _image(self.root, v, frame)
        box = np.asarray(r["gt_box_xyxy"], dtype=np.float32)
        h, w = image.shape[:2]
        if (box.shape != (4,) or not np.isfinite(box).all() or not
                (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)):
            raise ValueError(f"Invalid GT box: {v}/{frame}")
        mask = self._teacher_mask(r, (h, w))
        return dict(image=image, box=box, teacher_mask=mask,
                    video=v, frame=frame, gt_id=r["gt_id"], bin=r["bin"])


class ValidationDataset(Dataset):
    """Selected target instances (or all visible objects for legacy manifests)."""
    def __init__(self, data_root, split="validation"):
        if split not in ("validation", "eval"):
            raise ValueError("Expected validation or eval split")
        self.root = str(data_root)
        manifest = _manifest(self.root)
        self.records = []
        for v in manifest.video_ids([split]):
            levels = manifest.levels(v)
            for frame in manifest.selected(v):
                level = levels[frame]
                if level not in BINS:
                    raise ValueError(f"Invalid validation bin: {v}/{frame}: {level}")
                for gid in manifest.gt_masks(self.root, v, frame):
                    self.records.append((v, frame, int(gid), level))
        if any(manifest.target_id(v) is not None for v in manifest.video_ids([split])):
            expected = fixed_population(manifest, split)
            if {(v, f, gid): b for v, f, gid, b in self.records} != expected or len(self.records) != len(expected):
                raise ValueError(f"GT instances differ from {split} selection")
        if not self.records:
            raise ValueError("No validation objects found")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        v, frame, gid, level = self.records[index]
        image = _image(self.root, v, frame)
        mask = io.read_gt_ids(self.root, v, frame) == gid
        if mask.shape != image.shape[:2] or not mask.any():
            raise ValueError(f"Invalid GT mask: {v}/{frame}/{gid}")
        return dict(image=image, box=np.asarray(io.mask_to_box(mask), dtype=np.float32),
                    gt_mask=mask, video=v, frame=frame, gt_id=gid, bin=level)
