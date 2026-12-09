"""Read the prepared MOSE v1 dataset and align its image and SAM 3 outputs."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import random


DEFAULT_ROOT = Path(__file__).resolve().parent / "data" / "mosev1"
# The prepared SAIL-VOS folder uses the same manifest and layout (see build_sailvos.py).
SAILVOS_ROOT = DEFAULT_ROOT.parent / "sailvos"
LEVELS = ("low", "medium", "high")


@dataclass(frozen=True)
class Frame:
    video_id: str
    split: str
    frame_id: str
    frame_index: int
    image_path: Path
    mask_path: Path
    score: float | None
    level: str
    object_scores: Mapping[int, float]

    def read_mask(self):
        """Read the ground-truth ID map, including a packed non-selected frame."""
        import io
        import zipfile
        import numpy as np
        from PIL import Image
        if self.mask_path.is_file():
            with Image.open(self.mask_path) as image:
                return np.array(image)
        with zipfile.ZipFile(self.mask_path.parent / "unselected.zip") as archive:
            with Image.open(io.BytesIO(archive.read(self.mask_path.name))) as image:
                return np.array(image)


@dataclass(frozen=True)
class Video:
    video_id: str
    split: str
    jpeg_directory: Path
    frames: tuple[Frame, ...]


@dataclass(frozen=True)
class VideoPrediction:
    frame: Frame
    outputs: Any


class MoseDataset:
    def __init__(self, root: Path | str = DEFAULT_ROOT):
        self.root = Path(root).resolve()
        with (self.root / "manifest.json").open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        if manifest.get("version") != 1:
            raise ValueError(f"Unsupported MOSE manifest version: {manifest.get('version')}")
        self.seed = manifest["seed"]
        self.band_cutoffs = tuple(manifest["band_cutoffs"])
        self._videos = manifest["videos"]
        self._object_labels = None

    def object_labels(self, video_id: str) -> dict[int, dict]:
        """Source object metadata and optional derived text prompts (SAIL-VOS)."""
        if video_id not in self._videos:
            raise KeyError(video_id)
        if self._object_labels is None:
            with (self.root / "object_labels.json").open(encoding="utf-8") as stream:
                self._object_labels = json.load(stream)
        return {int(oid): dict(label) for oid, label in self._object_labels[video_id].items()}

    def object_ids_for_prompt(self, video_id: str, prompt: str) -> tuple[int, ...]:
        """All instance IDs matching a derived semantic prompt in a video."""
        return tuple(sorted(oid for oid, label in self.object_labels(video_id).items()
                            if label["prompt"] == prompt))

    def target_object_id(self, video_id: str) -> int:
        """The fixed SAIL-VOS track selected for this video."""
        return int(self._videos[video_id]["target_object_id"])

    def video_ids(self, split: str | None = None) -> tuple[str, ...]:
        if split not in (None, "train", "validation", "eval"):
            raise ValueError(f"Unknown split: {split!r}")
        return tuple(v for v, data in self._videos.items() if split is None or data["split"] == split)

    def get_video(self, video_id: str) -> Video:
        data = self._videos[video_id]
        jpeg_directory = self.root / data["jpeg_directory"]
        mask_directory = self.root / data["annotation_directory"]
        frames = []
        for index, item in enumerate(data["frames"]):
            stem = item["frame_id"]
            frames.append(Frame(
                video_id, data["split"], stem, index, jpeg_directory / f"{stem}.jpg",
                mask_directory / f"{stem}.png", item["score"], item["level"],
                {int(i): score for i, score in item["object_scores"].items()},
            ))
        return Video(video_id, data["split"], jpeg_directory, tuple(frames))

    def select_frames(self, video_id: str, count: int = 25, occlusion: str | None = None) -> tuple[Frame, ...]:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer")
        if occlusion is not None and occlusion not in LEVELS:
            raise ValueError(f"occlusion must be one of {LEVELS}")
        video = self.get_video(video_id)
        if occlusion is None:
            chosen = set(self._videos[video_id]["selected_frame_ids"])
            pool = [frame for frame in video.frames if frame.frame_id in chosen]
        else:
            pool = [frame for frame in video.frames if frame.level == occlusion]
        if count > len(pool):
            label = "saved" if occlusion is None else occlusion
            raise ValueError(f"Requested {count} {label} frames for {video_id}; {len(pool)} available")
        if count < len(pool):
            rng = random.Random(f"{self.seed}:{video_id}:{occlusion}")
            pool = sorted(rng.sample(pool, count), key=lambda frame: frame.frame_index)
        return tuple(pool)


def select_video_predictions(
    selection: Sequence[Frame], predictions: Iterable[Mapping[str, Any]],
) -> tuple[VideoPrediction, ...]:
    """Keep SAM 3 outputs for the selected frames, in image selection order."""
    if not selection:
        return ()
    if len({frame.video_id for frame in selection}) != 1:
        raise ValueError("A SAM 3 stream must match a selection from one video")
    indices = {frame.frame_index for frame in selection}
    kept = {}
    for result in predictions:
        index = result["frame_index"]
        if index in indices:
            kept[index] = result["outputs"]
    missing = indices - kept.keys()
    if missing:
        raise ValueError(f"SAM 3 predictions missing selected frame indices: {sorted(missing)}")
    return tuple(VideoPrediction(frame, kept[frame.frame_index]) for frame in selection)
