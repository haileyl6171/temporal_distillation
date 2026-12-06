"""Thin wrapper around SAM 3 so the rest of the pipeline never touches its API directly.

Written from the public SAM 3 README / docs. Run `python teacher/inspect_sam3.py` on one clip to check that
keys and shapes match what this file assumes, and update this file if they differ.

A "detection" (Det) is a dict:
    inst_id: int          track id (video mode) or per-frame detection index (image mode)
    score:   float
    box:     [x1, y1, x2, y2] in ORIGINAL pixel coordinates
    mask:    np.ndarray (h, w); float logits/probabilities or bool
    kind:    "logit" | "prob" | "binary"
"""
from __future__ import annotations

import inspect
from typing import Dict, List

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True  # a few MOSE JPEGs are cut short; decode what is there

Det = dict


def _np(x):
    """torch tensor / array-like -> numpy (CPU)."""
    if hasattr(x, "detach"):
        x = x.detach().cpu()
        if x.is_floating_point():
            x = x.float()  # bfloat16 has no numpy equivalent
        return x.numpy()
    return np.asarray(x)


def autocast_ctx():
    """bfloat16 autocast + inference mode, as in SAM 3's own notebooks.

    The image model's layers mix float32 weights with bfloat16 activations and fail
    ("mat1 and mat2 must have the same dtype") when run outside autocast.
    """
    import contextlib
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    stack = contextlib.ExitStack()
    if torch.cuda.is_available():
        stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
    stack.enter_context(torch.inference_mode())
    return stack


def _kwargs_for(fn, **cands):
    """Pass only the keyword arguments that `fn` actually accepts."""
    params = inspect.signature(fn).parameters
    return {k: v for k, v in cands.items() if v is not None and k in params}


def _mask_kind(a: np.ndarray) -> str:
    if a.dtype == bool:
        return "binary"
    lo, hi = float(a.min()), float(a.max())
    return "prob" if (lo >= 0.0 and hi <= 1.0) else "logit"


def _box_from_mask(m: np.ndarray, hw) -> List[float]:
    ys, xs = np.where(m)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    H, W = m.shape
    sx, sy = hw[1] / W, hw[0] / H
    return [xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy]


class Sam3Teacher:
    def __init__(self, checkpoint: str | None = None, score_thr: float = 0.5, device: str = "cuda"):
        import torch  # noqa: F401  (fails loudly on a machine without the env)
        self.score_thr = score_thr
        self.device = device
        self.checkpoint = checkpoint
        self._proc = None
        self._video = None
        self.soft_fallback = 0   # video detections whose soft mask was missing (should stay 0)

    # -- image mode --------------------------------------------------------------------------
    def _image_processor(self):
        if self._proc is None:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor

            kw = _kwargs_for(build_sam3_image_model, checkpoint_path=self.checkpoint,
                             load_from_HF=(False if self.checkpoint else None))
            model = build_sam3_image_model(**kw)
            self._proc = Sam3Processor(model, **_kwargs_for(Sam3Processor, confidence_threshold=self.score_thr))
        return self._proc

    def predict_image(self, video: str, name: str, frame_path: str, prompt: str) -> List[Det]:
        proc = self._image_processor()
        img = Image.open(frame_path).convert("RGB")
        W, H = img.size
        with autocast_ctx():
            state = proc.set_image(img)
            state = proc.set_text_prompt(prompt=prompt, state=state)
        masks = state.get("masks")
        if masks is None or len(masks) == 0:
            return []
        scores = _np(state["scores"]).reshape(-1)
        boxes = _np(state["boxes"]).reshape(-1, 4)
        # Prefer soft values when the processor exposes them; otherwise the binary masks.
        soft = state.get("masks_logits")
        arr = _np(soft if soft is not None else masks)
        arr = arr.reshape(arr.shape[0], arr.shape[-2], arr.shape[-1])
        kind = _mask_kind(arr) if soft is not None else "binary"
        if kind == "binary":
            arr = arr > 0.5 if arr.dtype != bool else arr
        dets = []
        for i in range(len(scores)):
            dets.append(dict(inst_id=i, score=float(scores[i]), box=[float(v) for v in boxes[i]],
                             mask=arr[i], kind=kind))
        return dets

    # -- video mode --------------------------------------------------------------------------
    def _video_predictor(self):
        if self._video is None:
            from sam3.model_builder import build_sam3_video_predictor

            # build_sam3_video_predictor(*args, gpus_to_use=None, **model_kwargs) only forwards kwargs to the
            # model builder, so pass the checkpoint explicitly. Use a single GPU (otherwise it uses all visible).
            kw = dict(gpus_to_use=[0] if self.device.startswith("cuda") else None)
            if self.checkpoint:
                kw["checkpoint_path"] = self.checkpoint
            try:
                self._video = build_sam3_video_predictor(**kw, **({"load_from_HF": False} if self.checkpoint else {}))
            except TypeError as e:  # this checkout's predictor may not accept load_from_HF
                if "load_from_HF" not in str(e):
                    raise
                self._video = build_sam3_video_predictor(**kw)
        return self._video

    def close(self):
        """Shut down the video predictor's workers (no-op if it was never built)."""
        if self._video is not None and hasattr(self._video, "shutdown"):
            self._video.shutdown()
            self._video = None
        if self.soft_fallback:
            print(f"WARNING: {self.soft_fallback} video detections had no soft mask (binary +-1 fallback)", flush=True)

    def predict_video(self, video: str, frame_dir: str, names: List[str], prompt: str,
                      hw) -> Dict[int, List[Det]]:
        pred = self._video_predictor()
        r = pred.handle_request(dict(type="start_session", resource_path=frame_dir))
        sid = r["session_id"]
        try:
            return self._propagate(pred, sid, prompt, hw)
        finally:  # always free the session's GPU memory, also after a failure such as CUDA OOM
            try:
                pred.handle_request(dict(type="close_session", session_id=sid))
            except Exception:
                pass

    def _propagate(self, pred, sid, prompt, hw) -> Dict[int, List[Det]]:
        pred.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=prompt))
        out: Dict[int, List[Det]] = {}
        for resp in pred.handle_stream_request(dict(type="propagate_in_video", session_id=sid)):
            f = int(resp["frame_index"])
            o = resp["outputs"]
            try:
                ids = _np(o["out_obj_ids"]).reshape(-1)
                masks = _np(o["out_binary_masks"]).astype(bool)
            except KeyError as e:  # make API drift obvious
                raise KeyError(f"Unexpected video output keys {list(o.keys())}; update sam3_adapter.py ({e})")
            probs = _np(o["out_probs"]).reshape(-1) if "out_probs" in o else np.ones(len(ids))
            # Soft masks: present only if sam3 was patched (teacher/patch_sam3_logits.py) and SAM3_RETURN_LOGITS=1.
            logits = _np(o["out_mask_logits"]) if "out_mask_logits" in o else None
            if logits is not None and "out_mask_soft_ok" in o:
                self.soft_fallback += int((~_np(o["out_mask_soft_ok"]).astype(bool)).sum())
            if len(ids) == 0:
                out[f] = []
                continue
            boxes = _np(o["out_boxes_xywh"]).reshape(-1, 4) if "out_boxes_xywh" in o else None
            dets = []
            for k in range(len(ids)):
                if boxes is not None:
                    x, y, w, h = boxes[k]
                    if max(abs(x), abs(y), abs(w), abs(h)) <= 1.5:  # normalised -> pixels
                        x, y, w, h = x * hw[1], y * hw[0], w * hw[1], h * hw[0]
                    box = [float(x), float(y), float(x + w), float(y + h)]
                else:
                    box = _box_from_mask(masks[k], hw)
                if logits is not None:   # float16 logits at video resolution; (logits > 0) == the binary mask
                    dets.append(dict(inst_id=int(ids[k]), score=float(probs[k]), box=box, mask=logits[k], kind="logit"))
                else:
                    dets.append(dict(inst_id=int(ids[k]), score=float(probs[k]), box=box, mask=masks[k], kind="binary"))
            out[f] = dets
        return out


class FakeTeacher:
    """Pipeline test double: returns noisy copies of the GT masks. NOT a model; for dry runs only.

    Image mode drops some objects and shifts masks; video mode is less noisy. This only exercises the
    code path (I/O, matching, resumption), so do not read anything into the resulting numbers.
    """

    def __init__(self, root: str, seed: int = 0, logits: bool = True):
        self.root, self.seed, self.logits = root, seed, logits

    def _rng(self, *key):
        import zlib
        return np.random.default_rng(zlib.crc32(repr((self.seed,) + key).encode()))

    def _gt(self, video, name):
        from io_utils import gt_masks, read_gt_ids
        return gt_masks(read_gt_ids(self.root, video, name))

    def _det(self, i, m, rng, shift):
        from io_utils import mask_to_box
        m = np.roll(m, int(rng.integers(-shift, shift + 1)), axis=1)
        box = mask_to_box(m) or [0.0, 0.0, 0.0, 0.0]
        if self.logits:
            small = m[::4, ::4].astype(np.float32) * 8.0 - 4.0  # fake low-res logits
            return dict(inst_id=i, score=0.9, box=box, mask=small, kind="logit")
        return dict(inst_id=i, score=0.9, box=box, mask=m, kind="binary")

    def predict_image(self, video, name, frame_path, prompt):
        rng = self._rng("img", video, name)
        return [self._det(i, m, rng, 6) for i, (gid, m) in enumerate(self._gt(video, name).items()) if rng.random() > 0.25]

    def predict_video(self, video, frame_dir, names, prompt, hw):
        out = {}
        for f, n in enumerate(names):
            rng = self._rng("vid", video, n)
            out[f] = [self._det(gid, m, rng, 2) for gid, m in self._gt(video, n).items() if rng.random() > 0.05]
        return out
