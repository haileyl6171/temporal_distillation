"""Make SAM 3's video predictor also return soft mask logits (opt-in, backed up, idempotent).

SAM 3 thresholds the tracker logits (> 0) inside Sam3VideoBase.build_outputs, so the public video output only has
`out_binary_masks`. This patch (a) keeps the float logits next to each boolean mask as an attribute (`mask.soft`,
fp16 on the CPU) and (b) returns them from Sam3VideoInference._postprocess_output as `out_mask_logits`.
Nothing changes unless the environment variable SAM3_RETURN_LOGITS=1 is set.

  python teacher/patch_sam3_logits.py --sam3-dir ~/sam3/sam3           # apply (writes *.orig backups once)
  python teacher/patch_sam3_logits.py --sam3-dir ~/sam3/sam3 --revert  # restore the originals

Consistency guarantee: out_mask_logits > 0 equals out_binary_masks exactly (including the overlap suppression that
SAM 3 applies after thresholding): the sign comes from the final binary mask, the magnitude from the tracker logits.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys

MARK = "SAM3_RETURN_LOGITS"

BASE_HELPER = '''import torch as _torch_soft


def _soft_cpu(t):
    """fp16 CPU copy of soft masks when SAM3_RETURN_LOGITS=1, else None (patched by temporal-distill)."""
    import os as _os
    if _os.environ.get("SAM3_RETURN_LOGITS", "0") != "1":
        return None
    return t.detach().to("cpu", _torch_soft.float16)


'''

INF_HELPER = '''def _gather_soft(masks):
    """(N,H,W) fp16 soft masks + (N,) bool 'real logits' flags; (None, None) unless SAM3_RETURN_LOGITS=1 (patched)."""
    import os as _os
    if _os.environ.get("SAM3_RETURN_LOGITS", "0") != "1":
        return None, None
    softs, ok = [], []
    for m in masks:
        s = getattr(m, "soft", None)
        if s is None:  # a code path we did not patch: fall back to +-1 from the binary mask and flag it
            s = torch.where(m.cpu(), 1.0, -1.0).to(torch.float16)
            ok.append(False)
        else:
            ok.append(True)
        softs.append(s)
    return torch.cat(softs, dim=0), torch.tensor(ok)


'''

BASE_EDITS = [
("""        existing_masklet_binary = existing_masklet_video_res_masks > 0
        assert len(existing_masklet_obj_ids) == len(existing_masklet_binary)
        for obj_id, mask in zip(existing_masklet_obj_ids, existing_masklet_binary):
            obj_id_to_mask[obj_id] = mask  # (1, H_video, W_video)
""",
"""        existing_masklet_binary = existing_masklet_video_res_masks > 0
        assert len(existing_masklet_obj_ids) == len(existing_masklet_binary)
        _soft1 = _soft_cpu(existing_masklet_video_res_masks)  # SAM3_RETURN_LOGITS patch
        for _i, (obj_id, mask) in enumerate(zip(existing_masklet_obj_ids, existing_masklet_binary)):
            if _soft1 is not None:
                mask.soft = _soft1[_i]
            obj_id_to_mask[obj_id] = mask  # (1, H_video, W_video)
"""),
("""        new_masklet_binary = new_masklet_video_res_masks > 0
        assert len(new_det_obj_ids) == len(new_masklet_video_res_masks)
        for obj_id, mask in zip(new_det_obj_ids, new_masklet_binary):
            obj_id_to_mask[obj_id] = mask  # (1, H_video, W_video)
""",
"""        new_masklet_binary = new_masklet_video_res_masks > 0
        assert len(new_det_obj_ids) == len(new_masklet_video_res_masks)
        _soft2 = _soft_cpu(new_masklet_video_res_masks)  # SAM3_RETURN_LOGITS patch
        for _i, (obj_id, mask) in enumerate(zip(new_det_obj_ids, new_masklet_binary)):
            if _soft2 is not None:
                mask.soft = _soft2[_i]
            obj_id_to_mask[obj_id] = mask  # (1, H_video, W_video)
"""),
("""                    det_mask_resized = (
                        F.interpolate(
                            det_mask.float(),
                            size=(orig_vid_height, orig_vid_width),
                            mode="bilinear",
                            align_corners=False,
                        )
                        > 0
                    )

                    det_mask_final = det_mask_resized.squeeze(0)
                    obj_id_to_mask[obj_id] = det_mask_final
""",
"""                    det_soft = F.interpolate(
                        det_mask.float(),
                        size=(orig_vid_height, orig_vid_width),
                        mode="bilinear",
                        align_corners=False,
                    )  # SAM3_RETURN_LOGITS patch: keep the soft values
                    det_mask_resized = det_soft > 0

                    det_mask_final = det_mask_resized.squeeze(0)
                    _soft3 = _soft_cpu(det_soft)
                    if _soft3 is not None:
                        det_mask_final.soft = _soft3.squeeze(0)
                    obj_id_to_mask[obj_id] = det_mask_final
"""),
]

INF_EDITS = [
("""            out_binary_masks = torch.zeros(0, H_video, W_video, dtype=torch.bool)
            out_boxes_xywh = torch.zeros(0, 4, dtype=torch.float32)
        else:
""",
"""            out_binary_masks = torch.zeros(0, H_video, W_video, dtype=torch.bool)
            out_boxes_xywh = torch.zeros(0, 4, dtype=torch.float32)
            out_soft, out_soft_ok = None, None  # SAM3_RETURN_LOGITS patch
        else:
"""),
("""            out_binary_masks = torch.cat(
                [obj_id_to_mask[obj_id] for obj_id in curr_obj_ids], dim=0
            )
""",
"""            out_binary_masks = torch.cat(
                [obj_id_to_mask[obj_id] for obj_id in curr_obj_ids], dim=0
            )
            out_soft, out_soft_ok = _gather_soft(  # SAM3_RETURN_LOGITS patch
                [obj_id_to_mask[obj_id] for obj_id in curr_obj_ids]
            )
"""),
("""            out_binary_masks = torch.index_select(out_binary_masks, 0, keep_idx_gpu)
""",
"""            out_binary_masks = torch.index_select(out_binary_masks, 0, keep_idx_gpu)
            if out_soft is not None:  # SAM3_RETURN_LOGITS patch
                out_soft = torch.index_select(out_soft, 0, keep_idx)
                out_soft_ok = torch.index_select(out_soft_ok, 0, keep_idx)
"""),
("""            "frame_stats": out.get("frame_stats", None),
        }
        return outputs
""",
"""            "frame_stats": out.get("frame_stats", None),
        }
        if out_soft is not None:  # SAM3_RETURN_LOGITS patch: sign from the FINAL binary mask, magnitude from the logits
            _mag = out_soft.float().abs()
            outputs["out_mask_logits"] = torch.where(
                out_binary_masks.cpu(), _mag.clamp(min=1e-3), -_mag
            ).half().numpy()
            outputs["out_mask_soft_ok"] = out_soft_ok.numpy()
        return outputs
"""),
]


def _insert_before_class(src: str, cls: str, helper: str) -> str:
    m = re.search(rf"^class {cls}\b", src, flags=re.M)
    if not m:
        sys.exit(f"could not find 'class {cls}'")
    return src[: m.start()] + helper + src[m.start():]


def patch(path: str, edits, helper: str, cls: str):
    src = open(path).read()
    if MARK in src:
        print(f"{path}: already patched, skipped")
        return
    for old, _ in edits:
        n = src.count(old)
        if n != 1:
            sys.exit(f"{path}: expected exactly 1 match, found {n} for:\n{old}")
    for old, new in edits:
        src = src.replace(old, new)
    src = _insert_before_class(src, cls, helper)
    if not os.path.exists(path + ".orig"):
        shutil.copy(path, path + ".orig")
    open(path, "w").write(src)
    print(f"{path}: patched ({len(edits)} edits + helper); backup {path}.orig")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sam3-dir", required=True, help="the sam3 package folder (contains model/)")
    p.add_argument("--revert", action="store_true")
    a = p.parse_args()
    base = os.path.join(a.sam3_dir, "model", "sam3_video_base.py")
    inf = os.path.join(a.sam3_dir, "model", "sam3_video_inference.py")
    if a.revert:
        for f in (base, inf):
            if os.path.exists(f + ".orig"):
                shutil.copy(f + ".orig", f)
                print("restored", f)
        return
    patch(base, BASE_EDITS, BASE_HELPER, "Sam3VideoBase")
    patch(inf, INF_EDITS, INF_HELPER, "Sam3VideoInference")


if __name__ == "__main__":
    main()
