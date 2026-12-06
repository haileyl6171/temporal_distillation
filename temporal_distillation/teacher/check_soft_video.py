"""Check that soft video outputs threshold back to the existing binary video outputs.

  python teacher/check_soft_video.py --old-dir teacher_outputs_v3 --new-dir teacher_outputs_soft [--videos v1 v2 ...]

For every video present in both folders, matches detections by (frame, instance id) and reports the share of
identical masks and the mean IoU between old binary and new thresholded-soft masks. Expect ~100% identical.
"""
import argparse
import os

import numpy as np

import io_utils as io


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old-dir", required=True)
    p.add_argument("--new-dir", required=True)
    p.add_argument("--videos", nargs="*", default=None)
    a = p.parse_args()
    vids = a.videos or sorted(f[:-4] for f in os.listdir(os.path.join(a.new_dir, "video")) if f.endswith(".npz"))
    tot = same = 0
    ious = []
    for v in vids:
        new = io.VideoPredictions.load(io.pred_path(a.new_dir, "video", v))
        old = io.VideoPredictions.load(io.pred_path(a.old_dir, "video", v))
        if len(new.frame_idx) == 0 and len(old.frame_idx) == 0:
            print(f"{v}: no detections in either run (empty video), skipped")
            continue
        assert new.mask_kind in ("logit", "prob"), f"{v}: new outputs are {new.mask_kind}, not soft"
        okey = {(int(f), int(i)): k for k, (f, i) in enumerate(zip(old.frame_idx, old.inst_id))}
        nkey = {(int(f), int(i)): k for k, (f, i) in enumerate(zip(new.frame_idx, new.inst_id))}
        only_old, only_new = set(okey) - set(nkey), set(nkey) - set(okey)
        for key in sorted(set(okey) & set(nkey)):
            mo = old.binary_masks(np.array([okey[key]]))[0]
            mn = new.binary_masks(np.array([nkey[key]]))[0]
            tot += 1
            same += int(np.array_equal(mo, mn))
            u = (mo | mn).sum()
            ious.append(1.0 if u == 0 else float((mo & mn).sum() / u))
        print(f"{v}: {len(set(okey) & set(nkey))} shared detections, only-old {len(only_old)}, only-new {len(only_new)}")
    print(f"identical masks: {same}/{tot} ({100 * same / max(tot, 1):.2f}%), mean IoU old-vs-new {np.mean(ious):.5f}, "
          f"min {np.min(ious):.4f}")


if __name__ == "__main__":
    main()
