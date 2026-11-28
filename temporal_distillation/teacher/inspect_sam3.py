"""Print what SAM 3 actually returns (keys, shapes, dtypes, value ranges) so sam3_adapter.py can be checked against it.

  python teacher/inspect_sam3.py --video-dir data/mose/JPEGImages/<video> --prompt "person" [--checkpoint /path/sam3.pt]

Prints keys / shapes / dtypes / value ranges of the image-mode state and the first video-mode outputs.
Use the output to confirm the mask resolution/kind and the box format before large runs.
"""
import argparse
import os

import numpy as np
from PIL import Image


def describe(x, depth=0, key=""):
    pad = "  " * depth
    if hasattr(x, "shape"):
        try:
            arr = x.detach().float().cpu().numpy() if hasattr(x, "detach") else np.asarray(x, dtype=float)
            rng = f"min={arr.min():.3g} max={arr.max():.3g}" if arr.size else "empty"
        except Exception:
            rng = ""
        print(f"{pad}{key}: shape={tuple(x.shape)} dtype={getattr(x, 'dtype', '?')} {rng}")
    elif isinstance(x, dict):
        print(f"{pad}{key}: dict keys={list(x.keys())}")
        if depth < 2:
            for k, v in x.items():
                describe(v, depth + 1, str(k))
    elif isinstance(x, (list, tuple)):
        print(f"{pad}{key}: {type(x).__name__} len={len(x)}")
        if x and depth < 2:
            describe(x[0], depth + 1, f"{key}[0]")
    else:
        print(f"{pad}{key}: {type(x).__name__} = {str(x)[:80]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video-dir", required=True)
    p.add_argument("--prompt", default="object")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--n-video-frames", type=int, default=3)
    a = p.parse_args()

    import sam3_adapter as ad

    names = sorted(os.listdir(a.video_dir))
    first = os.path.join(a.video_dir, names[0])
    print("== IMAGE MODE ==", first)
    t = ad.Sam3Teacher(a.checkpoint)
    proc = t._image_processor()
    with ad.autocast_ctx():
        state = proc.set_image(Image.open(first).convert("RGB"))
        state = proc.set_text_prompt(prompt=a.prompt, state=state)
    describe(state, 0, "state")

    print("\n== VIDEO MODE ==", a.video_dir)
    pred = t._video_predictor()
    r = pred.handle_request(dict(type="start_session", resource_path=a.video_dir))
    sid = r["session_id"]
    r0 = pred.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=a.prompt))
    describe(r0, 0, "add_prompt response")
    for i, resp in enumerate(pred.handle_stream_request(dict(type="propagate_in_video", session_id=sid))):
        describe(resp, 0, f"propagate[{i}]")
        if i + 1 >= a.n_video_frames:
            break
    print("\nDone.")


if __name__ == "__main__":
    main()
