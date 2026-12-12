"""Held-out evaluation or full-clip benchmarking of one student checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import ValidationDataset, collate_samples, _image, _manifest
from .model import MODEL_NAME, Student
from ..teacher import io_utils as io
from ..metrics import score_masks, summarize
from ..benchmark import measure, summarize_benchmark


@torch.inference_mode()
def evaluate(model, loader, device, amp, name):
    model.eval()
    rows = []
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(batch)
        for logit, sample in zip(logits, batch):
            pred = (logit > 0).cpu().numpy()
            gt = np.asarray(sample["gt_mask"], dtype=bool)
            rows.append(dict(model=name, **{k: sample[k] for k in ("video", "frame", "gt_id", "bin")},
                             **score_masks(pred, gt),
                             tp=int(np.count_nonzero(pred & gt)),
                             fp=int(np.count_nonzero(pred & ~gt)),
                             fn=int(np.count_nonzero(~pred & gt))))
    return rows


@torch.inference_mode()
def benchmark(model, root, videos, device, amp, batch_size):
    model.eval()
    rows = []
    manifest = _manifest(root)
    for i, video in enumerate(videos):
        names = io.frame_names(root, video)
        # Prompts are supplied inputs; do not time GT annotation reads or box extraction.
        boxes = [[np.asarray(io.mask_to_box(m), dtype=np.float32)
                  for m in manifest.gt_masks(root, video, frame).values()] for frame in names]

        def run():
            for frame, frame_boxes in zip(names, boxes):
                image = _image(root, video, frame)
                for j in range(0, len(frame_boxes), batch_size):
                    samples = [dict(image=image, box=b) for b in frame_boxes[j:j + batch_size]]
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                        logits = model(samples)
                    # Include output threshold and transfer to CPU, but not metrics or disk writes.
                    for logit in logits:
                        (logit > 0).cpu()
                    del logits

        if i == 0:
            run()  # warm up on the first complete clip
        rows.append(dict(video=video, frames=len(names), prompts=sum(map(len, boxes)),
                         **measure(run, device)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True)
    p.add_argument("--pretrained-checkpoint", help="original EfficientViT weights for the pretrained baseline")
    p.add_argument("--model", choices=("pretrained", "image", "video"), required=True)
    p.add_argument("--decoder-init", choices=("pretrained", "random"), default="pretrained",
                   help="decoder initialization for the pretrained checkpoint baseline")
    p.add_argument("--seed", type=int, default=42, help="seed for random decoder initialization")
    p.add_argument("--checkpoint", help="trusted student best.pt, required for image/video")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--benchmark-only", action="store_true")
    p.add_argument("--max-videos", type=int, default=None, help="benchmark only; first N eval clips")
    a = p.parse_args()
    baseline = a.model == "pretrained"
    if baseline and (not a.pretrained_checkpoint or a.checkpoint):
        p.error(f"--model {a.model} requires --pretrained-checkpoint without --checkpoint")
    if not baseline and not a.checkpoint:
        p.error("--model image or video requires --checkpoint")
    if a.batch_size < 1 or a.num_workers < 0 or (a.max_videos is not None and (not a.benchmark_only or a.max_videos < 1)):
        p.error("Invalid batch size, workers or benchmark video limit")
    device = torch.device(a.device)
    amp = device.type == "cuda" and not a.no_amp
    name = f"student_{a.model}"
    if baseline:
        if a.decoder_init == "random":
            torch.manual_seed(a.seed)
        model = Student.from_pretrained(a.pretrained_checkpoint, decoder_init=a.decoder_init)
    else:
        state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        if state["config"]["teacher_mode"] != a.model:
            raise ValueError("Checkpoint teacher mode does not match --model")
        from efficientvit.sam_model_zoo import create_efficientvit_sam_model

        model = Student(create_efficientvit_sam_model(MODEL_NAME, pretrained=False))
        model.sam.load_state_dict(state["model"])
        del state
    model.to(device).eval()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.benchmark_only:
        videos = _manifest(a.data_root).video_ids(["eval"])[:a.max_videos]
        rows = benchmark(model, a.data_root, videos, device, amp, a.batch_size)
        report = dict(model=name, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                      precision="fp16 autocast" if amp else "fp32", batch_size=a.batch_size,
                      videos=rows, **summarize_benchmark(rows))
        (out / f"{name}_benchmark.json").write_text(json.dumps(report, indent=2))
    else:
        data = ValidationDataset(a.data_root, split="eval")
        loader = DataLoader(data, batch_size=a.batch_size, num_workers=a.num_workers, collate_fn=collate_samples)
        rows = evaluate(model, loader, device, amp, name)
        expected = {(v, f, gid): level for v, f, gid, level in data.records}
        observed = {(r["video"], r["frame"], r["gt_id"]): r["bin"] for r in rows}
        if len(rows) != len(expected) or observed != expected:
            raise ValueError("Evaluated instances differ from the held-out selection")
        (out / f"{name}_eval.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
        report = summarize(rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
