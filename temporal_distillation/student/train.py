"""Train one of two identical L0 students; only teacher_mode changes."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Sampler

from .dataset import BINS, DistillationDataset, ValidationDataset, collate_samples
from .model import MODEL_NAME, Student
from .temperature import load_temperatures


class VideoShuffleSampler(Sampler):
    """Shuffle videos and objects within videos, visiting every object once.

    This keeps the small NPZ cache useful without changing either arm's sample set.
    """
    def __init__(self, records, generator):
        self.generator = generator
        self.groups = defaultdict(list)
        for i, r in enumerate(records):
            self.groups[r["video"]].append(i)
        self.videos = sorted(self.groups)
        self.n = len(records)

    def __len__(self):
        return self.n

    def __iter__(self):
        for v in torch.randperm(len(self.videos), generator=self.generator).tolist():
            indices = self.groups[self.videos[v]]
            for j in torch.randperm(len(indices), generator=self.generator).tolist():
                yield indices[j]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def bce_loss(logits, samples):
    """Mean of per-instance pixel BCE (equal weight for each object)."""
    if len(logits) != len(samples) or not samples:
        raise ValueError("Unexpected number of predictions")
    losses = []
    for logit, sample in zip(logits, samples):
        target = torch.as_tensor(sample["teacher_mask"], device=logit.device, dtype=torch.float32)
        losses.append(F.binary_cross_entropy_with_logits(logit.float(), target))
    return torch.stack(losses).mean()


def train_epoch(model, loader, optimizer, scaler, device, amp, order_hash=None):
    model.train()
    total = count = 0
    for batch in loader:
        if order_hash is not None:
            for sample in batch:
                key = [sample[k] for k in ("video", "frame", "gt_id")]
                order_hash.update((json.dumps(key) + "\n").encode())
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            loss = bce_loss(model(batch), batch)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite BCE loss")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(batch)
        count += len(batch)
    return total / count


def mask_iou(logit, mask):
    pred = logit > 0
    gt = torch.as_tensor(mask, device=logit.device, dtype=torch.bool)
    if pred.shape != gt.shape:
        raise ValueError("Prediction and ground truth shapes differ")
    union = (pred | gt).sum().item()
    return (pred & gt).sum().item() / union if union else 1.0


@torch.no_grad()
def validate(model, loader, device, amp):
    model.eval()
    sums = defaultdict(float)
    counts = defaultdict(int)
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(batch)
        for logit, sample in zip(logits, batch):
            iou = mask_iou(logit, sample["gt_mask"])
            for key in ("all", sample["bin"]):
                sums[key] += iou
                counts[key] += 1
    if not counts["all"]:
        raise ValueError("Empty validation set")
    metrics = {"val_iou": sums["all"] / counts["all"], "val_count": counts["all"]}
    for key in BINS:
        metrics[f"val_iou_{key}"] = sums[key] / counts[key] if counts[key] else None
        metrics[f"val_count_{key}"] = counts[key]
    return metrics


def save_checkpoint(path, model, optimizer, scaler, epoch, best, config, generator, metrics):
    # Full upstream model state, so downstream evaluation need not have the original weights.
    state = dict(model=model.sam.state_dict(), optimizer=optimizer.state_dict(),
                 scaler=scaler.state_dict(), epoch=epoch, best_val_iou=best,
                 config=config, sampler_rng=generator.get_state(),
                 torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                 numpy_rng=np.random.get_state(), metrics=metrics,
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def restore_checkpoint(path, model, optimizer, scaler, config, generator):
    # Only load checkpoints produced by this trusted local training pipeline.
    state = torch.load(path, map_location="cpu", weights_only=False)
    # Older checkpoints implicitly used the pretrained decoder.
    saved_config = {"decoder_init": "pretrained", **state["config"]}
    current_config = {"decoder_init": "pretrained", **config}
    if saved_config != current_config:
        raise ValueError("Resume requires identical resolved configuration and teacher mode")
    model.sam.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    generator.set_state(state["sampler_rng"])
    torch.set_rng_state(state["torch_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    if torch.cuda.is_available() and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["epoch"] + 1, state["best_val_iou"], state["metrics"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config/student.yaml")
    p.add_argument("--teacher-mode", choices=("image", "video"), help="override teacher_mode from the YAML")
    p.add_argument("--teacher-targets", choices=("binary", "soft"),
                   help="binary: thresholded teacher masks (default); soft: teacher probabilities")
    for name in ("data-root", "teacher-root", "pairs", "pretrained-checkpoint", "output-root", "calibration"):
        p.add_argument(f"--{name}")
    for name in ("epochs", "batch-size", "num-workers", "seed"):
        p.add_argument(f"--{name}", type=int)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--resume", action="store_true", help="Resume from this arm's last.pt")
    return p.parse_args()


def resolve_config(a):
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    if cfg["model"] != MODEL_NAME:
        raise ValueError(f"Only {MODEL_NAME} is supported")
    cfg["teacher_mode"] = a.teacher_mode or cfg.get("teacher_mode")
    if cfg["teacher_mode"] not in ("image", "video"):
        raise ValueError("Set teacher_mode to image or video in the YAML or pass --teacher-mode")
    cfg["teacher_targets"] = a.teacher_targets or cfg.get("teacher_targets", "binary")
    if cfg["teacher_targets"] not in ("binary", "soft"):
        raise ValueError("Set teacher_targets to binary or soft")
    cfg.setdefault("decoder_init", "pretrained")
    if cfg["decoder_init"] not in ("pretrained", "random"):
        raise ValueError("Set decoder_init to pretrained or random")
    cfg["device"] = a.device
    if a.seed is not None:
        cfg["seed"] = a.seed
    for name in ("epochs", "batch_size", "num_workers"):
        value = getattr(a, name)
        if value is not None:
            cfg["training"][name] = value
    paths = cfg["paths"]
    for name in ("data_root", "teacher_root", "pairs", "pretrained_checkpoint", "output_root", "calibration"):
        value = getattr(a, name)
        if value is not None:
            paths[name] = value
    if paths.get("calibration") is None:
        paths.pop("calibration", None)      # optional: calibration_temperatures.json for soft targets
    elif cfg["teacher_targets"] != "soft":
        raise ValueError("calibration applies to soft targets only")
    if paths.get("pairs") is None:
        paths["pairs"] = Path(paths["teacher_root"]) / "student_pairs.jsonl"
    cfg["paths"] = {k: str(Path(v).expanduser().resolve()) for k, v in paths.items()}
    t = cfg["training"]
    if t["epochs"] < 1 or t["batch_size"] < 1 or t["num_workers"] < 0:
        raise ValueError("Invalid training configuration")
    return cfg


def main():
    a = parse_args()
    cfg = resolve_config(a)
    teacher_mode = cfg["teacher_mode"]
    seed_all(cfg["seed"])
    t, p = cfg["training"], cfg["paths"]
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use a GPU node or --device cpu for debugging")
    amp = bool(t["mixed_precision"] and device.type == "cuda")
    out = Path(p["output_root"]) / teacher_mode
    out.mkdir(parents=True, exist_ok=True)
    if a.resume and not (out / "last.pt").is_file():
        raise FileNotFoundError(out / "last.pt")
    if not a.resume and any((out / n).exists() for n in ("last.pt", "best.pt", "metrics.jsonl")):
        raise FileExistsError(f"Existing run in {out}; use --resume or another output root")
    temperatures = load_temperatures(p["calibration"]) if p.get("calibration") else None
    train_data = DistillationDataset(p["data_root"], p["teacher_root"], p["pairs"], teacher_mode,
                                   soft=cfg["teacher_targets"] == "soft", sample_policy=cfg.get("sample_policy", "paired"),
                                   temperatures=temperatures)
    val_data = ValidationDataset(p["data_root"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    sampler = VideoShuffleSampler(train_data.records, generator)
    loader_args = dict(batch_size=t["batch_size"], num_workers=t["num_workers"],
                       collate_fn=collate_samples)
    train_loader = DataLoader(train_data, sampler=sampler, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    model = Student.from_pretrained(p["pretrained_checkpoint"],
                                    decoder_init=cfg["decoder_init"]).to(device)
    if train_data.all_instances:
        digest = hashlib.sha256()
        for name, value in sorted(model.sam.mask_decoder.state_dict().items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        provenance = dict(initial_decoder_sha256=digest.hexdigest(),
                          manifest_sha256=hashlib.sha256(Path(p["pairs"]).read_bytes()).hexdigest(),
                          temperature=None if temperatures is None else temperatures[teacher_mode])
        provenance_path = out / "provenance.json"
        if a.resume and json.loads(provenance_path.read_text()) != provenance:
            raise ValueError("Decoder initialization or training manifest changed on resume")
        if not a.resume:
            provenance_path.write_text(json.dumps(provenance, indent=2))
    optimizer = torch.optim.AdamW(model.sam.mask_decoder.parameters(), lr=t["learning_rate"],
                                  weight_decay=t["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best = 1, -1.0
    if a.resume:
        start, best, last_metrics = restore_checkpoint(
            out / "last.pt", model, optimizer, scaler, cfg, generator
        )
        # Reconcile metrics and best checkpoint if a previous job was interrupted
        # after last.pt was saved but before its metric/best checkpoint was written.
        metrics_path = out / "metrics.jsonl"
        rows = []
        if metrics_path.exists():
            for line in metrics_path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row["epoch"] < start - 1:
                    rows.append(row)
        rows.append(last_metrics)
        metrics_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        if last_metrics["is_best"]:
            shutil.copyfile(out / "last.pt", out / "best.tmp")
            (out / "best.tmp").replace(out / "best.pt")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"temperature ({teacher_mode}): {None if temperatures is None else temperatures[teacher_mode]}", flush=True)
    print(f"{teacher_mode}: {len(train_data)} training pairs, {len(val_data)} GT validation instances; "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters", flush=True)
    for epoch in range(start, t["epochs"] + 1):
        tick = time.monotonic()
        order_hash = hashlib.sha256() if train_data.all_instances else None
        loss = train_epoch(model, train_loader, optimizer, scaler, device, amp, order_hash)
        metrics = dict(epoch=epoch, train_loss=loss, **validate(model, val_loader, device, amp),
                       learning_rate=optimizer.param_groups[0]["lr"], epoch_seconds=time.monotonic() - tick)
        if order_hash is not None:
            metrics["order_sha256"] = order_hash.hexdigest()
        improved = metrics["val_iou"] > best
        metrics["is_best"] = improved
        if improved:
            best = metrics["val_iou"]
        save_checkpoint(out / "last.pt", model, optimizer, scaler, epoch, best, cfg, generator, metrics)
        if improved:
            shutil.copyfile(out / "last.pt", out / "best.tmp")
            (out / "best.tmp").replace(out / "best.pt")
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(metrics, allow_nan=False) + "\n")
        print(json.dumps(metrics), flush=True)
    print(f"Best validation IoU: {best:.4f}; {out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
