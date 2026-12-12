"""CPU pipeline tests with synthetic data and a fake student model."""
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from temporal_distillation.teacher import io_utils as io
from temporal_distillation.student.dataset import DistillationDataset, ValidationDataset, collate_samples
from temporal_distillation.student.model import Student, prompt_geometry
from temporal_distillation.student.train import (VideoShuffleSampler, bce_loss, mask_iou, train_epoch,
    validate, save_checkpoint, restore_checkpoint, seed_all)


@pytest.fixture
def prepared(tmp_path):
    root, teacher = tmp_path / "data", tmp_path / "teacher"
    videos, rows = {}, []
    for i, split in enumerate(("train", "validation", "eval")):
        v = f"v{i}"
        h, w = 12 + i, 20
        ids = np.zeros((h, w), np.uint8)
        ids[2:8, 3:12] = 1
        ids[8:11, 14:18] = 2
        for kind in ("JPEGImages", "Annotations"):
            (root / kind / v).mkdir(parents=True)
        Image.fromarray(np.repeat((ids * 80)[..., None], 3, axis=-1)).save(root / "JPEGImages" / v / "00000.jpg")
        Image.fromarray(ids).save(root / "Annotations" / v / "00000.png")
        videos[v] = dict(split=split, selected_frame_ids=["00000"],
                         frames=[dict(frame_id="00000", level="low")])
        # Only object 1 is paired; validation must still contain object 2.
        for mode in ("image", "video"):
            mask = ids == 1
            if mode == "image":
                mask[:, 3] = False
                data, kind = (mask[None] * 0.8 + 0.1).astype(np.float16), "prob"
            else:
                data, kind = mask[None], "binary"
            pred = io.VideoPredictions(mode, ["00000"], (h, w), np.array([0]), np.array([1]),
                np.array([0]), np.array([0.9]), np.array([[3, 2, 12, 8]]), data, kind, ["object"])
            pred.save(io.pred_path(str(teacher), mode, v))
        rows.append(dict(video=v, split=split, frame="00000", frame_idx=0, gt_id=1,
                         bin="low", gt_box_xyxy=[3, 2, 12, 8], det_image=0, det_video=0))
    (root / "manifest.json").write_text(json.dumps(dict(version=1, videos=videos)))
    pairs = teacher / "student_pairs.jsonl"
    pairs.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root, teacher, pairs


def test_paired_data_and_split_isolation(prepared):
    a, b = (DistillationDataset(*prepared, mode) for mode in ("image", "video"))
    assert a.records == b.records and len(a) == 1
    x, y = a[0], b[0]
    assert x["video"] == y["video"] == "v0"
    assert np.array_equal(x["image"], y["image"]) and np.array_equal(x["box"], y["box"])
    assert x["teacher_mask"].dtype == y["teacher_mask"].dtype == bool
    assert x["teacher_mask"].sum() == 48 and y["teacher_mask"].sum() == 54
    val = ValidationDataset(prepared[0])
    assert len(val) == 2 and {val[i]["gt_id"] for i in range(2)} == {1, 2}
    assert {val[i]["video"] for i in range(2)} == {"v1"}


def test_invalid_pair(prepared):
    root, teacher, pairs = prepared
    rows = [json.loads(line) for line in pairs.read_text().splitlines()]
    rows[0]["det_image"] = 99
    pairs.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ds = DistillationDataset(root, teacher, pairs, "image")
    with pytest.raises(ValueError, match="Invalid teacher reference"):
        ds[0]


def test_prompt_geometry():
    size, box = prompt_geometry((200, 400), [10, 20, 100, 200])
    assert size == (512, 1024)
    torch.testing.assert_close(box, torch.tensor([[25.6, 51.2, 256., 512.]]))
    size, box = prompt_geometry((301, 101), [0, 0, 101, 301])
    assert size == (1024, 344)
    torch.testing.assert_close(box, torch.tensor([[0., 0., 344., 1024.]]))


class FakePrompt(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))

    def get_dense_pe(self):
        return self.weight

    def forward(self, points, boxes, masks):
        return boxes, self.weight


class FakeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings, multimask_output):
        assert image_embeddings.shape[0] == 1 and not multimask_output
        return self.conv(image_embeddings), None


class FakeSAM(nn.Module):
    image_size = (1024, 512)

    def __init__(self):
        super().__init__()
        self.image_encoder = nn.Conv2d(3, 1, 1, bias=False)
        nn.init.ones_(self.image_encoder.weight)
        self.prompt_encoder = FakePrompt()
        self.mask_decoder = FakeDecoder()

    def transform(self, image):
        return F.interpolate(torch.tensor(image).permute(2, 0, 1)[None].float() / 255, (8, 8))[0]

    def postprocess_masks(self, masks, input_size, original_size):
        return F.interpolate(masks, original_size, mode="bilinear", align_corners=False)


@pytest.fixture
def fake_model_zoo(monkeypatch, tmp_path):
    checkpoint = tmp_path / "pretrained.pt"
    checkpoint.touch()
    calls = []

    def create_model(name, *, pretrained, weight_url=None):
        assert name == "efficientvit-sam-l0"
        calls.append(pretrained)
        model = FakeSAM()
        with torch.no_grad():
            if pretrained:
                assert weight_url == str(checkpoint)
                for param in model.parameters():
                    param.fill_(3)
            else:
                assert weight_url is None
                for param in model.parameters():
                    param.uniform_(-1, 1)
        return model

    zoo = ModuleType("efficientvit.sam_model_zoo")
    zoo.create_efficientvit_sam_model = create_model
    monkeypatch.setitem(sys.modules, zoo.__name__, zoo)
    return checkpoint, calls


def test_decoder_initialization(fake_model_zoo):
    checkpoint, calls = fake_model_zoo
    pretrained = Student.from_pretrained(checkpoint)
    assert calls == [True]
    seed_all(42)
    a = Student.from_pretrained(checkpoint, decoder_init="random")
    seed_all(42)
    b = Student.from_pretrained(checkpoint, decoder_init="random")
    seed_all(43)
    c = Student.from_pretrained(checkpoint, decoder_init="random")
    assert calls == [True, True, False, True, False, True, False]
    for name, param in a.sam.named_parameters():
        original = dict(pretrained.sam.named_parameters())[name]
        same_seed = dict(b.sam.named_parameters())[name]
        different_seed = dict(c.sam.named_parameters())[name]
        assert torch.equal(param, same_seed)
        if name.startswith("mask_decoder."):
            assert param.requires_grad and not torch.equal(param, original)
            assert not torch.equal(param, different_seed)
        else:
            assert not param.requires_grad and torch.equal(param, original)
            assert torch.equal(param, different_seed)
    assert not a.sam.image_encoder.training and not a.sam.prompt_encoder.training
    assert a.sam.mask_decoder.training
    with pytest.raises(ValueError, match="decoder_init"):
        Student.from_pretrained(checkpoint, decoder_init="invalid")


def test_gradient_and_overfit():
    model = Student(FakeSAM())
    model.train()
    assert not model.sam.image_encoder.training and not model.sam.prompt_encoder.training
    assert model.sam.mask_decoder.training
    samples = [dict(image=np.full((h, w, 3), 255, np.uint8), box=[0, 0, w, h],
                    teacher_mask=np.ones((h, w), bool)) for h, w in ((8, 10), (10, 8))]
    optimizer = torch.optim.AdamW(model.sam.mask_decoder.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    before = bce_loss(model(samples), samples).item()
    for _ in range(5):
        train_epoch(model, [samples], optimizer, scaler, torch.device("cpu"), False)
    after = bce_loss(model(samples), samples).item()
    assert after < before * 0.5
    assert all(p.grad is None and not p.requires_grad for p in model.sam.image_encoder.parameters())
    assert all(p.grad is None and not p.requires_grad for p in model.sam.prompt_encoder.parameters())
    assert all(p.grad is not None for p in model.sam.mask_decoder.parameters())


def test_bce_and_iou():
    logits = [torch.zeros(2, 2), torch.ones(3, 5)]
    samples = [{"teacher_mask": np.zeros((2, 2), bool)}, {"teacher_mask": np.ones((3, 5), bool)}]
    assert bce_loss(logits, samples).item() == pytest.approx((np.log(2) + np.log1p(np.exp(-1))) / 2)
    assert mask_iou(torch.tensor([[1., -1.], [1., -1.]]), np.array([[1, 1], [0, 0]])) == pytest.approx(1 / 3)


def test_sampler():
    records = [{"video": v} for v in ("a", "a", "b", "c", "c", "c")]
    a, b = (VideoShuffleSampler(records, torch.Generator().manual_seed(42)) for _ in range(2))
    for _ in range(3):
        order = list(a)
        assert order == list(b) and sorted(order) == list(range(len(records)))


def test_checkpoint_and_validation(prepared, tmp_path):
    seed_all(42)
    device = torch.device("cpu")
    train = DistillationDataset(*prepared, "video")
    val = ValidationDataset(prepared[0])
    model = Student(FakeSAM())
    optimizer = torch.optim.AdamW(model.sam.mask_decoder.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    gen = torch.Generator().manual_seed(42)
    loader = DataLoader(train, batch_size=1, collate_fn=collate_samples)
    assert np.isfinite(train_epoch(model, loader, optimizer, scaler, device, False))
    metrics = validate(model, DataLoader(val, batch_size=2, collate_fn=collate_samples), device, False)
    assert metrics["val_count"] == 2 and metrics["val_iou_medium"] is None
    p = tmp_path / "last.pt"
    cfg = {"teacher_mode": "video"}
    save_checkpoint(p, model, optimizer, scaler, 1, metrics["val_iou"], cfg, gen, dict(epoch=1, **metrics))
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    expected_order = torch.randperm(10, generator=gen)
    with torch.no_grad():
        next(model.sam.mask_decoder.parameters()).add_(1)
    # A legacy checkpoint can resume with the new explicit pretrained default.
    start, best, last_metrics = restore_checkpoint(
        p, model, optimizer, scaler, dict(cfg, decoder_init="pretrained"), gen
    )
    assert start == 2 and best == metrics["val_iou"]
    assert last_metrics == dict(epoch=1, **metrics)
    assert torch.equal(torch.randperm(10, generator=gen), expected_order)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, expected[k])
    with pytest.raises(ValueError, match="identical"):
        restore_checkpoint(p, model, optimizer, scaler, {"teacher_mode": "image"}, gen)
    with pytest.raises(ValueError, match="identical"):
        restore_checkpoint(p, model, optimizer, scaler, dict(cfg, decoder_init="random"), gen)


@pytest.mark.parametrize("decoder_init", [None, "random"])
def test_training_entrypoint_both_arms(prepared, tmp_path, monkeypatch, fake_model_zoo, decoder_init):
    from temporal_distillation.student import train as training
    root, teacher, _ = prepared
    cfg = {
        "model": training.MODEL_NAME,
        "teacher_mode": "video",
        "seed": 42,
        "training": {"learning_rate": 0.01, "weight_decay": 0.0, "mixed_precision": False},
        "paths": {"teacher_root": str(teacher)},
    }
    if decoder_init is not None:
        cfg["decoder_init"] = decoder_init
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "runs"
    checkpoint, calls = fake_model_zoo
    for mode, override in (("video", []), ("image", ["--teacher-mode", "image"])):
        args = ["train", "--config", str(config), *override,
                "--data-root", str(root),
                "--pretrained-checkpoint", str(checkpoint), "--output-root", str(out),
                "--epochs", "1", "--batch-size", "2", "--num-workers", "0", "--device", "cpu"]
        monkeypatch.setattr(sys, "argv", args)
        training.main()
        run = out / mode
        assert {p.name for p in run.iterdir()} == {"best.pt", "last.pt", "metrics.jsonl", "config.yaml"}
        resolved = yaml.safe_load((run / "config.yaml").read_text())
        assert resolved["teacher_mode"] == mode
        assert resolved["decoder_init"] == (decoder_init or "pretrained")
        assert calls[-1] == (decoder_init != "random")
        first = json.loads((run / "metrics.jsonl").read_text())
        assert first["epoch"] == 1 and first["val_count"] == 2 and first["is_best"]
        with pytest.raises(FileExistsError):
            training.main()
        monkeypatch.setattr(sys, "argv", args + ["--resume"])
        training.main()
        assert json.loads((run / "metrics.jsonl").read_text()) == first


def test_final_evaluation_and_benchmark(prepared, tmp_path, monkeypatch):
    from temporal_distillation.student import evaluate
    from temporal_distillation.metrics import summarize

    root, _, _ = prepared
    checkpoint = tmp_path / "best.pt"
    torch.save(dict(model=FakeSAM().state_dict(), config={"teacher_mode": "image", "decoder_init": "random"}), checkpoint)

    def create_model(name, *, pretrained):
        assert name == "efficientvit-sam-l0" and pretrained is False
        model = FakeSAM()
        nn.init.ones_(model.mask_decoder.conv.bias)
        return model

    model_zoo = ModuleType("efficientvit.sam_model_zoo")
    model_zoo.create_efficientvit_sam_model = create_model
    monkeypatch.setitem(sys.modules, model_zoo.__name__, model_zoo)

    out = tmp_path / "eval_outputs"
    args = ["evaluate", "--data-root", str(root), "--model", "image", "--checkpoint", str(checkpoint),
            "--out-dir", str(out), "--device", "cpu", "--batch-size", "2"]
    monkeypatch.setattr(sys, "argv", args)
    evaluate.main()
    rows = [json.loads(line) for line in (out / "student_image_eval.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and {r["video"] for r in rows} == {"v2"}
    assert {r["gt_id"] for r in rows} == {1, 2}
    assert summarize(rows)["overall"]["iou"] == 0.0

    monkeypatch.setattr(sys, "argv", args + ["--benchmark-only"])
    evaluate.main()
    bench = json.loads((out / "student_image_benchmark.json").read_text())
    assert bench["frames"] == 1 and bench["videos"][0]["prompts"] == 2
    assert bench["peak_gpu_memory_mib"] is None


@pytest.mark.parametrize("decoder_init, expected_calls", [
    ("pretrained", [True]),
    ("random", [True, False]),
])
def test_pretrained_baseline_decoder_init(
    prepared, tmp_path, monkeypatch, fake_model_zoo, decoder_init, expected_calls
):
    from temporal_distillation.student import evaluate

    root, _, _ = prepared
    checkpoint, calls = fake_model_zoo
    args = ["evaluate", "--data-root", str(root), "--model", "pretrained",
            "--pretrained-checkpoint", str(checkpoint), "--decoder-init", decoder_init,
            "--out-dir", str(tmp_path), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", args)
    evaluate.main()
    assert calls == expected_calls

    result, = tmp_path.glob("*_eval.jsonl")
    assert result.name == "student_pretrained_eval.jsonl"
    rows = [json.loads(line) for line in result.read_text().splitlines()]
    assert len(rows) == 2
    assert {row["model"] for row in rows} == {"student_pretrained"}


def test_soft_teacher_targets(prepared):
    root, teacher, pairs = prepared
    hard = DistillationDataset(root, teacher, pairs, "image")[0]["teacher_mask"]
    soft = DistillationDataset(root, teacher, pairs, "image", soft=True)[0]["teacher_mask"]
    assert soft.dtype == np.float32 and soft.shape == hard.shape and 0.0 <= soft.min() and soft.max() <= 1.0
    assert np.array_equal(soft > 0.5, hard) and np.isclose(soft.max(), 0.9, atol=1e-3)
    # a binary arm cannot provide soft targets
    with pytest.raises(ValueError, match="Soft targets need"):
        DistillationDataset(root, teacher, pairs, "video", soft=True)[0]
    # logit outputs go through a sigmoid; (p > 0.5) equals the thresholded mask
    pred = io.VideoPredictions.load(io.pred_path(str(teacher), "video", "v0"))
    logits = (pred.mask_data.astype(np.float32) * 8 - 4).astype(np.float16)
    io.VideoPredictions("video", pred.frame_names, pred.frame_hw, pred.frame_idx, pred.inst_id, pred.prompt_idx,
                        pred.score, pred.box_xyxy, logits, "logit", pred.prompts).save(io.pred_path(str(teacher), "video", "v0"))
    sv = DistillationDataset(root, teacher, pairs, "video", soft=True)[0]["teacher_mask"]
    assert np.array_equal(sv > 0.5, DistillationDataset(root, teacher, pairs, "video")[0]["teacher_mask"]) and sv.max() > 0.98


def test_soft_targets_with_temperature(prepared):
    root, teacher, pairs = prepared
    temps = {"image": 2.0, "video": 2.0}
    raw = DistillationDataset(root, teacher, pairs, "image", soft=True)[0]["teacher_mask"]
    cal = DistillationDataset(root, teacher, pairs, "image", soft=True, temperatures=temps)[0]["teacher_mask"]
    # image probabilities are 0.9 inside and 0.1 outside; T=2 gives sigmoid(logit(p) / 2)
    assert cal.dtype == np.float32 and np.array_equal(cal > 0.5, raw > 0.5)
    assert np.isclose(cal.max(), 1 / (1 + np.exp(-np.log(9) / 2)), atol=1e-3) and cal.max() < raw.max()
    # video logits are +-4 here; sigmoid(4 / 2) after scaling
    pred = io.VideoPredictions.load(io.pred_path(str(teacher), "video", "v0"))
    logits = (pred.mask_data.astype(np.float32) * 8 - 4).astype(np.float16)
    io.VideoPredictions("video", pred.frame_names, pred.frame_hw, pred.frame_idx, pred.inst_id, pred.prompt_idx,
                        pred.score, pred.box_xyxy, logits, "logit", pred.prompts).save(io.pred_path(str(teacher), "video", "v0"))
    sv = DistillationDataset(root, teacher, pairs, "video", soft=True, temperatures=temps)[0]["teacher_mask"]
    assert np.isclose(sv.max(), 1 / (1 + np.exp(-2.0)), atol=1e-3)
    with pytest.raises(ValueError, match="soft"):
        DistillationDataset(root, teacher, pairs, "image", temperatures=temps)


def fixed_teacher_data(prepared, image_hit, video_hit):
    root, teacher, pairs = prepared
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    for video in manifest["videos"].values():
        video["target_object_id"] = 1
    path.write_text(json.dumps(manifest))
    for mode, hit in (("image", image_hit), ("video", video_hit)):
        path = io.pred_path(teacher, mode, "v0")
        pred = io.VideoPredictions.load(path)
        if mode == "image":
            pred.mask_data.fill(0.1)
            # Only one overlapping pixel, below the legacy matching cutoff.
            if hit:
                pred.mask_data[0, 2, 3] = .9
            else:
                pred.mask_data[0, 0, 0] = .9
        elif hit:
            pred.mask_data = np.where(pred.mask_data, 1., -1.).astype(np.float16)
            pred.mask_kind = "logit"
        else:
            for field in ("frame_idx", "inst_id", "prompt_idx", "score", "box_xyxy", "mask_data"):
                setattr(pred, field, getattr(pred, field)[:0])
        pred.save(path)
    return root, teacher, pairs.parent / "train_targets.jsonl"


@pytest.mark.parametrize("image_hit,video_hit", [(True, True), (False, True), (True, False), (False, False)])
def test_prepare_all_instances(prepared, image_hit, video_hit):
    from temporal_distillation.student.prepare import prepare
    root, teacher, path = fixed_teacher_data(prepared, image_hit, video_hit)
    report = prepare(root, teacher, path)
    row = json.loads(path.read_text())
    for mode, hit in (("image", image_hit), ("video", video_hit)):
        assert row["det_" + mode] == (0 if hit else -1)
        assert report["overall"][mode]["coverage"] == int(hit)
        ds = DistillationDataset(root, teacher, path, mode, soft=True, sample_policy="all")
        mask = ds[0]["teacher_mask"]
        assert mask.dtype == np.float32
        if hit:
            expected = .9 if mode == "image" else 1 / (1 + np.exp(-1))
            assert mask[2, 3] == pytest.approx(expected, abs=.001)
        else:
            assert not mask.any()
            logit = torch.ones(mask.shape, requires_grad=True)
            bce_loss([logit], [ds[0]]).backward()
            assert torch.all(logit.grad > 0)
    for change in (dict(frame_idx=999), dict(det_image=100)):
        path.write_text(json.dumps(dict(row, **change)))
        ds = DistillationDataset(root, teacher, path, "image", soft=True, sample_policy="all")
        with pytest.raises(ValueError, match="reference"):
            ds[0]
    for contents in ("", (json.dumps(row) + "\n") * 2):
        path.write_text(contents)
        with pytest.raises(ValueError):
            DistillationDataset(root, teacher, path, "image", soft=True, sample_policy="all")
    Path(io.pred_path(teacher, "video", "v0")).unlink()
    with pytest.raises(FileNotFoundError):
        prepare(root, teacher, path)


def test_fixed_student_workflow(prepared, fake_model_zoo, tmp_path, monkeypatch):
    from temporal_distillation.student import prepare, train, evaluate
    from temporal_distillation.compare import main as compare

    root, teacher, targets = fixed_teacher_data(prepared, True, False)
    prepare.prepare(root, teacher, targets)
    checkpoint, _ = fake_model_zoo
    config = yaml.safe_load((Path(__file__).parents[2] / "config/student_sailvos.yaml").read_text())
    runs, results = tmp_path / "runs", tmp_path / "results"
    config["paths"] = dict(data_root=str(root), teacher_root=str(teacher), pairs=str(targets),
                           pretrained_checkpoint=str(checkpoint), output_root=str(runs))
    config["training"].update(epochs=2, num_workers=0)
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config))
    for mode in ("image", "video"):
        train_args = ["train", "--config", str(path), "--teacher-mode", mode, "--device", "cpu"]
        monkeypatch.setattr(sys, "argv", train_args)
        train.main()
        monkeypatch.setattr(sys, "argv", train_args + ["--resume"])
        train.main()
        monkeypatch.setattr(sys, "argv", ["eval", "--model", mode, "--checkpoint", str(runs / mode / "best.pt"),
                            "--device", "cpu", "--data-root", str(root), "--out-dir", str(results)])
        evaluate.main()
    files = sorted(results.glob("*.jsonl"))
    monkeypatch.setattr(sys, "argv", ["compare", "--results", *map(str, files), "--data-root", str(root),
                        "--student-root", str(runs), "--output", str(results / "summary.json")])
    compare()
    report = json.loads((results / "summary.json").read_text())
    assert report["improvements"]["overall"]["valid_replicates"] == 10000
    diagnostics = json.loads(targets.with_name("train_target_diagnostics.json").read_text())
    overall = report["teacher_supervision"]["overall"]
    assert overall["image"]["mean_iou"] == diagnostics["overall"]["image"]["mean_iou"]
    assert overall["video"]["boundary_f1"] == 0
    delta = -100 * overall["image"]["boundary_f1"]
    assert delta < 0
    paired = overall["video_minus_image"]["boundary_f1"]
    assert paired["delta_pp"] == pytest.approx(delta)
    assert paired["ci95_pp"] == pytest.approx([delta, delta])
    markdown = (results / "summary.md").read_text()
    student, teacher_section = markdown.split("## Teacher supervision on the training set")
    assert "Student performance on the held-out test set" in student and "ΔBF1" in student
    assert "ΔBF1 (95% CI)" in teacher_section
    assert "Δcoverage (95% CI)" in teacher_section
    assert "| overall | 0 | 1 | 0 | 0 |" in teacher_section
    for file in files:
        row = json.loads(file.read_text())
        file.write_text(json.dumps(dict(row, frame="wrong")))
    with pytest.raises(ValueError, match="selection"):
        compare()


def test_prepare_rejects_invalid_soft_artifact(prepared):
    from temporal_distillation.student.prepare import prepare
    root, teacher, targets = fixed_teacher_data(prepared, False, False)
    path = io.pred_path(teacher, "image", "v0")
    pred = io.VideoPredictions.load(path)
    pred.mask_data.fill(np.nan)
    pred.save(path)
    with pytest.raises(ValueError, match="Invalid soft mask"):
        prepare(root, teacher, targets)
    pred.mask_kind = "binary"
    pred.save(path)
    with pytest.raises(ValueError, match="soft teacher"):
        prepare(root, teacher, targets)
    assert not targets.exists()


def test_teacher_intervals_include_all_miss_videos():
    from temporal_distillation.student.prepare import supervision_diagnostics

    miss = dict(video="a", bin="low", iou_image=0., iou_video=0., det_image=-1, det_video=-1)
    hit = dict(video="b", bin="high", iou_image=.75, iou_video=0., det_image=0, det_video=-1)
    report = supervision_diagnostics([miss, miss, hit])
    overall = report["overall"]["video_minus_image"]
    assert report["bootstrap"] == dict(unit="training_video", replicates=10000, seed=0)
    assert overall["valid_replicates"] == 10000
    assert overall["video_count"] == 2 and overall["instance_count"] == 3
    assert overall["best_iou"] == dict(delta_pp=-25., ci95_pp=[-75., 0.])
    assert overall["coverage"]["delta_pp"] == pytest.approx(-100 / 3)
    assert overall["coverage"]["ci95_pp"] == [-100., 0.]
    high = report["high"]["video_minus_image"]
    assert 0 < high["valid_replicates"] < 10000
    assert high["best_iou"]["ci95_pp"] == [-75., -75.]
    medium = report["medium"]["video_minus_image"]
    assert medium["valid_replicates"] == 0 and medium["coverage"]["ci95_pp"] is None


def test_parallel_prepare_matches_serial(prepared):
    import shutil
    from temporal_distillation.student.prepare import prepare

    root, teacher, path = fixed_teacher_data(prepared, True, False)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["videos"]["second"] = manifest["videos"]["v0"]
    manifest_path.write_text(json.dumps(manifest))
    for folder in ("JPEGImages", "Annotations"):
        shutil.copytree(root / folder / "v0", root / folder / "second")
    for mode in ("image", "video"):
        shutil.copy(io.pred_path(teacher, mode, "v0"), io.pred_path(teacher, mode, "second"))

    serial = prepare(root, teacher, path)
    expected = path.read_bytes()
    parallel = prepare(root, teacher, path, workers=2)
    assert parallel == serial
    assert path.read_bytes() == expected
    assert [json.loads(line)["video"] for line in path.read_text().splitlines()] == ["second", "v0"]
