"""Check job dependencies and the two training modes without contacting SLURM."""
from pathlib import Path
import shutil
import sys

import pytest

from temporal_distillation import launch


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(tmp_path)
    Path("config").mkdir()
    for config in (launch.TRAIN, launch.EVAL):
        shutil.copy(repo / config, config)
    for path in (".venv/bin/python", "efficientvit/efficientvit/sam_model_zoo.py",
                 "checkpoints/efficientvit_sam_l0.pt", "checkpoints/sam3.pt"):
        file = Path(path)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    submitted = []

    def fake_sbatch(command, env, text):
        assert command[0] == "sbatch"
        submitted.append((command, env))
        return f"{len(submitted)};cluster\n"

    monkeypatch.setattr(launch.shutil, "which", lambda name: "/bin/sbatch")
    monkeypatch.setattr(launch.subprocess, "check_output", fake_sbatch)
    monkeypatch.setattr(sys, "argv", ["launch"])
    return submitted


def test_submission(jobs, monkeypatch):
    monkeypatch.setenv("CKPT", "unrelated.pt")
    monkeypatch.setenv("EPOCHS", "1")
    launch.main()
    assert len(jobs) == 6
    assert jobs[0][0][-1].endswith("run_sailvos_handoff.sbatch")
    assert "--array=0-3" in jobs[1][0]
    assert jobs[1][1]["EXTRA_ARGS"] == "--splits train"
    assert jobs[1][1]["CKPT"].endswith("/checkpoints/sam3.pt")
    for (cmd, _), dep in zip(jobs[1:], ["1", "2", "3", "3", "4:5"]):
        assert "--dependency=afterok:" + dep in cmd
    assert [env["TEACHER_MODE"] for _, env in jobs[3:5]] == ["image", "video"]
    assert "CKPT" not in jobs[3][1] and "EPOCHS" not in jobs[3][1]
    assert jobs[-1][1]["SAILVOS_PLOTS"] == "1"
    assert jobs[-1][0][-1] == str(launch.EVAL)


def test_dry_run_and_existing_outputs(jobs, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["launch", "--dry-run"])
    launch.main()
    assert not jobs
    monkeypatch.setattr(sys, "argv", ["launch"])
    old = Path("student_outputs/sailvos_soft/image/best.pt")
    old.parent.mkdir(parents=True)
    old.touch()
    with pytest.raises(SystemExit):
        launch.main()
    assert not jobs


def test_reuse(jobs, monkeypatch):
    data = Path("temporal_distillation/data/sailvos")
    for directory in ("JPEGImages", "Annotations"):
        (data / directory).mkdir(parents=True)
    (data / "manifest.json").write_text(
        '{"videos":{"clip":{"target_prompt":"person","split":"train"}}}')
    prompts = launch.ROOT / "manifests/prompts_sailvos.json"
    prompts.parent.mkdir()
    prompts.write_text('{"clip":["person"]}')
    for mode in ("image", "video"):
        folder = Path("teacher_data/sailvos") / mode
        folder.mkdir(parents=True)
        (folder / "clip.npz").touch()
    monkeypatch.setattr(sys, "argv", ["launch", "--reuse-teachers"])
    launch.main()
    assert len(jobs) == 4
    assert jobs[0][0][-2].endswith("run_prepare.sbatch")


def test_summary_plots(tmp_path, monkeypatch):
    import json
    from temporal_distillation import plot_sailvos

    # Balanced synthetic scores exercise the full three-band plotting contract.
    delta = {"delta_pp": 10, "ci95_pp": [5, 15]}
    report = {"teacher_supervision": {}, "improvements": {},
              "accuracy": {"student_image": {}, "student_video": {}}}
    for group in plot_sailvos.GROUPS:
        teacher = {"video_minus_image": {"best_iou": delta}}
        for mode, score in (("image", .5), ("video", .6)):
            teacher[mode] = dict(mean_iou=score, boundary_f1=score, coverage=1)
            report["accuracy"]["student_" + mode][group] = dict(
                iou=score, boundary_f1=score, empty_mask=0)
        report["teacher_supervision"][group] = teacher
        report["improvements"][group] = {"iou": delta}
    report["teacher_supervision"]["overall"].update(
        count=4, joint=dict(both=4, video_only=0, image_only=0, neither=0))
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps(report))
    monkeypatch.setattr(sys, "argv", ["plot_sailvos", str(summary)])
    plot_sailvos.main()
    assert len(list((tmp_path / "plots").glob("*.png"))) == 4
