"""Check local execution and job dependencies without a GPU or scheduler."""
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
    Path(".venv/bin/python").chmod(0o755)
    submitted = []

    def fake_sbatch(command, env, text):
        assert command[0] == "sbatch"
        submitted.append((command, env))
        return f"{len(submitted)};cluster\n"

    monkeypatch.setattr(launch.shutil, "which", lambda name: None)
    monkeypatch.setattr(launch.subprocess, "check_output", fake_sbatch)
    monkeypatch.setattr(sys, "argv", ["launch"])
    return submitted


def test_submission(jobs, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["launch", "--slurm"])
    monkeypatch.setattr(launch.shutil, "which", lambda name: "/bin/sbatch")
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


@pytest.fixture
def local(monkeypatch):
    calls = []

    def record(command, env, check):
        assert check
        calls.append((command, env))

    monkeypatch.setattr(launch.subprocess, "run", record)
    return calls


def test_local(jobs, local):
    launch.main()
    assert not jobs
    student, teacher, data, inference, prep, image, video, eval_i, eval_v, summary, plots = local
    assert "torch.cuda.init()" in student[0][-1]
    assert teacher[0][:6] == ["conda", "run", "--no-capture-output", "-n", "sam3", "python"]
    assert data[0] == ["bash", "temporal_distillation/run_sailvos_handoff.sbatch"]
    assert data[1]["REPO"] == str(Path.cwd())
    assert inference[1]["SAM3_RETURN_LOGITS"] == "1"
    assert "--splits" in inference[0] and "train" in inference[0]
    assert "temporal_distillation.student.prepare" in prep[0]
    for mode, training, evaluation in (("image", image, eval_i), ("video", video, eval_v)):
        assert training[0][-4:] == ["--teacher-mode", mode, "--device", "cuda"]
        assert f"student_outputs/sailvos_soft/{mode}/best.pt" in evaluation[0]
        assert f"eval_outputs/sailvos_soft/student_{mode}_eval.jsonl" in summary[0]
    assert summary[0][-1] == plots[0][-1] == "eval_outputs/sailvos_soft/summary.json"


def test_local_failure_stops_pipeline(jobs, monkeypatch):
    calls = []

    def fail(command, **kwargs):
        calls.append(command)
        if len(calls) == 2:
            raise FileNotFoundError(command[0])

    monkeypatch.setattr(sys, "argv", ["launch", "--sam3-python", "/other env/bin/python"])
    monkeypatch.setattr(launch.subprocess, "run", fail)
    with pytest.raises(SystemExit, match="SAM 3 CUDA check failed"):
        launch.main()
    assert calls[1][0] == "/other env/bin/python"
    assert len(calls) == 2 and not jobs


def test_dry_run_and_existing_outputs(jobs, local, monkeypatch):
    for flags in ([], ["--slurm"]):
        monkeypatch.setattr(sys, "argv", ["launch", "--dry-run", *flags])
        launch.main()
    assert not jobs and not local
    monkeypatch.setattr(sys, "argv", ["launch"])
    old = Path("student_outputs/sailvos_soft/image/best.pt")
    old.parent.mkdir(parents=True)
    old.touch()
    with pytest.raises(SystemExit):
        launch.main()
    assert not jobs


def test_reuse(jobs, local, monkeypatch):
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
    assert not jobs and len(local) == 8
    assert "temporal_distillation.student.prepare" in local[1][0]
    monkeypatch.setattr(sys, "argv", ["launch", "--slurm", "--reuse-teachers"])
    monkeypatch.setattr(launch.shutil, "which", lambda name: "/bin/sbatch")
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
