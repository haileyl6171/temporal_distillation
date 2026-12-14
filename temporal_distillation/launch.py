"""Run the paired SAIL-VOS experiment locally on CUDA or submit it to Engaging SLURM."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path("temporal_distillation")
TRAIN = Path("config/student_sailvos.yaml")
EVAL = Path("config/eval_sailvos.yaml")


def submit(stage, script, *, after="", options=(), args=(), **variables):
    command = ["sbatch", "--parsable", "--export=ALL", *options]
    if after:
        command.extend(["--kill-on-invalid-dep=yes", "--dependency=afterok:" + after])
    command.extend([str(ROOT / script), *map(str, args)])
    # The existing scripts accept interactive overrides. Keep stale shell values
    # from changing the two runs or selecting a different dataset.
    env = os.environ.copy()
    for key in ("DATA_ROOT TEACHER_ROOT PAIRS OUT_DIR CKPT CALIBRATION SEED RESUME "
                "BATCH_SIZE EPOCHS TEACHER_TARGETS PRETRAINED_CHECKPOINT SAILVOS_MANIFEST "
                "EXTRA_ARGS SPLIT_FILE").split():
        env.pop(key, None)
    env.update(REPO=str(Path.cwd()))
    env.update({k: str(v) for k, v in variables.items()})
    job = subprocess.check_output(command, env=env, text=True).strip().split(";")[0]
    if not job.isdigit():
        raise SystemExit(f"Unexpected sbatch response for {stage}: {job!r}")
    print(f"{stage}: job {job}", flush=True)
    return job


def run_local(args, prepared, data, teacher, student, results, efficientvit, batch_size):
    def run(stage, *command, **variables):
        print(f"Running {stage}", flush=True)
        env = {**os.environ, **variables}
        try:
            subprocess.run(list(map(str, command)), env=env, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"{stage} failed: {exc}") from exc

    python = sys.executable
    pythonpath = os.pathsep.join(filter(None, (str(efficientvit.resolve()), os.getenv("PYTHONPATH"))))
    cuda_check = "import torch; torch.cuda.init(); print(torch.cuda.get_device_name())"
    run("student CUDA check", python, "-c", cuda_check + "; import efficientvit.sam_model_zoo",
        PYTHONPATH=pythonpath)
    if not args.reuse_teachers:
        sam3 = ([args.sam3_python] if args.sam3_python else
                ["conda", "run", "--no-capture-output", "-n", "sam3", "python"])
        run("SAM 3 CUDA check", *sam3, "-c", cuda_check + "; import sam3.model_builder")

    if not prepared:
        run("SAIL-VOS download and verification", "bash", ROOT / "run_sailvos_handoff.sbatch",
            REPO=str(Path.cwd()), SAILVOS_OUT=str(data.resolve()),
            SAILVOS_MANIFEST=str(ROOT / "manifests/sailvos.json"))
    if not args.reuse_teachers:
        run("SAM 3 inference", *sam3, ROOT / "teacher/generate.py", "--data-root", data,
            "--out-dir", teacher, "--splits", "train", "--modes", "image", "video",
            "--prompts", ROOT / "manifests/prompts_sailvos.json", "--checkpoint", args.sam3_checkpoint,
            "--num-shards", 1, "--shard-index", 0, SAM3_RETURN_LOGITS="1")
    run("target preparation", python, "-m", "temporal_distillation.student.prepare",
        "--config", TRAIN)
    modes = ("image", "video")
    for mode in modes:
        run(f"{mode} student training", python, "-m", "temporal_distillation.student.train",
            "--config", TRAIN, "--teacher-mode", mode, "--device", "cuda", PYTHONPATH=pythonpath)
    for mode in modes:
        run(f"{mode} student evaluation", python, "-m", "temporal_distillation.student.evaluate",
            "--data-root", data, "--model", mode, "--checkpoint", student / mode / "best.pt",
            "--device", "cuda", "--batch-size", batch_size, "--out-dir", results, PYTHONPATH=pythonpath)
    summary = results / "summary.json"
    run("comparison", python, "-m", "temporal_distillation.compare", "--results",
        *(results / f"student_{mode}_eval.jsonl" for mode in modes),
        "--data-root", data, "--student-root", student, "--output", summary)
    run("plots", python, "-m", "temporal_distillation.plot_sailvos", summary)
    print(f"Finished. See {results / 'summary.md'} and {results / 'plots'}/")


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="bash run_experiment.sh",
                                     epilog="Use --smoke alone for the synthetic CPU tests.")
    parser.add_argument("--slurm", action="store_true", help="Submit Engaging jobs instead of running locally")
    parser.add_argument("--sam3-python", type=Path, help="Local SAM 3 Python executable (default: Conda env sam3)")
    parser.add_argument("--sam3-checkpoint", type=Path, default=Path("checkpoints/sam3.pt"))
    parser.add_argument("--reuse-teachers", action="store_true",
                        help="Use existing soft predictions for the fixed training selection")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without running any stage")
    args = parser.parse_args()
    if args.sam3_python and (args.slurm or args.reuse_teachers):
        parser.error("--sam3-python applies only to local teacher generation")
    try:
        import yaml
    except ImportError:
        parser.error("Install PyYAML in .venv first (see README).")
    paths = yaml.safe_load(TRAIN.read_text())["paths"]
    evaluation = yaml.safe_load(EVAL.read_text())
    data, teacher, student = (Path(paths[k]) for k in ("data_root", "teacher_root", "output_root"))
    results = Path(evaluation["eval_out_dir"])
    if (data.resolve() != Path(evaluation["data_root"]).resolve() or
            student.resolve() != Path(evaluation["student_root"]).resolve() or
            not evaluation.get("student_only")):
        parser.error(f"Align data_root, student_root and student_only in {EVAL} with {TRAIN}")
    prepared = (data / "manifest.json").is_file()
    if args.reuse_teachers and not prepared:
        parser.error("--reuse-teachers requires the matching prepared dataset")
    print("Execution: Engaging SLURM" if args.slurm else "Execution: local CUDA, sequential")
    print(f"Data: {data} ({'reuse' if prepared else 'download and verify'})")
    print(f"Teachers: {teacher} ({'reuse' if args.reuse_teachers else 'generate image and video'})")
    print(f"Prepare targets -> train image + video students in {student} -> evaluate -> summarize and plot")
    print(f"Results: {results}/summary.md, summary.json and plots/")
    if args.dry_run:
        return

    if not os.access(".venv/bin/python", os.X_OK):
        parser.error("Set up the repository .venv first (see README)")
    if args.slurm and not shutil.which("sbatch"):
        parser.error("--slurm requires sbatch")
    efficientvit = Path(os.environ.get("EFFICIENTVIT_ROOT", "efficientvit"))
    required = [efficientvit / "efficientvit/sam_model_zoo.py", Path(paths["pretrained_checkpoint"])]
    if not args.reuse_teachers:
        required.append(args.sam3_checkpoint)
    for path in required:
        if not path.is_file():
            parser.error(f"Missing {path}. See README for setup.")
    if prepared:
        for folder in ("JPEGImages", "Annotations"):
            if not (data / folder).is_dir():
                parser.error(f"Incomplete dataset at {data}. Finish the handoff job before reuse.")
        videos = json.loads((data / "manifest.json").read_text())["videos"]
        prompts = json.loads((ROOT / "manifests/prompts_sailvos.json").read_text())
        if videos.keys() != prompts.keys() or any(
                [v.get("target_prompt")] != prompts[name] for name, v in videos.items()):
            parser.error("Prepared data does not match the fixed SAIL-VOS videos and prompts")
        if args.reuse_teachers:
            for name, video in videos.items():
                if video["split"] == "train":
                    for mode in ("image", "video"):
                        prediction = teacher / mode / f"{name}.npz"
                        if not prediction.is_file():
                            parser.error(f"Missing teacher prediction {prediction}")
    for folder in (student, results):
        if folder.exists() and any(folder.iterdir()):
            parser.error(f"Choose a fresh output directory in the configs. Found files in {folder}")
    if not args.slurm:
        run_local(args, prepared, data, teacher, student, results, efficientvit,
                  evaluation.get("batch_size", 8))
        return
    for folder in (Path("logs"), ROOT / "logs"):
        folder.mkdir(parents=True, exist_ok=True)

    previous = ""
    if not prepared:
        previous = submit("Data", "run_sailvos_handoff.sbatch", SAILVOS_OUT=data.resolve())
    if not args.reuse_teachers:
        previous = submit("SAM 3", "teacher/run_array.sbatch", after=previous, options=["--array=0-3"],
                          REPO=ROOT.resolve(), DATA_ROOT=data.resolve(), OUT_DIR=teacher.resolve(),
                          CKPT=args.sam3_checkpoint.resolve(), SAM3_RETURN_LOGITS=1,
                          PROMPTS=(ROOT / "manifests/prompts_sailvos.json").resolve(),
                          EXTRA_ARGS="--splits train")
    prep = submit("Targets", "student/run_prepare.sbatch", after=previous, args=[TRAIN])
    jobs = [submit(f"Train {mode}", "student/run_train.sbatch", after=prep,
                   args=[TRAIN], TEACHER_MODE=mode) for mode in ("image", "video")]
    submit("Evaluation launcher", "run_eval.sbatch", after=":".join(jobs), args=[EVAL],
           SAILVOS_PLOTS=1)


if __name__ == "__main__":
    main()
