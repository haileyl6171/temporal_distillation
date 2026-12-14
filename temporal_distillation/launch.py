"""Submit the paired SAIL-VOS experiment to Engaging SLURM from the repository root."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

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


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="bash run_experiment.sh",
                                     epilog="Use --smoke alone for the synthetic CPU tests.")
    parser.add_argument("--sam3-checkpoint", type=Path, default=Path("checkpoints/sam3.pt"))
    parser.add_argument("--reuse-teachers", action="store_true",
                        help="Use existing soft predictions for the fixed training selection")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without submitting jobs")
    args = parser.parse_args()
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
    print(f"Data: {data} ({'reuse' if prepared else 'download and verify'})")
    print(f"Teachers: {teacher} ({'reuse' if args.reuse_teachers else 'generate image and video'})")
    print(f"Prepare targets -> train image + video students in {student} -> evaluate -> summarize and plot")
    print(f"Results: {results}/summary.md, summary.json and plots/")
    if args.dry_run:
        return

    if not shutil.which("sbatch") or not Path(".venv/bin/python").is_file():
        parser.error("Full runs require SLURM and the repository .venv")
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
