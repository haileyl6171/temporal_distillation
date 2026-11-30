#!/bin/bash
#SBATCH --job-name=mose-eval
#SBATCH --partition=mit_normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=slurm-%j.out
#SBATCH --no-requeue

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
.venv/bin/python - "${1:-config/eval.yaml}" <<'PY'
import os
from pathlib import Path
import subprocess
import sys

import yaml

config = Path(sys.argv[1])
path_keys = ("data_root", "student_root", "teacher_root", "eval_out_dir")
try:
    contents = config.read_text()
    settings = yaml.safe_load(contents)
    if not isinstance(settings, dict):
        raise ValueError("expected a YAML mapping")
    for key in path_keys:
        if not isinstance(settings.get(key), str) or not settings[key].strip():
            raise ValueError(f"{key} must be a nonempty path")

    teacher_format = settings.get("teacher_format", "raw")
    batch_size = settings.get("batch_size", 8)
    include_benchmarks = settings.get("include_benchmarks", False)
    if teacher_format not in ("raw", "packed"):
        raise ValueError("teacher_format must be raw or packed")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(include_benchmarks) is not bool:
        raise ValueError("include_benchmarks must be true or false")

    data_root, student_root, teacher_root, out = (Path(settings[key]) for key in path_keys)
    for path in (data_root / "manifest.json", student_root / "image/best.pt", student_root / "video/best.pt"):
        if not path.is_file():
            raise ValueError(f"missing input file {path}")
    for directory in (("masks",) if teacher_format == "packed" else ("image", "video")):
        if not (teacher_root / directory).is_dir():
            raise ValueError(f"missing teacher directory {teacher_root / directory}")
    out.mkdir(parents=True, exist_ok=True)
except (OSError, ValueError, yaml.YAMLError) as error:
    sys.exit(f"{config}: {error}")

logs = Path("logs")
logs.mkdir(exist_ok=True)
(logs / f"mose-eval-{os.environ['SLURM_JOB_ID']}.yaml").write_text(contents)

env = os.environ.copy()
env.update({key.upper(): settings[key] for key in path_keys})
env.update(REPO=str(Path.cwd()), TEACHER_FORMAT=teacher_format, BATCH_SIZE=str(batch_size),
           RUN_BENCHMARK=str(int(include_benchmarks)))

def submit(label, script, *options):
    job = subprocess.check_output(
        ["sbatch", "--parsable", "--export=ALL", *options, f"temporal_distillation/{script}"],
        env=env, text=True,
    ).strip().split(";", 1)[0]
    print(f"{label} job {job}", flush=True)
    return job

student = submit("Student evaluation", "student/run_eval.sbatch")
teacher = submit("Teacher evaluation", "teacher/run_eval.sbatch")
submit("Summary", "run_compare.sbatch", "--kill-on-invalid-dep=yes", f"--dependency=afterok:{student}:{teacher}")
PY
