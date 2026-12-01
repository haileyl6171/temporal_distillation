#!/bin/bash
#SBATCH --job-name=mose-summary
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

cd "${REPO:-$SLURM_SUBMIT_DIR}"
TEACHER_ROOT=${TEACHER_ROOT:?set TEACHER_ROOT to the SAM 3 predictions directory}
EVAL_OUT_DIR=${EVAL_OUT_DIR:-eval_outputs}
teacher_results="$TEACHER_ROOT"
if [[ ${TEACHER_FORMAT:-raw} == packed ]]; then teacher_results="$EVAL_OUT_DIR"; fi
args=(--results "$teacher_results"/teacher_{image,video}_eval.jsonl
      "$EVAL_OUT_DIR"/student_{image,video}_eval.jsonl)
if [[ -n ${PRETRAINED_CHECKPOINT:-} ]]; then
    args+=("$EVAL_OUT_DIR/student_pretrained_eval.jsonl")
fi
args+=(--output "$EVAL_OUT_DIR/summary.json")
if [[ ${RUN_BENCHMARK:-0} == 1 ]]; then
    args+=(--benchmarks "$EVAL_OUT_DIR"/{teacher,student}_{image,video}_benchmark.json)
fi

srun .venv/bin/python -m temporal_distillation.compare "${args[@]}"
