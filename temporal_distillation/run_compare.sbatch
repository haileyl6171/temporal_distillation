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
EVAL_OUT_DIR=${EVAL_OUT_DIR:-eval_outputs}
if [[ ${STUDENT_ONLY:-0} == 1 ]]; then
    srun .venv/bin/python -m temporal_distillation.compare \
        --results "$EVAL_OUT_DIR"/student_{image,video}_eval.jsonl \
        --data-root "$DATA_ROOT" --student-root "$STUDENT_ROOT" --output "$EVAL_OUT_DIR/summary.json"
    if [[ ${SAILVOS_PLOTS:-0} == 1 ]]; then
        srun .venv/bin/python -m temporal_distillation.plot_sailvos "$EVAL_OUT_DIR/summary.json"
    fi
    exit 0
fi
teacher_results="${TEACHER_ROOT:?set TEACHER_ROOT to the SAM 3 predictions directory}"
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
