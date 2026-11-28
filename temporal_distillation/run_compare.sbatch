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
args=(--results "$TEACHER_ROOT"/teacher_{image,video}_eval.jsonl
      "$EVAL_OUT_DIR"/student_{image,video}_eval.jsonl
      --output "$EVAL_OUT_DIR/summary.json")
if [[ ${RUN_BENCHMARK:-0} == 1 ]]; then
    args+=(--benchmarks "$EVAL_OUT_DIR"/{teacher,student}_{image,video}_benchmark.json)
fi

module load miniforge
srun conda run --no-capture-output -n sam3 python -m temporal_distillation.compare "${args[@]}"
