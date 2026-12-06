#!/bin/bash
# SLURM array job: each task handles every N-th video. Resumable (finished videos are skipped).
#
# Submit from the repo root (the logs/ folder must exist first):
#   mkdir -p logs
#   DATA_ROOT=$HOME/orcd/scratch/mose_subset sbatch --array=0-0 teacher/run_array.sbatch              # 1 task (test)
#   EXTRA_ARGS="--max-videos 2" DATA_ROOT=... sbatch --array=0-0 teacher/run_array.sbatch              # quick smoke test
#   DATA_ROOT=... sbatch --array=0-9 teacher/run_array.sbatch                                          # full run, 10 shards
#SBATCH --job-name=sam3-teacher
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

# ---- paths (override by exporting the variable before sbatch) ----
REPO=${REPO:-$HOME/temporal-distill}
DATA_ROOT=${DATA_ROOT:?set DATA_ROOT to the folder containing JPEGImages/ and Annotations/}
OUT_DIR=${OUT_DIR:-$HOME/orcd/scratch/teacher_outputs}
CKPT=${CKPT:-$HOME/orcd/scratch/models/sam3/sam3.pt}
SPLIT_FILE=${SPLIT_FILE:-}      # optional: text file of video names
PROMPTS=${PROMPTS:-}            # optional: prompts.json
EXTRA_ARGS=${EXTRA_ARGS:-}      # optional: extra generate.py flags, e.g. "--max-videos 2"
# ------------------------------------------------------------------

module load miniforge
set +u                           # conda's activation scripts use unset variables
eval "$(conda shell.bash hook)"
conda activate sam3
set -u
export SAM3_RETURN_LOGITS=${SAM3_RETURN_LOGITS:-1}   # soft video masks (needs teacher/patch_sam3_logits.py applied to sam3)

export HF_HOME=${HF_HOME:-$HOME/orcd/scratch/hf_cache}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation on long videos
export HF_HUB_OFFLINE=1          # weights are local; never wait on the network from a compute node

echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) task=${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}"

cd "$REPO"
python teacher/generate.py \
  --data-root "$DATA_ROOT" --out-dir "$OUT_DIR" --checkpoint "$CKPT" \
  ${SPLIT_FILE:+--split-file "$SPLIT_FILE"} ${PROMPTS:+--prompts "$PROMPTS"} $EXTRA_ARGS
# shard index/count are read from SLURM_ARRAY_TASK_ID / SLURM_ARRAY_TASK_COUNT automatically
