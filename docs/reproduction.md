# Reproduce the SAIL-VOS experiment

Run commands from the repository root. Choose the [CPU smoke test](#cpu-smoke-test) to check the pipeline with synthetic data or follow the [GPU setup](#one-time-setup) to run the experiment.

## CPU smoke test

For a CPU-only check, use Python 3.10 or 3.11 in a separate environment. No cluster, model weights, submodule or SAIL-VOS download is required.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install 'torch>=2.3' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r temporal_distillation/requirements.txt PyYAML 'matplotlib>=3.7'
bash run_experiment.sh --smoke
```

The tests exercise simulated job submission, teacher generation, training and evaluation of both students, and reporting on temporary fixtures. Their scores have no research significance. If you already have the student environment, just run the last command.

## One-time setup

Local runs require Bash and a CUDA-capable PyTorch installation. Install `curl` if you need to download the dataset. To select a particular GPU, set `CUDA_VISIBLE_DEVICES` before launching.

1. Follow the [student environment setup](../temporal_distillation/student/README.md#1-environment-separate-from-sam-3) to create `.venv`, initialize the EfficientViT submodule and download `checkpoints/efficientvit_sam_l0.pt`.
2. For teacher generation, set up a separate SAM 3 environment using the example below. Skip this step if you have the prepared dataset and matching raw predictions and will use `--reuse-teachers`.
3. Review the [training](../config/student_sailvos.yaml) and [evaluation](../config/eval_sailvos.yaml) configs. Paths are relative to the repository root. Keep both `data_root` values identical and match `student_root` to `paths.output_root`. Use fresh student and evaluation directories for each run and keep `paths.pairs` inside the student output directory.
4. Run `bash run_experiment.sh --dry-run` to review the paths. The data preparation scripts stream about 181 GB of image archives unless a prepared manifest exists. Teacher generation resumes from existing per-video predictions, so use a fresh `teacher_root` if the selection, prompts or weights changed.

### SAM 3 environment

The local launcher uses `conda run -n sam3` by default. You can also install these dependencies in a separate Python 3.12 environment and pass its interpreter with `--sam3-python`. The example uses PyTorch 2.7.1 with CUDA 12.6. Adjust the CUDA build for your driver. Downloading the checkpoint requires an account with access to SAM 3.

```bash
conda create -n sam3 python=3.12 -y
conda activate sam3
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
git clone https://github.com/facebookresearch/sam3.git ~/sam3
git -C ~/sam3 checkout e5c4f02
python -m pip install -e ~/sam3 -r temporal_distillation/requirements.txt \
  'setuptools<81' pycocotools einops decord psutil hydra-core pandas matplotlib
python temporal_distillation/teacher/patch_sam3_logits.py --sam3-dir ~/sam3/sam3
hf auth login
hf download facebook/sam3 sam3.pt --local-dir checkpoints
conda deactivate
```

Both launch modes set `SAM3_RETURN_LOGITS=1` for teacher inference.

### Paper calibration

The reported experiment fitted a separate temperature for each teacher on training frames where both teachers matched the target at IoU ≥ 0.5. The fit used pixels inside the ground-truth box expanded by 20% on each side. The students trained on all 2,000 targets, including misses. Only the training masks were temperature-scaled.

The default config leaves calibration off. To use the rounded temperatures reported in the paper, save the following as `config/paper_temperatures.json`.

```json
{
  "image": {"T": 0.63},
  "video": {"T": 1.59}
}
```

Add `calibration: config/paper_temperatures.json` under the existing `paths` key in [student_sailvos.yaml](../config/student_sailvos.yaml) before launching either mode. If you have the original full-precision `calibration_temperatures.json`, point `paths.calibration` to that file instead. Both students read the same file and use the temperature for their teacher mode.

### Run locally

```bash
bash run_experiment.sh
```

The launcher runs each stage in the foreground and stops on the first failure. It prepares the data, generates teacher predictions, matches targets, trains both students sequentially, evaluates them and generates plots.

| Option | Purpose |
| --- | --- |
| `--dry-run` | Preview the execution mode, paths and stages. Requires PyYAML. |
| `--reuse-teachers` | Use existing raw soft predictions for both modes and skip SAM 3 setup and inference. |
| `--sam3-checkpoint /path/to/sam3.pt` | Select another checkpoint for local or SLURM inference. |
| `--sam3-python /path/to/env/bin/python` | Use a separate local SAM 3 interpreter without Conda. |

### Engaging SLURM

From the login node, submit the jobs and check their status with

```bash
bash run_experiment.sh --slurm
squeue -u "$USER"
```

The launcher returns after submission. Both students can train in parallel after target preparation succeeds. Use shared storage accessible to all compute nodes and leave the configs unchanged until the jobs finish. The scripts use Engaging partitions, the `miniforge` module and L40S GPUs for the students. On other SLURM clusters, adapt the resource directives and environment setup. Job logs are under `logs/`, `temporal_distillation/logs/` and `slurm-<jobid>.out`. The evaluation launcher logs the IDs of the student evaluation and summary jobs. A failed dependency stops downstream work.

## Manual workflow

The following examples run individual stages on Engaging. For a local GPU, use the [quick start](../README.md#quick-start).

### 1. Prepare the fixed selection

Use an existing prepared SAIL-VOS directory or submit the handoff job below. Set the paths to your storage. Skip the job if the data is already prepared.

```bash
DATA="$PWD/temporal_distillation/data/sailvos"
TEACHER="$PWD/teacher_data/sailvos"
SAM3="$PWD/checkpoints/sam3.pt"
mkdir -p temporal_distillation/logs logs
SAILVOS_OUT="$DATA" sbatch temporal_distillation/run_sailvos_handoff.sbatch
```

Each clip has one text prompt and a fixed numeric target ID. A prompt such as `person` can describe several instances, so matching uses the target ID. Occlusion scores are clipped to `[0, 1]`. Of the 135 videos, 131 contribute frames to all three occlusion bands.

The job reproduces the committed selection, downloads annotations, streams the image archives and verifies the prepared data. Wait for it to succeed before generating predictions. See [storage and maintenance](sailvos.md) for the Python reader, packed masks and label review.

### 2. Generate training masks

If you already have raw soft predictions for this selection, skip to step 3. Earlier selections that scored the most occluded object in each frame used different targets and frames.

In the SAM 3 environment, enable video logits with the [local patch](../temporal_distillation/teacher/patch_sam3_logits.py). Adjust the package path to your checkout. The patch backs up the original files and supports `--revert`.

```bash
python temporal_distillation/teacher/patch_sam3_logits.py --sam3-dir ~/sam3/sam3
export SAM3_RETURN_LOGITS=1
python temporal_distillation/teacher/generate.py --data-root "$DATA" \
  --out-dir "$TEACHER" --splits train --modes image video \
  --prompts temporal_distillation/manifests/prompts_sailvos.json --checkpoint "$SAM3"
```

Keep both `image/<video>.npz` and `video/<video>.npz` through evaluation. Check the generation logs for missing soft masks or binary fallbacks. Preparation expects genuine probabilities or logits. The files record detections, so a frame with no detections cannot independently confirm that inference ran.

### 3. Train both students and queue evaluation

Edit [student_sailvos.yaml](../config/student_sailvos.yaml) and [eval_sailvos.yaml](../config/eval_sailvos.yaml) if you changed the default paths. Set both `data_root` values to `$DATA`, the training `teacher_root` to `$TEACHER`, and the evaluation `student_root` to the training `output_root`. Use fresh output directories and set `paths.pairs` to the new training run’s `train_targets.jsonl`.

Preparation selects the prediction with the highest positive IoU against the visible target for each teacher mode. A miss contributes an all-zero mask to the loss. Both students therefore train on all 2,000 target frames, including frames where both teachers miss. Preparation also writes `train_target_diagnostics.json` beside the shared training records.

Submit these jobs in the same shell. The dependencies allow both training runs to start after preparation succeeds. Evaluation waits for both runs.

```bash
prep_job=$(sbatch --parsable temporal_distillation/student/run_prepare.sbatch config/student_sailvos.yaml)
image_job=$(sbatch --parsable --dependency="afterok:${prep_job%%;*}" --export=ALL,TEACHER_MODE=image temporal_distillation/student/run_train.sbatch config/student_sailvos.yaml)
video_job=$(sbatch --parsable --dependency="afterok:${prep_job%%;*}" --export=ALL,TEACHER_MODE=video temporal_distillation/student/run_train.sbatch config/student_sailvos.yaml)
sbatch --dependency="afterok:${image_job%%;*}:${video_job%%;*}" temporal_distillation/run_eval.sbatch config/eval_sailvos.yaml
```

## Final evaluation

Each run saves the checkpoint with the highest validation IoU as `best.pt`. Evaluation scores both checkpoints on the same 875 held-out target frames across 35 videos. The comparison checks the training configurations, initial decoder hashes, training manifest hashes and sample order for each epoch.

In the configured `eval_out_dir`, open **`summary.md`** for the tables or `summary.json` for the underlying metrics. The two `student_{image,video}_eval.jsonl` files contain individual predictions’ scores.

- **Held-out students** — Compare mean IoU and boundary F1 overall and within each occlusion band. The report also includes foreground precision and recall, empty masks, area ratios and catastrophic failures.
- **Training-set teachers** — Inspect best-overlap IoU, boundary F1, positive-overlap coverage and how often one or both modes missed the target. These scores use the training assignments.

Differences are reported in percentage points with 95% intervals from 10,000 paired bootstrap draws. Resampling whole videos keeps frames from the same clip together.

To generate plots from the default output directory, run

```bash
.venv/bin/python -m temporal_distillation.plot_sailvos eval_outputs/sailvos_soft/summary.json
```

For full-clip timing and memory measurements, see the [benchmark workflow](mose.md#efficiency-optional-separate-run-no-predictions-saved).

## Tests

```bash
.venv/bin/python -m pytest -q temporal_distillation/tests
```
