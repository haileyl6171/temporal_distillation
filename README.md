# Temporal distillation for single-frame segmentation

**Can a single-frame student segment partially occluded objects more accurately when it learns from a video teacher? How does the difference between video and image supervision change as occlusion increases?**

We test this on **SAIL-VOS** by running SAM 3 in two modes and training a separate EfficientViT-SAM-L0 student on each set of soft masks. At inference, both students receive one RGB frame and a bounding box derived from the target’s visible ground-truth mask. Neither student sees neighboring frames.

| Student | How SAM 3 generates supervision | Student input |
| --- | --- | --- |
| Image-trained | Segments each selected frame independently | One frame and a box |
| Video-trained | Propagates through the full clip with memory and saves predictions for the same selected frames | One frame and a box |

Both runs use the same per-video teacher prompt, training examples, box prompts, sample order, decoder initialization and optimization budget. We freeze the pretrained image and prompt encoders and train only the randomly initialized mask decoder with pixelwise binary cross-entropy.

The main comparison is **video-trained minus image-trained student performance** on unseen videos, overall and by occlusion level. A positive IoU or boundary F1 difference favors video supervision. Teacher scores on the training set help explain what changed in the supervision. Only the held-out student comparison tests whether that difference transfers to single-frame predictions.

## Quick start

After the [one-time setup](#one-time-setup), run the full SAIL-VOS experiment from the repository root on a Linux machine with a CUDA GPU.

```bash
bash run_experiment.sh
```

The default command runs in the foreground. It checks CUDA, prepares missing data, generates SAM 3 masks, matches targets and trains the two students sequentially. It then evaluates both checkpoints and writes the tables and four plots to `eval_outputs/sailvos_soft/`. Start with `summary.md` and `plots/`.

On **Engaging**, use `bash run_experiment.sh --slurm` from the login node. This submits jobs and returns immediately. Monitor them with `squeue -u "$USER"`. Both modes use the same selection, model settings and evaluation metrics.

| Command | Purpose |
| --- | --- |
| `bash run_experiment.sh --dry-run` | Preview paths and stages without starting work. Add `--slurm` to preview cluster mode. Requires PyYAML. |
| `bash run_experiment.sh --smoke` | Exercise the pipeline on CPU with synthetic data and test doubles. |
| `bash run_experiment.sh --reuse-teachers` | Skip SAM 3 generation using prepared data and existing raw soft masks for both modes. |
| `bash run_experiment.sh --sam3-checkpoint /path/to/sam3.pt` | Run with an alternate SAM 3 checkpoint path. |
| `bash run_experiment.sh --sam3-python /path/to/env/bin/python` | Use a separate local SAM 3 Python interpreter without Conda. |

### CPU smoke test

For a CPU-only check, use Python 3.10 or 3.11 in a separate environment. No cluster, model weights, submodule or SAIL-VOS download is required.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install 'torch>=2.3' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r temporal_distillation/requirements.txt PyYAML 'matplotlib>=3.7'
bash run_experiment.sh --smoke
```

The tests exercise simulated job submission, teacher generation, training and evaluation of both students, and reporting on temporary fixtures. Their scores have no research significance. If you already have the student environment, just run the last command.

## SAIL-VOS dataset

SAIL-VOS provides both visible masks and amodal masks, which cover the full object including hidden regions. This lets us measure how much of the target is hidden in each frame. **Students predict the visible mask.** The amodal mask supplies the denominator for the occlusion score.

Each of 135 videos has one fixed target instance, one text prompt and 25 selected frames. A prompt such as `person` can describe several instances, so we use the numeric target ID to identify the same object throughout the clip.

Occlusion is `1 - visible_area / amodal_area` for that target, clipped to `[0, 1]`. The full sequence remains available to the video teacher. Selection excludes frames where the target is invisible, its amodal mask is unusable or occlusion reaches 60%.

| Split | Videos | Selected frames | Low [0%, 20%) | Medium [20%, 40%) | High [40%, 60%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 80 | 2,000 | 667 | 666 | 667 |
| Validation | 20 | 500 | 167 | 166 | 167 |
| Eval | 35 | 875 | 292 | 291 | 292 |

The [manifest](temporal_distillation/manifests/sailvos.json), [target IDs](temporal_distillation/manifests/sailvos_target_instances.json) and [prompts](temporal_distillation/manifests/prompts_sailvos.json) define the experiment. The splits are disjoint by video. The bands are balanced across each split, and 131 videos contribute to all three bands.

## Reproduce the experiment

### One-time setup

Run commands from the repository root. Local runs require Bash and a CUDA-capable PyTorch installation. Install `curl` if you need to download the dataset. To select a particular GPU, set `CUDA_VISIBLE_DEVICES` before launching.

1. Follow the [student environment setup](temporal_distillation/student/README.md#1-environment-separate-from-sam-3) to create `.venv`, initialize the EfficientViT submodule and download `checkpoints/efficientvit_sam_l0.pt`.
2. For teacher generation, set up a separate SAM 3 environment using the example below. Skip this step if you have the prepared dataset and matching raw predictions and will use `--reuse-teachers`.
3. Review the [training](config/student_sailvos.yaml) and [evaluation](config/eval_sailvos.yaml) configs. Paths are relative to the repository root. Keep both `data_root` values identical and match `student_root` to `paths.output_root`. Use fresh student and evaluation directories for each run and keep `paths.pairs` inside the student output directory.
4. Run `bash run_experiment.sh --dry-run` to review the paths. The data preparation scripts stream about 181 GB of image archives unless a prepared manifest exists. Teacher generation resumes from existing per-video predictions, so use a fresh `teacher_root` if the selection, prompts or weights changed.

#### SAM 3 environment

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

#### Engaging SLURM

Use shared storage accessible to all compute nodes and leave the configs unchanged until the jobs finish. The scripts use Engaging partitions, the `miniforge` module and L40S GPUs for the students. On other SLURM clusters, adapt the resource directives and environment setup. Job logs are under `logs/`, `temporal_distillation/logs/` and `slurm-<jobid>.out`. The evaluation launcher logs the IDs of the student evaluation and summary jobs. A failed dependency stops downstream work.

### Manual workflow

The following examples run individual stages on Engaging. For a local GPU, use the [quick start](#quick-start).

#### 1. Prepare the fixed selection

Use an existing prepared SAIL-VOS directory or submit the handoff job below. Set the paths to your storage. Skip the job if the data is already prepared.

```bash
DATA="$PWD/temporal_distillation/data/sailvos"
TEACHER="$PWD/teacher_data/sailvos"
SAM3="$PWD/checkpoints/sam3.pt"
mkdir -p temporal_distillation/logs logs
SAILVOS_OUT="$DATA" sbatch temporal_distillation/run_sailvos_handoff.sbatch
```

The job reproduces the committed selection, downloads annotations, streams the image archives and verifies the prepared data. Wait for it to succeed before generating predictions. See [storage and maintenance](docs/sailvos.md) for the Python reader, packed masks and label review.

#### 2. Generate training masks

If you already have raw soft predictions for this selection, skip to step 3. Earlier selections that scored the most occluded object in each frame used different targets and frames.

In the SAM 3 environment, enable video logits with the [local patch](temporal_distillation/teacher/patch_sam3_logits.py). Adjust the package path to your checkout. The patch backs up the original files and supports `--revert`.

```bash
python temporal_distillation/teacher/patch_sam3_logits.py --sam3-dir ~/sam3/sam3
export SAM3_RETURN_LOGITS=1
python temporal_distillation/teacher/generate.py --data-root "$DATA" \
  --out-dir "$TEACHER" --splits train --modes image video \
  --prompts temporal_distillation/manifests/prompts_sailvos.json --checkpoint "$SAM3"
```

Keep both `image/<video>.npz` and `video/<video>.npz` through evaluation. Check the generation logs for missing soft masks or binary fallbacks. Preparation expects genuine probabilities or logits. The files record detections, so a frame with no detections cannot independently confirm that inference ran.

#### 3. Train both students and queue evaluation

Edit [student_sailvos.yaml](config/student_sailvos.yaml) and [eval_sailvos.yaml](config/eval_sailvos.yaml) if you changed the default paths. Set both `data_root` values to `$DATA`, the training `teacher_root` to `$TEACHER`, and the evaluation `student_root` to the training `output_root`. Use fresh output directories and set `paths.pairs` to the new training run’s `train_targets.jsonl`.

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

## Other workflows

- [MOSE v1 and benchmarking instructions](docs/mose.md) cover the earlier dataset, its mask-area proxy for occlusion and the separate efficiency benchmark.
- Run the test suite with `.venv/bin/python -m pytest -q temporal_distillation/tests`.
