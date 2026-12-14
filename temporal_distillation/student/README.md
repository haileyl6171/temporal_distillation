# Minimal student distillation

This module runs the two experimental arms: EfficientViT-SAM-L0 with the mask
 decoder trained on either SAM 3 image or video teacher masks. The image and
 prompt encoders stay frozen (including normalization statistics); there is no
 temporal input, feature loss, Dice loss, augmentation, or other student variant.
 Both arms share paired object/frame samples, GT boxes, decoder initialization,
 seed, optimization budget and validation population. Only `teacher_mode` changes.

## 1. Environment (separate from SAM 3)

Set up `.venv` from the outer repository root. For SLURM, create it on the cluster
and install PyTorch wheels compatible with the cluster's CUDA driver.

```bash
uv venv --python 3.10 --seed .venv
source .venv/bin/activate
# On the cluster, install the CUDA torch and torchvision wheels first.
python -m pip install -r temporal_distillation/student/requirements.txt
git submodule update --init efficientvit
export EFFICIENTVIT_ROOT="$PWD/efficientvit"
export PYTHONPATH="$EFFICIENTVIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p checkpoints
wget -O checkpoints/efficientvit_sam_l0.pt \
  https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt
```

`git submodule update --init efficientvit` checks out the upstream revision pinned
by this repository. `PYTHONPATH` exposes that checkout to local training.
The wrapper uses the upstream `create_efficientvit_sam_model`
API, native image transform and mask postprocessing. L0 uses a 512-pixel padded
encoder input and 1024-long-side prompt geometry.
Record `git -C "$EFFICIENTVIT_ROOT" rev-parse HEAD`, `python -m pip freeze`,
and `sha256sum checkpoints/efficientvit_sam_l0.pt` so both runs use the same
revision, environment, and weights. No real checkpoint or GPU was available when
creating this module; dependency versions are not yet validated as a pinned
environment.

## 2. Inputs

* `DATA_ROOT`: the prepared MOSE directory containing `manifest.json`,
  `JPEGImages/` and `Annotations/`.
* `TEACHER_ROOT`: directory containing `image/<video>.npz`, `video/<video>.npz`
  and `student_pairs.jsonl`. Both teacher modes must have been generated.
* The pair file must have been created against the same NPZ files and manifest.
  Do not regenerate either arm's teacher outputs after pair generation.

If the pairs file does not exist, in the teacher environment run from the outer root:

```bash
python temporal_distillation/teacher/evaluate_teacher.py \
  --data-root /path/to/mosev1 --out-dir /path/to/teacher_outputs \
  --splits train --write-pairs
```

This overwrites the teacher evaluator's `teacher_eval.json` and pair file in the
chosen output directory. If you already have a full teacher evaluation and pair
file, simply use that file; the student filters out non-training splits. Validation
needs no teacher predictions. It uses every visible GT object in the selected
validation frames. The held-out eval split is not used during training.

## 3. Verify before training

```bash
python -m pytest -q temporal_distillation/tests/test_student.py
```

The tests run on CPU and create their own data, configuration, and checkpoints
in temporary directories. They use a fake model for training and gradient checks.

## 4. Train

Set `teacher_mode` to `image` or `video` in `config/student.yaml`. Edit its `paths`
section to choose the data, teacher masks, pairs file, pretrained checkpoint, and
output directory. Relative paths resolve from the repository root when you run
the commands below there. When changing teacher data, set both `teacher_root` and
`pairs` to the matching inputs. Use `--teacher-mode` to override the YAML for one run.

```bash
python -m temporal_distillation.student.train
python -m temporal_distillation.student.train --teacher-mode image
```

Defaults: AdamW (lr 1e-4, weight decay 1e-4), 20 epochs, batch size 8, seed 42,
CUDA fp16 autocast and gradient scaling. The only loss is BCEWithLogits: compute
per-object mean pixel BCE at the original image resolution, then average equally
across objects. Teacher masks are binarized using the existing `binary_masks()`
helper. Frozen encoders run without gradients; decoder logits are differentiably
upsampled and unpadded using the official postprocessing. The quality-score head
is not supervised or used for mask selection.

The loader shuffles video order and within-video sample order each epoch, using a
bounded two-video NPZ cache per worker. This avoids thrashing the cache by mixing
80 videos randomly in a batch. Both arms visit the exact same object records in
the same order given identical settings. No persistent embedding cache is used.
For a short real smoke run add `--epochs 1 --batch-size 2 --output-root smoke_outputs`.
Use the same batch size and seed for both final runs. A CPU debug run can use
`--device cpu --num-workers 0` (no AMP). The default training duration and batch
size are starting values; GPU memory, throughput and convergence remain untested.

### SLURM (MIT cluster)

Submit from the outer root after setting up `.venv` and initializing the
EfficientViT submodule. The job reads `config/student.yaml` when it starts.

```bash
mkdir -p logs
sbatch temporal_distillation/student/run_train.sbatch
TEACHER_MODE=image sbatch temporal_distillation/student/run_train.sbatch
```

Pass a YAML path as the first argument after the script to select a different
configuration. `TEACHER_MODE`, `DATA_ROOT`, `TEACHER_ROOT`, `CKPT`, and `OUT_DIR`
override the corresponding YAML values when set for the job. Use the same
config for both teacher modes.

The job uses the repository's `efficientvit/` checkout by default. For a shared
cluster checkout, set `EFFICIENTVIT_ROOT` to its absolute path and use the revision
pinned by the submodule.

The script requests one L40S on `mit_normal_gpu`, 8 CPUs, 64 GB host RAM, and six
hours. It activates `.venv`, checks CUDA, and launches training with `srun`.
`BATCH_SIZE`, `EPOCHS`, `REPO`, and `RESUME=1` can be set in the job environment.

### Decoder initialization ablation

`decoder_init` defaults to `pretrained` (including the intermediate checkpoint
configuration). Set it to `random` to retain the checkpoint's frozen image and
prompt encoders but replace the entire mask decoder with a fresh upstream
L0 decoder before optimizer construction. This is decoder-only training from
scratch, not full-model training from scratch. The same seed initializes both
arms; keep all other settings identical. The scratch configs use separate
output directories and the same initial 20-epoch budget as `config/student.yaml`.

```bash
TEACHER_MODE=image sbatch temporal_distillation/student/run_train.sbatch config/student_scratch.yaml
TEACHER_MODE=video sbatch temporal_distillation/student/run_train.sbatch config/student_scratch.yaml
# After both jobs finish:
sbatch temporal_distillation/run_eval.sbatch config/eval_scratch.yaml
```

For local training, pass `--config config/student_scratch.yaml --teacher-mode image`
(or `video`) to `python -m temporal_distillation.student.train`. No new teacher
predictions are needed. Scratch evaluation scores both trained students, both
teachers, and one L0 checkpoint baseline. In the evaluation YAML, set
`pretrained_decoder_init: random` to score the checkpoint's encoders with an
untrained decoder initialized with seed 42. Set it to `pretrained` to score the
checkpoint's original decoder. Both settings write `student_pretrained_eval.jsonl`.
Compare image and video within each initialization setting on the same eval split.

## 5. Outputs and resuming

`student_outputs/{image,video}/` contains:

* `best.pt`: full upstream model weights and training state at the best validation
  mean instance GT IoU (ties retain the earlier checkpoint).
* `last.pt`: same information at the latest completed epoch.
* `metrics.jsonl`: one row per epoch (BCE, overall and bin-specific validation IoU,
  counts, learning rate, epoch seconds, best-checkpoint flag). Missing bins are null.
* `config.yaml`: resolved configuration including absolute paths and teacher mode.

Resume an interrupted run by repeating the **same** command with `--resume` (or
`RESUME=1` for SLURM). Resume is at epoch boundaries and requires identical resolved
configuration. A new experiment must use a new output root; existing runs are not
silently overwritten. Keep model/data files unchanged when resuming. CUDA kernels
may still be nondeterministic across hardware/software versions.

See the [final evaluation workflow](../../docs/reproduction.md#final-evaluation) for held-out
accuracy and full-clip benchmarks. With the EfficientViT checkout on `PYTHONPATH`,
you can also load the complete fine-tuned model directly from a training checkpoint.

```python
import torch
from efficientvit.sam_model_zoo import create_efficientvit_sam_model
from temporal_distillation.student.model import Student

# Only load trusted local training checkpoints: they contain Python RNG state.
ckpt = torch.load('student_outputs/video/best.pt', map_location='cpu', weights_only=False)
sam = create_efficientvit_sam_model('efficientvit-sam-l0', pretrained=False)
sam.load_state_dict(ckpt['model'])
student = Student(sam).cuda().eval()
# Each sample has RGB uint8 HxWx3 image and xyxy box in original pixels.
with torch.no_grad():
    logits = student(samples)  # list of HxW tensors (native image sizes)
    masks = [x > 0 for x in logits]
```
