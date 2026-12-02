# Teacher (SAM 3) pipeline

Generates SAM 3 masks for MOSE-style videos in **image mode** (per frame) and **video mode** (tracker with memory),
using the *same text prompt*, then compares both against ground truth.

Student prompts are GT boxes (derived from GT masks), identical in both arms; only the target mask differs.

## Layout
| file | purpose |
|---|---|
| `io_utils.py` | MOSE reading, GT boxes, saving/loading teacher outputs (`.npz`) |
| `matching.py` | Hungarian matching of teacher instances to GT objects; coverage / IoU |
| `sam3_adapter.py` | the only file that calls SAM 3 (**untested against the real model**) + `FakeTeacher` |
| `generate.py` | resumable, shardable generation and optional full-clip inference benchmarking |
| `evaluate_teacher.py` | coverage, IoU, mode disagreement, student pairs, and held-out mask scoring |
| `make_prompts.py` | text prompts per video: CLIP zero-shot labels of each GT object over the 36 MOSE categories (MOSE v1 has no category names) |
| `inspect_sam3.py` | print SAM 3's actual output keys, shapes and value ranges on one clip |
| `run_array.sbatch` | SLURM array job (edit paths first) |
| `run_eval.sbatch` | SLURM CPU job that scores held-out predictions from both modes |

See the [final evaluation workflow](../../README.md#final-evaluation) for held-out
accuracy and full-clip benchmark commands.

## Tests (CPU, no SAM 3 needed)
    pip install -r requirements.txt
    python -m pytest tests -q
    python teacher/generate.py --data-root <root> --out-dir /tmp/out --teacher fake --max-videos 2   # pipeline dry run

## Cluster setup (unverified; adjust modules/CUDA for Engaging)
    conda create -n sam3 python=3.12 -y && conda activate sam3
    # PyTorch 2.7+ with CUDA 12.6+ (match your cluster's CUDA module; see the SAM 3 README)
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    git clone https://github.com/facebookresearch/sam3.git ~/sam3 && pip install -e ~/sam3
    pip install -r requirements.txt
    export HF_HOME=/path/to/scratch/hf_cache
    hf auth login                                   # token from an account with SAM 3 access
    hf download facebook/sam3 --local-dir /path/to/models/sam3

## Prepared MOSE v1 subset (`manifest.json`)
If `<data-root>/manifest.json` exists, `generate.py` and `evaluate_teacher.py` use it automatically:
splits (`--splits train validation eval`), the selected frames per video, and per-frame occlusion levels
(low / medium / high). Video mode propagates over the whole clip but only the selected frames are stored and scored;
image mode only processes the selected frames. MOSE v1 has no category names, so build the text prompts once by
labelling each GT object with CLIP (needs `pip install transformers`):

    python teacher/make_prompts.py --data-root <root> --out prompts.json --debug labels_debug.json --sheet sheet.jpg

Check `sheet.jpg` and fix wrong labels in `prompts.json` by hand.

## Suggested first run
1. `python teacher/inspect_sam3.py --video-dir <one clip's JPEGImages folder> --prompt "<category>" --checkpoint <sam3.pt>`
   to see the real output structure. If keys, box format or mask kind differ from what `sam3_adapter.py` assumes, update the adapter.
2. `python teacher/generate.py ... --max-videos 2` on 2-3 real MOSE clips (needs `--prompts` with the real category names,
   see `prompts.example.json`).
3. `python teacher/evaluate_teacher.py ... --write-pairs` -> `teacher_eval.json`: coverage, IoU, and how often the modes differ.
4. If the modes barely differ or coverage is very low, revisit the prompt protocol before scaling up.

## Output format (`<out-dir>/<mode>/<video>.npz`)
`frame_names`, `frame_hw` (original H, W), and per detection `frame_idx`, `inst_id`, `prompt_idx`, `score`,
`box_xyxy` (original pixels), `mask_data` (N, h, w) with `mask_kind`:
`prob` (float16) or `binary`. SAM 3's image mode returns full-resolution sigmoid probabilities (not raw logits);
its video predictor returns only binary full-resolution masks, so `mask_kind` differs between the two modes
(`prob` vs `binary`). Threshold image-mode probabilities at 0.5 to compare like with like.
