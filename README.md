<h1 align="center">Temporal Knowledge Distillation for Efficient Single-Frame Video Segmentation</h1>

<p align="center">
  Jia Yuan (Amy) Hu &nbsp; · &nbsp; Katherine Liang &nbsp; · &nbsp; Hailey Lin<br>
  Massachusetts Institute of Technology
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="docs/reproduction.md">Reproduction guide</a>
</p>

When a person walks behind a parked car, a video model can look back at earlier frames to help identify the parts of the person still in view. Can a model learn from those earlier frames during training and then segment the person from a single image?

We used SAM 3 to label the same SAIL-VOS frames twice, first as independent images and then as part of a video. We trained one EfficientViT-SAM-L0 student on each set of masks. At test time, both students saw only the current frame and a bounding box.

The student trained on video masks reached **42.00% mean IoU**, up from 39.45% with image masks. We expected the largest gains when more of the target was hidden. That pattern appeared in the teacher’s predictions, but the student gained about 2.5 points at every occlusion level.

![Training diagram. The student encodes a single frame and box with frozen encoders. Only its mask decoder learns from the image or video masks supplied by SAM 3.](docs/student-distillation.png)

## Quick start

Follow the [GPU setup guide](docs/reproduction.md#one-time-setup) for Linux, CUDA and the model weights. To reproduce the reported runs, enable [temperature calibration](docs/reproduction.md#paper-calibration). It is off by default.

Run the experiment on one GPU from the repository root.

```bash
bash run_experiment.sh
```

The first run streams about 181 GB of image archives unless the dataset is already prepared. Use `--dry-run` to check paths before downloading. If you already have [soft masks from both teachers](docs/reproduction.md#run-locally), add `--reuse-teachers` to skip SAM 3 inference.

```bash
bash run_experiment.sh --smoke   # CPU check with synthetic data
bash run_experiment.sh --slurm   # Submit to MIT Engaging
```

The [CPU check](docs/reproduction.md#cpu-smoke-test) runs without model weights or SAIL-VOS. A full run writes tables and plots to `eval_outputs/sailvos_soft/`.

## Results

We evaluated both students on the same 875 frames from 35 held-out videos. The columns below identify the SAM 3 mode used to train each student.

| Test metric | Image masks | Video masks | Gain (pp) | 95% CI (pp) |
|:------------|------------:|------------:|----------:|------------:|
| Mean IoU | 39.45% | 42.00% | +2.55 | [0.35, 4.84] |
| Boundary F1 | 46.55% | 50.31% | +3.77 | [1.32, 6.27] |
| Foreground recall | 47.92% | 52.01% | +4.09 | [0.63, 7.81] |

Gains are in percentage points, calculated before rounding the scores. We estimated confidence intervals by resampling whole videos, keeping the two students’ predictions paired.

![Mean IoU gains from low to high occlusion. SAM 3 gains rose from 2.28 to 6.96 to 8.71 points on the training set. Student gains were 2.70, 2.42 and 2.52 points on the test set.](docs/occlusion-gains.png)

The overall mIoU gain was positive, but the confidence interval for each occlusion band included zero. The [full results](docs/results.md) break down the estimates by occlusion and examine when each model failed to produce a mask.

## Method and dataset

We selected one target per SAIL-VOS video and sampled 25 frames in which it was visible. We used 80 videos for training, 20 for validation and 35 for testing. SAIL-VOS provides the visible mask and the full object outline, including hidden regions. We grouped frames by the fraction of the object hidden, with cutoffs at 20% and 40%. We excluded frames with 60% or more occlusion from the selected set. Students predict only the visible pixels.

Both teacher runs used the same text prompt. In video mode, SAM 3 tracked the target from the first frame through the full clip. When several predictions matched the prompt, we kept the mask with the highest overlap with the visible ground truth. A miss contributed an all-zero mask.

Both students received identical boxes derived from the visible ground truth. We froze the pretrained image and prompt encoders and trained the mask decoders for 50 epochs with pixelwise binary cross-entropy. We used the same initialization and sample order in both runs and selected each checkpoint by validation mIoU.

## Documentation

- [SAIL-VOS splits, annotations and data reader](docs/sailvos.md)
- [Training, evaluation and plotting](docs/reproduction.md)
- [Earlier MOSE experiments and benchmarks](docs/mose.md)
