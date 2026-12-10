Preliminary teacher results on SAIL-VOS v2 (fixed target per video), 2026-12-10.
Covers 133 of 135 videos: fra_2_int (eval) and chinese_2_int (train) were still missing; rerun when they finish.
Four videos with no detection in either mode are kept as misses in threshold_sweep and dropped by bootstrap_deltas.
Columns (video minus image, points, 95% video-level bootstrap CI): coverage = share of frames with best IoU >= tau;
IoU matched = mean IoU over each mode's found frames; IoU all (miss=0) = mean IoU with frames below tau set to 0;
best IoU (no tau) = mean raw best-overlap IoU, no cutoff (primary endpoint).
Reproduce: evaluate_teacher.py --write-pairs, then threshold_sweep.py and bootstrap_deltas.py (see teacher/README.md).
train_only/ is the same analysis restricted to the train split.
