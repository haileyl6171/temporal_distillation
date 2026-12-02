"""Combine the original (box-crop) prompts with confident labels from the masked-crop pass.

The box crop sees context and is reliable for whole objects; the masked crop isolates an object from its
neighbours (a hand beside parrots, a sailor inside a boat) but is unreliable on thin or fragmentary objects.
So: keep every original prompt, and add a masked-crop label only when CLIP is confident (probability >= tau).
Prompts only ever grow, so no video can lose a prompt that already worked.

  python teacher/merge_prompts.py --old prompts_mose.json --masked labels_debug_v2.json --tau 0.6 \
      --out prompts_mose_v3.json --changed-out changed_videos_v3.txt
  python teacher/merge_prompts.py --old prompts_mose.json --masked labels_debug_v2.json --sweep

--manual manual_labels.json ({video: "label" | ["label", ...]}) appends hand-assigned categories on top. Use it
for objects too occluded for CLIP (a lone hand, a pair of legs): label what the object IS by looking at it, not
whichever prompt makes the teacher match. Report how many videos were hand-corrected.
"""
from __future__ import annotations

import argparse
import json
from typing import Dict, List, Tuple


def merge(old: Dict[str, List[str]], masked: Dict[str, dict], tau: float) -> Tuple[Dict[str, List[str]], Dict[str, list]]:
    """Returns (new prompts, {video: [(label, prob, gt_id), ...]} of the additions)."""
    new, added = {}, {}
    for v, labels in old.items():
        cur = list(labels)
        for gid, top in sorted(masked.get(v, {}).items()):
            label, p = top[0]
            if p >= tau and label not in cur:
                cur.append(label)
                added.setdefault(v, []).append((label, p, gid))
        new[v] = cur
    return new, added


def apply_manual(new: Dict[str, List[str]], manual: Dict[str, object]) -> Dict[str, List[str]]:
    """Append hand-assigned labels (a string or a list per video) that are not already prompted."""
    out = {v: list(l) for v, l in new.items()}
    for v, labels in manual.items():
        for lab in ([labels] if isinstance(labels, str) else labels):
            if lab not in out.setdefault(v, []):
                out[v].append(lab)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="original prompts json {video: [labels]}")
    ap.add_argument("--masked", required=True, help="--debug json from make_prompts.py --crop masked")
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--changed-out", default=None, help="videos whose prompt set grew (one per line)")
    ap.add_argument("--manual", default=None, help="json {video: label or [labels]} of hand-assigned extra categories")
    ap.add_argument("--sweep", action="store_true", help="only print how many videos change per tau")
    a = ap.parse_args()
    old, masked = json.load(open(a.old)), json.load(open(a.masked))
    if a.sweep:
        print("tau   videos_changed  prompts_added")
        for tau in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
            _, add = merge(old, masked, tau)
            print(f"{tau:4.2f}  {len(add):14d}  {sum(len(x) for x in add.values()):13d}")
        return
    new, added = merge(old, masked, a.tau)
    if a.manual:
        manual = json.load(open(a.manual))
        after = apply_manual(new, manual)
        by_hand = sorted(v for v in manual if after.get(v) != new.get(v))
        new = after
        for v in by_hand:
            added.setdefault(v, [])
        print(f"hand-labelled videos ({len(by_hand)}): " + ", ".join(f"{v} -> {'|'.join(new[v])}" for v in by_hand))
    for v in sorted(added):
        print(f"{v}  {'|'.join(old[v])}  +  " + ", ".join(f"{l} ({p:.2f}, obj {g})" for l, p, g in added[v]))
    print(f"\ntau={a.tau}: {len(added)} videos get extra prompts ({sum(len(x) for x in added.values())} added)")
    if a.out:
        json.dump(new, open(a.out, "w"), indent=1, sort_keys=True)
    if a.changed_out:
        open(a.changed_out, "w").write("\n".join(sorted(added)) + "\n")


if __name__ == "__main__":
    main()
