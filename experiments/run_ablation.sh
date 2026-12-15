#!/bin/bash
# Why is Orion-lite's HP tail a bit worse than Orion (ncu)? Swap one profile field at a time:
#   hyb_cls = ncu profile with lite's compute/memory classes
#   hyb_dur = lite profile with ncu's durations
set -e
cd ~/orion
for s in hyb_cls hyb_dur; do
  venv/bin/python experiments/run.py --systems orion --label $s --force_profile_set $s --tag ablation --reps 3
done
echo ABL_DONE
