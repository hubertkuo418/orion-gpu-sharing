#!/bin/bash
# Main comparison (Orion with ncu profiles, Orion-lite v2, REEF) and the phased-load adaptive experiment.
set -e
cd ~/orion
PY=venv/bin/python
$PY experiments/run.py --systems orion,orion_lite,reef --tag main --reps 3
A="--tag adapt --arrival_file experiments/arrivals_phased.json --hp_iters 2110"
$PY experiments/run.py --systems orion_lite --label static_default $A
$PY experiments/run.py --systems orion_lite --label static_aggressive --be_duration 3000000 $A
$PY experiments/run.py --systems orion_lite --label static_conservative --be_duration 25000 --env ORION_SM_THRESHOLD=0 $A
$PY experiments/run.py --systems orion_adapt $A \
    --env ORION_ADAPT_SM=1,ORION_ADAPT_AI=50000,ORION_ADAPT_MAX=3000000,ORION_ADAPT_MIN=10000,ORION_ADAPT_MARGIN=0.9
echo ALL_DONE
