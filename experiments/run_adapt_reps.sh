#!/bin/bash
# Two more repetitions (r1, r2) of the phased-load adaptive experiment; r0 comes from run_remaining.sh.
set -e
cd ~/orion
PY=venv/bin/python
A="--tag adapt --arrival_file experiments/arrivals_phased.json --hp_iters 2110 --reps 3"
$PY experiments/run.py --systems orion_lite --label static_default $A
$PY experiments/run.py --systems orion_lite --label static_aggressive --be_duration 3000000 $A
$PY experiments/run.py --systems orion_lite --label static_conservative --be_duration 25000 --env ORION_SM_THRESHOLD=0 $A
$PY experiments/run.py --systems orion_adapt $A \
    --env ORION_ADAPT_SM=1,ORION_ADAPT_AI=50000,ORION_ADAPT_MAX=3000000,ORION_ADAPT_MIN=10000,ORION_ADAPT_MARGIN=0.9
echo REPS_DONE
# Adaptive controller started from the aggressive configuration (3 ms, SM cap 46): does it recover by itself?
$PY experiments/run.py --systems orion_adapt --label adapt_from_aggressive --be_duration 3000000 $A \
    --env ORION_ADAPT_SM=1,ORION_ADAPT_AI=50000,ORION_ADAPT_MAX=3000000,ORION_ADAPT_MIN=10000,ORION_ADAPT_MARGIN=0.9
echo FROM_AGGR_DONE
