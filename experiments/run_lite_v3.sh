#!/bin/bash
# Re-run everything that uses orion-lite profiles after the v3 fix (library ops -> max_sms+1 SMs).
set -e
cd ~/orion
PY=venv/bin/python
$PY experiments/run.py --systems orion_lite --tag main --reps 3
echo MAIN_DONE
./experiments/run_adapt_reps.sh
