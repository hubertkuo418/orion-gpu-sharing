#!/bin/bash
# Source this file: sets LD_PRELOAD / PYTHONPATH for running Orion with the pip-wheel CUDA libraries.
# ~/orion must point to this directory (paths with spaces break LD_PRELOAD).
export ORION_HOME="$HOME/orion"
NV="$(echo $ORION_HOME/venv/lib/python3*/site-packages/nvidia)"
export ORION_PRELOAD="$ORION_HOME/src/cuda_capture/libinttemp.so:$NV/cudnn/lib/libcudnn.so.9:$NV/cublas/lib/libcublasLt.so.12:$NV/cublas/lib/libcublas.so.12"
export PYTHONPATH="$ORION_HOME:$ORION_HOME/benchmarking"
export PY="$ORION_HOME/venv/bin/python"
