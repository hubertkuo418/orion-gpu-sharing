#!/bin/bash
# Build Orion against the CUDA/cuDNN/cuBLAS libraries shipped in the PyTorch pip wheels.
# No system CUDA toolkit / nvcc required: Orion's scheduler and interceptor are host-only code.
set -e
ORION_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-$ORION_DIR/../.venv}"
NV="$(echo "$VENV"/lib/python3*/site-packages/nvidia)"
INC="-I$NV/cuda_runtime/include -I$NV/cudnn/include -I$NV/cublas/include -I$NV/cuda_nvcc/include -I$NV/cuda_cccl/include"
LIBDIR="$ORION_DIR/build/lib"
mkdir -p "$LIBDIR"
ln -sf "$NV/cuda_runtime/lib/libcudart.so.12" "$LIBDIR/libcudart.so"
ln -sf "$NV/cudnn/lib/libcudnn.so.9"          "$LIBDIR/libcudnn.so"
ln -sf "$NV/cublas/lib/libcublas.so.12"       "$LIBDIR/libcublas.so"
ln -sf "$NV/cublas/lib/libcublasLt.so.12"     "$LIBDIR/libcublasLt.so"
LIBS="-L$LIBDIR -Wl,-rpath,$NV/cuda_runtime/lib:$NV/cudnn/lib:$NV/cublas/lib -lcudart -lcudnn -lcublas -lcublasLt -lpthread -ldl"
CXX="${CXX:-g++}"
FLAGS="-O3 -fPIC -shared -w -std=c++17"

cd "$ORION_DIR/src/cuda_capture"
$CXX $FLAGS utils_interc.cpp intercept_cudnn.cpp intercept_cublas.cpp intercept_temp.cpp $INC $LIBS -o libinttemp.so
echo "built src/cuda_capture/libinttemp.so"

cd "$ORION_DIR/src/scheduler"
$CXX $FLAGS utils_sched.cpp scheduler_eval.cpp $INC $LIBS -o scheduler_eval.so
echo "built src/scheduler/scheduler_eval.so"
