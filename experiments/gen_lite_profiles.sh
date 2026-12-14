#!/bin/bash
# Improvement B: generate Orion profiles without Nsight Compute / root (a few seconds per model).
source ~/orion/run_env.sh
OUT=~/orion/benchmarking/model_kernels/rtx4070_lite
mkdir -p $OUT ~/orion/results/lite_gen && cd ~/orion/results/lite_gen
gen() { # name arch bs train iters
cat > $1.json <<EOT
[{"arch":"$2","kernel_file":"auto","num_kernels":536870912,"num_iters":$5,
"args":{"model_name":"$2","batchsize":$3,"rps":0,"uniform":false,"dummy_data":true,"train":$4}}]
EOT
/usr/bin/time -f "$1 wall=%es" env ORION_GEN_PROFILE=$OUT/$1 LD_PRELOAD=$ORION_PRELOAD $PY ~/orion/benchmarking/launch_jobs.py --algo orion --config_file $1.json > $1.log 2>&1
grep -h "orion-lite\] client" $1.log
}
gen resnet50_4_fwd resnet50 4 false 30
gen mobilenet_v2_4_fwd mobilenet_v2 4 false 30
gen resnet50_32_train resnet50 32 true 20
gen mobilenet_v2_64_train mobilenet_v2 64 true 20
