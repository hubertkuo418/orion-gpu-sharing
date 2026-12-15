#!/bin/bash
# Original-Orion profiling with Nsight Compute. Needs access to GPU performance counters:
#   sudo ~/orion/profiling/rtx4070/run_ncu.sh
set -e
ORION_HOME=/home/hubert/orion
PY=$ORION_HOME/venv/bin/python
OUT=$ORION_HOME/profiling/rtx4070/ncu_raw
mkdir -p $OUT
METRICS=gpu__time_duration.sum,launch__grid_size,launch__block_size,launch__registers_per_thread,\
launch__shared_mem_per_block_static,launch__shared_mem_per_block_dynamic,\
launch__occupancy_limit_blocks,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem,launch__occupancy_limit_warps,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,\
smsp__sass_thread_inst_executed_op_fadd_pred_on.sum.per_cycle_elapsed,\
smsp__sass_thread_inst_executed_op_fmul_pred_on.sum.per_cycle_elapsed,\
smsp__sass_thread_inst_executed_op_ffma_pred_on.sum.per_cycle_elapsed,\
smsp__cycles_elapsed.avg.per_second,dram__bytes.sum.per_second,\
sm__inst_executed_pipe_tensor.sum

run() { # name model bs [--train]
  echo "=== $1"
  ncu --profile-from-start off --csv --page raw --print-units base --print-kernel-base mangled \
      --metrics $METRICS --log-file $OUT/$1.log \
      env PYTHONNOUSERSITE=1 $PY $ORION_HOME/profiling/rtx4070/ncu_models.py --model $2 --batchsize $3 $4 > /dev/null
  # --log-file receives the CSV report together with ==PROF== status lines
  grep -v '^==' $OUT/$1.log > $OUT/$1.csv && rm $OUT/$1.log
}
run resnet50_4_fwd resnet50 4
run mobilenet_v2_4_fwd mobilenet_v2 4
run resnet50_32_train resnet50 32 --train
run mobilenet_v2_64_train mobilenet_v2 64 --train
chown -R $(stat -c %U $ORION_HOME/src) $OUT
echo done
