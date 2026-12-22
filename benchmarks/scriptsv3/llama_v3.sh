#!/bin/bash
# llama.cpp inference (Qwen2.5-7B FP16, 15.2 GB) under UVM: run as root in the container, one phase at a time
# results: /uvm-eviction/benchmarks/default/llama/results/<phase>.csv (llama-bench csv); dmesg to mim_dmesg
cd /uvm-eviction/benchmarks/default/llama
# one GPU: llama.cpp would otherwise split the model over both TITAN Vs
export CUDA_VISIBLE_DEVICES=0
PHASE=${1:?usage: llama_v3.sh smoke|offline|uvm|static|online|onlinesplit|static2|online2|numa|var|var2|final|alt|rep}
MODEL=${MODEL:-models/qwen2.5-7b-instruct-fp16-00001-of-00004.gguf}
KO=/uvm-eviction/drivers/x86_64-555.42.02/faults-new/kernel/nvidia-uvm.ko
BENCH="timeout ${TIMEOUT:-3600} build/bin/llama-bench -m $MODEL -lm none -p 512 -n 16 -r 2 -o csv"
DEPTHS=${DEPTHS:-0,8192,32768}
mkdir -p results /uvm-eviction/mim_dmesg
CSV=results/$PHASE.csv
OUT=/uvm-eviction/mim_dmesg/hpcs_mim_dmesg_llama_$PHASE.txt

load() { rmmod nvidia-uvm 2>/dev/null; insmod $KO "$@" || exit 1; }
save() { dmesg -T | grep -E "hpcs_mim|Xid|NV_ERR|uvm" >> $OUT; dmesg -C; }
# tag each run's csv lines (llama-bench prints a header per call)
run() { local tag=$1; shift; echo "== $tag" >&2; "$@" 2>>results/$PHASE.log | sed "s/^/$tag,/" >> $CSV; }
dmesg -C
date > $OUT

case $PHASE in
smoke)
  # one short run under plain UVM: checks the build, the model and the managed buffer sizes (see the .log)
  load
  run uvm env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 timeout 900 build/bin/llama-bench -m $MODEL -lm none -p 512 -n 32 -r 1 -ngl 99 -o csv
  save
  ;;
offline)
  # the real-world offline baseline: no UVM, the first N layers on the GPU, the rest computed on the CPU
  load
  for ngl in 12 16 18 20 22 24; do run ngl$ngl $BENCH -ngl $ngl -d $DEPTHS; done
  save
  ;;
uvm)
  # all layers on the GPU in managed memory, default driver
  load
  run uvm env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 $BENCH -ngl 99 -d $DEPTHS
  save
  ;;
static)
  # offline UVM split: the last HPCS_SPLIT share of each large buffer on the host (h), the rest preferred on the GPU
  load
  for f in 0.2 0.3 0.4 0.5; do run split$f env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 HPCS_SPLIT=$f $BENCH -ngl 99 -d $DEPTHS; done
  save
  ;;
static2)
  # static split of the weights only (KV cache preferred on the GPU, whole)
  load
  for f in 0.1 0.15 0.2 0.25 0.3 0.35; do run wsplit$f env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 HPCS_SPLIT=$f $BENCH -ngl 99 -d $DEPTHS; done
  save
  ;;
online2)
  # online slices, slice-only prefetch, twice; then without prefetch
  for i in 1 2; do
    load hpcs_online_mim=1 hpcs_mim_split=1 hpcs_mim_prefetch=2
    run split_q$i env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 $BENCH -ngl 99 -d $DEPTHS
    save
  done
  load hpcs_online_mim=1 hpcs_mim_split=1
  run split_nopf env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 $BENCH -ngl 99 -d $DEPTHS
  save
  ;;
onlinesplit)
  # online MIM with driver slices (prefetched)
  load hpcs_online_mim=1 hpcs_mim_split=1 hpcs_mim_prefetch=1
  run split env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 $BENCH -ngl 99 -d $DEPTHS
  save
  ;;
final)
  # final defaults: online next to the static weights splits, same conditions, all depths
  load
  for f in 0.2 0.3; do run fwsplit$f env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 HPCS_SPLIT=$f $BENCH -ngl 99 -d $DEPTHS; done
  save
  for i in 1 2; do
    load hpcs_online_mim=1
    run fonline_$i env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 $BENCH -ngl 99 -d $DEPTHS
    save
  done
  ;;
alt)
  # mode check: static 0.3 (fast/slow marker) next to online final defaults and online without rule decay / stable 1
  for i in 1 2 3; do
    load
    run awsplit0.3_$i env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 HPCS_SPLIT=0.3 $BENCH -ngl 99 -d $DEPTHS
    save
    load hpcs_online_mim=1
    run aonline_$i env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 $BENCH -ngl 99 -d $DEPTHS
    save
    load hpcs_online_mim=1 hpcs_mim_rule_decay=0 hpcs_mim_stable=1
    run aonlineold_$i env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 $BENCH -ngl 99 -d $DEPTHS
    save
  done
  ;;
rep)
  # repeats with the final defaults: static weights splits, CPU offload and online, alternated
  for i in 1 2 3 4 5; do
    load
    for f in 0.15 0.2 0.3; do run rwsplit${f}_$i env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 HPCS_SPLIT=$f $BENCH -ngl 99 -d $DEPTHS; done
    run rngl20_$i $BENCH -ngl 20 -d $DEPTHS
    save
    load hpcs_online_mim=1
    run ronline_$i env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 $BENCH -ngl 99 -d $DEPTHS
    save
  done
  ;;
var2)
  # same-conditions table: static 0.2 / 0.3, online split, CPU offload (ngl 20), alternated, all depths
  for i in 1 2; do
    load
    for f in 0.2 0.3; do run v2wsplit${f}_$i env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 HPCS_SPLIT=$f $BENCH -ngl 99 -d $DEPTHS; done
    run v2ngl20_$i $BENCH -ngl 20 -d $DEPTHS
    save
    load hpcs_online_mim=1 hpcs_mim_split=1 hpcs_mim_prefetch=2
    run v2split_$i env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 $BENCH -ngl 99 -d $DEPTHS
    save
  done
  ;;
var)
  # run-to-run variance: static 0.2 and online split alternated; host memory per node of the running bench
  # and load on the host every 20 s go to the .log
  mon() { while sleep 20; do p=$(pgrep -f bin/llama-bench | tail -1); [ -n "$p" ] && numastat -p $p | tail -1; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' '; cat /proc/loadavg; done >> results/var.mon; }
  mon & M=$!
  for i in 1 2 3 4; do
    load
    echo "== static $i $(date)" >> results/var.mon
    run vwsplit0.2_$i env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 HPCS_SPLIT=0.2 $BENCH -ngl 99 -d 0,8192
    save
    load hpcs_online_mim=1 hpcs_mim_split=1 hpcs_mim_prefetch=2
    echo "== online $i $(date)" >> results/var.mon
    run vsplit_$i env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 $BENCH -ngl 99 -d 0,8192
    save
  done
  kill $M
  ;;
numa)
  # host memory preferred on the GPU's node (1), as in the suite
  N="numactl --preferred=1"
  load
  for f in 0.15 0.2 0.25 0.3 0.35; do run nwsplit$f env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 HPCS_SPLIT=$f $N $BENCH -ngl 99 -d $DEPTHS; done
  run nngl20 $N $BENCH -ngl 20 -d $DEPTHS
  save
  for i in 1 2 3; do
    load hpcs_online_mim=1 hpcs_mim_split=1 hpcs_mim_prefetch=2
    run nsplit_q$i env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 $N $BENCH -ngl 99 -d $DEPTHS
    save
  done
  ;;
online)
  # online MIM, current defaults
  load hpcs_online_mim=1
  run online env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 $BENCH -ngl 99 -d $DEPTHS
  save
  ;;
esac
load
