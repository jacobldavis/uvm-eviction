#!/bin/bash
# Two applications sharing the GPU at once: each fits alone, together they don't (about 115-125%).
# Run as root in the container: ./colocate_v3.sh search|run
#   search: best static placement pair, found with both running together (stock driver): coordinate descent
#           over each app's candidates (all m, all d, all h, one allocation d or h with the rest m), by makespan;
#           the result goes to $BEST
#   run:    rounds of uvm (stock driver, all m), offline (stock driver, the labels a profile taken alone gives:
#           every large allocation d, since each fits alone), static (the pair from search), online (our driver,
#           knapsack shared by both processes) and onlinesep (one knapsack per process)
# Per-app results: strategied apps in <app>_co<config>_numa_pref.data, llama.cpp in
# default/llama/results/co.csv, hpgmg in default/colocate_hpgmg.txt; makespans in $SPANS
PHASE=${1:?usage: colocate_v3.sh search|run}
B=/uvm-eviction/benchmarks
D=/uvm-eviction/drivers/x86_64-555.42.02
OUT=/uvm-eviction/mim_dmesg/hpcs_mim_dmesg_colocate_$PHASE.txt
BEST=$B/default/colocate_best.txt
SPANS=$B/default/colocate_makespan.txt
ROUNDS=${ROUNDS:-3}
GB=${GB:-7}
LIMIT=${LIMIT:-600}
export TIMEOUT=$LIMIT
# kernel pairs, then pairs with real applications: llama.cpp inference (Qwen2.5-7B Q8, 8.1 GB of weights)
# next to HPGMG-FV (27 boxes of 128^3, about 6.7 GB) or MLP training
PAIRS=${PAIRS:-"sgemm+FDTD-2D cg+sgemm bfs-worst+2DCONV GESUMMV+nw mlptrain+cg FDTD-2D+bfs-worst llama+hpgmg2 llama+mlptrain hpgmg2+mlptrain"}
# large allocations per strategied app
declare -A N=([sgemm]=3 [FDTD-2D]=3 [cg]=9 [bfs-worst]=3 [2DCONV]=2 [nw]=2 [GESUMMV]=5 [mlptrain]=6)
LLAMA_MODEL=models/qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf

rep() { printf "$1%.0s" $(seq $2); }
# placement for a config: m (all m), d (offline), or an explicit placement
place() { # app config
  case $2 in
  m) case $1 in llama) echo m ;; hpgmg2) rep m 64 ;; *) rep m ${N[$1]} ;; esac ;;
  # hpgmg can't take d: the CPU fills its vectors after they are allocated
  d) case $1 in llama) echo d ;; hpgmg2) rep m 64 ;; *) rep d ${N[$1]} ;; esac ;;
  *) echo $2 ;;
  esac
}
# candidates for the static search
cands() {
  case $1 in
  llama)  echo m d s0.1 s0.25 s0.5 ;;
  hpgmg2) echo $(rep m 64) $(rep h 64) ;;
  *) local n=${N[$1]} i p
     echo $(rep m $n) $(rep d $n) $(rep h $n)
     for i in $(seq 0 $((n - 1))); do
       for l in d h; do p=$(rep m $n); echo ${p:0:$i}$l${p:$((i + 1))}; done
     done ;;
  esac
}
# start one app in the background: app placement tag; it writes ok or fail to /tmp/co_status_<app>
launch() {
  local st=/tmp/co_status_$1
  rm -f $st
  case $1 in
  llama)
    # m: managed memory; d: cudaMalloc; s<f>: managed, last share f of the weights on the host (hpcs_split.patch)
    local env="GGML_CUDA_ENABLE_UNIFIED_MEMORY=1"
    case $2 in d) env= ;; s*) env="$env HPCS_SPLIT=${2#s}" ;; esac
    (cd $B/default/llama && env CUDA_VISIBLE_DEVICES=0 $env timeout $LIMIT build/bin/llama-bench -m $LLAMA_MODEL \
       -lm none -p 512 -n 256 -r 3 -o csv 2>/dev/null > /tmp/co_llama.csv
     # one line per test (prompt, generation) when it finishes
     [ $(grep -c 'qwen' /tmp/co_llama.csv) -ge 2 ] && echo ok > $st || echo fail > $st
     sed "s/^/$3,$2,/" /tmp/co_llama.csv >> results/co.csv) & ;;
  hpgmg2)
    (cd $B/strategied/hpgmg2 && s=$(date +%s.%N) &&
     CUDA_MANAGED_FORCE_DEVICE_ALLOC=1 OMP_NUM_THREADS=4 timeout $LIMIT ./build/bin/hpgmg-fv 7 27 -p $2 > /tmp/co_hpgmg.log 2>&1;
     rc=$?; [ $rc = 0 ] && grep -q 'time=' /tmp/co_hpgmg.log && echo ok > $st || echo fail > $st
     echo "$3 $2 rc=$rc wall $(awk "BEGIN {print $(date +%s.%N) - $s}") $(grep -oE 'time=[0-9.]+' /tmp/co_hpgmg.log | head -1)" \
       >> $B/default/colocate_hpgmg.txt) & ;;
  *)
    (cd $B/strategied/$1 && PERF_TAG=$3 ./run_numa.sh $GB -p $2 > /dev/null 2>&1
     # the run's block is the last one in its data file
     awk '/^\.\//{b=""} {b=b $0 "\n"} END {exit !(b ~ /GPU Runtime/ && b ~ /did not time out/)}' *_$3_numa_pref.data \
       && echo ok > $st || echo fail > $st) & ;;
  esac
}
load() { rmmod nvidia-uvm 2>/dev/null; insmod "$@" || exit 1; }
driver() {
  case $1 in
  online)    load $D/faults-new/kernel/nvidia-uvm.ko hpcs_online_mim=1 ;;
  onlinesep) load $D/faults-new/kernel/nvidia-uvm.ko hpcs_online_mim=1 hpcs_mim_global=0 ;;
  *)         load $D/vanilla/kernel/nvidia-uvm.ko ;;
  esac
}
# run a pair at once, print the makespan (a failed or timed-out app makes it the limit): label a pa b pb tag
pair() {
  local s=$(date +%s.%N) fail=0 p
  launch $2 $3 $6; local ra=$!
  launch $4 $5 $6; local rb=$!
  wait $ra; wait $rb
  local span=$(awk "BEGIN {print $(date +%s.%N) - $s}")
  for p in $2 $4; do [ "$(cat /tmp/co_status_$p 2>/dev/null)" = ok ] || fail=1; done
  # a failed run (out of memory, time limit, crash) counts as the limit, so the search never picks it
  [ $fail = 1 ] && span=$LIMIT
  echo "$1 $2:$3+$4:$5 makespan $span$([ $fail = 1 ] && echo ' failed')" >> $SPANS
  dmesg | grep -E "hpcs_mim: .*->|read by the CPU|Xid|NV_ERR" >> $OUT; dmesg -C
  echo $span
}

for d in sgemm FDTD-2D cg bfs-worst 2DCONV nw GESUMMV mlptrain; do (cd $B/strategied/$d && make -j > /dev/null); done
mkdir -p $B/default/llama/results
dmesg -C
date >> $OUT

case $PHASE in
search)
  driver static
  for p in $PAIRS; do
    a=${p%+*}; b=${p#*+}
    pa=$(place $a m); pb=$(place $b m)
    best=$(pair search $a $pa $b $pb cosearch)
    # a, then b, then a again with the other fixed
    for turn in a b a; do
      if [ $turn = a ]; then list=$(cands $a); else list=$(cands $b); fi
      for c in $list; do
        if [ $turn = a ]; then [ $c = $pa ] && continue; t=$(pair search $a $c $b $pb cosearch)
        else [ $c = $pb ] && continue; t=$(pair search $a $pa $b $c cosearch); fi
        if awk "BEGIN {exit !($t < $best)}"; then
          best=$t; if [ $turn = a ]; then pa=$c; else pb=$c; fi
        fi
      done
    done
    echo "$p $pa $pb $best" >> $BEST
  done
  ;;
run)
  for i in $(seq $ROUNDS); do
    for p in $PAIRS; do
      a=${p%+*}; b=${p#*+}
      for c in uvm offline static online onlinesep; do
        case $c in
        uvm|online|onlinesep) pa=$(place $a m); pb=$(place $b m) ;;
        offline) pa=$(place $a d); pb=$(place $b d) ;;
        static) read -r pa pb <<< "$(awk -v p=$p '$1 == p {x = $2 " " $3} END {print x}' $BEST)"
                [ -z "$pa" ] && continue ;;
        esac
        driver $c
        echo "== $i $c $p" >> $OUT
        pair "$i $c" $a $pa $b $pb co$c > /dev/null
      done
    done
  done
  ;;
*) echo "unknown phase $PHASE"; exit 1 ;;
esac
rmmod nvidia-uvm; insmod $D/vanilla/kernel/nvidia-uvm.ko
