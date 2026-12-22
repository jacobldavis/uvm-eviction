#!/bin/bash
# Online driver overhead under default UVM placement (all 'm'). Run as root in the container: ./overhead_v3.sh
# vanilla: stock driver; off: faults-new, online MIM off (fault logger only);
# track: online MIM does all its bookkeeping but never applies a label
cd /uvm-eviction/benchmarks/scriptsv3
ROUNDS=${ROUNDS:-5}
mkdir -p /uvm-eviction/mim_dmesg
OUT=/uvm-eviction/mim_dmesg/hpcs_mim_dmesg_overhead.txt
NEVER=4294967295
TRACK="--driver-arg hpcs_online_mim=1 --driver-arg hpcs_mim_stable=$NEVER --driver-arg hpcs_mim_cpu_faults=$NEVER --driver-arg hpcs_mim_pin=0"
# app:size:policy; 50% fits in GPU memory
RUNS=${RUNS:-"sgemm:50:mmm FDTD-2D:50:mmm sgemm:100:mmm sgemm:125:mmm cg:125:mmmmmmmmm mlptrain:125:mmmmmm pagerank:125:mmmmm FDTD-2D:125:mmm"}

# tag run [driver args]
one() {
  IFS=: read -r app ps pol <<< "$2"
  echo "== $1 $2" >> $OUT
  TIMEOUT=600 python3 -u perkernel.py --apps $app --psizes $ps --tag $1 --skip-baseline --policies $pol ${@:3}
  dmesg -T | grep -E "hpcs_mim|Xid|NV_ERR" | grep -v " window " >> $OUT
  # last window of each allocation, for the fault count
  dmesg -T | grep " window " | awk '{for (i = 1; i < NF; i++) if ($i == "window") last[$(i-1)] = $0} END {for (a in last) print last[a]}' >> $OUT
  dmesg -C
}
arm() {
  case $1 in
  vanilla) one ovvanilla $2 ;;
  off)     one ovoff $2 --driver faults-new ;;
  track)   one ovtrack $2 --driver faults-new $TRACK ;;
  esac
}

dmesg -C
date > $OUT
# once with every window printed, to count faults; not timed
for r in $RUNS; do one ovcount $r --driver faults-new $TRACK --driver-arg hpcs_mim_verbose=1; done
order=(vanilla off track)
for i in $(seq $ROUNDS); do
  for r in $RUNS; do
    for a in "${order[@]}"; do arm $a $r; done
  done
  order=("${order[@]:1}" "${order[0]}")
done
