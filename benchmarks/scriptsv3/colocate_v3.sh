#!/bin/bash
# Two applications sharing the GPU at once, each fitting alone (7 GB) but not together (14 GB, ~117%).
# Run as root in the container: ./colocate_v3.sh
# uvm: stock driver, every allocation 'm'; offline: stock driver, every large allocation 'd', which is what a
# profile taken alone gives when the data fits; online: our driver with the knapsack shared by both
# processes (global 1) or one per process (global 0). Results go to <app>_co<config>_numa_pref.data
cd /uvm-eviction/benchmarks/strategied
D=/uvm-eviction/drivers/x86_64-555.42.02
OUT=/uvm-eviction/mim_dmesg/hpcs_mim_dmesg_colocate.txt
ROUNDS=${ROUNDS:-3}
GB=${GB:-7}
export TIMEOUT=${TIMEOUT:-600}
# app:m-policy:offline-policy
APPS_M="sgemm:mmm:ddd FDTD-2D:mmm:ddd cg:mmmmmmmmm:ddddddddd bfs-worst:mmm:ddd 2DCONV:mm:dd nw:mm:dd GESUMMV:mmmmm:ddddd mlptrain:mmmmmm:dddddd"
PAIRS=${PAIRS:-"sgemm+FDTD-2D cg+sgemm bfs-worst+2DCONV GESUMMV+nw mlptrain+cg FDTD-2D+bfs-worst"}

pol() { for x in $APPS_M; do IFS=: read -r a m o <<< "$x"; [ $a = $1 ] && { [ $2 = offline ] && echo $o || echo $m; }; done; }
load() { rmmod nvidia-uvm 2>/dev/null; insmod $@ || exit 1; }
config() {
  case $1 in
  uvm|offline) load $D/vanilla/kernel/nvidia-uvm.ko ;;
  online)      load $D/faults-new/kernel/nvidia-uvm.ko hpcs_online_mim=1 ;;
  onlinesep)   load $D/faults-new/kernel/nvidia-uvm.ko hpcs_online_mim=1 hpcs_mim_global=0 ;;
  esac
}
run() { # config app
  (cd $2 && PERF_TAG=co$1 ./run_numa.sh $GB -p $(pol $2 $1) > /dev/null 2>&1)
}

for d in sgemm FDTD-2D cg bfs-worst 2DCONV nw GESUMMV mlptrain; do (cd $d && make -j > /dev/null); done
dmesg -C
date >> $OUT
for i in $(seq $ROUNDS); do
  for p in $PAIRS; do
    a=${p%+*}; b=${p#*+}
    for c in uvm offline online onlinesep; do
      config $c
      echo "== $i $c $a+$b" >> $OUT
      s=$(date +%s.%N)
      run $c $a & ra=$!
      run $c $b & rb=$!
      wait $ra $rb
      echo "$i $c $a+$b makespan $(awk "BEGIN {print $(date +%s.%N) - $s}")" >> /uvm-eviction/benchmarks/default/colocate_makespan.txt
      dmesg | grep -E "hpcs_mim: .*->|read by the CPU|Xid|NV_ERR" >> $OUT; dmesg -C
    done
  done
done
rmmod nvidia-uvm; insmod $D/vanilla/kernel/nvidia-uvm.ko
