#!/bin/bash
# Online MIM v3 (driver pinning): run as root in the container, one phase at a time: ./onlinemim_v3.sh <phase>
# results go to <app>_<tag>_numa_pref.data; dmesg lines to /uvm-eviction/hpcs_mim_dmesg_v3_<phase>.txt
cd /uvm-eviction/benchmarks/scriptsv3
PHASE=${1:?usage: onlinemim_v3.sh smoke|main|nopin|average|kreset|capacity|confirm|latency|rules|window|verbose}
OUT=/uvm-eviction/hpcs_mim_dmesg_v3_$PHASE.txt
ON="--driver faults-new --driver-arg hpcs_online_mim=1 --skip-baseline"
CG=mmmmmmmmm
TL=mmmmmmmmmmmmmmmmmmmm
MARKERS="CUDA_INJECTION64_PATH=/uvm-eviction/tools/kernel_marker/libkernel_marker.so HPCS_KERNEL_MAP=/tmp/hpcs_kernels.csv"

save() { dmesg -T | grep -E "hpcs_mim|Xid|NV_ERR|uvm" >> $OUT; dmesg -C; }
dmesg -C
date > $OUT

case $PHASE in
smoke)
  # pinning on, one run each: MVT should still go to h, cg 100% should pin and stay at about 0.6 s
  TIMEOUT=600 python3 -u perkernel.py --apps MVT --psizes 100 $ON --tag onlinemim3 --policies m
  save
  TIMEOUT=600 python3 -u perkernel.py --apps cg --psizes 100 $ON --tag onlinemim3 --policies $CG
  save
  ;;
main)
  # pinning on, defaults, 3 runs each
  TIMEOUT=600 python3 -u perkernel.py --apps MVT --psizes 100 $ON --tag onlinemim3 --policies m m m
  TIMEOUT=600 python3 -u perkernel.py --apps ATAX --psizes 100 $ON --tag onlinemim3 --policies mddd mddd mddd
  TIMEOUT=600 python3 -u perkernel.py --apps BICG --psizes 100 $ON --tag onlinemim3 --policies mdddd mdddd mdddd
  save
  for ps in 100 125; do
    TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes $ps $ON --tag onlinemim3 --policies $CG $CG $CG
    save
    TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes $ps $ON --tag onlinemim3 \
        --driver-arg hpcs_mim_min_mb=512 --policies $TL $TL $TL
    save
  done
  ;;
nopin)
  # the same driver with pinning off should match v2 (cg 125% about 49 s)
  TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_nopin \
      --driver-arg hpcs_mim_pin=0 --policies $CG $CG
  save
  ;;
average)
  # weighted average of windows: newest window counts 10% (and 1%)
  for decay in 100000 10000; do
    TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_decay$decay \
        --driver-arg hpcs_mim_decay=$decay --policies $CG $CG
    TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes 125 $ON --tag onlinemim3_decay$decay \
        --driver-arg hpcs_mim_min_mb=512 --driver-arg hpcs_mim_decay=$decay --policies $TL $TL
    save
  done
  ;;
kreset)
  # averages start over at every kernel; needs the marker library, so the first pair is the
  # marker-only control (markers serialize launches)
  for reset in 0 1; do
    env $MARKERS TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_markers_kreset$reset \
        --driver-arg hpcs_mim_kernel_reset=$reset --policies $CG $CG
    env $MARKERS TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes 125 $ON --tag onlinemim3_markers_kreset$reset \
        --driver-arg hpcs_mim_min_mb=512 --driver-arg hpcs_mim_kernel_reset=$reset --policies $TL $TL
    save
  done
  ;;
capacity)
  # leave more of GPU memory unpinned: the knapsack may pin 90% / 75% instead of 99%
  for cap in 900000 750000; do
    TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_cap$cap \
        --driver-arg hpcs_mim_capacity=$cap --policies $CG $CG
    TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes 125 $ON --tag onlinemim3_cap$cap \
        --driver-arg hpcs_mim_min_mb=512 --driver-arg hpcs_mim_capacity=$cap --policies $TL $TL
    save
  done
  ;;
confirm)
  # more runs at 90% (and cg 125% at 75%), including the apps that fit, before changing the default
  CAP="--driver-arg hpcs_mim_capacity=900000"
  TIMEOUT=600 python3 -u perkernel.py --apps MVT --psizes 100 $ON --tag onlinemim3_cap900000 $CAP --policies m m m
  TIMEOUT=600 python3 -u perkernel.py --apps ATAX --psizes 100 $ON --tag onlinemim3_cap900000 $CAP --policies mddd mddd mddd
  TIMEOUT=600 python3 -u perkernel.py --apps BICG --psizes 100 $ON --tag onlinemim3_cap900000 $CAP --policies mdddd mdddd mdddd
  TIMEOUT=600 python3 -u perkernel.py --apps cg --psizes 100 $ON --tag onlinemim3_cap900000 $CAP --policies $CG $CG $CG
  save
  for cap in 900000 750000; do
    TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_cap$cap \
        --driver-arg hpcs_mim_capacity=$cap --policies $CG $CG $CG $CG $CG
    save
  done
  TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes 100 $ON --tag onlinemim3_cap900000 $CAP \
      --driver-arg hpcs_mim_min_mb=512 --policies $TL $TL
  save
  ;;
latency)
  # MVT/ATAX gap to static h: does deciding after fewer faults help? plus static baselines to compare
  for win in 250 100; do
    TIMEOUT=600 python3 -u perkernel.py --apps MVT --psizes 100 $ON --tag onlinemim3_win$win \
        --driver-arg hpcs_mim_window=$win --policies m m m
    TIMEOUT=600 python3 -u perkernel.py --apps ATAX --psizes 100 $ON --tag onlinemim3_win$win \
        --driver-arg hpcs_mim_window=$win --policies mddd mddd mddd
    save
  done
  # vanilla driver: static h for MVT, and ATAX with the small vectors left m (as online leaves them)
  TIMEOUT=600 python3 -u perkernel.py --apps MVT --psizes 100 --tag static3 --skip-baseline --policies h h h
  TIMEOUT=600 python3 -u perkernel.py --apps ATAX --psizes 100 --tag static3 --skip-baseline --policies hddd hddd hddd hmmm hmmm hmmm
  save
  ;;
rules)
  # what the knapsack leaves out goes to h (unpinned), CPU-read allocations go to h (cpu), and both
  UH="--driver-arg hpcs_mim_unpinned_h=1"
  CF="--driver-arg hpcs_mim_cpu_faults=1"
  TIMEOUT=600 python3 -u perkernel.py --apps cg --psizes 100 $ON --tag onlinemim3_unpinnedh $UH --policies $CG $CG $CG
  TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_unpinnedh $UH --policies $CG $CG $CG $CG $CG
  save
  for ps in 100 125; do
    TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes $ps $ON --tag onlinemim3_unpinnedh $UH \
        --driver-arg hpcs_mim_min_mb=512 --policies $TL $TL
    TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes $ps $ON --tag onlinemim3_cpuh $CF \
        --driver-arg hpcs_mim_min_mb=512 --policies $TL $TL
    TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes $ps $ON --tag onlinemim3_both $UH $CF \
        --driver-arg hpcs_mim_min_mb=512 --policies $TL $TL
    save
  done
  # both on: the other apps must not get slower
  TIMEOUT=600 python3 -u perkernel.py --apps MVT --psizes 100 $ON --tag onlinemim3_both $UH $CF --policies m m
  TIMEOUT=600 python3 -u perkernel.py --apps ATAX --psizes 100 $ON --tag onlinemim3_both $UH $CF --policies mddd mddd
  TIMEOUT=600 python3 -u perkernel.py --apps BICG --psizes 100 $ON --tag onlinemim3_both $UH $CF --policies mdddd mdddd
  TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_both $UH $CF --policies $CG $CG $CG
  save
  ;;
window)
  # shorter windows decide sooner (simulation: same labels)
  TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_win250 \
      --driver-arg hpcs_mim_window=250 --policies $CG $CG
  TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes 125 $ON --tag onlinemim3_win250 \
      --driver-arg hpcs_mim_min_mb=512 --driver-arg hpcs_mim_window=250 --policies $TL $TL
  save
  ;;
verbose)
  # one run with every window printed, to see each decision; streamed, since it overflows the dmesg buffer
  dmesg -wT > ${OUT%.txt}_windows.txt &
  WATCH=$!
  TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_verbose \
      --driver-arg hpcs_mim_verbose=1 --policies $CG
  sleep 2; kill $WATCH
  save
  ;;
esac

date >> $OUT
echo "done; dmesg lines in $OUT"
