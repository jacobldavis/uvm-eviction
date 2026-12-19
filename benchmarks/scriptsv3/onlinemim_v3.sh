#!/bin/bash
# Online MIM v3 (driver pinning): run as root in the container, one phase at a time: ./onlinemim_v3.sh <phase>
# results go to <app>_<tag>_numa_pref.data; dmesg lines to /uvm-eviction/hpcs_mim_dmesg_v3_<phase>.txt
cd /uvm-eviction/benchmarks/scriptsv3
PHASE=${1:?usage: onlinemim_v3.sh smoke|main|nopin|average|kreset|capacity|confirm|latency|rules|cpuh|gap|hmap|ties|thrash|others|drmax|fdtd|pfquiet|cross|cgsearch|trainsmoke|trainsearch|trainverbose|trainthrash|trainlong|window|verbose}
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
cpuh)
  # CPU-read rule alone (unpinned h made cg and tealeaf slower): the apps it shouldn't change, and a third tealeaf run
  CF="--driver-arg hpcs_mim_cpu_faults=1"
  TIMEOUT=600 python3 -u perkernel.py --apps MVT --psizes 100 $ON --tag onlinemim3_cpuh $CF --policies m m
  TIMEOUT=600 python3 -u perkernel.py --apps ATAX --psizes 100 $ON --tag onlinemim3_cpuh $CF --policies mddd mddd
  TIMEOUT=600 python3 -u perkernel.py --apps BICG --psizes 100 $ON --tag onlinemim3_cpuh $CF --policies mdddd mdddd
  TIMEOUT=600 python3 -u perkernel.py --apps cg --psizes 100 $ON --tag onlinemim3_cpuh $CF --policies $CG $CG $CG
  TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_cpuh $CF --policies $CG $CG $CG
  save
  for ps in 100 125; do
    TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes $ps $ON --tag onlinemim3_cpuh $CF \
        --driver-arg hpcs_mim_min_mb=512 --policies $TL
    save
  done
  ;;
gap)
  # decision lines now give the time since the first GPU fault and how much was already on the GPU:
  # MVT/ATAX on defaults show where online h loses to static h
  TIMEOUT=600 python3 -u perkernel.py --apps MVT --psizes 100 $ON --tag onlinemim3 --policies m m m
  TIMEOUT=600 python3 -u perkernel.py --apps ATAX --psizes 100 $ON --tag onlinemim3 --policies mddd mddd mddd
  save
  # move allocations to the GPU when they are pinned
  PF="--driver-arg hpcs_mim_prefetch=1"
  TIMEOUT=600 python3 -u perkernel.py --apps cg --psizes 100 $ON --tag onlinemim3_prefetch $PF --policies $CG $CG $CG
  TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_prefetch $PF --policies $CG $CG $CG $CG $CG
  save
  for ps in 100 125; do
    TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes $ps $ON --tag onlinemim3_prefetch $PF \
        --driver-arg hpcs_mim_min_mb=512 --policies $TL $TL
    save
  done
  ;;
hmap)
  # MVT/ATAX: the switch to h spends 1.7 s mapping 12 GB of CPU pages on the GPU; let faults map them instead.
  # The default runs log how that time splits between preferred location and accessed by
  TIMEOUT=600 python3 -u perkernel.py --apps MVT --psizes 100 $ON --tag onlinemim3 --policies m m
  TIMEOUT=600 python3 -u perkernel.py --apps MVT --psizes 100 $ON --tag onlinemim3_hmap0 \
      --driver-arg hpcs_mim_h_map=0 --policies m m m
  TIMEOUT=600 python3 -u perkernel.py --apps ATAX --psizes 100 $ON --tag onlinemim3_hmap0 \
      --driver-arg hpcs_mim_h_map=0 --policies mddd mddd mddd
  save
  # a third prefetch run of tealeaf 125%, which beat the best static placement in two runs
  TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes 125 $ON --tag onlinemim3_prefetch \
      --driver-arg hpcs_mim_prefetch=1 --driver-arg hpcs_mim_min_mb=512 --policies $TL
  save
  ;;
ties)
  # knapsack value with each window's tr capped at 5% and a 20% bonus for allocations already pinned, with prefetch on
  TIE="--driver-arg hpcs_mim_tr_cap=50000 --driver-arg hpcs_mim_hysteresis=200000 --driver-arg hpcs_mim_prefetch=1"
  TIMEOUT=600 python3 -u perkernel.py --apps cg --psizes 100 $ON --tag onlinemim3_ties $TIE --policies $CG $CG $CG
  TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_ties $TIE --policies $CG $CG $CG $CG $CG
  save
  TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes 125 $ON --tag onlinemim3_ties $TIE \
      --driver-arg hpcs_mim_min_mb=512 --policies $TL $TL
  save
  ;;
thrash)
  # an unpinned allocation that has had its own size evicted since its label last changed is pinned from then on
  TH="--driver-arg hpcs_mim_thrash=1000000"
  PF="--driver-arg hpcs_mim_prefetch=1"
  TIMEOUT=600 python3 -u perkernel.py --apps cg --psizes 100 $ON --tag onlinemim3_thrash $TH --policies $CG $CG $CG
  TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_thrash $TH --policies $CG $CG $CG $CG $CG
  save
  TIMEOUT=600 python3 -u perkernel.py --apps cg --psizes 100 $ON --tag onlinemim3_thrash_pf $TH $PF --policies $CG $CG $CG
  TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON --tag onlinemim3_thrash_pf $TH $PF --policies $CG $CG $CG $CG $CG
  save
  TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes 125 $ON --tag onlinemim3_thrash_pf $TH $PF \
      --driver-arg hpcs_mim_min_mb=512 --policies $TL $TL
  save
  ;;
others)
  # the other apps on the current defaults. 3MM, FDTD-2D and bfs-worst have no earlier runs, so each also gets
  # a default-UVM baseline (vanilla driver, all m). GRAMSCHM runs 18-26 min each, so it goes last
  for ps in 100 125; do
    TIMEOUT=1200 python3 -u perkernel.py --apps sgemm --psizes $ps $ON --tag onlinemim3 --policies mmm mmm mmm
    TIMEOUT=3600 python3 -u perkernel.py --apps 2MM --psizes $ps $ON --tag onlinemim3 --policies mmmmm mmmmm
    save
  done
  for app in 3MM FDTD-2D bfs-worst; do
    case $app in 3MM) P=mmmmmmm ;; *) P=mmm ;; esac
    for ps in 100 125; do
      TIMEOUT=7200 python3 -u perkernel.py --apps $app --psizes $ps --tag static3 --skip-baseline --policies $P
      TIMEOUT=7200 python3 -u perkernel.py --apps $app --psizes $ps $ON --tag onlinemim3 --policies $P $P
      save
    done
  done
  for ps in 125 100; do
    TIMEOUT=7200 python3 -u perkernel.py --apps GRAMSCHM --psizes $ps $ON --tag onlinemim3 --policies mmm
    save
  done
  ;;
drmax)
  # hpcs_mim_h_dr_max on (default 1.5x): the regressions from others first, then the apps whose h helped
  T="--tag onlinemim3_drmax"
  for ps in 100 125; do
    TIMEOUT=1200 python3 -u perkernel.py --apps sgemm --psizes $ps $ON $T --policies mmm mmm mmm
  done
  TIMEOUT=3600 python3 -u perkernel.py --apps 2MM --psizes 125 $ON $T --policies mmmmm mmmmm
  TIMEOUT=3600 python3 -u perkernel.py --apps 3MM --psizes 125 $ON $T --policies mmmmmmm mmmmmmm
  save
  for ps in 100 125; do
    TIMEOUT=7200 python3 -u perkernel.py --apps GRAMSCHM --psizes $ps $ON $T --policies mmm
    save
  done
  TIMEOUT=600 python3 -u perkernel.py --apps MVT --psizes 100 $ON $T --policies m m
  TIMEOUT=600 python3 -u perkernel.py --apps ATAX --psizes 100 $ON $T --policies mddd mddd
  TIMEOUT=600 python3 -u perkernel.py --apps BICG --psizes 100 $ON $T --policies mdddd mdddd
  TIMEOUT=600 python3 -u perkernel.py --apps cg --psizes 100 $ON $T --policies $CG $CG
  TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON $T --policies $CG $CG $CG
  save
  TIMEOUT=7200 python3 -u perkernel.py --apps FDTD-2D --psizes 125 $ON $T --policies mmm mmm
  TIMEOUT=7200 python3 -u perkernel.py --apps bfs-worst --psizes 125 $ON $T --policies mmm mmm
  TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes 125 $ON $T --driver-arg hpcs_mim_min_mb=512 --policies $TL
  save
  ;;
fdtd)
  # FDTD-2D with the dr ceiling off and on (5 runs each at 125%, 3 at 100%)
  for ps in 125 100; do
    n=$([ $ps = 125 ] && echo 5 || echo 3)
    P=$(for i in $(seq $n); do echo -n "mmm "; done)
    TIMEOUT=7200 python3 -u perkernel.py --apps FDTD-2D --psizes $ps $ON --tag onlinemim3_hdr0 --driver-arg hpcs_mim_h_dr_max=0 --policies $P
    save
    TIMEOUT=7200 python3 -u perkernel.py --apps FDTD-2D --psizes $ps $ON --tag onlinemim3_drmax --policies $P
    save
  done
  ;;
pfquiet)
  # prefetch on, windows that close during a prefetch dropped (hpcs_mim_prefetch_quiet=1, default)
  PF="--driver-arg hpcs_mim_prefetch=1"
  T="--tag onlinemim3_pfq"
  TIMEOUT=600 python3 -u perkernel.py --apps cg --psizes 100 $ON $T $PF --policies $CG $CG $CG
  TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 125 $ON $T $PF --policies $CG $CG $CG $CG $CG
  save
  for ps in 100 125; do
    TIMEOUT=1200 python3 -u perkernel.py --apps sgemm --psizes $ps $ON $T $PF --policies mmm mmm mmm
  done
  TIMEOUT=600 python3 -u perkernel.py --apps MVT --psizes 100 $ON $T $PF --policies m m
  TIMEOUT=600 python3 -u perkernel.py --apps ATAX --psizes 100 $ON $T $PF --policies mddd mddd
  TIMEOUT=600 python3 -u perkernel.py --apps BICG --psizes 100 $ON $T $PF --policies mdddd mdddd
  save
  TIMEOUT=7200 python3 -u perkernel.py --apps FDTD-2D --psizes 125 $ON $T $PF --policies mmm mmm
  TIMEOUT=7200 python3 -u perkernel.py --apps bfs-worst --psizes 125 $ON $T $PF --policies mmm mmm
  TIMEOUT=3600 python3 -u perkernel.py --apps 2MM --psizes 125 $ON $T $PF --policies mmmmm
  save
  TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes 125 $ON $T $PF --driver-arg hpcs_mim_min_mb=512 --policies $TL $TL
  save
  TIMEOUT=7200 python3 -u perkernel.py --apps GRAMSCHM --psizes 100 $ON $T $PF --policies mmm
  save
  ;;
cross)
  # input size as the input: each size's best static placement run at the other sizes, against online
  B100=ddddhdddd; B125=dmhdhdddd
  TIMEOUT=600 python3 -u perkernel.py --apps cg --psizes 100 --tag static3 --skip-baseline --policies $B125 $B125
  TIMEOUT=1200 python3 -u perkernel.py --apps cg --psizes 125 --tag static3 --skip-baseline --policies $B100
  for ps in 90 110 140; do
    TIMEOUT=1200 python3 -u perkernel.py --apps cg --psizes $ps --tag static3 --skip-baseline --policies $CG $B100 $B125
    TIMEOUT=1200 python3 -u perkernel.py --apps cg --psizes $ps $ON --tag onlinemim3 --policies $CG $CG
    save
  done
  TIMEOUT=3600 python3 -u perkernel.py --apps 2MM --psizes 125 --tag static3 --skip-baseline --policies ddddm
  TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes 125 --tag static3 --skip-baseline --policies hhhhhhhhhhhhhhhhhhhh
  save
  ;;
cgsearch)
  # cg at 110%: allocations 0-4 over d/m/h with 5-8 pinned (the earlier best placements all pin 5-8), plus the
  # 11 placements searched at 100% and 125%; runs past 90 s are cut (default UVM: 14 s GPU time)
  P=$(for p in d m h; do for q in d m h; do for r in d m h; do for s in d m h; do for t in d m h; do
        echo -n "$p$q$r$s${t}dddd "; done; done; done; done; done)
  P="$P ddddmdddd ddmdmdddd dmmdmdddd hhhhhhhhh mmmmmmmmm"
  TIMEOUT=90 python3 -u perkernel.py --apps cg --psizes 110 --tag search110 --skip-baseline --policies $P
  save
  ;;
trainsmoke)
  # mlptrain: default, online and a few placements at 90%, 100% and 125% to see run times
  MT="--driver-arg hpcs_mim_min_mb=512"
  for ps in 90 100 125; do
    TIMEOUT=1800 python3 -u perkernel.py --apps mlptrain --psizes $ps --tag static3 --skip-baseline \
        --policies mmmmmm ddhhdd ddhhmd dmhhdd
    TIMEOUT=1800 python3 -u perkernel.py --apps mlptrain --psizes $ps $ON $MT --tag onlinemim3 --policies mmmmmm mmmmmm
    save
  done
  ;;
trainsearch)
  # mlptrain placements: weights d/m, gradients d/m/h, Adam m and v together d/m/h, activations d/m/h,
  # workspace d/m (108); sizes from PSIZES, cut at TRAIN_TIMEOUT seconds
  P=$(for p in d m; do for q in d m h; do for r in d m h; do for s in d m h; do for t in d m; do
        echo -n "$p$q$r$r$s$t "; done; done; done; done; done)
  for ps in ${PSIZES:-100 125}; do
    TIMEOUT=${TRAIN_TIMEOUT:-300} python3 -u perkernel.py --apps mlptrain --psizes $ps --tag search --skip-baseline --policies $P
    save
  done
  ;;
trainverbose)
  # mlptrain online at 100% and 125% with every window printed (125%: activations stay unpinned)
  dmesg -wT > ${OUT%.txt}_windows.txt &
  WATCH=$!
  for ps in 100 125; do
    TIMEOUT=1800 python3 -u perkernel.py --apps mlptrain --psizes $ps $ON --driver-arg hpcs_mim_min_mb=512 \
        --driver-arg hpcs_mim_verbose=1 --tag onlinemim3_verbose --policies mmmmmm
  done
  sleep 2; kill $WATCH
  save
  ;;
trainthrash)
  # mlptrain online with eviction feedback (activations are evicted while Adam state stays pinned), plus plain
  # online at 110% and 140%
  MT="--driver-arg hpcs_mim_min_mb=512"
  for ps in 110 140; do
    TIMEOUT=600 python3 -u perkernel.py --apps mlptrain --psizes $ps $ON $MT --tag onlinemim3 --policies mmmmmm mmmmmm
  done
  save
  for ps in 100 110 125 140; do
    TIMEOUT=600 python3 -u perkernel.py --apps mlptrain --psizes $ps $ON $MT --driver-arg hpcs_mim_thrash=1000000 \
        --tag onlinemim3_thrash --policies mmmmmm mmmmmm mmmmmm
    save
  done
  ;;
trainlong)
  # mlptrain with 20 steps instead of 3, so the time online takes to settle is spread over a longer run:
  # default, the best static placement, online's final placement set statically, online, online with eviction feedback
  MT="--driver-arg hpcs_mim_min_mb=512"
  for ps in 125 140; do
    MLPTRAIN_STEPS=20 TIMEOUT=1200 python3 -u perkernel.py --apps mlptrain --psizes $ps --tag s20 --skip-baseline \
        --policies mmmmmm mhhhdd ddddmd mmmmmm mhhhdd ddddmd
    MLPTRAIN_STEPS=20 TIMEOUT=1200 python3 -u perkernel.py --apps mlptrain --psizes $ps $ON $MT --tag onlinemim3_s20 \
        --policies mmmmmm mmmmmm
    MLPTRAIN_STEPS=20 TIMEOUT=1200 python3 -u perkernel.py --apps mlptrain --psizes $ps $ON $MT \
        --driver-arg hpcs_mim_thrash=1000000 --tag onlinemim3_thrash_s20 --policies mmmmmm mmmmmm
    save
  done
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
