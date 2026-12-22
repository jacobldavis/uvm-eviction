#!/bin/bash
# Online MIM v3 (driver pinning): run as root in the container, one phase at a time: ./onlinemim_v3.sh <phase>
# results go to <app>_<tag>_numa_pref.data; dmesg lines to /uvm-eviction/mim_dmesg/hpcs_mim_dmesg_v3_<phase>.txt
cd /uvm-eviction/benchmarks/scriptsv3
PHASE=${1:?usage: onlinemim_v3.sh smoke|main|nopin|capacity|confirm|latency|cpuh|gap|hmap|others|drmax|fdtd|pfquiet|cross|cgsearch|trainsmoke|trainsearch|trainverbose|trainlog|values|values2|fdtdsearch|split|split2|splitcmp|prcmp|prcross|helmx|ruledecay|rdconfirm|rdstable|final|window|verbose}
mkdir -p /uvm-eviction/mim_dmesg
OUT=/uvm-eviction/mim_dmesg/hpcs_mim_dmesg_v3_$PHASE.txt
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
trainlog)
  # fault log of mlptrain under default UVM (evictions logged), for online_sim.py; vanilla placement, 3 steps
  TIMEOUT=1800 python3 -u - <<'PY'
import config
from experiments import Experiment
Experiment('mlptrain', 'run', f'{config.BENCHDIR}/default/mlptrain', ['100', '125'], config.KERNEL_VERSION,
           config.KERNEL_VARIANT, config.KERNEL_ARGS).run(clear=True)
PY
  ;;
values)
  # static runs of the final labels the simulator gives under each knapsack value (tr, rate, refetch) that
  # have no measured time yet
  st() { TIMEOUT=$1 python3 -u perkernel.py --apps $2 --psizes $3 --tag values --skip-baseline --policies ${@:4}; }
  st 120 cg 100 ddddmdmdd mmhmmmmmd dmddddddd ddddmdmdd mmhmmmmmd dmddddddd
  st 120 cg 125 ddhdmdddd dddmmmmdd dmddmdddd ddhdmdddd dddmmmmdd dmddmdddd
  st 600 sgemm 100 dmd ddm
  st 600 sgemm 125 ddm
  st 600 MVT 125 h
  st 600 ATAX 125 hddd
  st 600 BICG 125 hdddd
  save
  st 1200 bfs-worst 100 dhd ddm hdd
  st 1200 bfs-worst 125 hdd dmm
  st 900 3MM 100 ddmdddd dddmddd
  st 900 3MM 125 ddmddmd dmdmddd
  save
  st 1200 tealeaf 100 ddddddddddddddddmddm ddddddddddddddddddmm mdddddddmddddddddddd
  st 1500 tealeaf 125 dmmmmddmddddddddmddd ddddddddddddddmmmmmm mdddddddmdddmdmmdddm mdmdddddmmdmddmddddd mdddddddmdddmdmmmmmm
  save
  st 3600 GRAMSCHM 100 dmh mdd
  st 4500 GRAMSCHM 125 ddm
  save
  ;;
values2)
  # static runs of the simulator's final labels under the rate_h and blocks_h knapsack values not yet timed
  st() { TIMEOUT=$1 python3 -u perkernel.py --apps $2 --psizes $3 --tag values --skip-baseline --policies ${@:4}; }
  st 120 cg 100 ddhdddddd ddhdddddd
  st 120 cg 125 ddhddddmd ddhddddmd
  st 600 sgemm 125 dhd
  st 120 mlptrain 100 dddmdd
  st 900 3MM 100 ddddddm
  st 900 3MM 125 dddddmm
  save
  st 1200 tealeaf 100 mdddddddmdddddddhhhh
  st 1500 tealeaf 125 dmmmmddmddddddddhhhh dddddddmdmmmdmddhhhh mdddddddmdddmdmmhhhh mdmdddddmmdmddmdhhhh
  save
  st 3600 GRAMSCHM 100 ddh
  save
  ;;
fdtdsearch)
  # every placement of FDTD-2D's 3 allocations at 100% and 125% (online runs 52-67 s, default 131-162 s)
  P=$(python3 -c "import itertools; print(' '.join(''.join(p) for p in itertools.product('mhd', repeat=3)))")
  for ps in 100 125; do
    TIMEOUT=300 python3 -u perkernel.py --apps FDTD-2D --psizes $ps --tag search --skip-baseline --policies $P
  done
  ;;
split)
  # static split ('p' in accpol.h): the last HPCS_SPLIT share of one allocation on h, the rest preferred on
  # the GPU and prefetched, against each app's best whole-allocation placement run in the same session
  for a in MVT ATAX BICG sgemm bfs-worst cg 2MM; do make -B -C ../strategied/$a > /dev/null; done
  sp() { HPCS_SPLIT=$1 TIMEOUT=$2 python3 -u perkernel.py --apps $3 --psizes 125 --tag split$1 --skip-baseline --policies ${@:4}; }
  ctl() { TIMEOUT=$1 python3 -u perkernel.py --apps $2 --psizes 125 --tag splitctl --skip-baseline --policies $3; }
  ctl 120 MVT h; ctl 120 ATAX hddd; ctl 120 BICG hdddd
  for f in 0.3 0.4 0.5; do sp $f 120 MVT p; sp $f 120 ATAX pddd; sp $f 120 BICG pdddd; done
  ctl 120 sgemm mdd
  for f in 0.6 0.7 0.8; do sp $f 120 sgemm pdd; done
  ctl 300 bfs-worst hdd
  for f in 0.5 0.6 0.7; do sp $f 300 bfs-worst pdd; done
  ctl 60 cg dmhdhdddd
  for f in 0.6 0.8; do sp $f 60 cg dmpdhdddd; done
  ctl 600 2MM mdddm
  for f in 0.5 0.7; do sp $f 600 2MM pdddm mdddp; done
  ;;
split2)
  # finer split shares, and MVT at smaller inputs to see whether the best share moves with input size
  sp() { HPCS_SPLIT=$1 TIMEOUT=$2 python3 -u perkernel.py --apps $3 --psizes $4 --tag split2_$1 --skip-baseline --policies ${@:5}; }
  ctl() { TIMEOUT=$1 python3 -u perkernel.py --apps $2 --psizes $3 --tag split2ctl --skip-baseline --policies $4; }
  ctl 120 MVT 125 h; ctl 120 ATAX 125 hddd; ctl 120 BICG 125 hdddd
  for f in 0.2 0.25 0.3; do sp $f 120 MVT 125 p; sp $f 120 ATAX 125 pddd; sp $f 120 BICG 125 pdddd; done
  ctl 120 MVT 100 h; ctl 120 MVT 110 h
  for f in 0.05 0.1 0.15 0.2; do sp $f 120 MVT 100 p; done
  for f in 0.1 0.15 0.2 0.25; do sp $f 120 MVT 110 p; done
  ctl 300 bfs-worst 125 hdd
  for f in 0.3 0.4; do sp $f 300 bfs-worst 125 pdd; done
  ctl 60 cg 125 dmhdhdddd
  sp 0.9 60 cg 125 dmpdhdddd
  ;;
splitcmp)
  # best static placements (whole and split) against online slices with slice-only prefetch; wall times
  # in the .data files count setup, so static data moves (cudaMemcpy, prefetch) are paid for too
  st() { TIMEOUT=$1 python3 -u perkernel.py --apps $2 --psizes $3 --tag cmpstatic --skip-baseline --policies ${@:4}; }
  sp() { HPCS_SPLIT=$1 TIMEOUT=$2 python3 -u perkernel.py --apps $3 --psizes $4 --tag cmpsplit$1 --skip-baseline --policies ${@:5}; }
  st 120 MVT 100 h h; sp 0.05 120 MVT 100 p p; sp 0.1 120 MVT 100 p p
  st 120 MVT 110 h h; sp 0.15 120 MVT 110 p p
  st 120 MVT 125 h h; sp 0.25 120 MVT 125 p p
  st 120 ATAX 125 hddd hddd; sp 0.25 120 ATAX 125 pddd pddd
  st 120 BICG 125 hdddd hdddd; sp 0.25 120 BICG 125 pdddd pdddd
  st 300 bfs-worst 125 hdd hdd; sp 0.5 300 bfs-worst 125 pdd pdd
  st 60 cg 125 dmhdhdddd dmhdhdddd; sp 0.8 60 cg 125 dmpdhdddd dmpdhdddd
  st 120 sgemm 125 mdd mdd
  st 300 FDTD-2D 125 hdd hdd
  st 120 mlptrain 125 mhhhdd mhhhdd
  save
  for v in 0 1 1q; do
    V="--driver-arg hpcs_mim_split=${v:0:1}"
    [ $v = 1q ] && V="$V --driver-arg hpcs_mim_prefetch=2"
    T="--tag onlinemim3_cmp$v"
    for ps in 100 110 125; do TIMEOUT=120 python3 -u perkernel.py --apps MVT --psizes $ps $ON $V $T --policies m m; done
    TIMEOUT=120 python3 -u perkernel.py --apps ATAX --psizes 125 $ON $V $T --policies mddd mddd
    TIMEOUT=120 python3 -u perkernel.py --apps BICG --psizes 125 $ON $V $T --policies mdddd mdddd
    TIMEOUT=300 python3 -u perkernel.py --apps bfs-worst --psizes 125 $ON $V $T --policies mmm mmm
    TIMEOUT=60 python3 -u perkernel.py --apps cg --psizes 125 $ON $V $T --policies $CG $CG
    TIMEOUT=300 python3 -u perkernel.py --apps sgemm --psizes 125 $ON $V $T --policies mmm mmm
    TIMEOUT=300 python3 -u perkernel.py --apps FDTD-2D --psizes 125 $ON $V $T --policies mmm mmm
    TIMEOUT=120 python3 -u perkernel.py --apps mlptrain --psizes 125 $ON $V $T --driver-arg hpcs_mim_min_mb=512 --policies mmmmmm mmmmmm
    save
  done
  ;;
prcross)
  # PageRank: each graph's best static split on the other graph (twitter7's best, ddddd, can't run on Friendster)
  make -C ../strategied/pagerank > /dev/null
  for f in 0.45 0.5; do HPCS_SPLIT=$f TIMEOUT=900 python3 -u perkernel.py --apps pagerank --psizes 100 --tag prsplit$f --skip-baseline --policies pdddd pdddd; done
  HPCS_SPLIT=0.2 TIMEOUT=900 python3 -u perkernel.py --apps pagerank --psizes 125 --tag prsplit0.2 --skip-baseline --policies pdddd
  save
  ;;
helmx)
  # offline HELM labels (kernel_labels.py --dp-knapsack on the 100% and 125% traces) run at other input sizes,
  # against online with the current defaults (split, slice-only prefetch)
  H100=ddddhdddd; H125=dmddhdddd
  for ps in 90 100 110 125 140; do
    TIMEOUT=300 python3 -u perkernel.py --apps cg --psizes $ps --tag helmx --skip-baseline --policies $H100 $H125
  done
  for ps in 90 110 140; do TIMEOUT=300 python3 -u perkernel.py --apps cg --psizes $ps $ON --tag onlinemim3_def --policies $CG; done
  for ps in 100 110 125; do
    TIMEOUT=300 python3 -u perkernel.py --apps BICG --psizes $ps --tag helmx --skip-baseline --policies mdddd hdddd
    TIMEOUT=300 python3 -u perkernel.py --apps BICG --psizes $ps $ON --tag onlinemim3_def --policies mdddd
  done
  save
  ;;
ruledecay)
  # defaults (split, slice-only prefetch) with the rule averages weighted toward recent windows
  for r in 10000 50000; do
    V="--driver-arg hpcs_mim_rule_decay=$r"
    T="--tag onlinemim3_rdec$r"
    TIMEOUT=300 python3 -u perkernel.py --apps BICG --psizes 100 110 125 $ON $V $T --policies mdddd
    TIMEOUT=120 python3 -u perkernel.py --apps MVT --psizes 125 $ON $V $T --policies m
    TIMEOUT=120 python3 -u perkernel.py --apps ATAX --psizes 125 $ON $V $T --policies mddd
    TIMEOUT=300 python3 -u perkernel.py --apps FDTD-2D --psizes 100 125 $ON $V $T --policies mmm
    TIMEOUT=300 python3 -u perkernel.py --apps sgemm --psizes 100 125 $ON $V $T --policies mmm
    TIMEOUT=60 python3 -u perkernel.py --apps cg --psizes 100 125 $ON $V $T --policies $CG $CG
    TIMEOUT=300 python3 -u perkernel.py --apps bfs-worst --psizes 125 $ON $V $T --policies mmm
    TIMEOUT=120 python3 -u perkernel.py --apps mlptrain --psizes 125 $ON $V $T --driver-arg hpcs_mim_min_mb=512 --policies mmmmmm
    TIMEOUT=900 python3 -u perkernel.py --apps pagerank --psizes 125 $ON $V $T --policies mmmmm
    save
  done
  ;;
rdconfirm)
  # defaults now include rule decay 5%: repeats where earlier results were bimodal or untested
  T="--tag onlinemim3_rdc"
  TIMEOUT=60 python3 -u perkernel.py --apps cg --psizes 110 125 $ON $T --policies $CG $CG $CG $CG
  TIMEOUT=300 python3 -u perkernel.py --apps BICG --psizes 125 $ON $T --policies mdddd mdddd
  TIMEOUT=900 python3 -u perkernel.py --apps pagerank --psizes 100 $ON $T --policies mmmmm mmmmm
  TIMEOUT=300 python3 -u perkernel.py --apps bfs-worst --psizes 100 $ON $T --policies mmm
  TIMEOUT=1500 python3 -u perkernel.py --apps tealeaf --psizes 125 $ON $T --driver-arg hpcs_mim_min_mb=512 --policies $TL
  save
  ;;
rdstable)
  # rule decay (default 5%) with a label kept for several windows before it is applied
  for st in 3 10; do
    V="--driver-arg hpcs_mim_stable=$st"
    T="--tag onlinemim3_rdst$st"
    TIMEOUT=60 python3 -u perkernel.py --apps cg --psizes 125 $ON $V $T --policies $CG $CG $CG $CG $CG $CG
    TIMEOUT=300 python3 -u perkernel.py --apps BICG --psizes 110 125 $ON $V $T --policies mdddd
    TIMEOUT=120 python3 -u perkernel.py --apps MVT --psizes 125 $ON $V $T --policies m
    TIMEOUT=300 python3 -u perkernel.py --apps bfs-worst --psizes 125 $ON $V $T --policies mmm
    TIMEOUT=300 python3 -u perkernel.py --apps sgemm --psizes 125 $ON $V $T --policies mmm
    save
  done
  ;;
final)
  # online with the final defaults (split, prefetch 3, rule decay 5%, stable 3), no extra args
  T="--tag onlinemim3_fin3"
  TIMEOUT=120 python3 -u perkernel.py --apps MVT --psizes 100 110 125 $ON $T --policies m m
  TIMEOUT=120 python3 -u perkernel.py --apps ATAX --psizes 100 125 $ON $T --policies mddd mddd
  TIMEOUT=300 python3 -u perkernel.py --apps BICG --psizes 100 110 125 $ON $T --policies mdddd mdddd
  TIMEOUT=300 python3 -u perkernel.py --apps bfs-worst --psizes 100 125 $ON $T --policies mmm mmm
  TIMEOUT=60 python3 -u perkernel.py --apps cg --psizes 90 100 110 125 140 $ON $T --policies $CG $CG
  TIMEOUT=300 python3 -u perkernel.py --apps sgemm --psizes 100 125 $ON $T --policies mmm mmm
  TIMEOUT=300 python3 -u perkernel.py --apps FDTD-2D --psizes 100 125 $ON $T --policies mmm mmm
  TIMEOUT=120 python3 -u perkernel.py --apps mlptrain --psizes 100 125 $ON $T --driver-arg hpcs_mim_min_mb=512 --policies mmmmmm mmmmmm
  TIMEOUT=900 python3 -u perkernel.py --apps pagerank --psizes 100 125 $ON $T --policies mmmmm mmmmm
  TIMEOUT=1200 python3 -u perkernel.py --apps 2MM --psizes 125 $ON $T --policies mmmmm
  TIMEOUT=1200 python3 -u perkernel.py --apps 3MM --psizes 125 $ON $T --policies mmmmmmm
  TIMEOUT=1500 python3 -u perkernel.py --apps tealeaf --psizes 125 $ON $T --driver-arg hpcs_mim_min_mb=512 --policies $TL
  TIMEOUT=2400 python3 -u perkernel.py --apps GRAMSCHM --psizes 100 125 $ON $T --policies mmm
  save
  ;;
prcmp)
  # PageRank, 20 iterations, Total Runtime counts placement: best static (whole and split) per graph,
  # then online without and with slices (slice-only prefetch)
  make -C ../strategied/pagerank > /dev/null
  st() { TIMEOUT=900 python3 -u perkernel.py --apps pagerank --psizes $1 --tag prstatic --skip-baseline --policies ${@:2}; }
  sp() { HPCS_SPLIT=$1 TIMEOUT=900 python3 -u perkernel.py --apps pagerank --psizes $2 --tag prsplit$1 --skip-baseline --policies ${@:3}; }
  st 100 ddddd ddddd hdddd
  sp 0.2 100 pdddd pdddd
  st 125 hdddd hdddd dhddd
  for f in 0.4 0.45 0.5 0.55 0.6; do sp $f 125 pdddd dpddd; done
  for ps in 100 125; do
    for v in 0 1q; do
      V="--driver-arg hpcs_mim_split=${v:0:1}"
      [ $v = 1q ] && V="$V --driver-arg hpcs_mim_prefetch=2"
      TIMEOUT=900 python3 -u perkernel.py --apps pagerank --psizes $ps $ON $V --tag onlinemim3_pr$v --policies mmmmm mmmmm mmmmm
    done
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
