#!/bin/bash
# Online MIM tests: held-out apps, repeats and hpgmg. Run as root in the container: ./onlinetests_v3.sh <phase>
# online uses the driver defaults; static runs use the vanilla driver
cd /uvm-eviction/benchmarks/scriptsv3
PHASE=${1:?usage: onlinetests_v3.sh heldsearch|heldcmp|heldwhole|helduvm|hpgmg|repeats|repeatslong|minmb|suite|acbase}
ROUNDS=${ROUNDS:-5}
mkdir -p /uvm-eviction/mim_dmesg
OUT=/uvm-eviction/mim_dmesg/hpcs_mim_dmesg_onlinetests_$PHASE.txt
CG=mmmmmmmmm

save() { dmesg -T | grep -E "hpcs_mim|Xid|NV_ERR|uvm" >> $OUT; dmesg -C; }
# timeout app size policy...
st() { TIMEOUT=$1 python3 -u perkernel.py --apps $2 --psizes $3 --tag $T --skip-baseline --policies ${@:4}; }
# split timeout app size policy...
sp() { HPCS_SPLIT=$1 TIMEOUT=$2 python3 -u perkernel.py --apps $3 --psizes $4 --tag ${TS:-$T}$1 --skip-baseline --policies ${@:5}; }
# timeout app size policy [driver args]
on() { TIMEOUT=$1 python3 -u perkernel.py --apps $2 --psizes $3 --driver faults-new --driver-arg hpcs_online_mim=1 ${@:5} \
         --tag $TO --skip-baseline --policies $4; save; }
dmesg -C
date >> $OUT

case $PHASE in
heldsearch)
  # every whole placement of the large allocations, then splits, one run each
  T=heldstatic TS=heldsplit
  for ps in 100 125; do
    for app in 2DCONV 3DCONV nw; do
      st 300 $app $ps hh hd dh dd hm mh dm md
      for f in 0.1 0.25 0.5; do sp $f 300 $app $ps pp pd dp hp ph; done
    done
    # the vectors are small: always on the GPU
    st 300 GESUMMV $ps hhddd hdddd dhddd ddddd hmddd mhddd dmddd mdddd
    for f in 0.1 0.25 0.5; do sp $f 300 GESUMMV $ps ppddd pdddd dpddd hpddd phddd; done
  done
  ;;
heldcmp)
  # the fastest static placements again, next to online, alternated
  T=heldcmpstatic TS=heldcmpsplit TO=heldonline
  for i in $(seq $ROUNDS); do
    for ps in 100 125; do
      for x in 2DCONV:mm 3DCONV:mm nw:mm GESUMMV:mmmmm; do
        app=${x%:*}
        mapfile -t best < <(python3 heldout_pick.py $app $((ps * 12 / 100)))
        for b in "${best[@]}"; do
          read -r f p <<< "$b"
          if [ $f = 0 ]; then st 600 $app $ps $p; else sp $f 600 $app $ps $p; fi
        done
        on 600 $app $ps ${x#*:}
      done
    done
  done
  ;;
heldwhole)
  # the best whole placements again (the search timed them once)
  T=heldcmpstatic
  for i in $(seq $ROUNDS); do
    st 300 2DCONV 100 hd dm; st 300 2DCONV 125 hd dh
    st 300 3DCONV 100 dh;    st 300 3DCONV 125 dh
    st 300 nw 100 hd mh;     st 300 nw 125 hd
    st 300 GESUMMV 100 dhddd; st 300 GESUMMV 125 hmddd
  done
  ;;
hpgmg)
  # iterative multigrid at about 133% (16 GB), default UVM against online, alternated; only 'm' works
  # (the CPU fills the vectors after they are allocated). Solve time and wall time go to the results file
  RES=/uvm-eviction/benchmarks/default/hpgmg_results.txt
  D=/uvm-eviction/drivers/x86_64-555.42.02
  P=$(printf 'm%.0s' $(seq 64))
  cd /uvm-eviction/benchmarks/strategied/hpgmg2
  export CUDA_MANAGED_FORCE_DEVICE_ALLOC=1 OMP_NUM_THREADS=4
  for i in $(seq $ROUNDS); do
    for v in vanilla online; do
      rmmod nvidia-uvm
      if [ $v = vanilla ]; then insmod $D/vanilla/kernel/nvidia-uvm.ko; else insmod $D/faults-new/kernel/nvidia-uvm.ko hpcs_online_mim=1; fi
      s=$(date +%s.%N)
      timeout 600 ./build/bin/hpgmg-fv 8 8 -p $P > /tmp/hpgmg.log 2>&1
      echo "$v $i rc=$? wall $(awk "BEGIN {print $(date +%s.%N) - $s}") $(grep -oE 'time=[0-9.]+' /tmp/hpgmg.log | head -1)" >> $RES
      save
    done
  done
  ;;
suite)
  # online once over the suite and held-out apps at 125% with $EXTRA driver args and tag ${TO:-suite}; with
  # hpcs_mim_verbose=1 the kernel log is streamed to $OUT so no window line is lost
  TO=${TO:-suite}
  ev() { dmesg -C; dmesg -w >> $OUT & local w=$!
         TIMEOUT=$1 python3 -u perkernel.py --apps $2 --psizes $3 --driver faults-new --driver-arg hpcs_online_mim=1 \
           $EXTRA ${@:5} --tag $TO --skip-baseline --policies $4
         kill $w; dmesg -C; }
  for i in $(seq ${ROUNDS_EV:-1}); do
    ev 120 MVT 125 m; ev 120 ATAX 125 mddd; ev 120 BICG 125 mdddd; ev 300 bfs-worst 125 mmm
    for s in 90 100 110 125 140; do ev 60 cg $s $CG; done
    ev 120 sgemm 100 mmm; ev 120 sgemm 125 mmm; ev 300 FDTD-2D 100 mmm; ev 300 FDTD-2D 125 mmm
    ev 120 mlptrain 125 mmmmmm --driver-arg hpcs_mim_min_mb=512
    ev 300 pagerank 100 mmmmm; ev 300 pagerank 125 mmmmm
    for x in 2DCONV:mm 3DCONV:mm nw:mm GESUMMV:mmmmm; do ev 600 ${x%:*} 125 ${x#*:}; done
    ev 1200 2MM 125 mmmmm; ev 1200 3MM 125 mmmmmmm
    ev 1500 tealeaf 125 mmmmmmmmmmmmmmmmmmmm --driver-arg hpcs_mim_min_mb=512
  done
  ;;
acbase)
  # NVIDIA's access-counter migration (stock driver, mimc on, as in ARIADNE's AC baseline) with every
  # allocation 'm' and with every allocation 'h' (remote mapped, so counters can pull hot pages in)
  AC="--driver-arg uvm_perf_access_counter_mimc_migration_enable=1"
  acr() { TIMEOUT=$1 python3 -u perkernel.py --apps $2 --psizes $3 $AC --tag $4 --skip-baseline --policies $5; save; }
  for i in $(seq ${ROUNDS_AC:-3}); do
    for x in MVT:1 ATAX:4 BICG:5 bfs-worst:3 sgemm:3 FDTD-2D:3 cg:9 mlptrain:6 pagerank:5 2DCONV:2 3DCONV:2 nw:2 GESUMMV:5; do
      a=${x%:*}; n=${x#*:}; t=300; case $a in bfs-worst|FDTD-2D|pagerank) t=600 ;; cg|mlptrain) t=120 ;; esac
      for ps in 100 125; do
        acr $t $a $ps acm $(printf 'm%.0s' $(seq $n))
        acr $t $a $ps ach $(printf 'h%.0s' $(seq $n))
      done
    done
  done
  ;;
helduvm)
  # default UVM, once; may hit the timeout
  T=heldcmpstatic
  for ps in 100 125; do
    for x in 2DCONV:mm 3DCONV:mm nw:mm GESUMMV:mmmmm; do st 1200 ${x%:*} $ps ${x#*:}; done
  done
  ;;
repeats)
  # online next to the best static placements (whole, split) and offline HELM's, alternated
  T=repstatic TS=repsplit TO=reponline
  for i in $(seq $ROUNDS); do
    st 120 MVT 125 h;            sp 0.25 120 MVT 125 p;            on 120 MVT 125 m
    st 120 ATAX 125 hddd;        sp 0.25 120 ATAX 125 pddd;        on 120 ATAX 125 mddd
    st 120 BICG 125 hdddd;       sp 0.25 120 BICG 125 pdddd;       on 120 BICG 125 mdddd
    st 300 bfs-worst 125 hdd;    sp 0.5 300 bfs-worst 125 pdd;     on 300 bfs-worst 125 mmm
    st 60 cg 90 ddddhdddd $CG;   on 60 cg 90 $CG
    st 60 cg 100 ddddhdddd $CG;  on 60 cg 100 $CG
    st 60 cg 110 hdddmdddd;      on 60 cg 110 $CG
    st 120 cg 125 dmhdhdddd dmddhdddd $CG; sp 0.8 60 cg 125 dmpdhdddd; on 60 cg 125 $CG
    st 60 cg 140 dmhdhdddd;      on 60 cg 140 $CG
    st 120 sgemm 100 mdd mmm;    on 120 sgemm 100 mmm
    st 120 sgemm 125 mdd mmm;    on 120 sgemm 125 mmm
    st 300 FDTD-2D 125 hdd ddm;  on 300 FDTD-2D 125 mmm
    st 120 mlptrain 125 mhhhdd mmmmmm; on 120 mlptrain 125 mmmmmm --driver-arg hpcs_mim_min_mb=512
    st 300 pagerank 100 ddddd mmmmm;   on 300 pagerank 100 mmmmm
    st 300 pagerank 125 hdddd mmmmm;   sp 0.45 300 pagerank 125 pdddd; on 300 pagerank 125 mmmmm
  done
  ;;
minmb)
  # mlptrain and tealeaf with the driver's own hpcs_mim_min_mb (1024) instead of 512
  TO=minmb1024
  for i in 1 2 3; do on 120 mlptrain 125 mmmmmm; done
  on 1500 tealeaf 125 mmmmmmmmmmmmmmmmmmmm
  ;;
repeatslong)
  T=repstatic TO=reponline
  # offline HELM's labels for 3MM, not timed before
  st 1200 3MM 125 dhddddm
  for i in 1 2 3; do
    st 1500 tealeaf 125 dddddhddddddddhhhhhh; on 1500 tealeaf 125 mmmmmmmmmmmmmmmmmmmm --driver-arg hpcs_mim_min_mb=512
    st 1200 2MM 125 mdddm;    on 1200 2MM 125 mmmmm
    st 1200 3MM 125 mmmmmmm;  on 1200 3MM 125 mmmmmmm
  done
  ;;
*) echo "unknown phase $PHASE"; exit 1 ;;
esac
save
