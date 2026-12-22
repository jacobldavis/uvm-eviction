#!/bin/bash
# Online MIM v2 (knapsack gate, 64 allocations): reruns at 100% and 125%, run as root in the container
# results go to <app>_onlinemim2_numa_pref.data; decision lines to /uvm-eviction/mim_dmesg/hpcs_mim_dmesg_v2.txt
cd /uvm-eviction/benchmarks/scriptsv3
OUT=/uvm-eviction/mim_dmesg/hpcs_mim_dmesg_v2.txt
ON="--driver faults-new --driver-arg hpcs_online_mim=1 --tag onlinemim2 --skip-baseline"

dmesg -C
date > $OUT

# matrix-vector apps: should be unchanged (12 GB matrix is too big to pin); cut at 10 min in case of a regression
TIMEOUT=600 python3 -u perkernel.py --apps MVT  --psizes 100 $ON --policies m m m
TIMEOUT=600 python3 -u perkernel.py --apps ATAX --psizes 100 $ON --policies mddd mddd mddd
TIMEOUT=600 python3 -u perkernel.py --apps BICG --psizes 100 $ON --policies mdddd mdddd mdddd
dmesg -T | grep hpcs_mim >> $OUT; dmesg -C

for ps in 100 125; do
  TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes $ps $ON --policies mmmmmmmmm mmmmmmmmm mmmmmmmmm
  dmesg -T | grep hpcs_mim >> $OUT; dmesg -C
  TIMEOUT=12000 python3 -u perkernel.py --apps tealeaf --psizes $ps $ON --driver-arg hpcs_mim_min_mb=512 \
      --policies mmmmmmmmmmmmmmmmmmmm mmmmmmmmmmmmmmmmmmmm
  dmesg -T | grep hpcs_mim >> $OUT; dmesg -C
done

# stability check: cg 100% with two agreeing windows required
TIMEOUT=12000 python3 -u perkernel.py --apps cg --psizes 100 --driver faults-new --driver-arg hpcs_online_mim=1 \
    --driver-arg hpcs_mim_stable=2 --tag onlinemim2_stable2 --skip-baseline --policies mmmmmmmmm mmmmmmmmm
dmesg -T | grep hpcs_mim >> $OUT

date >> $OUT
echo "done; decision lines in $OUT"
