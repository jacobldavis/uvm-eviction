#!/bin/bash
# the problem size picks the graph: 12 twitter7 (about 100% of GPU memory), 15 com-Friendster (about 125%)
logbase=pagerank${PERF_TAG:+_$PERF_TAG}
graphs=/uvm-eviction/benchmarks/default/graphs
case $1 in
12) graph=$graphs/twitter7.bin ;;
15) graph=$graphs/com-Friendster.bin ;;
*) echo "Unsupported problem size $1"; exit 1 ;;
esac
exe=./pagerank.exe
cmd="$exe $graph ${PR_ITERS:-20} ${@:2}"
out="$exe $1 0 ${@:2}"

../common/numa_exp.sh $logbase "$cmd" "$out"
