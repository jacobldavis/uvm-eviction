#!/bin/bash
logbase=nw${PERF_TAG:+_$PERF_TAG}
exe=./needle
cmd="$exe $1 ${@:2}"
out="$exe $1 ${@:2}"

../common/numa_exp.sh $logbase "$cmd" "$out"
