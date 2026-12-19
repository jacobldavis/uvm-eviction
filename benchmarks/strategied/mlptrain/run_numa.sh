#!/bin/bash
logbase=mlptrain${PERF_TAG:+_$PERF_TAG}
exe=./mlptrain
cmd="$exe $1 ${@:2}"
out=$cmd

../common/numa_exp.sh $logbase "$cmd" "$out"
