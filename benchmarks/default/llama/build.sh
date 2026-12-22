#!/bin/bash
# build llama.cpp (tag b13527) with CUDA for the TITAN V (sm_70); needs cmake >= 3.18 and CUDA 12
# hpcs_split.patch adds HPCS_SPLIT (static split of managed buffers) and prints each large managed buffer
cd /uvm-eviction/benchmarks/default/llama
if [ ! -d llama.cpp ]; then
  git clone --depth 1 --branch b13527 https://github.com/ggml-org/llama.cpp
  git -C llama.cpp apply ../hpcs_split.patch
fi
cmake -S llama.cpp -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j16 --target llama-bench
