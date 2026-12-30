#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
"${NVCC:-nvcc}" -O3 -std=c++17 --use_fast_math -lineinfo -Xcompiler=-fPIC,-Wall \
  -arch="${CUDA_ARCH:-sm_89}" --shared src/mvs.cu -o libmvs.so
