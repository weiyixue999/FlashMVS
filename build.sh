#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
compiler="${NVCC:-nvcc}"
arch="${CUDA_ARCH:-native}"
if [[ "$arch" == native ]] && ! nvidia-smi -L >/dev/null 2>&1; then
  arch=sm_89
fi
echo "Building CUDA kernels ($arch)"
"$compiler" -O3 -std=c++17 --use_fast_math -lineinfo -Xcompiler=-fPIC,-Wall \
  -arch="$arch" --shared src/cuda/mvs.cu src/cuda/colmap.cpp -o "build/libflashmvs.$$.so"
mv "build/libflashmvs.$$.so" build/libflashmvs.so
