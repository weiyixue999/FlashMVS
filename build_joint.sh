#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
build() {
  "${NVCC:-nvcc}" -O3 -std=c++17 --use_fast_math -lineinfo -Xcompiler=-fPIC,-Wall \
    -arch="${CUDA_ARCH:-sm_89}" --shared "src/$1.cu" -o "lib$1.so"
}
build joint &
a=$!
build seed &
b=$!
build splat &
c=$!
build pack &
d=$!
wait "$a"
wait "$b"
wait "$c"
wait "$d"
g++ -O3 -std=c++17 -shared -fPIC src/inspect.cpp -o libinspect.so
