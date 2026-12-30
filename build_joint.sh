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
build reduce &
g=$!
build sky &
f=$!
build bake &
e=$!
wait "$a"
wait "$b"
wait "$c"
wait "$d"
wait "$e"
wait "$f"
wait "$g"
g++ -O3 -std=c++17 -shared -fPIC src/inspect.cpp -o libinspect.so
g++ -O3 -std=c++17 -shared -fPIC src/unwrap.cpp -o libunwrap.so
"${NVCC:-nvcc}" -O3 -std=c++17 --use_fast_math -Xcompiler=-fPIC,-Wall \
   -arch="${CUDA_ARCH:-sm_89}" --shared src/compress.cu -lnvjpeg -o libcompress.so
