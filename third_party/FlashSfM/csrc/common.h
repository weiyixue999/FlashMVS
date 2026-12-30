#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CK(x)                                                                                                          \
  do {                                                                                                                 \
    cudaError_t e_ = (x);                                                                                              \
    if (e_ != cudaSuccess) {                                                                                           \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);                         \
      abort();                                                                                                         \
    }                                                                                                                  \
  } while (0)
#define API extern "C" __attribute__((visibility("default")))
#define HD __host__ __device__ __forceinline__
#define DEV __device__ __forceinline__
