#pragma once

#include "camera.cuh"

// Build one grayscale pyramid for all cameras in a batch.
__global__ void grayscale(const uchar3* bgr, unsigned char* out, int pixels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pixels) {
        uchar3 v = bgr[i];
        out[i] = (29 * v.x + 150 * v.y + 77 * v.z + 128) >> 8;
    }
}

__global__ void downsample(const unsigned char* a, unsigned char* b, int w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int j = 4 * (i / w) * w + 2 * (i % w);
        b[i] = (a[j] + a[j + 1] + a[j + 2 * w] + a[j + 2 * w + 1] + 2) / 4;
    }
}
