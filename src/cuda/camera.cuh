#pragma once

#include <cuda_runtime.h>

#define DEVICE __device__ __forceinline__
constexpr int kMaxNeighbors = 20;
constexpr unsigned char kRecovered = 1;
constexpr unsigned char kPlanar = 255;

// Each neighbor projects the reference ray as A * (u,v,1) + b * inverse_depth.
// A negative index terminates the contiguous list constructed by scene.py.
struct SourceView {
    float a[9], b[3], index;
};
// Float-only storage mirrors the packed NumPy camera row in scene.py.
struct Camera {
    float fx, fy, cx, cy, w, h, min_inverse_depth, max_inverse_depth, inverse_depth_step;
    float R[9], C[3];
    SourceView neighbors[kMaxNeighbors];
};
static_assert(sizeof(Camera) == (21 + kMaxNeighbors * 13) * 4);
using Texture = cudaTextureObject_t;
using UInt64 = unsigned long long;

DEVICE float3 rotate(const float* m, float x, float y, float z) {
    return make_float3(x * m[0] + y * m[1] + z * m[2], x * m[3] + y * m[4] + z * m[5],
                       x * m[6] + y * m[7] + z * m[8]);
}
DEVICE float3 rotate_transpose(const float* m, float3 a) {
    return make_float3(a.x * m[0] + a.y * m[3] + a.z * m[6], a.x * m[1] + a.y * m[4] + a.z * m[7],
                       a.x * m[2] + a.y * m[5] + a.z * m[8]);
}
DEVICE float3 project(const SourceView& p, float u, float v, float q) {
    float3 x = rotate(p.a, u, v, 1);
    return make_float3(x.x + p.b[0] * q, x.y + p.b[1] * q, x.z + p.b[2] * q);
}
DEVICE unsigned mix32(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
DEVICE float random_signed(unsigned& r) {
    r = 1664525 * r + 1013904223;
    return (r >> 8) * (1.f / 8388608.f) - 1.f;
}
DEVICE float sample(Texture t, float x, float y, int i) {
    return tex2DLayered<float>(t, x, y, i);
}
DEVICE float clamp_score(float x, float a, float b) {
    return fminf(b, fmaxf(a, x));
}

DEVICE float3 unproject(const Camera& c, float u, float v, float z) {
    float3 p = rotate_transpose(c.R, make_float3((u - c.cx) * z / c.fx, (v - c.cy) * z / c.fy, z));
    return make_float3(p.x + c.C[0], p.y + c.C[1], p.z + c.C[2]);
}
