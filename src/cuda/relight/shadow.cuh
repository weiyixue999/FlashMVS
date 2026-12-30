#pragma once
// First-order diffuse light transfer for a static scene. Visibility is sampled
// from full-scene directional shadow maps. All vertices reuse each map.
#include "../runtime.cuh"
#include "vectors.cuh"
namespace sky {
struct Light {
    V3 dir, u, v;
};
struct Map {
    int size;
    float zoom;
    V3 origin;
    int* depth;
    DEVICE V3 project(V3 p, Light L) const {
        p = p - origin;
        return vec(dot(p, L.u) * zoom + size * .5f, dot(p, L.v) * zoom + size * .5f,
                   dot(p, L.dir) * zoom);
    }
};
__global__ void cast(Map m, const Light* basis, const V3* p, const int3* f, int n) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) {
        return;
    }
    Light L = *basis;
    int3 face = f[k];
    V3 a = m.project(p[face.x], L), b = m.project(p[face.y], L), c = m.project(p[face.z], L);
    int x0 = max(0, __float2int_rd(fminf(a.x, fminf(b.x, c.x)))),
        x1 = min(m.size - 1, __float2int_rd(fmaxf(a.x, fmaxf(b.x, c.x))));
    int y0 = max(0, __float2int_rd(fminf(a.y, fminf(b.y, c.y)))),
        y1 = min(m.size - 1, __float2int_rd(fmaxf(a.y, fmaxf(b.y, c.y))));
    b -= a;
    c -= a;
    float det = b.x * c.y - b.y * c.x;
    if (fabsf(det) < 1.e-9f || x0 > x1 || y0 > y1) {
        return;
    }
    float inv = 1.f / det;
    for (int y = y0; y <= y1; y++) {
        for (int x = x0; x <= x1; x++) {
            float u = x + .5f - a.x, v = y + .5f - a.y;
            float t = (u * c.y - v * c.x) * inv, w = (v * b.x - u * b.y) * inv;
            if (t >= 0 && w >= 0 && t + w <= 1) {
                int val = __float2int_rn(4096.f * (a.z + t * b.z + w * c.z));
                atomicMax(&m.depth[y * m.size + x], val);
            }
        }
    }
}
} // namespace sky
