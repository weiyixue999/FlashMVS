#pragma once

#include "camera.cuh"

// Multi-scale, plane-based PatchMatch. Hypotheses centers are (x+.5,y+.5).
// Plane = inverse depth + its two full-resolution pixel derivatives + similarity.
// Source warps use K_s (R_s R_r^T K_r^-1 p + t_sr q) in full-res coordinates.

// Thirteen taps on a 5x5 footprint. Samples are projected on the candidate
// plane (no fronto-parallel or fixed pixel-disparity assumption).
constexpr int kPatchSamples = 13;
DEVICE int offset_x(int k) {
    return (k < 9) ? k % 3 - 1 : (k == 9 ? -2 : (k == 10 ? 2 : 0));
}
DEVICE int offset_y(int k) {
    return (k < 9) ? k / 3 - 1 : (k == 11 ? -2 : (k == 12 ? 2 : 0));
}
struct ReferencePatch {
    float val[kPatchSamples], var;
    DEVICE void load(Texture t, float x, float y, int n) {
        float m = 0;
#pragma unroll
        for (int k = 0; k < kPatchSamples; ++k) {
            val[k] = sample(t, x + offset_x(k), y + offset_y(k), n);
            m += val[k];
        }
        m *= 1.f / kPatchSamples;
        var = 0;
#pragma unroll
        for (int k = 0; k < kPatchSamples; ++k) {
            val[k] -= m;
            var += val[k] * val[k];
        }
    }
    DEVICE float score(Texture t, const Camera* cams, const Camera& c, float u, float v, float s,
                       float4 p, int views) const {
        float best = -1, second = -1;
        for (int j = 0; j < views; j++) {
            auto& L = c.neighbors[j];
            int id = int(L.index);
            if (id < 0) {
                break;
            }
            float3 b = project(L, u, v, p.x);
            if (b.z <= 0.01f || b.x < 2 * s * b.z || b.x > (cams[id].w - 2 * s) * b.z ||
                b.y < 2 * s * b.z || b.y > (cams[id].h - 2 * s) * b.z) {
                continue;
            }
            // Apply the plane-induced homography, factoring out the pyramid scale.
            float x = b.x / s, y = b.y / s, z = b.z;
            float dx = L.a[0] + p.y * L.b[0], dy = L.a[1] + p.z * L.b[0];
            float ex = L.a[3] + p.y * L.b[1], ey = L.a[4] + p.z * L.b[1];
            float zx = s * (L.a[6] + p.y * L.b[2]), zy = s * (L.a[7] + p.z * L.b[2]);
            float sum = 0, sq = 0, cross = 0;
#pragma unroll
            for (int k = 0; k < kPatchSamples; k++) {
                float f = 1.f / (z + offset_x(k) * zx + offset_y(k) * zy);
                float g = sample(t, (x + offset_x(k) * dx + offset_y(k) * dy) * f,
                                 (y + offset_x(k) * ex + offset_y(k) * ey) * f, id);
                sum += g;
                sq += g * g;
                cross += g * val[k];
            }
            float a = cross * rsqrtf(var * fmaxf(sq - sum * sum * (1.f / kPatchSamples), 0.00015f));
            second = fmaxf(second, fminf(a, best));
            best = fmaxf(a, best);
        }
        return fminf(1.f, 0.5f * (best + second));
    }
};

struct Hypotheses {
    Texture t;
    const Camera* cams;
    const Camera& c;
    float u, v, s;
    int views;
    const ReferencePatch& patch;
    DEVICE void test(float4& best, float4 p) const {
        if (p.x < c.min_inverse_depth || p.x > c.max_inverse_depth) {
            return;
        }
        p.w = patch.score(t, cams, c, u, v, s, p, views);
        if (p.w > best.w) {
            best = p;
        }
    }
    DEVICE void copy(float4& best, const float4* old, int w, int h, int x, int y,
                     float step) const {
        if ((unsigned)x >= (unsigned)w || (unsigned)y >= (unsigned)h) {
            return;
        }
        float4 p = old[y * w + x];
        p.x += p.y * (u - (x + .5f) * step) + p.z * (v - (y + .5f) * step);
        test(best, p);
    }
};

__global__ void patch_match(Texture texture, const Camera* cams, const float* seeds,
                            const float4* in, float4* out, int w, int h, int scale, int iter,
                            int span, int views) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y,
        i = blockIdx.z;
    if (x >= w || y >= h) {
        return;
    }
    int id = (i * h + y) * w + x;
    const Camera& c = cams[i];
    float u = (x + .5f) * scale, v = (y + .5f) * scale;
    if (u >= c.w || v >= c.h) {
        out[id] = make_float4(0, 0, 0, -2);
        return;
    }
    ReferencePatch patch;
    patch.load(texture, x + .5f, y + .5f, i);
    Hypotheses px{texture, cams, c, u, v, float(scale), views, patch};
    unsigned r = mix32(unsigned(id) + iter * 0xacf1451u + scale * 17);
    float4 best = make_float4(0, 0, 0, -2);
    if (iter == 0) {
        if (scale == 4) {
            // Nearest sparse depth in the coarsest grid, plus broader proposals.
            float q = seeds[id];
            px.test(best, make_float4(q, 0, 0, -2));
            for (int a = 0; a < 7; a++) {
                float q1 = a < 4
                               ? q * (1.f + 0.14f * random_signed(r))
                               : c.min_inverse_depth + (c.max_inverse_depth - c.min_inverse_depth) *
                                                           (.5f + .5f * random_signed(r));
                float dx = random_signed(r), dy = random_signed(r);
                px.test(best, make_float4(q1, dx * q1 / c.fx, dy * q1 / c.fy, -2));
            }
        } else {
            int a = x / 2, b = y / 2, dx = 2 * (x & 1) - 1, dy = 2 * (y & 1) - 1;
            const float4* prev = in + i * (w / 2) * (h / 2);
            px.copy(best, prev, w / 2, h / 2, a, b, 2 * scale);
            px.copy(best, prev, w / 2, h / 2, a + dx, b, 2 * scale);
            px.copy(best, prev, w / 2, h / 2, a, b + dy, 2 * scale);
            px.copy(best, prev, w / 2, h / 2, a + dx, b + dy, 2 * scale);
        }
    } else {
        best = in[id];
        const float4* prev = in + i * w * h;
        px.copy(best, prev, w, h, x + span, y, scale);
        px.copy(best, prev, w, h, x - span, y, scale);
        px.copy(best, prev, w, h, x, y + span, scale);
        px.copy(best, prev, w, h, x, y - span, scale);
    }
    if (best.x == 0) {
        best = make_float4((c.min_inverse_depth + c.max_inverse_depth) * .5f, 0, 0, -2);
    }
    float4 base = best;
    float step = c.inverse_depth_step * scale * (iter == 0 ? .8f : (iter == 1 ? .45f : .22f));
    float4 a = base, b = base;
    a.x -= step;
    b.x += step;
    a.w = b.w = -2;
    px.test(a, a);
    px.test(b, b);
    if (a.w > best.w) {
        best = a;
    }
    if (b.w > best.w) {
        best = b;
    }
    if (base.w >= a.w && base.w >= b.w && a.w > -.9f && b.w > -.9f) {
        float den = 2 * base.w - a.w - b.w;
        if (den > 0.003f) {
            float4 vertex = base;
            vertex.x += step * .5f * (b.w - a.w) / den;
            px.test(best, vertex);
        }
    }
    float4 alt = best;
    float noise = (scale == 4 && iter <= 1) ? 1.8f : .65f;
    alt.y += noise * random_signed(r) * alt.x / c.fx;
    alt.z += noise * random_signed(r) * alt.x / c.fy;
    px.test(best, alt);
    if (patch.var < 0.00012f) {
        best.w = -1;
    }
    out[id] = best;
}
