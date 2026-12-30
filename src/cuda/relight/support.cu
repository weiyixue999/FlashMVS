// Learned shape is only used for holes without a measured depth. A global
// inverse-depth affine calibration is followed by a spatial, range-aware
// correction. The final vote is simultaneous across the whole camera set.
#include "../runtime.cuh"
#include "vectors.cuh"

namespace shape {
struct Prior {
    int w, h;
    const V3* anchors; // global fit, measured inverse depth, MVS support
    float2* corrected; // local fit and confidence
    DEVICE int index(int i, int x, int y) const {
        return (i * h + min(h - 1, max(0, y))) * w + min(w - 1, max(0, x));
    }
    DEVICE float2 read(int i, float u, float v) const {
        float x = u - .5f, y = v - .5f;
        int a = __float2int_rd(x), b = __float2int_rd(y);
        float r = x - a, t = y - b;
        float2 p = corrected[index(i, a, b)], q = corrected[index(i, a + 1, b)];
        float2 s = corrected[index(i, a, b + 1)], z = corrected[index(i, a + 1, b + 1)];
        return make_float2(((1 - r) * p.x + r * q.x) * (1 - t) + ((1 - r) * s.x + r * z.x) * t,
                           ((1 - r) * p.y + r * q.y) * (1 - t) + ((1 - r) * s.y + r * z.y) * t);
    }
};
DEVICE float kernel(float x) {
    return 1.f / (1.f + x * x);
}

__global__ void align(Prior p, const Camera* cams) {
    int id = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (id >= p.w * p.h) {
        return;
    }
    int x = id % p.w, y = id / p.w;
    int idx = i * p.w * p.h + id;
    V3 a = p.anchors[idx];
    auto& c = cams[i];
    float q = a.x;
    p.corrected[idx] = make_float2(0, 0);
    if (!(q > .70f * c.min_inverse_depth && q < c.max_inverse_depth * 1.30f)) {
        return;
    }
    float delta = 0.f, total = 0.f;
    float nearness = 0.f;
    // A compact support around depth and image position, followed by
    // broader rings for the interiors of nearly textureless surfaces.
    for (int r = 0; r < 4; r++) {
        int stride = r == 3 ? 30 : 1 << (r * 2);
        for (int dy = -4; dy <= 4; ++dy) {
            for (int dx = -4; dx <= 4; ++dx) {
                if (r && (abs(dy) + abs(dx) < 2)) {
                    continue;
                }
                int u = x + dx * stride, v = y + dy * stride;
                if (unsigned(u) >= unsigned(p.w) || unsigned(v) >= unsigned(p.h)) {
                    continue;
                }
                V3 s = p.anchors[(i * p.h + v) * p.w + u];
                if (s.z <= 0 || s.x <= 0) {
                    continue;
                }
                float shift = (s.y - s.x) / q, d = (s.x - q) / q;
                if (fabsf(shift) > .35f || fabsf(d) > .22f) {
                    continue;
                }
                float w = s.z * kernel(d * (r > 0 ? 18.f : 12.f)) * kernel(shift * 6.f);
                w *= 1.f / (1 + .11f * (dy * dy + dx * dx));
                if (!r) {
                    nearness += w;
                }
                w *= r == 0 ? 1.f : (r == 1 ? .23f : (r == 2 ? .054f : .018f));
                delta += w * shift;
                total += w;
            }
        }
        if (total > 9) {
            break;
        }
    }
    float correction = delta / (total + .06f);
    float conf = sat(2.5f * total) * (.28f + .72f * sat(nearness * .8f + total * .15f));
    p.corrected[idx] = make_float2(q * (1 + correction), conf);
}

DEVICE V3 rgb(Scene s, int i, int x, int y) {
    return s.im.fetch(i, int((x + .5f) * s.im.w / s.w), int((y + .5f) * s.im.h / s.h));
}
DEVICE bool exists(U8 c) {
    return c > 0 && c != 255;
}
// A simultaneous Jacobi update of the calibrated inverse depths. The shared
// stereo maps stay frozen. Weak rays can borrow scale from a nearby view in
// which the patch has texture, even when there is none in this view.
__global__ void reconcile(Scene s, Prior p, float2* updated, int iter) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (j >= p.w * p.h) {
        return;
    }
    int x = j % p.w, y = j / p.w, id = i * p.w * p.h + j;
    float2 a = p.corrected[id];
    updated[id] = a;
    if (a.x <= 0) {
        return;
    }
    float sx = float(p.w) / s.w, sy = float(p.h) / s.h;
    float u = (x + .5f) / sx, v = (y + .5f) / sy;
    int ix = int(u), iy = int(v);
    int z = (i * s.h + iy) * s.w + ix;
    if (exists(s.support[z])) {
        float q = 1.f / s.z[z];
        if (fabsf(q / a.x - 1) < .15f) {
            updated[id] = make_float2(q, 1.f);
        }
        return;
    }
    const Camera& c = s.cams[i];
    V3 col = rgb(s, i, ix, iy);
    float total = 0, correction = 0;
    float q = a.x;
    for (int k = 0; k < kMaxNeighbors; k++) {
        const SourceView& pair = c.neighbors[k];
        int l = int(pair.index);
        if (l < 0) {
            break;
        }
        V3 h = project(pair, u, v, q);
        if (h.z < .015f) {
            continue;
        }
        float x0 = h.x / h.z, y0 = h.y / h.z;
        if (x0 < .5f || y0 < .5f || x0 >= s.w - .5f || y0 >= s.h - .5f) {
            continue;
        }
        int X = int(x0), Y = int(y0), idx = (l * s.h + Y) * s.w + X;
        bool real = exists(s.support[idx]);
        float d, w;
        if (real) {
            d = s.z[idx];
            w = s.support[idx] > 1 ? 1.4f : 1.15f;
        } else {
            float2 src = p.read(l, x0 * sx, y0 * sy);
            if (src.x <= 0 || src.y < .02f) {
                continue;
            }
            d = 1.f / src.x;
            w = .18f + .40f * src.y;
        }
        float e = d * q / h.z - 1;
        if (fabsf(e) > (iter ? .081f : .12f)) {
            continue;
        }
        float error = sq(rgb(s, l, X, Y) - col);
        if (error > .10f) {
            continue;
        }
        w *= kernel(e * (iter ? 32.f : 20.f)) / (1.f + 62.f * error);
        total += w;
        correction += w * e;
    }
    // Regularize the bias, not the depth. Preserve relative shape across
    // a sloped floor or wall and avoid averaging through a disparity edge.
    for (int a0 = -1; a0 <= 1; a0++) {
        for (int b = -1; b <= 1; b++) {
            if (!(a0 || b)) {
                continue;
            }
            int o = p.index(i, x + a0, y + b);
            float2 k = p.corrected[o];
            float u = p.anchors[o].x;
            if (!(u > 0 && k.x > 0 && k.y > 0)) {
                continue;
            }
            float r = p.anchors[id].x;
            if (fabsf(u / r - 1) > .055f) {
                continue;
            }
            float e = (q * u) / (r * k.x) - 1;
            float w = .39f * k.y * kernel(e * 40.f);
            total += w;
            correction += w * e;
        }
    }
    float delta = .82f * correction / (total + .24f + .9f * a.y);
    updated[id] = make_float2(q / (1 + delta), fmaxf(a.y, .36f * sat(total)));
}
__global__ void vote(Scene s, Prior p, float* output, int strict, int relax) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    int wh = s.w * s.h, id = i * wh + j;
    if (j >= wh || exists(s.support[id])) {
        return;
    }
    int x = j % s.w, y = j / s.w;
    float sx = float(p.w) / s.w, sy = float(p.h) / s.h;
    float u = x + .5f, v = y + .5f;
    float2 a = p.read(i, u * sx, v * sy);
    float q = a.x;
    const Camera& c = s.cams[i];
    if (q < c.min_inverse_depth * (relax ? .79f : 1.f) ||
        q > c.max_inverse_depth * (relax ? 1.15f : 1.f) || a.y < .015f) {
        return;
    }
    V3 color = rgb(s, i, x, y);
    if (fminf(color.x, fminf(color.y, color.z)) > .975f) {
        return;
    }
    V3 X = unproject(c, u, v, 1 / q), ray = unit(center(c) - X);
    int total = 0, observed = 0, free = 0;
    float peak = 0, correct = 0, wsum = 0, disagree = 0;
    for (int k = 0; k < kMaxNeighbors; k++) {
        auto& pair = c.neighbors[k];
        int l = int(pair.index);
        if (l < 0) {
            break;
        }
        V3 h = project(pair, u, v, q);
        if (h.z < .015f) {
            continue;
        }
        float x0 = h.x / h.z, y0 = h.y / h.z;
        if (x0 < .5f || y0 < .5f || x0 >= s.w - .5f || y0 >= s.h - .5f) {
            continue;
        }
        int px = int(x0), py = int(y0);
        int o = (l * s.h + py) * s.w + px;
        bool real = exists(s.support[o]);
        float candidate, w;
        if (real) {
            candidate = s.z[o];
            w = (s.support[o] >= 2 ? 2.f : 1.35f);
            if (candidate * q > h.z * 1.033f) {
                ++free;
            }
        } else {
            float2 b = p.read(l, x0 * sx, y0 * sy);
            if (b.x <= 0 || b.y < .01f) {
                continue;
            }
            candidate = 1 / b.x;
            w = .45f + .55f * b.y;
        }
        float e = candidate * q / h.z - 1.f;
        float gate = strict ? .018f : (relax ? .032f : .026f);
        if (fabsf(e) > gate) {
            if (!real && e > .035f) {
                disagree += w;
            }
            continue;
        }
        float d = sq(rgb(s, l, px, py) - color);
        if (d > .066f) {
            continue;
        }
        V3 dir = unit(center(s.cams[l]) - X);
        float baseline = 1 - dot(dir, ray);
        if (baseline > .48f) {
            continue;
        }
        peak = fmaxf(peak, baseline);
        w *= kernel(e * 80.f) / (1 + d * 48.f);
        correct += w * e;
        wsum += w;
        observed += real;
        total++;
    }
    int need = observed >= 1 ? 1 : (a.y > .46f ? 2 : 3);
    if (relax && observed == 0 && a.y > .08f) {
        need = (a.y > .42f || relax > 1) ? 1 : 2;
    }
    if (peak < .00035f || total < need + strict || free * 2 >= total || disagree > total + 2 ||
        wsum < (relax ? .27f : .48f)) {
        return;
    }
    // A source may see an occluder. A source that *sees through* the
    // proposed surface is a contradiction and counts against acceptance.
    output[id] = (1 + correct / (wsum + 1.f)) / q;
}

__global__ void apply(Scene s, Prior p, const float* output, float* depth, float* normals,
                      U8* support) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    int wh = s.w * s.h, id = i * wh + j;
    if (j >= wh || output[id] <= 0 || exists(s.support[id])) {
        return;
    }
    int x = j % s.w, y = j / s.w;
    auto& c = s.cams[i];
    float sx = float(p.w) / s.w, sy = float(p.h) / s.h;
    float u = x + .5f, v = y + .5f;
    float q = 1.f / output[id];
    float x0 = u * sx, y0 = v * sy;
    float dx = .5f * sx * (p.read(i, x0 + 1, y0).x - p.read(i, x0 - 1, y0).x);
    float dy = .5f * sy * (p.read(i, x0, y0 + 1).x - p.read(i, x0, y0 - 1).x);
    if ((dx * dx + dy * dy) * c.fx * c.fx > q * q * 25.f) {
        return;
    }
    // Suppress isolated solutions and attenuate per-pixel view selection noise.
    float accum = q, weight = 1;
    int close = 0;
    for (int a = -3; a <= 3; a++) {
        for (int b = -3; b <= 3; b++) {
            if (unsigned(x + a) >= unsigned(s.w) || unsigned(y + b) >= unsigned(s.h)) {
                continue;
            }
            int k = id + b * s.w + a;
            float z = output[k];
            if (z > 0 && fabsf(z * q - 1) < .035f) {
                float e = 1.f / z - dx * a - dy * b;
                float w = kernel((e / q - 1) * 105.f);
                accum += w * e;
                weight += w;
                ++close;
            }
        }
    }
    if (close < 8) {
        return;
    }
    q = accum / weight;
    V3 n = unit(vec(-dx * c.fx, -dy * c.fy, -q + dx * (u - c.cx) + dy * (v - c.cy)));
    depth[id] = 1 / q;
    support[id] = 1;
    float* dst = normals + 3ull * i * wh + j;
    dst[0] = n.x;
    dst[wh] = n.y;
    dst[wh * 2] = n.z;
}
} // namespace shape
#include "structure.cuh"
extern "C" int propagate(int n, int w, int h, int W, int H, const U8* rgb, const Camera* cams,
                         float* depth, U8* support, float* normals, int pw, int ph,
                         const V3* anchors, float2* local, float* out, int strict,
                         const float4* surfaces, int count, float4* tiles, int mode, float2* temp,
                         int steps, int relax, char* err) {
    try {
        Scene s{{rgb, W, H}, cams, depth, normals, support, n, w, h};
        shape::Prior prior{pw, ph, anchors, local};
        shape::align<<<dim3((pw * ph + 127) / 128, n), 128>>>(prior, cams);
        dim3 blocks((w * h + 127) / 128, n);
        for (int i = 0; i < steps; i++) {
            shape::reconcile<<<dim3((pw * ph + 127) / 128, n), 128>>>(s, prior, temp, i);
            std::swap(prior.corrected, temp);
        }
        if (count > 0) {
            shape::Structure planes{surfaces, count, tiles, w / 4, h / 4};
            shape::classify<<<dim3((w * h / 16 + 127) / 128, n), 128>>>(s, prior, planes);
            shape::test_plane<<<blocks, 128>>>(s, prior, planes, out, mode >= 2);
            shape::use_plane<<<blocks, 128>>>(s, planes, out, depth, normals, support);
        }
        shape::vote<<<blocks, 128>>>(s, prior, out, strict, relax);
        shape::apply<<<blocks, 128>>>(s, prior, out, depth, normals, support);
        FINISH;
    }
    FAILED
}
