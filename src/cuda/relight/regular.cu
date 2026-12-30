// Locally verify scene-space plane hypotheses against independent depths.
// Build a correction map first. Never read partially corrected observations.
#include "../runtime.cuh"
#include "vectors.cuh"
namespace regular {
constexpr int spacing = 8;
struct Grid {
    int w, h;
    float4* data;
    DEVICE float4& at(int i, int x, int y) const {
        return data[(i * h + y / spacing) * w + x / spacing];
    }
    DEVICE float q(float4 p, int x, int y) const {
        return p.x + (x % spacing - spacing / 2) * p.y + (y % spacing - spacing / 2) * p.z;
    }
};
DEVICE bool valid(U8 k) {
    return k > 0 && k < 255;
}
DEVICE float sigma(const Camera& c) {
    return clamp_score(8.5f / c.fx, .006f, .020f);
}
__global__ void find(Scene s, Grid g, const float4* planes, int count) {
    int i = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.w * g.h) {
        return;
    }
    const Camera& c = s.cams[i];
    int x = (j % g.w) * spacing + spacing / 2, y = (j / g.w) * spacing + spacing / 2;
    int stride = max(5, max(s.w, s.h) / 155);
    float z[25], wt[25];
    float mass = 0, direct = 0, low = 1.e20f, high = 0;
#pragma unroll
    for (int b = -2; b <= 2; b++) {
        for (int a = -2; a <= 2; a++) {
            int k = b * 5 + a + 12, u = x + a * stride, v = y + b * stride;
            z[k] = wt[k] = 0;
            if (unsigned(u) >= unsigned(s.w) || unsigned(v) >= unsigned(s.h)) {
                continue;
            }
            int id = (i * s.h + v) * s.w + u;
            if (!valid(s.support[id])) {
                continue;
            }
            z[k] = s.z[id];
            wt[k] = (s.support[id] == 1 ? .35f : .55f + .45f * sat(s.support[id] * .21f));
            mass += wt[k];
            direct += s.support[id] > 1;
            high = fmaxf(high, z[k]);
            low = fminf(low, z[k]);
        }
    }
    float4& field = g.at(i, x, y);
    field = make_float4(0, 0, 0, 0);
    if (mass < 4.8f || direct < 3) {
        return;
    }
    V3 ray = vec((x + .5f - c.cx) / c.fx, (y + .5f - c.cy) / c.fy, 1);
    for (int k = 0; k < count; k++) {
        float4 eq = planes[k];
        V3 n = rot(c, v3(eq));
        float den = -eq.w - dot(center(c), v3(eq));
        float q = dot(n, ray) / den;
        if (!(q > 0 && fabsf(dot(n, ray)) > .12f)) {
            continue;
        }
        if (q * low > 1.18f || q * high < .82f) {
            continue;
        }
        float dx = n.x / (den * c.fx), dy = n.y / (den * c.fy);
        float total = 0;
        float tol = sigma(c);
#pragma unroll
        for (int b = -2; b <= 2; b++) {
            for (int a = -2; a <= 2; a++) {
                int l = b * 5 + a + 12;
                float e = (z[l] * (q + stride * (a * dx + b * dy)) - 1) / tol;
                total += wt[l] / (1.f + 1.65f * e * e);
            }
        }
        float strength = (total / mass) * sat(.63f + .04f * mass);
        if (strength > fmaxf(.49f, field.w)) {
            field = make_float4(q, dx, dy, strength);
        }
    }
}
// Extend a locally measured plane across a textureless region. Its equation
// is linear in inverse depth, so a change of reference tile is exact. Require
// several independent directions of support, then verify in other photos.
__global__ void grow(Scene s, Grid g, Grid out, int level) {
    int i = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.w * g.h) {
        return;
    }
    int x = j % g.w, y = j / g.w;
    int ix = x * spacing + spacing / 2, iy = y * spacing + spacing / 2;
    float4 original = g.at(i, ix, iy);
    float4& result = out.at(i, ix, iy);
    result = original;
    if (original.w > .81f || ix >= s.w || iy >= s.h) {
        return;
    }
    const Camera& c = s.cams[i];
    V3 color = s.color(i, ix + .5f, iy + .5f);
    if (fminf(color.x, fminf(color.y, color.z)) > .985f) {
        return;
    }
    float4 group[4];
    int found = 0;
    int rays[4] = {};
    for (int a = 0; a < 12; a++) {
        float ca, sa;
        __sincosf(a * .5235987756f, &sa, &ca);
        for (int d = 1; d < 33; d += max(1, d / 3)) {
            int dx = __float2int_rn(ca * d), dy = __float2int_rn(sa * d);
            if (unsigned(x + dx) >= unsigned(g.w) || unsigned(y + dy) >= unsigned(g.h)) {
                break;
            }
            int X = ix + spacing * dx, Y = iy + spacing * dy;
            float4 p = g.at(i, X, Y);
            if (p.w < .54f) {
                continue;
            }
            p.x -= spacing * (dx * p.y + dy * p.z);
            if (!(p.x > c.min_inverse_depth * .85f && p.x < c.max_inverse_depth * 1.20f)) {
                continue;
            }
            float hue = sq(color - s.color(i, X + .5f, Y + .5f));
            if (d > 6 && hue > .18f) {
                continue;
            }
            float w = p.w / (1 + .038f * d + 6.f * hue);
            int l = 0;
            for (; l < found; l++) {
                float4 v = group[l];
                float ax = (p.y - v.y) * c.fx, ay = (p.z - v.z) * c.fy;
                if (fabsf(p.x - v.x) < .008f * p.x && ax * ax + ay * ay < .04f * p.x * p.x) {
                    break;
                }
            }
            if (l < 4) {
                if (l == found) {
                    group[l] = make_float4(p.x, p.y, p.z, 0);
                    found++;
                }
                group[l].w += w;
                rays[l]++;
            }
            break;
        }
    }
    float best = 0;
    for (int a = 0; a < found; a++) {
        float4 p = group[a];
        if (rays[a] < 3 || p.w < 1.10f) {
            continue;
        }
        int good = 0, seen = 0, bad = 0, inlier = 0;
        float u = ix + .5f, v = iy + .5f;
        V3 point = unproject(c, u, v, 1.f / p.x);
        V3 dir = unit(center(c) - point);
        float baseline = 0;
        for (int k = 0; k < kMaxNeighbors; k++) {
            const SourceView& m = c.neighbors[k];
            int l = int(m.index);
            if (l < 0) {
                break;
            }
            V3 h = project(m, u, v, p.x);
            if (h.z <= 0) {
                continue;
            }
            float U = h.x / h.z, T = h.y / h.z;
            if (U < 0 || U >= s.w || T < 0 || T >= s.h) {
                continue;
            }
            int X = int(U), Y = int(T);
            int key = (l * s.h + Y) * s.w + X;
            float z = h.z / p.x;
            bool observed = valid(s.support[key]);
            float err = observed ? s.z[key] / z - 1 : 0;
            if (observed && err > .045f) {
                bad++;
                continue;
            }
            if (observed && err < -.045f) {
                continue;
            }
            seen++;
            float hue = sq(color - s.color(l, U, T));
            if (hue > .029f) {
                continue;
            }
            float4 r = g.at(l, X, Y);
            bool local = r.w > .55f && fabsf(g.q(r, X, Y) * z - 1) < .015f;
            if ((observed && fabsf(err) < .023f) || local) {
                inlier++;
            }
            good++;
            baseline = fmaxf(baseline, 1 - dot(dir, unit(center(s.cams[l]) - point)));
        }
        if (baseline < .00045f || bad * 2 >= good || good < 2 || good * 2 < seen) {
            continue;
        }
        if (inlier < 1 && (rays[a] < 5 || good < 4)) {
            continue;
        }
        float score = p.w * good;
        if (score > best) {
            best = score;
            p.w = clamp_score(.64f + .043f * p.w + .02f * inlier, .65f, .97f);
            if (p.w > original.w) {
                result = p;
            }
        }
    }
}
__global__ void check(Scene s, Grid g, int level, U8* data) {
    int i = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= s.w * s.h) {
        return;
    }
    int x = j % s.w, y = j / s.w, id = i * s.w * s.h + j;
    float4 m = g.at(i, x, y);
    if (m.w <= 0) {
        return;
    }
    float q = g.q(m, x, y);
    const Camera& c = s.cams[i];
    U8 votes = s.support[id];
    if (valid(votes)) {
        float err = fabsf(q * s.z[id] - 1) / sigma(c);
        // Very reliable triangulation should not be forced onto a nearby
        // dominant plane: small protrusions carry important silhouette cues.
        float margin = votes == 1 ? 2.f : (votes <= 4 ? 1.12f : .72f);
        if (level >= 4 && c.fx < 720.f && m.w > .69f) {
            margin *= votes <= 4 ? 2.5f : 1.65f;
        }
        if (err >= margin) {
            return;
        }
        float w = sat(4.f * (m.w - .46f)) * sat(2.2f * (1 - err / margin));
        data[id] = pack8(w * (votes > 4 ? .80f : .98f));
        return;
    }
    if (level < 2 || m.w < .63f || q <= 0) {
        return;
    }
    float u = x + .5f, v = y + .5f;
    V3 col = s.color(i, u, v);
    int support = 0, free = 0, photo = 0, seen = 0;
    for (int k = 0; k < kMaxNeighbors; k++) {
        const SourceView& a = c.neighbors[k];
        int l = int(a.index);
        if (l < 0) {
            break;
        }
        V3 h = project(a, u, v, q);
        if (h.z <= 0) {
            continue;
        }
        float U = h.x / h.z, T = h.y / h.z;
        if (U < 0 || U >= s.w || T < 0 || T >= s.h) {
            continue;
        }
        int X = int(U), Y = int(T), idx = (l * s.h + Y) * s.w + X;
        if (valid(s.support[idx])) {
            float e = s.z[idx] * q / h.z - 1;
            if (e > (level >= 3 ? .047f : .024f)) {
                free++;
            }
            if (fabsf(e) > (level >= 3 ? .028f : .016f)) {
                continue;
            }
        } else {
            float4 r = g.at(l, X, Y);
            if (r.w < .57f || fabsf(g.q(r, X, Y) * h.z / q - 1) > .012f) {
                if (level >= 3 && sq(col - s.color(l, U, T)) < .020f) {
                    photo++;
                }
                seen++;
                continue;
            }
        }
        if (sq(col - s.color(l, U, T)) < .042f) {
            ++support;
        }
    }
    if (support >= 2 && free * 2 < support) {
        data[id] = 255;
    } else if (level >= 3 && m.w > .69f && photo + support >= 4 && photo >= .6f * seen &&
               free * 4 < photo + support && (support || m.w > .79f)) {
        data[id] = 255;
    }
}
__global__ void apply(Scene s, Grid g, const U8* data, float* depth, float* normals, U8* support) {
    int i = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    int wh = s.w * s.h, id = i * wh + j;
    if (j >= wh || data[id] == 0) {
        return;
    }
    int x = j % s.w, y = j / s.w;
    float4 m = g.at(i, x, y);
    float q = g.q(m, x, y);
    auto& c = s.cams[i];
    V3 n =
        unit(vec(-m.y * c.fx, -m.z * c.fy, -q + m.y * (x + .5f - c.cx) + m.z * (y + .5f - c.cy)));
    if (valid(support[id])) {
        float w = data[id] * (1.f / 255);
        q = w * q + (1 - w) / depth[id];
        n = unit(n * w + s.normal(i, j) * (1 - w));
    } else {
        support[id] = 1;
    }
    depth[id] = 1 / q;
    float* dst = normals + 3ull * i * wh + j;
    dst[0] = n.x;
    dst[wh] = n.y;
    dst[2 * wh] = n.z;
}
} // namespace regular
extern "C" int regularize(int n, int w, int h, int W, int H, const U8* rgb, const Camera* cams,
                          float* depth, U8* support, float* normals, const float4* planes,
                          int count, int level, float4* grid, float4* expanded, U8* strength,
                          char* err) {
    try {
        Scene s{{rgb, W, H}, cams, depth, normals, support, n, w, h};
        regular::Grid field{(w + 7) / 8, (h + 7) / 8, grid};
        regular::find<<<dim3((field.w * field.h + 127) / 128, n), 128>>>(s, field, planes, count);
        if (level >= 3) {
            regular::Grid out{field.w, field.h, expanded};
            regular::grow<<<dim3((field.w * field.h + 127) / 128, n), 128>>>(s, field, out, level);
            field = out;
        }
        dim3 blocks((w * h + 127) / 128, n);
        regular::check<<<blocks, 128>>>(s, field, level, strength);
        regular::apply<<<blocks, 128>>>(s, field, strength, depth, normals, support);
        FINISH;
    }
    FAILED
}
