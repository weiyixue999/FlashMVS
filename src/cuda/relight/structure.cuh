// World-space planes proposed from measured points. No assumption about
// verticals, ground, orthogonality, or the orientation of an object.
namespace shape {
struct Structure {
    const float4* eq;
    int count;
    float4* tile;
    int w, h;
    DEVICE float4& at(int i, int x, int y) const {
        return tile[(i * h + y / 4) * w + x / 4];
    }
    DEVICE float inv(float4 p, int x, int y) const {
        return p.x + (x % 4 - 2) * p.y + (y % 4 - 2) * p.z;
    }
};
__global__ void classify(Scene s, Prior guide, Structure planes) {
    int id = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (id >= planes.w * planes.h) {
        return;
    }
    int x = (id % planes.w) * 4 + 2, y = (id / planes.w) * 4 + 2;
    float4& out = planes.at(i, x, y);
    out = make_float4(0, 0, 0, 0);
    int a = (i * s.h + y) * s.w + x;
    if (exists(s.support[a])) {
        bool full = true;
        for (int dy = -2; dy < 2; dy++) {
            for (int dx = -2; dx < 2; dx++) {
                full &= exists(s.support[a + dy * s.w + dx]);
            }
        }
        if (full) {
            return;
        }
    }
    const Camera& c = s.cams[i];
    float u = x + .5f, v = y + .5f;
    float2 hint = guide.read(i, u * guide.w / s.w, v * guide.h / s.h);
    if (hint.x <= 0) {
        return;
    }
    const V3 color = rgb(s, i, x, y);
    if (fminf(color.x, fminf(color.y, color.z)) > .990f) {
        return;
    }
    V3 ray = vec((u - c.cx) / c.fx, (v - c.cy) / c.fy, 1);
    V3 origin = center(c);
    float best = 0;
    // Only planes which match the calibrated shape have to query the
    // neighborhood. Require nearby actual support on the same surface.
    for (int j = 0; j < planes.count; j++) {
        float4 eq = planes.eq[j];
        V3 n = rot(c, v3(eq));
        float den = -eq.w - dot(origin, v3(eq));
        float q = dot(n, ray) / den;
        float err = fabsf(q / hint.x - 1);
        if (!(q > c.min_inverse_depth * .92f && q < c.max_inverse_depth * 1.05f && err < .165f)) {
            continue;
        }
        if (fabsf(dot(n, ray)) < .18f) {
            continue;
        }
        float dx = n.x / (den * c.fx), dy = n.y / (den * c.fy);
        int match = 0, negative = 0;
        float total = 0;
        for (int t = 0; t < 12; t++) {
            float ca, sa;
            __sincosf(t * .5235987756f, &sa, &ca);
            for (int d = 4; d < max(s.w, s.h) * .36f; d += max(3, d / 3)) {
                int x0 = __float2int_rn(ca * d), y0 = __float2int_rn(sa * d);
                if (unsigned(x + x0) >= unsigned(s.w) || unsigned(y + y0) >= unsigned(s.h)) {
                    break;
                }
                int k = a + y0 * s.w + x0;
                if (!exists(s.support[k])) {
                    continue;
                }
                float delta = s.z[k] * (q + dx * x0 + dy * y0) - 1;
                float hue = sq(color - rgb(s, i, x + x0, y + y0));
                if (fabsf(delta) < .011f && hue < .15f) {
                    ++match;
                    total += 1.f / (1.f + 13.f * hue + sq(vec(d * .003f, delta * 72.f, 0)));
                    break;
                }
                if (d < 36 && fabsf(delta) > .030f && hue < .017f) {
                    ++negative;
                    break;
                }
            }
        }
        if (match < 2 || negative > match || total < .65f) {
            continue;
        }
        float score = (.15f + total) / (1 + err * err * 340 + negative * .26f);
        if (score > best) {
            best = score;
            out = make_float4(q, dx, dy, score);
        }
    }
}
__global__ void test_plane(Scene s, Prior guide, Structure planes, float* dst, int liberal) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (j >= s.w * s.h) {
        return;
    }
    int id = i * s.w * s.h + j;
    if (exists(s.support[id])) {
        return;
    }
    int x = j % s.w, y = j / s.w;
    float4 p = planes.at(i, x, y);
    if (p.w < .34f) {
        return;
    }
    float q = planes.inv(p, x, y);
    float u = x + .5f, v = y + .5f;
    float sx = float(guide.w) / s.w, sy = float(guide.h) / s.h;
    float2 a = guide.read(i, u * sx, v * sy);
    float error = fabsf(a.x / q - 1);
    if (error > (p.w > 1.8f ? .155f : .095f)) {
        return;
    }
    const Camera& c = s.cams[i];
    V3 color = rgb(s, i, x, y);
    if (fminf(color.x, fminf(color.y, color.z)) > .985f) {
        return;
    }
    int witnesses = 0, confirmed = 0, free = 0, weak = 0;
    for (int k = 0; k < kMaxNeighbors; k++) {
        auto& m = c.neighbors[k];
        int l = int(m.index);
        if (l < 0) {
            break;
        }
        V3 h = project(m, u, v, q);
        if (h.z <= 0) {
            continue;
        }
        float U = h.x / h.z, T = h.y / h.z;
        int X = int(U), Y = int(T);
        if (U < 0 || U >= s.w || T < 0 || T >= s.h) {
            continue;
        }
        float z = h.z / q;
        int at = (l * s.h + Y) * s.w + X;
        bool real = exists(s.support[at]);
        if (real) {
            if (s.z[at] > z * 1.024f) {
                ++free;
            }
            if (fabsf(s.z[at] / z - 1) > .014f) {
                continue;
            }
        }
        if (sq(color - rgb(s, l, X, Y)) > .060f) {
            continue;
        }
        if (real) {
            confirmed++;
            witnesses++;
            continue;
        }
        float4 pp = planes.at(l, X, Y);
        if (pp.w >= .34f && fabsf(planes.inv(pp, X, Y) * z - 1) < .012f) {
            witnesses++;
        } else {
            float2 b = guide.read(l, U * sx, T * sy);
            if (b.x > 0 && fabsf(b.x * z - 1) < .078f) {
                weak++;
            }
        }
    }
    if (free && free * 3 >= witnesses + weak) {
        return;
    }
    bool pass = witnesses >= 2 || confirmed >= 1 || (witnesses >= 1 && weak >= 1 && p.w > .69f);
    if (liberal) {
        pass |= (witnesses >= 1 && p.w > .72f) || (weak >= 2 && p.w > 1.f) ||
                (weak >= 1 && p.w > 1.65f && error < .06f);
    }
    if (pass) {
        dst[id] = 1.f / q;
    }
}
__global__ void use_plane(Scene s, Structure planes, float* result, float* depth, float* normal,
                          U8* support) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    int wh = s.w * s.h, id = i * wh + j;
    if (j >= wh || result[id] <= 0) {
        return;
    }
    int x = j % s.w, y = j / s.w;
    float4 p = planes.at(i, x, y);
    const Camera& c = s.cams[i];
    V3 n = unit(vec(-p.y * c.fx, -p.z * c.fy,
                    -1.f / result[id] + p.y * (x + .5f - c.cx) + p.z * (y + .5f - c.cy)));
    depth[id] = result[id];
    support[id] = 1;
    float* dst = normal + 3ull * i * wh + j;
    dst[0] = n.x;
    dst[wh] = n.y;
    dst[2 * wh] = n.z;
}
} // namespace shape
