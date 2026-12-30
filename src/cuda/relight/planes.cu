// Scene-independent support for texture-poor surfaces. Fit local planes in
// inverse depth, then verify them in independently solved source cameras.
// No propagated value ever votes for a second propagation.
#include "../runtime.cuh"
#include "vectors.cuh"
namespace planar {
constexpr int step = 4;
constexpr int directions = 16;
struct Fields {
    float4* hypothesis;
    int w, h;
    DEVICE float4& at(int i, int x, int y) const {
        return hypothesis[(i * h + y / step) * w + x / step];
    }
    DEVICE float inv(int i, int x, int y, float4 p) const {
        return p.x + p.y * (x % step - step / 2) + p.z * (y % step - step / 2);
    }
};
DEVICE V3 rgb(Scene v, int i, int x, int y) {
    return v.im.fetch(i, int((x + .5f) * v.im.w / v.w), int((y + .5f) * v.im.h / v.h));
}
DEVICE float dist2(V3 a, V3 b) {
    float scale = sat((a.x + a.y + a.z) * .8f);
    return sq(a - b) / (.48f + .52f * scale);
}
DEVICE V3 normal(const Camera& c, float u, float v, float q, float du, float dv) {
    return unit(vec(-du * c.fx, -dv * c.fy, -q + du * (u - c.cx) + dv * (v - c.cy)));
}
DEVICE V3 fit(V3 a, V3 b, V3 c) {
    V3 d = b - a, e = c - a;
    float det = d.x * e.y - d.y * e.x;
    if (fabsf(det) < 4.f) {
        return v3(0.f);
    }
    float u = (d.z * e.y - d.y * e.z) / det, v = (d.x * e.z - d.z * e.x) / det;
    return vec(a.z - u * a.x - v * a.y, u, v);
}
DEVICE bool measured(int p) {
    return p > 1 && p < 255;
}
__global__ void propose(Scene v, Fields out, int radius) {
    int a = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (a >= out.w * out.h) {
        return;
    }
    int x = (a % out.w) * step + step / 2, y = (a / out.w) * step + step / 2;
    auto& dst = out.at(i, x, y);
    dst = make_float4(0, 0, 0, 0);
    int wh = v.w * v.h, id = i * wh + y * v.w + x;
    // Skip blocks without a hole. Use non-recursive source samples only.
    if (measured(v.support[id])) {
        bool complete = true;
        for (int k = -2; k <= 1; k++) {
            for (int j = -2; j <= 1; j++) {
                complete &= measured(v.support[id + k * v.w + j]);
            }
        }
        if (complete) {
            return;
        }
    }
    const Camera& c = v.cams[i];
    V3 color = rgb(v, i, x, y);
    if (fminf(color.x, fminf(color.y, color.z)) > .975f) {
        return;
    }
    V3 sample[directions];
    int count = 0;
    for (int k = 0; k < directions; k++) {
        float dx, dy;
        __sincosf(.3926990817f * k, &dy, &dx);
        for (int r = 3 + (k & 1) * 2; r <= radius; r += max(2, r / 5)) {
            int u = x + __float2int_rn(r * dx), w = y + __float2int_rn(r * dy);
            if (unsigned(u) >= unsigned(v.w) || unsigned(w) >= unsigned(v.h)) {
                break;
            }
            int p = i * wh + w * v.w + u;
            if (!measured(v.support[p]) || v.z[p] <= 0) {
                continue;
            }
            // A wide extrapolation across a strong color edge tends to
            // place foreground marks on a background wall.
            if (dist2(color, rgb(v, i, u, w)) > (r < 22 ? .17f : .085f)) {
                continue;
            }
            sample[count++] = vec(u - x, w - y, 1.f / v.z[p]);
            break;
        }
    }
    if (count < 6) {
        return;
    }
    V3 best = v3(0.f);
    float value = 0;
    int s = count / 3;
    for (int k = 0; k < count * 2; k++) {
        int u = k % count;
        int d = k < count ? s : max(s - 1, 1);
        V3 p = fit(sample[u], sample[(u + d) % count], sample[(u + count - d) % count]);
        if (!(p.x > c.min_inverse_depth && p.x < c.max_inverse_depth)) {
            continue;
        }
        if ((p.y * p.y + p.z * p.z) * c.fx * c.fx > 16 * p.x * p.x) {
            continue;
        }
        float score = 0;
        for (int j = 0; j < count; j++) {
            V3 q = sample[j];
            float e = fabsf(p.x + q.x * p.y + q.y * p.z - q.z) / p.x;
            score += sat(1 - e * 150.f);
        }
        if (score > value) {
            best = p;
            value = score;
        }
    }
    if (value < 4.2f) {
        return;
    }
    // Refit and require that observations enclose the proposed pixel.
    float xx = 0, xy = 0, yy = 0, xq = 0, yq = 0, sx = 0, sy = 0, sq = 0;
    float largest = 0, first = 0, prev = 0;
    int n = 0;
    for (int j = 0; j < count; j++) {
        V3 q = sample[j];
        if (fabsf(best.x + best.y * q.x + best.z * q.y - q.z) > .0058f * best.x) {
            continue;
        }
        float angle = atan2f(q.y, q.x);
        if (angle < 0) {
            angle += 6.28318531f;
        }
        if (!n) {
            first = angle;
        } else {
            largest = fmaxf(largest, angle - prev);
        }
        prev = angle;
        ++n;
        xx += q.x * q.x;
        xy += q.x * q.y;
        yy += q.y * q.y;
        sx += q.x;
        sy += q.y;
        sq += q.z;
        xq += q.x * q.z;
        yq += q.y * q.z;
    }
    largest = fmaxf(largest, 6.28318531f + first - prev);
    if (n < 6 || largest > 3.25f) {
        return;
    }
    xx -= sx * sx / n;
    xy -= sx * sy / n;
    yy -= sy * sy / n;
    xq -= sx * sq / n;
    yq -= sy * sq / n;
    float det = xx * yy - xy * xy;
    if (det < 4.f * n * n) {
        return;
    }
    float du = (yy * xq - xy * yq) / det, dv = (xx * yq - xy * xq) / det;
    float q = (sq - sx * du - sy * dv) / n;
    if (q > c.min_inverse_depth && q < c.max_inverse_depth && fabsf(q - best.x) < .006f * q) {
        dst = make_float4(q, du, dv, float(n));
    }
}
__global__ void verify(Scene v, Fields planes, U8* verified) {
    int p = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (p >= v.w * v.h) {
        return;
    }
    int x = p % v.w, y = p / v.w, id = i * v.w * v.h + p;
    if (measured(v.support[id])) {
        return;
    }
    float4 field = planes.at(i, x, y);
    if (field.x <= 0) {
        return;
    }
    auto& c = v.cams[i];
    float q = planes.inv(i, x, y, field);
    if (q <= 0) {
        return;
    }
    float u = x + .5f, w = y + .5f;
    V3 n = rotate_transpose(c.R, normal(c, u, w, q, field.y, field.z));
    V3 src = rgb(v, i, x, y);
    V3 X = unproject(c, u, w, 1.f / q);
    V3 ray = unit(center(c) - X);
    if (dot(ray, n) < .24f) {
        return;
    }
    int ok = 0, free = 0, direct = 0;
    bool baseline = false;
    for (int k = 0; k < kMaxNeighbors; k++) {
        auto& m = c.neighbors[k];
        int j = int(m.index);
        if (j < 0) {
            break;
        }
        V3 a = project(m, u, w, q);
        if (a.z <= 0) {
            continue;
        }
        float tx = a.x / a.z, ty = a.y / a.z;
        if (tx < 0 || ty < 0 || tx >= v.w || ty >= v.h) {
            continue;
        }
        int l = int(tx), b = int(ty), other = (j * v.h + b) * v.w + l;
        float z = a.z / q;
        bool seen = measured(v.support[other]);
        if (seen) {
            if (v.z[other] > 1.025f * z) {
                ++free;
            }
            if (fabsf(v.z[other] - z) > .010f * z) {
                continue;
            }
        } else {
            float4 alt = planes.at(j, l, b);
            if (alt.x <= 0) {
                continue;
            }
            float qq = planes.inv(j, l, b, alt) + alt.y * (tx - l - .5f) + alt.z * (ty - b - .5f);
            if (fabsf(qq * z - 1) > .0075f) {
                continue;
            }
            V3 nn = rotate_transpose(v.cams[j].R, normal(v.cams[j], tx, ty, qq, alt.y, alt.z));
            if (dot(n, nn) < .91f) {
                continue;
            }
        }
        if (dist2(src, rgb(v, j, l, b)) > .042f) {
            continue;
        }
        V3 test = unit(center(v.cams[j]) - X);
        if (dot(n, test) < .12f) {
            continue;
        }
        baseline |= dot(test, ray) < .9996f;
        direct += int(seen);
        ++ok;
    }
    if (!baseline || free * 2 >= ok || ok < (direct >= 2 ? 2 : 3)) {
        return;
    }
    verified[id] = 1;
}
__global__ void apply(Scene v, Fields planes, const U8* verified, float* depth, U8* support,
                      float* normal_out) {
    int p = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    int wh = v.w * v.h, id = i * wh + p;
    if (p >= wh || !verified[id]) {
        return;
    }
    int x = p % v.w, y = p / v.w;
    float4 m = planes.at(i, x, y);
    float q = planes.inv(i, x, y, m);
    V3 n = normal(v.cams[i], x + .5f, y + .5f, q, m.y, m.z);
    depth[id] = 1.f / q;
    support[id] = 1; // Consistency-checked plane, always lower than stereo (2+).
    float* dst = normal_out + 3ull * i * wh + p;
    dst[0] = n.x;
    dst[wh] = n.y;
    dst[wh * 2] = n.z;
}
} // namespace planar
extern "C" int complete_planes(int n, int w, int h, int W, int H, const U8* rgb, const Camera* cams,
                               float* depth, U8* support, float* normals, float4* planes,
                               U8* verified, int radius, char* err) {
    try {
        if (w % 4 || h % 4) {
            throw std::runtime_error("Plane completion expects multiples of four");
        }
        Scene s{{rgb, W, H}, cams, depth, normals, support, n, w, h};
        planar::Fields field{planes, w / 4, h / 4};
        dim3 threads((w * h + 127) / 128, n);
        planar::propose<<<dim3((w * h / 16 + 127) / 128, n), 128>>>(s, field, radius);
        planar::verify<<<threads, 128>>>(s, field, verified);
        planar::apply<<<threads, 128>>>(s, field, verified, depth, support, normals);
        FINISH;
    }
    FAILED
}
