#pragma once

#include "camera.cuh"

// All source maps in this pass are immutable. Average depths after lifting
// the subpixel projections onto the candidate planes of the source cameras.
__global__ void check_consistency(const Camera* cams, const float4* planes, float* depth,
                                  unsigned char* supports, int w, int h, float ncc,
                                  float relative_error, float reprojection_error, int min_support) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y,
        i = blockIdx.z;
    if (x >= w || y >= h) {
        return;
    }
    const Camera& c = cams[i];
    int id = (i * h + y) * w + x;
    float4 p = planes[id];
    depth[id] = 0;
    supports[id] = 0;
    if (p.w < ncc || p.x <= 0) {
        return;
    }
    float u = x + .5f, v = y + .5f, z = 1 / p.x, acc = z;
    int support = 0;
    for (int k = 0; k < kMaxNeighbors; k++) {
        int j = int(c.neighbors[k].index);
        if (j < 0) {
            break;
        }
        const Camera& s = cams[j];
        float3 t = project(c.neighbors[k], u, v, p.x);
        if (t.z <= 0) {
            continue;
        }
        float a = t.x / t.z, b = t.y / t.z;
        if (a < 0 || a >= s.w || b < 0 || b >= s.h) {
            continue;
        }
        float4 q = planes[(j * h + int(b)) * w + int(a)];
        if (q.w < ncc - .12f || q.x <= 0) {
            continue;
        }
        float d = 1.f / (q.x + q.y * (a - int(a) - .5f) + q.z * (b - int(b) - .5f));
        if (fabsf(d - t.z * z) > relative_error * t.z * z) {
            continue;
        }
        float3 X = unproject(s, a, b, d);
        float3 r = rotate(c.R, X.x - c.C[0], X.y - c.C[1], X.z - c.C[2]);
        if (r.z <= 0) {
            continue;
        }
        float ex = c.fx * r.x / r.z + c.cx - u, ey = c.fy * r.y / r.z + c.cy - v;
        if (ex * ex + ey * ey > reprojection_error * reprojection_error) {
            continue;
        }
        acc += r.z;
        ++support;
    }
    if (support >= min_support) {
        depth[id] = acc / (1 + support);
        supports[id] = support;
    }
}

// A missing depth can be recovered only if at min_support two measured source
// depths agree with the proposed reference ray. Never read another fill.
// The guide is forward-warped from measured pixels, nearest positive Z wins.
__global__ void scatter_depth(const Camera* cams, const float* d, int* guide, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y,
        i = blockIdx.z;
    if (x >= w || y >= h) {
        return;
    }
    const Camera& c = cams[i];
    float z = d[(i * h + y) * w + x];
    if (z <= 0) {
        return;
    }
    for (int k = 0; k < kMaxNeighbors; k++) {
        int j = int(c.neighbors[k].index);
        if (j < 0) {
            break;
        }
        float3 a = project(c.neighbors[k], x + .5f, y + .5f, 1 / z);
        if (a.z <= 0) {
            continue;
        }
        float u = a.x / a.z, v = a.y / a.z;
        if (u < 0 || u >= cams[j].w || v < 0 || v >= cams[j].h) {
            continue;
        }
        int q = (j * h + int(v)) * w + int(u);
        if (d[q] <= 0) {
            atomicMin(guide + q, __float_as_int(z * a.z));
        }
    }
}

__global__ void recover_depth(Texture texture, const Camera* cams, const float4* planes,
                              const float* d, const int* guide, float* dst,
                              unsigned char* provenance, int w, int h, float relative_error,
                              float reprojection_error, int min_support) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y,
        i = blockIdx.z;
    if (x >= w || y >= h) {
        return;
    }
    const Camera& c = cams[i];
    int id = (i * h + y) * w + x;
    dst[id] = d[id];
    if (d[id] > 0 || x >= c.w || y >= c.h) {
        return;
    }
    float u = x + .5f, v = y + .5f, ref = sample(texture, u, v, i);
    float last = 0, best = 0, quality = -1;
    for (int trial = 0; trial < 6; trial++) {
        float z;
        if (trial == 0) {
            if (guide[id] == 0x7f7f7f7f) {
                continue;
            }
            z = __int_as_float(guide[id]);
        } else if (trial == 1) {
            if (planes[id].x <= 0) {
                continue;
            }
            z = 1 / planes[id].x;
        } else {
            int dx = trial == 2 ? -1 : (trial == 3 ? 1 : 0),
                dy = trial == 4 ? -1 : (trial == 5 ? 1 : 0);
            z = 0;
            for (int t = 1; t <= 16; t *= 2) {
                if ((unsigned)(x + t * dx) >= (unsigned)w ||
                    (unsigned)(y + t * dy) >= (unsigned)h) {
                    break;
                }
                int m = id + t * (dy * w + dx);
                if (d[m] <= 0) {
                    continue;
                }
                float4 p = planes[m];
                z = 1.f / (1.f / d[m] - t * (dx * p.y + dy * p.z));
                break;
            }
        }
        if (!(z > 0) || fabsf(last - z) < .002f * z) {
            continue;
        }
        last = z;
        int count = 0;
        float sum = 0, residual = 0;
        for (int k = 0; k < kMaxNeighbors; k++) {
            int j = int(c.neighbors[k].index);
            if (j < 0) {
                break;
            }
            const Camera& s = cams[j];
            float3 t = project(c.neighbors[k], u, v, 1 / z);
            if (t.z <= 0) {
                continue;
            }
            float a = t.x / t.z, b = t.y / t.z;
            if (a < 0 || a >= s.w || b < 0 || b >= s.h) {
                continue;
            }
            int idx = (j * h + int(b)) * w + int(a);
            float source = d[idx];
            if (source <= 0) {
                continue;
            }
            float4 p = planes[idx];
            float dep = 1.f / (1 / source + p.y * (a - int(a) - .5f) + p.z * (b - int(b) - .5f));
            if (fabsf(dep - z * t.z) > relative_error * z * t.z) {
                continue;
            }
            float light = fabsf(sample(texture, a, b, j) - ref);
            if (light > .13f) {
                continue;
            }
            float3 X = unproject(s, a, b, dep);
            float3 r = rotate(c.R, X.x - c.C[0], X.y - c.C[1], X.z - c.C[2]);
            if (r.z <= 0) {
                continue;
            }
            float du = c.fx * r.x / r.z + c.cx - u, dv = c.fy * r.y / r.z + c.cy - v;
            float e = du * du + dv * dv;
            if (e > reprojection_error * reprojection_error) {
                continue;
            }
            count++;
            sum += r.z;
            residual += e + 4 * light;
        }
        float score = count - .45f * residual;
        if (count >= min_support && score > quality) {
            best = sum / count;
            quality = score;
        }
        if (count >= 3) {
            break;
        }
    }
    dst[id] = best;
    if (best > 0) {
        provenance[id] = kRecovered;
    }
}

// Optional planar completion. No recursive expansion. Only accept a
// well-conditioned local fit to existing depths near the hole. Mark
// inferred pixels separately, and keep them out of geometric fusion.
__global__ void fit_planes(const Camera* cameras, const float* src, float* d,
                           unsigned char* provenance, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y,
        i = blockIdx.z;
    if (x >= w || y >= h) {
        return;
    }
    int id = (i * h + y) * w + x;
    d[id] = src[id];
    if (src[id] > 0 || x >= cameras[i].w || y >= cameras[i].h) {
        return;
    }
    float xx = 0, xy = 0, yy = 0, xq = 0, yq = 0, qq = 0, sx = 0, sy = 0, sq = 0;
    int count = 0, near2 = 999;
    for (int a = -12; a <= 12; a += 2) {
        for (int b = -12; b <= 12; b += 2) {
            if ((unsigned)(x + a) >= (unsigned)w || (unsigned)(y + b) >= (unsigned)h) {
                continue;
            }
            float z = src[id + b * w + a];
            if (z <= 0) {
                continue;
            }
            float q = 1 / z;
            near2 = min(near2, a * a + b * b);
            count++;
            sx += a;
            sy += b;
            sq += q;
            xx += a * a;
            xy += a * b;
            yy += b * b;
            xq += a * q;
            yq += b * q;
            qq += q * q;
        }
    }
    if (count < 16 || near2 > 100) {
        return;
    }
    float inv = 1.f / count;
    xx -= sx * sx * inv;
    xy -= sx * sy * inv;
    yy -= sy * sy * inv;
    xq -= sx * sq * inv;
    yq -= sy * sq * inv;
    qq -= sq * sq * inv;
    float det = xx * yy - xy * xy;
    if (det < 9.f * count * count) {
        return;
    }
    float du = (xq * yy - yq * xy) / det, dv = (yq * xx - xq * xy) / det;
    float q = (sq - sx * du - sy * dv) * inv;
    float error = (qq - xq * du - yq * dv) * inv;
    if (error > 6.25e-6f * q * q || q <= 0 || fabsf(q - sq * inv) > .028f * q) {
        return;
    }
    d[id] = 1 / q;
    provenance[id] = kPlanar;
}
