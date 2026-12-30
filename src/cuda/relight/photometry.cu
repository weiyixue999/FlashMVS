// RGB ingest, sparse-track photometry and undistortion for the GLB-only path.
#include "../runtime.cuh"
#include "vectors.cuh"

namespace asset {
struct Batch {
    int w, h;
    const uchar3* rgb;
    DEVICE V3 at(int k, int x, int y) const {
        uchar3 a = rgb[(size_t(k) * h + max(0, min(y, h - 1))) * w + max(0, min(x, w - 1))];
        return vec(a.x, a.y, a.z) * (1.f / 255);
    }
    DEVICE V3 sample(int k, float x, float y) const {
        x -= .5f;
        y -= .5f;
        int a = __float2int_rd(x), b = __float2int_rd(y);
        float u = x - a, v = y - b;
        return (at(k, a, b) * (1 - u) + at(k, a + 1, b) * u) * (1 - v) +
               (at(k, a, b + 1) * (1 - u) + at(k, a + 1, b + 1) * u) * v;
    }
};
__global__ void gray(Batch im, int w, int h, U8* out) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (id >= w * h) {
        return;
    }
    float dx = float(im.w) / w, dy = float(im.h) / h;
    int x = id % w, y = id / w;
    V3 a;
    if (w == im.w && h == im.h) {
        a = im.at(i, x, y);
    } else {
        a = im.sample(i, dx * (x + .25f), dy * (y + .25f)) +
            im.sample(i, dx * (x + .75f), dy * (y + .25f)) +
            im.sample(i, dx * (x + .25f), dy * (y + .75f)) +
            im.sample(i, dx * (x + .75f), dy * (y + .75f));
        a *= .25f;
    }
    out[i * w * h + id] = pack8(dot(a, vec(.299f, .587f, .114f)));
}
__global__ void patches(Batch im, int n, const int* indices, const float2* xy, float sx, float sy,
                        V3* out) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) {
        return;
    }
    float2 uv = xy[j];
    int k = indices[j];
    float x = uv.x * sx, y = uv.y * sy;
    V3 q = v3(0.f);
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            q += im.sample(k, x + dx * sx, y + dy * sy);
        }
    }
    out[j] = q * (1.f / 9);
}
__global__ void rectify(Batch im, const int* ids, const float* parameters, U8* out) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    int wh = im.w * im.h;
    if (j >= wh) {
        return;
    }
    const float* p = parameters + 9 * i;
    const int k = ids[i];
    float x = j % im.w + .5f, y = j / im.w + .5f;
    V3 rgb;
    if (p[4] != 0.f || p[5] != 1.f) {
        float u = (x - im.w * .5f) / p[5], v = (y - im.h * .5f) / p[5];
        float factor = 1.f + p[4] * (u * u / (p[0] * p[0]) + v * v / (p[1] * p[1]));
        rgb = im.sample(k, p[2] + u * factor, p[3] + v * factor);
    } else {
        rgb = im.at(k, j % im.w, j / im.w);
    }
    // Per-channel gains are fitted in log camera response on matched
    // diffuse patches. Do not tone map the image a second time here.
    rgb = rgb * vec(p[6], p[7], p[8]);
    U8* d = out + 3ull * i * wh + j;
    d[0] = pack8(rgb.x);
    d[wh] = pack8(rgb.y);
    d[wh * 2] = pack8(rgb.z);
}
} // namespace asset
extern "C" int photo_gray(int n, int W, int H, const uchar3* src, int w, int h, U8* gray,
                          char* err) {
    try {
        asset::gray<<<dim3((w * h + 255) / 256, n), 256>>>({W, H, src}, w, h, gray);
        CUDA_CHECK(cudaGetLastError());
        return 0;
    }
    FAILED
}
extern "C" int photo_patches(int W, int H, const uchar3* src, int n, const int* indices,
                             const float2* xy, float sx, float sy, V3* out, char* err) {
    try {
        asset::patches<<<(n + 255) / 256, 256>>>({W, H, src}, n, indices, xy, sx, sy, out);
        CUDA_CHECK(cudaGetLastError());
        return 0;
    }
    FAILED
}
extern "C" int photo_rectify(int n, int W, int H, const uchar3* src, const int* ids, const float* p,
                             U8* out, char* err) {
    try {
        asset::rectify<<<dim3((W * H + 255) / 256, n), 256>>>({W, H, src}, ids, p, out);
        CUDA_CHECK(cudaGetLastError());
        return 0;
    }
    FAILED
}
