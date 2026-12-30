// Run the same stereo kernels as dense MVS directly on the GPU photo batch.
// RGB, tracks, depth, normals, and confidence stay on device through meshing.
#include "../stereo.cuh"
#include "vectors.cuh"

namespace {
// Area approximation: sample four quadrants in the original RGB image.
__global__ void luminance(Photos im, int w, int h, U8* gray) {
    int p = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (p >= w * h) {
        return;
    }
    float sx = float(im.w) / w, sy = float(im.h) / h;
    int x = p % w, y = p / w;
    V3 rgb = im.fetch(i, (x + .25f) * sx, (y + .25f) * sy) +
             im.fetch(i, (x + .75f) * sx, (y + .25f) * sy) +
             im.fetch(i, (x + .25f) * sx, (y + .75f) * sy) +
             im.fetch(i, (x + .75f) * sx, (y + .75f) * sy);
    gray[i * w * h + p] = pack8(dot(rgb, vec(.299f, .587f, .114f)) * .25f);
}
__global__ void project_tracks(const Camera* cams, const V3* X, const int* img, const int* tid,
                               int count, int w, int h, float* Z) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count) {
        return;
    }
    int i = img[p];
    auto& c = cams[i];
    V3 a = at(c, X[tid[p]]);
    if (!(a.z > 0)) {
        return;
    }
    float q = 1 / a.z;
    int x = __float2int_rd((a.x * q * c.fx + c.cx) * .25f),
        y = __float2int_rd((a.y * q * c.fy + c.cy) * .25f);
    if ((unsigned)x < unsigned(w) && (unsigned)y < unsigned(h) && q >= c.min_inverse_depth &&
        q <= c.max_inverse_depth) {
        atomicMax((int*)(Z + (i * h + y) * w + x), __float_as_int(q));
    }
}
// Jump flooding on each quarter-resolution grid. Coordinates fit in 16 bits/axis.
__global__ void nearest_seed(const float* seed, const int* input, int* out, int w, int h,
                             int stride) {
    int id = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (id >= w * h) {
        return;
    }
    int x = id % w, y = id / w, off = i * w * h, ans = -1, score = INT_MAX;
    for (int j = -1; j <= 1; ++j) {
        for (int k = -1; k <= 1; ++k) {
            int u = x + k * stride, v = y + j * stride;
            if ((unsigned)u >= unsigned(w) || (unsigned)v >= unsigned(h)) {
                continue;
            }
            int p = off + v * w + u;
            int z = input ? input[p] : (seed[p] > 0 ? (v << 16) | u : -1);
            if (z == -1) {
                continue;
            }
            int dx = (z & 65535) - x, dy = (z >> 16) - y;
            int d = dx * dx + dy * dy;
            if (d < score) {
                ans = z;
                score = d;
            }
        }
    }
    out[off + id] = ans;
}
__global__ void read_seed(const Camera* cams, const float* Z, int w, int h, const int* idx,
                          float* out) {
    int p = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (p >= w * h) {
        return;
    }
    int j = idx[i * w * h + p];
    out[i * w * h + p] = j == -1 ? sqrtf(cams[i].min_inverse_depth * cams[i].max_inverse_depth)
                                 : Z[i * w * h + (j >> 16) * w + (j & 65535)];
}
} // namespace

extern "C" int shared_mvs(int n, int w, int h, int W, int H, const U8* rgb, const Camera* c,
                          const V3* X, const int* im, const int* tid, int nt, int src, int extra,
                          int least, int recover, float score, float rel, float reproj, float* d,
                          float* norm, U8* support, float4* a, float4* b, char* err) {
    try {
        const Settings cfg{0, n, w, h, src, extra, least, recover, 0, 0, 0.f, score, rel, reproj};
        Context mem;
        auto g0 = reinterpret_cast<U8*>(a), g1 = reinterpret_cast<U8*>(b);
        luminance<<<dim3((w * h + 255) / 256, n), 256>>>({rgb, W, H}, w, h, g0);
        texture_levels(mem, cfg, g0, g1);
        const int count = cfg.pixels();
        // Scratch is overwritten by the final depth/normal pass.
        CUDA_CHECK(cudaMemset(d, 0, sizeof(float) * count / 16));
        project_tracks<<<(nt + 255) / 256, 256>>>(c, X, im, tid, nt, w / 4, h / 4, d);
        int *aa = (int*)norm, *bb = aa + count / 16;
        dim3 gs((w * h / 16 + 255) / 256, n);
        bool init = true;
        for (int s : {1, 2, 4, 8, 16, 32, 16, 8, 4, 2, 1}) {
            nearest_seed<<<gs, 256>>>(d, init ? nullptr : aa, bb, w / 4, h / 4, s);
            std::swap(aa, bb);
            init = false;
        }
        float* seeds = norm + count;
        read_seed<<<gs, 256>>>(c, d, w / 4, h / 4, aa, seeds);
        match(mem, cfg, c, seeds, a, b);
        verify_depth(cfg, mem.textures[0], c, a, d, norm, support);
        estimate_normals<<<cfg.grid(), kThreads>>>(c, a, d, norm, support, w, h, {});
        FINISH;
    }
    FAILED
}
