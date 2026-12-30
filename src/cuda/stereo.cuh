#pragma once

#include "runtime.cuh"
#include "pyramid.cuh"
#include "patchmatch.cuh"
#include "consistency.cuh"
#include "fusion.cuh"

#include <algorithm>
#include <cstdio>

namespace {

// Keep the field order in sync with the ctypes records in backend.py.
struct Settings {
    int device, images, width, height;
    int views, extra_rounds, min_views, completion;
    int slots, capacity;
    float voxel, ncc, relative, reprojection;

    int pixels() const {
        return width * height * images;
    }
    dim3 grid(int scale = 1) const {
        return dim3((width / scale + 15) / 16, (height / scale + 7) / 8, images);
    }
};

static_assert(sizeof(Settings) == 56);

const dim3 kThreads(16, 8);

void texture_levels(Context& mem, const Settings& cfg, unsigned char* gray, unsigned char* half) {
    const int w = cfg.width, h = cfg.height, n = cfg.images, count = cfg.pixels();
    mem.texture(0, gray, w, h, n);
    downsample<<<(count / 4 + 255) / 256, 256>>>(gray, half, w / 2, count / 4);
    mem.texture(1, half, w / 2, h / 2, n);
    downsample<<<(count / 16 + 255) / 256, 256>>>(half, gray, w / 4, count / 16);
    mem.texture(2, gray, w / 4, h / 4, n);
}

void match(const Context& mem, const Settings& cfg, const Camera* cameras, const float* seeds,
           float4*& planes, float4*& scratch) {
    constexpr int rounds[] = {2, 3, 5};
    for (int level = 2; level >= 0; --level) {
        const int scale = 1 << level;
        for (int i = 0; i < rounds[level] + cfg.extra_rounds; ++i) {
            const int span = level == 2 && i == 1 ? 4 : (level == 2 && i == 2 ? 2 : 1);
            patch_match<<<cfg.grid(scale), kThreads>>>(
                mem.textures[level], cameras, seeds, planes, scratch, cfg.width / scale,
                cfg.height / scale, scale, i, span, cfg.views);
            std::swap(planes, scratch);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

void verify_depth(const Settings& cfg, Texture texture, const Camera* cameras, const float4* planes,
                  float* depth, float* scratch, unsigned char* support) {
    const int w = cfg.width, h = cfg.height;
    check_consistency<<<cfg.grid(), kThreads>>>(cameras, planes, depth, support, w, h, cfg.ncc,
                                                cfg.relative, cfg.reprojection, cfg.min_views);
    if (!cfg.completion) {
        return;
    }
    // The future normal map has room for a separate recovered depth and guide.
    // Reads from the original depths are immutable throughout both passes.
    auto guide = reinterpret_cast<int*>(scratch + cfg.pixels());
    const size_t bytes = sizeof(float) * cfg.pixels();
    CUDA_CHECK(cudaMemset(guide, 0x7f, bytes));
    scatter_depth<<<cfg.grid(), kThreads>>>(cameras, depth, guide, w, h);
    recover_depth<<<cfg.grid(), kThreads>>>(
        texture, cameras, planes, depth, guide, scratch, support, w, h, fminf(cfg.relative, .012f),
        fminf(cfg.reprojection, 1.1f), std::max(2, cfg.min_views));
    if (cfg.completion == 2) {
        fit_planes<<<cfg.grid(), kThreads>>>(cameras, scratch, depth, support, w, h);
    } else {
        CUDA_CHECK(cudaMemcpy(depth, scratch, bytes, cudaMemcpyDeviceToDevice));
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace
