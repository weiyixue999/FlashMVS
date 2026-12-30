// Entry points used by flashmvs/backend.py. Every stage runs on the same stream.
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

struct Buffers {
    const uchar3* bgr;
    const Camera* cameras;
    const float* seeds;
    const float* origin;
    float* depth;
    float* normal;
    unsigned char* support;
    Point* points;
};

static_assert(sizeof(Settings) == 56 && sizeof(Buffers) == 8 * sizeof(void*));

// (-1, count) announces a completed cloud. (index, count) announces map batches.
using Ready = void (*)(int, int);
const dim3 kThreads(16, 8);

void build_pyramid(Context& mem, const Settings& cfg, const uchar3* bgr, float4* first,
                   float4* second) {
    const int w = cfg.width, h = cfg.height, n = cfg.images, count = cfg.pixels();
    // Reuse both future plane buffers while constructing the texture layers.
    auto gray = reinterpret_cast<unsigned char*>(first);
    auto half = reinterpret_cast<unsigned char*>(second);
    grayscale<<<(count + 255) / 256, 256>>>(bgr, gray, count);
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

int fuse(Context& mem, const Settings& cfg, const Buffers& host, const Camera* cameras,
         const uchar3* bgr, const float4* planes, const float* depth, float* normal,
         const unsigned char* support) {
    VoxelGrid grid{host.origin[0],        host.origin[1],
                   host.origin[2],        cfg.voxel,
                   cfg.slots - 1,         mem.alloc<Voxel>(cfg.slots),
                   mem.alloc<unsigned>(2)};
    unsigned counts[2];
    CUDA_CHECK(cudaMemset(grid.tab, 0, sizeof(Voxel) * cfg.slots));
    CUDA_CHECK(cudaMemset(grid.count, 0, sizeof(counts)));
    estimate_normals<<<cfg.grid(), kThreads>>>(cameras, planes, depth, normal, support, cfg.width,
                                               cfg.height, grid);
    auto points = mem.alloc<Point>(cfg.capacity);
    emit_points<<<(cfg.slots + 255) / 256, 256>>>(
        grid, cameras, reinterpret_cast<const unsigned char*>(bgr), depth, normal, cfg.width,
        cfg.height, points, cfg.capacity);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(counts, grid.count, sizeof(counts), cudaMemcpyDeviceToHost));
    if (counts[1] || counts[0] > unsigned(cfg.capacity)) {
        throw std::runtime_error(
            "Voxel grid overflow. Increase --slots or --voxel-px. Lost samples: " +
            std::to_string(counts[1]));
    }
    CUDA_CHECK(cudaMemcpy(host.points, points, sizeof(Point) * counts[0], cudaMemcpyDeviceToHost));
    return int(counts[0]);
}

void download_maps(const Settings& cfg, const Buffers& host, const float* depth,
                   const float* normal, const unsigned char* support, Ready ready) {
    // Overlap CPU file writes with downloads of subsequent cameras.
    constexpr int batch_size = 8;
    for (int i = 0; i < cfg.images; i += batch_size) {
        const int num = std::min(cfg.images - i, batch_size);
        const size_t offset = size_t(i) * cfg.width * cfg.height;
        const size_t bytes = size_t(num) * cfg.width * cfg.height * sizeof(float);
        CUDA_CHECK(cudaMemcpy(host.depth + offset, depth + offset, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(host.normal + 3 * offset, normal + 3 * offset, 3 * bytes,
                              cudaMemcpyDeviceToHost));
        ready(i, num);
    }
    CUDA_CHECK(cudaMemcpy(host.support, support, cfg.pixels(), cudaMemcpyDeviceToHost));
}

} // namespace

extern "C" int init_device(int device) {
    const auto status = cudaSetDevice(device);
    return int(status == cudaSuccess ? cudaFree(nullptr) : status);
}

extern "C" int flashmvs_run(const Settings& cfg, const Buffers& host, Ready ready, char* error) {
    try {
        CUDA_CHECK(cudaSetDevice(cfg.device));
        if (cfg.images < 3 || cfg.images > 2048 || cfg.width < 32 || cfg.height < 32 ||
            cfg.width % 4 || cfg.height % 4 ||
            1LL * cfg.width * cfg.height * cfg.images >= (1LL << 30)) {
            throw std::runtime_error("Invalid scene size");
        }
        Context mem;
        auto colors = mem.load(host.bgr, cfg.pixels());
        auto cameras = mem.load(host.cameras, cfg.images);
        auto seeds = mem.load(host.seeds, cfg.pixels() / 16);
        auto planes = mem.alloc<float4>(cfg.pixels());
        auto scratch = mem.alloc<float4>(cfg.pixels());

        build_pyramid(mem, cfg, colors, planes, scratch);
        match(mem, cfg, cameras, seeds, planes, scratch);

        // Once matching finishes the second float4 buffer holds Z and three normal channels.
        auto depth = reinterpret_cast<float*>(scratch);
        auto normal = depth + cfg.pixels();
        auto support = mem.alloc<unsigned char>(cfg.pixels());
        verify_depth(cfg, mem.textures[0], cameras, planes, depth, normal, support);
        const int count = fuse(mem, cfg, host, cameras, colors, planes, depth, normal, support);
        ready(-1, count);
        download_maps(cfg, host, depth, normal, support, ready);
        return count;
    } catch (const std::exception& e) {
        std::snprintf(error, 1024, "%s", e.what());
        return -1;
    }
}
