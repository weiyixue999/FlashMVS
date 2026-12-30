// Entry points used by wishmvs/backend.py. Every stage runs on the same stream.
#include "stereo.cuh"

namespace {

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

static_assert(sizeof(Buffers) == 8 * sizeof(void*));

// (-1, count) announces a completed cloud. (index, count) announces map batches.
using Ready = void (*)(int, int);
void build_pyramid(Context& mem, const Settings& cfg, const uchar3* bgr, float4* first,
                   float4* second) {
    const int count = cfg.pixels();
    // Reuse both future plane buffers while constructing the texture layers.
    auto gray = reinterpret_cast<unsigned char*>(first);
    auto half = reinterpret_cast<unsigned char*>(second);
    grayscale<<<(count + 255) / 256, 256>>>(bgr, gray, count);
    texture_levels(mem, cfg, gray, half);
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

extern "C" int wishmvs_run(const Settings& cfg, const Buffers& host, Ready ready, char* error) {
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
