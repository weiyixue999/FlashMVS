#pragma once

#include "camera.cuh"

// The key packs three signed voxel coordinates. The rank packs support,
// correlation and the source pixel id, so atomicMax chooses one sample.
struct Voxel {
    UInt64 key, rank;
};
struct VoxelGrid {
    float x, y, z, voxel;
    int mask;
    Voxel* tab;
    unsigned* count;
};
DEVICE void insert_voxel(VoxelGrid g, float3 xyz, unsigned id, unsigned score) {
    int x = __float2int_rn((xyz.x - g.x) / g.voxel);
    int y = __float2int_rn((xyz.y - g.y) / g.voxel);
    int z = __float2int_rn((xyz.z - g.z) / g.voxel);
    if (x <= -1048576 || y <= -1048576 || z <= -1048576 || x >= 1048576 || y >= 1048576 ||
        z >= 1048576) {
        atomicAdd(g.count + 1, 1);
        return;
    }
    UInt64 key = (UInt64(x + 1048576) << 42) | (UInt64(y + 1048576) << 21) | UInt64(z + 1048576);
    unsigned hash = mix32(unsigned(key) ^ mix32(unsigned(key >> 32)));
    for (int l = 0; l < 96; l++) {
        Voxel* e = g.tab + ((hash + l * ((hash >> 16) | 1u)) & g.mask);
        UInt64 prev = atomicCAS(&e->key, 0ULL, key);
        if (!prev || prev == key) {
            atomicMax(&e->rank, (UInt64(score) << 32) | id);
            return;
        }
    }
    atomicAdd(g.count + 1, 1);
}

// Refit the local inverse-depth plane on validated samples. Reject steps
// across depth discontinuities. Fall back to the photometric normal.
__global__ void estimate_normals(const Camera* cams, const float4* p, const float* d, float* nrm,
                                 const unsigned char* support, int w, int h, VoxelGrid grid) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y,
        i = blockIdx.z;
    if (x >= w || y >= h) {
        return;
    }
    const Camera& c = cams[i];
    int id = (i * h + y) * w + x, wh = w * h;
    float z = d[id], u = x + .5f, v = y + .5f;
    float* dst = nrm + 3ull * i * wh + y * w + x;
    if (z <= 0) {
        dst[0] = dst[wh] = dst[2 * wh] = 0;
        return;
    }
    float xx = 0, xy = 0, yy = 0, xz = 0, yz = 0;
    float q = 1 / z;
    for (int a = -4; a <= 4; a++) {
        for (int b = -4; b <= 4; b++) {
            if ((unsigned)(x + a) >= (unsigned)w || (unsigned)(y + b) >= (unsigned)h) {
                continue;
            }
            float dep = d[id + a + b * w];
            if (fabsf(dep - z) > .018f * z) {
                continue;
            }
            float dz = 1 / dep - q;
            xx += a * a;
            xy += a * b;
            yy += b * b;
            xz += a * dz;
            yz += b * dz;
        }
    }
    float det = xx * yy - xy * xy;
    float dx = det > 16 ? (yy * xz - xy * yz) / det : p[id].y;
    float dy = det > 16 ? (xx * yz - xy * xz) / det : p[id].z;
    float nx = -dx * c.fx, ny = -dy * c.fy, nz = -q + (u - c.cx) * dx + (v - c.cy) * dy;
    float m = rsqrtf(nx * nx + ny * ny + nz * nz);
    dst[0] = nx * m;
    dst[wh] = ny * m;
    dst[2 * wh] = nz * m;
    if (!grid.tab || support[id] == kPlanar) {
        return;
    }
    unsigned quality = support[id] * 10000 + unsigned(clamp_score(p[id].w, 0.f, 1.f) * 9000);
    insert_voxel(grid, unproject(c, u, v, z), id, quality);
}

// Matches the binary vertex layout in formats.py.
#pragma pack(push, 1)
struct Point {
    float x, y, z, nx, ny, nz;
    unsigned char r, g, b;
};
#pragma pack(pop)
static_assert(sizeof(Point) == 27);
__global__ void emit_points(VoxelGrid grid, const Camera* cams, const unsigned char* color,
                            const float* d, const float* normal_map, int w, int h, Point* out,
                            int capacity) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a > grid.mask || grid.tab[a].key == 0) {
        return;
    }
    unsigned j = atomicAdd(grid.count, 1);
    if (j >= unsigned(capacity)) {
        return;
    }
    int id = int(grid.tab[a].rank & 0xffffffffu), wh = w * h, i = id / wh, x = id % w,
        y = (id % wh) / w;
    const Camera& c = cams[i];
    float3 pos = unproject(c, x + .5f, y + .5f, d[id]);
    const float* n = normal_map + 3ull * i * wh + y * w + x;
    float3 N = rotate_transpose(c.R, make_float3(*n, n[wh], n[2 * wh]));
    size_t k = 3ull * id;
    out[j] = Point{pos.x, pos.y, pos.z, N.x, N.y, N.z, color[k + 2], color[k + 1], color[k]};
}
