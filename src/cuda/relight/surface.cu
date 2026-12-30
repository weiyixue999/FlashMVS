#include "vectors.cuh"

// Sparse, projective TSDF with a radially contracted domain. A tile contains
// 8^3 distance samples. Its visibility mask is built from validated MVS rays.
namespace surface {
constexpr int T = 512;
struct Lattice {
    V3 origin;
    float radius, spacing;
    int dim, words;
    int* index;
    unsigned* mask;
    int* active;
    DEVICE V3 grid(V3 p) const {
        V3 d = p - origin;
        return d * (2.f / (1.f + sqrtf(1.f + sq(d) / (radius * radius))) / spacing) + v3(4.f * dim);
    }
    DEVICE V3 worldp(V3 g, float& pitch) const {
        V3 a = (g - v3(4.f * dim)) * spacing;
        float t = sq(a) * (.25f / (radius * radius));
        float scale = 1.f / fmaxf(1 - t, .0001f);
        pitch = spacing * scale * cbrtf((1 + t) * scale);
        return origin + scale * a;
    }
    DEVICE int key(int x, int y, int z) const {
        return ((z >> 3) * dim + (y >> 3)) * dim + (x >> 3);
    }
    DEVICE int offset(int x, int y, int z) const {
        return ((z & 7) << 6) | ((y & 7) << 3) | (x & 7);
    }
    DEVICE int idx(int x, int y, int z) const {
        if (unsigned(x) >= unsigned(8 * dim) || unsigned(y) >= unsigned(8 * dim) ||
            unsigned(z) >= unsigned(8 * dim)) {
            return -1;
        }
        int k = index[key(x, y, z)];
        return k < 0 ? -1 : k * T + offset(x, y, z);
    }
    DEVICE int3 xyz(int b, int p) const {
        int a = active[b];
        return make_int3((a % dim) * 8 + (p & 7), (a / dim % dim) * 8 + ((p >> 3) & 7),
                         (a / dim / dim) * 8 + (p >> 6));
    }
};

__global__ void mark(Scene s, Lattice g, int minconf, int halo) {
    int p = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (p >= s.w * s.h) {
        return;
    }
    int j = i * s.w * s.h + p;
    int k = s.support[j];
    if (k < minconf || k == 255) {
        return;
    }
    V3 a = g.grid(s.pos(i, p, s.z[j]));
    if (a.x < 9 || a.y < 9 || a.z < 9 || a.x >= 8 * g.dim - 9 || a.y >= 8 * g.dim - 9 ||
        a.z >= 8 * g.dim - 9) {
        return;
    }
    int key = g.key(int(a.x), int(a.y), int(a.z));
    atomicOr(&g.mask[key * g.words + (i >> 5)], 1u << (i & 31));
    // The TSDF stencil straddles block boundaries. Advertise the same view to
    // adjacent blocks when the supporting depth falls close to a block wall.
    if (halo) {
        int x = int(a.x), y = int(a.y), z = int(a.z);
        int dx = (x & 7) < halo ? -1 : ((x & 7) >= 8 - halo ? 1 : 0);
        int dy = (y & 7) < halo ? -1 : ((y & 7) >= 8 - halo ? 1 : 0);
        int dz = (z & 7) < halo ? -1 : ((z & 7) >= 8 - halo ? 1 : 0);
        if (dx) {
            atomicOr(&g.mask[(key + dx) * g.words + (i >> 5)], 1u << (i & 31));
        }
        if (dy) {
            atomicOr(&g.mask[(key + dy * g.dim) * g.words + (i >> 5)], 1u << (i & 31));
        }
        if (dz) {
            atomicOr(&g.mask[(key + dz * g.dim * g.dim) * g.words + (i >> 5)], 1u << (i & 31));
        }
    }
}
__global__ void select(Lattice g, int* total) {
    int key = blockIdx.x * blockDim.x + threadIdx.x;
    if (key >= g.dim * g.dim * g.dim) {
        return;
    }
    unsigned cnt = 0;
    for (int w = 0; w < g.words; ++w) {
        cnt += __popc(g.mask[key * g.words + w]);
    }
    if (cnt < 1) {
        g.index[key] = -1;
        return;
    }
    int b = atomicAdd(total, 1);
    g.index[key] = b;
    g.active[b] = key;
}
struct Sample {
    float tsdf;
    int view;
};
// Select regularly spaced visible observations, not a global set of cameras.
// Every voxel in a block reuses the same small list.
__global__ void integrate(Scene s, Lattice g, Sample* vol, int nviews, float trunc,
                          float minweight) {
    int b = blockIdx.x, tid = threadIdx.x;
    __shared__ int seen[2048];
    __shared__ int size;
    if (!tid) {
        int key = g.active[b];
        int n = 0;
        for (int w = 0; w < g.words; ++w) {
            unsigned m = g.mask[key * g.words + w];
            while (m) {
                seen[n++] = w * 32 + __ffs(m) - 1;
                m &= (m - 1);
            }
        }
        size = n;
    }
    __syncthreads();
    int3 a = g.xyz(b, tid);
    float pitch;
    V3 p = g.worldp(vec(a.x, a.y, a.z), pitch);
    float sum = 0, wgt = 0, free = 0, rank = 0;
    int best = -1, take = min(size, nviews);
    float band = trunc * pitch;
    for (int k = 0; k < take; ++k) {
        int i = seen[((2 * k + 1) * size) / (2 * take)];
        const Camera& c = s.cams[i];
        V3 v = at(c, p);
        if (!(v.z > 0)) {
            continue;
        }
        float u = c.fx * v.x / v.z + c.cx, t = c.fy * v.y / v.z + c.cy;
        if (u < 0 || t < 0 || u >= s.w || t >= s.h) {
            continue;
        }
        int q = int(t) * s.w + int(u), j = i * s.w * s.h + q;
        float d = s.z[j];
        int sup = s.support[j];
        if (d <= 0 || sup == 255) {
            continue;
        }
        float dist = d - v.z;
        if (dist < -band) {
            continue;
        }
        float conf = (sup == 1 ? .27f : fminf(sup * .14f, 1.f));
        if (dist > band) {
            free += conf;
            continue;
        }
        V3 n = s.normal(i, q);
        float facing = clamp_score(-dot(n, v) / v.z, .15f, 1.4f);
        // Point-to-plane correction evaluated at the exact subpixel position.
        float corr = d * ((u - int(u) - .5f) * n.x / c.fx + (t - int(t) - .5f) * n.y / c.fy);
        float z = clamp_score(dist * facing + corr, -band, band) / band;
        float w = conf * (.25f + .75f * facing) * (1.f - .7f * fabsf(z));
        sum += w * z;
        wgt += w;
        float r = w / (d * (.3f + fabsf(z)));
        if (r > rank) {
            rank = r;
            best = i;
        }
    }
    float d = (wgt >= minweight && wgt >= .10f * free)
                  ? (sum + fminf(.20f * wgt, .035f * free)) / (wgt + 1.e-7f)
                  : (free > 2.f + 10.f * wgt ? 3.f : 2.f);
    vol[b * T + tid] = {d, best};
}
// Interpolate a missing TSDF sample only between opposite valid neighbors.
// Never extend into voxels with strong free-space evidence. The reconstruction
// of the per-image depth maps is untouched by this surface-only option.
__global__ void bridge(Lattice g, const Sample* in, Sample* out, int pass) {
    int b = blockIdx.x, tid = threadIdx.x, id = b * T + tid;
    Sample s = in[id];
    out[id] = s;
    if (s.tsdf != 2.f) {
        return;
    }
    int3 a = g.xyz(b, tid);
    if (a.x == 0 || a.y == 0 || a.z == 0 || a.x >= g.dim * 8 - 1 || a.y >= g.dim * 8 - 1 ||
        a.z >= g.dim * 8 - 1) {
        return;
    }
    float sum = 0, total = 0, peak = 1.f;
    int count = 0, ref = -1;
    for (int i = 0; i < 13; i++) {
        int x = i % 3 - 1, y = i / 3 % 3 - 1, z = i / 9 - 1;
        int p = g.idx(a.x + x, a.y + y, a.z + z), q = g.idx(a.x - x, a.y - y, a.z - z);
        if (p < 0 || q < 0) {
            continue;
        }
        Sample u = in[p], v = in[q];
        if (u.tsdf > 1.5f || v.tsdf > 1.5f || fabsf(u.tsdf - v.tsdf) > 1.15f) {
            continue;
        }
        float w = 1.f / (x * x + y * y + z * z);
        sum += .5f * w * (u.tsdf + v.tsdf);
        total += w;
        if (fabsf(u.tsdf) < peak) {
            ref = u.view;
            peak = fabsf(u.tsdf);
        }
        if (fabsf(v.tsdf) < peak) {
            ref = v.view;
            peak = fabsf(v.tsdf);
        }
        count++;
    }
    if (ref >= 0 && count >= (pass == 0 ? 2 : 1)) {
        out[id] = {sum / total, ref};
    }
}
struct Vertex {
    V3 x;
    int view;
    int key;
    int edges;
};
DEVICE bool crossing(float a, float b) {
    return a < 1.5f && b < 1.5f && ((a < 0) != (b < 0));
}
DEVICE void edge(V3& off, int& count, int i, int j, float a, float b) {
    if (crossing(a, b)) {
        float t = clamp_score(a / (a - b), .02f, .98f);
        off += vec(i & 1, (i >> 1) & 1, i >> 2) +
               vec((j - i) & 1, ((j - i) >> 1) & 1, (j - i) >> 2) * t;
        count++;
    }
}
// Dual surface nets. Open boundaries are retained at unsupported voxels.
__global__ void extract(Lattice g, const Sample* vol, int* labels, Vertex* v, int* count, int cap) {
    int b = blockIdx.x, tid = threadIdx.x, id = b * T + tid;
    int3 p = g.xyz(b, tid);
    float f[8];
    int view = -1;
    float closest = 1.5f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int j = g.idx(p.x + (k & 1), p.y + ((k >> 1) & 1), p.z + (k >> 2));
        Sample s = j < 0 ? Sample{2.f, -1} : vol[j];
        f[k] = s.tsdf;
        if (fabsf(s.tsdf) < closest) {
            closest = fabsf(s.tsdf);
            view = s.view;
        }
    }
    V3 offset = v3(0.f);
    int num = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (!(k & 1)) {
            edge(offset, num, k, k + 1, f[k], f[k + 1]);
        }
        if (!(k & 2)) {
            edge(offset, num, k, k + 2, f[k], f[k + 2]);
        }
        if (!(k & 4)) {
            edge(offset, num, k, k + 4, f[k], f[k + 4]);
        }
    }
    int label = -1;
    if (num > 0) {
        label = atomicAdd(count, 1);
        if (label < cap) {
            float pitch;
            V3 pos = g.worldp(vec(p.x, p.y, p.z) + offset / float(num), pitch);
            int mask = int(crossing(f[0], f[1])) + 2 * int(crossing(f[0], f[2])) +
                       4 * int(crossing(f[0], f[4])) + 8 * int(f[0] > 0);
            v[label] = {pos, view, id, mask};
        }
    }
    labels[id] = label;
}
DEVICE int label(Lattice g, const int* labels, int x, int y, int z) {
    int id = g.idx(x, y, z);
    return id < 0 ? -1 : labels[id];
}
DEVICE void make_quad(int a, int b, int c, int d, bool reverse, int3* faces, int* count, int cap,
                      const Vertex* pts) {
    if (b < 0 || c < 0 || d < 0) {
        return;
    }
    int f = atomicAdd(count, 2);
    if (f + 1 >= cap) {
        return;
    }
    if (reverse) {
        int tmp = d;
        d = b;
        b = tmp;
    }
    if (sq(pts[a].x - pts[c].x) < sq(pts[b].x - pts[d].x)) {
        faces[f] = make_int3(a, b, c);
        faces[f + 1] = make_int3(a, c, d);
    } else {
        faces[f] = make_int3(a, b, d);
        faces[f + 1] = make_int3(b, c, d);
    }
}
__global__ void connect(Lattice g, const int* labels, const Vertex* v, int num, int3* faces,
                        int* count, int cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num) {
        return;
    }
    Vertex u = v[i];
    int3 p = g.xyz(u.key / T, u.key % T);
    int x = p.x, y = p.y, z = p.z;
    int a = label(g, labels, x - 1, y, z), b = label(g, labels, x, y - 1, z),
        c = label(g, labels, x, y, z - 1);
    bool rev = (u.edges & 8) != 0;
    if (u.edges & 1) {
        make_quad(i, b, label(g, labels, x, y - 1, z - 1), c, rev, faces, count, cap, v);
    }
    if (u.edges & 2) {
        make_quad(i, c, label(g, labels, x - 1, y, z - 1), a, rev, faces, count, cap, v);
    }
    if (u.edges & 4) {
        make_quad(i, a, label(g, labels, x - 1, y - 1, z), b, rev, faces, count, cap, v);
    }
}
DEVICE int find(int* links, int i) {
    int j;
    while ((j = atomicAdd(links + i, 0)) != i) {
        i = j;
    }
    return i;
}
DEVICE void merge(int* links, int a, int b) {
    for (;;) {
        a = find(links, a);
        b = find(links, b);
        if (a == b) {
            return;
        }
        int hi = max(a, b), lo = min(a, b);
        int old = atomicMin(links + hi, lo);
        if (old == hi) {
            return;
        }
        a = old;
        b = lo;
    }
}
__global__ void components(int* parent, const int3* tri, int nf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf) {
        return;
    }
    int3 a = tri[i];
    merge(parent, a.x, a.y);
    merge(parent, a.y, a.z);
}
__global__ void sizes(int* parent, int* n, int nv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nv) {
        int head = find(parent, i);
        atomicExch(parent + i, head);
        atomicAdd(n + head, 1);
    }
}
__global__ void filter(int* parent, const int* size, Vertex* v, int* num, int m, int nv,
                       V3* positions, int* id) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nv) {
        return;
    }
    if (size[parent[i]] < m) {
        parent[i] = -1;
        return;
    }
    int j = atomicAdd(num, 1);
    positions[j] = v[i].x;
    id[j] = v[i].view;
    parent[i] = j;
}
__global__ void filter_tris(const int* index, const int3* f, int nf, int3* tri, int* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf) {
        return;
    }
    int3 a = f[i];
    if (index[a.x] < 0) {
        return;
    }
    tri[atomicAdd(out, 1)] = make_int3(index[a.x], index[a.y], index[a.z]);
}
DEVICE void add(V3* a, V3 b) {
    atomicAdd(&a->x, b.x);
    atomicAdd(&a->y, b.y);
    atomicAdd(&a->z, b.z);
}
__global__ void reduce_faces(const V3* x, const int3* f, int nf, V3* avg, float* degree,
                             V3* normals) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf) {
        return;
    }
    int3 a = f[i];
    V3 p = x[a.x], q = x[a.y], r = x[a.z];
    if (normals) {
        V3 u = cross(q - p, r - p);
        add(normals + a.x, u);
        add(normals + a.y, u);
        add(normals + a.z, u);
    }
    if (avg) {
        add(avg + a.x, q + r);
        add(avg + a.y, p + r);
        add(avg + a.z, p + q);
        atomicAdd(degree + a.x, 2.f);
        atomicAdd(degree + a.y, 2.f);
        atomicAdd(degree + a.z, 2.f);
    }
}
__global__ void smooth(V3* x, int nv, const V3* avg, const float* degree, float rate) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nv && degree[i] > .5f) {
        x[i] += (avg[i] / degree[i] - x[i]) * (degree[i] < 5 ? rate * .30f : rate);
    }
}
__global__ void paint(Scene s, int nv, const V3* pos, const int* cam, V3* normals, uchar3* color) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nv) {
        return;
    }
    V3 p = pos[i], normal = unit(normals[i]);
    int ref = cam[i];
    if (!(sq(normal) > .999f)) {
        normal = unit(center(s.cams[ref]) - p);
    }
    normals[i] = normal;
    V3 sum = v3(0.f), best = v3(0.f);
    float mass = 0, peak = 0;
    for (int k = -1; k < kMaxNeighbors; ++k) {
        int j = k < 0 ? ref : int(s.cams[ref].neighbors[k].index);
        if (j < 0) {
            break;
        }
        const Camera& c = s.cams[j];
        V3 q = at(c, p);
        if (q.z <= 0) {
            continue;
        }
        float u = c.fx * q.x / q.z + c.cx, v = c.fy * q.y / q.z + c.cy;
        if (u < 0 || u >= s.w || v < 0 || v >= s.h) {
            continue;
        }
        int id = j * s.w * s.h + int(v) * s.w + int(u);
        float err = fabsf(s.z[id] - q.z) / q.z;
        if (k >= 0 && (err > .022f || s.support[id] == 255 || s.support[id] == 0)) {
            continue;
        }
        float cos = sat(dot(normal, unit(center(c) - p)));
        float w = (.1f + cos * cos) * (.25f + sat(s.support[id] * .13f)) /
                  ((1.f + 25000.f * err * err) * q.z * q.z);
        if (k < 0) {
            w = fmaxf(w, 1e-6f);
        }
        V3 c0 = s.color(j, u, v);
        sum += w * c0;
        mass += w;
        if (w > peak) {
            peak = w;
            best = c0;
        }
    }
    V3 a = .7f * sum / fmaxf(mass, 1.e-20f) + .3f * best;
    color[i] = make_uchar3(pack8(a.x), pack8(a.y), pack8(a.z));
}
} // namespace surface
extern "C" int mesh_tiles(int n, int w, int h, const Camera* c, const float* z, const U8* support,
                          float x, float y, float z0, float radius, float step, int dim, int* index,
                          unsigned* mask, int* active, int* count, int minconf, int halo,
                          char* err) {
    try {
        using namespace surface;
        Lattice g{{x, y, z0}, radius, step, dim, (n + 31) / 32, index, mask, active};
        Scene s{{}, c, z, nullptr, support, n, w, h};
        mark<<<dim3((w * h + 255) / 256, n), 256>>>(s, g, minconf, halo);
        select<<<(dim * dim * dim + 255) / 256, 256>>>(g, count);
        FINISH;
    }
    FAILED
}
extern "C" int mesh_tsdf(int n, int w, int h, const Camera* c, const float* z, const float* norm,
                         const U8* support, float x, float y, float z0, float radius, float step,
                         int dim, int* index, unsigned* mask, int* active, int nb,
                         surface::Sample* vol, int* labels, surface::Vertex* v, int* count, int cap,
                         int views, float trunc, float need, int steps, surface::Sample* temp,
                         char* err) {
    try {
        using namespace surface;
        Lattice g{{x, y, z0}, radius, step, dim, (n + 31) / 32, index, mask, active};
        Scene s{{}, c, z, norm, support, n, w, h};
        integrate<<<nb, T>>>(s, g, vol, views, trunc, need);
        for (int i = 0; i < steps; i++) {
            bridge<<<nb, T>>>(g, vol, temp, i);
            std::swap(vol, temp);
        }
        extract<<<nb, T>>>(g, vol, labels, v, count, cap);
        FINISH;
    }
    FAILED
}
extern "C" int mesh_topology(int dim, int* index, int* active, const int* labels,
                             const surface::Vertex* v, int nv, int3* tri, int* total, int cap,
                             char* err) {
    try {
        using namespace surface;
        Lattice g{{}, 0, 0, dim, 0, index, nullptr, active};
        connect<<<(nv + 255) / 256, 256>>>(g, labels, v, nv, tri, total, cap);
        FINISH;
    }
    FAILED
}
extern "C" int mesh_filter(surface::Vertex* v, int nv, const int3* faces, int nf, int* parent,
                           int* hist, int m, V3* x, int* views, int3* tri, int* num, char* err) {
    try {
        using namespace surface;
        components<<<(nf + 255) / 256, 256>>>(parent, faces, nf);
        sizes<<<(nv + 255) / 256, 256>>>(parent, hist, nv);
        filter<<<(nv + 255) / 256, 256>>>(parent, hist, v, num, m, nv, x, views);
        filter_tris<<<(nf + 255) / 256, 256>>>(parent, faces, nf, tri, num + 1);
        FINISH;
    }
    FAILED
}
extern "C" int mesh_finish(int n, int w, int h, int W, int H, const U8* rgb, const Camera* c,
                           const float* z, const U8* sup, V3* x, int nv, const int3* faces, int nf,
                           int* view, V3* avg, float* degree, V3* normals, uchar3* colors,
                           int rounds, char* err) {
    try {
        using namespace surface;
        for (int k = 0; k < rounds; ++k) {
            CUDA_CHECK(cudaMemset(avg, 0, nv * sizeof(V3)));
            CUDA_CHECK(cudaMemset(degree, 0, nv * sizeof(float)));
            reduce_faces<<<(nf + 255) / 256, 256>>>(x, faces, nf, avg, degree, nullptr);
            smooth<<<(nv + 255) / 256, 256>>>(x, nv, avg, degree, (k % 3 == 2) ? -.39f : .66f);
        }
        reduce_faces<<<(nf + 255) / 256, 256>>>(x, faces, nf, nullptr, nullptr, normals);
        paint<<<(nv + 255) / 256, 256>>>({{rgb, W, H}, c, z, nullptr, sup, n, w, h}, nv, x, view,
                                         normals, colors);
        FINISH;
    }
    FAILED
}

// Use face counts here to match the CPU clean_soup path. A component with
// a handful of disconnected triangles can consume a full UV chart otherwise.
namespace surface {
__global__ void face_counts(int* parent, int* count, const int3* f, int nf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf) {
        return;
    }
    int k = find(parent, f[i].x);
    atomicExch(parent + f[i].x, k);
    atomicAdd(count + k, 1);
}
__global__ void keep_faces(int* parent, const int* count, int limit, const int3* f, int nf,
                           U8* valid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nf) {
        valid[i] = count[parent[f[i].x]] >= limit;
    }
}
} // namespace surface
extern "C" int select_components(int* parent, int* count, int limit, const int3* tri, int nf,
                                 U8* valid, char* err) {
    try {
        using namespace surface;
        components<<<(nf + 255) / 256, 256>>>(parent, tri, nf);
        face_counts<<<(nf + 255) / 256, 256>>>(parent, count, tri, nf);
        keep_faces<<<(nf + 255) / 256, 256>>>(parent, count, limit, tri, nf, valid);
        FINISH;
    }
    FAILED
}
