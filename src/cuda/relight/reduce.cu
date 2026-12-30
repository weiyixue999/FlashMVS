// Parallel, edge-constrained quadric simplification. All parts are reduced
// together so boundaries between named materials retain identical positions.
#include "../runtime.cuh"
#include "vectors.cuh"

namespace reduce_mesh {
constexpr int BINS = 512;
struct Quadric {
    // Accumulated plane quadrics, relative to p. A constant term is unnecessary
    // when comparing incremental errors on edges.
    V3 p, diag, cross_term, linear;
    float mass, importance;
    int border, pad;
    DEVICE V3 apply(V3 v) const {
        V3 a = cross_term;
        return v * diag + vec(a.x * v.y + a.y * v.z, a.x * v.x + a.z * v.z, a.y * v.x + a.z * v.y);
    }
};
static_assert(sizeof(Quadric) == 64);

DEVICE void add(V3* a, V3 b) {
    atomicAdd(&a->x, b.x);
    atomicAdd(&a->y, b.y);
    atomicAdd(&a->z, b.z);
}
DEVICE void record(Quadric& q, V3 n, int i, int j) {
    add(&q.diag, n * n);
    add(&q.cross_term, vec(n.x * n.y, n.x * n.z, n.y * n.z));
    atomicAdd(&q.mass, 1.f);
    atomicXor(&q.border, i ^ j);
}

__global__ void setup(const V3* x, Quadric* dst, int n, V3 center, float radius) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    V3 p = x[i];
    float scale = 1.f + sq(p - center) / (radius * radius);
    float k = 1.f / (scale * scale);
    dst[i] = {p, v3(0.f), v3(0.f), v3(0.f), 0.f, k, 0, 0};
}
__global__ void planes(Quadric* q, const int3* tri, int nf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf) {
        return;
    }
    int3 f = tri[i];
    V3 a = q[f.x].p, b = q[f.y].p, c = q[f.z].p;
    V3 n = unit(cross(b - a, c - a));
    record(q[f.x], n, f.y, f.z);
    record(q[f.y], n, f.x, f.z);
    record(q[f.z], n, f.x, f.y);
}
__global__ void remember(Quadric* q, int nv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nv) {
        q[i].border = (i << 1) | int(q[i].border != 0);
    }
}
struct Placement {
    float t, error;
};
DEVICE Placement price(const Quadric& l, const Quadric& r) {
    V3 d = r.p - l.p;
    float x = dot(d, l.apply(d)), y = dot(d, r.apply(d));
    float a = dot(l.linear, d), b = dot(r.linear, d);
    float reg = (l.mass + r.mass) * (.0025f * sq(d));
    float t = clamp_score((y - a - b + .5f * reg) / fmaxf(1.e-24f, x + y + reg), 0, 1);
    if ((l.border & 1) != (r.border & 1)) {
        t = (l.border & 1) ? 0.f : 1.f;
    }
    float u = 1.f - t;
    float err = fmaxf(0.f, t * (x * t + 2 * a) + u * (y * u - 2 * b)) / fmaxf(l.mass + r.mass, 1.f);
    float prior = (l.border & r.border & 1) ? .010f : .0023f;
    float loss = (err + sq(d) * prior) * fmaxf(l.importance, r.importance);
    return {t, loss};
}
DEVICE int fingerprint(V3 p) {
    return int(
        mix32(__float_as_uint(p.x) ^ mix32(__float_as_uint(p.y)) ^ mix32(__float_as_uint(p.z))));
}
DEVICE void request(int a, int b, const Quadric* q, UInt64* best) {
    if (a >= b && !(q[a].border & q[b].border & 1)) {
        return;
    }
    Quadric l = q[a], r = q[b];
    float c = price(l, r).error;
    if ((l.pad && l.pad == fingerprint(r.p)) || (r.pad && r.pad == fingerprint(l.p))) {
        c *= 128.f;
    }
    // Re-indexing after compaction changes this small tie perturbation.
    c *= 1.f + (mix32(unsigned(a + b)) & 1023) * .0005f;
    UInt64 bits = UInt64(__float_as_uint(c)) << 32;
    atomicMin(&best[a], bits | unsigned(b));
    atomicMin(&best[b], bits | unsigned(a));
}
__global__ void choose(const int3* triangles, int nf, const Quadric* q, UInt64* best) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf) {
        return;
    }
    int3 f = triangles[i];
    request(f.x, f.y, q, best);
    request(f.y, f.z, q, best);
    request(f.z, f.x, q, best);
}
DEVICE int bucket(UInt64 v) {
    return max(0, min(BINS - 1, (int(v >> 32) - (72 << 23)) >> 20));
}
// Accept mutual nearest pairs only. Reserve the most expensive pairs for
// later passes to avoid removing detail from small foreground objects.
__global__ void histogram(const UInt64* best, int n, int* bins) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    UInt64 value = best[i];
    int j = int(value);
    if (j > i && int(best[j]) == i) {
        atomicAdd(&bins[bucket(value)], 1);
    }
}
__global__ void cut(int* bins, int remaining) {
    if (threadIdx.x) {
        return;
    }
    int sum = 0;
    for (int i = 0; i < BINS; i++) {
        sum += bins[i];
    }
    int take = min(max(1, (sum * 85) / 100), max(1, (remaining + 1) / 2));
    int j = 0, n = 0;
    while (j < BINS && n < take) {
        n += bins[j++];
    }
    bins[BINS] = j;
    bins[BINS + 1] = max(1, (remaining + 1) / 2);
}
struct Move {
    V3 dest;
    int paired;
};
__global__ void propose(const UInt64* best, const Quadric* q, int n, Move* move, int* bins) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    UInt64 v = best[i];
    int j = int(v);
    if (j >= 0 && bucket(v) < bins[BINS] && int(best[j]) == i) {
        if (j < i) {
            return;
        }
        if (atomicSub(&bins[BINS + 1], 1) > 0) {
            float t = price(q[i], q[j]).t;
            V3 dest = q[i].p + (q[j].p - q[i].p) * t;
            move[i] = {dest, j};
            move[j] = {dest, i};
        } else {
            move[i] = {q[i].p, i};
            move[j] = {q[j].p, j};
        }
    } else {
        move[i] = {q[i].p, i};
    }
}
__global__ void no_flip(const Quadric* q, const int3* tri, int nf, const Move* m, int* bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf) {
        return;
    }
    int3 f = tri[i];
    Move a = m[f.x], b = m[f.y], c = m[f.z];
    if (a.paired == f.y || b.paired == f.z || c.paired == f.x) {
        return;
    }
    if (a.paired == f.x && b.paired == f.y && c.paired == f.z) {
        return;
    }
    V3 p = q[f.x].p;
    V3 before = cross(q[f.y].p - p, q[f.z].p - p);
    V3 after = cross(b.dest - a.dest, c.dest - a.dest);
    float angle = dot(before, after);
    if (angle <= .08f * sq(before) || angle * angle < .12f * sq(before) * sq(after)) {
        atomicExch(&bad[min(f.x, a.paired)], 1);
        atomicExch(&bad[min(f.y, b.paired)], 1);
        atomicExch(&bad[min(f.z, c.paired)], 1);
    }
}
__global__ void compact(const Quadric* q, int nv, const Move* move, const int* bad, Quadric* after,
                        int* index, int* count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nv) {
        return;
    }
    int j = move[i].paired;
    bool join = !bad[min(i, j)] && i != j;
    if (join && j < i) {
        return;
    }
    int id = atomicAdd(count, 1);
    Quadric a = q[i];
    index[i] = id;
    if (join) {
        Quadric b = q[j];
        index[j] = id;
        V3 p = move[i].dest;
        a.linear += b.linear + a.apply(p - a.p) + b.apply(p - b.p);
        a.p = p;
        a.diag += b.diag;
        a.cross_term += b.cross_term;
        a.mass += b.mass;
        a.importance = fmaxf(a.importance, b.importance);
        a.border =
            (sq(p - q[i].p) < sq(p - b.p) ? a.border : b.border) | ((a.border | b.border) & 1);
        a.pad = 0;
    } else if (i != j) {
        a.pad = fingerprint(q[j].p);
    }
    after[id] = a;
}
__global__ void update(const int3* tri, int nf, const int* map, int3* out, int* count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf) {
        return;
    }
    int3 f = tri[i];
    int a = map[f.x], b = map[f.y], c = map[f.z];
    if (a != b && a != c && b != c) {
        out[atomicAdd(count, 1)] = make_int3(a, b, c);
    }
}
__global__ void scatter(const Quadric* q, V3* y, int n, int* sample) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = q[i].p;
        sample[i] = q[i].border >> 1;
    }
}
} // namespace reduce_mesh

extern "C" int collapse_mesh(const V3* x, int nv, const int3* tri, int nf, int goal, int rounds,
                             float ox, float oy, float oz, float radius, reduce_mesh::Quadric* a,
                             reduce_mesh::Quadric* b, int3* fa, int3* fb, UInt64* best,
                             reduce_mesh::Move* move, int* bad, int* index, int* bins, int* count,
                             V3* reduced, int3* faces, int* shape, int* sample, char* err) {
    using namespace reduce_mesh;
    try {
        setup<<<(nv + 255) / 256, 256>>>(x, a, nv, make_float3(ox, oy, oz), radius);
        planes<<<(nf + 255) / 256, 256>>>(a, tri, nf);
        remember<<<(nv + 255) / 256, 256>>>(a, nv);
        CUDA_CHECK(cudaMemcpy(fa, tri, sizeof(int3) * nf, cudaMemcpyDeviceToDevice));
        int steps = 0;
        while (nf > goal && steps < rounds) {
            dim3 v((nv + 255) / 256), f((nf + 255) / 256);
            CUDA_CHECK(cudaMemset(best, 255, nv * sizeof(UInt64)));
            CUDA_CHECK(cudaMemset(bad, 0, nv * sizeof(int)));
            CUDA_CHECK(cudaMemset(bins, 0, (BINS + 2) * sizeof(int)));
            CUDA_CHECK(cudaMemset(count, 0, 2 * sizeof(int)));
            choose<<<f, 256>>>(fa, nf, a, best);
            histogram<<<v, 256>>>(best, nv, bins);
            cut<<<1, 1>>>(bins, nf - goal);
            propose<<<v, 256>>>(best, a, nv, move, bins);
            no_flip<<<f, 256>>>(a, fa, nf, move, bad);
            compact<<<v, 256>>>(a, nv, move, bad, b, index, count);
            update<<<f, 256>>>(fa, nf, index, fb, count + 1);
            CUDA_CHECK(cudaMemcpy(shape, count, 2 * sizeof(int), cudaMemcpyDeviceToHost));
            std::swap(a, b);
            std::swap(fa, fb);
            int old = nf;
            nv = shape[0];
            nf = shape[1];
            steps++;
            if (nv <= 0 || nf <= 0) {
                throw std::runtime_error("empty simplification");
            }
            if (nf >= old) {
                break;
            }
        }
        shape[0] = nv;
        shape[1] = nf;
        shape[2] = steps;
        scatter<<<(nv + 255) / 256, 256>>>(a, reduced, nv, sample);
        CUDA_CHECK(cudaMemcpy(faces, fa, sizeof(int3) * nf, cudaMemcpyDeviceToDevice));
        FINISH;
    }
    FAILED
}
