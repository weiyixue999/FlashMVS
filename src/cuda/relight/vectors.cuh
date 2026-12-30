#pragma once
#include "../runtime.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdint>
using U8 = unsigned char;
using V3 = float3;
DEVICE V3 vec(float a, float b, float c) {
    return make_float3(a, b, c);
}
DEVICE V3 v3(float a) {
    return vec(a, a, a);
}
DEVICE V3 v3(float4 p) {
    return vec(p.x, p.y, p.z);
}
DEVICE V3 operator+(V3 a, V3 b) {
    return vec(a.x + b.x, a.y + b.y, a.z + b.z);
}
DEVICE V3 operator-(V3 a, V3 b) {
    return vec(a.x - b.x, a.y - b.y, a.z - b.z);
}
DEVICE V3 operator-(V3 a) {
    return vec(-a.x, -a.y, -a.z);
}
DEVICE V3 operator*(V3 a, float b) {
    return vec(a.x * b, a.y * b, a.z * b);
}
DEVICE V3 operator*(float a, V3 b) {
    return b * a;
}
DEVICE V3 operator*(V3 a, V3 b) {
    return vec(a.x * b.x, a.y * b.y, a.z * b.z);
}
DEVICE V3 operator/(V3 a, float b) {
    return a * (1.f / b);
}
DEVICE V3& operator+=(V3& a, V3 b) {
    a = a + b;
    return a;
}
DEVICE V3& operator-=(V3& a, V3 b) {
    a = a - b;
    return a;
}
DEVICE V3& operator*=(V3& a, float b) {
    a = a * b;
    return a;
}
DEVICE V3 clamp3(V3 a, float l, float h) {
    return vec(clamp_score(a.x, l, h), clamp_score(a.y, l, h), clamp_score(a.z, l, h));
}
DEVICE float dot(V3 a, V3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
DEVICE V3 cross(V3 a, V3 b) {
    return vec(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
DEVICE float sq(V3 a) {
    return dot(a, a);
}
DEVICE float len(V3 a) {
    return sqrtf(sq(a));
}
DEVICE V3 unit(V3 a) {
    return a * rsqrtf(fmaxf(sq(a), 1.e-20f));
}
DEVICE V3 rot(const Camera& c, V3 a) {
    return rotate(c.R, a.x, a.y, a.z);
}
DEVICE V3 center(const Camera& c) {
    return vec(c.C[0], c.C[1], c.C[2]);
}
DEVICE V3 at(const Camera& c, V3 a) {
    return rot(c, a - center(c));
}
DEVICE float sat(float x) {
    return __saturatef(x);
}
DEVICE U8 pack8(float x) {
    return (U8)__float2int_rn(sat(x) * 255);
}
struct Photos {
    const U8* rgb;
    int w, h;
    DEVICE V3 fetch(int i, int x, int y) const {
        int n = w * h;
        const U8* p = rgb + 3ull * i * n + max(0, min(y, h - 1)) * w + max(0, min(x, w - 1));
        return vec(p[0], p[n], p[2 * n]) * (1.f / 255);
    }
    DEVICE V3 read(int i, float u, float v) const {
        u -= .5f;
        v -= .5f;
        int x = __float2int_rd(u), y = __float2int_rd(v);
        float a = u - x, b = v - y;
        return (fetch(i, x, y) * (1 - a) + fetch(i, x + 1, y) * a) * (1 - b) +
               (fetch(i, x, y + 1) * (1 - a) + fetch(i, x + 1, y + 1) * a) * b;
    }
};
struct Scene {
    Photos im;
    const Camera* cams;
    const float* z;
    const float* normals;
    const U8* support;
    int n, w, h;
    DEVICE V3 normal(int i, int p) const {
        const float* s = normals + 3ull * i * w * h + p;
        return vec(s[0], s[w * h], s[2 * w * h]);
    }
    DEVICE V3 pos(int i, int p, float d) const {
        return unproject(cams[i], p % w + .5f, p / w + .5f, d);
    }
    DEVICE V3 color(int i, float x, float y) const {
        return im.read(i, x * im.w / w, y * im.h / h);
    }
};
#define FINISH                                                                                     \
    CUDA_CHECK(cudaGetLastError());                                                                \
    CUDA_CHECK(cudaDeviceSynchronize());                                                           \
    return 0
#define FAILED                                                                                     \
    catch (const std::exception& e) {                                                              \
        snprintf(err, 1024, "%s", e.what());                                                       \
        return -1;                                                                                 \
    }
