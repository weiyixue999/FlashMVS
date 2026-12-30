#pragma once
#include "common.h"
struct M3 {
  float a[9];
};
struct V3 {
  float x, y, z;
};
HD V3 v3(float x, float y, float z) {
  return {x, y, z};
}
HD V3 operator+(V3 a, V3 b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
HD V3 operator-(V3 a, V3 b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
HD V3 operator*(float s, V3 a) {
  return {s * a.x, s * a.y, s * a.z};
}
HD float dot(V3 a, V3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
HD V3 cross(V3 a, V3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
HD V3 unit(V3 a) {
  return (1.f / sqrtf(dot(a, a) + 1e-30f)) * a;
}
HD V3 mul(const M3 &m, V3 v) {
  const float *a = m.a;
  return {a[0] * v.x + a[1] * v.y + a[2] * v.z, a[3] * v.x + a[4] * v.y + a[5] * v.z,
          a[6] * v.x + a[7] * v.y + a[8] * v.z};
}
HD V3 tmul(const M3 &m, V3 v) {
  const float *a = m.a;
  return {a[0] * v.x + a[3] * v.y + a[6] * v.z, a[1] * v.x + a[4] * v.y + a[7] * v.z,
          a[2] * v.x + a[5] * v.y + a[8] * v.z};
}
HD M3 mul(const M3 &p, const M3 &q) {
  M3 r;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      r.a[i * 3 + j] = p.a[i * 3] * q.a[j] + p.a[i * 3 + 1] * q.a[3 + j] + p.a[i * 3 + 2] * q.a[6 + j];
  return r;
}
HD M3 rodrigues(V3 w) {
  float t2 = dot(w, w), t = sqrtf(t2), A, B;
  if (t < 1e-4f) {
    A = 1 - t2 / 6;
    B = .5f - t2 / 24;
  } else {
    A = sinf(t) / t;
    B = (1 - cosf(t)) / t2;
  }
  M3 r = {{1 - B * (w.y * w.y + w.z * w.z), B * w.x * w.y - A * w.z, B * w.x * w.z + A * w.y, B * w.x * w.y + A * w.z,
           1 - B * (w.x * w.x + w.z * w.z), B * w.y * w.z - A * w.x, B * w.x * w.z - A * w.y, B * w.y * w.z + A * w.x,
           1 - B * (w.x * w.x + w.y * w.y)}};
  return r;
}
HD M3 orthonormal(const M3 &m) {
  V3 a = unit({m.a[0], m.a[1], m.a[2]}), b = {m.a[3], m.a[4], m.a[5]};
  b = unit(b - dot(a, b) * a);
  V3 c = cross(a, b);
  return {{a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z}};
}
// in-place LDL^T solve of an n x n SPD system (row-major), returns false if not PD
template <int N> HD bool ldlt(float *A, float *b) {
  for (int j = 0; j < N; j++) {
    float d = A[j * N + j];
    for (int k = 0; k < j; k++)
      d -= A[j * N + k] * A[j * N + k] * A[k * N + k];
    if (!(d > 1e-20f))
      return false;
    A[j * N + j] = d;
    for (int i = j + 1; i < N; i++) {
      float s = A[i * N + j];
      for (int k = 0; k < j; k++)
        s -= A[i * N + k] * A[j * N + k] * A[k * N + k];
      A[i * N + j] = s / d;
    }
  }
  for (int i = 0; i < N; i++)
    for (int k = 0; k < i; k++)
      b[i] -= A[i * N + k] * b[k];
  for (int i = 0; i < N; i++)
    b[i] /= A[i * N + i];
  for (int i = N - 1; i >= 0; i--)
    for (int k = i + 1; k < N; k++)
      b[i] -= A[k * N + i] * b[k];
  return true;
}
