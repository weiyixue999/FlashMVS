// Batched calibrated two-view geometry: 5-point RANSAC -> cheirality -> robust Gauss-Newton on Sampson error.
// One thread block owns one image pair; nothing touches the host.
#include "mat.h"
DEV unsigned rng(unsigned &s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}
// monomials deg<=3 in (x,y,z), Nister's order:
// x3 y3 x2y xy2 x2z x2 y2z y2 xyz xy | xz2 xz x yz2 yz y z3 z2 z 1
// linear form index: 0:x 1:y 2:z 3:1 ; products of quadratics tabulated below
static __constant__ int8_t Q2[4][4] = {
    {0, 1, 2, 3}, {1, 4, 5, 6}, {2, 5, 7, 8}, {3, 6, 8, 9}}; // xx xy xz x yy yz y zz z 1
static __constant__ int8_t C3[10][4] = {{0, 2, 4, 5},     {2, 3, 8, 9},    {4, 8, 10, 11}, {5, 9, 11, 12},
                                        {3, 1, 6, 7},     {8, 6, 13, 14},  {9, 7, 14, 15}, {10, 13, 16, 17},
                                        {11, 14, 17, 18}, {12, 15, 18, 19}};
DEV void q_add(float *q, const float *a, const float *b, float s) {
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      q[Q2[i][j]] += s * a[i] * b[j];
}
DEV void c_add(float *c, const float *q, const float *l, float s) {
  for (int i = 0; i < 10; i++)
    for (int j = 0; j < 4; j++)
      c[C3[i][j]] += s * q[i] * l[j];
}
DEV float poly(const float *p, int n, float x) {
  float v = p[n];
  for (int i = n - 1; i >= 0; i--)
    v = v * x + p[i];
  return v;
}

// x2^T E x1 = 0. returns number of solutions (<=10), E row-major
DEV int five_point(const V3 *x1, const V3 *x2, float (*Es)[9]) {
  float m[5][9];
  for (int i = 0; i < 5; i++) {
    float a[3] = {x2[i].x, x2[i].y, x2[i].z}, b[3] = {x1[i].x, x1[i].y, x1[i].z};
    for (int r = 0; r < 3; r++)
      for (int c = 0; c < 3; c++)
        m[i][r * 3 + c] = a[r] * b[c];
  }
  // null space by Gauss-Jordan with full pivoting on columns
  int pc[9];
  for (int i = 0; i < 9; i++)
    pc[i] = i;
  for (int k = 0; k < 5; k++) {
    int br = k, bc = k;
    float bv = 0;
    for (int r = k; r < 5; r++)
      for (int c = k; c < 9; c++)
        if (fabsf(m[r][c]) > bv)
          bv = fabsf(m[r][c]), br = r, bc = c;
    if (bv < 1e-9f)
      return 0;
    if (br != k)
      for (int c = 0; c < 9; c++) {
        float t = m[k][c];
        m[k][c] = m[br][c];
        m[br][c] = t;
      }
    if (bc != k) {
      for (int r = 0; r < 5; r++) {
        float t = m[r][k];
        m[r][k] = m[r][bc];
        m[r][bc] = t;
      }
      int t = pc[k];
      pc[k] = pc[bc];
      pc[bc] = t;
    }
    float iv = 1.f / m[k][k];
    for (int c = k; c < 9; c++)
      m[k][c] *= iv;
    for (int r = 0; r < 5; r++)
      if (r != k) {
        float f = m[r][k];
        for (int c = k; c < 9; c++)
          m[r][c] -= f * m[k][c];
      }
  }
  float N[4][9];
  for (int n = 0; n < 4; n++) {
    for (int i = 0; i < 9; i++)
      N[n][i] = 0;
    for (int k = 0; k < 5; k++)
      N[n][pc[k]] = -m[k][5 + n];
    N[n][pc[5 + n]] = 1;
  }
  for (int n = 0; n < 4; n++) {
    for (int p = 0; p < n; p++) {
      float d = 0;
      for (int i = 0; i < 9; i++)
        d += N[n][i] * N[p][i];
      for (int i = 0; i < 9; i++)
        N[n][i] -= d * N[p][i];
    }
    float d = 0;
    for (int i = 0; i < 9; i++)
      d += N[n][i] * N[n][i];
    d = 1.f / sqrtf(d);
    for (int i = 0; i < 9; i++)
      N[n][i] *= d;
  }
  float e[9][4];
  for (int i = 0; i < 9; i++)
    for (int n = 0; n < 4; n++)
      e[i][n] = N[n][i];
  float A[10][20];
  for (int i = 0; i < 10; i++)
    for (int j = 0; j < 20; j++)
      A[i][j] = 0;
  { // EE^T E - 1/2 tr(EE^T) E = 0
    float G[6][10];
    const int gi[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
    for (int r = 0; r < 3; r++)
      for (int c = r; c < 3; c++) {
        float *q = G[gi[r][c]];
        for (int i = 0; i < 10; i++)
          q[i] = 0;
        for (int k = 0; k < 3; k++)
          q_add(q, e[r * 3 + k], e[c * 3 + k], 1);
      }
    float tr[10];
    for (int i = 0; i < 10; i++)
      tr[i] = .5f * (G[0][i] + G[3][i] + G[5][i]);
    for (int i = 0; i < 10; i++) {
      G[0][i] -= tr[i];
      G[3][i] -= tr[i];
      G[5][i] -= tr[i];
    }
    for (int r = 0; r < 3; r++)
      for (int c = 0; c < 3; c++)
        for (int k = 0; k < 3; k++)
          c_add(A[r * 3 + c], G[gi[r][k]], e[k * 3 + c], 1);
    for (int k = 0; k < 3; k++) {
      float q[10];
      for (int i = 0; i < 10; i++)
        q[i] = 0;
      int a = (k + 1) % 3, b = (k + 2) % 3;
      q_add(q, e[3 + a], e[6 + b], 1);
      q_add(q, e[3 + b], e[6 + a], -1);
      c_add(A[9], q, e[k], 1);
    }
  }
  for (int k = 0; k < 10; k++) {
    int p = k;
    for (int r = k + 1; r < 10; r++)
      if (fabsf(A[r][k]) > fabsf(A[p][k]))
        p = r;
    if (fabsf(A[p][k]) < 1e-12f)
      return 0;
    if (p != k)
      for (int c = k; c < 20; c++) {
        float t = A[k][c];
        A[k][c] = A[p][c];
        A[p][c] = t;
      }
    float iv = 1.f / A[k][k];
    for (int c = k; c < 20; c++)
      A[k][c] *= iv;
    for (int r = (k < 4 ? k + 1 : 0); r < 10; r++)
      if (r != k) {
        float f = A[r][k];
        if (f != 0)
          for (int c = k; c < 20; c++)
            A[r][c] -= f * A[k][c];
      }
  }
  // rows 4..9 lead x2z x2 y2z y2 xyz xy ; k=row(x2z)-z*row(x2) etc. B(z)[3][{x,y,1}] ; polys ascending in z
  float B[3][3][5];
  for (int i = 0; i < 3; i++) {
    const float *a = A[4 + 2 * i], *b = A[5 + 2 * i];
    // cols: 10 xz2 11 xz 12 x | 13 yz2 14 yz 15 y | 16 z3 17 z2 18 z 19 1
    for (int v = 0; v < 2; v++) {
      int o = 10 + 3 * v;
      float *q = B[i][v];
      q[0] = a[o + 2];
      q[1] = a[o + 1] - b[o + 2];
      q[2] = a[o] - b[o + 1];
      q[3] = -b[o];
      q[4] = 0;
    }
    float *q = B[i][2];
    q[0] = a[19];
    q[1] = a[18] - b[19];
    q[2] = a[17] - b[18];
    q[3] = a[16] - b[17];
    q[4] = -b[16];
  }
  float P[11];
  for (int i = 0; i < 11; i++)
    P[i] = 0;
  for (int k = 0; k < 3; k++) {
    int a = (k + 1) % 3, b = (k + 2) % 3;
    float q[7];
    for (int i = 0; i < 7; i++)
      q[i] = 0;
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++)
        q[i + j] += B[a][0][i] * B[b][1][j] - B[b][0][i] * B[a][1][j];
    for (int i = 0; i < 7; i++)
      for (int j = 0; j < 5; j++)
        P[i + j] += q[i] * B[k][2][j];
  }
  // real roots: sign changes on z = tan(phi) grid, then bisection/secant
  int ns = 0;
  const int S = 48;
  float zp = 0, fp = 0;
  for (int i = 0; i <= S && ns < 10; i++) {
    float ph = -1.5607963f + 3.1215926f * i / S, z = tanf(ph);
    float cs = cosf(ph), sn = sinf(ph), f = 0, pw = 1;
    {
      float c = 1;
      float cp[11];
      for (int k = 0; k < 11; k++) {
        cp[k] = c;
        c *= cs;
      }
      for (int k = 0; k < 11; k++) {
        f += P[k] * pw * cp[10 - k];
        pw *= sn;
      }
    }
    if (i && ((f > 0) != (fp > 0))) {
      float lo = zp, hi = z;
      float flo = poly(P, 10, lo);
      for (int it = 0; it < 18; it++) {
        float md = .5f * (lo + hi), fm = poly(P, 10, md);
        if ((fm > 0) == (flo > 0))
          lo = md;
        else
          hi = md;
      }
      float r = .5f * (lo + hi);
      float b[3][3];
      for (int u = 0; u < 3; u++)
        for (int v = 0; v < 3; v++)
          b[u][v] = poly(B[u][v], 4, r);
      V3 r0 = {b[0][0], b[0][1], b[0][2]}, r1 = {b[1][0], b[1][1], b[1][2]}, r2 = {b[2][0], b[2][1], b[2][2]};
      V3 c0 = cross(r0, r1), c1 = cross(r0, r2), c2 = cross(r1, r2);
      float n0 = dot(c0, c0), n1 = dot(c1, c1), n2 = dot(c2, c2);
      V3 c = n0 > n1 ? (n0 > n2 ? c0 : c2) : (n1 > n2 ? c1 : c2);
      if (fabsf(c.z) > 1e-12f) {
        float x = c.x / c.z, y = c.y / c.z, nn = 0;
        for (int k = 0; k < 9; k++) {
          Es[ns][k] = x * e[k][0] + y * e[k][1] + r * e[k][2] + e[k][3];
          nn += Es[ns][k] * Es[ns][k];
        }
        nn = sqrtf(2.f / nn);
        for (int k = 0; k < 9; k++)
          Es[ns][k] *= nn;
        ns++;
      }
    }
    zp = z;
    fp = f;
  }
  return ns;
}

DEV float sampson2(const float *E, float2 a, float2 b) {
  float l0 = E[0] * a.x + E[1] * a.y + E[2], l1 = E[3] * a.x + E[4] * a.y + E[5], l2 = E[6] * a.x + E[7] * a.y + E[8];
  float m0 = E[0] * b.x + E[3] * b.y + E[6], m1 = E[1] * b.x + E[4] * b.y + E[7];
  float r = b.x * l0 + b.y * l1 + l2;
  return r * r / (l0 * l0 + l1 * l1 + m0 * m0 + m1 * m1 + 1e-20f);
}
DEV void rt2E(const M3 &R, V3 t, float *E) {
  for (int c = 0; c < 3; c++) {
    V3 r = cross(t, {R.a[c], R.a[3 + c], R.a[6 + c]});
    E[c] = r.x;
    E[3 + c] = r.y;
    E[6 + c] = r.z;
  }
}
DEV void E2rt(const float *E, M3 *R, V3 &t) { // Horn's closed form
  V3 c[3];
  for (int i = 0; i < 3; i++)
    c[i] = {E[i], E[3 + i], E[6 + i]};
  V3 k[3] = {cross(c[0], c[1]), cross(c[1], c[2]), cross(c[2], c[0])};
  float n[3];
  for (int i = 0; i < 3; i++)
    n[i] = dot(k[i], k[i]);
  int b = n[0] > n[1] ? (n[0] > n[2] ? 0 : 2) : (n[1] > n[2] ? 1 : 2);
  float tr = 0;
  for (int i = 0; i < 9; i++)
    tr += E[i] * E[i];
  t = sqrtf(.5f * tr) * unit(k[b]);
  float bb = dot(t, t);
  // cofactor matrix of E (columns = cross products of columns)
  V3 cf[3] = {cross(c[1], c[2]), cross(c[2], c[0]), cross(c[0], c[1])};
  for (int s = 0; s < 2; s++) {
    V3 u = (s ? -1.f : 1.f) * t;
    M3 r;
    for (int i = 0; i < 3; i++) {
      V3 v = cross(u, c[i]);
      V3 q = (1.f / bb) * (cf[i] - v);
      r.a[i] = q.x;
      r.a[3 + i] = q.y;
      r.a[6 + i] = q.z;
    }
    R[s] = orthonormal(r);
  }
  t = unit(t);
}

#define TH 128
#define MAXN 1024
__global__ void k_twoview(const float4 *__restrict__ kp, const float *__restrict__ foc, const float2 *__restrict__ pp,
                          const int2 *__restrict__ pairs, const int2 *__restrict__ match, const int *__restrict__ nm,
                          int K, int M, float thr, int hyps, float *oR, float *ot, int *oninl, float *oang,
                          float *oscore, uint8_t *oinl, const int *sel, float fscale, const float *fsv) {
  __shared__ float4 pt[MAXN];
  __shared__ float Eb[9];
  __shared__ float acc[TH / 32 * 0 + 21];
  __shared__ int cnt4[4];
  __shared__ M3 sR;
  __shared__ V3 st;
  __shared__ float work[TH];
  const int q = blockIdx.x, p = sel ? sel[q] : q, id = threadIdx.x;
  const int2 pr = pairs[p];
  const int n = min(nm[p], MAXN);
  const float fq = fsv ? fscale * fsv[q] : fscale, f1 = foc[pr.x] * fq, f2 = foc[pr.y] * fq;
  const float th2 = thr * thr * 4.f / ((f1 + f2) * (f1 + f2));
  if (n < 16) {
    if (!id) {
      oninl[q] = 0;
      oscore[q] = 0;
      oang[q] = 0;
      for (int i = 0; i < 9; i++)
        oR[q * 9 + i] = i % 4 == 0;
      for (int i = 0; i < 3; i++)
        ot[q * 3 + i] = 0;
    }
    if (oinl)
      for (int i = id; i < M; i += TH)
        oinl[(size_t)q * M + i] = 0;
    return;
  }
  for (int i = id; i < n; i += TH) {
    int2 m = match[(size_t)p * M + i];
    float4 a = kp[(size_t)pr.x * K + m.x], b = kp[(size_t)pr.y * K + m.y];
    pt[i] =
        make_float4((a.x - pp[pr.x].x) / f1, (a.y - pp[pr.x].y) / f1, (b.x - pp[pr.y].x) / f2, (b.y - pp[pr.y].y) / f2);
  }
  __syncthreads();
  unsigned s = (p * 2654435761u) ^ (id * 40503u + 1) * 2246822519u;
  if (!s)
    s = 1;
  for (int i = 0; i < 4; i++)
    rng(s);
  float best = -1;
  float bE[9];
  const int ns = min(n, 256), step0 = n; // MSAC on a bounded random subset
  for (int h = 0; h < hyps; h++) {
    V3 a[5], b[5];
    int ix[5];
    for (int i = 0; i < 5; i++) {
      bool ok;
      do {
        ix[i] = rng(s) % n;
        ok = true;
        for (int j = 0; j < i; j++)
          ok &= ix[j] != ix[i];
      } while (!ok);
      float4 v = pt[ix[i]];
      a[i] = {v.x, v.y, 1};
      b[i] = {v.z, v.w, 1};
    }
    float Es[10][9];
    int k = five_point(a, b, Es);
    for (int e = 0; e < k; e++) {
      float sc = 0;
      for (int j = 0; j < ns; j++) {
        float4 v = pt[ns == n ? j : (int)((unsigned)j * (unsigned)step0 / ns)];
        float r = sampson2(Es[e], make_float2(v.x, v.y), make_float2(v.z, v.w));
        sc += fmaxf(0.f, 1.f - r / th2);
      }
      if (sc > best) {
        best = sc;
        for (int i = 0; i < 9; i++)
          bE[i] = Es[e][i];
      }
    }
  }
  work[id] = best;
  __syncthreads();
  int bt = 0;
  float bs = -1;
  for (int i = 0; i < TH; i++)
    if (work[i] > bs)
      bs = work[i], bt = i;
  if (id == bt)
    for (int i = 0; i < 9; i++)
      Eb[i] = bE[i];
  if (id < 4)
    cnt4[id] = 0;
  __syncthreads();
  if (bs <= 0) {
    if (!id) {
      oninl[q] = 0;
      oscore[q] = 0;
      oang[q] = 0;
      for (int i = 0; i < 9; i++)
        oR[q * 9 + i] = i % 4 == 0;
    }
    if (oinl)
      for (int i = id; i < M; i += TH)
        oinl[(size_t)q * M + i] = 0;
    return;
  }
  M3 Rc[2];
  V3 tc;
  E2rt(Eb, Rc, tc);
  int lc[4] = {0, 0, 0, 0};
  for (int i = id; i < n; i += TH) {
    float4 v = pt[i];
    if (sampson2(Eb, make_float2(v.x, v.y), make_float2(v.z, v.w)) > th2)
      continue;
    V3 b = {v.z, v.w, 1};
    for (int c = 0; c < 4; c++) {
      V3 t = (c & 1 ? -1.f : 1.f) * tc, a = mul(Rc[c >> 1], v3(v.x, v.y, 1)); // z2 b = z1 a + t
      V3 ab = cross(a, b), at = cross(b, t);
      float d = dot(ab, ab) + 1e-20f, z1 = dot(at, ab) / d, z2 = dot(cross(a, t), ab) / d;
      lc[c] += z1 > 0 && z2 > 0;
    }
  }
  for (int c = 0; c < 4; c++)
    atomicAdd(&cnt4[c], lc[c]);
  __syncthreads();
  {
    int c = 0;
    for (int i = 1; i < 4; i++)
      if (cnt4[i] > cnt4[c])
        c = i;
    if (!id) {
      sR = Rc[c >> 1];
      st = (c & 1 ? -1.f : 1.f) * tc;
    }
  }
  __syncthreads();
  // robust GN on (R, t in S^2): 5 dof, truncated-Cauchy weights
  for (int it = 0; it < 12; it++) {
    M3 R = sR;
    V3 t = st;
    V3 u = fabsf(t.x) < .6f ? v3(1, 0, 0) : v3(0, 1, 0);
    u = unit(cross(t, u));
    V3 w = cross(t, u);
    float E[9];
    rt2E(R, t, E);
    float dE[5][9];
    for (int k = 0; k < 3; k++) {
      V3 g = {k == 0 ? 1.f : 0, k == 1 ? 1.f : 0, k == 2 ? 1.f : 0};
      M3 dR;
      for (int c = 0; c < 3; c++) {
        V3 r = cross(g, {R.a[c], R.a[3 + c], R.a[6 + c]});
        dR.a[c] = r.x;
        dR.a[3 + c] = r.y;
        dR.a[6 + c] = r.z;
      }
      rt2E(dR, t, dE[k]);
    }
    rt2E(R, u, dE[3]);
    rt2E(R, w, dE[4]);
    float l[20];
    for (int i = 0; i < 20; i++)
      l[i] = 0;
    const float tt = th2 * (it < 6 ? 4.f : 1.f);
    if (id < 20)
      acc[id] = 0;
    __syncthreads();
    for (int i = id; i < n; i += TH) {
      float4 v = pt[i];
      float x[3] = {v.x, v.y, 1}, y[3] = {v.z, v.w, 1};
      float l0 = E[0] * x[0] + E[1] * x[1] + E[2], l1 = E[3] * x[0] + E[4] * x[1] + E[5],
            m0 = E[0] * y[0] + E[3] * y[1] + E[6], m1 = E[1] * y[0] + E[4] * y[1] + E[7];
      float in = 1.f / sqrtf(l0 * l0 + l1 * l1 + m0 * m0 + m1 * m1 + 1e-20f),
            r = (y[0] * l0 + y[1] * l1 + E[6] * x[0] + E[7] * x[1] + E[8]) * in;
      float r2 = r * r;
      if (r2 > tt * 4)
        continue;
      float wt = 1.f / (1 + r2 / (th2 * .25f)) / th2;
      float J[5];
      for (int k = 0; k < 5; k++) {
        const float *d = dE[k];
        float a0 = d[0] * x[0] + d[1] * x[1] + d[2], a1 = d[3] * x[0] + d[4] * x[1] + d[5],
              a2 = d[6] * x[0] + d[7] * x[1] + d[8], b0 = d[0] * y[0] + d[3] * y[1] + d[6],
              b1 = d[1] * y[0] + d[4] * y[1] + d[7];
        J[k] = (y[0] * a0 + y[1] * a1 + a2) * in - r * in * in * (l0 * a0 + l1 * a1 + m0 * b0 + m1 * b1);
      }
      int c = 0;
      for (int a = 0; a < 5; a++)
        for (int b = 0; b <= a; b++)
          l[c++] += wt * J[a] * J[b];
      for (int a = 0; a < 5; a++)
        l[c++] += wt * J[a] * r;
    }
    for (int i = 0; i < 20; i++)
      atomicAdd(&acc[i], l[i]);
    __syncthreads();
    if (!id) {
      float A[25], b[5];
      int c = 0;
      for (int i = 0; i < 5; i++)
        for (int j = 0; j <= i; j++)
          A[i * 5 + j] = A[j * 5 + i] = acc[c++];
      for (int i = 0; i < 5; i++)
        b[i] = -acc[c++];
      for (int i = 0; i < 5; i++)
        A[i * 6] = A[i * 6] * 1.0001f + 1e-6f;
      if (ldlt<5>(A, b)) {
        float nn = 0;
        for (int i = 0; i < 5; i++)
          nn += b[i] * b[i];
        float sc = nn > .04f ? .2f / sqrtf(nn) : 1.f;
        for (int i = 0; i < 5; i++)
          b[i] *= sc;
        sR = orthonormal(mul(rodrigues({b[0], b[1], b[2]}), R));
        st = unit(t + b[3] * u + b[4] * w);
      }
    }
    __syncthreads();
  }
  {
    M3 R = sR;
    V3 t = st;
    float E[9];
    rt2E(R, t, E);
    int c = 0;
    float ang = 0, sc = 0;
    if (!id) {
      cnt4[0] = 0;
      acc[0] = 0;
      acc[1] = 0;
    }
    __syncthreads();
    for (int i = id; i < n; i += TH) {
      float4 v = pt[i];
      float r = sampson2(E, make_float2(v.x, v.y), make_float2(v.z, v.w));
      bool ok = r < th2;
      if (ok) {
        V3 a = unit(mul(R, v3(v.x, v.y, 1))), b = unit({v.z, v.w, 1}), ab = cross(a, b);
        float d = dot(ab, ab) + 1e-20f;
        float z1 = dot(cross(b, t), ab) / d, z2 = dot(cross(a, t), ab) / d;
        float an = asinf(fminf(1.f, sqrtf(d)));
        if ((z1 <= 0 || z2 <= 0) && an > .003f)
          ok = false;
        else {
          c++;
          ang += an;
          sc += 1 - r / th2;
        }
      }
      if (oinl)
        oinl[(size_t)q * M + i] = ok;
    }
    if (oinl)
      for (int i = id; i < M; i += TH)
        if (i >= n)
          oinl[(size_t)q * M + i] = 0;
    atomicAdd(&cnt4[0], c);
    atomicAdd(&acc[0], ang);
    atomicAdd(&acc[1], sc);
    __syncthreads();
    if (!id) {
      oninl[q] = cnt4[0];
      oang[q] = acc[0] / max(1, cnt4[0]);
      oscore[q] = acc[1];
      for (int i = 0; i < 9; i++)
        oR[q * 9 + i] = R.a[i];
      ot[q * 3] = t.x;
      ot[q * 3 + 1] = t.y;
      ot[q * 3 + 2] = t.z;
    }
  }
}
// X2 = R X1 + t. sel (optional): evaluate only pairs sel[0..P)
API void fs_twoview(const float4 *kp, const float *foc, const float2 *pp, const int2 *pairs, const int2 *match,
                    const int *nm, int P, int K, int M, float thr, int hyps, float *R, float *t, int *ninl, float *ang,
                    float *score, uint8_t *inl, const int *sel, float fscale, const float *fsv) {
  k_twoview<<<P, TH>>>(kp, foc, pp, pairs, match, nm, K, M, thr, hyps, R, t, ninl, ang, score, inl, sel, fscale, fsv);
}
