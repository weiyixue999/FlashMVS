// Batched SIFT. Every image of a batch goes through each kernel together, no
// count is ever read back to the host: outputs live in fixed per-image slots.
#include "common.h"
#define NS 6 // gaussian levels per octave (3 intervals)
#define T 32 // tile side
#define R 15 // max blur radius
#define A (T + 2 * R)
#define BINS 1024
struct Cand {
  float x, y, s, key;
}; // octave-space x,y ; s = level (float) ; key = octave + s/3
struct OctInfo {
  int w, h;
  size_t off;
};
static __constant__ float c_k[2][NS][R + 1]; // [first octave?][scale][tap]
static __constant__ int c_r[2][NS];
static __constant__ OctInfo c_oct[8];

struct Sift {
  int B, W, H, no, K, M;
  size_t npix;
  float *G;
  Cand *cand;
  int *ncand;
  int *hist;
  float *thr;
  Cand *sel;
  int *nsel;
  OctInfo oct[8];
};

template <int FIRST>
__global__ void k_blur(const uint8_t *__restrict__ src, const float *__restrict__ prev, float *__restrict__ G,
                       const int2 *__restrict__ size, int W, int H, int pw, int o, int ow, int oh, size_t npix) {
  __shared__ float in[A][A];
  __shared__ float tmp[A][T];
  const int img = blockIdx.z, tx = blockIdx.x * T, ty = blockIdx.y * T;
  int w = size[img].x >> o, h = size[img].y >> o;
  if (tx >= w || ty >= h)
    return;
  const int nt = blockDim.x, id = threadIdx.x;
  for (int i = id; i < A * A; i += nt) {
    int y = i / A, x = i % A;
    int gx = min(max(tx + x - R, 0), w - 1), gy = min(max(ty + y - R, 0), h - 1);
    in[y][x] = FIRST ? src[((size_t)img * H + gy) * W + gx] * (1.f / 255.f)
                     : prev[((size_t)img * (H >> (o - 1)) + 2 * gy) * pw + 2 * gx];
  }
  __syncthreads();
  for (int s = 0; s < NS; s++) {
    const int r = c_r[FIRST][s];
    for (int i = id; i < (T + 2 * r) * T; i += nt) {
      int y = i / T + R - r, x = (i % T) + R;
      float v = c_k[FIRST][s][0] * in[y][x];
      for (int k = 1; k <= r; k++)
        v += c_k[FIRST][s][k] * (in[y][x - k] + in[y][x + k]);
      tmp[y][x - R] = v;
    }
    __syncthreads();
    for (int i = id; i < T * T; i += nt) {
      int y = i / T, x = i % T;
      if (tx + x >= ow || ty + y >= oh)
        continue;
      float v = c_k[FIRST][s][0] * tmp[y + R][x];
      for (int k = 1; k <= r; k++)
        v += c_k[FIRST][s][k] * (tmp[y + R - k][x] + tmp[y + R + k][x]);
      G[s * npix + ((size_t)img * oh + ty + y) * ow + tx + x] = v;
    }
    __syncthreads();
  }
}

__global__ void k_detect(const float *__restrict__ G, const int2 *__restrict__ size, Cand *cand, int *ncand, int *hist,
                         int M, int o, int ow, int oh, size_t npix, float peak, float edge) {
  const int img = blockIdx.z, x0 = blockIdx.x * blockDim.x + threadIdx.x, y0 = blockIdx.y * blockDim.y + threadIdx.y;
  const int w = size[img].x >> o, h = size[img].y >> o;
  if (x0 < 1 || y0 < 1 || x0 >= w - 1 || y0 >= h - 1)
    return;
  const float *g = G + (size_t)img * ow * oh;
#define D(s, y, x) (g[((s) + 1) * npix + (size_t)(y) * ow + (x)] - g[(s) * npix + (size_t)(y) * ow + (x)])
  float c[NS];
  for (int s = 0; s < NS; s++)
    c[s] = g[s * npix + (size_t)y0 * ow + x0];
  for (int s0 = 1; s0 <= NS - 3; s0++) {
    float v = c[s0 + 1] - c[s0];
    if (fabsf(v) < 0.8f * peak)
      continue;
    float dn = c[s0] - c[s0 - 1], up = c[s0 + 2] - c[s0 + 1];
    bool mx = v > 0;
    float sg = mx ? 1.f : -1.f;
    float a = v * sg;
    if (dn * sg >= a || up * sg >= a)
      continue;
    bool ok = true;
    for (int ds = 0; ds < 3 && ok; ds++) {
      int s = s0 + (ds == 0 ? 0 : (ds == 1 ? -1 : 1));
      for (int dy = -1; dy <= 1 && ok; dy++)
        for (int dx = -1; dx <= 1; dx++) {
          if (!dx && !dy)
            continue;
          if (D(s, y0 + dy, x0 + dx) * sg >= a) {
            ok = false;
            break;
          }
        }
    }
    if (!ok)
      continue;
    int x = x0, y = y0, s = s0;
    float ox = 0, oy = 0, os = 0, val = 0;
    bool conv = false;
    for (int it = 0; it < 5; it++) {
      float d = D(s, y, x);
      float gx = .5f * (D(s, y, x + 1) - D(s, y, x - 1)), gy = .5f * (D(s, y + 1, x) - D(s, y - 1, x)),
            gs = .5f * (D(s + 1, y, x) - D(s - 1, y, x));
      float xx = D(s, y, x + 1) + D(s, y, x - 1) - 2 * d, yy = D(s, y + 1, x) + D(s, y - 1, x) - 2 * d,
            ss = D(s + 1, y, x) + D(s - 1, y, x) - 2 * d;
      float xy = .25f * (D(s, y + 1, x + 1) - D(s, y + 1, x - 1) - D(s, y - 1, x + 1) + D(s, y - 1, x - 1));
      float xs = .25f * (D(s + 1, y, x + 1) - D(s + 1, y, x - 1) - D(s - 1, y, x + 1) + D(s - 1, y, x - 1));
      float ys = .25f * (D(s + 1, y + 1, x) - D(s + 1, y - 1, x) - D(s - 1, y + 1, x) + D(s - 1, y - 1, x));
      float c00 = yy * ss - ys * ys, c01 = xs * ys - xy * ss, c02 = xy * ys - xs * yy;
      float det = xx * c00 + xy * c01 + xs * c02;
      if (fabsf(det) < 1e-20f)
        break;
      float id = -1.f / det;
      ox = id * (c00 * gx + c01 * gy + c02 * gs);
      oy = id * (c01 * gx + (xx * ss - xs * xs) * gy + (xy * xs - xx * ys) * gs);
      os = id * (c02 * gx + (xy * xs - xx * ys) * gy + (xx * yy - xy * xy) * gs);
      int mxs = (ox > .6f && x < w - 2) - (ox < -.6f && x > 1), mys = (oy > .6f && y < h - 2) - (oy < -.6f && y > 1);
      if (!mxs && !mys) {
        val = d + .5f * (gx * ox + gy * oy + gs * os);
        float tr = xx + yy, dt = xx * yy - xy * xy;
        conv = fabsf(ox) < 1.5f && fabsf(oy) < 1.5f && fabsf(os) < 1.5f && fabsf(val) > peak && dt > 0 &&
               tr * tr * edge < (edge + 1) * (edge + 1) * dt;
        break;
      }
      x += mxs;
      y += mys;
    }
    if (!conv)
      continue;
    float sf = s + os;
    if (sf < 0 || sf > NS - 1)
      continue;
    int i = atomicAdd(&ncand[img], 1);
    if (i < M) {
      float key = o + sf / 3.f;
      cand[(size_t)img * M + i] = {x + ox, y + oy, sf, key};
      atomicAdd(&hist[img * BINS + min(BINS - 1, (int)(key * 128.f))], 1);
    }
  }
#undef D
}

// histogram threshold instead of a sort: keep the K coarsest keypoints per image
__global__ void k_select(const Cand *cand, const int *ncand, const int *hist, Cand *sel, int *nsel, int M, int K) {
  __shared__ int tb;
  int img = blockIdx.x, id = threadIdx.x;
  if (id == 0) {
    int a = 0, b = BINS - 1;
    for (; b >= 0; b--) {
      a += hist[img * BINS + b];
      if (a >= K)
        break;
    }
    tb = b;
  }
  __syncthreads();
  int n = min(ncand[img], M);
  for (int pass = 0; pass < 2; pass++) {
    for (int i = id; i < n; i += blockDim.x) {
      Cand c = cand[(size_t)img * M + i];
      int b = min(BINS - 1, (int)(c.key * 128.f));
      if (pass == 0 ? b > tb : b == tb) {
        int j = atomicAdd(&nsel[img], 1);
        if (j < K)
          sel[(size_t)img * K + j] = c;
      }
    }
    __syncthreads();
  }
}

// one block per keypoint: orientation, then descriptor(s)
__global__ void k_describe(const float *__restrict__ G, const int2 *__restrict__ size, const Cand *__restrict__ sel,
                           const int *__restrict__ nsel, int K, float4 *okp, uint8_t *odesc, int *ocnt, int imgBase,
                           size_t npix, int maxOri) {
  __shared__ int h[128];
  __shared__ float oh[36];
  __shared__ float ori[2];
  __shared__ int nori, slot;
  __shared__ float nrm[32];
  const int img = blockIdx.y, k = blockIdx.x, id = threadIdx.x, nt = blockDim.x;
  if (k >= min(nsel[img], K))
    return;
  const Cand c = sel[(size_t)img * K + k];
  const int o = min(7, max(0, (int)floorf(c.key - c.s / 3.f + .5f)));
  const int ow = c_oct[o].w, w = size[img].x >> o, hh = size[img].y >> o;
  const int lv = min(NS - 1, max(0, (int)(c.s + .5f)));
  const float *g = G + c_oct[o].off + lv * npix + (size_t)img * ow * c_oct[o].h;
  const float sig = 1.6f * exp2f(c.s / 3.f);
  const int xi = (int)(c.x + .5f), yi = (int)(c.y + .5f);
  for (int i = id; i < 36; i += nt)
    h[i] = 0;
  __syncthreads();
  {
    const float sw = 1.5f * sig;
    const int r = max(1, (int)(3.f * sw));
    const int d = 2 * r + 1;
    for (int i = id; i < d * d; i += nt) {
      int x = xi + i % d - r, y = yi + i / d - r;
      if (x < 1 || y < 1 || x >= w - 1 || y >= hh - 1)
        continue;
      float dx = x - c.x, dy = y - c.y, r2 = dx * dx + dy * dy;
      if (r2 >= r * r + .6f)
        continue;
      const float *p = g + (size_t)y * ow + x;
      float gx = .5f * (p[1] - p[-1]), gy = .5f * (p[ow] - p[-ow]);
      float m = sqrtf(gx * gx + gy * gy) * expf(-r2 / (2 * sw * sw));
      float b = atan2f(gy, gx) * (36.f / 6.2831853f);
      if (b < 0)
        b += 36.f;
      int b0 = (int)(b - .5f + 36.f) % 36;
      float f = b - .5f;
      f -= floorf(f);
      atomicAdd(&h[b0], (int)(m * (1 - f) * 1048576.f));
      atomicAdd(&h[(b0 + 1) % 36], (int)(m * f * 1048576.f));
    }
  }
  __syncthreads();
  if (id == 0) {
    for (int i = 0; i < 36; i++)
      oh[i] = h[i];
    float t[36];
    for (int it = 0; it < 6; it++) {
      for (int i = 0; i < 36; i++)
        t[i] = (oh[(i + 35) % 36] + oh[i] + oh[(i + 1) % 36]) / 3.f;
      for (int i = 0; i < 36; i++)
        oh[i] = t[i];
    }
    float m1 = 0;
    int i1 = -1;
    for (int i = 0; i < 36; i++)
      if (oh[i] > m1)
        m1 = oh[i], i1 = i;
    float m2 = 0;
    int i2 = -1;
    for (int i = 0; i < 36; i++)
      if (i != i1 && oh[i] > .8f * m1 && oh[i] > oh[(i + 35) % 36] && oh[i] > oh[(i + 1) % 36] && oh[i] > m2)
        m2 = oh[i], i2 = i;
    nori = 0;
    int id2[2] = {i1, i2};
    for (int j = 0; j < maxOri; j++)
      if (id2[j] >= 0) {
        int i = id2[j];
        float a = oh[(i + 35) % 36], b = oh[(i + 1) % 36];
        float di = -.5f * (b - a) / (b + a - 2 * oh[i]);
        ori[nori++] = (i + di + .5f) * (6.2831853f / 36.f);
      }
  }
  __syncthreads();
  const int no = nori;
  const float sc = (float)(1 << o);
  for (int q = 0; q < no; q++) {
    __syncthreads();
    for (int i = id; i < 128; i += nt)
      h[i] = 0;
    if (id == 0)
      slot = atomicAdd(&ocnt[imgBase + img], 1);
    __syncthreads();
    if (slot >= K)
      return;
    const float th = ori[q], ct = cosf(th), st = sinf(th), SB = 3.f * sig, iSB = 1.f / SB;
    const int r = min(60, (int)(SB * 3.5355339f + .5f));
    const int d = 2 * r + 1;
    for (int i = id; i < d * d; i += nt) {
      int x = xi + i % d - r, y = yi + i / d - r;
      if (x < 1 || y < 1 || x >= w - 1 || y >= hh - 1)
        continue;
      float dx = x - c.x, dy = y - c.y;
      float nx = (ct * dx + st * dy) * iSB, ny = (-st * dx + ct * dy) * iSB;
      if (fabsf(nx) >= 2.5f || fabsf(ny) >= 2.5f)
        continue;
      const float *p = g + (size_t)y * ow + x;
      float gx = .5f * (p[1] - p[-1]), gy = .5f * (p[ow] - p[-ow]);
      float m = sqrtf(gx * gx + gy * gy) * expf(-(nx * nx + ny * ny) * .125f) * 1048576.f;
      float a = (atan2f(gy, gx) - th) * (8.f / 6.2831853f);
      a -= 8.f * floorf(a * .125f);
      float bx = nx + 1.5f, by = ny + 1.5f;
      int ix = (int)floorf(bx), iy = (int)floorf(by), ia = (int)a;
      float fx = bx - ix, fy = by - iy, fa = a - ia;
      ia &= 7;
      for (int u = 0; u < 2; u++) {
        int yy = iy + u;
        if (yy < 0 || yy > 3)
          continue;
        float my = m * (u ? fy : 1 - fy);
        for (int v = 0; v < 2; v++) {
          int xx = ix + v;
          if (xx < 0 || xx > 3)
            continue;
          float mx = my * (v ? fx : 1 - fx);
          int base = (yy * 4 + xx) * 8;
          atomicAdd(&h[base + ia], (int)(mx * (1 - fa)));
          atomicAdd(&h[base + ((ia + 1) & 7)], (int)(mx * fa));
        }
      }
    }
    __syncthreads();
// L2 normalise, clamp .2, then RootSIFT (L1 + sqrt) -> uint8 *512
#define LANES 32
    float n2 = 0;
    if (id < LANES) {
      for (int i = id; i < 128; i += LANES)
        n2 += (float)h[i] * h[i];
      nrm[id] = n2;
    }
    __syncthreads();
    float s2 = 0;
    for (int i = 0; i < LANES; i++)
      s2 += nrm[i];
    __syncthreads();
    float inv = 1.f / sqrtf(s2 + 1e-6f), l1 = 0;
    if (id < LANES) {
      for (int i = id; i < 128; i += LANES)
        l1 += fminf(h[i] * inv, .2f);
      nrm[id] = l1;
    }
    __syncthreads();
    float s1 = 0;
    for (int i = 0; i < LANES; i++)
      s1 += nrm[i];
    size_t out = (size_t)(imgBase + img) * K + slot;
    for (int i = id; i < 128; i += nt)
      odesc[out * 128 + i] = (uint8_t)fminf(255.f, 512.f * sqrtf(fminf(h[i] * inv, .2f) / (s1 + 1e-12f)) + .5f);
    if (id == 0)
      okp[out] = make_float4(c.x * sc + .5f, c.y * sc + .5f, sig * sc, th);
  }
}

API void *fs_sift_create(int B, int W, int H, int K) {
  Sift *s = new Sift();
  s->B = B;
  s->W = W;
  s->H = H;
  s->K = K;
  s->M = max(4 * K, 16384);
  int no = 0;
  size_t off = 0;
  for (; no < 7 && (min(W, H) >> no) >= 24; no++) {
    s->oct[no] = {W >> no, H >> no, off};
    off += (size_t)(W >> no) * (H >> no) * B;
  }
  s->no = no;
  s->npix = off;
  CK(cudaMalloc(&s->G, off * NS * sizeof(float)));
  CK(cudaMalloc(&s->cand, (size_t)B * s->M * sizeof(Cand)));
  CK(cudaMalloc(&s->ncand, B * 4));
  CK(cudaMalloc(&s->hist, (size_t)B * BINS * 4));
  CK(cudaMalloc(&s->sel, (size_t)B * K * sizeof(Cand)));
  CK(cudaMalloc(&s->nsel, B * 4));
  float kk[2][NS][R + 1] = {};
  int rr[2][NS];
  for (int f = 0; f < 2; f++)
    for (int i = 0; i < NS; i++) {
      double sg = 1.6 * pow(2., i / 3.), b = f ? .5 : 1.6, v = sg * sg - b * b, sd = v > 1e-9 ? sqrt(v) : 0;
      int r = sd > 0 ? (int)ceil(3 * sd) : 0;
      if (r > R)
        r = R;
      rr[f][i] = r;
      double sum = 0;
      for (int k = -r; k <= r; k++)
        sum += sd > 0 ? exp(-k * k / (2 * sd * sd)) : 1;
      for (int k = 0; k <= r; k++)
        kk[f][i][k] = (sd > 0 ? exp(-k * k / (2 * sd * sd)) : 1) / sum;
    }
  CK(cudaMemcpyToSymbol(c_k, kk, sizeof kk));
  CK(cudaMemcpyToSymbol(c_r, rr, sizeof rr));
  CK(cudaMemcpyToSymbol(c_oct, s->oct, sizeof s->oct));
  return s;
}
API void fs_sift_destroy(void *p) {
  Sift *s = (Sift *)p;
  cudaFree(s->G);
  cudaFree(s->cand);
  cudaFree(s->ncand);
  cudaFree(s->hist);
  cudaFree(s->sel);
  cudaFree(s->nsel);
  delete s;
}
// img: uint8 [n,H,W] on device; size: int2 [n]; outputs indexed from imgBase
API void fs_sift_run(void *p, const uint8_t *img, const int2 *size, int n, int imgBase, float4 *kp, uint8_t *desc,
                     int *cnt, float peak, float edge, int maxOri) {
  Sift *s = (Sift *)p;
  const int B = n;
  CK(cudaMemsetAsync(s->ncand, 0, B * 4));
  CK(cudaMemsetAsync(s->nsel, 0, B * 4));
  CK(cudaMemsetAsync(s->hist, 0, (size_t)B * BINS * 4));
  for (int o = 0; o < s->no; o++) {
    int ow = s->oct[o].w, oh = s->oct[o].h;
    float *G = s->G + s->oct[o].off;
    dim3 g((ow + T - 1) / T, (oh + T - 1) / T, B);
    if (o == 0)
      k_blur<1><<<g, 256>>>(img, nullptr, G, size, s->W, s->H, 0, 0, ow, oh, s->npix);
    else
      k_blur<0><<<g, 256>>>(nullptr, s->G + s->oct[o - 1].off + 3 * s->npix, G, size, s->W, s->H, s->oct[o - 1].w, o,
                            ow, oh, s->npix);
    k_detect<<<dim3((ow + 31) / 32, (oh + 7) / 8, B), dim3(32, 8)>>>(G, size, s->cand, s->ncand, s->hist, s->M, o, ow,
                                                                     oh, s->npix, peak, edge);
  }
  k_select<<<B, 256>>>(s->cand, s->ncand, s->hist, s->sel, s->nsel, s->M, s->K);
  k_describe<<<dim3(s->K, B), 64>>>(s->G, size, s->sel, s->nsel, s->K, kp, desc, cnt, imgBase, s->npix, maxOri);
}
