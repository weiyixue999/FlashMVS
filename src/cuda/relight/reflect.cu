// Per-vertex angular observations and discretized visibility response.
// Shared directional shadow rasterization. Unlike a fixed sky approximation
// the caller fits the radiance of each incoming direction on this scene.
#include "shadow.cuh"
namespace reflectance {
__global__ void response(sky::Map m, const sky::Light* direction, const V3* pos, const V3* normal,
                         int n, U8* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    sky::Light l = *direction;
    float cosine = dot(normal[i], l.dir);
    if (cosine <= 0) {
        out[i] = 0;
        return;
    }
    V3 p = m.project(pos[i], l);
    float bias = 1.f + .85f / fmaxf(.12f, cosine);
    int x = __float2int_rd(p.x - .5f), y = __float2int_rd(p.y - .5f);
    float fx = p.x - x - .5f, fy = p.y - y - .5f;
    float occluded = 0;
    for (int a = 0; a <= 1; a++) {
        for (int b = 0; b <= 1; b++) {
            if (unsigned(x + a) >= unsigned(m.size) || unsigned(y + b) >= unsigned(m.size)) {
                continue;
            }
            float z = m.depth[(y + b) * m.size + x + a] * (1.f / 4096.f);
            occluded += (a ? fx : 1 - fx) * (b ? fy : 1 - fy) * sat((z - p.z - bias) * .60f);
        }
    }
    out[i] = pack8((1 - occluded) * cosine);
}

// Estimate the radiance of surface points seen from several different
// angles. Reject occluders and reduce confidence if the projected pixel
// may be on an edge. A neutral directional change is a stronger gloss cue
// than inconsistent color caused by geometric misalignment.
__global__ void observations(Scene s, const V3* pos, const V3* normal, const uchar3* backup, int nv,
                             float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nv) {
        return;
    }
    V3 p = pos[i], n = normal[i];
    float sw = 0, w2 = 0, sum2 = 0, mean2 = 0;
    V3 sum = v3(0.f), view = v3(0.f);
    const V3 vis = vec(.2126f, .7152f, .0722f);
    for (int j = 0; j < s.n; j++) {
        auto& c = s.cams[j];
        V3 d = at(c, p);
        if (d.z <= 0) {
            continue;
        }
        float u = c.fx * d.x / d.z + c.cx, v = c.fy * d.y / d.z + c.cy;
        if (u < 2 || u > s.w - 2 || v < 2 || v > s.h - 2) {
            continue;
        }
        int k = (j * s.h + int(v)) * s.w + int(u);
        int support = s.support[k];
        float err = s.z[k] / d.z - 1;
        if (!support || support == 255 || fabsf(err) > .013f) {
            continue;
        }
        V3 dir = unit(center(c) - p);
        float facing = dot(n, dir);
        if (facing < .12f) {
            continue;
        }
        float w =
            (.15f + .85f * facing * facing) * sat(.15f + .14f * support) / (1 + 41000 * err * err);
        // A sub-pixel box average is less susceptible to texture edges.
        V3 a = (s.color(j, u - .42f, v) + s.color(j, u + .42f, v) + s.color(j, u, v - .42f) +
                s.color(j, u, v + .42f)) *
               .25f;
        float l = dot(a, vis);
        sum += w * a;
        view += w * dir;
        sum2 += w * sq(a);
        mean2 += w * l * l;
        sw += w;
        w2 += w * w;
    }
    const uchar3 col = backup[i];
    V3 diffuse = vec(col.x, col.y, col.z) * (1.f / 255);
    float gloss = 0, confidence = 0;
    if (sw > 1.e-7f) {
        V3 rgb = sum / sw;
        float lum = dot(rgb, vis);
        float variance = fmaxf(0, mean2 / sw - lum * lum);
        float chroma = fmaxf(0, sum2 / sw - sq(rgb) - variance * 3.f);
        float baseline = sat((1.f - sq(view / sw)) * 6.f);
        float seen = sw * sw / fmaxf(w2, 1.e-15f);
        confidence = sat(.6f * sw) * sat(.25f * seen);
        float spec = sqrtf(variance) / (lum + .10f);
        gloss = sat((spec - .038f) * 5.3f) * sat((seen - 2) * .28f) * baseline /
                (1 + chroma / (variance + .0007f));
        float pull = fminf(.18f * lum, sqrtf(variance) * (.15f + .48f * gloss));
        diffuse = clamp3(rgb - v3(pull), 0, 1);
    }
    out += i * 5;
    out[0] = diffuse.x;
    out[1] = diffuse.y;
    out[2] = diffuse.z;
    out[3] = confidence;
    out[4] = gloss;
}
} // namespace reflectance
extern "C" int transfer_matrix(const V3* pos, const V3* normal, const int3* tri, int nv, int nf,
                               const sky::Light* lights, int n, int res, float extent, int* depth,
                               U8* matrix, char* err) {
    try {
        sky::Map m{res, res / (2 * extent), {0, 0, 0}, depth};
        for (int j = 0; j < n; j++) {
            CUDA_CHECK(cudaMemset(depth, 0x80, size_t(res) * res * sizeof(int)));
            sky::cast<<<(nf + 127) / 128, 128>>>(m, lights + j, pos, tri, nf);
            reflectance::response<<<(nv + 255) / 256, 256>>>(m, lights + j, pos, normal, nv,
                                                             matrix + size_t(j) * nv);
        }
        FINISH;
    }
    FAILED
}
extern "C" int vertex_photometry(int n, int w, int h, int W, int H, const U8* rgb,
                                 const Camera* cams, const float* z, const U8* support, const V3* p,
                                 const V3* normals, const uchar3* colors, int nv, float* out,
                                 char* err) {
    try {
        Scene v{{rgb, W, H}, cams, z, nullptr, support, n, w, h};
        reflectance::observations<<<(nv + 127) / 128, 128>>>(v, p, normals, colors, nv, out);
        FINISH;
    }
    FAILED
}

// Approximate the screen area represented by a vertex across the capture.
// A projected pixel with reliable matching and texture gets more atlas space
// than an equally large patch seen only at a grazing angle in one image.
namespace reflectance {
__global__ void priority(Scene s, const V3* pos, const V3* normal, int nv, float range,
                         float* score) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nv) {
        return;
    }
    V3 p = pos[i], n = normal[i];
    float area = 0, detail = 0;
    int samples = min(s.n, 64);
    const V3 Y = vec(.2126f, .7152f, .0722f);
    for (int v = 0; v < samples; v++) {
        int j = ((2 * v + 1) * s.n) / (2 * samples);
        auto& c = s.cams[j];
        V3 d = at(c, p);
        if (d.z <= 0) {
            continue;
        }
        float u = c.fx * d.x / d.z + c.cx, t = c.fy * d.y / d.z + c.cy;
        if (u < 2 || u >= s.w - 2 || t < 2 || t >= s.h - 2) {
            continue;
        }
        int k = (j * s.h + int(t)) * s.w + int(u);
        int support = s.support[k];
        float err = s.z[k] / d.z - 1;
        if (support == 0 || support == 255 || fabsf(err) > .018f) {
            continue;
        }
        float cosine = dot(n, unit(center(c) - p));
        if (cosine < .15f) {
            continue;
        }
        float reconstruction = .40f + .6f * sat(.24f * support);
        float x = (u * 2 - s.w) / s.w, y = (t * 2 - s.h) / s.h;
        float center = 1.f / (1.f + .9f * (x * x + y * y));
        float w = reconstruction * center * cosine / (1 + 19000 * err * err);
        float scale = clamp_score(range / d.z, .16f, 2.4f);
        w *= scale * scale;
        float a = u * s.im.w / s.w, b = t * s.im.h / s.h;
        int U = int(a), T = int(b);
        V3 dx = s.im.fetch(j, U - 1, T) - s.im.fetch(j, U + 1, T);
        V3 dy = s.im.fetch(j, U, T - 1) - s.im.fetch(j, U, T + 1);
        float contrast = sat((fabsf(dot(dx, Y)) + fabsf(dot(dy, Y))) * 5.0f);
        area += w;
        detail += contrast * w;
    }
    float texture = detail / fmaxf(area, .08f);
    score[i] = sqrtf((area + .03f) / samples) * (.52f + texture);
}
} // namespace reflectance
extern "C" int screen_density(int n, int w, int h, int W, int H, const U8* rgb, const Camera* cams,
                              const float* z, const U8* support, const V3* p, const V3* normals,
                              int nv, float range, float* weight, char* err) {
    try {
        Scene v{{rgb, W, H}, cams, z, nullptr, support, n, w, h};
        reflectance::priority<<<(nv + 127) / 128, 128>>>(v, p, normals, nv, range, weight);
        FINISH;
    }
    FAILED
}
