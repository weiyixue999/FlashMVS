// Encode color maps on the GPU. The encoder workspace persists only for the
// lifetime of this thread. Captured frames and compressed output are not saved.
#include "../runtime.cuh"
#include "vectors.cuh"
#include <nvjpeg.h>
#define JPEG(op)                                                                                   \
    do {                                                                                           \
        auto status = (op);                                                                        \
        if (status != NVJPEG_STATUS_SUCCESS)                                                       \
            throw std::runtime_error(std::string(#op) + " failed with nvJPEG code " +              \
                                     std::to_string(int(status)));                                 \
    } while (0)
namespace compress {
struct Codec {
    nvjpegHandle_t ctx = nullptr;
    nvjpegEncoderState_t state = nullptr;
    nvjpegEncoderParams_t params = nullptr;
    int device = -1;
    int quality = -1;
    void release() {
        if (params) {
            nvjpegEncoderParamsDestroy(params);
        }
        if (state) {
            nvjpegEncoderStateDestroy(state);
        }
        if (ctx) {
            nvjpegDestroy(ctx);
        }
        params = nullptr;
        state = nullptr;
        ctx = nullptr;
        device = -1;
    }
    void init() {
        int current = -1;
        CUDA_CHECK(cudaGetDevice(&current));
        if (device == current) {
            return;
        }
        if (device != -1) {
            throw std::runtime_error("Use one CUDA device per encoding thread");
        }
        release();
        JPEG(nvjpegCreateSimple(&ctx));
        JPEG(nvjpegEncoderStateCreate(ctx, &state, 0));
        JPEG(nvjpegEncoderParamsCreate(ctx, &params, 0));
        JPEG(nvjpegEncoderParamsSetSamplingFactors(params, NVJPEG_CSS_444, 0));
        device = current;
    }
    ~Codec() {
        release();
    }
};
__global__ void pack(int n, const uchar4* a, uchar3* rgb) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) {
        auto p = a[k];
        rgb[k] = make_uchar3(p.x, p.y, p.z);
    }
}
__global__ void rough(int size, const uchar4* a, uchar4* b, int packed) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= size * size / 4) {
        return;
    }
    int i = k / (size / 2) * (size * 2) + k % (size / 2) * 2;
    int q = a[i].y + a[i + 1].y + a[i + size].y + a[i + size + 1].y;
    U8 g = (q + 2) / 4;
    int ao = a[i].x + a[i + 1].x + a[i + size].x + a[i + size + 1].x;
    b[k] = packed ? make_uchar4((ao + 2) / 4, g, 0, 255) : make_uchar4(g, g, g, 255);
}
} // namespace compress
extern "C" int jpeg_map(int size, const uchar4* src, int quality, uchar3* buffer, U8* compressed,
                        int capacity, char* err) {
    try {
        static thread_local compress::Codec codec;
        codec.init();
        compress::pack<<<(size * size + 255) / 256, 256>>>(size * size, src, buffer);
        nvjpegImage_t image = {};
        image.channel[0] = reinterpret_cast<U8*>(buffer);
        image.pitch[0] = 3 * size;
        if (codec.quality != quality) {
            JPEG(nvjpegEncoderParamsSetQuality(codec.params, quality, 0));
            codec.quality = quality;
        }
        JPEG(nvjpegEncodeImage(codec.ctx, codec.state, codec.params, &image, NVJPEG_INPUT_RGBI,
                               size, size, 0));
        size_t length = 0;
        JPEG(nvjpegEncodeRetrieveBitstream(codec.ctx, codec.state, nullptr, &length, 0));
        CUDA_CHECK(cudaStreamSynchronize(0));
        if (length > size_t(capacity) || length == 0) {
            throw std::runtime_error("Invalid JPEG size");
        }
        JPEG(nvjpegEncodeRetrieveBitstreamDevice(codec.ctx, codec.state, compressed, &length, 0));
        CUDA_CHECK(cudaStreamSynchronize(0));
        return int(length);
    }
    FAILED
}
extern "C" int rough_map(int size, const uchar4* src, uchar4* dst, int packed, char* err) {
    try {
        compress::rough<<<(size * size / 4 + 255) / 256, 256>>>(size, src, dst, packed);
        FINISH;
    }
    FAILED
}
