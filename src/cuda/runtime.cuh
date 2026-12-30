#pragma once

#include "camera.cuh"

#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(e)                                                                              \
    do {                                                                                           \
        cudaError_t err = (e);                                                                     \
        if (err != cudaSuccess)                                                                    \
            throw std::runtime_error(std::string(#e) + " at line " + std::to_string(__LINE__) +    \
                                     ": " + cudaGetErrorString(err));                              \
    } while (0)

// One owner per reconstruction. Buffers remain valid until all downloads finish.
struct Context {
    Context() = default;
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    std::vector<void*> ptrs;
    cudaArray_t arrays[3] = {};
    Texture textures[3] = {};
    template <class T> T* alloc(size_t n) {
        T* p;
        CUDA_CHECK(cudaMalloc(&p, sizeof(T) * n));
        ptrs.push_back(p);
        return p;
    }
    template <class T> T* load(const T* h, size_t n) {
        auto p = alloc<T>(n);
        CUDA_CHECK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    void texture(int level, unsigned char* src, int w, int h, int n) {
        auto fmt = cudaCreateChannelDesc<unsigned char>();
        auto ext = make_cudaExtent(w, h, n);
        CUDA_CHECK(cudaMalloc3DArray(&arrays[level], &fmt, ext, cudaArrayLayered));
        cudaMemcpy3DParms cp = {};
        cp.srcPtr = make_cudaPitchedPtr(src, w, w, h);
        cp.dstArray = arrays[level];
        cp.extent = ext;
        cp.kind = cudaMemcpyDeviceToDevice;
        CUDA_CHECK(cudaMemcpy3D(&cp));
        cudaResourceDesc res = {};
        res.resType = cudaResourceTypeArray;
        res.res.array.array = arrays[level];
        cudaTextureDesc desc = {};
        desc.addressMode[0] = desc.addressMode[1] = cudaAddressModeClamp;
        desc.filterMode = cudaFilterModeLinear;
        desc.readMode = cudaReadModeNormalizedFloat;
        CUDA_CHECK(cudaCreateTextureObject(&textures[level], &res, &desc, nullptr));
    }
    ~Context() {
        for (auto t : textures) {
            if (t) {
                cudaDestroyTextureObject(t);
            }
        }
        for (auto a : arrays) {
            if (a) {
                cudaFreeArray(a);
            }
        }
        for (auto p : ptrs) {
            cudaFree(p);
        }
    }
};
