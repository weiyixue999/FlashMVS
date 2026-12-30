// Reuse the same PatchMatch code as standalone FlashMVS. All torch pointers use
// the default stream on one GPU. No dataset-specific data or camera constants.
#include "mvs.cu"
#include "vectors.cuh"
#include "shared.cuh"
#include "surface.cuh"
