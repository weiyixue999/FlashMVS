"""ctypes binding to the CUDA library. Tensors are passed as raw device pointers."""

import ctypes, os, torch

_L = ctypes.CDLL(os.environ.get("WISHMVS_SFM_LIBRARY", os.path.join(os.path.dirname(__file__), "libflashsfm.so")))


def _c(a):
    if isinstance(a, torch.Tensor):
        assert a.is_contiguous(), "raw pointers need contiguous tensors"
        return ctypes.c_void_p(a.data_ptr())
    if isinstance(a, bool) or isinstance(a, int):
        return ctypes.c_int(a)
    if isinstance(a, float):
        return ctypes.c_float(a)
    return a


def call(name, *a, ret=None):
    f = getattr(_L, name)
    f.restype = ret
    return f(*[_c(x) for x in a])
