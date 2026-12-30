"""CPU tangent projection with positive orientation and cross-chart padding."""
import ctypes as C
import functools
from pathlib import Path
import numpy as np


@functools.lru_cache(maxsize=1)
def load():
    lib=C.CDLL(str(Path(__file__).resolve().parent.parent/'libunwrap.so'))
    fn=lib.tangent_atlas
    fn.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_void_p]+[C.c_int]*3+[C.c_float]+[C.c_void_p]*6
    fn.restype=C.c_int
    return fn


def unwrap(x,f,res,padding=4,weights=None,budget=640,cosine=.47):
    x=np.ascontiguousarray(x,np.float32)
    f=np.ascontiguousarray(f,np.int32)
    if len(f.shape)!=2 or len(x.shape)!=2 or f.shape[1]!=3 or x.shape[1]!=3:
        raise ValueError('Expected Nx3 positions and Mx3 triangle indices')
    if weights is None:weights=np.ones(len(f),np.float32)
    w=np.ascontiguousarray(weights,np.float32)
    if w.shape!=(len(f),) or not (w>0).all() or not np.isfinite(w).all() or not np.isfinite(x).all():
        raise ValueError('Nonfinite geometry or invalid density weights')
    order=np.empty(f.size,np.int32)
    tri=np.empty_like(f)
    uv=np.empty((f.size,2),np.float32)
    charts=C.c_int()
    density=C.c_float()
    err=C.create_string_buffer(1024)
    count=load()(x.ctypes.data,len(x),f.ctypes.data,len(f),w.ctypes.data,res,padding,budget,cosine,
                 order.ctypes.data,tri.ctypes.data,uv.ctypes.data,C.byref(charts),C.byref(density),err)
    if count<0:raise ValueError(err.value.decode())
    return order[:count],tri,uv[:count],[res,res],charts.value
