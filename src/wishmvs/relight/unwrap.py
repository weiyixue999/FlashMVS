"""CPU tangent projection with positive orientation and cross-chart padding."""

import ctypes as C
import functools

import numpy as np

from .geometry import library


@functools.lru_cache(maxsize=1)
def load():
    lib = library()
    fn = lib.tangent_atlas
    fn.argtypes = (
        [C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_void_p]
        + [C.c_int] * 3
        + [C.c_float]
        + [C.c_void_p] * 6
    )
    fn.restype = C.c_int
    return fn


def unwrap(x, f, res, padding=4, weights=None, budget=640, cosine=0.47):
    x = np.ascontiguousarray(x, np.float32)
    f = np.ascontiguousarray(f, np.int32)
    if len(f.shape) != 2 or len(x.shape) != 2 or f.shape[1] != 3 or x.shape[1] != 3:
        raise ValueError("Expected Nx3 positions and Mx3 triangle indices")
    if weights is None:
        weights = np.ones(len(f), np.float32)
    w = np.ascontiguousarray(weights, np.float32)
    if (
        w.shape != (len(f),)
        or not (w > 0).all()
        or not np.isfinite(w).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Nonfinite geometry or invalid density weights")
    order = np.empty(f.size, np.int32)
    tri = np.empty_like(f)
    uv = np.empty((f.size, 2), np.float32)
    charts = C.c_int()
    density = C.c_float()
    err = C.create_string_buffer(1024)
    count = load()(
        x.ctypes.data,
        len(x),
        f.ctypes.data,
        len(f),
        w.ctypes.data,
        res,
        padding,
        budget,
        cosine,
        order.ctypes.data,
        tri.ctypes.data,
        uv.ctypes.data,
        C.byref(charts),
        C.byref(density),
        err,
    )
    if count < 0:
        raise ValueError(err.value.decode())
    return order[:count], tri, uv[:count], [res, res], charts.value


def chart_inputs(x, f, weighted, res, parallel):
    x = np.ascontiguousarray(x, np.float32)
    f = np.ascontiguousarray(f, np.int32)
    if x.ndim != 2 or f.ndim != 2 or x.shape[1] != 3 or f.shape[1] != 3:
        raise ValueError("Expected position and triangle arrays")
    lib = library()
    fn = lib.chart_inputs
    fn.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_int, C.c_int] + [C.c_void_p] * 4
    fn.restype = C.c_int
    n = np.empty_like(x)
    w = np.empty(len(f), np.float32)
    index = np.empty(len(f), np.int32)
    err = C.create_string_buffer(1024)
    depth = 2 if parallel and len(f) >= 32000 and res >= 2048 else 0
    status = fn(
        x.ctypes.data,
        len(x),
        f.ctypes.data,
        len(f),
        int(weighted),
        depth,
        n.ctypes.data,
        w.ctypes.data,
        index.ctypes.data,
        err,
    )
    if status < 0:
        raise ValueError(err.value.decode())
    groups = np.split(index, np.arange(1, 1 << depth) * len(f) // (1 << depth))
    return n, w, groups


def quadrants(x, f, res, padding, weights, groups):
    """Partition a large surface spatially. Only UV vertices at cuts repeat."""
    from concurrent.futures import ThreadPoolExecutor

    if len(groups) == 1:
        return unwrap(x, f, res, padding, weights)
    side = int(np.sqrt(len(groups)))
    if side * side != len(groups) or res % side:
        raise ValueError("Invalid atlas partition")

    def section(ids):
        # Retain a single indexing scheme. Local remapping is unnecessary.
        return unwrap(x, f[ids], res // side, padding, weights[ids])

    order = []
    uv = []
    count = 0
    n = 0
    t = np.empty_like(f)
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        for i, (m, faces, coords, _, nc) in enumerate(pool.map(section, groups)):
            t[groups[i]] = faces + n
            order.append(m)
            uv.append((coords + np.float32([i % side, i // side])) / side)
            n += len(m)
            count += nc
    return np.concatenate(order), t, np.vstack(uv), [res, res], count


def tangents(x, n, uv, t):
    """Construct orthonormal tangents per UV wedge of a positive chart."""
    x, n, uv = (np.ascontiguousarray(v, np.float32) for v in (x, n, uv))
    t = np.ascontiguousarray(t, np.int32)
    if (
        x.shape != (len(x), 3)
        or x.shape != n.shape
        or uv.shape != (len(x), 2)
        or t.shape != (len(t), 3)
    ):
        raise ValueError("Incompatible chart arrays")
    lib = library()
    fn = lib.chart_tangents
    fn.argtypes = [
        C.c_int,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
        C.c_int,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
    ]
    fn.restype = C.c_int
    buf = np.empty((len(x), 4), np.float32)
    err = C.create_string_buffer(1024)
    status = fn(
        len(x),
        x.ctypes.data,
        n.ctypes.data,
        uv.ctypes.data,
        len(t),
        t.ctypes.data,
        buf.ctypes.data,
        err,
    )
    if status < 0:
        raise ValueError(err.value.decode())
    return buf


def chart_mesh(x, f, res, density, gutter):
    """Pack a single atlas with density inferred from the input images."""
    n, weights, groups = chart_inputs(x, f, True, res, True)
    if density is not None:
        weights = density
    order, t, uv, shape, count = quadrants(x, f, res, gutter, weights, groups)
    return dict(X=x, N=n, T=t, order=order, uv=uv), dict(
        name="Scene",
        faces=len(f),
        vertices=len(x),
        uv_vertices=len(order),
        size=res,
        charts=count,
        extent=shape,
    )
