"""The Python / CUDA boundary. Only this module needs to know the native ABI."""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from .config import LIBRARY, Settings
from .formats import POINT
from .scene import Scene

_READY = ct.CFUNCTYPE(None, ct.c_int, ct.c_int)


class _Settings(ct.Structure):
    # Same memory layout as Settings in src/cuda/mvs.cu.
    _fields_ = [
        ("device", ct.c_int),
        ("images", ct.c_int),
        ("width", ct.c_int),
        ("height", ct.c_int),
        ("views", ct.c_int),
        ("extra_rounds", ct.c_int),
        ("min_views", ct.c_int),
        ("completion", ct.c_int),
        ("slots", ct.c_int),
        ("capacity", ct.c_int),
        ("voxel", ct.c_float),
        ("ncc", ct.c_float),
        ("relative", ct.c_float),
        ("reprojection", ct.c_float),
    ]


class _Buffers(ct.Structure):
    _fields_ = [
        (name, ct.c_void_p)
        for name in ("bgr", "cameras", "seeds", "origin", "depth", "normal", "support", "points")
    ]


def load():
    if not LIBRARY.is_file():
        raise FileNotFoundError("Build the CUDA library with bash build.sh")
    library = ct.CDLL(str(LIBRARY))
    library.init_device.argtypes = [ct.c_int]
    library.parse_table.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_size_t, ct.c_void_p, ct.c_void_p]
    library.flashmvs_run.argtypes = [
        ct.POINTER(_Settings),
        ct.POINTER(_Buffers),
        _READY,
        ct.c_char_p,
    ]
    library.flashmvs_run.restype = ct.c_int
    return library


def initialize(library, device: int):
    status = library.init_device(device)
    if status:
        raise RuntimeError(f"CUDA initialization failed on device {device} (error {status})")


def grid_slots(pixels: int) -> int:
    """Leave space for scenes spanning many distinct surfaces, such as Bonsai."""
    return max(2**18, 1 << (pixels // 2).bit_length())


@dataclass
class Output:
    depth: np.ndarray
    normal: np.ndarray
    points: np.ndarray
    support: np.ndarray
    slots: int


def allocate(cfg: Settings, n: int, h: int, w: int) -> Output:
    slots = cfg.slots or grid_slots(n * w * h)
    depth = np.empty((n, h, w), np.float32)
    normal = np.empty((n, 3, h, w), np.float32)
    points = np.empty(min(n * w * h, slots), POINT)

    # Parallel first touch avoids page faults on the blocking download thread.
    def touch(rows):
        rows.reshape(-1).view(np.uint8)[::4096] = 0

    workers = min(cfg.threads, 16)
    with ThreadPoolExecutor(workers) as pool:
        chunks = (part for a in (depth, normal, points) for part in np.array_split(a, workers))
        list(pool.map(touch, chunks))
    return Output(depth, normal, points, np.empty_like(depth, dtype=np.uint8), slots)


def solve(library, cfg: Settings, scene: Scene, out: Output, on_ready) -> int:
    n, h, w = out.depth.shape
    settings = _Settings(
        device=cfg.device,
        images=n,
        width=w,
        height=h,
        views=cfg.views,
        extra_rounds=cfg.extra,
        min_views=cfg.min_views,
        completion=0 if cfg.no_recover else (1 if cfg.no_planar else 2),
        slots=out.slots,
        capacity=len(out.points),
        voxel=scene.voxel,
        ncc=cfg.ncc,
        relative=cfg.relative,
        reprojection=cfg.reproj,
    )
    buffers = _Buffers(
        bgr=scene.photos.ctypes.data,
        cameras=scene.cameras.ctypes.data,
        seeds=scene.seeds.ctypes.data,
        origin=scene.origin.ctypes.data,
        depth=out.depth.ctypes.data,
        normal=out.normal.ctypes.data,
        support=out.support.ctypes.data,
        points=out.points.ctypes.data,
    )
    # ctypes callbacks cannot propagate exceptions across the C boundary.
    failures = []

    @_READY
    def ready(first, count):
        try:
            on_ready(first, count)
        except Exception as exc:
            failures.append(exc)

    error = ct.create_string_buffer(1024)
    count = library.flashmvs_run(ct.byref(settings), ct.byref(buffers), ready, error)
    if count < 0:
        raise RuntimeError(error.value.decode("utf-8", errors="replace"))
    if not count:
        raise RuntimeError("No samples passed multi-view consistency")
    if failures:
        raise failures[0]
    return count
