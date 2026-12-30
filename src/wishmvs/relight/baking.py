"""Bake consensus color, occlusion, roughness and tangent normals into a UV atlas."""

import numpy as np
import torch

from .frame import basis
from .geometry import BYTE, empty, native


def texels(
    s,
    frame,
    chart,
    size,
    fallback,
    material,
    softness=0.28,
    tolerance=0.022,
):
    if not 32 <= size <= 16384:
        raise ValueError("Use an atlas between 32 and 16384")
    A, origin, scale = basis(frame)
    X, N, T, ii, uv = [chart[k] for k in ("X", "N", "T", "order", "uv")]
    tex = empty(size, size, 4, dtype=BYTE)

    def gpu(a):
        return torch.from_numpy(np.ascontiguousarray(a)).cuda()

    # One gather on device per attribute. Upload positions only once for
    # all UV copies of a shared vertex.
    ids = gpu(ii)

    def expand(a):
        return gpu(a).index_select(0, ids)

    rotation = gpu(A)
    world = (expand(X) @ rotation) / scale + gpu(origin)
    normal = expand(N) @ rotation

    params = expand(material)
    albedo = empty(size, size, 4, dtype=BYTE)
    mr = empty(size, size, 4, dtype=BYTE)
    tangent = gpu(chart["tangent"][:, :3] @ A)
    normalmap = empty(size, size, 4, dtype=BYTE)
    native(
        "atlas",
        s.n,
        s.w,
        s.h,
        s.w0,
        s.h0,
        s.rgb,
        s.cams,
        s.depth,
        s.confidence,
        size,
        world,
        normal,
        expand(fallback),
        gpu(uv) * size,
        gpu(T),
        len(T),
        empty(size, size, dtype=torch.int64),
        tex,
        empty(size, size, 4, dtype=BYTE),
        float(softness),
        float(tolerance),
        params,
        albedo,
        mr,
        empty(len(T), 16, dtype=torch.int16),
        s.normals,
        tangent,
        normalmap,
        expand(chart["visibility"]),
        float(chart.get("sharpen", 0.0)),
    )
    chart["normal_image"] = gpu_jpeg(normalmap, quality=97)
    return albedo, mr


def gpu_jpeg(a, quality=95):
    size = int(a.shape[0])
    if a.shape != (size, size, 4) or a.dtype != BYTE:
        raise ValueError("Expected an RGBA8 atlas")
    out = empty(size * size * 4 + 65536, dtype=BYTE)
    length = native("jpeg_map", size, a, quality, empty(size, size, 3, dtype=BYTE), out, len(out))
    return memoryview(to_pinned(out[:length]))


def to_pinned(x):
    buf = torch.empty_like(x, device="cpu", pin_memory=True)
    buf.copy_(x, non_blocking=True)
    torch.cuda.current_stream().synchronize()
    return buf.numpy()


def gpu_rough(a, occlusion=False):
    size = int(a.shape[0])
    if size % 2 or a.shape != (size, size, 4) or a.dtype != BYTE:
        raise ValueError("Expected an even RGBA8 atlas")
    rough = empty(size // 2, size // 2, 4, dtype=BYTE)
    native("rough_map", size, a, rough, int(occlusion))
    return gpu_jpeg(rough, quality=96)


def attributes(chart):
    order = chart["order"]
    xyz = chart["X"][order]
    limits = ([a.min() for a in xyz.T], [a.max() for a in xyz.T])
    return xyz, chart["N"][order], limits


def add_part(asset, part, chart, image, mr):
    mat = asset.material(
        part["name"] + " | Estimated diffuse", image, roughness=mr, normal=chart["normal_image"]
    )
    x, n, limits = chart["attributes"]
    asset.add(
        part["name"],
        x,
        n,
        chart["T"].view(np.uint32),
        mat,
        uv=chart["uv"],
        limits=limits,
        tangent=chart["tangent"],
    )
