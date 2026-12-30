"""GPU sparse TSDF and colored surface nets in the common SfM world frame."""

from types import SimpleNamespace

import torch

from .geometry import BYTE, INT32, empty, native, zeros


def mesh(args, s, clock):
    # Contract the background smoothly. Memory tracks observed blocks rather than the cubic domain.
    pitch = s.distance * args.pitch
    radius = s.distance * args.radius
    dim = 2 * int(radius / pitch / 4 + 2)
    if dim > 280 or dim < 8:
        raise ValueError(f"Bad block domain {dim}. Reduce the scene extent")
    cfg = (*s.center, radius, pitch, dim)
    idx = empty(dim**3, dtype=INT32)
    mask = zeros(dim**3, (s.n + 31) // 32, dtype=INT32)
    active = empty(dim**3, dtype=INT32)
    total = zeros(4, dtype=INT32)
    native(
        "mesh_tiles",
        s.n,
        s.w,
        s.h,
        s.cams,
        s.depth,
        s.confidence,
        *cfg,
        idx,
        mask,
        active,
        total,
        args.mesh_support,
        args.halo,
    )
    nb = int(total[0])
    if not 0 < nb < 2**22:
        raise ValueError(f"Invalid tile count {nb}")
    clock.lap("active_tiles")
    cap = min(nb * 512, max(2**19, nb * 96))
    v = empty(cap, 6)
    labels = empty(nb, 512, dtype=INT32)
    native(
        "mesh_tsdf",
        s.n,
        s.w,
        s.h,
        s.cams,
        s.depth,
        s.normals,
        s.confidence,
        *cfg,
        idx,
        mask,
        active,
        nb,
        empty(nb, 512, 2),
        labels,
        v,
        total[1:],
        cap,
        args.tsdf_views,
        float(args.trunc),
        float(args.weight),
        args.bridge,
        empty(nb, 512, 2) if args.bridge else None,
    )
    nv = int(total[1])
    if not 0 < nv <= cap:
        raise ValueError(f"Excess or missing mesh vertices {nv}/{cap}")
    clock.lap("tsdf")
    fc = empty(nv * 6, 3, dtype=INT32)
    native("mesh_topology", dim, idx, active, labels, v, nv, fc, total[2:], len(fc))
    nf = int(total[2])
    if not 0 < nf <= len(fc):
        raise ValueError(f"Invalid triangle count {nf}")
    del labels, active, idx, mask
    xyz = empty(nv, 3)
    view = empty(nv, dtype=INT32)
    tri = empty(nf, 3, dtype=INT32)
    final = zeros(2, dtype=INT32)
    native(
        "mesh_filter",
        v,
        nv,
        fc,
        nf,
        torch.arange(nv, dtype=INT32, device="cuda"),
        zeros(nv, dtype=INT32),
        args.component,
        xyz,
        view,
        tri,
        final,
    )
    nv1, nf1 = final.tolist()
    if not min(nv1, nf1):
        raise ValueError("No mesh survived component filter")
    clock.lap("topology")
    normal = zeros(nv1, 3)
    color = empty(nv1, 3, dtype=BYTE)
    native(
        "mesh_finish",
        s.n,
        s.w,
        s.h,
        s.w0,
        s.h0,
        s.rgb,
        s.cams,
        s.depth,
        s.confidence,
        xyz,
        nv1,
        tri,
        nf1,
        view,
        empty(nv1, 3),
        empty(nv1),
        normal,
        color,
        args.smooth,
    )
    clock.lap("color")
    return SimpleNamespace(
        xyz=xyz[:nv1],
        tri=tri[:nf1],
        normal=normal,
        color=color,
        view=view[:nv1],
        tiles=nb,
        raw=[nv, nf],
        pitch=pitch,
    )
