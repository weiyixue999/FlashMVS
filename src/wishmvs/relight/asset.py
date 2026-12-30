"""Multi-view images -> one self-contained PBR triangle mesh.

Texture estimation and mesh fusion consume the same set of MVS observations.
"""

import math
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch

from . import baking, unwrap
from .frame import basis, upright
from .geometry import BYTE, INT32, empty, metadata, native, stereo, zeros
from .gltf import GLB
from .inverse import estimate
from .mesh import mesh
from .photocal import photo_batch, solve
from .reduce import clean_cuda, reduce, referenced_vertices
from .unwrap import tangents


def configure(n, h, w, mem):
    # The stereo buffers scale as N * width * height and are larger than
    # all of the sparse, surface and texture buffers combined.
    aspect = min(w, h) / max(w, h)
    full = n > 75 and mem >= 29 * 2**30
    capacity = min(350e6 if full else 285e6, max(40e6, (mem / 2**30 - 4) * 12.0e6))
    side = min(
        max(h, w),
        1280 if n <= 75 else (1720 if full else 1536),
        int(math.sqrt(capacity / n / aspect)),
    )
    width = int(side * w / max(h, w))
    if width < 64:
        raise ValueError("Images too small for stereo")
    # Small sets have fewer matching rays and benefit from a wider filter.
    detailed = n > 75 and mem > 18 * 2**30
    pitch = (
        max(0.00062, min(0.002, 0.85 / side))
        if detailed
        else max(0.00103, min(0.0022, 1.46 / side))
    )
    return SimpleNamespace(
        width=width,
        sources=min(16 if full else 12, n - 1),
        checks=20,
        extra=4 if n <= 75 else (1 if full else 2),
        min_support=2,
        recover=2,
        ncc=0.38 if n <= 75 else 0.46,
        relative=0.023 if n <= 75 else 0.018,
        reproj=2.2 if n <= 75 else 1.6,
        pitch=pitch,
        radius=0.23 if detailed else 0.31,
        mesh_support=1,
        halo=3,
        tsdf_views=min(n, 56),
        trunc=4.2,
        weight=0.11 if n <= 75 else 0.19,
        bridge=3,
        component=22 if n <= 75 else 64,
        smooth=5,
        faces=1080000 if detailed else 880000,
        atlas=8192 if mem >= 16 * 2**30 else 4096,
        directions=128,
        planes=True,
        prior=518,
        strict=0,
        structure=2,
        roi=0.59,
        density=0.55,
        gutter=3,
        sharpen=0.37,
        softness=0.39,
        adaptive=True,
        consensus=2,
        relax=1,
        regularize=0,
    )


def adapt(s, opts, measured):
    """Trade spatial resolution for depth stability in wide or noisy shots."""
    if not opts.adaptive or s.n <= 75:
        return
    fx = float(s.cams[:, 0].median())
    wide = min(1.0, max(0.0, (920 - fx) / 450))
    soft = max(wide, min(1.0, max(0.0, (0.81 - measured) / 0.25)))
    opts.pitch = max(opts.pitch, 0.00062 + 0.00068 * soft + 0.00064 * wide)
    opts.radius = max(opts.radius, 0.23 + 0.086 * soft + 0.094 * wide)
    opts.weight = 0.19 + 0.09 * soft
    opts.trunc = 4.2 + soft + 0.7 * wide
    if wide > 0.42 and measured < 0.62:
        opts.regularize = 4
    if measured > 0.76:
        # Avoid diluting thin, well observed edges in high-overlap orbits.
        opts.relax = 0
        opts.consensus = 1


def coverage(s, y, t):
    """Diagnostic on the reduced mesh before texturing. No background proxy."""
    a, o, scale = basis(s.frame)
    world = y @ y.new_tensor(a) / scale + y.new_tensor(o)
    indices = np.linspace(0, s.n - 1, min(12, s.n)).round().astype(int).tolist()
    w = 640
    h = max(1, round(w * s.h / s.w))
    c = s.cams[indices].contiguous()
    c[:, :4] *= c.new_tensor([w / s.w, h / s.h] * 2)
    bits = zeros(len(c), h, w // 32, dtype=INT32)
    native("mesh_coverage", len(c), w, h, c, len(t), t, world, bits)
    # Unpack on CPU. The entire buffer is less than one MiB at 4:3.
    mask = np.unpackbits(bits.cpu().numpy().view(np.uint8), axis=2, bitorder="little")
    visible = mask.mean(axis=(1, 2))
    middle = mask[:, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].mean(axis=(1, 2))
    return dict(
        indices=indices,
        names=[s.poses.names[i] for i in indices],
        resolution=[w, h],
        per_view=visible.tolist(),
        central_per_view=middle.tolist(),
        mean=float(visible.mean()),
        central_mean=float(middle.mean()),
        minimum=float(visible.min()),
    )


def complete(s):
    flag = zeros(s.n, s.h, s.w, dtype=BYTE)
    radius = round(0.275 * max(s.w, s.h))
    native(
        "complete_planes",
        s.n,
        s.w,
        s.h,
        s.w0,
        s.h0,
        s.rgb,
        s.cams,
        s.depth,
        s.confidence,
        s.normals,
        empty(s.n, s.h // 4, s.w // 4, 4),
        flag,
        radius,
    )
    return dict(accepted=int(flag.sum()), fraction=float(flag.float().mean()), max_radius_px=radius)


def focus(s):
    # Forward trajectories need not intersect at a useful position. Estimate a
    # robust center from depth samples from the middle of each image instead.
    a = s.cams
    y, x = torch.meshgrid(
        torch.arange(s.h // 3, 2 * s.h // 3, max(1, s.h // 30), device="cuda"),
        torch.arange(s.w // 3, 2 * s.w // 3, max(1, s.w // 30), device="cuda"),
        indexing="ij",
    )
    uv = torch.stack([x.flatten(), y.flatten()], 1).float() + 0.5
    xy = (uv[None] - a[:, None, 2:4]) / a[:, None, :2]
    d = s.depth[:, y.flatten(), x.flatten()]
    v = torch.cat([xy, torch.ones_like(xy[:, :, :1])], 2)
    X = (v @ a[:, 9:18].reshape(-1, 3, 3)) * d[:, :, None] + a[:, None, 18:21]
    support = s.confidence[:, y.flatten(), x.flatten()]
    pts = X[(d > 0) & (support > 0) & (support < 255)]
    if len(pts) > s.n * 4:
        candidate = pts.median(dim=0).values
        before = pts.new_tensor(s.center)
        if torch.linalg.norm(candidate - before) > 0.35 * s.distance:
            s.center = candidate.cpu().tolist()


def texture_density(s, y, t, normal, strength):
    """Blend an area prior with the measured spatial frequency of visible photos."""
    if strength <= 0:
        return None
    from .inverse import stabilize

    a, o, scale = basis(s.frame)
    rotation = y.new_tensor(a)
    world = y @ rotation / scale + y.new_tensor(o)
    weight = empty(len(y))
    native(
        "screen_density",
        s.n,
        s.w,
        s.h,
        s.w0,
        s.h0,
        s.rgb,
        s.cams,
        s.depth,
        s.confidence,
        world,
        normal @ rotation,
        len(y),
        float(s.distance),
        weight,
    )
    weight = stabilize(weight[:, None], t, normal, rounds=3).flatten()
    score = weight[t].mean(dim=1)
    p = y[t].mean(dim=1)
    center = 1 / (1 + p.square().sum(1) / 4.5)
    # Keep nonzero texel area on thin edges with unresolved visibility.
    guided = (0.08 + score * 3.2) * center.sqrt()
    return (center * (1 - strength) + guided * strength).cpu().numpy()


def layout(y, t, size, density=None, gutter=None):
    chart, info = unwrap.chart_mesh(y, t, size, density, gutter)
    attr = chart["attributes"] = baking.attributes(chart)
    chart["tangent"] = tangents(*attr[:2], chart["uv"], chart["T"])
    return chart, info


def cameras_for_asset(s):
    """Choose diverse, well supported source views using only camera geometry."""
    from .frame import bookmark

    cams = metadata(s)
    A, origin, scale = basis(s.frame)
    measured = (s.confidence >= 2) & (s.confidence < 255)
    coverage = measured.float().mean((1, 2))
    center = measured[:, s.h // 4 : 3 * s.h // 4, s.w // 4 : 3 * s.w // 4].float().mean((1, 2))
    confidence = (0.55 * coverage + 0.45 * center).cpu().numpy()
    dirs = np.asarray([q["R"][2] for q in cams]) @ A.T
    pos = (np.asarray([q["C"] for q in cams]) - origin) @ A.T * scale
    weights = confidence - 0.11 * np.abs(dirs[:, 1] + 0.2)
    distance = np.full(len(cams), 4.0)
    selected = []
    for j in range(min(4, len(cams))):
        i = int(np.argmax(weights + 0.15 * distance))
        v = bookmark(cams[i], s.frame, "View " + str(j + 1))
        v["index"] = i
        selected.append(v)
        weights[i] = -1.0e4
        separation = 0.4 * np.linalg.norm(pos - pos[i], axis=1) + np.linalg.norm(
            dirs - dirs[i], axis=1
        )
        distance = np.minimum(distance, separation)
    s.frame.update(views=selected, title="Scene")
    return cams


def embed_cameras(asset, s):
    # glTF cameras look down -Z with Y up. The projection follows the
    # registered pinhole images. No lamp or backdrop is bundled with a scan.
    A, _, _ = basis(s.frame)
    info = asset.info
    info["cameras"] = []
    R = s.poses.R.cpu().numpy()
    for j, view in enumerate(s.frame["views"]):
        i = view["index"]
        transform = np.eye(4)
        transform[:3, :3] = A @ R[i].T @ np.diag([1.0, -1.0, -1.0])
        transform[:3, 3] = view["pos"]
        lens = dict(yfov=math.radians(view["fov"]), aspectRatio=s.w / s.h, znear=0.01, zfar=100.0)
        info["cameras"].append(dict(name=view["name"], type="perspective", perspective=lens))
        info["scenes"][0]["nodes"].append(len(info["nodes"]))
        info["nodes"].append(
            dict(name=view["name"], camera=j, matrix=transform.T.reshape(-1).tolist())
        )


def surface_data(s, model, opts, clock):
    a, o, scale = basis(s.frame)
    rot = model.xyz.new_tensor(a.T)
    x = ((model.xyz - model.xyz.new_tensor(o)) @ rot) * scale
    radius = s.distance * scale
    center = np.zeros(3)
    # Extremely distant specks distort the bounding volume in editors.
    # Avoid relying on any scene-specific crop or semantic class.
    d = x.square().sum(1)
    bound = max(
        4.0 * radius,
        float(torch.linalg.vector_norm((s.cams[:, 18:21] - x.new_tensor(o)) * scale, dim=1).amax())
        + 2.0 * radius,
    )
    t = model.tri[(d < bound**2)[model.tri].all(1)]
    if len(t) < 12:
        raise ValueError("No supported surface in the camera volume")
    roi = radius * opts.roi
    y, t, passes, src = reduce(x, t, opts.faces, center, roi, samples=True, max_rounds=60)
    # Clipping distant geometry drops triangles but retains their vertex IDs.
    # Relabel before constructing packed 21-bit deduplication keys.
    if len(y) >= 2**21 or len(t) > 1.10 * opts.faces:
        y, t, idx = referenced_vertices(y, t)
        src = src[idx]
        if len(t) > 1.10 * opts.faces:
            y, t, extra, idx = reduce(y, t, opts.faces, center, roi, samples=True, max_rounds=32)
            src = src[idx]
            passes += extra
    y, t, ids = clean_cuda(y, t)
    src = src[ids]
    normals = model.normal[src] @ rot
    colors = model.color[src].cpu().numpy()
    clock.lap("reduce")
    return y, t, normals, colors, passes


def finish(s, y, t, normal, colors, opts, dst, clock):
    v = y.cpu().numpy()
    f = t.cpu().numpy()
    density = texture_density(s, y, t, normal, opts.density)
    clock.lap("density")
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(layout, v, f, opts.atlas, density, opts.gutter)
        params, light = estimate(s, y, t, normal, colors, opts)
        material = np.ascontiguousarray(params[:, :2])
        clock.lap("lighting")
        chart, info = pending.result()
    chart["sharpen"] = opts.sharpen
    chart["visibility"] = params[:, 2]
    clock.lap("uv")
    base, mr = baking.texels(
        s,
        s.frame,
        chart,
        opts.atlas,
        colors,
        material,
        softness=opts.softness,
    )
    color = baking.gpu_jpeg(base, quality=97)
    rough = baking.gpu_rough(mr, occlusion=True)
    asset = GLB("Photogrammetry")
    asset.info["asset"]["extras"] = s.frame
    baking.add_part(asset, info, chart, color, rough)
    mat = asset.info["materials"][0]
    packed = mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]
    mat["occlusionTexture"] = dict(**packed, strength=0.35)
    embed_cameras(asset, s)
    clock.lap("bake")
    asset.write(dst)
    clock.lap("save_glb")
    return dict(
        surface=info,
        lighting=light,
        normal_map="Tangent-space consensus from dense MVS planes",
        roughness="estimated from angular variation, dielectric prior",
        metallic=0.0,
        occlusion_strength=0.35,
        bytes=dst.stat().st_size,
    )


@torch.no_grad()
def build(rgb, meta, clock, dst):
    """Register once, then keep the dense maps on device for mesh and texture fusion."""
    images, raw = photo_batch(rgb, meta, 1792 if len(meta) <= 75 else 1750, clock)
    del rgb
    r, colors, sfm = solve(images, raw, meta, clock)
    del images, raw
    n, _, h, w = colors.shape
    free, total = torch.cuda.mem_get_info()
    mem = min(total, free + torch.cuda.memory_reserved())
    opts = configure(n, h, w, mem)
    s = stereo(opts, clock, r, colors)
    return reconstruct_surface(s, opts, clock, dst, sfm)


@torch.no_grad()
def prepare_frame(s, opts, clock):
    measured = float(((s.confidence >= 2) & (s.confidence < 255)).float().mean())
    adapt(s, opts, measured)
    repaired = complete(s) if opts.planes else {}
    clock.lap("planes")
    from .prior import augment

    learned = augment(
        s,
        opts.prior,
        opts.strict,
        opts.structure,
        opts.consensus,
        opts.relax,
    )
    clock.lap("learned")
    reg = opts.regularize
    planes = getattr(s, "structural", None)
    if reg and planes is not None and len(planes):
        from .structure import regularize

        learned.update(regularize(s, planes, reg))
    clock.lap("regularize")
    focus(s)
    s.frame = upright(s)
    cameras = cameras_for_asset(s)
    valid = float(((s.depth > 0) & (s.confidence > 0) & (s.confidence < 255)).float().mean())
    if valid < 0.035:
        raise ValueError("Not enough consistent depths. Check overlap, baseline and focus.")
    clock.lap("frame")
    return measured, repaired, learned, cameras, valid


@torch.no_grad()
def reconstruct_surface(s, opts, clock, dst, sfm):
    r = s.poses
    measured, repaired, learned, cameras, valid = prepare_frame(s, opts, clock)
    surface = mesh(opts, s, clock)
    raw_faces = len(surface.tri)
    y, t, normals, col, passes = surface_data(s, surface, opts, clock)
    del surface
    projection = coverage(s, y, t)
    clock.lap("coverage")
    result = finish(s, y, t, normals, col, opts, dst, clock)
    result["mesh_coverage"] = projection
    result.update(
        sfm=sfm,
        depth=[s.w, s.h],
        valid_depth=valid,
        measured_fraction=measured,
        plane_support=repaired,
        prior=learned,
        raw_faces=raw_faces,
        reduction_steps=passes,
        config=vars(opts),
        used=r.names,
        frame=s.frame,
        cameras=cameras,
    )
    return result
