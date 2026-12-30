"""Self-calibration for the GLB-only pipeline. No reference cameras or scene priors."""

import math
from types import SimpleNamespace

import numpy as np
import torch
from flashsfm import backend, pipeline

from .geometry import BYTE, INT32, empty, native, zeros


def reprojection(tr, R, c, X, f, ci, pp, k):
    view = tr.img.long()
    p = (R[view] @ (X[tr.tid()] - c[view]).unsqueeze(2)).squeeze(2)
    p = p[:, :2] / p[:, 2:].clamp_min(1.0e-5)
    j = ci[view].long()
    pred = p * f[j] * (1.0 + k[j, None] * p.square().sum(1, keepdim=True)) + pp[view]
    err = (pred - tr.xy).square().sum(1)
    return torch.log1p(err).mean()


def lens(r, metadata):
    """Compare aspect-aware pinhole BA to a radial BA on *identical* tracks.

    Do not apply the optional lens warp unless reprojection improves enough
    to warrant it. A weak radial model is often worse on pre-rectified data.
    """
    z = r.intr[:, 1]
    before = reprojection(r.tracks, r.R, r.c, r.X, r.fxy, r.ci, r.pp, z)
    info = dict(model="pinhole", before=float(before), score=float(before), k1=0.0)
    # Images from different zoom settings can share the initial solution.
    # Refine their intrinsics in separate BA groups when EXIF supports it.
    focal = np.array([h.focal_mm for h in metadata])
    groups, idx, num = np.unique(np.rint(focal), return_inverse=True, return_counts=True)
    zoom = len(groups) > 1 and len(groups) <= 4 and min(groups) > 0 and min(num) >= 4
    if r.tracks.nt < 50 or not r.reg.all():
        return info
    ci = r.ci
    intr = r.intr.clone()
    if zoom:
        ci = torch.as_tensor(idx, dtype=INT32, device="cuda")
        intr = intr[:1].repeat(len(groups), 1)
    R, c, intr, x = backend.bundle_adjust(
        r.tracks,
        r.R,
        r.c,
        intr,
        ci,
        r.pp,
        r.X,
        iters=10,
        scale=1.0,
        fix_k=False,
        tol=0.0001,
        lam=1.0e-6,
    )
    f = intr[:, :1].repeat(1, 2)
    k = intr[:, 1]
    after = reprojection(r.tracks, R, c, x, f, ci, r.pp, k)
    kmax = k.abs().max()
    radial = k * (r.pp.square().sum(1).max() / f[:, 0].square())
    valid = (
        (after < before * 0.975) & (radial.abs().max() < 0.24) & (f.min() > 0.30 * r.size[0].max())
    )
    valid = valid & (f.max() < r.size[0].max() * 5.0) & (kmax < 0.65)
    if valid:
        r.R, r.c, r.intr, r.fxy, r.ci, r.X = R, c, intr, f, ci, x
        info.update(model="simple_radial", score=float(after), k1=k.tolist())
    return info


def photometry(raw, r, ids):
    """Robustly factor matched log RGB into track reflectance and view gain."""
    _, h, w, _ = raw.shape
    tr = r.tracks
    n = len(r.names)
    colors = empty(tr.no, 3)
    native(
        "photo_patches",
        w,
        h,
        raw,
        tr.no,
        ids[tr.img.long()],
        tr.xy.contiguous(),
        float(w / r.size[0, 0]),
        float(h / r.size[0, 1]),
        colors,
    )
    views = tr.img.long()
    tracks = tr.tid()
    weight = ((colors.amax(1) < 0.97) & (colors.mean(1) > 0.10) & (colors.amin(1) > 0.025)).float()[
        :, None
    ]
    log = colors.clamp_min_(0.02).log()
    offset = zeros(n, 3)
    conf = weight

    def means(x, i, count, w):
        total = zeros(count, 4).index_add_(0, i, torch.cat((x * w, w), 1))
        return total[:, :3] / total[:, 3:].clamp_min(1)

    # IRLS: a bad correspondence or moving specular highlight must not
    # determine the camera exposure for the rest of the frame.
    for _ in range(5):
        avg = means(log - offset[views], tracks, tr.nt, conf)
        delta = log - avg[tracks]
        err = (delta - offset[views]).square().mean(1, keepdim=True)
        conf = weight / (1 + err * 110)
        fit = means(delta, views, n, conf)
        fit = fit - fit.median(0).values
        gray = fit.mean(1, keepdim=True)
        offset = 0.95 * (gray + 0.65 * (fit - gray)).clamp(-0.32, 0.32)
    gains = torch.exp(-offset)
    return gains, dict(
        log_rgb_rms_before=float(torch.sqrt((delta.square() * conf).sum() / (3 * conf.sum() + 1))),
        log_rgb_rms_after=float(
            torch.sqrt(((delta - offset[views]).square() * conf).sum() / (3 * conf.sum() + 1))
        ),
        minimum=float(gains.min()),
        maximum=float(gains.max()),
    )


def compact(r):
    """Remove failed registrations and every observation that referred to one."""
    mask = np.asarray(r.reg, dtype=bool).copy()
    finite = (torch.isfinite(r.R).all((1, 2)) & torch.isfinite(r.c).all(1)).cpu().numpy()
    mask &= finite
    good = np.flatnonzero(mask)
    if len(good) < max(4, math.ceil(len(mask) * 0.5)):
        raise ValueError(
            f"Only {len(good)}/{len(mask)} views registered. Use overlapping photos of one static scene."
        )
    ids = torch.as_tensor(good, device="cuda", dtype=INT32)
    bad = [a for a, b in zip(r.names, mask) if not b]
    if bad:
        keep = torch.as_tensor(mask, device="cuda")
        t, x = r.tracks.filter(keep[r.tracks.img.long()], minlen=2, X=r.X)
        t.img = (keep.int().cumsum(0, dtype=INT32) - 1)[t.img.long()].contiguous()
        r.tracks, r.X = t, x.contiguous()
        for key in ("R", "c", "ci", "pp"):
            setattr(r, key, getattr(r, key)[ids.long()].contiguous())
        r.names = [r.names[i] for i in good]
        r.reg = np.ones(len(good), bool)
        r.size = r.size[good]
    if len(r.X) < 30 or not torch.isfinite(r.X).all():
        raise ValueError("Insufficient reliable geometry. Check overlap, parallax and focus.")
    return ids, bad, good


def photo_batch(rgb, meta, side, clock):
    n, H, W, _ = rgb.shape
    scale = min(1.0, side / max(H, W))
    w, h = round(W * scale), round(H * scale)
    raw = torch.from_numpy(rgb).to("cuda")
    luma = empty(n, h, w, dtype=BYTE)
    native("photo_gray", n, W, H, raw, w, h, luma)
    images = SimpleNamespace(
        names=[a.path.as_posix() for a in meta],
        W=w,
        H=h,
        size=np.tile(np.int32([w, h]), (n, 1)),
        gray=lambda a, b: luma[a:b],
    )
    clock.lap("upload")
    return images, raw


def solve(images, raw, metadata, clock, radial=True, exposure=True):
    n, H, W, _ = raw.shape
    opts = dict(K=8192, KM=3072, KW=6144, nbr=22, always=11, peak=0.0025, minv=4, grow=4, again=1)
    if n <= 75:
        opts.update(
            K=12288, KM=4096, nbr=26, peak=0.002, thr=2.5, min_inl=16, again=2, opt_pp=n >= 10
        )
    features = []
    images.feature_sink = lambda *values: features.extend(values)
    try:
        r = pipeline.run(images, **opts)
    except (RuntimeError, IndexError, ValueError) as exc:
        # FlashSfM may have no verified pair or no tracks left for bundle adjustment.
        reason = str(exc)
        if any(
            k in reason
            for k in ("input.numel() == 0", "no elements", "size 0", "empty tensor", "no pairs")
        ):
            raise ValueError(
                "No consistent camera geometry. Supply overlapping photos from several positions around one static scene."
            ) from exc
        raise
    finally:
        # Upstream uses a module-wide BA mode. Restore the documented radial mode.
        pipeline.call("fs_ba_mode", 0)
    recovered = []
    if not r.reg.all():
        from .rescue import repair

        recovered = repair(r, features)
    features.clear()
    clock.lap("sfm")
    ids, bad, good = compact(r)
    report = dict(
        unregistered=bad,
        recovery_attempts=recovered,
        registered=len(good),
        landmarks=len(r.X),
        stages=r.T,
    )
    if radial:
        report["lens"] = lens(r, [metadata[i] for i in good])
    else:
        report["lens"] = dict(model="pinhole", k1=0.0)
    count = len(good)
    if exposure:
        gains, report["exposure"] = photometry(raw, r, ids)
    else:
        gains = empty(count, 3).fill_(1.0)
    scale = r.pp.new_tensor([W / images.W, H / images.H])
    pp = r.pp * scale
    fk = r.fxy * scale
    k = r.intr[:, 1]
    half = pp.new_tensor([W / 2, H / 2])
    margin = ((pp - half).abs() / half).amax()
    if margin > 0.175:
        raise ValueError("Unstable principal point. Use more overlapping images or a fixed lens.")
    report["lens"]["principal_point"] = pp[0].tolist()
    zoom = (1 + (k * ((half / fk) ** 2).sum(1)).clamp_min(0.0)) / (1 - margin)
    r.pp = (half / scale).expand_as(r.pp).contiguous()
    param = torch.cat(
        (fk[r.ci.long()], pp, k[r.ci.long(), None], zoom[r.ci.long(), None], gains), 1
    ).contiguous()
    r.fxy = r.fxy * zoom[:, None]
    rgb = empty(count, 3, H, W, dtype=BYTE)
    native("photo_rectify", count, W, H, raw, ids, param, rgb)
    report["focal_pixels"] = (r.fxy * scale).tolist()
    clock.lap("photocal")
    return r, rgb, report
