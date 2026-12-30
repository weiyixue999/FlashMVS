"""Fill only unsupported rays. DA-V2 provides shape; MVS fixes metric scale."""

import os
from pathlib import Path

import torch
from torch.nn import functional as F

from .geometry import empty, native, zeros


def calibrate(relative, depth, confidence):
    """Per-frame robust inverse-depth affine fit on measured stereo tracks."""
    n, h, w = relative.shape
    y = F.interpolate(depth[:, None], size=(h, w), mode="nearest-exact")[:, 0]
    support = F.interpolate(confidence[:, None].float(), size=(h, w), mode="nearest-exact")[:, 0]
    valid = (support >= 2) & (support < 255) & (y > 0) & torch.isfinite(relative)
    x = relative.nan_to_num().clamp_min_(0)
    y = torch.where(valid, 1 / y, 0.0)
    weight = valid * (support * 0.16).clamp_max_(1)
    axes = (1, 2)

    def mean(a, w):
        return (a * w).sum(axes, keepdim=True) / w.sum(axes, keepdim=True).clamp_min_(1.0e-7)

    robust = weight
    for sigma in (0.30, 0.15, 0.085, 0.052, 0.036):
        mx, my = mean(x, robust), mean(y, robust)
        xx = mean((x - mx).square(), robust)
        xy = mean((x - mx) * (y - my), robust)
        slope = xy / xx.clamp_min_(1.0e-6)
        offset = my - slope * mx
        guess = x * slope + offset
        err = (guess - y) / torch.maximum(y, 0.30 * my).clamp_min_(1.0e-6)
        robust = weight / (1 + (err / sigma).square())
    fit = valid.float().sum(axes)
    frac = ((err.abs() < 0.10) & valid).sum(axes) / fit.clamp_min_(1.0)
    good = (fit > max(100, 0.012 * h * w)) & (frac > 0.36) & (slope.flatten() > 0.0)
    guess = torch.where(good[:, None, None], guess, 0)
    # Retain data only at metric anchors. The CUDA local correction ignores
    # priors that disagree by more than 35% with a supported patch.
    packed = torch.stack((guess, y, weight), 3).contiguous()
    return packed, good, frac


def correct(s, relative, strict=0, structure=0, steps=0, relax=0):
    packed, good, score = calibrate(relative, s.depth, s.confidence)
    n, h, w = relative.shape
    local = empty(n, h, w, 2)
    result = zeros(n, s.h, s.w)
    planes = None
    if structure:
        from .structure import hypotheses

        planes = hypotheses(s)
    s.structural = planes
    count = 0 if planes is None else len(planes)
    tiles = empty(n, s.h // 4, s.w // 4, 4) if count else None
    native(
        "propagate",
        n,
        s.w,
        s.h,
        s.w0,
        s.h0,
        s.rgb,
        s.cams,
        s.depth,
        s.confidence,
        s.normals,
        w,
        h,
        packed,
        local,
        result,
        int(strict),
        planes,
        count,
        tiles,
        structure,
        torch.empty_like(local) if steps else None,
        steps,
        relax,
    )
    new = (result > 0) & (s.confidence == 1)
    return dict(
        structural_planes=count,
        usable_frames=int(good.sum()),
        median_anchor_inliers=float(score.median()),
        proposed_resolution=[w, h],
        accepted=int(new.sum()),
        fraction=float(new.float().mean()),
    )


def augment(s, side, strict=0, structure=0, steps=0, relax=0):
    from ..config import ROOT
    from .relative import infer
    from .weights import NAME

    model = Path(os.environ.get("WISHMVS_WEIGHTS", ROOT / "build/weights")) / NAME
    if not model.is_file():
        return dict(active=False, reason="missing local weights")
    relative = infer(s.rgb, model, side)
    if not torch.isfinite(relative).all():
        return dict(active=False, reason="non-finite prediction")
    return dict(
        active=True,
        model="Depth Anything V2 Small",
        **correct(s, relative, strict, structure, steps, relax),
    )
