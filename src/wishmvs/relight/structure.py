"""Infer structural planes in scene coordinates from independent depth rays."""

import torch
from torch.nn import functional as F


def hypotheses(s, limit=28):
    # RANSAC triples with a spatial bias. Points from the same image have a
    # better chance of sharing a surface. Score using all the other cameras.
    device = s.depth.device
    gen = torch.Generator(device=device)
    gen.manual_seed(9281)
    center = s.cams.new_tensor(s.center)
    length = s.distance

    def random(n):
        return torch.rand(n, generator=gen, device=device)

    def points(i, x, y):
        uv = torch.stack([x, y], -1) + 0.5
        c = s.cams[i]
        d = s.depth[i, y, x]
        support = s.confidence[i, y, x]
        p = F.pad((uv - c[:, 2:4]) / c[:, :2], (0, 1), value=1.0)
        ray = torch.bmm(p[:, None], c[:, 9:18].reshape(-1, 3, 3))[:, 0]
        v = (c[:, 18:21] - center + ray * d[:, None]) / length
        return v, (support > 1) & (support < 255) & (d > 0) & (d < 4.5 * length)

    count = 144000
    i = (random(count) * s.n).long()
    x = (random(count) * s.w).long()
    y = (random(count) * s.h).long()
    p, valid = points(i, x, y)
    sample = p[valid][:49152]
    if len(sample) < 1400:
        return None
    extent = (0.043 + 0.25 * random(count)) * min(s.h, s.w)

    def draw():
        u = (x + extent * (random(count) * 2 - 1)).long().clamp(0, s.w - 1)
        v = (y + extent * (random(count) * 2 - 1)).long().clamp(0, s.h - 1)
        return points(i, u, v)

    a, va = draw()
    b, vb = draw()
    nn = torch.linalg.cross(a - p, b - p)
    area = nn.norm(dim=1)
    valid = (
        valid
        & va
        & vb
        & (area > 0.00045)
        & ((a - p).norm(dim=1) < 0.60)
        & ((b - p).norm(dim=1) < 0.60)
    )
    ids = torch.where(valid)[0][:12288]
    if len(ids) < 24:
        return None
    normal = F.normalize(nn[ids], dim=1)
    offset = (p[ids] * normal).sum(1)
    v = sample[:6144]

    def support(n, d):
        e = (n @ v.T - d[:, None]).abs()
        return (1 - e / 0.0075).clamp_min_(0).mean(1)

    votes = []
    for n, d in zip(normal.split(1536), offset.split(1536)):
        votes.append(support(n, d))
    votes = torch.cat(votes)
    selected = []
    tangent = p[ids]
    for k in range(limit):
        j = votes.argmax().view(1)
        n = normal.index_select(0, j)[0]
        d = offset.index_select(0, j)[0]
        selected.append(torch.cat([n, d[None], votes.index_select(0, j)]))
        # Suppress duplicates even when their normals have opposite signs.
        overlap = ((normal @ n).abs() > 0.9975) & (((tangent @ n) - d).abs() < 0.020)
        votes.masked_fill_(overlap, -1.0)
    chosen = torch.stack(selected)
    chosen = chosen[chosen[:, 4] > 0.006]
    if not len(chosen):
        return None
    n, d = chosen[:, :3].contiguous(), chosen[:, 3].contiguous()
    for sigma in (0.012, 0.006, 0.004):
        # Tukey-biweight orthogonal plane refit.
        r = n @ sample.T - d[:, None]
        w = (1 - (r / sigma).square()).clamp_min_(0).square()
        w = w / w.sum(1, keepdim=True).clamp_min(1.0e-8)
        avg = w @ sample
        X = sample[None] - avg[:, None]
        cov = (X.transpose(1, 2) * w[:, None]) @ X
        val, basis = torch.linalg.eigh(cov)
        n = basis[:, :, 0].contiguous()
        d = (n * avg).sum(1)
    r = (n @ sample.T - d[:, None]).abs()
    close = (r < 0.004).float().mean(1)
    broad = (r < 0.022).float().mean(1)
    reliable = (close > 0.005) & (close > 0.31 * broad) & (val[:, 1] > 0.00032)
    # Return unit world-space planes n.X + c = 0.
    planes = torch.cat([n, (-length * d - n @ center)[:, None]], 1)
    return planes[reliable].contiguous()


def regularize(s, planes, mode):
    """Regularize a fusion copy. Stereo observations retain their evidence counts."""
    from .geometry import BYTE, empty, native, zeros

    strength = zeros(s.n, s.h, s.w, dtype=BYTE)
    grid = empty(s.n, (s.h + 7) // 8, (s.w + 7) // 8, 4)
    native(
        "regularize",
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
        planes,
        len(planes),
        mode,
        grid,
        torch.empty_like(grid) if mode >= 3 else None,
        strength,
    )
    return dict(
        flat_adjusted_fraction=float(((strength > 0) & (strength < 255)).float().mean()),
        flat_added_fraction=float((strength == 255).float().mean()),
    )
