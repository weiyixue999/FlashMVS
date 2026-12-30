"""Estimate an illumination field and dielectric material cues from one capture.

Illumination is shared across the scene. Unknown albedo is eliminated on
approximately same-chroma, nearby surface samples. A constant ambient term
models unobserved bounce light. This is a prior, not a calibrated light probe.
"""

import numpy as np
import torch
from torch.nn import functional as F

from .frame import basis
from .geometry import BYTE, INT32, empty, native


def normalized(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def directions(count):
    i = np.arange(count, dtype=float) + 0.5
    y = 1.0 - 2 * i / count
    phi = np.pi * (3 - np.sqrt(5)) * i
    r = np.sqrt(1.0 - y * y)
    d = np.column_stack([r * np.sin(phi), y, r * np.cos(phi)])
    u = normalized(np.cross(d, [0.0, 1.0, 0.0]))
    return np.ascontiguousarray(np.stack([d, u, np.cross(d, u)], axis=1), np.float32)


def srgb_to_linear(a):
    return torch.where(a < 0.04045, a / 12.92, ((a + 0.055) / 1.055).pow(2.4))


def stabilize(v, f, n, rounds=2):
    # Edge-aware vertex diffusion on a single oriented triangle cycle. Do
    # this before UV cuts, so neighboring charts share lighting gains.
    a = f.flatten().long()
    b = f[:, [1, 2, 0]].flatten().long()
    w = (n[a] * n[b]).sum(1).clamp(0, 1).square()
    w = (0.06 + 0.94 * w)[:, None]
    den = v.new_zeros((len(v), 1))
    den.index_add_(0, a, w)
    den.index_add_(0, b, w)
    den.clamp_min_(1.0e-6)
    for _ in range(rounds):
        y = torch.zeros_like(v)
        y.index_add_(0, a, v[b] * w)
        y.index_add_(0, b, v[a] * w)
        v = 0.48 * v + 0.52 * y / den
    return v


def local_gain(x, obs, gain):
    """Correct residual illumination in overlapping 3D chromaticity bins.

    The directional transport describes a distant light field. Nearby lights
    and bounce illumination can still change brightness across a surface.
    Estimate the remaining offset in log space. Avoid transferring brightness
    between different colors, poorly supported cells, or dissimilar tones.
    Only the coarse gain reaches the vertices. Fine detail comes from photos.
    """
    rgb = srgb_to_linear(obs[:, :3])
    y = rgb @ rgb.new_tensor([0.2126, 0.7152, 0.0722])
    chroma = rgb / (rgb.sum(1, keepdim=True) + 0.002)
    good = (y > 0.008) & (y < 0.89)
    weight = obs[:, 3] * (1 - 0.55 * obs[:, 4]) * good
    value = (y + 0.005).log() + gain.log()
    totals = torch.stack((weight * value, weight, weight * value.square()), 1)
    numer = torch.zeros_like(weight)
    denom = torch.zeros_like(weight)
    # Stagger the cells to avoid sharp lighting changes at a bin boundary.
    direction = x.new_tensor([0.2, 0.41, 0.67])
    for j in range(3):
        a = torch.floor(x / (0.38 * (1 + 0.15 * j)) + j * direction).int().clamp_(-128, 127) + 128
        b = (chroma * 13 + 0.3 * j).int()
        cell = (a[:, 0] + 256 * (a[:, 1] + 256 * a[:, 2])).long()
        _, idx = torch.unique(1024 * cell + 32 * b[:, 0] + b[:, 2], return_inverse=True)
        data = torch.zeros_like(totals)
        data.index_add_(0, idx, totals)
        first, count, second = data[idx].unbind(1)
        center = first / count.clamp_min(0.001)
        variance = (second / count.clamp_min(0.001) - center.square()).clamp_min(0.001)
        residual = center - value
        w = (count / (count + 7.0)) / (1 + 1.35 * variance) / (1 + (residual / 0.88).square())
        numer += w * residual
        denom += w
    correction = 0.51 * (numer / (denom + 0.25)).clamp(-0.6, 0.8) * good
    return (gain * correction.exp()).clamp(0.40, 4.75)


def solve(matrix, x, n, obs, lights):
    """Fit nonnegative directional radiances with robust Gauss-Newton steps.

    For point i in material group g, log(Y_i) = rho_g + log(T_i L).
    Remove the group mean of the residual and Jacobian in every iteration,
    then solve the small regularized system in light space on the GPU.
    """
    count = len(lights)
    stride = max(1, len(x) // 48000)
    selection = torch.arange(0, len(x), stride, device=x.device)
    d = lights[:, 0]
    sky = (0.65 * 4 / count) * (1 + 0.42 * d[:, 1])

    # Some unobserved bounce light is correlated with surface orientation,
    # even in rooms where most outside directions are occluded.
    def design(ids):
        vis = matrix[:, ids].T.float() / 255
        diffuse = (n[ids] @ d.T).clamp_min_(0)
        return torch.cat(
            (torch.full_like(vis[:, :1], 0.35), (0.94 * vis + 0.06 * diffuse) * sky), 1
        )

    rgb = srgb_to_linear(obs[selection, :3])
    y = rgb @ rgb.new_tensor([0.2126, 0.7152, 0.0722])
    chroma = rgb / rgb.sum(1, keepdim=True).clamp_min(0.01)
    # Weak intrinsic-image assumption. Spatial groups constrain shadows on
    # a single surface; unrelated gray objects need not share reflectance.
    q = torch.floor(x[selection] / 0.82).long().clamp(-32, 31) + 32
    cell = q[:, 0] + 64 * (q[:, 1] + 64 * q[:, 2])
    c = (chroma * 11).long()
    key = 256 * cell + 16 * c[:, 0] + c[:, 2]
    _, inv, num = torch.unique(key, return_inverse=True, return_counts=True)
    w0 = (
        obs[selection, 3]
        * (1 - 0.67 * obs[selection, 4])
        * (y > 0.006)
        * (y < 0.85)
        * (num[inv] > 4)
    )
    y = y.clamp_min(0.004).log()
    A = design(selection)
    theta = torch.ones(count + 1, device=x.device)
    center = theta.clone()
    prior = torch.eye(count + 1, device=x.device) * (0.00048 / count)
    kernel = torch.exp(6.0 * (d @ d.T - 1))
    smooth = torch.eye(count, device=x.device) - kernel / kernel.sum(1, keepdim=True)
    prior[1:, 1:] += (0.00064 / count) * (smooth.T @ smooth)
    prior[0, 0] = 0.00462

    def demean(v, w):
        total = torch.zeros((len(num), v.size(1)), device=v.device)
        total.index_add_(0, inv, v * w[:, None])
        denom = torch.zeros(len(num), device=v.device)
        denom.index_add_(0, inv, w)
        return v - (total / denom[:, None].clamp_min(1.0e-6))[inv]

    def metric(light):
        r = (y - (A @ light).clamp_min(0.055).log())[:, None]
        return (demean(r, w0)[:, 0].abs() * w0).sum() / w0.sum().clamp_min(1.0)

    start = metric(theta)
    w = w0
    scale = w0.sum().clamp_min(1.0)
    for _ in range(13):
        L = (A @ theta).clamp_min(0.055)
        jac = A / L[:, None]
        target = y - L.log()
        J = demean(torch.cat((jac, target[:, None]), 1), w)
        j, e = J[:, :-1], J[:, -1]
        w = w0 / (1.0 + (e / 0.28).square())
        left = j.T * (w / scale)
        h = left @ j + prior
        rhs = left @ e - prior @ (theta - center)
        delta = torch.linalg.solve(h, rhs)
        proposal = (theta + 0.72 * delta).clamp(0.018, 52.0)
        proposal[0].clamp_(0.3, 1.95)
        # Fix the global scale ambiguity between reflectance and light.
        proposal = proposal / (0.35 * proposal[0] + 0.65 * proposal[1:].mean())
        theta = proposal
    end = metric(theta)
    if not torch.isfinite(end) or end > start * 1.01:
        theta = center
        end = start
    illumination = []
    for ids in torch.arange(len(x), device=x.device).split(131072):
        illumination.append(design(ids) @ theta)
    L = torch.cat(illumination)
    ref = torch.quantile(L[selection], 0.93).clamp(0.75, 1.08)
    gain = (0.88 * (ref / L.clamp_min(0.1)).pow(0.96)).clamp(0.43, 4.6)
    gain = local_gain(x, obs, gain)
    occlusion = matrix.float().mean(0).mul_(4 / 255.0).clamp_(0.07, 1.0)
    roughness = (0.80 - 0.37 * obs[:, 4]).clamp(0.38, 0.88)
    return torch.stack((gain, roughness, occlusion), 1), dict(
        method="Nonnegative directional lighting and spatial correction within local chromaticity groups",
        directions=count,
        ambient_multiplier=float(theta[0]),
        peak_directional_multiplier=float(theta[1:].max()),
        reliable_samples=int((w0 > 0).sum()),
        before=float(start),
        after=float(end),
    )


def estimate(s, y, t, normal, colors, opts):
    A, origin, scale = basis(s.frame)
    light = y.new_tensor(directions(opts.directions))
    size = 3584
    n = F.normalize(stabilize(normal, t, normal), dim=1)
    extent = max(3.5, float(y.norm(dim=1).max()) * 1.002)
    matrix = empty(len(light), len(y), dtype=BYTE)
    native(
        "transfer_matrix",
        y,
        n,
        t,
        len(y),
        len(t),
        light,
        len(light),
        size,
        extent,
        empty(size, size, dtype=INT32),
        matrix,
    )
    obs = empty(len(y), 5)
    rotation = y.new_tensor(A)
    world = (y @ rotation) / scale + y.new_tensor(origin)
    native(
        "vertex_photometry",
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
        torch.as_tensor(colors, device=y.device),
        len(y),
        obs,
    )
    params, info = solve(matrix, y, n, obs, light)
    params = stabilize(params, t, normal, rounds=3)
    q = params.new_tensor([0.01, 0.25, 0.5, 0.75, 0.99])
    stats = torch.quantile(params[::8], q, dim=0).T.tolist()
    info.update(
        percentile_levels=[1, 25, 50, 75, 99],
        gain_percentiles=stats[0],
        roughness_percentiles=stats[1],
        sky_visibility_percentiles=stats[2],
    )
    return params.cpu().numpy(), info
