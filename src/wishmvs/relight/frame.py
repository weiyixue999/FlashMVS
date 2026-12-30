"""Orient the scene from recovered cameras without assuming metric scale."""

import numpy as np


def unit(a):
    n = np.linalg.norm(a)
    if not n > 1e-8:
        raise ValueError("Ambiguous frame")
    return a / n


def basis(frame):
    return np.float32(frame["rotation"]), np.float32(frame["origin"]), frame["meters_per_unit"]


def upright(s):
    """Infer Y-up from camera roll, without a metric or object-size prior."""
    r = s.cams[:, 9:18].reshape(-1, 3, 3).cpu().numpy().astype(np.float64)
    right = r[:, 0]
    observed = unit(-np.median(r[:, 1], axis=0))
    values, vectors = np.linalg.eigh(right.T @ right)
    inferred = vectors[:, 0]
    if inferred @ observed < 0:
        inferred = -inferred
    # A straight trajectory leaves the vertical underdetermined. With
    # sufficient horizontal variation fit the plane of camera right axes.
    conditioned = values[1] > 2 * values[0] + 0.001 * len(right)
    up = inferred if conditioned and inferred @ observed > 0.57 else observed
    x = unit(right[0] - up * (right[0] @ up))
    A = np.stack([x, up, np.cross(x, up)])
    return dict(
        rotation=A.tolist(),
        origin=list(s.center),
        meters_per_unit=3.0 / s.distance,
        unit="arbitrary",
        alignment="camera roll estimate",
        nominal_depth=3.0,
    )


def bookmark(cam, frame, label):
    """Convert a recovered camera to the GLB coordinate system."""
    import math

    rotation, origin, scale = basis(frame)
    pos = (np.asarray(cam["C"]) - origin) @ rotation.T * scale
    direction = np.asarray(cam["R"][2]) @ rotation.T
    distance = float(np.clip(-pos @ direction, 1.25, 4.0))
    target = pos + distance * direction
    fov = math.degrees(2 * math.atan(cam["height"] / (2 * cam["K"][1][1])))
    return dict(name=label, pos=pos.tolist(), target=target.tolist(), fov=fov)
