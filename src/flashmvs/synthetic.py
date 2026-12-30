"""Generate oblique textured planes with real occlusions and exact Z and normals."""

import struct
import sys
from pathlib import Path

import cv2
import numpy as np

W, H = 383, 257
f, cx, cy = 337.0, 188.0, 129.0
K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
# Plane convention: n.P + offset = 0
front = np.array([-0.22, 0.15, -1])
back = np.array([0.25, -0.16, -1])


def render(R, C, u, v):
    rays = np.stack([(u - cx) / f, (v - cy) / f, np.ones_like(v)], axis=-1) @ R
    z0 = -(C @ back + 4.5) / (rays @ back)
    z1 = -(C @ front + 3.1) / (rays @ front)
    F = C + rays * z1[..., None]
    mask = (np.abs(F[..., 0]) < 0.6) & (np.abs(F[..., 1]) < 0.49)
    z = np.where(mask, z1, z0)
    n = np.where(mask[..., None], front, back) @ R.T
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    X = C + rays * z[..., None]
    return z, n, X, mask


def create(root):
    images, sparse, gt = root / "images", root / "sparse/0", root / "gt"
    for d in (images, sparse, gt):
        d.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(71)
    # Band-limited texture in world space. Photos also differ in exposure.
    tex = rng.normal(size=(1024, 1024, 3)).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (9, 9), 1.5)
    v, u = np.mgrid[0:H, 0:W] + 0.5
    _, _, pts, _ = render(np.eye(3), np.zeros(3), u[9::17, 9::17], v[9::17, 9::17])
    pts = pts.reshape(-1, 3)
    tracks = [[] for _ in pts]
    poses = [(x, y, 0.0) for x in [-0.32, 0, 0.32] for y in [-0.22, 0, 0.22]]
    with (sparse / "cameras.bin").open("wb") as file:
        file.write(struct.pack("<QiiQQ3d", 1, 1, 0, W, H, f, cx, cy))
    with (sparse / "images.bin").open("wb") as file:
        file.write(struct.pack("<Q", len(poses)))
        for i, xyz in enumerate(poses, 1):
            name = f"plane{i:02}.png"
            C = np.array(xyz)
            th = C[0] / 4.0
            sn, cs = np.sin(th), np.cos(th)
            R = np.array([[cs, 0, sn], [0, 1, 0], [-sn, 0, cs]])
            z, n, X, m = render(R, C, u, v)
            a, b = X[..., 0] * 150 + 512 + 96 * m, X[..., 1] * 150 + 512
            sample = cv2.remap(
                tex,
                a.astype(np.float32),
                b.astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
            )
            img = np.clip((125 + 200 * sample) * (0.96 + i * 0.009), 0, 255).astype(np.uint8)
            assert cv2.imwrite(str(images / name), img)
            np.savez(gt / (name + ".npz"), depth=z, normal=n.transpose(2, 0, 1))
            uvz = (pts - C) @ R.T @ K.T
            x, y = (uvz[:, :2] / uvz[:, 2:]).T
            true_z = render(R, C, x, y)[0]
            ok = np.flatnonzero(
                (x >= 0) & (y >= 0) & (x < W) & (y < H) & (abs(true_z - uvz[:, 2]) < 1e-5)
            )
            file.write(struct.pack("<i7di", i, np.cos(th / 2), 0, np.sin(th / 2), 0, *(-R @ C), 1))
            file.write(name.encode() + b"\0" + struct.pack("<Q", len(ok)))
            for j, k in enumerate(ok):
                file.write(struct.pack("<ddq", x[k], y[k], int(k + 1)))
                tracks[k].append((i, j))
    with (sparse / "points3D.bin").open("wb") as file:
        file.write(struct.pack("<Q", len(pts)))
        for i, (p, tr) in enumerate(zip(pts, tracks), 1):
            file.write(struct.pack("<Q3d3BdQ", i, *p, 128, 128, 128, 0.0, len(tr)))
            for obs in tr:
                file.write(struct.pack("<ii", *obs))


if __name__ == "__main__":
    create(Path(sys.argv[1]))
