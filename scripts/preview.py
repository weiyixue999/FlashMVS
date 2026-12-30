"""Render the PLY using its own point colors, and visualize the exported maps."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from flashmvs.formats import read_map


def project(path, camera, width, height):
    with path.open("rb") as f:
        head = f.read(1024).split(b"end_header\n")[0]
    pts = np.memmap(
        path,
        dtype=[("xyz", "<f4", 3), ("normal", "<f4", 3), ("rgb", "u1", 3)],
        mode="r",
        offset=len(head) + len(b"end_header\n"),
    )
    K = np.array(camera["K"])
    K[:2] *= np.array([[width / camera["width"]], [height / camera["height"]]])
    P = (K @ np.array(camera["R"])).astype(np.float32)
    C = np.float32(camera["C"])
    zbuf = np.full(width * height, np.inf, np.float32)
    pix = np.zeros((width * height, 3), np.uint8)
    for i in range(0, len(pts), 500000):
        batch = pts[i : i + 500000]
        a, b, z = ((batch["xyz"] - C) @ P.T).T
        ok = (z > 0.001) & (a >= 0) & (a < width * z) & (b >= 0) & (b < height * z)
        dz = z[ok]
        idx = (b[ok] / dz).astype(int) * width + (a[ok] / dz).astype(int)
        np.minimum.at(zbuf, idx, dz)
        chosen = zbuf[idx] == dz
        pix[idx[chosen]] = batch["rgb"][ok][chosen, ::-1]
    return pix.reshape(height, width, 3)


def preview(base, i, out, width):
    meta = json.loads((base / "cameras.json").read_text())
    v = meta[i]
    stem = v["name"] + ".geometric.bin"
    depth = read_map(base / "stereo/depth_maps" / stem)[0]
    valid = depth > 0
    n = read_map(base / "stereo/normal_maps" / stem)
    height = round(width * v["height"] / v["width"])
    pc = project(base / "fused.ply", v, width, height)
    # Warm = near. Invalid samples are black.
    inv = np.zeros_like(depth)
    inv[valid] = 1 / depth[valid]
    lo, hi = np.percentile(inv[valid], [1, 99])
    z = np.uint8(20 + 210 * np.clip((inv - lo) / max(hi - lo, 1e-6), 0, 1))
    col = cv2.applyColorMap(z, cv2.COLORMAP_TURBO)
    normals = np.uint8(127.5 * (1 + np.clip(n[::-1].transpose(1, 2, 0), -1, 1)))
    normals[~valid] = 0
    col[~valid] = 0
    strip = np.full((height + 60, width * 3 + 32, 3), 18, np.uint8)
    for j, (title, frame) in enumerate(
        [("Fused point cloud", pc), ("Depth   /   warm = near", col), ("Camera normals", normals)]
    ):
        x = 8 + j * (width + 8)
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        strip[48 : 48 + height, x : x + width] = frame
        cv2.putText(
            strip,
            title,
            (x + 5, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
    if not cv2.imwrite(str(out), strip):
        raise OSError(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--width", type=int, default=540)
    a = p.parse_args()
    preview(a.scene, a.index, a.out, a.width)
