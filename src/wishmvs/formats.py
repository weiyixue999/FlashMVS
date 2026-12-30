"""COLMAP-compatible float maps and packed binary PLY output."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

POINT = np.dtype([("xyz", "<f4", 3), ("normal", "<f4", 3), ("color", "u1", 3)])
MAP_SUFFIX = ".geometric.bin"


def ply_header(count: int) -> bytes:
    fields = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    fields.extend(f"property float {name}" for name in ("x", "y", "z", "nx", "ny", "nz"))
    fields.extend(f"property uchar {name}" for name in ("red", "green", "blue"))
    return ("\n".join([*fields, "end_header", ""])).encode("ascii")


def write_map(path: Path, array: np.ndarray) -> None:
    channels, height, width = array.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(f"{width}&{height}&{channels}&".encode("ascii"))
        np.ascontiguousarray(array, dtype="<f4").tofile(f)


def read_map(path: str | Path) -> np.ndarray:
    """Return a little-endian float32 array ordered as channels, height, width."""
    with Path(path).open("rb") as f:
        header = f.read(64).split(b"&", 3)
        if len(header) != 4:
            raise ValueError(f"{path}: bad header")
        width, height, channels = map(int, header[:3])
        if min(width, height, channels) < 1:
            raise ValueError(f"{path}: invalid map dimensions")
        offset = sum(map(len, header[:3])) + 3
        if os.fstat(f.fileno()).st_size != offset + 4 * width * height * channels:
            raise ValueError(f"{path}: unexpected map size")
        f.seek(offset)
        return np.fromfile(f, dtype="<f4").reshape(channels, height, width)


def save_maps(root, camera, depth, normals):
    w, h = camera["width"], camera["height"]
    name = camera["name"] + MAP_SUFFIX
    write_map(root / "stereo/depth_maps" / name, depth[None, :h, :w])
    write_map(root / "stereo/normal_maps" / name, normals[:, :h, :w])


def save_cloud(root, points):
    with (root / "fused.ply").open("wb") as f:
        f.write(ply_header(len(points)))
        points.tofile(f)


def write_json(path: Path, data, indent=2):
    path.write_text(
        json.dumps(data, indent=indent, default=str, allow_nan=False) + "\n", encoding="utf-8"
    )


def sync_outputs(root, threads):
    def sync(path):
        with path.open("rb") as f:
            os.fsync(f.fileno())

    paths = [
        *(root / "stereo").rglob("*.bin"),
        root / "fused.ply",
        root / "cameras.json",
        root / "provenance.npy",
    ]
    with ThreadPoolExecutor(min(threads, 16)) as pool:
        list(pool.map(sync, paths))
