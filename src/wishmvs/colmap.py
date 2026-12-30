"""Read COLMAP binary cameras, image tracks and 3D point tables."""

from __future__ import annotations

import mmap
import struct
from pathlib import Path
from typing import NamedTuple

import numpy as np

# SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV.
PARAMETERS = (3, 4, 4, 5, 8)
OBSERVATION = np.dtype([("xy", "<f8", 2), ("id", "<i8")])
IMAGE_HEADER = struct.Struct("<i7di")
MODEL_FILES = ("cameras.bin", "images.bin", "points3D.bin")


class Camera(NamedTuple):
    width: int
    height: int
    params: np.ndarray

    def size(self, long_side: int) -> tuple[int, int]:
        scale = min(1.0, long_side / max(self.width, self.height))
        return round(self.width * scale), round(self.height * scale)

    def intrinsics(self, width: int, height: int) -> np.ndarray:
        sx, sy = width / self.width, height / self.height
        fx, fy, cx, cy = self.params[:4] * [sx, sy, sx, sy]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


class View(NamedTuple):
    name: str
    rotation: np.ndarray
    center: np.ndarray
    camera: Camera
    point_ids: np.ndarray


def rotation(quaternion):
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid camera rotation")
    w, x, y, z = np.asarray(quaternion) / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _cameras(path: Path) -> dict[int, Camera]:
    cameras = {}
    with path.open("rb") as f:
        (count,) = struct.unpack("<Q", f.read(8))
        for _ in range(count):
            index, model, w, h = struct.unpack("<iiQQ", f.read(24))
            if model not in range(len(PARAMETERS)):
                raise ValueError(f"Unsupported camera model {model}. Run COLMAP image_undistorter.")
            params = np.fromfile(f, "<f8", PARAMETERS[model])
            if len(params) != PARAMETERS[model] or min(w, h) == 0:
                raise ValueError("Missing camera parameters or dimensions")
            if model in (0, 2, 3):
                params = np.r_[params[0], params]
            if not np.isfinite(params).all() or np.any(params[:2] <= 0):
                raise ValueError(f"Invalid intrinsics for camera {index}")
            cameras[index] = Camera(w, h, params)
    return cameras


def _image_records(buf):
    (count,) = struct.unpack_from("<Q", buf)
    pos = 8
    for _ in range(count):
        _, *pose, camera_id = IMAGE_HEADER.unpack_from(buf, pos)
        pos += IMAGE_HEADER.size
        end = buf.find(b"\0", pos)
        if end < 0:
            raise ValueError("Truncated image name")
        name = buf[pos:end].decode("utf-8")
        if not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid image path")
        pos = end + 1
        (length,) = struct.unpack_from("<Q", buf, pos)
        pos += 8
        if length > (len(buf) - pos) // OBSERVATION.itemsize:
            raise ValueError("Truncated observation list")
        yield name, camera_id, pose, pos, length
        pos += length * OBSERVATION.itemsize


def registered_names(root: Path) -> set[str]:
    """Check a candidate model without reading feature tracks or decoding photos."""
    with (
        (root / "images.bin").open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf,
    ):
        return {name for name, *_ in _image_records(buf)}


def read_views(root: Path) -> list[View]:
    cameras = _cameras(root / "cameras.bin")
    views = []
    with (
        (root / "images.bin").open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf,
    ):
        for name, camera_id, pose, offset, size in _image_records(buf):
            if camera_id not in cameras:
                raise ValueError(f"{name} references an unknown camera")
            rotation_matrix = rotation(pose[:4])
            center = -rotation_matrix.T @ pose[4:]
            ids = np.frombuffer(buf, dtype=OBSERVATION, count=size, offset=offset)["id"]
            views.append(View(name, rotation_matrix, center, cameras[camera_id], ids[ids >= 0]))
            del ids  # Release the mmap view before closing the file.
    if len({v.name for v in views}) != len(views):
        raise ValueError("Duplicate image names")
    return sorted(views, key=lambda view: view.name)


def read_points(root: Path, native=None) -> tuple[np.ndarray, np.ndarray]:
    """Return the point IDs and XYZ in ID order so the evaluation split is stable."""
    data = (root / "points3D.bin").read_bytes()
    (count,) = struct.unpack_from("<Q", data)
    if not 0 < count <= (len(data) - 8) // 51:
        raise ValueError("Empty or truncated points3D.bin")
    ids = np.empty(count, dtype="<i8")
    xyz = np.empty((count, 3), dtype="<f8")
    if native is not None:
        if native.parse_table(data, len(data), count, ids.ctypes.data, xyz.ctypes.data):
            raise ValueError("Truncated points3D.bin")
    else:
        # The CPU reference and tests can inspect an album without building CUDA.
        pos = 8
        for i in range(count):
            if pos + 51 > len(data):
                raise ValueError("Truncated points3D.bin")
            point_id, x, y, z = struct.unpack_from("<Q3d", data, pos)
            ids[i] = point_id
            xyz[i] = (x, y, z)
            pos += 51 + 8 * struct.unpack_from("<Q", data, pos + 43)[0]
        if pos > len(data):
            raise ValueError("Truncated points3D.bin")
    order = ids.argsort()
    return ids[order], xyz[order]
