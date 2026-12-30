"""Decode photographs, project sparse priors and choose neighboring cameras."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from .colmap import View, read_points, read_views
from .config import MAX_NEIGHBORS, Settings

# Camera and SourceView in cuda/camera.cuh store intrinsics, extrinsics and warp matrices.
CAMERA_FIELDS = 21
SOURCE_FIELDS = 13
CAMERA_STRIDE = CAMERA_FIELDS + MAX_NEIGHBORS * SOURCE_FIELDS


@dataclass
class Scene:
    photos: np.ndarray
    cameras: np.ndarray
    seeds: np.ndarray
    origin: np.ndarray
    voxel: float
    metadata: list[dict]
    heldout: tuple


def read_image(folder, view: View, dst):
    path = folder / view.name
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise FileNotFoundError(f"Cannot decode {path}")
    camera = view.camera
    if abs((image.shape[1] / image.shape[0]) / (camera.width / camera.height) - 1) > 0.02:
        raise ValueError(f"{view.name}: aspect ratio differs from sparse model")
    height, width = dst.shape[:2]
    if image.shape[:2] != (height, width):
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    distortion = camera.params[4:]
    if np.any(distortion):
        K = camera.intrinsics(width, height)
        K[:2, 2] -= 0.5  # OpenCV indexes the first pixel at (0,0).
        image = cv2.undistort(image, K, np.pad(distortion, (0, 4 - len(distortion))))
    dst[:] = image


def _seed_map(out, uv, depth):
    """Propagate nearest sparse inverse depth in the quarter-resolution grid."""
    x, y = (uv / 4).astype(int).T
    grid = np.zeros_like(out)
    grid[y, x] = 1 / depth
    _, labels = cv2.distanceTransformWithLabels(
        (grid == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lookup = np.zeros(int(labels.max()) + 1, np.float32)
    lookup[labels[y, x]] = grid[y, x]
    out[:] = lookup[labels]


def _priors(cfg, views, sizes, cameras, seeds, native):
    ids, xyz = read_points(cfg.sparse, native)
    # A single split by 3D point ID excludes withheld tracks in every view.
    heldout = np.random.default_rng(2026).random(len(ids)) < cfg.holdout
    direct = None
    if ids[0] >= 0 and ids[-1] < len(ids) * 16:
        direct = np.full(int(ids[-1]) + 1, -1, np.int32)
        direct[ids] = np.arange(len(ids))

    # Cap each row of the co-visibility matrix at 32k sampled tracks.
    step = (len(ids) + 32767) // 32768
    visibility = np.zeros((len(views), (len(ids) + step - 1) // step), np.float32)

    def project(index):
        view = views[index]
        width, height = sizes[index]
        K = view.camera.intrinsics(width, height)
        tracks = view.point_ids
        if direct is None:
            indices = np.searchsorted(ids, tracks)
        else:
            if (tracks >= len(direct)).any():
                raise ValueError(f"{view.name}: invalid track ID")
            indices = direct[tracks]
        if (indices < 0).any() or (indices >= len(ids)).any() or (ids[indices] != tracks).any():
            raise ValueError(f"{view.name}: invalid track ID")

        points = (xyz[indices] - view.center) @ view.rotation.T
        front = (points[:, 2] > 0) & np.isfinite(points).all(1)
        points, indices = points[front], indices[front]
        pixels = points @ K.T
        uv = pixels[:, :2] / pixels[:, 2:]
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        training = inside & ~heldout[indices]
        testing = inside & heldout[indices]
        depths = points[training, 2]
        if len(depths) < 3:
            raise ValueError(f"{view.name}: fewer than 3 visible training points")
        used = indices[training]
        visibility[index, used[used % step == 0] // step] = 1
        lo, median, hi = np.quantile(depths, [0.005, 0.5, 0.995])
        cameras[index, :CAMERA_FIELDS] = np.r_[
            K[0, 0],
            K[1, 1],
            K[0, 2],
            K[1, 2],
            width,
            height,
            0.65 / hi,
            1.4 / lo,
            0,
            view.rotation.ravel(),
            view.center,
        ]
        _seed_map(seeds[index], uv[training], np.clip(depths, lo, hi))
        return K, median, (uv[testing].astype(np.int32), points[testing, 2])

    with ThreadPoolExecutor(min(cfg.threads, 4)) as pool:
        intrinsics, medians, tests = zip(*pool.map(project, range(len(views))))
    return np.array(intrinsics), np.array(medians), tests, visibility


def _neighbors(cfg, views, cameras, centers, intrinsics, medians, visibility):
    """Rank co-visible cameras by useful baseline. Pack each plane warp once."""
    common = cv2.gemm(visibility, visibility, 1, None, 0, flags=cv2.GEMM_2_T)
    inverse = np.linalg.inv(intrinsics)
    graph = []
    for i, view in enumerate(views):
        delta = centers[i] - centers
        baseline = np.linalg.norm(delta @ view.rotation[:2].T, axis=1)
        ratio = baseline / medians[i]
        rank = common[i] * np.minimum(1, ratio / 0.10) * np.exp(-((ratio / 0.42) ** 2))
        rank[baseline < 1e-6 * medians[i]] = 0
        sources = np.argsort(-rank)[: cfg.check_views]
        sources = sources[rank[sources] > 0]
        if len(sources) < cfg.min_views:
            raise ValueError(f"{view.name} has only {len(sources)} usable neighbors")
        graph.append(sources.tolist())
        cameras[i, 8] = 1 / (intrinsics[i, 0, 0] * np.median(baseline[sources[: cfg.views]]))
        pairs = cameras[i, CAMERA_FIELDS:].reshape(MAX_NEIGHBORS, SOURCE_FIELDS)
        pairs[:, -1] = -1
        for pair, j in zip(pairs, sources):
            projection = intrinsics[j] @ views[j].rotation
            pair[:9] = (projection @ view.rotation.T @ inverse[i]).ravel()
            pair[9:12] = projection @ delta[j]
            pair[12] = j
    return graph


def prepare(cfg: Settings, on_shape=None, native=None) -> Scene:
    views = read_views(cfg.sparse)
    n = len(views)
    if not 3 <= n <= 2048:
        raise ValueError(f"Need 3 to 2048 registered images, got {n}")
    sizes = [view.camera.size(cfg.width) for view in views]
    w, h = ((np.max(sizes, axis=0) + 3) // 4 * 4).tolist()
    if np.min(sizes) < 32 or n * w * h >= 2**30:
        raise ValueError("Use at least 32 pixels per side and fewer than 2^30 padded pixels")
    if on_shape is not None:
        on_shape(n, h, w)
    photos = np.zeros((n, h, w, 3), np.uint8)
    cameras = np.zeros((n, CAMERA_STRIDE), np.float32)
    seeds = np.empty((n, h // 4, w // 4), np.float32)
    centers = np.array([view.center for view in views])
    cv2.setNumThreads(1)

    # Decoding and sparse table processing run concurrently. Only the decoded
    # images are shared with workers, and each worker writes one distinct slice.
    with ThreadPoolExecutor(cfg.threads) as pool:
        jobs = [
            pool.submit(read_image, cfg.images, view, photos[i, :height, :width])
            for i, (view, (width, height)) in enumerate(zip(views, sizes))
        ]
        K, medians, tests, visibility = _priors(cfg, views, sizes, cameras, seeds, native)
        graph = _neighbors(cfg, views, cameras, centers, K, medians, visibility)
        voxel = cfg.voxel_px * float(np.median(medians / K[:, 0, 0]))
        origin = np.ascontiguousarray(np.median(centers, axis=0), np.float32)
        metadata = [
            dict(
                name=view.name,
                width=width,
                height=height,
                K=k.tolist(),
                R=view.rotation.tolist(),
                C=view.center.tolist(),
                neighbors=neighbors,
            )
            for view, (width, height), k, neighbors in zip(views, sizes, K, graph)
        ]
        for job in jobs:
            job.result()
    return Scene(photos, cameras, seeds, origin, voxel, metadata, tests)
