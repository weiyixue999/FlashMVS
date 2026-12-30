"""Resolve a photo directory into a calibrated input and a fresh output directory."""

import hashlib
import struct
from dataclasses import dataclass
from itertools import count
from pathlib import Path

from .colmap import MODEL_FILES, registered_names

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass(frozen=True)
class Album:
    sparse: Path
    source: str
    skipped: list[str]


def output_directory(images: Path, requested: Path | None, *, name: str = "dense") -> Path:
    if requested is not None:
        if requested.exists() and (not requested.is_dir() or any(requested.iterdir())):
            raise FileExistsError(f"{requested} is not empty. Specify a new --out.")
        return requested
    for index in count(1):
        directory = images.parent / (name if index == 1 else f"{name}-{index}")
        if not directory.exists():
            return directory


def _cache_path(images: Path, names: list[str]) -> Path:
    """Key the camera cache by album location, relative names, sizes and modification times."""
    key = hashlib.blake2b(digest_size=12)
    key.update(str(images.resolve()).encode())
    for name in names:
        stat = (images / name).stat()
        key.update(name.encode())
        key.update(struct.pack("<Qq", stat.st_size, stat.st_mtime_ns))
    return images.parent / ".wishmvs" / key.hexdigest()


def _complete(folder: Path) -> bool:
    return all((folder / name).is_file() for name in MODEL_FILES)


def _nearby_model(images: Path, names: set[str]) -> Path | None:
    for root in (images.parent / "sparse", images / "sparse"):
        if not root.is_dir():
            continue
        for path in (root, *sorted(root.glob("[0-9]*"))):
            if not _complete(path):
                continue
            try:
                if registered_names(path) == names:
                    return path
            except (ValueError, struct.error) as exc:
                print(f"Skipping invalid camera model {path} ({exc})")
    return None


def resolve_album(images: Path, sparse: Path | None, device: int, threads: int) -> Album:
    if not images.is_dir():
        raise FileNotFoundError(f"Expected a photo directory, got {images}")
    if sparse is not None:
        if not _complete(sparse):
            raise FileNotFoundError(f"Expected {', '.join(MODEL_FILES)} in {sparse}")
        return Album(sparse, "provided", [])

    names = sorted(
        path.relative_to(images).as_posix()
        for path in images.rglob("*")
        if path.is_file() and path.suffix.lower() in PHOTO_TYPES
    )
    if not 3 <= len(names) <= 2048:
        raise ValueError(f"Expected 3 to 2048 overlapping photos. Found {len(names)} in {images}.")
    model = _nearby_model(images, set(names))
    if model is not None:
        return Album(model, "adjacent", [])

    cache = _cache_path(images, names)
    legacy = images.parent / ".flashmvs" / cache.name
    if not _complete(cache) and _complete(legacy):
        cache = legacy
    source = "cached"
    if not _complete(cache):
        from .sfm import estimate

        estimate(images, names, cache, device, threads)
        source = "estimated"
    registered = registered_names(cache)
    if len(registered) < 3 or not registered.issubset(names):
        raise ValueError(f"Camera cache does not match this album: {cache}")
    return Album(cache, source, sorted(set(names) - registered))
