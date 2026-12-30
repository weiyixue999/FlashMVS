"""Estimate missing camera poses. Imported only when no usable sparse model exists."""

from pathlib import Path
from tempfile import TemporaryDirectory


def _largest(models):
    return max(models.values(), key=lambda m: m.num_reg_images(), default=None)


def _map(pc, db, images, work, count, threads, device):
    """Try global mapping first, then incremental mapping on a fragmented graph."""
    options = pc.GlobalPipelineOptions()
    options.num_threads = threads
    options.random_seed = 2026
    options.mapper.ba_gpu_index = str(device)
    destination = work / "global"
    destination.mkdir()
    try:
        model = _largest(pc.global_mapping(db, images, destination, options))
    except RuntimeError as exc:
        print(f"Global mapping failed ({exc}). Trying incremental mapping.", flush=True)
        model = None
    if model is not None and model.num_reg_images() >= max(3, 0.95 * count):
        return model

    options = pc.IncrementalPipelineOptions()
    options.num_threads = threads
    options.random_seed = 2026
    options.min_model_size = min(10, count)
    options.extract_colors = False
    destination = work / "incremental"
    destination.mkdir()
    other = _largest(pc.incremental_mapping(db, images, destination, options))
    if model is None or (other is not None and other.num_reg_images() > model.num_reg_images()):
        return other
    return model


def estimate(images: Path, names: list[str], target: Path, device: int, threads: int) -> None:
    """Write a complete COLMAP model atomically. Temporary feature data stays local."""
    try:
        import pycolmap as pc
    except ImportError as exc:
        raise RuntimeError(
            "Estimating camera poses requires PyCOLMAP. Run bash scripts/bootstrap.sh "
            "or supply an existing model with --sparse."
        ) from exc

    threads = min(threads, 16)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mapping-", dir=target.parent) as tmp:
        work = Path(tmp)
        db = work / "features.db"
        backend = pc.Device.cuda if pc.has_cuda else pc.Device.cpu
        extraction = pc.FeatureExtractionOptions()
        extraction.max_image_size = 2048
        extraction.sift.max_num_features = 4096
        matching = pc.FeatureMatchingOptions()
        matching.max_num_matches = 8192
        for options in (extraction, matching):
            options.gpu_index = str(device)
            options.num_threads = threads
            options.use_gpu = pc.has_cuda

        old_level = pc.logging.minloglevel
        try:
            pc.logging.minloglevel = pc.logging.ERROR
            print(f"SfM  Extracting features from {len(names)} photos", flush=True)
            pc.extract_features(
                db, images, image_names=names, extraction_options=extraction, device=backend
            )
            print("SfM  Matching photos", flush=True)
            pc.match_exhaustive(db, matching_options=matching, device=backend)
            print("SfM  Estimating cameras", flush=True)
            model = _map(pc, db, images, work, len(names), threads, device)
        finally:
            pc.logging.minloglevel = old_level
        if model is None or model.num_reg_images() < 3 or model.num_points3D() < 3:
            raise RuntimeError(
                "Could not register three cameras. Check overlap, parallax and image quality."
            )
        result = work / "sparse"
        result.mkdir()
        model.write_binary(result)
        result.rename(target)
