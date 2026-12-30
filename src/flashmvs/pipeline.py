"""Run calibrated multi-view stereo and stream the results to disk."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from statistics import median
from time import perf_counter

import numpy as np

from . import backend
from .config import Settings
from .formats import save_cloud, save_maps, sync_outputs, write_json
from .scene import prepare
from .validation import metrics


def _export(cfg, library, scene, buffers, pool):
    writes = []

    def on_ready(first, count):
        if first < 0:
            writes.append(pool.submit(save_cloud, cfg.out, buffers.points[:count]))
            return
        for i in range(first, first + count):
            writes.append(
                pool.submit(
                    save_maps, cfg.out, scene.metadata[i], buffers.depth[i], buffers.normal[i]
                )
            )

    points = backend.solve(library, cfg, scene, buffers, on_ready)
    writes.append(pool.submit(np.save, cfg.out / "provenance.npy", buffers.support))
    write_json(cfg.out / "cameras.json", scene.metadata, indent=1)
    for job in writes:
        job.result()
    return points


def _pass(cfg, library, buffers):
    # The clock includes input parsing, image decoding, stereo and output writes.
    start = perf_counter()
    with ThreadPoolExecutor(min(cfg.threads, 12)) as pool:
        startup = pool.submit(backend.initialize, library, cfg.device)
        allocation = None

        def on_shape(n, h, w):
            nonlocal allocation
            if buffers is None or buffers.depth.shape != (n, h, w):
                allocation = pool.submit(backend.allocate, cfg, n, h, w)

        scene = prepare(cfg, on_shape, library)
        if allocation is not None:
            buffers = allocation.result()
        startup.result()
        points = _export(cfg, library, scene, buffers, pool)
    if cfg.fsync:
        sync_outputs(cfg.out, cfg.threads)
    elapsed = perf_counter() - start
    return buffers, scene, points, elapsed


def reconstruct(cfg: Settings, *, pose_source="provided", skipped=()) -> dict:
    """One reconstruction, or a warm-up followed by cfg.repeat synchronized measurements."""
    if cfg.out.exists() and (not cfg.out.is_dir() or any(cfg.out.iterdir())):
        raise FileExistsError(f"{cfg.out} is not empty. Specify a new --out.")
    library = backend.load()
    cfg.out.mkdir(parents=True, exist_ok=True)
    buffers = None
    samples = []
    for index in range(cfg.repeat + 1):
        buffers, scene, points, elapsed = _pass(cfg, library, buffers)
        if index:
            samples.append(elapsed)
            print(f"Warm {index}/{cfg.repeat}  {elapsed:.3f} s", flush=True)
        elif cfg.repeat:
            print("Warm-up complete. Measuring full exports.", flush=True)
        if index != cfg.repeat:
            del scene  # Reuse host output allocation only. Always reload the photos and model.

    first = scene.metadata[0]
    report = dict(
        options=asdict(cfg),
        pose_source=pose_source,
        skipped_images=list(skipped),
        views=len(scene.metadata),
        resolution_0=[first["width"], first["height"]],
        points=points,
        voxel=scene.voxel,
        grid_slots=buffers.slots,
        recovered_pixels=int(np.count_nonzero(buffers.support == 1)),
        planar_pixels=int(np.count_nonzero(buffers.support == 255)),
        metrics=metrics(scene.metadata, buffers.depth, scene.heldout),
    )
    if samples:
        report["protocol"] = dict(
            warmup_runs=1, measured_runs=cfg.repeat, warm_only=True, includes_fsync=cfg.fsync
        )
        report["timing_seconds"] = [{"total": sample} for sample in samples]
        report["warm_median_seconds"] = {"total": median(samples)}
        print(f"Warm median  {median(samples):.3f} s over {len(samples)} runs")
    write_json(cfg.out / "run.json", report)
    print(
        f"MVS  {len(scene.metadata)} views, {points:,} fused points, "
        f"{report['metrics']['mean_valid']:.2%} valid depth"
    )
    print("Output ", cfg.out)
    return report
