"""Produce one editable mesh and a standalone browser preview from the same inputs."""

import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _notes(result):
    inputs = result["inputs"]
    if inputs["unselected"]:
        yield f"Sampled {inputs['sampled']} of {inputs['found']} images in natural filename order."
    if inputs["skipped"]:
        yield f"Skipped {len(inputs['skipped'])} files. See inputs.skipped in report.json."
    if result["sfm"]["unregistered"]:
        yield "Some photos did not register. See sfm.unregistered in report.json."
    if not result["prior"]["active"]:
        yield f"Optional depth completion inactive ({result['prior']['reason']})."
    if result["mesh_coverage"]["minimum"] < 0.8:
        yield "Some viewpoints contain gaps. Distant and unobserved surfaces may be open."


def export(args, names, out, start):
    # Overlap image reads and CPU decoding with CUDA initialization.
    from .ingest import read

    with ThreadPoolExecutor(1) as pool:
        load = pool.submit(read, args.images, names, threads=args.threads)
        import torch

        if not torch.cuda.is_available() or args.device >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device {args.device} is unavailable. Check your GPU and PyTorch installation."
            )
        torch.cuda.set_device(args.device)
        from .asset import build
        from .geometry import Clock

        rgb, meta, inputs = load.result()

    clock = Clock()
    clock.start = clock.last = start
    clock.lap("startup_and_decode")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".wishmvs-") as folder:
        staging = Path(folder)
        glb = staging / "asset.glb"
        result = build(rgb, meta, clock, glb)
        del rgb
        elapsed = clock.last - start
        result.update(
            inputs=inputs,
            elapsed_to_asset=elapsed,
            stages=clock.secs,
            gpu=torch.cuda.get_device_name(),
            vram_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        result["notes"] = list(_notes(result))

        if not args.no_viewer:
            from .preview import page

            title = (
                args.images.parent.name
                if args.images.name.lower().split("_")[0] in ("images", "photos", "frames")
                else args.images.name
            )
            page(glb, staging / "preview.html", title or "Scene", result)
            clock.lap("html")
            result["elapsed_to_html"] = clock.last - start

        report = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        (staging / "report.json").write_text(report + "\n", encoding="utf-8")
        # Publish the finished directory atomically. An existing nonempty output is never replaced.
        os.replace(staging, out)

    print(f"Asset    {out / 'asset.glb'}")
    print(
        f"{result['sfm']['registered']}/{inputs['found']} views, "
        f"{result['surface']['faces']:,} triangles, {result['surface']['size']} px, {elapsed:.3f} s to GLB"
    )
    if not args.no_viewer:
        print(f"Preview  {out / 'preview.html'} ({result['elapsed_to_html']:.3f} s total)")
    for note in result["notes"]:
        print(" ", note)
