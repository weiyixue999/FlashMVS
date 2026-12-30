"""WishMVS command line. The only required argument is a photo directory."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

from .config import Settings

HELP = """WishMVS  •  CUDA multi-view stereo

Usage
  ./wishmvs /path/to/images
  ./wishmvs /path/to/images --relight

Find a matching sparse model or estimate the cameras from the photos.
Write depth maps, normals, support labels, fused.ply and inspect.html
to a new dense/ directory beside the photos.

With --relight, use the high-resolution mesh pipeline to write asset.glb,
preview.html and report.json to relight/ beside the photos. Run
./wishmvs --relight --help for options.

Optional commands
  doctor                   Check the Python packages and CUDA device
  demo -o results/demo     Reconstruct a synthetic scene with known geometry
  benchmark IMAGES         Measure warm, synchronized MVS exports
  validate DENSE           Verify the exported files
  view DENSE FILE.html     Package a result for offline inspection
  run --help               Show reconstruction options
"""


def parse_run(argv, *, benchmark=False):
    command = "./wishmvs benchmark" if benchmark else "./wishmvs"
    parser = argparse.ArgumentParser(prog=command, description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, metavar="IMAGES", help="Photo directory")
    parser.add_argument("-i", "--images", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("-s", "--sparse", type=Path, help="Use an explicit COLMAP binary model")
    parser.add_argument("-o", "--out", type=Path, help="Output directory (default next to IMAGES)")
    parser.add_argument(
        "--width", type=int, default=Settings.width, help="Maximum long edge (default 512)"
    )
    parser.add_argument("--device", type=int, default=Settings.device, help="CUDA device index")
    parser.add_argument("--threads", type=int, default=Settings.threads, help="CPU image workers")
    if benchmark:
        parser.add_argument("--repeat", type=int, default=5, help="Measured exports after warm-up")
        parser.set_defaults(fsync=True, no_viewer=True)
    else:
        parser.add_argument(
            "--no-viewer", action="store_true", help="Skip the offline HTML preview"
        )
        parser.add_argument(
            "--fsync", action="store_true", help="Synchronize all exported data files"
        )
        parser.add_argument("--runs", type=int, default=1, help=argparse.SUPPRESS)

    tuning = parser.add_argument_group("Matching and fusion")
    tuning.add_argument(
        "--views", type=int, default=Settings.views, help="Photometric sources per view"
    )
    tuning.add_argument(
        "--check-views", type=int, default=Settings.check_views, help="Geometric neighbors"
    )
    tuning.add_argument(
        "--min-views", type=int, default=Settings.min_views, help="Required support"
    )
    tuning.add_argument("--extra", type=int, default=Settings.extra, help="Extra rounds per level")
    tuning.add_argument(
        "--no-recover", action="store_true", help="Disable both hole recovery passes"
    )
    tuning.add_argument("--no-planar", action="store_true", help="Disable local plane completion")
    tuning.add_argument("--ncc", type=float, default=Settings.ncc, help="Minimum correlation")
    tuning.add_argument(
        "--relative", type=float, default=Settings.relative, help="Relative depth tolerance"
    )
    tuning.add_argument(
        "--reproj", type=float, default=Settings.reproj, help="Reprojection tolerance in pixels"
    )
    tuning.add_argument(
        "--voxel-px", type=float, default=Settings.voxel_px, help="Voxel size in pixels"
    )
    tuning.add_argument(
        "--slots", type=int, default=Settings.slots, help="Voxel hash size (0 for automatic)"
    )
    tuning.add_argument(
        "--holdout", type=float, default=0.0, help="Fraction of tracks reserved for evaluation"
    )
    args = parser.parse_args(argv)
    if bool(args.directory) == bool(args.images):
        parser.error("Specify one image directory")
    args.images = Path(os.path.abspath(args.directory or args.images))
    del args.directory
    if not benchmark:
        args.repeat = args.runs - 1
        del args.runs
    if args.repeat < int(benchmark):
        parser.error("Use a positive number of passes")
    return args


def run(argv, *, benchmark=False, legacy=False):
    args = parse_run(argv, benchmark=benchmark)
    from .inputs import output_directory, resolve_album
    from .pipeline import reconstruct

    no_viewer = args.no_viewer or legacy
    del args.no_viewer
    args.out = output_directory(args.images, args.out)
    # Check parameters before spending time on camera estimation.
    cfg = Settings(**vars(args))
    album = resolve_album(cfg.images, cfg.sparse, cfg.device, cfg.threads)
    print(f"Cameras  {album.source}  {album.sparse}", flush=True)
    if album.skipped:
        print(f"Unregistered  {len(album.skipped)} photos. See skipped_images in run.json.")
    cfg = replace(cfg, sparse=album.sparse)
    reconstruct(cfg, pose_source=album.source, skipped=album.skipped)
    if not no_viewer:
        from .viewer import export

        target = cfg.out / "inspect.html"
        export(cfg.out, target, title=cfg.images.parent.name or cfg.images.name)
        print("Preview ", target)


def doctor(argv):
    from importlib import import_module

    parser = argparse.ArgumentParser(prog="./wishmvs doctor", description="Check the installation")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args(argv)
    print(f"Python     {sys.version.split()[0]}   {sys.executable}")
    for name in ("numpy", "cv2", "pycolmap"):
        try:
            module = import_module(name)
        except ImportError:
            if name != "pycolmap":
                raise
            print("PyCOLMAP   Unavailable. Supply an existing camera model.")
            continue
        print(f"{name:10} {module.__version__}")
        if name == "cv2" and not module.haveImageWriter(".webp"):
            raise RuntimeError("OpenCV needs WebP support for the offline viewer.")
    from . import backend

    backend.initialize(backend.load(), args.device)
    print(f"CUDA       device {args.device} ready")


def demo(argv):
    from .pipeline import reconstruct
    from .synthetic import create
    from .validation import validate
    from .viewer import export

    parser = argparse.ArgumentParser(
        prog="./wishmvs demo", description="Run a nine-view synthetic check"
    )
    parser.add_argument(
        "-o", "--out", type=Path, default=Path("results/demo"), help="New output directory"
    )
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    create(args.out)
    cfg = Settings(
        args.out / "images",
        args.out / "sparse/0",
        args.out / "dense",
        width=383,
        holdout=0.15,
        device=args.device,
    )
    reconstruct(cfg)
    stats = validate(cfg.out, args.out / "gt")
    print(
        f"Median relative depth error {stats['median_abs_rel']:.3%}, "
        f"median normal error {stats['median_normal_deg']:.2f} degrees"
    )
    export(cfg.out, args.out / "inspect.html", title="Two planes")
    print("Preview ", (args.out / "inspect.html").resolve())


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("help", "-h", "--help"):
        print(HELP)
        return
    first, *tail = argv
    if first not in ("benchmark", "doctor", "demo", "view", "validate") and "--relight" in argv:
        from .relight.cli import run as export_asset

        export_asset(tail if first == "run" else argv)
    elif first == "doctor":
        doctor(tail)
    elif first == "demo":
        demo(tail)
    elif first == "validate":
        from .validation import main as validate

        validate(tail)
    elif first == "view":
        from .viewer import main as view

        view(tail)
    elif first in ("run", "benchmark"):
        run(tail, benchmark=first == "benchmark")
    else:
        run(argv)
