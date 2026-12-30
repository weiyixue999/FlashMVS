"""Build a relightable, textured GLB from a directory of overlapping photos."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from ..config import ROOT, Settings

SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".jfif",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
    ".bmp",
    ".heic",
    ".heif",
    ".avif",
}


def natural(name):
    return tuple(
        (0, int(q)) if q.isdecimal() else (1, q.casefold()) for q in re.split(r"(\d+)", name)
    )


def photos(folder):
    if not folder.is_dir():
        raise ValueError(f"Expected a photo directory, got {folder}")
    names = []
    for p in folder.rglob("*"):
        rel = p.relative_to(folder)
        if (
            p.is_file()
            and p.suffix.lower() in SUFFIXES
            and not any(i.startswith(".") for i in rel.parts)
        ):
            names.append(rel.as_posix())
    if len(names) < 4:
        raise ValueError("Provide at least four overlapping photos of one static scene.")
    return sorted(names, key=lambda name: (natural(name), name))


def parse(argv):
    parser = argparse.ArgumentParser(prog="./wishmvs", description=__doc__)
    parser.add_argument("images", type=Path, metavar="IMAGES")
    parser.add_argument(
        "--relight", action="store_true", required=True, help="Export a textured PBR mesh"
    )
    parser.add_argument(
        "-o", "--out", type=Path, help="Empty output folder (default relight/ beside IMAGES)"
    )
    parser.add_argument(
        "--no-viewer", action="store_true", help="Skip the offline relighting preview"
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument(
        "--threads", type=int, default=Settings.threads, help="Image decoding workers"
    )
    args = parser.parse_args(argv)
    if args.device < 0 or args.threads < 1:
        parser.error("Use a nonnegative device index and a positive number of threads")
    args.images = Path(os.path.abspath(args.images.expanduser()))
    if args.out:
        args.out = args.out.expanduser().absolute()
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            parser.error(f"{args.out} is not an empty output directory")
    return args


def prepare_runtime():
    """Install only the optional dependencies and reuse the compiled kernels."""
    if os.environ.get("WISHMVS_RELIGHT_PYTHON"):
        os.environ["WISHMVS_RELIGHT_PYTHON"] = sys.executable
    try:
        subprocess.run(["bash", "scripts/relight/bootstrap.sh"], cwd=ROOT, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("Could not prepare --relight. Check the setup output above.") from exc
    environment = ROOT / ".venv-relight"
    if not os.environ.get("WISHMVS_RELIGHT_PYTHON") and Path(sys.prefix).resolve() != environment:
        python = environment / "bin/python"
        os.execv(python, [str(python), "-m", "wishmvs", *sys.argv[1:]])
    sys.path.insert(0, str(ROOT / "third_party/FlashSfM"))
    os.environ["WISHMVS_SFM_LIBRARY"] = str(ROOT / "build/relight/libflashsfm.so")


def run(argv):
    args = parse(argv)
    names = photos(args.images)
    prepare_runtime()
    start = perf_counter()
    from ..inputs import output_directory
    from .export import export

    out = output_directory(args.images, args.out, name="relight")
    export(args, names, out, start)
