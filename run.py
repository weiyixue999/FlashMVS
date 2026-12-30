"""Compatibility for earlier scripts. New users can run ./flashmvs IMAGES."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from flashmvs.cli import run  # noqa: E402
from flashmvs.formats import read_map as read_map  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    if not any(arg == "--width" or arg.startswith("--width=") for arg in args):
        args.extend(["--width", "768"])
    run(args, legacy=True)
