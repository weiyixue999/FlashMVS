"""Set up a pinned optional depth prior. Every checkpoint is hash-verified."""

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from ..config import ROOT

NAME = "depth_anything_v2_vits.pth"
SHA256 = "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378"


REVISION = "03876f8651c73a60fe4c2c48294e09fcb6838fcf"
URL = f"https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/{REVISION}/{NAME}"


def install():
    folder = Path(os.environ.get("WISHMVS_WEIGHTS", ROOT / "build/weights"))
    path = folder / NAME
    if path.is_file() or os.environ.get("WISHMVS_WEIGHTS"):
        return
    folder.mkdir(parents=True, exist_ok=True)
    print("Downloading the optional Depth Anything V2 Small checkpoint (95 MiB)", flush=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        target = Path(tmp) / NAME
        with urllib.request.urlopen(URL, timeout=35) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024**2)
        if hashlib.sha256(target.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Depth checkpoint checksum mismatch")
        target.replace(path)


if __name__ == "__main__":
    try:
        install()
    except (OSError, ValueError) as exc:
        print(
            f"Optional depth completion unavailable ({exc}). Continuing with stereo.",
            file=sys.stderr,
        )
