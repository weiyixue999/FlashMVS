"""Prepare a fixed 24-camera Garden subset (indices 30,32,...,76 in filename order)."""

import sys
from pathlib import Path

import pycolmap as pc


def main():
    src, dst = map(Path, sys.argv[1:])
    recon = pc.Reconstruction(src)
    images = sorted(recon.images.values(), key=lambda v: v.name)
    if len(images) != 185:
        raise ValueError("Expected the 185 Garden photos")
    for i, im in enumerate(images):
        if i not in range(30, 78, 2):
            recon.deregister_frame(im.frame_id)
    dst.mkdir(parents=True, exist_ok=False)
    recon.write_binary(dst)
    print(recon.summary())


if __name__ == "__main__":
    main()
