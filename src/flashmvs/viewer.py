"""Pack a FlashMVS reconstruction into an offline point cloud and map viewer."""

import argparse
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .formats import POINT, read_map

# Inverse depth grows from deep indigo to pale yellow. OpenCV expects BGR.
COLORS = ["211c54", "3056b4", "159db4", "58d4ad", "c9e96e", "ffbe52", "ff693e"]
RGB = np.array([list(bytes.fromhex(c)) for c in COLORS])
LUT = (
    np.column_stack(
        [
            np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(RGB)), channel)
            for channel in RGB.T[::-1]
        ]
    )
    .round()
    .astype("uint8")
    .reshape(256, 1, 3)
)


def encode(img, quality):
    ok, out = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, quality])
    if not ok:
        raise RuntimeError("OpenCV build lacks WebP encoding")
    return base64.b64encode(out).decode("ascii")


def colorize(depth, normals, mask):
    valid = depth > 0
    inv = np.divide(1, depth, out=np.zeros_like(depth), where=valid)
    far, near = np.percentile(inv[valid], [1, 99]) if valid.any() else (0.0, 1.0)
    z = np.uint8(255 * np.clip((inv - far) / max(near - far, 1.0e-7), 0, 1))
    colors = cv2.applyColorMap(z, LUT)
    # Flip Z for display, so camera-facing surfaces are blue.
    n = normals[::-1].transpose(1, 2, 0)
    normal = np.uint8(127.5 * (1 + np.clip(n * np.float32([-1.0, 1.0, 1.0]), -1, 1)))
    colors[~valid] = normal[~valid] = 0
    source = np.zeros_like(normal)
    source[(mask >= 2) & (mask <= 20)] = (178, 204, 61)
    source[mask == 1] = (240, 138, 98)
    source[mask == 255] = (88, 187, 255)
    return colors, normal, source


def point_data(path, limit):
    with path.open("rb") as src:
        header, end, _ = src.read(2048).partition(b"end_header\n")
    if not end or b"format binary_little_endian" not in header:
        raise ValueError("Expected a binary FlashMVS fused.ply")
    pts = np.memmap(path, mode="r", offset=len(header) + len(end), dtype=POINT)
    if not len(pts):
        raise ValueError("The cloud has no points")
    rng = np.random.default_rng(20)
    a = pts[rng.choice(len(pts), min(limit, len(pts)), replace=False)]
    lo = a["xyz"].min(0)
    step = np.maximum((a["xyz"].max(0) - lo) / 65535, 1.0e-10)
    pack = np.empty((len(a), 9), np.uint8)
    pack[:, :6] = np.round((a["xyz"] - lo) / step).astype("<u2").view(np.uint8)
    pack[:, 6:] = a["color"]
    return dict(
        origin=lo.tolist(),
        step=step.tolist(),
        count=len(pts),
        data=base64.b64encode(pack).decode("ascii"),
    )


def export(scene, out, limit=1400000, views=0, title=None, start=None):
    if limit <= 0 or views < 0:
        raise ValueError("Use a positive point count and non-negative view count")
    meta = json.loads((scene / "cameras.json").read_text(encoding="utf-8"))
    if not meta:
        raise ValueError("No cameras to display")
    labels = np.load(scene / "provenance.npy", mmap_mode="r", allow_pickle=False)
    if len(labels) != len(meta):
        raise ValueError("Mismatched cameras and provenance maps")
    if start is not None and not 0 <= start < len(meta):
        raise ValueError("--start must be a zero-based camera index")
    ids = (
        np.linspace(0, len(meta) - 1, min(views or len(meta), len(meta)))
        .round()
        .astype(int)
        .tolist()
    )
    if start is not None and start not in ids:
        ids[min(range(len(ids)), key=lambda j: abs(ids[j] - start))] = start
        ids.sort()

    def frame(i):
        v = meta[i]
        name = Path(v["name"])
        if name.is_absolute() or ".." in name.parts:
            raise ValueError("Invalid frame path")
        filename = str(name) + ".geometric.bin"
        d = read_map(scene / "stereo/depth_maps" / filename)[0]
        n = read_map(scene / "stereo/normal_maps" / filename)
        valid = d > 0
        pivot = 1.0
        if valid.any():
            central = d[
                d.shape[0] // 4 : 3 * d.shape[0] // 4, d.shape[1] // 4 : 3 * d.shape[1] // 4
            ]
            pivot = float(np.median(central[central > 0] if central.any() else d[valid]))
        mask = labels[i, : d.shape[0], : d.shape[1]]
        depth, normal, source = colorize(d, n, mask)
        camera = {k: v[k] for k in ("name", "width", "height", "K", "R", "C")}
        return dict(
            **camera,
            index=i,
            pivot=pivot,
            valid=float(valid.mean()),
            planar=float((mask == 255).mean()),
            z=encode(depth, 88),
            normal=encode(normal, 87),
            mask=encode(source, 101),
        )

    with ThreadPoolExecutor(8) as pool:
        frames = list(pool.map(frame, ids))
    first = ids.index(start) if start is not None else 0
    bundle = dict(
        title=title or scene.resolve().name,
        frames=frames,
        first=first,
        views=len(meta),
        **point_data(scene / "fused.ply", limit),
    )
    ui = Path(__file__).parent / "frontend"
    template = (ui / "viewer.html").read_text(encoding="utf-8")
    for tag, source in [
        ("<!-- LOGO -->", "mark.svg"),
        ("/* STYLES */", "style.css"),
        ("/* CLOUD */", "cloud.js"),
        ("/* APP */", "viewer.js"),
    ]:
        template = template.replace(tag, (ui / source).read_text(encoding="utf-8"))
    template = template.replace("DEPTH_COLORS", ",".join("#" + c for c in COLORS))
    if out.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("Use a .html file for the viewer")
    payload = json.dumps(bundle, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("DATA_BUNDLE", payload), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(prog="flashmvs view", description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--points", type=int, default=1400000, help="Maximum number of sampled points")
    p.add_argument(
        "--views", type=int, default=0, help="Evenly sample this many views (0 keeps all)"
    )
    p.add_argument("--start", type=int, help="Open on this zero-based camera index")
    p.add_argument("--title", help="Scene label, defaults to the result folder name")
    a = p.parse_args(argv)
    try:
        export(a.scene, a.output, a.points, a.views, a.title, a.start)
    except (OSError, RuntimeError, ValueError) as e:
        p.error(str(e))
    print(f"{a.output}  ({a.output.stat().st_size / 1e6:.1f} MB)")
