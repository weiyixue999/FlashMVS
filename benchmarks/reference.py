"""Run the COLMAP reference on the same pinhole images and same sparse split."""

import json
import struct
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pycolmap as pc

from flashmvs.cli import parse_run
from flashmvs.colmap import read_points, read_views
from flashmvs.formats import read_map
from flashmvs.scene import prepare, read_image
from flashmvs.validation import metrics


def setup(args):
    base = args.out
    views = read_views(args.sparse)
    ids, _ = read_points(args.sparse)
    s = base / "sparse"
    for path in [
        s,
        base / "images",
        base / "stereo/depth_maps",
        base / "stereo/normal_maps",
        base / "stereo/consistency_graphs",
    ]:
        path.mkdir(parents=True, exist_ok=True)
    rec = pc.Reconstruction(args.sparse)
    test = np.random.default_rng(2026).random(len(ids)) < args.holdout
    for point in ids[test]:
        rec.delete_point3D(int(point))
    scales = {}
    for key, camera in rec.cameras.items():
        w, h = camera.width, camera.height
        scale = min(1.0, args.width / max(w, h))
        W, H = round(w * scale), round(h * scale)
        scales[key] = (W / w, H / h)
        camera.rescale(W, H)
    rec.write_binary(s)
    # Rescale stored keypoint coordinates for the benchmark images.
    buf = bytearray((s / "images.bin").read_bytes())
    pos = 8
    for _ in range(len(views)):
        cid = struct.unpack_from("<i", buf, pos + 60)[0]
        pos = buf.index(0, pos + 64) + 1
        (count,) = struct.unpack_from("<Q", buf, pos)
        pos += 8
        obs = np.frombuffer(buf, dtype=[("uv", "<f8", 2), ("id", "<i8")], count=count, offset=pos)
        obs["uv"] *= scales[cid]
        pos += count * 24
    (s / "images.bin").write_bytes(buf)

    def write(view):
        name, _, _, (w, h, p), _ = view
        if len(p) > 4:
            raise ValueError("Reference harness expects undistorted pinhole images")
        scale = min(1.0, args.width / max(w, h))
        im = np.zeros((round(h * scale), round(w * scale), 3), np.uint8)
        read_image(args.images, view, im)
        path = base / "images" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        # COLMAP reads by file signature. No JPEG recompression.
        ok, png = cv2.imencode(".png", im, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError(f"Could not encode {name}")
        path.write_bytes(png.tobytes())

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(args.threads) as pool:
        list(pool.map(write, views))
    names = [v[0] for v in views]
    text = "".join(f"{name}\n__auto__, {min(20, len(names) - 1)}\n" for name in names)
    (base / "stereo/patch-match.cfg").write_text(text)
    (base / "stereo/fusion.cfg").write_text("\n".join(names) + "\n")


def main():
    args = parse_run(None)
    if args.sparse is None or args.out is None:
        raise SystemExit("The reference requires --sparse and --out")
    o = args.out
    if o.exists() and (not o.is_dir() or any(o.iterdir())):
        raise FileExistsError(f"{o} is not empty. Specify a new --out to avoid stale COLMAP maps")
    setup(args)
    p = pc.PatchMatchOptions()
    p.gpu_index = str(args.device)
    p.num_threads = args.threads
    pc.patch_match_stereo(o, options=p)
    scene = prepare(args)
    meta, tests = scene.metadata, scene.heldout
    del scene
    d = np.stack(
        [read_map(o / "stereo/depth_maps" / (v["name"] + ".geometric.bin"))[0] for v in meta]
    )
    report = dict(version=pc.__version__, metrics=metrics(meta, d, tests))
    (o / "cameras.json").write_text(json.dumps(meta))
    (o / "reference.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)
    opt = pc.StereoFusionOptions()
    opt.num_threads = args.threads
    pc.stereo_fusion(o / "fused.ply", o, options=opt, output_type="ply")
    with (o / "fused.ply").open("rb") as f:
        report["points"] = int(f.read(256).split(b"element vertex ")[1].split()[0])
    (o / "reference.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
