"""Check all FlashMVS files. Optionally compare to synthetic Z and camera normals."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .formats import POINT, ply_header, read_map


def metrics(meta, d, tests):
    counts, errors, total = [], [], 0
    for v, z, (uv, gt) in zip(meta, d, tests):
        counts.append(np.count_nonzero(z) / (v["height"] * v["width"]))
        pred = z[uv[:, 1], uv[:, 0]]
        a = pred > 0
        errors.append(np.abs(pred[a] - gt[a]) / gt[a])
        total += len(gt)
    out = dict(
        mean_valid=float(np.mean(counts)),
        min_valid=float(min(counts)),
        valid_pixels=int(np.count_nonzero(d)),
        nonempty_views=int(np.count_nonzero(counts)),
    )
    errors = np.concatenate(errors)
    if total:
        out["holdout"] = dict(
            observations=total,
            covered=len(errors) / total,
            all_within_2pct=int((errors <= 0.02).sum()) / total,
        )
        if errors.size:
            out["holdout"].update(
                median_abs_rel=float(np.median(errors)),
                p90_abs_rel=float(np.percentile(errors, 90)),
                valid_within_2pct=float(np.mean(errors <= 0.02)),
            )
    return out


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(root, gt=None):
    meta = json.loads((root / "cameras.json").read_text(encoding="utf-8"))
    report = json.loads((root / "run.json").read_text())
    require(len(meta) == report["views"] > 0, "Unexpected camera count")
    require(len({v["name"] for v in meta}) == len(meta), "Duplicate camera names")
    source = np.load(root / "provenance.npy", mmap_mode="r", allow_pickle=False)
    wh = [4 * ((max(v[d] for v in meta) + 3) // 4) for d in ("height", "width")]
    require(
        source.shape == (len(meta), *wh) and source.dtype == np.uint8,
        "Invalid dimensions or dtype in provenance.npy",
    )

    def frame(item):
        i, v = item
        name = v["name"] + ".geometric.bin"
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Invalid map path")
        d = read_map(root / "stereo/depth_maps" / name)
        n = read_map(root / "stereo/normal_maps" / name)
        w, h = v["width"], v["height"]
        require(d.shape == (1, h, w) and n.shape == (3, h, w), f"{name}: size mismatch")
        require(
            np.isfinite(d).all() and np.isfinite(n).all() and np.min(d) >= 0,
            f"{name}: invalid depth or normal values",
        )
        d = d[0]
        valid = d > 0
        label = source[i, :h, :w]
        require(np.array_equal(valid, label > 0), f"{name}: support mask mismatch")
        require(((label <= 20) | (label == 255)).all(), f"{name}: invalid support value")
        require(not source[i, h:].any() and not source[i, :h, w:].any(), f"{name}: nonzero padding")
        norm2 = (n * n).sum(0)
        require(
            np.all(np.abs(norm2 - valid) < 1e-4), f"{name}: normal lengths disagree with depth mask"
        )
        K = np.array(v["K"])
        x = (np.arange(w, dtype=np.float32) + 0.5 - K[0, 2]) / K[0, 0]
        y = (np.arange(h, dtype=np.float32) + 0.5 - K[1, 2]) / K[1, 1]
        require(
            np.max(n[0] * x[None] + n[1] * y[:, None] + n[2]) <= 1e-4, f"{name}: flipped normal"
        )
        if gt:
            with np.load(gt / (v["name"] + ".npz"), allow_pickle=False) as truth:
                dz = np.abs(d[valid] / truth["depth"][valid] - 1)
                dot = (n * truth["normal"]).sum(0)[valid]
            angle = np.rad2deg(np.arccos(np.clip(dot, -1, 1)))
            return valid.sum(), d.size, dz, angle
        return valid.sum(), d.size

    with ThreadPoolExecutor(6) as pool:
        vals = list(pool.map(frame, enumerate(meta)))
    count = sum(int(row[0]) for row in vals)
    require(count == report["metrics"]["valid_pixels"] > 0, "Unexpected valid pixel count")
    size = report["points"]
    expected = ply_header(size)
    ply = root / "fused.ply"
    require(
        size > 0 and ply.stat().st_size == len(expected) + size * POINT.itemsize,
        "Unexpected fused.ply size",
    )
    with ply.open("rb") as f:
        require(f.read(len(expected)) == expected, "Invalid FlashMVS PLY header")

        for i in range(0, size, 250000):
            arr = np.fromfile(f, dtype=POINT, count=min(size - i, 250000))
            require(np.isfinite(arr["xyz"]).all(), "Invalid PLY coordinates")
            require(np.all(np.abs((arr["normal"] ** 2).sum(1) - 1) < 1e-4), "Invalid PLY normals")
    out = dict(
        depth_files=len(meta),
        normal_files=len(meta),
        nonempty=sum(int(x[0] > 0) for x in vals),
        valid_pixels=count,
        coverage=count / sum(x[1] for x in vals),
        ply_vertices=size,
        planar_pixels=int(np.count_nonzero(source == 255)),
        recovered_pixels=int(np.count_nonzero(source == 1)),
    )
    for field in ("planar_pixels", "recovered_pixels"):
        require(out[field] == report[field], f"Incorrect {field} in run.json")
    if gt:
        e = np.concatenate([x[2] for x in vals])
        a = np.concatenate([x[3] for x in vals])
        out.update(
            median_abs_rel=np.median(e).item(),
            p90_abs_rel=float(np.percentile(e, 90)),
            median_normal_deg=np.median(a).item(),
            p90_normal_deg=float(np.percentile(a, 90)),
            valid_within_2pct=float(np.mean(e <= 0.02)),
        )
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="flashmvs validate", description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--gt", type=Path)
    a = p.parse_args(argv)
    try:
        print(json.dumps(validate(a.out, a.gt), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
