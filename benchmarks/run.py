#!/usr/bin/env python3
"""Reproduce the Mip-NeRF 360 benchmark. Keep only measured warm samples in CSV."""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SCENES = (
    "bicycle",
    "bonsai",
    "counter",
    "flowers",
    "garden",
    "kitchen",
    "room",
    "stump",
    "treehill",
)


def summarize(scene, report, checks):
    opts = report["options"]
    protocol = report["protocol"]
    samples = [row["total"] for row in report["timing_seconds"]]
    if not (
        opts["fsync"]
        and protocol["includes_fsync"]
        and protocol["warm_only"]
        and protocol["warmup_runs"] == 1
        and len(samples) == protocol["measured_runs"] == opts["repeat"]
        and all(0 < s < float("inf") for s in samples)
    ):
        raise ValueError(f"{scene}: expected synchronized warm samples")
    mid = median(samples)
    if (
        mid != report["warm_median_seconds"]["total"]
        or not checks["depth_files"] == checks["normal_files"] == report["views"]
        or checks["ply_vertices"] != report["points"]
    ):
        raise ValueError(f"{scene}: result and report disagree")
    m = report["metrics"]["holdout"]
    width, height = report["resolution_0"]
    return dict(
        scene=scene,
        images=report["views"],
        width=width,
        height=height,
        warm_median_s=f"{mid:.9f}",
        images_per_s=f"{report['views'] / mid:.3f}",
        coverage_pct=f"{100 * checks['coverage']:.5f}",
        points=report["points"],
        observations=m["observations"],
        within_2pct=f"{100 * m['all_within_2pct']:.5f}",
        grid_slots=report["grid_slots"],
        **{f"warm_{i}_s": f"{s:.9f}" for i, s in enumerate(samples, 1)},
    )


def benchmark(args):
    rows = []
    for name in args.scenes:
        folder = args.out / name
        if not args.summarize:
            base = args.dataset / name
            cmd = [
                str(ROOT / "flashmvs"),
                "benchmark",
                str(base / "images_4"),
                "-s",
                str(base / "sparse/0"),
                "-o",
                str(folder),
                "--width",
                str(args.width),
                "--threads",
                str(args.threads),
                "--holdout",
                "0.15",
                "--repeat",
                str(args.repeat),
                "--device",
                str(args.device),
            ]
            print(f"\n{name}", flush=True)
            subprocess.run(cmd, check=True)
            stats = subprocess.check_output([str(ROOT / "flashmvs"), "validate", str(folder)])
            (folder / "validation.json").write_bytes(stats)
        report = json.loads((folder / "run.json").read_text())
        checks = json.loads((folder / "validation.json").read_text())
        row = summarize(name, report, checks)
        if rows and row.keys() != rows[0].keys():
            raise ValueError("All scenes must have the same number of measured runs")
        rows.append(row)
    target = args.out / "warm.csv"
    with target.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nVerified {len(rows)} scenes. Saved {target}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, help="Parent of the Mip-NeRF 360 scene directories")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--threads", type=int, default=40)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument(
        "--summarize", action="store_true", help="Recreate warm.csv from existing validated reports"
    )
    args = p.parse_args()
    if not args.summarize and args.dataset is None:
        p.error("Provide --dataset or use --summarize with an existing result")
    benchmark(args)
