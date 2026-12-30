"""Score both COLMAP and FlashMVS depth/normal maps on the same synthetic truth."""

import json
import sys
from pathlib import Path

import numpy as np

from flashmvs.formats import read_map


def score(scene, truth):
    es, angles = [], []
    total = 0
    for path in sorted(truth.glob("*.npz")):
        gt = np.load(path)
        name = path.name[:-4] + ".geometric.bin"
        z = read_map(scene / "stereo/depth_maps" / name)[0]
        n = read_map(scene / "stereo/normal_maps" / name)
        valid = (z > 0) & np.isfinite(z)
        total += z.size
        es.append(np.abs(z[valid] / gt["depth"][valid] - 1))
        dot = (n * gt["normal"]).sum(0)[valid]
        angles.append(np.degrees(np.arccos(np.clip(dot, -1, 1))))
    e, a = np.concatenate(es), np.concatenate(angles)
    return dict(
        coverage=len(e) / total,
        median_abs_rel=float(np.median(e)),
        p90_abs_rel=float(np.percentile(e, 90)),
        median_normal_deg=float(np.median(a)),
        p90_normal_deg=float(np.percentile(a, 90)),
        valid_within_2pct=float(np.mean(e <= 0.02)),
        all_within_2pct=int((e <= 0.02).sum()) / total,
        all_within_1pct_10deg=int(((e <= 0.01) & (a <= 10)).sum()) / total,
    )


if __name__ == "__main__":
    print(json.dumps(score(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
