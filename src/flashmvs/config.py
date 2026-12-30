"""Options shared by reconstruction, benchmarking and the optional COLMAP reference."""

import os
from dataclasses import dataclass
from pathlib import Path

MAX_NEIGHBORS = 20
ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "build" / "libflashmvs.so"


@dataclass(frozen=True)
class Settings:
    images: Path
    sparse: Path | None
    out: Path
    width: int = 512
    device: int = 0
    threads: int = min(32, os.cpu_count() or 12)
    views: int = 6
    check_views: int = MAX_NEIGHBORS
    min_views: int = 2
    extra: int = 0
    ncc: float = 0.55
    relative: float = 0.015
    reproj: float = 1.25
    voxel_px: float = 1.5
    slots: int = 0
    no_recover: bool = False
    no_planar: bool = False
    holdout: float = 0.0
    fsync: bool = False
    repeat: int = 0

    def __post_init__(self):
        if self.device < 0 or self.threads < 1 or self.width < 32 or self.repeat < 0:
            raise ValueError("Check the device, thread count, image size and repetitions")
        if not 2 <= self.views <= 12 or not 1 <= self.min_views <= 6:
            raise ValueError("Use 2–12 matching views and 1–6 supporting views")
        if not max(self.views, self.min_views) <= self.check_views <= MAX_NEIGHBORS:
            raise ValueError("--check-views must cover --views and --min-views and be at most 20")
        if self.extra not in range(4) or not 0 <= self.holdout < 1:
            raise ValueError("Use 0–3 extra rounds and a holdout fraction in [0,1)")
        if not (
            0 < self.ncc <= 1 and 0 < self.relative < 1 and self.reproj > 0 and self.voxel_px > 0
        ):
            raise ValueError("Invalid matching thresholds or voxel size")
        if self.slots and (self.slots & (self.slots - 1) or not 1024 <= self.slots <= 2**29):
            raise ValueError("--slots must be a power of two in [1024, 2^29]")
