"""CLI shared by the runner and lab."""
import argparse
import os
from pathlib import Path
from . import mesh,gaussian

def options():
    p=argparse.ArgumentParser(description="FlashSfM + FlashMVS → triangle mesh, 2DGS and 3DGS")
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--runs',type=int,default=1)
    p.add_argument('--threads',type=int,default=min(os.cpu_count() or 8,44))
    p.add_argument('--fast-decode',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--sfm',choices=['quick','standard','fine'],default='quick')
    p.add_argument('--width',type=int,default=512)
    p.add_argument('--sources',type=int,default=6)
    p.add_argument('--checks',type=int,default=20)
    p.add_argument('--extra',type=int,default=0)
    p.add_argument('--min-support',type=int,default=2)
    p.add_argument('--recover',type=int,default=1)
    p.add_argument('--ncc',type=float,default=.55)
    p.add_argument('--relative',type=float,default=.015)
    p.add_argument('--reproj',type=float,default=1.25)
    mesh.arguments(p)
    gaussian.arguments(p)
    return p
