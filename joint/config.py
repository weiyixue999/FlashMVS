"""CLI shared by the runner and lab."""
import argparse
import os
from pathlib import Path
from . import mesh,gaussian

FAST=dict(sfm='swift',width=512,pitch=.0018,mesh_support=1,weight=.24,component=50,
          smooth=4,tsdf_views=24,trunc=3.5,halo=1,bridge=2,steps=260,subsample=4,
          fit_width=896,spacing=.0022,seed_support=3,sigma=.34,alpha=.60,
          lr=[.58,4.5,3.5,1.4,.21],min_grad=.004,mesh_format='both')
QUALITY={**FAST,'sfm':'fine','width':1024,'fast_decode':False,'sources':9,'extra':1,
         'pitch':.00128,'radius':.295,'trunc':3.7,'halo':2,'bridge':3,'tsdf_views':36,'smooth':5,
         'component':100,'fit_width':1088,'steps':1200,'spacing':.0018,'alpha':.61,
         'lr':[.58,3.8,3.2,1.4,.25],'min_grad':0.}
PORTABLE={**FAST,'pitch':.00206,'spacing':.00235,'max_splats':1160000,'halo':2,'bridge':3,
          'steps':264,'sigma':.35,'live_res':4096,'live_faces':180000}
PRESETS={'standard':{},'fast':FAST,'portable':PORTABLE,'quality':QUALITY}

def parse(p,argv=None):
    # Apply profiles before the final parse so explicit flags always win.
    profiles=argparse.ArgumentParser(add_help=False)
    profiles.add_argument('--profile',choices=list(PRESETS),default='standard')
    a,_=profiles.parse_known_args(argv)
    p.add_argument('--profile',choices=list(PRESETS),default=a.profile)
    p.set_defaults(**PRESETS[a.profile])
    return p.parse_args(argv)

def options():
    p=argparse.ArgumentParser(description="FlashSfM + FlashMVS → triangle mesh, 2DGS and 3DGS")
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--runs',type=int,default=1)
    p.add_argument('--threads',type=int,default=min(os.cpu_count() or 8,44))
    p.add_argument('--fast-decode',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--sfm',choices=['swift','quick','standard','fine','broad','thorough'],default='quick')
    p.add_argument('--width',type=int,default=512)
    p.add_argument('--feature-width',type=int,default=0,help='Cap the width used only for feature extraction')
    p.add_argument('--sources',type=int,default=6)
    p.add_argument('--checks',type=int,default=20)
    p.add_argument('--extra',type=int,default=0)
    p.add_argument('--min-support',type=int,default=2)
    p.add_argument('--recover',type=int,default=1)
    p.add_argument('--ncc',type=float,default=.55)
    p.add_argument('--relative',type=float,default=.015)
    p.add_argument('--reproj',type=float,default=1.25)
    p.add_argument('--mesh-format',choices=['ply','glb','both'],default='ply')
    p.add_argument('--table-height',type=float,help='Opt-in tabletop orbit calibration in meters')
    mesh.arguments(p)
    gaussian.arguments(p)
    return p
