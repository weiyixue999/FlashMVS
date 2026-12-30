#!/usr/bin/env python3
"""Optional re-bake from the exact --save-state and matching raw mesh."""
import argparse
import json
from pathlib import Path
import numpy as np
from plyfile import PlyData
import torch
from joint import baking,assets


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reconstruction',type=Path,required=True,help='Folder with mesh.ply and transform.json')
    p.add_argument('--state',type=Path,required=True)
    assets.arguments(p,offline=True)
    a=p.parse_args()
    if not a.assets or not a.asset_dir:
        p.error('Provide --assets [scene|garden] and --asset-dir.')
    if a.repairs and a.assets!='garden':p.error('--repairs requires --assets garden')
    d=PlyData.read(a.reconstruction/'mesh.ply',known_list_len={'face':{'vertex_indices':3}})
    frame=json.loads((a.reconstruction/'transform.json').read_text())
    v=d['vertex'].data
    def gpu(x):return torch.from_numpy(np.ascontiguousarray(x)).cuda()
    xyz=gpu(np.stack([v[k] for k in 'xyz'],1))
    rgb=gpu(np.stack([v[k] for k in ('red','green','blue')],1))
    tri=gpu(np.int32(d['face'].data['vertex_indices']))
    s=baking.state(a.state)
    assets.deliver(s,xyz,tri,rgb,frame,a.asset_dir,a.assets=='garden',a.levels,a.repairs,a.backdrop)


if __name__=='__main__':main()
