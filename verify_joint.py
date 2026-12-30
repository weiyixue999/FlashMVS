#!/usr/bin/env python3
"""Load all three exported PLY files independently and verify rendered frames."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from joint.readback import load_gaussians,gsplat_view,load_mesh,mesh_view

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--indices',type=int,nargs='+',default=[0,55,136])
    p.add_argument('--width',type=int,default=832)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    cams=json.loads((a.folder/'cameras.json').read_text())
    ids=[k for k in a.indices if k<len(cams)]
    if not ids:raise ValueError('No valid indices')
    w=a.width;h=round(w*cams[0]['height']/cams[0]['width'])
    out=a.out or a.folder/'verified'
    out.mkdir(exist_ok=True,parents=True)
    mesh=load_mesh(a.folder/'mesh.ply')
    info={'vertices':len(mesh[0]),'faces':len(mesh[3]),'cameras':len(cams),'size':[w,h],'indices':ids}
    def save(rgb,name):
        if not cv2.imwrite(str(out/name),rgb[:,:,::-1]):raise IOError(name)
    coverage=[]
    for i in ids:
        rgb,d,n=mesh_view(*mesh,cams[i],w,h)
        save(rgb,f'mesh-{i:03d}.png')
        coverage.append(float((d>0).mean()))
    info['mesh_coverage']=coverage
    for disk in [True,False]:
        name='2dgs' if disk else '3dgs'
        m=load_gaussians(a.folder/(name+'.ply'),disk)
        summary=dict(count=m.count,sh=m.degree,alpha=[])
        for i in ids:
            rgb,alpha=gsplat_view(m,cams[i],w,h)
            assert np.isfinite(rgb).all() and np.isfinite(alpha).all() and alpha.mean()>.05
            summary['alpha'].append(float(alpha.mean()))
            save(np.uint8(rgb*255+.5),f'{name}-{i:03d}.png')
        info[name]=summary
    print(json.dumps(info,indent=2))
    (out/'verify.json').write_text(json.dumps(info,indent=2)+'\n')

if __name__=='__main__':
    main()
