#!/usr/bin/env python3
"""Read a delivered mesh, optional capture GLB, and both PLYs with independent renderers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import cv2
import numpy as np
from joint.readback import load_gaussians,gsplat_view,load_mesh,mesh_view
from joint.inspect import load_capture,capture_view


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--indices',type=int,nargs='+',default=[0,55,136],help='PNG views to save')
    p.add_argument('--all',action='store_true',help='Compute metrics at every input camera')
    p.add_argument('--capture',type=Path,help='Optional capture GLB in the same calibrated frame')
    p.add_argument('--backdrop',type=Path,help='Measure a separate backdrop only after mesh coverage')
    p.add_argument('--width',type=int,default=832)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    cv2.setNumThreads(1)
    cams=json.loads((a.folder/'cameras.json').read_text())
    selected=[k for k in a.indices if 0<=k<len(cams)]
    ids=list(range(len(cams))) if a.all else selected
    if not ids or not 16<=a.width<=4096:p.error('Use valid camera indices and image size')
    w=a.width;h=round(w*cams[0]['height']/cams[0]['width'])
    out=a.out or a.folder/'verified'
    out.mkdir(exist_ok=True,parents=True)
    mesh=load_mesh(a.folder/'mesh.ply')
    glb=load_capture(a.capture,json.loads((a.folder/'transform.json').read_text())) if a.capture else None
    if a.backdrop and not glb:p.error('Use --backdrop together with --capture')
    layer=load_capture(a.backdrop,json.loads((a.folder/'transform.json').read_text())) if a.backdrop else None
    info=dict(vertices=len(mesh[0]),faces=len(mesh[3]),cameras=len(cams),width=w,height=h,view_ids=ids)
    def save(rgb,key,i):
        if i not in selected:return
        label=key if len(selected)==1 else f'{key}-{i:03d}'
        if not cv2.imwrite(str(out/(label+'.png')),rgb[:,:,::-1]):raise IOError(label)
    def view(i):
        rgb,d,_=mesh_view(*mesh,cams[i],w,h)
        save(rgb,'raw',i)
        row=dict(raw_mesh_coverage=float((d>0).mean()))
        if glb:
            tex,z,_=capture_view(glb,cams[i],w,h)
            save(tex,'uv',i)
            row.update(capture_glb_coverage=float((z>0).mean()),covered_rgb_under4=float(((z>0)&(tex.max(2)<4)).mean()))
            if layer:
                background,zfar,_=capture_view(layer,cams[i],w,h)
                missing=(z<=0)&(zfar>0)
                tex[missing]=background[missing]
                save(tex,'composite',i)
                row.update(with_backdrop_coverage=float(((z>0)|missing).mean()),
                           with_backdrop_rgb_under4=float((tex.max(2)<4).mean()))
        return row
    with ThreadPoolExecutor(10) as pool:
        rows=list(pool.map(view,ids))
    for disk in [True,False]:
        name='2dgs' if disk else '3dgs'
        m=load_gaussians(a.folder/(name+'.ply'),disk)
        info[name]=dict(count=m.count,degree=m.degree)
        for row,i in zip(rows,ids):
            rgb,alpha=gsplat_view(m,cams[i],w,h)
            if not (np.isfinite(rgb).all() and np.isfinite(alpha).all() and alpha.mean()>.05):
                raise ValueError(f'Invalid {name} at camera {i}')
            row[name+'_mean_alpha']=float(alpha.mean())
            row[name+'_alpha_below_95']=float((alpha<.95).mean())
            row[name+'_rgb_under4']=float((rgb.max(2)<4/255.).mean())
            save(np.uint8(rgb*255+.5),name,i)
        del m
    info['measurements']={k:[r[k] for r in rows] for k in rows[0]}
    info['means']={k:float(np.mean(v)) for k,v in info['measurements'].items()}
    print(info['means'])
    (out/'views.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
