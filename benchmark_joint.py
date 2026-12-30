#!/usr/bin/env python3
"""Hold complete photos out of SfM, MVS, texturing and Gaussian fitting.

Read the actual binary exports back with independent renderers. Camera centers
from registered training photos fix the similarity transform to the reference.
This measures novel views, not the delivery latency of a full-scene build.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import cv2
import numpy as np
import torch
from rebuild import config,build
from scene import read_views,read_points
from joint.quality import compare_poses,references
from joint.readback import load_gaussians,gsplat_view,load_mesh
from joint.inspect import mesh_view,load_capture,capture_view


def ssim(pred,target):
    # RGB, 11x11 Gaussian window, sigma 1.5, valid interior only.
    def blur(x):return cv2.GaussianBlur(x,(11,11),1.5)[5:-5,5:-5]
    a=blur(pred);b=blur(target)
    v=np.maximum(0.,blur(pred*pred)-a*a)
    w=np.maximum(0.,blur(target*target)-b*b)
    cov=blur(pred*target)-a*b
    return float(np.mean((2*a*b+.0001)*(2*cov+.0009)/((a*a+b*b+.0001)*(v+w+.0009))))


def compare(rgb,expected,mask=None):
    x=np.float32(rgb)
    if rgb.dtype==np.uint8:x=x/255.
    y=np.float32(expected)/255.
    d=(x-y)**2
    def score(a):return float(-10.*np.log10(max(1.e-12,float(np.mean(a)))))
    result=dict(psnr=score(d),ssim=ssim(x,y),near_black=float((x.max(2)<4/255.).mean()))
    if mask is not None:
        if not mask.any():raise ValueError('No visible mesh in a held-out view')
        result.update(coverage=float(mask.mean()),psnr_covered=score(d[mask]))
    return result


def samples(reference,ids,x,views,scale):
    targets=[]
    for cam in views:
        _,R,C,(w,h,intr),idx=reference[cam['name']]
        if len(intr)>4 and np.any(np.abs(intr[4:])>1.e-9):
            raise ValueError('Use undistorted reference images and intrinsics')
        j=np.searchsorted(ids,idx)
        if not (np.all(j<len(ids)) and np.array_equal(ids[j],idx)):
            raise ValueError('Reference contains missing tracks')
        p=(x[j]-C)@R.T
        xyz=p@np.array(cam['K']).T
        uv=xyz[:,:2]/xyz[:,2:]
        valid=(uv[:,0]>=0)&(uv[:,0]<cam['width'])&(uv[:,1]>=0)&(uv[:,1]<cam['height'])&(p[:,2]>0)
        targets.append((uv[valid].astype(int),p[valid,2]/scale))
    return targets


def geometry(depth,target):
    uv,z=target
    d=depth[uv[:,1],uv[:,0]]
    valid=d>0
    if not valid.any():raise ValueError('Missing all reference points')
    rel=np.abs(d/z-1)
    return dict(ref_count=len(z),ref_coverage=float(valid.mean()),within_2pct=float((rel<=.02).mean()),
                median_relative=float(np.median(rel[valid])),p90_relative=float(np.quantile(rel[valid],.90)))


def average(rows):
    return {key:float(np.mean([r[key] for r in rows])) for key in rows[0]}


def main():
    parser=argparse.ArgumentParser(description=__doc__,add_help=False)
    parser.add_argument('--reference',required=True,type=Path)
    parser.add_argument('--eval-width',type=int,default=832)
    parser.add_argument('--split',choices=['dev','final','all'],default='dev')
    a,rest=parser.parse_known_args()
    cfg=config(rest)
    if cfg.runs!=1 or cfg.fresh_runs or cfg.no_export or cfg.mesh_format!='both' or cfg.save_state:
        raise ValueError('Use --runs 1, --mesh-format both, export enabled, no --save-state')
    cv2.setNumThreads(1)
    ref={v[0]:v for v in read_views(a.reference)}
    names=sorted(ref)
    train=[n for j,n in enumerate(names) if j%8]
    held=names[::8]
    dev=[n for i,n in enumerate(held) if i%3!=2]
    final=held[2::3]
    selected={'dev':dev,'final':final,'all':held}[a.split]
    if len(train)<4 or not selected:raise ValueError('Not enough images for this split')
    cfg.out.mkdir(parents=True,exist_ok=False)
    _,s,surface,m=build(cfg,names=train,deliver=True)
    if sorted(s.poses.names)!=train:raise ValueError('Check the training split')
    pose,tr=compare_poses(s.poses,ref)
    if cfg.assets:
        from joint.assets import deliver
        deliver(s,surface.xyz,surface.tri,surface.color,s.frame,cfg.out/'assets',cfg.assets=='garden',1,cfg.repairs,cfg.backdrop)
    del m,surface,s
    print('poses',pose,flush=True)
    test=references(cfg.images,ref,selected,tr,a.eval_width)
    _,h,w,_=test.gt.shape
    target=samples(ref,*read_points(a.reference),test.views,tr[0])
    info=dict(train_count=len(train),omitted=len(held),seed=cfg.seed,profile=cfg.profile,
              split=a.split,width=w,height=h,pose=pose,views=selected,per_view={},means={},
              train_names=train,options={k:v for k,v in vars(cfg).items() if not isinstance(v,Path)})
    def save(name,rows):
        info['per_view'][name]=rows
        info['means'][name]=average(rows)
        print(name,{k:round(v,5) for k,v in info['means'][name].items()},flush=True)
    def surface_score(name,render):
        def worker(k):
            rgb,d,_=render(test.views[k])
            return {**compare(rgb,test.gt[k],d>0),**geometry(d,target[k])}
        with ThreadPoolExecutor(min(10,len(selected))) as pool:
            save(name,list(pool.map(worker,range(len(selected)))))
    mesh=load_mesh(cfg.out/'mesh.ply')
    surface_score('vertex_rgb',lambda camera:mesh_view(*mesh,camera,w,h))
    del mesh
    frame=json.loads((cfg.out/'transform.json').read_text())
    for name,file in [('live_glb','capture.glb'),('asset_glb','assets/Garden.glb'),('scene_glb','assets/Scene.glb')]:
        if (cfg.out/file).exists():
            glb=load_capture(cfg.out/file,frame)
            surface_score(name,lambda camera:capture_view(glb,camera,w,h))
            bg=(cfg.out/'backdrop.glb' if name=='live_glb' else cfg.out/'assets/Backdrop.glb')
            if bg.exists():
                layer=load_capture(bg,frame)
                def composite(camera):
                    color,d,n=capture_view(glb,camera,w,h)
                    background,far,_=capture_view(layer,camera,w,h)
                    missing=(d<=0)&(far>0)
                    color[missing]=background[missing]
                    return compare(color,test.gt[index[camera['name']]],mask=(d>0)|missing)
                index={c['name']:j for j,c in enumerate(test.views)}
                with ThreadPoolExecutor(min(10,len(selected))) as pool:
                    save(name+'_with_backdrop',list(pool.map(composite,test.views)))
            del glb
    for disk in [True,False]:
        key='2dgs' if disk else '3dgs'
        gs=load_gaussians(cfg.out/(key+'.ply'),disk)
        rows=[]
        for k,view in enumerate(test.views):
            rgb,alpha=gsplat_view(gs,view,w,h)
            if not np.isfinite(rgb).all() or not np.isfinite(alpha).all():raise ValueError('Nonfinite rasterization')
            rows.append({**compare(rgb,test.gt[k]),'alpha':float(alpha.mean()),'low_alpha':float((alpha<.95).mean())})
        save(key,rows)
        del gs
    (cfg.out/'evaluation.json').write_text(json.dumps(info,indent=2,allow_nan=False,default=float)+'\n')


if __name__=='__main__':main()
