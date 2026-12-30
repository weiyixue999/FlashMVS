"""Independent view tests. The reference SfM is never supplied to a timed build."""
from .geometry import np,torch,NS
from .gaussian import render
from .inspect import mesh_view
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from flashsfm.evalpose_math import align
from flashsfm.evalpose import evaluate
import cv2
from scene import read_views,read_points

def compare_poses(r,ref):
    R=np.array([ref[name][1] for name in r.names])
    C=np.array([ref[name][2] for name in r.names])
    rot=r.R.cpu().numpy()
    centers=r.c.cpu().numpy()
    pose=evaluate(rot,centers,r.reg,R,-np.einsum('nij,nj->ni',R,C))
    return pose,align(centers,C)[:3]

def references(images,reference,names,transform,width):
    scale,A,b=transform
    def one(name):
        _,R,C,(w,h,p),_=reference[name]
        a=cv2.imread(str(images/name),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        target=(min(width,a.shape[1]),round(min(width,a.shape[1])*a.shape[0]/a.shape[1]))
        if a.shape[1]!=target[0]:
            a=cv2.resize(a,target,interpolation=cv2.INTER_AREA)
        fx,fy,cx,cy=p[:4]*[target[0]/w,target[1]/h,target[0]/w,target[1]/h]
        row=np.zeros(281,np.float32)
        row[:6]=[fx,fy,cx,cy,*target]
        row[9:18]=(R@A).ravel()
        row[18:21]=(C-b)@A/scale
        cam=dict(name=name,width=target[0],height=target[1],K=[[fx,0,cx],[0,fy,cy],[0,0,1]],
                  R=row[9:18].reshape(3,3).tolist(),C=row[18:21].tolist())
        return a[:,:,::-1],row,cam
    with ThreadPoolExecutor(12) as pool:
        gt,rows,views=zip(*pool.map(one,names))
    return NS(gt=np.stack(gt),cams=torch.as_tensor(np.stack(rows),device='cuda'),views=views,names=names)

def photometric(model,test,disk,return_render=False):
    n,h,w,_=test.gt.shape
    raw=render(model,test.cams,list(range(n)),w,h,disk)
    target=torch.as_tensor(test.gt,device='cuda').float()/255
    rgb=raw[:,:,:,:3]
    diff=rgb-target
    mse=diff.square().mean((1,2,3))
    psnr=-10*torch.log10(mse.clamp_min(1e-12))
    low=(raw[:,:,:,3]<.95).float().mean((1,2))
    alpha=raw[:,:,:,3].mean((1,2))
    rows=torch.stack([psnr,low,alpha],1).cpu().numpy()
    images=rgb.mul(255).round().byte().cpu().numpy() if return_render else None
    return rows,images

def subset(images,ref,clock_fn,fn,args,width=832):
    names=sorted(ref)
    fit=[n for j,n in enumerate(names) if j%8]
    held=names[::8]
    clock=clock_fn()
    s=fn(args,clock,fit)
    pose,tr=compare_poses(s.poses,ref)
    # Every third test camera remains untouched until qualification.
    dev=[n for j,n in enumerate(held) if j%3!=2]
    return s,pose,references(images,ref,dev,tr,width)
