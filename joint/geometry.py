"""Decode once. Pass FlashSfM's GPU reconstruction directly to FlashMVS."""
import ctypes as C
import os
import time
from pathlib import Path
import numpy as np
import torch
from types import SimpleNamespace as NS
from concurrent.futures import ThreadPoolExecutor
from flashsfm import frontend, pipeline, io, backend
from .photos import Photos
from functools import partial

ROOT = Path(__file__).resolve().parent.parent
DEVICE = 'cuda'
F = torch.float32
U = torch.uint8
I = torch.int32
_native = {}
_decoders = {}
_vote = frontend.vote

def empty(*shape, dtype=F):
    return torch.empty(*shape, device=DEVICE, dtype=dtype)

def zeros(*shape, dtype=F):
    return torch.zeros(*shape, device=DEVICE, dtype=dtype)

def pointer(x):
    if torch.is_tensor(x):
        if not x.is_cuda or not x.is_contiguous():
            raise ValueError("expected contiguous CUDA tensor")
        return C.c_void_p(x.data_ptr())
    if isinstance(x, np.ndarray):
        if not x.flags.c_contiguous:
            raise ValueError("expected contiguous host tensor")
        return C.c_void_p(x.ctypes.data)
    if isinstance(x,float):
        return C.c_float(x)
    return x

def native(lib,name,*args):
    if lib not in _native:
        _native[lib] = C.CDLL(str(ROOT/('lib'+lib+'.so')))
    fn=getattr(_native[lib],name)
    fn.restype=C.c_int
    err=C.create_string_buffer(1024)
    status=fn(*(pointer(x) for x in args),err)
    if status<0:
        raise RuntimeError(f'{lib}.{name}: {err.value.decode()}')
    return status

class Clock:
    def __init__(self):
        self.secs={}
        self.start=self.last=time.perf_counter()
    def lap(self,stage):
        torch.cuda.synchronize()
        now=time.perf_counter()
        self.secs[stage]=now-self.last
        self.last=now
        return now-self.start

def register(args,clock,names=None):
    # Upstream calls module-level helpers. Scope changes to a single invocation.
    if args.threads not in _decoders:
        _decoders[args.threads]=ThreadPoolExecutor(args.threads)
    old=(frontend.vote,backend.rotation_averaging,backend.lud_positions,backend.scaled_positions,
         pipeline.estimate_focal)
    try:
        opts={}
        if args.sfm in ('quick','swift','broad'):
            frontend.vote=lambda d,c:_vote(d,c,k=256,tile=16)
            opts.update(K=4096,KM=1536,KW=3072,nbr=16,always=9,minv=4)
        if args.sfm=='broad':
            opts.update(K=8192,KM=4096,KW=8192,nbr=20,peak=.002)
        if args.sfm in ('swift','broad'):
            backend.rotation_averaging=partial(old[1],l1=4,gm=10)
            backend.lud_positions=partial(old[2],iters=8)
            backend.scaled_positions=partial(old[3],iters=6)
            pipeline.estimate_focal=partial(old[4],n=(64,96))
            opts.update(it0=6,itf=6,loose=0)
        elif args.sfm=='fine':
            opts.update(KM=4096,KW=8192)
        elif args.sfm=='thorough':
            opts.update(K=16384,KM=6144,KW=8192,nbr=32,always=16,peak=.0018)
        images=Photos(args.images,names,_decoders[args.threads],args.fast_decode,native)
        if len(images.names)<4:
            raise ValueError("Need at least four undistorted, equal-size images")
        if 0<args.feature_width<images.W:
            # A smaller SIFT pyramid can match wide baselines more reliably.
            # Keep the one decoded RGB tensor at full resolution for stereo.
            width=args.feature_width
            height=round(width*images.H/images.W)
            def gray(a,b):
                batch=images.gray(a,b).float()[:,None]
                return torch.nn.functional.interpolate(batch,size=(height,width),mode='area')[:,0].round_().byte().contiguous()
            features=NS(names=images.names,W=width,H=height,gray=gray,
                        size=np.tile(np.int32([width,height]),(len(images.names),1)))
        else:features=images
        r=pipeline.run(features,**opts)
        clock.lap("photos_to_poses")
    finally:
        (frontend.vote,backend.rotation_averaging,backend.lud_positions,backend.scaled_positions,
         pipeline.estimate_focal)=old
    if not r.reg.all():
        failed=[name for name,ok in zip(r.names,r.reg) if not ok]
        raise RuntimeError(f"Only {int(r.reg.sum())}/{len(r.reg)} registered. Failed: {failed[:8]}. Try --sfm broad or thorough.")
    return r,images.rgb

def cameras(r,w,h,src,checks):
    """Select neighbors by covisibility and transverse baseline. Camera convention is z-forward."""
    n=len(r.names)
    t=r.tracks
    view=t.img.long()
    tid=t.tid()
    R=r.R.contiguous()
    c=r.c.contiguous()
    xf=w/r.size[0,0]
    yf=h/r.size[0,1]
    scale=R.new_tensor([xf,yf])
    focal=r.fxy[r.ci.long()]*scale
    pp=r.pp*scale
    visibility=zeros(n,len(r.X),dtype=torch.float16)
    visibility[view,tid]=1
    common=(visibility@visibility.T).float()
    depth=((r.X[tid]-c[view])*R[view,2,:]).sum(-1).clamp_min_(1e-6)
    order=torch.argsort(view.to(F)*64+torch.log(depth).clamp_(-26,26))
    dep=depth[order]
    num=torch.bincount(view,minlength=n)
    start=num.cumsum(0)-num
    med=dep[start+num//2]
    edge=num//200
    z0=dep[start+edge]
    z1=dep[start+num-1-edge]
    delta=c[:,None,:]-c[None,:,:]
    base=torch.linalg.vector_norm(delta @ R[:,:2].mT,dim=-1)
    ratio=base/med[:,None]
    rank=common*(ratio*10).clamp_max_(1)*torch.exp(-(ratio/.42).square())
    rank[ratio<1e-5]=0
    count=min(n-1,checks)
    weight,ids=rank.topk(count,dim=1)
    ids=ids.contiguous()
    fx,fy=focal.unbind(1)
    dx=base.gather(1,ids[:,:src]).median(1).values
    K=zeros(n,3,3)
    K[:,0,0]=fx; K[:,1,1]=fy; K[:,:2,2]=pp; K[:,2,2]=1
    inv=zeros(n,3,3)
    inv[:,0,0]=1/fx; inv[:,1,1]=1/fy; inv[:,:2,2]=-pp/focal; inv[:,2,2]=1
    M=K@R
    P=M[ids]
    rel=P @ (R.mT @ inv)[:,None]
    b=(P @ (c[:,None,:]-c[ids]).unsqueeze(-1)).squeeze(-1)
    cams=zeros(n,281)
    cams[:,:2]=focal
    cams[:,2:4]=pp
    cams[:,4]=w; cams[:,5]=h
    cams[:,6]=.65/z1; cams[:,7]=1.4/z0
    cams[:,8]=1/(fx*dx)
    cams[:,9:18]=R.reshape(n,-1)
    cams[:,18:21]=c
    pairs=cams[:,21:].view(n,20,13)
    pairs[:,:,12]=-1
    pairs[:,:count,:9]=rel.flatten(2)
    pairs[:,:count,9:12]=b
    pairs[:,:count,12]=torch.where(weight>0,ids,-1)
    if (weight[:,1]<=0).any():
        raise RuntimeError("Insufficient covisibility")
    # Scales anchored to the observed surfaces, not to a fixed world coordinate.
    # Center the high-resolution region near the intersection of the viewing rays.
    look=R[:,2,:]
    Q=torch.eye(3,device=DEVICE)[None]-look[:,:,None]*look[:,None,:]
    A=Q.sum(0)
    center0=c.median(0).values
    rhs=(Q @ (c-center0).unsqueeze(2)).sum(0)[:,0]
    focus=center0+torch.linalg.solve(A+0.01*n*torch.eye(3,device=DEVICE),rhs)
    focus=torch.where(torch.linalg.norm(focus-center0)<1.25*med.median(),focus,r.X.median(0).values)
    scale_info=torch.cat((focus,med.median()[None],(med/fx).median()[None])).cpu().tolist()
    return cams,tid.int(),scale_info

def reconstruct(args,clock,names=None):
    r,rgb=register(args,clock,names)
    n,_,h0,w0=rgb.shape
    w=4*round(min(w0,args.width)/4)
    h=4*round(h0*w/(w0*4))
    if min(h,w)<48 or n>2048 or n*h*w>=1<<30:
        raise ValueError("Unsupported image count or output dimensions")
    cams,tid,scale=cameras(r,w,h,args.sources,args.checks)
    clock.lap('view_graph')
    D=empty(n,h,w)
    N=empty(n,3,h,w)
    support=empty(n,h,w,dtype=U)
    cost=np.empty(5,np.float32)
    native("joint","shared_mvs",n,w,h,w0,h0,rgb,cams,r.X,r.tracks.img,tid,len(tid),
           args.sources,args.extra,args.min_support,args.recover,args.ncc,args.relative,args.reproj,
           D,N,support,empty(n,h,w,4),empty(n,h,w,4),cost)
    clock.lap('mvs')
    return NS(poses=r,n=n,rgb=rgb,cams=cams,w=w,h=h,w0=w0,h0=h0,center=scale[:3],distance=scale[3],
              pitch=scale[4],depth=D,normals=N,confidence=support,stereo_times=cost.tolist())

def metadata(s):
    cameras=s.cams[:,:21].cpu().numpy()
    return [dict(name=name,width=s.w,height=s.h,K=[[float(k[0]),0,float(k[2])],[0,float(k[1]),float(k[3])],[0,0,1]],
                 C=k[18:].tolist(),R=k[9:18].reshape(3,3).tolist()) for name,k in zip(s.poses.names,cameras)]
