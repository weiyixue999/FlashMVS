"""One surface-aligned bank trained with both disk and ellipsoid projections."""
from .geometry import I,F,U,NS,torch,zeros,empty,native


def seed(args,s,clock):
    pitch=s.distance*args.spacing
    radius=s.distance*args.seed_radius
    slots=1<<args.slot_bits
    ids=empty(slots,dtype=I)
    keys=empty(slots,dtype=I)
    count=zeros(2,dtype=I)
    cfg=(*s.center,radius,pitch)
    native('seed','seed_index',s.n,s.w,s.h,s.cams,s.depth,s.normals,s.confidence,*cfg,slots,
           zeros(slots,4,dtype=I),count,ids,keys,slots,args.seed_support)
    ng,lost=count.tolist()
    if not ng or lost or ng>slots:
        raise RuntimeError(f'Empty or overflowing surfel table ({ng} kept, {lost} collisions). Check --slot-bits')
    order=torch.argsort(keys[:ng])
    # Subsample a spatially ordered stream rather than taking its first
    # entries. Preserve approximate projected area after thinning.
    ratio=1.
    if args.max_splats and ng>args.max_splats:
        ratio=ng/args.max_splats
        order=order[((torch.arange(args.max_splats,device='cuda')+.5)*ratio).long().clamp_max_(ng-1)]
        ng=len(order)
    chosen=ids[order].contiguous()
    g=empty(ng+args.sky,16)
    native('seed','seed_build',s.n,s.w,s.h,s.w0,s.h0,s.rgb,s.cams,s.depth,s.normals,s.confidence,*cfg,
           ng,chosen,g,args.sigma*ratio**.5,args.alpha,args.thickness,args.blend)
    sky=0
    if args.sky:
        tail=zeros(1,dtype=I)
        native('seed','seed_sky',s.n,s.w,s.h,s.w0,s.h0,s.rgb,s.cams,s.depth,*s.center,
               s.distance*args.sky_radius,args.sky,g[ng:],tail)
        sky=int(tail[0])
        ng+=sky
    model=NS(g=g[:ng],sh=zeros(ng,9),pitch=pitch,ng=ng,sky=sky)
    clock.lap('gs_seeds')
    return model


def arguments(p):
    p.add_argument('--max-splats',type=int,default=0,help='Surface Gaussian budget, excluding the far field')
    p.add_argument('--sky',type=int,default=64000)
    p.add_argument('--sky-radius',type=float,default=7.0)
    p.add_argument('--spacing',type=float,default=.0025)
    p.add_argument('--seed-radius',type=float,default=.30)
    p.add_argument('--seed-support',type=int,default=2)
    p.add_argument('--slot-bits',type=int,default=23)
    p.add_argument('--sigma',type=float,default=.78)
    p.add_argument('--alpha',type=float,default=.65)
    p.add_argument('--thickness',type=float,default=.24)
    p.add_argument('--blend',type=float,default=.55)
    p.add_argument('--dssim',type=float,default=0.)
    p.add_argument('--occlusion',type=float,default=0.)
    p.add_argument('--min-grad',type=float,default=0.,help='Minimum compositing weight for gradient writes')
    p.add_argument('--subsample',type=int,default=1)
    p.add_argument('--fit-width',type=int,default=704)
    p.add_argument('--steps',type=int,default=240)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',nargs=5,type=float,default=[.36,.65,.38,.22,.13],metavar=('COLOR','OPACITY','SCALE','POS','SH'))
    p.add_argument('--blur',type=float,default=.3)
    p.add_argument('--disk-blur',type=float,default=.5)
    p.add_argument('--model',choices=('both','2d','3d'),default='both')
    p.add_argument('--bin-factor',type=float,default=7.0)

import ctypes as ct
import numpy as np

def _apply(model,cams,steps,lr,photos,bins,depth=None,tol=0.,min_grad=0.):
    ng=model.ng
    cap=max(2**20,int(ng*bins))
    wsize=cap*28+ng*96+8*1024**2
    buf=empty(wsize,dtype=U)
    stats=np.zeros(2,np.uint32)
    frame=None
    if lr is None:
        frame=empty(len(steps),int(steps[0,2]),int(steps[0,1]),4)
    h,w=photos.shape[-2:] if photos is not None else (0,0)
    native('splat','splat_fit',model.g,model.sh,ng,photos,w,h,cams,
           steps,len(steps),lr,cap,buf,ct.c_size_t(wsize),frame,stats,depth,float(tol),float(min_grad))
    return frame,stats.tolist()

def train(args,s,model,clock):
    n=args.steps
    if n<=0:
        return
    rng=np.random.default_rng(args.seed)
    views=np.concatenate([rng.permutation(s.n) for _ in range((n+s.n-1)//s.n)])[:n]
    step=np.zeros((n,9),np.int32)
    step[:,0]=views
    step[:,1]=min(s.w0,args.fit_width)
    step[:,2]=np.round(step[:,1]*s.h0/s.w0)
    step[:,3]=(np.arange(n)%2 if args.model=='both' else int(args.model=='2d'))
    step[:,4:6]=rng.integers(-450,451,size=(n,2))
    step[:,6]=np.where(step[:,3],args.disk_blur,args.blur)*10000
    if args.subsample==2:
        step[:,7]=1+rng.integers(0,2,size=n)
    if args.subsample==4:
        step[:,7]=3+rng.integers(0,4,size=n)
    step[:,8]=round(args.dssim*1000)
    pct=np.linspace(0,1,n)
    weight=np.minimum(1.,.12+1.45*(1.-pct))
    lr=np.ascontiguousarray(weight[:,None]*np.asarray(args.lr)[None,:],np.float32)
    _,model.work=_apply(model,s.cams,step,lr,s.rgb,args.bin_factor,s.depth if args.occlusion else None,
                        args.occlusion,args.min_grad)
    clock.lap("joint_fit")

def render(model,cams,ids,w,h,disk,blur=None,bins=12):
    steps=np.zeros((len(ids),9),np.int32)
    steps[:,0]=ids
    steps[:,1:4]=[w,h,int(disk)]
    steps[:,6]=round(10000*(blur if blur is not None else (.5 if disk else .30)))
    return _apply(model,cams,steps,None,None,bins)[0]
