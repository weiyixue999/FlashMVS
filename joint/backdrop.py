"""Optional scenery behind the measured mesh.

The cylinder approximates the colors of residual camera rays without making
a depth claim. It is a separate display layer and casts no shadow in Blender.
"""
from time import perf_counter
import torch
from torch.nn import functional as F
import numpy as np
from .geometry import native,zeros,I
from .gltf import GLB
from .frame import basis


def cylinder(radius,low,high,segments=384):
    u=np.linspace(0,1,segments+1)
    theta=(u-.5)*(2*np.pi)
    ring=np.stack([np.sin(theta),np.zeros_like(theta),np.cos(theta)],1)
    n=-np.float32(np.vstack([ring,ring]))
    x=-radius*n
    d=segments+1
    x[:d,1]=high;x[d:,1]=low
    uv=np.float32(np.column_stack([np.r_[u,u],np.repeat([0.,1.],d)]))
    i=np.arange(segments,dtype=np.uint32)
    t=np.vstack([np.stack([i,i+1,i+d],1),np.stack([i+d,i+1,i+1+d],1)])
    return x,n,uv,t


def floor_grid(radius,low,steps=64):
    # Subdivide to keep small triangles for renderers without near clipping.
    a=np.linspace(0,1,steps+1,dtype=np.float32)
    uv=np.stack(np.meshgrid(a,a),-1).reshape(-1,2)
    n=np.zeros((len(uv),3),np.float32)
    n[:,1]=1.
    x=n*low
    x[:,0]=(uv[:,0]*2-1)*radius
    x[:,2]=(1-uv[:,1]*2)*radius
    d=steps+1
    i=np.arange(d*d,dtype=np.uint32).reshape(d,d)[:-1,:-1].ravel()
    t=np.vstack([np.stack([i,i+1,i+d],1),np.stack([i+d,i+1,i+d+1],1)])
    return x,n,uv,t


def push_pull(sums,wrap=True):
    # Regularize isolated rays toward their local average. Missing directions
    # inherit the nearest supported mip level. Only the azimuth wraps.
    a=sums.permute(2,0,1)[None]
    pyramid=[a]
    while a.shape[-2]>1:
        a=F.avg_pool2d(a,2)*4
        pyramid.append(a)
    if not (a[:,3].sum()>0):raise ValueError('No background samples inside the panorama')
    c=a[:,:3].sum(-1,keepdim=True)/a[:,3:].sum()
    for q in reversed(pyramid):
        w=q[:,3:]
        if c.shape[-1]>1:
            up=F.interpolate(F.pad(c,(1,1,0,0),mode='circular' if wrap else 'replicate'),scale_factor=2,mode='bilinear',align_corners=False)
            c=up[:,:,:,2:-2]
        c=(q[:,:3]+c*1.35)/(w+1.35)
    return (c[0].permute(1,2,0).clamp(0,1)*255+.5).byte().cpu().numpy()


def build(s,frame,charts,out,width=512,tw=2048,radius=12.25,low=-.30,high=11.):
    import cv2
    start=perf_counter()
    w=width;h=round(w*s.h/s.w)
    th=tw//4
    if tw<128 or tw&(tw-1) or w*h*s.n>=2**31:raise ValueError('Invalid backdrop size')
    x=[];tri=[];offset=0
    for c in charts:
        x.append(c['X'])
        tri.append(c['order'][c['T']]+offset)
        offset+=len(x[-1])
    # Work directly in the same Y-up frame as the UV asset.
    def device(a):return torch.from_numpy(np.ascontiguousarray(a)).cuda()
    x=device(np.concatenate(x).astype(np.float32,copy=False))
    tri=device(np.concatenate(tri).astype(np.int32,copy=False))
    A,O,scale=basis(frame)
    A=device(A);O=device(O)
    cams=s.cams.clone()
    cams[:,:4]*=cams.new_tensor([w/s.w,h/s.h]*2)
    cams[:,9:18]=(s.cams[:,9:18].reshape(-1,3,3)@A.T).reshape(-1,9)
    cams[:,18:21]=((s.cams[:,18:21]-O)@A.T)*scale
    if 'assumed_table_height_m' not in frame:
        # Put the display proxy strictly outside every reconstructed vertex
        # and every camera. Distances here are arbitrary scene units.
        bounds=torch.cat([x,cams[:,18:21]])
        radius=max(2.,float(bounds[:,[0,2]].norm(dim=1).max())*1.03)
        low=min(float(bounds[:,1].amin())-.04,-.1)
        high=max(float(bounds[:,1].amax())+.04,radius*1.7)
    acc=zeros(th,tw,4)
    ground=zeros(th,th,4)
    native('bake','missed_rays',s.n,w,h,cams,s.w0,s.h0,s.rgb,len(tri),tri,x,zeros((w*h*s.n+31)//32,dtype=I),
           float(radius),float(low),float(high),tw,th,acc,ground)
    asset=GLB('Optional photographic background')
    asset.info['asset']['extras']=frame
    reports=[]
    for name,values,mesh,wrap in [
        ('Backdrop (estimated)',acc,cylinder(radius,low,high),True),
        ('Backdrop base (estimated)',ground,floor_grid(radius,low),False)]:
        weights=values[:,:,3]
        info=dict(estimated=True,source='Photo rays missing the surface, projected on a display proxy',
                  radius=radius,height_range=[low,high],units=frame.get("unit","m"),samples=int(weights.sum()),pixels=weights.numel(),
                  observed_fraction=float((weights>0).float().mean()),input_resolution=[w,h])
        if not info['samples']:continue
        rgb=push_pull(values,wrap)
        ok,b=cv2.imencode('.jpg',rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])
        if not ok:raise RuntimeError('Background texture encoding failed')
        mat=asset.material(name,b.tobytes())
        asset.info['materials'][mat]['doubleSided']=False
        x,n,uv,t=mesh
        asset.add(name,x,n,t,mat,uv=uv)
        asset.info['nodes'][-1]['extras']=info
        reports.append(dict(**info,triangles=len(t)))
    if not reports:raise ValueError('No rays available for the optional background')
    asset.write(out)
    return dict(surfaces=reports,seconds=perf_counter()-start)
