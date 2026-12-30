"""Generate two self-contained UV assets inside the joint delivery clock.

The CPU computes chart layouts while CUDA fits the Gaussians. Texture projection
runs after the fit, overlapping the large binary PLY file writes. No cached
camera solutions, geometry, images or layouts are carried between invocations.
"""
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import simplejpeg
from . import charts, lighting, baking
from .geometry import native, empty, I
from .frame import basis
from .reduce import reduce
from .gltf import GLB


def jpeg(a):
    return simplejpeg.encode_jpeg(a,quality=95,colorspace='RGBA',colorsubsampling='444')


def prepare(x,tri,rgb,h,garden,size,repairs):
    start=perf_counter()
    x,tri,valid=charts.clean(x,tri,4,return_ids=True)
    attributes=rgb[valid]
    h=h[valid]
    clean_seconds=perf_counter()-start
    groups=charts.split(x,tri,garden)
    def part(item):
        name,mask,div=item
        if mask.sum()<4:raise ValueError(f'Missing surface in {name}')
        pos,f,ids=charts.remap(x,tri[mask],return_ids=True)
        if name=='Vase and flowers':res=max(768,size//2)
        elif name=='Garden':res=size
        elif name in ('Patio','Table'):res=max(1024,size*3//4)
        else:res=max(512,size>>div)
        c,p=charts.chart_part(pos,f,name,res,0)
        return p,c,attributes[ids],h[ids],lighting.priors(pos,name)
    with ThreadPoolExecutor(max_workers=5) as pool:
        data=list(pool.map(part,groups))
    layout_seconds=perf_counter()-start-clean_seconds
    if garden and repairs:
        from .proxies import leg_ends
        p,c,rgb0,h0,_=next(v for v in data if v[0]['name']=='Table')
        X,F=leg_ends(c['X'])
        c0,info=charts.chart_part(X,F,'Leg extensions (estimated)',512,0)
        c0['sample']=X.copy()
        c0['sample'][:,1]-=.22
        info.update(estimated=True,source='Fitted to four legs, colors sampled 22 cm below')
        from scipy.spatial import cKDTree
        _,ii=cKDTree(c['X']).query(c0['sample'])
        data.append((info,c0,rgb0[ii],h0[ii],lighting.priors(X,info['name'])))
    gains,report=lighting.fit(np.concatenate([v[3] for v in data]),np.concatenate([v[2] for v in data]),
                             np.concatenate([v[4][0] for v in data]))
    parts=[];start_id=0
    for p,c,col,_,(_,rough) in data:
        material=np.column_stack([gains[start_id:start_id+len(col)],rough])
        parts.append((p,c,col,material))
        start_id+=len(col)
    report.update(cpu_seconds=perf_counter()-start,clean=clean_seconds,chart=layout_seconds,
                  parts=[p for p,_,_,_ in parts],triangles=sum(p['faces'] for p,_,_,_ in parts))
    return sorted(parts,key=lambda p:-p[0]['size']),report


class Launch:
    def __init__(self,s,surface,a,delivery):
        start=perf_counter()
        garden=a.live=='garden'
        self.frame=s.frame
        A,O,scale=basis(s.frame)
        pos=surface.xyz
        rot=pos.new_tensor(A.T)
        x=((pos-pos.new_tensor(O))@rot)*scale
        center=([0,.65,0] if garden else ((np.asarray(s.center)-O)@A.T*scale).tolist())
        radius=2.9 if garden else s.distance*scale
        y,t,steps,src=reduce(x,surface.tri,a.live_faces,center,radius,garden,samples=True)
        reduced=perf_counter()
        h=empty(len(y),4)
        samples=48
        w=1536
        n=surface.normal[src]@rot
        extent=13.3 if garden else max(radius*2.,float((y-y.new_tensor(center)).norm(dim=1).max())*1.01)
        native('sky','sky_transfer',y,n,t,len(y),len(t),y.new_tensor(lighting.directions(samples)),samples,w,
               *map(float,center),float(extent),empty(w,w,dtype=I),h)
        self.job=delivery.pool.submit(prepare,y.cpu().numpy(),t.cpu().numpy(),surface.color[src].cpu().numpy(),
                                      h.cpu().numpy(),garden,a.live_res,a.repairs)
        self.initial=dict(reduction=reduced-start,passes=steps,sky_directions=samples,
                          sky_and_transfer=perf_counter()-reduced)

    def texture(self,s,delivery):
        begin=perf_counter()
        parts,self.report=self.job.result()
        self.report.update(self.initial)
        self.report['cpu_wait']=perf_counter()-begin
        tasks=[]
        for p,c,col,mat in parts:
            t=perf_counter()
            a,b,r=baking.texels(s,self.frame,c,p['size'],col,mat,shortlist=True)
            p['project_seconds']=perf_counter()-t
            tasks.append((p,c,delivery.pool.submit(jpeg,a),delivery.pool.submit(jpeg,b),
                          delivery.pool.submit(baking.encode_mr,r)))
        def save(lit,path):
            asset=GLB('Relight' if lit else 'Capture')
            asset.info['asset']['extras']=self.frame
            # The table needs to precede any optional child inserts.
            for p,c,photo,base,mr in tasks:
                if lit:baking.add_part(asset,p,c,base.result(),mr.result())
                else:baking.add_part(asset,p,c,photo.result())
            asset.write(path)
        delivery.jobs.append(delivery.pool.submit(save,False,delivery.out/'capture.glb'))
        delivery.jobs.append(delivery.pool.submit(save,True,delivery.out/'relight.glb'))
