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
from .reduce import reduce, clean_cuda
from .gltf import GLB


def jpeg(a):
    return simplejpeg.encode_jpeg(a,quality=95,colorspace='RGBA',colorsubsampling='444')


def prepare(x,tri,rgb,h,garden,size,repairs):
    start=perf_counter()
    attributes=rgb
    groups=charts.split(x,tri,garden)
    def part(item):
        name,mask,div=item
        if mask.sum()<4:raise ValueError(f'Missing surface in {name}')
        pos,f,ids=charts.remap(x,tri[mask],return_ids=True)
        if size==8192:res=max(512,size>>div)
        elif name=='Vase and flowers':res=max(768,size//2)
        elif name=='Garden':res=size
        elif name in ('Patio','Table'):res=max(1024,size*3//4)
        else:res=max(512,size>>div)
        c,p=charts.chart_part(pos,f,name,res,0,parallel=name in ('Garden','Scene'))
        c["attributes"]=baking.attributes(name,c)
        return p,c,attributes[ids],h[ids],lighting.priors(pos,name)
    def inserts(table):
        from .proxies import leg_ends
        _,c,rgb0,h0,_=table
        X,F=leg_ends(c['X'])
        c0,info=charts.chart_part(X,F,'Leg extensions (estimated)',512,0)
        c0['sample']=X.copy()
        c0['sample'][:,1]-=.22
        info.update(estimated=True,source='Fitted to four legs, colors sampled 22 cm below')
        from scipy.spatial import cKDTree
        _,ii=cKDTree(c['X']).query(c0['sample'])
        return info,c0,rgb0[ii],h0[ii],lighting.priors(X,info['name'])
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs={g[0]:pool.submit(part,g) for g in groups}
        if garden and repairs:
            jobs['inserts']=pool.submit(inserts,jobs['Table'].result())
        data=[j.result() for j in jobs.values()]
    layout_seconds=perf_counter()-start
    gains,report=lighting.fit(np.concatenate([v[3] for v in data]),np.concatenate([v[2] for v in data]),
                             np.concatenate([v[4][0] for v in data]),max_samples=22000)
    parts=[];start_id=0
    for p,c,col,_,(_,rough) in data:
        material=np.column_stack([gains[start_id:start_id+len(col)],rough])
        parts.append((p,c,col,material))
        start_id+=len(col)
    report.update(cpu_seconds=perf_counter()-start,chart=layout_seconds,
                  parts=[p for p,_,_,_ in parts],triangles=sum(p['faces'] for p,_,_,_ in parts))
    return sorted(parts,key=lambda p:-p[0]['size']),report


class Launch:
    def __init__(self,s,surface,a,delivery):
        start=perf_counter()
        garden=a.live=='garden'
        self.gpu=a.live_codec=='gpu'
        self.backdrop=a.backdrop
        self.viewer=a.viewer
        self.title=a.scene_name or ('Garden' if garden else 'Scene')
        self.frame=s.frame
        A,O,scale=basis(s.frame)
        pos=surface.xyz
        rot=pos.new_tensor(A.T)
        x=((pos-pos.new_tensor(O))@rot)*scale
        center=([0,.65,0] if garden else ((np.asarray(s.center)-O)@A.T*scale).tolist())
        radius=2.9 if garden else s.distance*scale
        y,t,steps,src=reduce(x,surface.tri,a.live_faces,center,radius,garden,samples=True)
        reduced=perf_counter()
        y,t,ids=clean_cuda(y,t)
        src=src[ids]
        clean=perf_counter()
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
                          clean=clean-reduced,sky_and_transfer=perf_counter()-clean)

    def texture(self,s,delivery):
        begin=perf_counter()
        parts,self.report=self.job.result()
        self.report.update(self.initial)
        self.report['cpu_wait']=perf_counter()-begin
        tasks=[]
        for p,c,col,mat in parts:
            t=perf_counter()
            a,b,r=baking.texels(s,self.frame,c,p['size'],col,mat,shortlist=True,device_output=self.gpu)
            p['project_seconds']=perf_counter()-t
            if self.gpu:
                u=baking.gpu_jpeg(a)
                v=baking.gpu_jpeg(b)
                mr=baking.gpu_rough(r)
                tasks.append((p,c,u,v,mr))
                p['encode_seconds']=perf_counter()-t-p['project_seconds']
            else:
                tasks.append((p,c,delivery.pool.submit(jpeg,a),delivery.pool.submit(jpeg,b),
                              delivery.pool.submit(baking.encode_mr,r)))
        def assemble(lit):
            asset=GLB('Relight' if lit else 'Capture')
            asset.info['asset']['extras']=self.frame
            # The table needs to precede any optional child inserts.
            for p,c,photo,base,mr in tasks:
                if lit:baking.add_part(asset,p,c,base if self.gpu else base.result(),mr if self.gpu else mr.result())
                else:baking.add_part(asset,p,c,photo if self.gpu else photo.result())
            return asset
        if self.viewer:
            from . import viewer
            relight=assemble(True)
            blocks=relight.blocks()
            delivery.jobs.append(delivery.pool.submit(relight.write,delivery.out/'relight.glb',blocks))
        else:
            delivery.jobs.append(delivery.pool.submit(lambda:assemble(True).write(delivery.out/'relight.glb')))
        delivery.jobs.append(delivery.pool.submit(lambda:assemble(False).write(delivery.out/'capture.glb')))
        if self.backdrop:
            from .backdrop import build
            self.report['backdrop']=build(s,self.frame,[c for _,c,_,_ in parts],delivery.out/'backdrop.glb')
        if self.viewer:
            delivery.jobs.append(delivery.pool.submit(viewer.write,self.viewer,delivery.out/'Relight.html',blocks,
                                 delivery.out/'backdrop.glb',viewer.cameras(s),s.n,self.report,self.title))
