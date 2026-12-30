"""Offline asset preparation. The Garden split is opt-in, in an aligned Y-up frame."""
import time
import json
import numpy as np
from .frame import basis


def normalized(v):
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)

def normals(x,f):
    q=np.cross(x[f[:,1]]-x[f[:,0]],x[f[:,2]]-x[f[:,0]])
    n=np.zeros_like(x)
    for k in range(3):
        for j in range(3):
            n[:,j]+=np.bincount(f[:,k],q[:,j],minlength=len(x))
    norm=normalized(n)
    bad=np.linalg.norm(norm,axis=1)<.9
    norm[bad]=[0,1,0]
    return norm

def island_filter(x,f,minimum):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a,b,c=f.T
    edges=coo_matrix((np.ones(len(a)*2,np.uint8),(np.r_[a,b],np.r_[b,c])),(len(x),len(x)))
    _,label=connected_components(edges,directed=False)
    group=label[a]
    return f[np.bincount(group)[group]>=minimum]

def remap(x,f,return_ids=False):
    ids,inv=np.unique(f,return_inverse=True)
    result=np.ascontiguousarray(x[ids],np.float32),np.ascontiguousarray(inv.reshape(-1,3),np.int32)
    return (*result,ids) if return_ids else result

def clean(x,f,minimum=1,return_ids=False):
    ab=x[f[:,1]]-x[f[:,0]]
    ac=x[f[:,2]]-x[f[:,0]]
    area=np.linalg.norm(np.cross(ab,ac),axis=1)
    keep=(area>1.e-10)&np.isfinite(area)
    f=f[keep]
    # A collapsed edge can emit two identical triangles or a loose island.
    t=np.sort(f.astype(np.uint64),axis=1)
    n=np.uint64(len(x))
    key=(t[:,0]*n+t[:,1])*n+t[:,2]
    f=f[np.unique(key,return_index=True)[1]]
    if minimum>1:f=island_filter(x,f,minimum)
    return remap(x,f,return_ids)

def ball_fit(x):
    h=x[:,1]
    r=np.hypot(x[:,0],x[:,2])
    pts=x[(h>.13)&(h<.205)&(r<.39)].astype(float)
    for _ in range(4):
        if len(pts)<12:raise ValueError('Garden split did not find the ball')
        A=np.column_stack([2*pts,np.ones(len(pts))])
        params=np.linalg.lstsq(A,(pts*pts).sum(1),rcond=None)[0]
        center=params[:3]
        radius=np.sqrt(max(0,params[3]+center@center))
        pts=pts[np.abs(np.linalg.norm(pts-center,axis=1)-radius)<.014]
    if not .068<radius<.115:raise ValueError('Garden split did not find a reliable ball')
    return center,radius


def split(x,f,garden):
    # Garden-only art direction in the calibrated frame. The reconstruction
    # itself is independent of these labels and the table-height assumption.
    if not garden:return [('Scene',np.ones(len(f),bool),0)]
    p=(x[f[:,0]]+x[f[:,1]]+x[f[:,2]])/3
    h=p[:,1]
    r=np.hypot(p[:,0],p[:,2])
    keep=(r<11.5)&(h<5)&(h>-.25)
    # Remove unsupported fragments hanging under the center of the table.
    keep&=~((r<.435)&(h>.216)&(h<.701))
    c,d=ball_fit(x)
    ball=(np.linalg.norm(p-c,axis=1)<d+.008)&(h>.009)
    still=(r<.915)&(h>.024)&(h<1.7)&keep&~ball
    vase=(r<.41)&(h>.762)&still
    table=still&~vase
    patio=(r<2.2)&~(still|ball)&keep
    surround=keep&~(still|ball|patio)
    return [('Vase and flowers',vase,2),('Table',table,1),('Ball',ball,3),
            ('Patio',patio,1),('Garden',surround,0)]


def chart_part(x,f,name,res,level):
    from .unwrap import unwrap
    n=normals(x,f)
    weights=None
    if name=='Garden':
        center=x[f].mean(1)
        weights=np.float32(1/(1+((center*center).sum(1)/48.)))
    pad=4 if res>=3072 else (3 if res>=1024 else 2)
    order,t,uv,shape,count=unwrap(x,f,res,padding=pad,weights=weights)
    return dict(X=x,N=n,T=t,order=order,uv=uv),dict(
        name=name,faces=len(f),vertices=len(x),uv_vertices=len(order),size=res,charts=count,extent=shape)


def prepare(x,f,frame,out,level,resolution,garden=True,repairs=True):
    start=time.perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    items=split(x,f,garden)
    report=dict(level=level,origin=frame,reduced_faces=len(f),selected=int(sum(m.sum() for _,m,_ in items)),parts=[])
    for j,(name,mask,div) in enumerate(items):
        t=time.perf_counter()
        if mask.sum()<10:raise ValueError(f"No suitable geometry for {name}")
        X,F=remap(x,f[mask])
        if name=='Table':table=X
        size=max(512,resolution>>div)
        if name=='Vase and flowers':size=max(1024,size)
        arrays,info=chart_part(X,F,name,size,level)
        info.update(file=f'part{j}.npz',seconds=round(time.perf_counter()-t,3))
        print(name,len(F),'faces',size,'px',info['seconds'],'s',flush=True)
        np.savez(out/info['file'],**arrays)
        report['parts'].append(info)
    if garden and repairs:
        from .proxies import leg_ends
        X,F=leg_ends(table)
        arrays,info=chart_part(X,F,'Leg extensions (estimated)',512,level)
        arrays['sample']=X.copy()
        arrays['sample'][:,1]-=.22
        info.update(file='leg_inserts.npz',estimated=True,source='Fitted to the four legs, texture sampled 22 cm below')
        np.savez(out/info['file'],**arrays)
        report['parts'].append(info)
    report['elapsed']=time.perf_counter()-start
    (out/'charts.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
