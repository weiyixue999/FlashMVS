"""Approximate diffuse recovery. Input is a single static lighting condition.

The directional shadow maps come from the recovered geometry. A low-order
lighting model is fitted to log luminance differences within weakly grouped
material samples. Roughness uses deliberately exposed priors. No measured BRDF,
white balance or environment is assumed to be available.
"""
import time
import numpy as np
from scipy.sparse import coo_matrix
from .charts import normalized
from .geometry import torch, native, empty, I
from .gltf import linear


def directions(count):
    i=np.arange(count,dtype=float)+.5
    y=1.-2*i/count
    phi=np.pi*(3-np.sqrt(5))*i
    r=np.sqrt(1.-y*y)
    d=np.column_stack([r*np.sin(phi),y,r*np.cos(phi)])
    u=normalized(np.cross(d,[0.,1.,0.]))
    return np.ascontiguousarray(np.stack([d,u,np.cross(d,u)],axis=1),np.float32)


def transfer(x,n,t,ns=128,res=3584):
    def gpu(a):return torch.from_numpy(np.ascontiguousarray(a)).cuda()
    x=np.float32(x)
    center=(x.min(0)+x.max(0))*.5
    extent=np.linalg.norm(x-center,axis=1).max()*1.003
    h=empty(len(x),4)
    native('sky','sky_transfer',gpu(x),gpu(np.float32(n)),gpu(np.int32(t)),len(x),len(t),
           gpu(directions(ns)),ns,res,*map(float,center),float(extent),empty(res,res,dtype=I),h)
    return h.cpu().numpy()


def adjacency(n,t):
    a,b,c=t.T
    i,j=np.r_[a,b,c],np.r_[b,c,a]
    w=coo_matrix((np.ones(len(i),np.float32),(i,j)),shape=(n,n)).tocsr()
    w=w+w.T
    return w.multiply(1./np.maximum(1.,np.asarray(w.sum(1)))).tocsr()


def priors(x,kind):
    # These categories only apply to the calibrated sample. All are treated
    # as dielectrics. A dark table insert is not sufficient proof of metal.
    r=np.hypot(x[:,0],x[:,2])
    h=x[:,1]
    rough=np.full(len(x),.79,np.float32)
    material=np.zeros(len(x),np.int32)
    if kind=='Table and ball' or kind=='Table':
        rough[:]=.72
        material[:]=1
        top=h>.713
        rough[top]=.58
        insert=top&(r<.28)
        rough[insert]=.47
        material[insert]=2
        ball=(h>.065)&(h<.202)&(r<.40)
        material[ball]=3
        rough[ball]=.75
    elif kind=='Ball':
        material[:]=3
        rough[:]=.75
    elif kind=='Vase and flowers':
        rough[:]=.84
        material[:]=4
        rough[h<1.025]=.64
        material[h<1.025]=5
    elif kind=='Patio':
        rough[:]=.84
        material[:]=6
        material[(h<.035)&(r<1.52)]=7
    elif kind=='Garden':
        rough[:]=.82
        material[:]=8
    return material,rough


def fit(h,colors,parts,max_samples=None):
    # Unknown reflectance per approximate chromaticity / material family.
    # Eliminate these nuisance variables by weighted demeaning in each group,
    # then estimate a regularized, robust lighting curve in log space.
    step=1 if not max_samples else max(1,len(h)//max_samples)
    rgb=linear(colors[::step])
    lum=rgb@np.float32([.2126,.7152,.0722])
    chroma=rgb/np.maximum(rgb.sum(1,keepdims=True),.016)
    cls=(np.int32(12*chroma[:,0])*16+np.int32(12*chroma[:,2]))+parts[::step]*256
    y=np.log(np.maximum(lum,.005))
    vis,dx,dy,dz=h.T
    base=np.maximum(.20,vis+.44*dy+.27)
    design=np.stack([np.log(base),dx/base,dy/base,dz/base],1).astype(np.float64)
    target=np.c_[design[::step],y]
    prior=np.array([.80,0.,.04,0.])
    # Bound the effect of the far surround, where the scan is least complete.
    samples=parts[::step]
    focus=np.where(samples==8,.042,np.where((samples==6)|(samples==4),.25,1.))
    focus*=(lum>.007)&(lum<.83)
    w=focus
    def mean(values,weight):
        den=np.maximum(1.e-8,np.bincount(cls,weights=weight))
        return (np.stack([np.bincount(cls,weights=weight*b)/den for b in values.T],1))[cls]
    for _ in range(6):
        z=target-mean(target,w)
        a=z[:,:4];b=z[:,4]
        lam=np.diag([.022,.023,.04,.023])*max(1.,w.sum())
        aw=a.T*w
        param=np.linalg.solve(aw@a+lam,aw@b+lam@prior)
        param=np.clip(param,[.35,-.44,-.20,-.44],[1.16,.44,.46,.44])
        resid=a@param-b
        w=focus/np.maximum(1.,np.abs(resid)/.26)
    lighting=design@param
    # Fix the unavoidable albedo/exposure gauge: a fully sky-lit upward
    # surface receives a small linear headroom correction for re-lighting.
    reference=param[0]*np.log(1.+.44*2/3+.27)+param[2]*(2/3)/(1.+.44*2/3+.27)
    correction=reference-lighting
    strength=np.where(parts==8,.55,.9)
    gains=np.clip(.84*np.exp(strength*correction),.66,3.05)
    return np.float32(gains),dict(coefficients=param.tolist(),gain_percentiles=np.percentile(gains,[1,25,50,75,99]).tolist())


def estimate(parts,charts,colors,ns=128):
    begin=time.perf_counter()
    counts=np.cumsum([0]+[len(c['X']) for c in charts])
    x=np.concatenate([c['X'] for c in charts])
    n=np.concatenate([c['N'] for c in charts])
    t=np.concatenate([c['order'][c['T']]+int(offset) for c,offset in zip(charts,counts)])
    materials,roughs=zip(*(priors(c['X'],part['name']) for c,part in zip(charts,parts)))
    group=np.concatenate(materials)
    rough=np.concatenate(roughs)
    smooth=adjacency(len(x),t)
    unit=n
    for _ in range(3):unit=normalized(.45*unit+.55*(smooth@unit))
    h=transfer(x,unit,t,ns=ns)
    for _ in range(4):h=.48*h+.52*(smooth@h)
    gain,report=fit(h,np.concatenate(colors),group)
    report.update(sky_directions=ns,seconds=time.perf_counter()-begin,metallic=0.,
                  method='Directional visibility + robust low-order sky fit. Estimated reflectance and roughness.')
    result=np.column_stack([gain,rough])
    return [result[i:j] for i,j in zip(counts,counts[1:])],report
