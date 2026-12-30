"""Parallel edge collapse in a single shared frame to keep split boundaries joined."""
import numpy as np
from .geometry import native,empty,torch,I

def reduce(x,t,goal,center,radius,garden=False,max_rounds=38,samples=False):
    if not (len(x)>0 and len(t)>0 and goal>=4 and radius>0):
        raise ValueError('Invalid geometry budget')
    assert x.dtype==torch.float32 and t.dtype==torch.int32 and x.shape[1:]==t.shape[1:]==(3,)
    nv,nf=len(x),len(t)
    outx=torch.empty_like(x)
    outf=torch.empty_like(t)
    shape=np.empty(3,np.int32)
    source=empty(nv,dtype=I)
    native('reduce','collapse_mesh',x,nv,t,nf,int(goal),max_rounds,*map(float,center),float(radius),int(garden),
           empty(nv,16),empty(nv,16),torch.empty_like(t),torch.empty_like(t),
           empty(nv,dtype=torch.int64),empty(nv,4),empty(nv,dtype=I),empty(nv,dtype=I),empty(514,dtype=I),empty(2,dtype=I),
           outx,outf,shape,source)
    n,m,steps=map(int,shape)
    if n<3 or m<1 or n>nv or m>nf:
        raise ValueError(f'Invalid reduced output {shape}')
    result=outx[:n],outf[:m],steps
    return (*result,source[:n]) if samples else result


def clean_cuda(x,t,minimum=4):
    """Keep the first face for each unoriented triple. Return the vertex gather."""
    if len(x)>=2**21 or t.dtype!=I or not t.is_contiguous() or t.shape[1:]!=(3,):
        raise ValueError("Expected fewer than 2^21 vertices and contiguous int32 faces")
    a,b,c=t.unbind(1)
    lo=torch.minimum(torch.minimum(a,b),c)
    hi=torch.maximum(torch.maximum(a,b),c)
    mid=a+b+c-lo-hi
    keys=(lo.long()<<42)+(mid.long()<<21)+hi
    q=x[a]
    area=torch.linalg.cross(x[b]-q,x[c]-q).square().sum(1)
    key,idx=torch.sort(keys,stable=True)
    unique=torch.ones_like(key,dtype=torch.bool)
    unique[1:]=key[1:]!=key[:-1]
    valid=(area>1.e-20)&area.isfinite()
    valid[idx]=unique&valid[idx]
    t=t[valid]
    if len(t)==0:raise ValueError("Degenerate mesh")
    parent=torch.arange(len(x),dtype=I,device=x.device)
    keep=empty(len(t),dtype=torch.bool)
    native('joint','select_components',parent,torch.zeros_like(parent),minimum,t,len(t),keep)
    t=t[keep]
    if len(t)==0:raise ValueError("Empty surface after cleanup")
    used=torch.zeros_like(parent,dtype=torch.bool)
    used[t]=True
    ids=torch.nonzero(used).flatten()
    remap=torch.empty_like(parent)
    remap[ids]=torch.arange(len(ids),dtype=I,device=x.device)
    return x[ids],remap[t],ids
