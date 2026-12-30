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
