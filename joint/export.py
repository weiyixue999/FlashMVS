"""Binary PLY export. Host copies and fsync are inside the delivery clock."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import threading
from .geometry import torch,NS,empty,native,metadata,U
import numpy as np

VERTEX="x y z nx ny nz".split()
def header(n,fields,extra=()):
    rows=['ply','format binary_little_endian 1.0',f'element vertex {n}']
    rows+=['property float '+k for k in fields]
    return ('\n'.join(rows+list(extra)+['end_header',''])).encode()

def gauss_header(n,degree,axes):
    fields=VERTEX+[f'f_dc_{i}' for i in range(3)]
    fields+=[f'f_rest_{i}' for i in range(3*((1+degree)**2-1))]
    fields+=['opacity']+[f'scale_{i}' for i in range(axes)]+[f'rot_{i}' for i in range(4)]
    return header(n,fields)

def mesh_bytes(m):
    n,f=len(m.xyz),len(m.tri)
    buf=empty(27*n+13*f,dtype=U)
    native("pack","pack_mesh",n,f,m.xyz,m.normal,m.color,m.tri,buf)
    extra=['property uchar '+k for k in ('red','green','blue')]+[f'element face {f}','property list uchar int vertex_indices']
    return header(n,VERTEX,extra),buf

def gaussian_bytes(model,degree):
    rest=(degree+1)**2-1
    two=empty(model.ng,16+3*rest)
    three=empty(model.ng,17+3*rest)
    native('pack','pack_gaussians',model.g,model.sh,model.ng,two,three,rest)
    return [(gauss_header(model.ng,degree,i),a.view(U).flatten()) for i,a in ((2,two),(3,three))]

def sync_write(path,head,buf=None):
    with path.open('wb') as f:
        f.write(head)
        if buf is not None:
            f.write(memoryview(buf))
        f.flush()
        os.fsync(f.fileno())

class Delivery:
    def __init__(self,out):
        self.out=out
        self.pool=ThreadPoolExecutor(6)
        self.jobs=[]
    def submit(self,name,item):
        head,buf=item
        host=torch.empty_like(buf,device='cpu',pin_memory=True)
        host.copy_(buf,non_blocking=True)
        done=torch.cuda.Event()
        done.record()
        def flush():
            done.synchronize()
            sync_write(self.out/name,head,host.numpy())
        self.jobs.append(self.pool.submit(flush))
    def geometry(self,s,m):
        self.submit('mesh.ply',mesh_bytes(m))
        cams=json.dumps(metadata(s),separators=(',',':')).encode()
        self.jobs.append(self.pool.submit(sync_write,self.out/'cameras.json',cams))
    def finish(self):
        self.pool.shutdown(wait=True)
        for f in self.jobs:f.result()
        fd=os.open(self.out,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
