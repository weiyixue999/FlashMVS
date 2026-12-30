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
    def geometry(self,s,m,args):
        if args.mesh_format in ('ply','both'):
            self.submit('mesh.ply',mesh_bytes(m))
        if args.mesh_format in ('glb','both'):
            from .frame import level,upright
            if args.table_height:
                s.frame=level(s,m,args.table_height)
            elif args.live=='scene' or args.assets=='scene':
                s.frame=upright(s)
            else:
                s.frame=dict(rotation=np.eye(3).tolist(),origin=[0,0,0],meters_per_unit=1.,unit='arbitrary')
            if args.live=='scene' or args.assets=='scene':
                from .viewer import cameras
                s.frame['views']=cameras(s)
                s.frame['title']=args.scene_name or 'Scene'
            self.jobs.append(write_glb(self.out/'mesh.glb',s.frame,m,self.pool))
            self.jobs.append(self.pool.submit(sync_write,self.out/'transform.json',json.dumps(s.frame).encode()))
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

def write_glb(path,front,surface,job_pool):
    from .frame import basis
    from .gltf import GLB
    A,origin,unit=basis(front)
    R=surface.xyz.new_tensor(A)
    x=((surface.xyz-surface.xyz.new_tensor(origin))@R.T)*float(unit)
    normal=surface.normal@R.T
    c=surface.color.float()*(1/255)
    linear=torch.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
    rgba=torch.empty((len(x),4),device=x.device,dtype=torch.int16)
    rgba[:,:3]=(linear*65535+.5).int().short()
    rgba[:,3]=-1
    limits=torch.stack([x.amin(0),x.amax(0)]).cpu().numpy()
    data=[x,normal,surface.tri,rgba]
    cpu=[torch.empty_like(a,device='cpu',pin_memory=True) for a in data]
    for a,b in zip(cpu,data):
        a.copy_(b,non_blocking=True)
    done=torch.cuda.Event()
    done.record()
    def flush():
        done.synchronize()
        glb=GLB('Reconstruction')
        glb.info['asset']['extras']=front
        mat=glb.material('Captured colors')
        x,n,f,c=[v.numpy() for v in cpu]
        glb.add('Surface',x,n,f.view(np.uint32),mat,rgba=c.view(np.uint16),limits=limits)
        glb.write(path)
    return job_pool.submit(flush)
