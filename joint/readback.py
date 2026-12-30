"""Read independent PLY files with plyfile and render them with gsplat 1.5."""
import numpy as np
import torch
from plyfile import PlyData
from .inspect import mesh_view
from types import SimpleNamespace as NS

def load_gaussians(path,disk):
    v=PlyData.read(path)['vertex'].data
    count=len(v)
    def fields(prefix,n):
        return np.stack([v[k] for k in ([prefix+str(j) for j in range(n)] if n else prefix.split())],axis=-1)
    xyz=fields('x y z',0)
    normal=fields('nx ny nz',0)
    q=fields('rot_',4)
    dims=sum(k.startswith('scale_') for k in v.dtype.names)
    assert dims==(2 if disk else 3)
    scale=np.exp(fields('scale_',dims))
    if disk:
        scale=np.c_[scale,np.zeros(count,np.float32)]
    logit=v['opacity']
    opacity=1/(1+np.exp(-logit))
    dc=fields('f_dc_',3)
    nb=sum(k.startswith('f_rest_') for k in v.dtype.names)
    rest=fields('f_rest_',nb).reshape(count,3,-1)
    sh=np.concatenate([dc[:,None],rest.transpose(0,2,1)],axis=1)
    degree=round(np.sqrt(sh.shape[1]))-1
    assert (degree+1)**2==sh.shape[1]
    for a in (xyz,q,scale,opacity,sh,normal):
        if not np.isfinite(a).all():
            raise ValueError(f'Invalid float in {path}')
    assert np.min(scale[:,:dims])>0 and np.min(opacity)>0 and np.max(opacity)<1
    assert np.max(np.abs(np.linalg.norm(q,axis=1)-1))<.001
    w,x,y,z=q.T
    nq=np.stack((2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)),1)
    assert np.max(np.abs(normal-nq))<.001
    tensors=tuple(torch.from_numpy(np.ascontiguousarray(a)).cuda() for a in (xyz,q,scale,opacity,sh))
    return NS(values=tensors,degree=degree,disk=disk,count=count)

@torch.no_grad()
def gsplat_view(m,camera,w,h):
    import gsplat
    R=np.array(camera['R'])
    C=np.array(camera['C'])
    view=np.eye(4,dtype='f')
    view[:3,:3]=R
    view[:3,3]=-R@C
    K=np.float32(camera['K'])
    K[0]*=w/camera['width']
    K[1]*=h/camera['height']
    render=gsplat.rasterization_2dgs if m.disk else gsplat.rasterization
    result=render(*m.values,torch.from_numpy(view[None]).cuda(),torch.from_numpy(K[None]).cuda(),w,h,
                  sh_degree=m.degree,packed=False)
    return result[0][0].clamp(0,1).cpu().numpy(),result[1][0,:,:,0].cpu().numpy()

def load_mesh(path):
    f=PlyData.read(path,known_list_len={'face':{'vertex_indices':3}})
    v=f['vertex'].data
    tri=np.ascontiguousarray(f['face'].data['vertex_indices'],dtype=np.int32)
    xyz=np.stack([v[k] for k in 'xyz'],1)
    norm=np.stack([v['n'+k] for k in 'xyz'],1)
    rgb=np.stack([v[k] for k in ('red','green','blue')],1)
    assert np.isfinite(xyz).all() and np.isfinite(norm).all()
    assert np.max(np.abs(np.linalg.norm(norm,axis=1)-1))<.002
    assert tri.min()>=0 and tri.max()<len(v)
    assert (tri!=np.roll(tri,1,axis=1)).all()
    return xyz,norm,rgb,tri
