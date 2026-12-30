"""Multi-view texture bake. Converts camera data to a self-contained glTF 2.0 asset."""
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from plyfile import PlyData
from .gltf import GLB
from .frame import basis
from .geometry import native,empty,U

def save_state(path,s):
    path.mkdir(parents=True,exist_ok=False)
    for field in ('depth','normals','rgb','confidence','cams'):
        np.save(path/(field+'.npy'),getattr(s,field).cpu().numpy())

def state(path):
    arrays={k:torch.from_numpy(np.load(path/(k+'.npy'))).cuda() for k in ('depth','rgb','confidence','cams')}
    n,h,w=arrays['depth'].shape
    h0,w0=arrays['rgb'].shape[-2:]
    assert arrays['cams'].shape==(n,281) and arrays['rgb'].shape==(n,3,h0,w0)
    assert arrays['confidence'].shape==(n,h,w)
    assert arrays['depth'].dtype==arrays['cams'].dtype==torch.float32
    assert arrays['rgb'].dtype==arrays['confidence'].dtype==U
    return NS(**arrays,n=n,h=h,w=w,h0=h0,w0=w0)

def fallback_tree(path):
    d=PlyData.read(path,known_list_len={'face':{'vertex_indices':3}})
    v=d['vertex'].data
    xyz=np.stack([v[k] for k in 'xyz'],1)
    colors=np.stack([v[k] for k in ['red','green','blue']],1)
    return cKDTree(xyz,balanced_tree=False,compact_nodes=False),colors

def texels(s,frame,chart,size,fallback,material=None,softness=.28,tolerance=.022,shortlist=False):
    if not 32<=size<=16384:raise ValueError('Use an atlas between 32 and 16384')
    A,O,scale=basis(frame)
    X,N,T,ii,uv=[chart[k] for k in ('X','N','T','order','uv')]
    world=(chart.get('sample',X)@A)/np.float32(scale)+O
    normal=N@A
    tex=empty(size,size,4,dtype=U)
    def gpu(a):return torch.from_numpy(np.ascontiguousarray(a)).cuda()
    if material is not None:
        params=gpu(material[ii])
        albedo=empty(size,size,4,dtype=U)
        mr=empty(size,size,4,dtype=U)
    else:params=albedo=mr=None
    native('bake','atlas',s.n,s.w,s.h,s.w0,s.h0,s.rgb,s.cams,s.depth,s.confidence,
           size,gpu(world[ii]),gpu(normal[ii]),gpu(fallback[ii]),gpu(uv*np.float32(size)),gpu(T),len(T),
           empty(size,size,dtype=torch.int64),tex,empty(size,size,4,dtype=U),softness,tolerance,params,albedo,mr,
           empty(len(T),16,dtype=torch.int16) if shortlist else None)
    return tuple(x.cpu().numpy() if x is not None else None for x in (tex,albedo,mr))

def add_part(asset,part,chart,image,mr=None):
    name=part['name']
    x,n,order,t,uv=[chart[k] for k in ('X','N','order','T','uv')]
    suffix=' | Estimated diffuse' if mr is not None else ' | Captured color'
    mat=asset.material(name+suffix,image,unlit=mr is None,roughness=mr)
    origin=np.float32([0.,0.,0.])
    if name in ('Vase and flowers','Ball'):
        origin=(x.min(0)+x.max(0))*.5
        if name!='Ball':origin[1]=x[:,1].min()
    asset.add(name,x[order],n[order],t.view(np.uint32),mat,uv=uv,origin=origin)
    if part.get('estimated'):
        asset.info['nodes'][-1]['extras']={'estimated':True,'source':part['source']}
        for parent in asset.info['nodes']:
            if parent['name']=='Table':
                child=asset.info['scenes'][0]['nodes'].pop()
                parent.setdefault('children',[]).append(child)
                break

def encode(a,quality):
    settings=[cv2.IMWRITE_JPEG_QUALITY,quality]
    if hasattr(cv2,'IMWRITE_JPEG_SAMPLING_FACTOR'):
        settings.extend([cv2.IMWRITE_JPEG_SAMPLING_FACTOR,cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    ok,buf=cv2.imencode('.jpg',a[:,:,2::-1],settings)
    if not ok:raise IOError('Texture compression failed')
    return buf.tobytes()

def encode_mr(a):
    # The standard G channel is linear roughness. The global metallic factor
    # remains zero. A single grayscale texture keeps this packed map small.
    w=a.shape[0]//2
    rough=cv2.resize(a[:,:,1],(w,w),interpolation=cv2.INTER_AREA)
    rough=((np.minimum(rough.astype(np.int16)+2,255)//4)*4).astype(np.uint8)
    ok,buf=cv2.imencode('.png',rough,[cv2.IMWRITE_PNG_COMPRESSION,3])
    if not ok:raise IOError('Roughness compression failed')
    return buf.tobytes()

def bake(s,tree,charts,out,softness=.28,tolerance=.022,quality=96,detail=None,relight=None):
    t=time.perf_counter()
    config=json.loads((charts/'charts.json').read_text())
    obj=GLB(out.stem)
    obj.info['asset']['extras']=config['origin']
    close=GLB(detail.stem) if detail else None
    if close:close.info['asset']['extras']=config['origin']
    lit=GLB(relight.stem) if relight else None
    data=[]
    fallback=[]
    A,O,scale=basis(config['origin'])
    for part in config['parts']:
        with np.load(charts/part['file']) as source:
            c={k:source[k] for k in source.files}
        data.append(c)
        world=(c.get('sample',c['X'])@A)/np.float32(scale)+O
        _,ids=tree[0].query(world,workers=12)
        fallback.append(tree[1][ids])
    materials=[None]*len(data)
    if lit:
        from .lighting import estimate
        materials,report=estimate(config['parts'],data,fallback)
        config['lighting']=report
        lit.info['asset']['extras']={**config['origin'],'lighting':report}
        print('Light transfer',report,flush=True)
    jobs=[]
    with ThreadPoolExecutor(6) as pool:
        for part,chart,colors,mat in zip(config['parts'],data,fallback,materials):
            begin=time.perf_counter()
            a,base,r=texels(s,config['origin'],chart,part['size'],colors,mat,softness,tolerance)
            hits=np.bincount(a[:,:,3].ravel(),minlength=256)
            part['photometric_share']=float(hits[255]/max(1,hits[128]+hits[255]))
            part['project_seconds']=time.perf_counter()-begin
            jobs.append((part,chart,pool.submit(encode,a,quality),
                         pool.submit(encode,base,quality) if lit else None,
                         pool.submit(encode_mr,r) if lit else None))
            print('Baking',part['name'],round(part['project_seconds'],2),'s',round(part['photometric_share'],3),flush=True)
        for part,chart,f,base,mr in jobs:
            image=f.result()
            add_part(obj,part,chart,image)
            if close and part['name']!='Garden':add_part(close,part,chart,image)
            if lit:add_part(lit,part,chart,base.result(),mr.result())
    obj.write(out)
    if close:close.write(detail)
    if lit:lit.write(relight)
    config['bake_seconds']=time.perf_counter()-t
    config['bytes']=out.stat().st_size
    return config
