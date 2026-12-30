"""Render exported vertices and faces with an independent CPU z-buffer."""
import ctypes as ct
import numpy as np
from pathlib import Path

def mesh_view(x,normal,color,tri,camera,width,height,uv=None,texture=None,buffers=None):
    w,h=width,height
    lib=ct.CDLL(str(Path(__file__).resolve().parents[1]/'libinspect.so'))
    if buffers is None:
        depth=np.zeros((h,w),np.float32)
        norm=np.zeros((h,w,3),np.float32)
        out=np.zeros((h,w,3),np.uint8)
    else:out,depth,norm=buffers
    K=np.array(camera['K'])
    k=np.float32([K[0,0],K[1,1],K[0,2],K[1,2]])*np.float32([w/camera['width'],h/camera['height']]*2)
    data=[w,h,k,np.float32(camera['R']),np.float32(camera['C']),len(x),np.ascontiguousarray(x,np.float32),
          np.ascontiguousarray(normal,np.float32),np.ascontiguousarray(color,np.uint8) if color is not None else None,len(tri),
          np.ascontiguousarray(tri,np.int32),depth,norm,out]
    if uv is None:
        data.extend([None,0,0,None])
    else:
        assert uv.shape==(len(x),2) and texture.ndim==3 and texture.shape[2]==3
        data.extend([np.ascontiguousarray(uv,np.float32),texture.shape[1],texture.shape[0],
                     np.ascontiguousarray(texture,np.uint8)])
    lib.inspect_mesh.restype=None
    lib.inspect_mesh(*(ct.c_void_p(a.ctypes.data) if isinstance(a,np.ndarray) else a for a in data))
    return out,depth,norm


def load_capture(path,frame):
    """Read the single-buffer, unlit, embedded RGB assets written by this repo."""
    import struct
    import cv2
    import json
    from .frame import basis
    data=path.read_bytes()
    magic,version,length,bytes_json,tag=struct.unpack_from('<4sIIII',data)
    if magic!=b'glTF' or version!=2 or length!=len(data) or tag!=0x4e4f534a:
        raise ValueError('Invalid glTF 2.0 container')
    doc=json.loads(data[20:20+bytes_json])
    binary=memoryview(data)[28+bytes_json:]
    def view(i):
        v=doc['bufferViews'][i]
        start=v.get('byteOffset',0)
        return binary[start:start+v['byteLength']]
    def array(i):
        attr=doc['accessors'][i]
        a=np.frombuffer(view(attr['bufferView']),{5125:'<i4',5126:'<f4'}[attr['componentType']])
        return a.reshape(attr['count'],-1)
    A,O,scale=basis(frame)
    parts=[]
    def load_node(i,parent):
        node=doc['nodes'][i]
        if any(k in node for k in ('matrix','rotation','scale')):raise ValueError('Expected a translation-only node')
        origin=parent+np.float32(node.get('translation',[0,0,0]))
        for prim in doc['meshes'][node['mesh']]['primitives']:
            attrs=prim['attributes']
            x=(array(attrs['POSITION'])+origin)@A/np.float32(scale)+O
            normal=array(attrs['NORMAL'])@A
            uv=array(attrs['TEXCOORD_0'])
            tri=array(prim['indices']).reshape(-1,3)
            m=doc['materials'][prim['material']]
            if 'KHR_materials_unlit' not in m.get('extensions',{}):raise ValueError('Expected captured color')
            ix=m['pbrMetallicRoughness']['baseColorTexture']['index']
            img=doc['images'][doc['textures'][ix]['source']]
            rgb=cv2.imdecode(np.frombuffer(view(img['bufferView']),np.uint8),cv2.IMREAD_COLOR)
            if not (tri.min()>=0 and tri.max()<len(x) and np.isfinite(x).all() and np.isfinite(uv).all()):
                raise ValueError('Invalid geometry or texture coordinates')
            parts.append((x,normal,tri,uv,np.ascontiguousarray(rgb[:,:,::-1])))
        for j in node.get('children',[]):load_node(j,origin)
    for j in doc['scenes'][doc['scene']]['nodes']:load_node(j,np.zeros(3,np.float32))
    return parts


def capture_view(parts,camera,width,height):
    result=None
    for x,normal,tri,uv,rgb in parts:
        result=mesh_view(x,normal,None,tri,camera,width,height,uv,rgb,result)
    return result
