"""Small glTF 2.0 writer. One binary chunk, no side files or runtime dependencies."""
import json
import os
from pathlib import Path
import struct
import numpy as np

def linear(rgb):
    x=np.float32(rgb)/255.
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)

class GLB:
    def __init__(self,name):
        self.info=dict(asset=dict(version='2.0',generator='FlashMVS'),scene=0,
                       scenes=[dict(name=name,nodes=[])],nodes=[],meshes=[],accessors=[],materials=[],
                       bufferViews=[],buffers=[dict(byteLength=0)])
        self.chunks=[]
        self.offset=0
    def chunk(self,data,target=None):
        if isinstance(data,np.ndarray):
            data=memoryview(np.ascontiguousarray(data)).cast('B')
        size=len(data)
        record=dict(buffer=0,byteOffset=self.offset,byteLength=size)
        if target:record['target']=target
        self.chunks.extend([data,b'\0'*(-size%4)])
        self.offset+=size+(-size%4)
        self.info['bufferViews'].append(record)
        return len(self.info['bufferViews'])-1
    def accessor(self,array,kind,typ=5126,bounds=False,normalized=False,limits=None):
        ix=kind=='SCALAR'
        array=np.ascontiguousarray(array,{5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[typ])
        view=self.chunk(array,34963 if ix else 34962)
        entry=dict(bufferView=view,componentType=typ,type=kind,count=len(array))
        if bounds:
            a,b=limits if limits is not None else (array.min(0),array.max(0))
            entry.update(min=np.asarray(a).tolist(),max=np.asarray(b).tolist())
        if normalized:entry['normalized']=True
        self.info['accessors'].append(entry)
        return len(self.info['accessors'])-1
    def texture(self,name,image,mime):
        desc=dict(name=name,bufferView=self.chunk(image),mimeType=mime)
        self.info.setdefault('images',[]).append(desc)
        t=len(self.info['images'])-1
        self.info.setdefault('samplers',[dict(magFilter=9729,minFilter=9987,wrapS=33071,wrapT=33071)])
        self.info.setdefault('textures',[]).append(dict(sampler=0,source=t))
        return dict(index=t)
    def material(self,name,image=None,mime='image/jpeg',unlit=True,roughness=None):
        pbr=dict(metallicFactor=0.,roughnessFactor=1.)
        if image is not None:
            pbr['baseColorTexture']=self.texture(name,image,mime)
        if roughness is not None:
            typ='image/png' if bytes(roughness[:4])==b'\x89PNG' else 'image/jpeg'
            pbr['metallicRoughnessTexture']=self.texture(name+' | Roughness',roughness,typ)
        item=dict(name=name,doubleSided=True,pbrMetallicRoughness=pbr)
        if unlit:
            item['extensions']={'KHR_materials_unlit':{}}
            self.info['extensionsUsed']=['KHR_materials_unlit']
        self.info['materials'].append(item)
        return len(self.info['materials'])-1
    def add(self,name,xyz,normal,tri,material,uv=None,rgba=None,limits=None,origin=None):
        if origin is not None and np.any(origin):
            xyz=np.float32(xyz-np.float32(origin))
        attrs={'POSITION':self.accessor(xyz,'VEC3',bounds=True,limits=limits),
               'NORMAL':self.accessor(normal,'VEC3')}
        if uv is not None:
            attrs['TEXCOORD_0']=self.accessor(uv,'VEC2')
        if rgba is not None:
            attrs['COLOR_0']=self.accessor(rgba,'VEC4',5123,normalized=True)
        indices=self.accessor(tri.reshape(-1),'SCALAR',5125)
        prim=dict(attributes=attrs,indices=indices,material=material,mode=4)
        self.info['meshes'].append(dict(name=name,primitives=[prim]))
        node=dict(name=name,mesh=len(self.info['meshes'])-1)
        if origin is not None:node['translation']=np.asarray(origin,float).tolist()
        self.info['nodes'].append(node)
        self.info['scenes'][0]['nodes'].append(len(self.info['nodes'])-1)
    def blocks(self):
        self.info['buffers'][0]['byteLength']=self.offset
        js=json.dumps(self.info,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
        js+=b' '*(-len(js)%4)
        return (struct.pack('<4sIIII',b'glTF',2,28+len(js)+self.offset,len(js),0x4e4f534a),
                js,struct.pack('<II',self.offset,0x004e4942),*self.chunks)

    def write(self,path,blocks=None):
        with Path(path).open('wb') as fp:
            for chunk in blocks if blocks is not None else self.blocks():fp.write(chunk)
            fp.flush()
            os.fsync(fp.fileno())
