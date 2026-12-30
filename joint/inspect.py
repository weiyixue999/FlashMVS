"""Render exported vertices and faces with an independent CPU z-buffer."""
import ctypes as ct
import numpy as np
from pathlib import Path

def mesh_view(x,normal,color,tri,camera,width,height):
    w,h=width,height
    lib=ct.CDLL(str(Path(__file__).resolve().parents[1]/'libinspect.so'))
    depth=np.zeros((h,w),np.float32)
    norm=np.zeros((h,w,3),np.float32)
    out=np.zeros((h,w,3),np.uint8)
    K=np.array(camera['K'])
    k=np.float32([K[0,0],K[1,1],K[0,2],K[1,2]])*np.float32([w/camera['width'],h/camera['height']]*2)
    data=[w,h,k,np.float32(camera['R']),np.float32(camera['C']),len(x),np.ascontiguousarray(x,np.float32),
          np.ascontiguousarray(normal,np.float32),np.ascontiguousarray(color,np.uint8),len(tri),
          np.ascontiguousarray(tri,np.int32),depth,norm,out]
    lib.inspect_mesh.restype=None
    lib.inspect_mesh(*(ct.c_void_p(a.ctypes.data) if isinstance(a,np.ndarray) else a for a in data))
    return out,depth,norm
