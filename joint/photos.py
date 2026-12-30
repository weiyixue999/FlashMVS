"""Pipeline JPEG file reads, decoding and feature extraction."""
import os
from pathlib import Path
import numpy as np
import torch
from flashsfm.io import list_images
import simplejpeg

_pinned={}

class Photos:
    """One GPU copy per image. Accept full-resolution JPEG or lossless PNG."""
    def __init__(self,folder,names,pool,fast,native):
        self.names=names or list_images(str(folder))
        self.paths=[Path(folder)/n for n in self.names]
        if not self.names:
            raise ValueError("No photos")
        first=self.paths[0].read_bytes()
        if first.startswith(b'\xff\xd8'):
            self.H,self.W,_,_=simplejpeg.decode_jpeg_header(first)
        else:
            from PIL import Image
            import io
            self.W,self.H=Image.open(io.BytesIO(first)).size
        self.native=native
        self.fast=fast
        n=len(self.names)
        self.size=np.tile(np.int32([self.W,self.H]),(n,1))
        shape=(n,self.H,self.W,3)
        if shape not in _pinned:
            _pinned.clear()
            _pinned[shape]=torch.empty(shape,dtype=torch.uint8,pin_memory=True)
        self.buf=_pinned[shape]
        self.buffer=self.buf.numpy()
        self.tasks=[pool.submit(self._one,i,first if not i else None) for i in range(n)]
        self.rgb=torch.empty((n,3,self.H,self.W),device='cuda',dtype=torch.uint8)
    def _one(self,i,b):
        path=self.paths[i]
        if b is None:b=path.read_bytes()
        if b.startswith(b'\xff\xd8'):
            h,w,_,_=simplejpeg.decode_jpeg_header(b)
            if (h,w)!=(self.H,self.W):
                raise ValueError(f'Unequal image dimensions: {path.name}')
            simplejpeg.decode_jpeg(b,'RGB',fastdct=self.fast,fastupsample=self.fast,buffer=self.buffer[i])
        else:
            import cv2
            a=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            if a is None or a.shape!=self.buffer[i].shape:
                raise ValueError(f'Cannot decode at expected size: {path.name}')
            self.buffer[i]=a[:,:,::-1]
    def gray(self,a,b):
        for f in self.tasks[a:b]:f.result()
        tmp=self.buf[a:b].to('cuda',non_blocking=True)
        y=torch.empty((b-a,self.H,self.W),device='cuda',dtype=torch.uint8)
        self.native('pack','unpack_rgb',tmp,y,self.rgb[a:b],b-a,self.H*self.W)
        return y
