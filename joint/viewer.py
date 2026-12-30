"""Write a standalone offline relighting tool using this request's actual GLBs."""
import json
import os
import math
from time import perf_counter
import numpy as np
from .frame import basis
from .geometry import metadata


def cameras(s):
    a,o,scale=basis(s.frame)
    if 'views' in s.frame:return s.frame['views']
    cams=metadata(s)
    chosen=[]
    garden='assumed_table_height_m' in s.frame
    if garden:
        selected=[(55,'正面'),(0,'反向'),(159,'俯视'),(35,'侧面')]
    else:
        # Pick diverse viewpoints with good stereo coverage, without a
        # semantic object detector or any reference poses.
        observed=(s.depth>0).float().mean((1,2)).cpu().numpy()
        dirs=np.asarray([q['R'][2] for q in cams])@a.T
        centers=(np.asarray([q['C'] for q in cams])-o)@a.T*scale
        score=observed-.11*np.abs(dirs[:,1]+.2)
        distance=np.full(len(cams),100.,float)
        selected=[]
        for k in range(min(4,len(cams))):
            i=int(np.argmax(score+.15*np.minimum(distance,4.)))
            selected.append((i,'机位 '+str(k+1)))
            separation=np.linalg.norm(centers-centers[i],axis=1)*.4+np.linalg.norm(dirs-dirs[i],axis=1)
            distance=np.minimum(distance,separation)
            score[i]=-100.
    for i,label in selected:
        if i>=len(cams):continue
        v=cams[i]
        pos=(a@(np.asarray(v['C'])-o))*scale
        direction=a@np.asarray(v['R'][2])
        d=direction@([0.,.76,0.]-pos) if garden else np.clip(-direction@pos,1.25,4.)
        target=pos+direction*d
        fov=math.degrees(2*math.atan(v['height']/(2*v['K'][1][1])))
        chosen.append(dict(name=label,pos=pos.tolist(),target=target.tolist(),fov=fov))
    return chosen


def write(template,output,blocks,backdrop,views,n,report,title):
    # Stream chunks separately to avoid concatenating the GLB or allocating
    # another full-length base64 buffer inside Python.
    import pybase64
    start=perf_counter()
    before,after=template.read_bytes().split(b'__SCENE__')
    body=dict(cams=views,count=n,title=title,scene=views[0]['name'].startswith('机位'))
    cams=json.dumps(body,allow_nan=False,ensure_ascii=True).replace('<',r'\u003c').encode()
    with output.open('wb') as f:
        f.write(before)
        f.write(cams[:-1]+b',"extra":"')
        f.write(pybase64.b64encode(backdrop.read_bytes()))
        f.write(b'","glb":[')
        sep=b''
        for b in blocks:
            if not len(b):continue
            f.write(sep+b'"')
            f.write(pybase64.b64encode(b))
            f.write(b'"')
            sep=b','
        f.write(b']}')
        f.write(after)
        f.flush()
        os.fsync(f.fileno())
    report['viewer_seconds']=perf_counter()-start
