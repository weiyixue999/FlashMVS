"""Build a self-contained local viewer from FlashMVS output, no original images needed."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import cv2
import numpy as np
from run import read_map

def encode(img,quality):
    ok,out = cv2.imencode('.webp',img,[cv2.IMWRITE_WEBP_QUALITY,quality])
    if not ok:
        raise RuntimeError('OpenCV build lacks WebP encoding')
    return base64.b64encode(out).decode()

def export(scene,out,limit):
    meta = json.loads((scene/'cameras.json').read_text())
    labels = np.load(scene/'provenance.npy',mmap_mode='r')
    def frame(item):
        i,v = item
        filename = v['name']+'.geometric.bin'
        d = read_map(scene/'stereo/depth_maps'/filename)[0]
        n = read_map(scene/'stereo/normal_maps'/filename)
        valid = d>0
        if valid.any():
            near,far = np.percentile(1/d[valid],[99,1])
            central = d[d.shape[0]//4:3*d.shape[0]//4,d.shape[1]//4:3*d.shape[1]//4]
            pivot = float(np.median(central[central>0] if central.any() else d[valid]))
        else:
            near,far,pivot = 1,0,1
        q = np.divide(1,d,out=np.zeros_like(d),where=valid)
        z = np.uint8(20+210*np.clip((q-far)/max(near-far,1e-7),0,1))
        depth = cv2.applyColorMap(z,cv2.COLORMAP_TURBO)
        normal = np.uint8((np.clip(n[::-1].transpose(1,2,0),-1,1)+1)*127.5)
        depth[~valid] = normal[~valid] = 0
        mask = labels[i,:d.shape[0],:d.shape[1]]
        classes = np.zeros_like(normal)
        classes[(mask>=2)&(mask!=255)] = (173,187,26)
        classes[mask==1] = (238,142,95)
        classes[mask==255] = (63,179,250)
        return dict(**v,pivot=pivot,valid=float(valid.mean()),planar=float((mask==255).mean()),
                    z=encode(depth,87),normal=encode(normal,85),mask=encode(classes,101))
    with ThreadPoolExecutor(8) as pool:
        frames = list(pool.map(frame,enumerate(meta)))
    ply = scene/'fused.ply'
    with ply.open('rb') as f:
        off = len(f.read(1024).split(b'end_header\n')[0])+len(b'end_header\n')
    pts = np.memmap(ply,mode='r',offset=off,dtype=[('xyz','<f4',3),('normal','<f4',3),('color','u1',3)])
    rng = np.random.default_rng(20)
    a = pts[rng.choice(len(pts),min(limit,len(pts)),replace=False)]
    lo = a['xyz'].min(0)
    step = np.maximum((a['xyz'].max(0)-lo)/65535,1.e-10)
    pack = np.empty((len(a),9),np.uint8)
    pack[:,:6] = np.round((a['xyz']-lo)/step).astype('<u2').view(np.uint8)
    pack[:,6:] = a['color']
    bundle = dict(frames=frames,origin=lo.tolist(),step=step.tolist(),count=len(pts),
                  data=base64.b64encode(pack).decode())
    temp = Path(__file__).with_name('viewer.html').read_text()
    font = base64.b64encode(Path(__file__).with_name('viewer-font.woff').read_bytes()).decode()
    license_text = Path(__file__).with_name('FONT-LICENSE.txt').read_text()
    temp = temp.replace('FONT_DATA_HERE',font).replace('LICENSE_TEXT_HERE',license_text)
    out.write_text(temp.replace('DATA_BUNDLE',json.dumps(bundle,separators=(',',':')).replace('<','\\u003c')),encoding='utf8')

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--points',type=int,default=1400000)
    a = p.parse_args()
    export(a.scene,a.output,a.points)
