"""Run the COLMAP reference on the same pinhole images and same sparse split."""
import struct
import time
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
from PIL import Image
import pycolmap as pc
import numpy as np
from run import parse,read_map,metrics
from scene import read_model,read_image,prepare


def setup(args):
    base = args.out
    views,ids,_ = read_model(args.sparse)
    s = base/'sparse'
    for path in [s,base/'images',base/'stereo/depth_maps',base/'stereo/normal_maps',base/'stereo/consistency_graphs']:
        path.mkdir(parents=True,exist_ok=True)
    rec = pc.Reconstruction(args.sparse)
    test = np.random.default_rng(2026).random(len(ids))<args.holdout
    for point in ids[test]:
        rec.delete_point3D(int(point))
    scales = {}
    for key,camera in rec.cameras.items():
        w,h = camera.width,camera.height
        scale = min(1.,args.width/max(w,h))
        W,H = round(w*scale),round(h*scale)
        scales[key] = (W/w,H/h)
        camera.rescale(W,H)
    rec.write_binary(s)
    # Rescale stored keypoint coordinates for the benchmark images.
    buf = bytearray((s/'images.bin').read_bytes())
    pos = 8
    for _ in range(len(views)):
        cid = struct.unpack_from('<i',buf,pos+60)[0]
        pos = buf.index(0,pos+64)+1
        count, = struct.unpack_from('<Q',buf,pos)
        pos += 8
        obs = np.frombuffer(buf,dtype=[('uv','<f8',2),('id','<i8')],count=count,offset=pos)
        obs['uv'] *= scales[cid]
        pos += count*24
    (s/'images.bin').write_bytes(buf)
    def write(view):
        name,_,_,(w,h,p),_ = view
        if len(p)>4:
            raise ValueError('Reference harness expects undistorted pinhole images')
        scale = min(1.,args.width/max(w,h))
        im = np.zeros((round(h*scale),round(w*scale),3),np.uint8)
        read_image(args.images,view,im)
        path = base/'images'/name
        path.parent.mkdir(parents=True,exist_ok=True)
        # COLMAP reads by file signature. No JPEG recompression.
        Image.fromarray(im[..., ::-1]).save(path,format='PNG',compress_level=1)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(args.threads) as pool:
        list(pool.map(write,views))
    names = [v[0] for v in views]
    text = ''.join(f'{name}\n__auto__, {min(20,len(names)-1)}\n' for name in names)
    (base/'stereo/patch-match.cfg').write_text(text)
    (base/'stereo/fusion.cfg').write_text('\n'.join(names)+'\n')


def main():
    args = parse()
    o = args.out
    if not (o/'stereo/fusion.cfg').exists():
        setup(args)
    p = pc.PatchMatchOptions()
    p.gpu_index = str(args.device)
    p.num_threads = args.threads
    start = time.perf_counter()
    pc.patch_match_stereo(o,options=p)
    elapsed = time.perf_counter()-start
    inputs,meta,tests = prepare(args)
    del inputs
    d = np.stack([read_map(o/'stereo/depth_maps'/(v['name']+'.geometric.bin'))[0] for v in meta])
    report = dict(version=pc.__version__,patchmatch_seconds=elapsed,metrics=metrics(meta,d,tests))
    (o/'cameras.json').write_text(json.dumps(meta))
    (o/'reference.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
    start = time.perf_counter()
    opt = pc.StereoFusionOptions()
    opt.num_threads = args.threads
    pc.stereo_fusion(o/'fused.ply',o,options=opt,output_type='ply')
    report['fusion_seconds'] = time.perf_counter()-start
    with (o/'fused.ply').open('rb') as f:
        report['points'] = int(f.read(256).split(b'element vertex ')[1].split()[0])
    (o/'reference.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    main()
