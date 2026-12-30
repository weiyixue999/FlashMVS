#!/usr/bin/env python3
"""Dense reconstruction from a COLMAP binary model. See README.md for units."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import json
import os
from pathlib import Path
import time
import numpy as np
from scene import prepare

HERE = Path(__file__).resolve().parent
STAGES = ['upload_pyramid','quarter','half','full','consistency','normals_and_fusion','download']
PLY = ['ply','format binary_little_endian 1.0','element vertex {}'] + [
    'property float '+k for k in ['x','y','z','nx','ny','nz']] + [
    'property uchar '+k for k in ['red','green','blue']] + ['end_header','']


def buffers(args,n,h,w):
    slots = args.slots or max(2**18,1 << (n*w*h//5).bit_length())
    if slots<1024 or slots>2**29 or slots & (slots-1):
        raise ValueError('--slots must be a power of two in [1024,2^29]')
    cap = min(n*w*h, slots)
    d = np.empty((n,h,w),np.float32)
    normals = np.empty((n,3,h,w),np.float32)
    cloud = np.empty((cap,27),np.uint8)
    # Fault in destination pages in parallel. First-touch inside a blocking
    # cudaMemcpy otherwise serializes page allocation on some hosts.
    def touch(rows):
        rows.reshape(-1).view(np.uint8)[::4096] = 0
    with ThreadPoolExecutor(min(args.threads,16)) as pages:
        list(pages.map(touch,[part for arr in (d,normals,cloud) for part in np.array_split(arr,min(16,args.threads))]))
    return d,normals,cloud,np.zeros((n,h,w),np.uint8),slots


def reconstruct(lib,args,inputs,meta,pool,buf):
    imgs,cams,seeds,origin,voxel = inputs
    n,h,w,_ = imgs.shape
    d,normals,cloud,provenance,slots = buf
    cap = len(cloud)
    stats = np.empty(8,np.float64)
    err = ct.create_string_buffer(1024)
    P,F,I = ct.c_void_p,ct.c_float,ct.c_int
    callback = ct.CFUNCTYPE(None, I, I)
    jobs = []
    errors = []
    @callback
    def dispatch(first,count):
        try:
            if first<0:
                jobs.append(pool.submit(save_cloud,args,cloud[:count]))
                return
            for i in range(first,first+count):
                jobs.append(pool.submit(save_maps,args,meta[i],d[i],normals[i]))
        except Exception as exc:
            errors.append(exc)
    lib.mvs.argtypes = [I,I,I,I,P,P,P,P,F,I,I,I,I,I,F,F,F,P,P,P,P,I,P,P,callback]
    lib.mvs.restype = I
    call_start = time.perf_counter()
    points = lib.mvs(args.device,n,w,h,imgs.ctypes.data,cams.ctypes.data,seeds.ctypes.data,
                     origin.ctypes.data,voxel,slots,args.views,args.extra,args.min_views,0 if args.no_recover else (1 if args.no_planar else 2),
                     args.ncc,args.relative,args.reproj,d.ctypes.data,normals.ctypes.data,
                     provenance.ctypes.data,cloud.ctypes.data,cap,stats.ctypes.data,err,dispatch)
    if points<0:
        raise RuntimeError(err.value.decode())
    if not points:
        raise RuntimeError('No sample passed multi-view consistency')
    if errors:
        raise errors[0]
    jobs.append(pool.submit(np.save,args.out/"provenance.npy",provenance))
    return d,normals,cloud[:points],dict(zip(STAGES,stats.tolist())),jobs,call_start+float(stats[7])


def write_map(path,a):
    ch,h,w = a.shape
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as f:
        f.write(f'{w}&{h}&{ch}&'.encode('ascii'))
        np.ascontiguousarray(a,dtype='<f4').tofile(f)


def read_map(path):
    with Path(path).open('rb') as f:
        header = f.read(64).split(b'&',3)
        if len(header)!=4:
            raise ValueError(f'{path}: bad header')
        w,h,ch = map(int,header[:3])
        f.seek(sum(map(len,header[:3]))+3)
        return np.fromfile(f,dtype='<f4').reshape(ch,h,w)


def save_maps(args,v,d,nrm):
    w,h,name = v['width'],v['height'],v['name']+'.geometric.bin'
    write_map(args.out/'stereo/depth_maps'/name,d[None,:h,:w])
    write_map(args.out/'stereo/normal_maps'/name,nrm[:,:h,:w])


def save_cloud(args,cloud):
    base = args.out
    with (base/'fused.ply').open('wb') as f:
        f.write(('\n'.join(PLY).format(len(cloud))).encode('ascii'))
        cloud.tofile(f)


def save(args,meta,jobs):
    base = args.out
    (base/'cameras.json').write_text(json.dumps(meta,indent=1),encoding='utf-8')
    for job in jobs:
        job.result()


def flush_maps(folder,threads):
    def sync(path):
        with path.open('rb') as f:
            os.fsync(f.fileno())
    paths = list((folder/'stereo').rglob('*.bin'))+[folder/'fused.ply',folder/'cameras.json',folder/'provenance.npy']
    with ThreadPoolExecutor(min(threads,16)) as pool:
        list(pool.map(sync,paths))


def metrics(meta,d,tests):
    counts,errors,total = [],[],0
    for v,z,(uv,gt) in zip(meta,d,tests):
        counts.append(np.count_nonzero(z)/(v['height']*v['width']))
        pred = z[uv[:,1],uv[:,0]]
        a = pred>0
        errors.append(np.abs(pred[a]-gt[a])/gt[a])
        total += len(gt)
    out = dict(mean_valid=float(np.mean(counts)),min_valid=float(min(counts)),
               valid_pixels=int(np.count_nonzero(d)),nonempty_views=int(np.count_nonzero(counts)))
    errors = np.concatenate(errors)
    if total:
        out['holdout'] = dict(observations=total,covered=len(errors)/total,
                              all_within_2pct=int((errors<=.02).sum())/total)
        if errors.size:
            out['holdout'].update(median_abs_rel=float(np.median(errors)),
                                  p90_abs_rel=float(np.percentile(errors,90)),
                                  valid_within_2pct=float(np.mean(errors<=.02)))
    return out


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--sparse',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',type=int,default=0)
    p.add_argument('--width',type=int,default=768,help='Max long side in output pixels')
    p.add_argument('--views',type=int,choices=range(2,13),default=6,help='Photometric source count')
    p.add_argument('--check-views',type=int,choices=range(2,21),default=20)
    p.add_argument('--min-views',type=int,choices=range(1,7),default=2,help='Consistent source views required')
    p.add_argument('--extra',type=int,choices=range(4),default=0,help='Additional rounds per level')
    p.add_argument('--no-recover',action='store_true',help='Skip the cross-view hole recovery pass')
    p.add_argument('--no-planar',action='store_true',help='Do not estimate small holes from locally planar surfaces')
    p.add_argument('--ncc',type=float,default=.55)
    p.add_argument('--relative',type=float,default=.015)
    p.add_argument('--reproj',type=float,default=1.25)
    p.add_argument('--voxel-px',type=float,default=1.5)
    p.add_argument('--slots',type=int,default=0)
    p.add_argument('--threads',type=int,default=min(32,os.cpu_count() or 12))
    p.add_argument('--runs',type=int,default=1)
    p.add_argument('--fsync',action='store_true',help='Also wait for all map, PLY and camera files to reach storage')
    p.add_argument('--holdout',type=float,default=0.,help='Reserve this fraction of SfM tracks for evaluation')
    a = p.parse_args()
    if max(a.views,a.min_views)>a.check_views:
        p.error('--check-views must cover photometric sources and --min-views')
    if not (0<=a.holdout<1 and a.voxel_px>0 and a.runs>=1 and a.threads>=1 and a.width>=32
            and 0<a.ncc<=1 and 0<a.relative<1 and a.reproj>0):
        p.error('Invalid size, thresholds, thread count, runs, or holdout fraction')
    return a


def main():
    args = parse()
    if (args.out/'stereo').exists():
        raise FileExistsError(f'{args.out}/stereo already exists. Specify a new --out')
    lib = ct.CDLL(str(HERE/'libmvs.so'))
    report = dict(options=vars(args),timing_seconds=[])
    buf = None
    for i in range(args.runs):
        t = time.perf_counter()
        args.out.mkdir(parents=True,exist_ok=True)
        with ThreadPoolExecutor(min(12,args.threads)) as pool:
            startup = pool.submit(lib.init_device,args.device)
            pending = []
            def on_shape(n,h,w):
                if buf is None or buf[0].shape!=(n,h,w):
                    pending.append(pool.submit(buffers,args,n,h,w))
            inputs,meta,tests = prepare(args,on_shape,lib)
            if pending:
                buf = pending[0].result()
            if startup.result():
                raise RuntimeError('CUDA initialization failed')
            t1 = time.perf_counter()
            d,nrm,cloud,stats,jobs,ready = reconstruct(lib,args,inputs,meta,pool,buf)
            t2 = time.perf_counter()
            save(args,meta,jobs)
        t3 = time.perf_counter()
        if args.fsync:
            flush_maps(args.out,args.threads)
        t4 = time.perf_counter()
        times = dict(fusion_ready_on_gpu=ready-t,prepare=t1-t,compute_overlap_io=t2-t1,write_tail=t3-t2,buffered_total=t3-t,fsync=t4-t3 if args.fsync else 0.,total=t4-t,
                     **stats)
        print(f'Run {i+1}: {len(meta)} images, {len(cloud):,} fused points',flush=True)
        print(json.dumps(times,indent=2),flush=True)
        report['timing_seconds'].append(times)
        if i==args.runs-1:
            labels = buf[3]
            report['recovered_pixels'] = int(np.count_nonzero(labels==1))
            report['planar_pixels'] = int(np.count_nonzero(labels==255))
            report.update(views=len(meta),points=len(cloud),voxel=inputs[-1],
                          resolution_0=[meta[0]['width'],meta[0]['height']],
                          metrics=metrics(meta,d,tests))
        del inputs,d,nrm,cloud
    if args.runs>1:
        report['warm_median_seconds'] = {k:float(np.median([t[k] for t in report['timing_seconds'][1:]])) for k in times}
    print(json.dumps(report['metrics'],indent=2))
    (args.out/'run.json').write_text(json.dumps(report,indent=2,default=str)+'\n')


if __name__=='__main__':
    main()
