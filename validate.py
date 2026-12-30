"""Read back every map, verify mask/geometry, and optionally score dense ground truth."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
from run import read_map


def validate(root,gt=None):
    meta = json.loads((root/'cameras.json').read_text())
    report = json.loads((root/'run.json').read_text())
    source = np.load(root/'provenance.npy',mmap_mode='r') if (root/'provenance.npy').exists() else None
    def frame(item):
        i,v = item
        name = v['name']+'.geometric.bin'
        d = read_map(root/'stereo/depth_maps'/name)
        n = read_map(root/'stereo/normal_maps'/name)
        w,h = v['width'],v['height']
        assert d.shape==(1,h,w) and n.shape==(3,h,w)
        assert np.isfinite(d).all() and np.isfinite(n).all() and np.min(d)>=0
        d = d[0]
        valid = d>0
        if source is not None:
            label = source[i,:h,:w]
            assert np.array_equal(valid,label>0)
            assert ((label<=20)|(label==255)).all()
        norm2 = (n*n).sum(0)
        assert np.all(np.abs(norm2-valid)<1e-4), name
        K = np.array(v['K'])
        x = (np.arange(w,dtype=np.float32)+.5-K[0,2])/K[0,0]
        y = (np.arange(h,dtype=np.float32)+.5-K[1,2])/K[1,1]
        assert np.max(n[0]*x[None]+n[1]*y[:,None]+n[2])<=1e-4, name
        if gt:
            data = np.load(gt/(v['name']+'.npz'))
            dz = np.abs(d[valid]/data['depth'][valid]-1)
            dot = (n*data['normal']).sum(0)[valid]
            angle = np.rad2deg(np.arccos(np.clip(dot,-1,1)))
            return valid.sum(),d.size,dz,angle
        return valid.sum(),d.size
    with ThreadPoolExecutor(6) as pool:
        vals = list(pool.map(frame,enumerate(meta)))
    count = sum(int(row[0]) for row in vals)
    assert count==report['metrics']['valid_pixels'] and len(meta)==report['views']
    with (root/'fused.ply').open('rb') as f:
        header = f.read(1024).split(b'end_header\n',1)[0]
        assert b'format binary_little_endian' in header
        size = int(header.split(b'element vertex ')[1].split()[0])
        start = len(header)+len(b'end_header\n')
        f.seek(0,2)
        assert f.tell()==start+size*27 and size==report['points']
        f.seek(start)
        for i in range(0,size,250000):
            arr = np.fromfile(f,dtype=[('pos','<f4',3),('n','<f4',3),('color','u1',3)],count=250000)
            assert np.isfinite(arr['pos']).all()
            assert np.all(np.abs((arr['n']**2).sum(1)-1)<1e-4)
    out = dict(depth_files=len(meta),normal_files=len(meta),nonempty=sum(int(x[0]>0) for x in vals),
               valid_pixels=count,coverage=count/sum(x[1] for x in vals),ply_vertices=size)
    if source is not None:
        out['planar_pixels'] = int(np.count_nonzero(source==255))
        out['recovered_pixels'] = int(np.count_nonzero(source==1))
        assert out['planar_pixels']==report['planar_pixels']
        assert out['recovered_pixels']==report['recovered_pixels']
    if gt:
        e = np.concatenate([x[2] for x in vals])
        a = np.concatenate([x[3] for x in vals])
        out.update(median_abs_rel=np.median(e).item(),p90_abs_rel=float(np.percentile(e,90)),
                   median_normal_deg=np.median(a).item(),p90_normal_deg=float(np.percentile(a,90)),
                   valid_within_2pct=float(np.mean(e<=.02)))
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--gt',type=Path)
    a = p.parse_args()
    print(json.dumps(validate(a.out,a.gt),indent=2))
