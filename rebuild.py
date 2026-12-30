#!/usr/bin/env python3
"""One-pass reconstruction from photos. See JOINT.md for the timing protocol."""
import json
import time
import copy
import os
from joint.geometry import Clock,torch,np,reconstruct
from joint.config import options,parse
from joint.mesh import mesh
from joint.gaussian import seed,train
from joint.export import Delivery,gaussian_bytes

def config(argv=None):
    from joint.assets import arguments
    p=options()
    p.add_argument('--sh-degree',type=int,choices=[1,3],default=1)
    p.add_argument('--no-export',action='store_true',help='GPU-only benchmark, saves only run.json')
    p.add_argument('--fresh-runs',action='store_true',help='Write each timed run into a new run-NNN subfolder')
    arguments(p)
    a=parse(p,argv)
    if a.fresh_runs and a.no_export:
        p.error('--fresh-runs requires file export')
    if a.viewer and (not a.viewer.is_file() or not a.live or not a.backdrop or a.live_codec!='gpu'):
        p.error('--viewer needs an existing template, --live, --backdrop and --live-codec gpu')
    if a.assets and (a.no_export or a.mesh_format!='both'):
        p.error('--assets requires --mesh-format both and file export')
    if a.asset_dir and not a.assets:
        p.error('--asset-dir requires --assets')
    if a.live and (a.no_export or a.mesh_format=='ply' or not 30000<=a.live_faces<=800000):
        p.error('--live needs GLB export and --live-faces between 30000 and 800000')
    if 'garden' in (a.assets,a.live) and a.table_height!=.75:
        p.error('The calibrated Garden split uses --table-height .75')
    if a.repairs and (not(a.assets or a.live) or 'scene' in (a.assets,a.live)):
        p.error('--repairs only applies to the Garden example')
    if a.backdrop and not (a.live or a.assets):
        p.error('--backdrop requires --live or --assets')
    if a.feature_width and a.feature_width<128:
        p.error('--feature-width must be zero or at least 128')
    if a.max_splats and a.max_splats<50000:
        p.error('--max-splats must be zero or at least 50000')
    if a.table_height is not None and not a.table_height>0:
        p.error('--table-height must be positive')
    if a.save_state and (a.no_export or a.mesh_format!='both'):
        p.error('--save-state requires --mesh-format both and file export')
    for path in (a.out,a.save_state,a.asset_dir):
        if path is not None and path.exists():
            p.error(f'Use a fresh directory: {path}')
    if not (a.runs>=1 and 2<=a.sources<=12 and a.sources<=a.checks<=20 and 1<=a.min_support<=a.checks and
            a.width>=48 and a.fit_width>=48 and 0<=a.extra<=4 and a.recover in (0,1,2) and a.steps>=0 and
            a.threads>=1 and 0<a.ncc<=1 and a.relative>0 and a.reproj>0 and a.component>=2 and
            0<a.pitch and 0<a.radius and 1<=a.tsdf_views<=2048 and a.trunc>0 and a.weight>0 and
            1<=a.mesh_support<=a.checks and 1<=a.seed_support<=a.checks and a.smooth>=0 and
            a.spacing>0 and 0<a.seed_radius<8000*a.spacing and 14<=a.slot_bits<=28 and
            a.sky>=0 and a.sky_radius>0 and a.blur>0 and a.disk_blur>0 and 0<a.alpha<1 and
            0<a.sigma and 0<a.thickness and 0<=a.blend<=1 and a.subsample in (1,2,4) and a.bin_factor>0 and
            0<=a.min_grad<1 and 0<=a.dssim<=1 and a.occlusion>=0):
        p.error("Invalid reconstruction parameters")
    return a

@torch.no_grad()
def build(a,names=None,deliver=True):
    clock=Clock()
    s=reconstruct(a,clock,names)
    surface=mesh(a,s,clock)
    files=Delivery(a.out) if deliver else None
    if files:
        files.geometry(s,surface,a)
        clock.lap('mesh_export_start')
        if a.live:
            from joint.live import Launch
            live=Launch(s,surface,a,files)
            clock.lap('live_start')
    model=seed(a,s,clock)
    train(a,s,model,clock)
    ready=clock.last-clock.start
    if files:
        two,three=gaussian_bytes(model,a.sh_degree)
        clock.lap('pack')
        files.submit('2dgs.ply',two)
        files.submit('3dgs.ply',three)
        clock.lap('d2h_overlap')
        if a.live:
            live.texture(s,files)
            clock.lap('live_bake')
        files.finish()
        clock.lap('write_tail')
    elapsed=clock.last-clock.start
    info=dict(ready=ready,total=elapsed,stages=clock.secs,stereo=s.stereo_times,sfm=s.poses.T,
              photos=s.n,registered=int(s.poses.reg.sum()),landmarks=len(s.poses.X),images=[s.w0,s.h0],
              depth_size=[s.w,s.h],vertices=len(surface.xyz),faces=len(surface.tri),tiles=surface.tiles,
              raw_mesh=surface.raw,gaussians=model.ng,far_field=model.sky,fit_workspace=getattr(model,'work',None))
    if files and a.live:info['uv']=live.report
    return info,s,surface,model

def main():
    a=config()
    if a.live or a.assets:
        import cv2
        cv2.setNumThreads(1)
    a.out.mkdir(parents=True,exist_ok=False)
    reports=[]
    for i in range(a.runs):
        start=time.perf_counter()
        job=copy.copy(a)
        if a.fresh_runs:
            job.out=a.out/f'run-{i+1:03d}'
            job.out.mkdir()
        info,s,surface,model=build(job,deliver=not a.no_export)
        if a.fresh_runs:
            info['folder']=job.out.name
            # Persist the directory entry in addition to fsync of each file
            # and the containing job directory in Delivery.finish.
            fd=os.open(a.out,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
            wall=time.perf_counter()-start
            info['stages']['request_overhead']=wall-info['total']
            info['total']=wall
        print(f"#{i+1}: {info['registered']}/{s.n} photos, {info['faces']:,} faces, {model.ng:,} splats,"
              f" GPU ready {info['ready']:.4f} s, total {info['total']:.4f} s",flush=True)
        print(' '.join(f'{k}={t*1000:.1f}' for k,t in info['stages'].items()),flush=True)
        reports.append(info)
        if i==a.runs-1:
            valid=(s.depth>0).float().mean((1,2))
            stats=dict(valid=float(valid.mean()),min_valid=float(valid.min()),min_depth=float(s.depth[s.depth>0].min()),
                       max_depth=float(s.depth.max()),mesh_pitch=surface.pitch,center=s.center,gaussian_pitch=model.pitch)
        if i<a.runs-1:del model,s,surface
    report=dict(options=vars(a),device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                peak_torch_gib=torch.cuda.max_memory_allocated()/2**30,runs=reports,last=stats)
    if not a.no_export:
        report['bytes']={p.name:p.stat().st_size for p in job.out.iterdir()}
    if a.runs>1:
        warm=reports[1:]
        report['warm']={k:dict(zip(['min','median','p95','max'],np.percentile([row[k] for row in warm],[0,50,95,100]).tolist()),
                               under_1=sum(row[k]<1 for row in warm)) for k in ['ready','total']}
        print(report['warm'])
    def save_report():
        (a.out/'run.json').write_text(json.dumps(report,indent=2,default=str,allow_nan=False)+'\n')
    save_report()
    if a.save_state:
        from joint.baking import save_state
        start=time.perf_counter()
        save_state(a.save_state,s)
        report['save_state_seconds']=time.perf_counter()-start
        save_report()
    if a.assets:
        from joint.assets import deliver
        extra=deliver(s,surface.xyz,surface.tri,surface.color,s.frame,a.asset_dir or job.out/'assets',
                      a.assets=='garden',a.levels,a.repairs,a.backdrop)
        report['additional_assets_seconds']=extra['elapsed']
        save_report()

if __name__=='__main__':
    main()
