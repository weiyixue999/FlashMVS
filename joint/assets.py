"""Optional post-process. All outputs use the same photos, poses and depths."""
import json
from pathlib import Path
import os
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import torch
from scipy.spatial import cKDTree
from . import charts, baking
from .frame import basis
from .reduce import reduce
from .proxies import collision

# Relative quality per level. A separate GLB for each level works without
# special extension support in the importing application.
BUDGETS=[(480000,8192),(137000,4096),(43000,2048)]


def arguments(p,offline=False):
    p.add_argument('--assets',choices=['scene','garden'],help='Bake the optional editable GLBs after timed export')
    p.add_argument('--asset-dir',type=Path,help='Use a new output directory for the asset bundle')
    p.add_argument('--levels',type=int,choices=[1,2,3],default=3)
    p.add_argument('--repairs',action='store_true',help='Removable fitted Garden leg ends')
    p.add_argument('--backdrop',action='store_true',help='Separate photographic backdrop for rays missing the surface')
    if offline:return
    p.add_argument('--save-state',type=Path,help='Optional new directory for re-baking with assets.py')
    p.add_argument('--live',choices=['scene','garden'],help='Include diffuse and relightable UV GLB files in the timed path')
    p.add_argument('--live-faces',type=int,default=128000,help='Approximate budget before cleanup and cropping')
    p.add_argument('--live-res',type=int,choices=[1024,2048,3072,4096,6144,8192],default=2048)
    p.add_argument('--scene-name',help='Short title for the offline relighting tool')
    p.add_argument('--viewer',type=Path,help='Compiled relight template. Include standalone HTML in the delivery clock.')
    p.add_argument('--live-codec',choices=['gpu','cpu'],default='gpu')


def deliver(s,x,t,color,frame,output,garden,levels,repairs,backdrop=False):
    start=perf_counter()
    if garden and abs(frame.get('assumed_table_height_m',0)-.75)>1.e-6:
        raise ValueError('Garden example requires --table-height .75')
    output.mkdir(parents=True,exist_ok=False)
    name='Garden' if garden else 'Scene'
    matrix,origin,scale=basis(frame)
    tree=(cKDTree(x.cpu().numpy(),balanced_tree=False,compact_nodes=False),color.cpu().numpy())
    x=((x-x.new_tensor(origin))@x.new_tensor(matrix.T))*scale
    if garden:
        center=[0.,.65,0.]
        radius=2.9
    else:
        center=x.median(0).values.tolist()
        radius=max(float(torch.linalg.vector_norm(x-x.new_tensor(center),dim=1).median()),1.e-7)
    report=dict(source_vertices=len(x),source_faces=len(t),levels=[],profile=name,frame=frame)
    for level,(goal,res) in enumerate(BUDGETS[:levels]):
        a=perf_counter()
        y,tri,passes=reduce(x,t,goal,center,radius,garden)
        reduced=perf_counter()-a
        X,F=charts.clean(y.cpu().numpy(),tri.cpu().numpy(),5)
        print('LOD',level,len(X),len(F),'triangles after cleanup',flush=True)
        suffix=f'_LOD{level}' if level else ''
        with TemporaryDirectory(dir=output,prefix='.charts_') as tmp:
            folder=Path(tmp)/'charts'
            cfg=charts.prepare(X,F,frame,folder,level,res,garden,repairs)
            unwrapped=perf_counter()
            stats=baking.bake(s,tree,folder,output/(name+suffix+'.glb'),
                       detail=output/'Patio.glb' if garden and level==0 else None,
                       relight=output/(name+'_Relight'+suffix+'.glb'),
                       background=output/'Backdrop.glb' if backdrop and level==0 else None)
            if level==0 and garden:
                pieces={q['name']:np.load(folder/q['file'])['X'] for q in cfg['parts'] if q['name'] in ('Table','Vase and flowers')}
                report['collision']=collision(pieces['Table'],pieces['Vase and flowers'],output/'Collision.glb')
            stats.update(total_seconds=perf_counter()-a,simplify_seconds=reduced,passes=passes,
                         prepare_seconds=unwrapped-a,triangles=sum(p['faces'] for p in stats['parts']))
            report['levels'].append(stats)
    for path in output.glob('*.glb'):
        if not (path.stat().st_size>256):raise ValueError(f'Invalid GLB {path.name}')
    fd=os.open(output,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    report['elapsed']=perf_counter()-start
    report['bytes']={p.name:p.stat().st_size for p in sorted(output.glob('*.glb'))}
    (output/'asset_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Editable asset package',round(report['elapsed'],3),'s',flush=True)
    return report
