"""Optional scale calibration for an orbit around a horizontal tabletop."""
import numpy as np

def unit(a):
    n=np.linalg.norm(a)
    if not n>1e-8:raise ValueError("Ambiguous frame")
    return a/n

def frame_geometry(xyz,norm,cams,target_height,scene_depth):
    up=unit(-cams[:,12:15].mean(0))
    for _ in range(4):
        good=norm@up>.97
        if good.sum()<64:
            raise ValueError('No reliable horizontal support; remove --table-height')
        up=unit(norm[good].mean(0))
    y=xyz@up
    valid=(norm@up)>.95
    # Robust peaks of upward-facing surfaces. Restrict search to camera-scale
    # geometry so a few distant outliers cannot change the histogram width.
    def peak(valid):
        hist,edges=np.histogram(y[valid],bins=2400,range=(-1.5*scene_depth,1.5*scene_depth))
        if hist.max()<12:raise ValueError("No dominant plane found")
        j=np.argmax(hist)
        return float((edges[j]+edges[j+1])*.5)
    ground=peak(valid)
    table=peak(valid & (y>ground+.08*scene_depth)&(y<ground+.4*scene_depth))
    height=table-ground
    subset=xyz[valid & (np.abs(y-table)<.03*height)]
    center=np.median(subset,axis=0)
    for _ in range(5):
        near=subset[np.linalg.norm(subset-center,axis=1)<height*1.27]
        if len(near)<40:raise ValueError("Table not found")
        center=near.mean(0)
    origin=center-up*(center@up-ground)
    right=unit(np.cross(up,cams[0,18:21]-center))
    A=np.stack([right,up,np.cross(right,up)])
    return dict(rotation=A.tolist(),origin=origin.tolist(),meters_per_unit=target_height/height,
                assumed_table_height_m=target_height,ground_coordinate=ground,table_coordinate=table)

def level(s,surface,target):
    n=max(1,len(surface.xyz)//150000)
    return frame_geometry(surface.xyz[::n].contiguous().cpu().numpy(),surface.normal[::n].contiguous().cpu().numpy(),
                          s.cams.cpu().numpy(),target,s.distance)

def basis(frame):
    return np.float32(frame['rotation']),np.float32(frame['origin']),frame['meters_per_unit']


def upright(s):
    """Infer Y-up from camera roll, without a metric or object-size prior."""
    r=s.cams[:,9:18].reshape(-1,3,3).cpu().numpy().astype(np.float64)
    right=r[:,0]
    observed=unit(-np.median(r[:,1],axis=0))
    values,vectors=np.linalg.eigh(right.T@right)
    inferred=vectors[:,0]
    if inferred@observed<0:inferred=-inferred
    # A straight trajectory leaves the vertical underdetermined. With
    # sufficient horizontal variation fit the plane of camera right axes.
    conditioned=values[1]>2*values[0]+.001*len(right)
    up=inferred if conditioned and inferred@observed>.57 else observed
    x=unit(right[0]-up*(right[0]@up))
    A=np.stack([x,up,np.cross(x,up)])
    return dict(rotation=A.tolist(),origin=list(s.center),meters_per_unit=3./s.distance,
                unit='arbitrary',alignment='camera roll estimate',nominal_depth=3.)
