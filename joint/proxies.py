"""Small convex proxies for Garden, in the same Y-up frame as the asset."""
import numpy as np
from .charts import normals
from .gltf import GLB


def outline(radius, sides):
    t=np.arange(sides)*2*np.pi/sides
    return radius*np.stack([np.cos(t),np.sin(t)],axis=1)


def box(length,width,angle):
    u=np.array([np.cos(angle),np.sin(angle)])
    v=np.array([-u[1],u[0]])
    a,b=u*(length/2),v*(width/2)
    return np.array([-a-b,a-b,a+b,-a+b])


def prism(base,y0,y1,center):
    """Closed convex prism from a CCW polygon in the XZ plane."""
    n=len(base)
    x,z=base.T
    vertices=np.float32([[a+center[0],y,b+center[1]] for y in (y0,y1) for a,b in zip(x,z)])
    faces=[]
    for i in range(1,n-1):
        faces.extend([(0,i,i+1),(n,n+i+1,n+i)])
    for i in range(n):
        j=(i+1)%n
        faces.extend([(i,i+n,j+n),(i,j+n,j)])
    return vertices,np.uint32(faces)


def layout(x):
    y=x[:,1]
    z=x[:,[0,2]]
    r=np.linalg.norm(z,axis=1)
    # The sample is an orbit around a circular table with perpendicular feet.
    ring=z[(np.abs(y-.75)<.021)&(r>.68)&(r<.9)]
    if len(ring)<12:raise ValueError('Garden calibration failed, no rim')
    o=np.zeros(2)
    for _ in range(5):
        a=np.arctan2(ring[:,1]-o[1],ring[:,0]-o[0])
        seg=np.floor((a+np.pi)*64/np.pi).astype(int)%128
        d=np.linalg.norm(ring-o,axis=1)
        rim=[ring[seg==i][np.argmax(d[seg==i])] for i in range(128) if (seg==i).any()]
        p=np.array(rim)
        p=p[np.abs(np.linalg.norm(p-o,axis=1)-np.median(np.linalg.norm(p-o,axis=1)))<.036]
        q=np.column_stack([2*p,np.ones(len(p))])
        o=np.linalg.lstsq(q,(p*p).sum(1),rcond=None)[0][:2]
    radius=np.median(np.linalg.norm(p-o,axis=1))
    pts=z[(y>.23)&(y<.53)&(r>.4)&(r<.69)]-o
    if len(pts)<16:raise ValueError('Garden calibration failed, no legs')
    ang=np.arctan2(pts[:,1],pts[:,0])
    theta=np.angle(np.exp(4j*ang).mean())/4
    legs=[]
    for j in range(4):
        a=theta+j*np.pi/2
        pick=np.cos(ang-a)>.97
        if pick.sum()<4:raise ValueError('Garden calibration failed, partial leg')
        loc=np.percentile(pts[pick],[4,96],axis=0).mean(0)+o
        legs.append(loc)
    return o,radius,theta,legs


def collision(table,vase,out):
    o,radius,angle,legs=layout(table)
    glb=GLB('Garden collision proxies')
    mat=glb.material('Proxy',unlit=False)
    glb.info['materials'][mat]['pbrMetallicRoughness']['baseColorFactor']=[.11,.52,.44,1.]
    count=0
    def add(name,rim,low,high,center):
        nonlocal count
        x,t=prism(rim,low,high,center)
        count+=len(t)
        glb.add('COL_'+name,x,normals(x,t),t,mat,origin=np.float32([center[0],low,center[1]]))
    add('Patio',outline(2.2,32),-.07,0.,np.zeros(2))
    add('Table',outline(radius,32),.719,.75,o)
    for i,c in enumerate(legs):
        add(f'Leg_{i+1}',box(.070,.064,angle+i*np.pi/2),.055,.72,c)
    for k in range(2):
        add(f'Foot_{k+1}',box(1.36,.073,angle+k*np.pi/2),0.,.066,o)
    body=vase[vase[:,1]<1.0][:,[0,2]]
    loc=np.percentile(body,[2,98],axis=0).mean(0)
    size=np.percentile(np.linalg.norm(body-loc,axis=1),95)
    add('Vase',outline(size,14),.75,float(np.percentile(vase[:,1],98)),loc)
    glb.write(out)
    return dict(table_center_xz=o.tolist(),table_radius_m=float(radius),leg_centers_xz=np.array(legs).tolist(),
                orientation_rad=float(angle),triangles=count,parts=len(glb.info['nodes']))


def leg_ends(table):
    """Removable inserts for the unobserved top ends of the Garden legs.

    Fit each cross-section from the middle of that leg. Matching color samples
    are queried 22 cm lower. These surfaces are never part of the raw mesh.
    """
    _,_,angle,legs=layout(table)
    all_x=[];all_f=[]
    for k,c in enumerate(legs):
        a=angle+k*np.pi/2
        basis=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        delta=table[:,[0,2]]-c
        ok=(np.linalg.norm(delta,axis=1)<.085)&(table[:,1]>.36)&(table[:,1]<.56)
        q=delta[ok]@basis
        lo,hi=np.percentile(q,[3,97],axis=0)
        w,d=np.clip((hi-lo)*.84,.043,.061)
        center=c+((hi+lo)*.5)@basis.T
        x,f=prism(box(w,d,a),.497,.733,center)
        all_f.append(np.int32(f)+len(all_x)*8)
        all_x.append(x)
    xyz=np.vstack(all_x);faces=np.vstack(all_f)
    # Separate flat face normals for the planar sides of the fitted inserts.
    x=xyz[faces.ravel()]
    f=np.arange(len(x),dtype=np.int32).reshape(-1,3)
    return x,f
