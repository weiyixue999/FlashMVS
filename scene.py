"""Read COLMAP / FlashSfM sparse binaries and build depth priors and view graphs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import ctypes as ct
import mmap
import cv2
import numpy as np

V = 20


def rotation(q):
    w,x,y,z = np.array(q, float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def read_views(root):
    cams = {}
    with (root/'cameras.bin').open('rb') as f:
        for _ in range(struct.unpack('<Q', f.read(8))[0]):
            idx,model,w,h = struct.unpack('<iiQQ', f.read(24))
            if model not in range(5):
                raise ValueError(f'Unsupported camera model ID {model}, first run image_undistorter')
            p = np.fromfile(f, '<f8', [3,4,4,5,8][model])
            if model in (0,2,3):
                p = np.r_[p[0],p]
            cams[idx] = (w,h,p)
    with (root/'images.bin').open('rb') as fp:
        buf = mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ)
    views = []
    pos = 8
    for _ in range(struct.unpack_from('<Q', buf)[0]):
        iid,*pose,cid = struct.unpack_from('<i7di', buf, pos)
        pos += 64
        end = buf.find(b'\0',pos)
        name = buf[pos:end].decode('utf8')
        if Path(name).is_absolute() or '..' in Path(name).parts or not name:
            raise ValueError('Invalid image name')
        pos = end+1
        size, = struct.unpack_from('<Q',buf,pos)
        pos += 8
        ids = np.frombuffer(buf,dtype=[('xy','<f8',2),('id','<i8')],count=size,offset=pos)['id']
        pos += 24*size
        R = rotation(pose[:4])
        views.append((name,R,-R.T @ pose[4:],cams[cid],ids[ids>=0]))
    if len({v[0] for v in views}) != len(views):
        raise ValueError('Duplicate image names')
    return sorted(views,key=lambda v:v[0])


def read_model(root):
    return read_views(root),*read_points(root)


def read_points(root,lib=None):
    buf = (root/'points3D.bin').read_bytes()
    total, = struct.unpack_from('<Q',buf)
    pos = 8
    if not 0 < total <= len(buf)//51:
        raise ValueError('No sparse points or truncated points3D.bin')
    if lib is not None:
        ids = np.empty(total,dtype='<i8')
        X = np.empty((total,3),dtype='<f8')
        lib.parse_table.argtypes = [ct.c_char_p,ct.c_size_t,ct.c_size_t,ct.c_void_p,ct.c_void_p]
        if lib.parse_table(buf,len(buf),total,ids.ctypes.data,X.ctypes.data):
            raise ValueError('Truncated points3D.bin')
        order = ids.argsort()
        return ids[order],X[order]
    # Skip the variable-length tracks. Image observations already identify visibility.
    offsets = np.empty(total,dtype=np.int64)
    for i in range(total):
        offsets[i] = pos
        pos += 51 + 8*struct.unpack_from('<Q',buf,pos+43)[0]
    if pos>len(buf):
        raise ValueError('Truncated points3D.bin')
    data = np.frombuffer(buf,np.uint8)[offsets[:,None]+np.arange(32)]
    ids = data[:,:8].copy().view('<i8').ravel()
    X = data[:,8:].copy().view('<f8')
    order = ids.argsort()
    return ids[order],X[order]


def read_image(folder,item,dst):
    name,R,C,(w,h,p),_ = item
    path = folder/name
    img = cv2.imread(str(path),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise FileNotFoundError(path)
    if abs((img.shape[1]/img.shape[0])/(w/h)-1) > .02:
        raise ValueError(f'{name}: aspect ratio differs from sparse model')
    W,H = dst.shape[1],dst.shape[0]
    if img.shape[:2]!=(H,W):
        img = cv2.resize(img,(W,H),interpolation=cv2.INTER_AREA)
    fx,fy,cx,cy = p[:4]*[W/w,H/h,W/w,H/h]
    K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    if np.any(p[4:]):
        tmp = K.copy()
        tmp[:2,2] -= .5  # OpenCV indexes the first pixel at (0,0)
        img = cv2.undistort(img,tmp,np.pad(p[4:],(0,8-len(p))))
    dst[:] = img
    return K


def prepare(args, on_shape=None, lib=None):
    views = read_views(args.sparse)
    n = len(views)
    if not 3<=n<=2048:
        raise ValueError(f'Need 3..2048 registered images, got {n}')
    # A single split by 3D point ID applies to all views. No withheld point is
    # used in a prior, depth range, baseline estimate or the visibility graph.

    wh = []
    for name,R,C,(w,h,p),_ in views:
        scale = min(1.,args.width/max(w,h))
        wh.append([round(w*scale),round(h*scale)])
    W,H = ((np.max(wh,axis=0)+3)//4*4).tolist()
    if min(np.min(wh,axis=0))<32 or n*W*H>=2**30:
        raise ValueError('Check --width. Need both dimensions >=32 and <2^30 total padded pixels')
    if on_shape is not None:
        on_shape(n,H,W)
    imgs = np.zeros((n,H,W,3),np.uint8)
    cams = np.zeros((n,21+V*13),np.float32)
    seeds = np.empty((n,H//4,W//4),np.float32)
    centers = np.array([v[2] for v in views])
    R = np.array([v[1] for v in views])
    cv2.setNumThreads(1)
    def decode(i):
        w,h = wh[i]
        return read_image(args.images,views[i],imgs[i,:h,:w])
    # Overlap compressed image I/O and decoding with the variable-length model.
    with ThreadPoolExecutor(args.threads) as pool:
        jobs = [pool.submit(decode,i) for i in range(n)]
        return finish(args,views,n,wh,W,H,imgs,cams,seeds,centers,R,jobs,lib)


def finish(args,views,n,wh,W,H,imgs,cams,seeds,centers,R,jobs,lib):
    ids,X = read_points(args.sparse,lib)
    test = np.random.default_rng(2026).random(len(X)) < args.holdout
    direct = None
    if ids[0]>=0 and ids[-1]<len(ids)*16:
        direct = np.full(int(ids[-1])+1,-1,np.int32)
        direct[ids] = np.arange(len(ids))
    # Cap visibility matrix cost for large sparse models.
    step = max(1,(len(ids)+32767)//32768)
    vis = np.zeros((n,(len(ids)+step-1)//step),np.float32)
    def process(i):
        w,h = wh[i]
        name,rot,C,_,pid = views[i]
        W0,H0,pm = views[i][3]
        fx,fy,cx,cy = pm[:4]*[w/W0,h/H0,w/W0,h/H0]
        K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
        k = np.searchsorted(ids,pid) if direct is None else direct[pid]
        if (k>=len(ids)).any() or (ids[k]!=pid).any():
            raise ValueError(f'{name}: invalid track ID')
        cam = (X[k]-C) @ rot.T
        ok = (cam[:,2]>0) & np.isfinite(cam).all(1)
        pts = cam[ok]
        k = k[ok]
        proj = pts @ K.T
        uv = proj[:,:2]/proj[:,2:]
        inside = (uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        take = inside & ~test[k]
        hold = inside & test[k]
        depths = pts[take,2]
        if len(depths)<3:
            raise ValueError(f'{name}: fewer than 3 visible training points')
        use = k[take]
        vis[i,use[use%step==0]//step] = 1
        lo,med,hi = np.quantile(depths,[.005,.5,.995])
        fx,fy,cx,cy = K[0,0],K[1,1],K[0,2],K[1,2]
        cams[i,:21] = np.r_[fx,fy,cx,cy,w,h,.65/hi,1.4/lo,0,rot.ravel(),C]
        x,y = (uv[take]/4).astype(int).T
        g = np.zeros_like(seeds[i])
        g[y,x] = 1/np.clip(depths,lo,hi)
        _,labels = cv2.distanceTransformWithLabels((g==0).astype(np.uint8),cv2.DIST_L2,5,
                                                   labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(int(labels.max())+1,np.float32)
        lut[labels[y,x]] = g[y,x]
        seeds[i] = lut[labels]
        return K,med, (uv[hold].astype(np.int32),pts[hold,2])
    with ThreadPoolExecutor(min(args.threads,4)) as pool:
        info = list(pool.map(process,range(n)))
    K,med,eval_points = zip(*info)
    K = np.array(K)
    invK = np.linalg.inv(K)
    med = np.array(med)
    common = cv2.gemm(vis,vis,1,None,0,flags=cv2.GEMM_2_T)
    graph = []
    for i in range(n):
        delta = centers[i]-centers
        # The effective baseline is perpendicular to the central ray.
        baseline = np.linalg.norm(delta @ R[i,:2].T,axis=1)
        ratio = baseline/med[i]
        rank = common[i]*np.minimum(1,ratio/.10)*np.exp(-(ratio/.42)**2)
        rank[baseline < 1e-6*med[i]] = 0
        src = np.argsort(-rank)[:args.check_views]
        src = src[rank[src]>0]
        if len(src)<args.min_views:
            raise ValueError(f'{views[i][0]} has only {len(src)} usable neighbors')
        graph.append(src.tolist())
        cams[i,8] = 1/(K[i,0,0]*np.median(baseline[src[:args.views]]))
        L = cams[i,21:].reshape(V,13)
        L[:,-1] = -1
        for k,j in enumerate(src):
            P = K[j]@R[j]
            L[k,:9] = (P @ R[i].T @ invK[i]).ravel()
            L[k,9:12] = P@delta[j]
            L[k,12] = j
    voxel = args.voxel_px*float(np.median(med/K[:,0,0]))
    origin = np.ascontiguousarray(np.median(centers,axis=0),np.float32)
    meta = [dict(name=v[0],width=w,height=h,K=k.tolist(),R=r.tolist(),C=c.tolist(),
                 neighbors=g) for v,(w,h),k,r,c,g in zip(views,wh,K,R,centers,graph)]
    for job in jobs:
        job.result()
    return (imgs,cams,seeds,origin,voxel),meta,eval_points
