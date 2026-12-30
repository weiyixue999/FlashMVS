"""Images -> features -> verified pairs. Everything stays on the GPU."""

import torch, ctypes, time
from .lib import call

DEV = "cuda"


class Timer:
    def __init__(s, on=True):
        s.on = on
        s.t = {}
        s.last = None

    def start(s):
        if s.on:
            torch.cuda.synchronize()
        s.last = time.perf_counter()

    def lap(s, k):
        if s.on:
            torch.cuda.synchronize()
        n = time.perf_counter()
        s.t[k] = s.t.get(k, 0) + n - s.last
        s.last = n


_sift = {}


def sift_ctx(B, W, H, K):
    k = (B, W, H, K)
    if k not in _sift:
        for v in _sift.values():
            call("fs_sift_destroy", v)
        _sift.clear()
        _sift[k] = ctypes.c_void_p(call("fs_sift_create", B, W, H, K, ret=ctypes.c_void_p))
    return _sift[k]


def extract(images, K=4096, B=16, peak=0.02 / 3, edge=10.0, ori=2):
    N, H, W = len(images.names), images.H, images.W
    h = sift_ctx(B, W, H, K)
    kp = torch.zeros(N, K, 4, device=DEV)
    de = torch.zeros(N, K, 128, dtype=torch.uint8, device=DEV)
    cn = torch.zeros(N, dtype=torch.int32, device=DEV)
    sz = torch.from_numpy(images.size).to(DEV, non_blocking=True)
    keep = []
    for i in range(0, N, B):
        g = images.gray(i, min(N, i + B))
        keep.append(g)
        call("fs_sift_run", h, g, sz[i:], g.shape[0], i, kp, de, cn, peak, edge, ori)
        if len(keep) > 4:
            keep.pop(0)
    cn.clamp_(max=K)
    # coarse-to-fine order: the first k rows of an image are its k coarsest (most repeatable) features
    o = torch.argsort(kp[..., 2], dim=1, descending=True)
    kp = torch.gather(kp, 1, o[..., None].expand(-1, -1, 4)).contiguous()
    de = torch.gather(de, 1, o[..., None].expand(-1, -1, 128)).contiguous()
    return kp, de.half().mul_(1 / 512.0), cn


def vote(desc, cnt, k=512, tile=8, ratio=0.8, maxd=0.7):
    """all-pairs preemptive matching with the k coarsest features"""
    N = desc.shape[0]
    d = desc[:, :k]
    c = cnt.clamp(max=k)
    V = torch.zeros(N, N, dtype=torch.int32, device=DEV)
    S = torch.empty(tile * k, tile * k, dtype=torch.half, device=DEV)
    full = d.reshape(N * k, 128)
    for a in range(0, N, tile):
        A = full[a * k : (a + tile) * k]
        for b in range(a, N, tile):
            Bm = full[b * k : (b + tile) * k]
            na, nb = A.shape[0], Bm.shape[0]
            out = S.view(-1)[: na * nb].view(na, nb)
            torch.mm(A, Bm.t(), out=out)
            call("fs_vote", out, k, nb, na // k, nb // k, a, b, N, c, V, ratio, maxd)
    return V + V.t()


def select_pairs(V, k=24, minv=6, always=10):
    N = V.shape[0]
    v, j = V.topk(min(k, N - 1), dim=1)
    M = torch.zeros(N, N, dtype=torch.bool, device=DEV)
    ok = v >= minv
    ok[:, :always] |= v[:, :always] > 0
    M.scatter_(1, j, ok)
    return torch.triu(M | M.t(), 1).nonzero().int().contiguous()


def match(desc, cnt, pairs, K=4096, M=1024, tile=None, ratio=0.8, maxd=0.7):
    P = pairs.shape[0]
    tile = tile or max(1, (4096 * 4096) // (K * K))
    d = desc[:, :K]
    c = cnt.clamp(max=K)
    S = torch.empty(tile, K, K, dtype=torch.half, device=DEV)
    best = torch.empty(tile * K, dtype=torch.int32, device=DEV)
    col = torch.empty_like(best)
    m = torch.zeros(P, M, 2, dtype=torch.int32, device=DEV)
    nm = torch.zeros(P, dtype=torch.int32, device=DEV)
    pl = pairs.long()
    dt = d.transpose(1, 2)
    for p in range(0, P, tile):
        q = pl[p : p + tile]
        n = q.shape[0]
        if tile == 1:
            torch.mm(d[q[0, 0]], dt[q[0, 1]], out=S[0])
        else:
            torch.bmm(d[q[:, 0]], dt[q[:, 1]], out=S[:n])
        call("fs_match", S, K, n, p, pairs, c, best, col, m, nm, M, ratio, maxd)
    return m, nm


def two_view(kp, foc, pp, pairs, m, nm, thr=2.0, hyps=2, sel=None, fscale=1.0, want_inl=True, fsv=None):
    P = pairs.shape[0] if sel is None else sel.shape[0]
    K, M = kp.shape[1], m.shape[1]
    R = torch.empty(P, 3, 3, device=DEV)
    t = torch.empty(P, 3, device=DEV)
    n = torch.empty(P, dtype=torch.int32, device=DEV)
    a = torch.empty(P, device=DEV)
    s = torch.empty(P, device=DEV)
    inl = torch.empty(P, M, dtype=torch.uint8, device=DEV) if want_inl else None
    call(
        "fs_twoview", kp, foc, pp, pairs, m, nm, P, K, M, float(thr), hyps, R, t, n, a, s, inl, sel, float(fscale), fsv
    )
    return R, t, n, a, s, inl
