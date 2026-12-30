"""Register a missing camera against existing 3D landmarks.

The original SfM stage already measured the descriptors. Only retain a pose
if independent 2D-to-3D matches constrain it over a useful image footprint.
"""

import cv2
import numpy as np
import torch
from flashsfm.backend import Tracks
from torch.nn import functional as F


def candidates(r, features, i):
    kp, desc, cnt, vote = features
    t = r.tracks
    eligible = torch.as_tensor(r.reg, device=desc.device, dtype=torch.bool)
    order = vote[i].float().masked_fill(~eligible, -1)
    neighbors = order.topk(min(len(order), 32)).indices
    selected = torch.zeros_like(eligible)
    selected[neighbors] = True
    take = torch.where((selected & eligible)[t.img.long()])[0][:32768]
    n = min(12288, int(cnt[i]))
    if n < 15 or len(take) < 15:
        return None
    q = F.normalize(desc[i, :n].float(), dim=1).half()
    lookup = F.normalize(desc.flatten(0, 1)[t.node[take]].float(), dim=1).half()
    scores = []
    for part in lookup.split(2048):
        v, j = (part @ q.T).topk(2, dim=1)
        scores.append(torch.stack((v[:, 0].float(), v[:, 1].float(), j[:, 0].float()), 1))
    a, b, x = torch.cat(scores).T
    ids = t.tid()[take]
    # Multiple observations of one landmark agreeing on the same keypoint
    # are much more useful than a single descriptor match in a repeated motif.
    ok = (a > 0.68) & (1 - a < 0.90 * (1 - b))
    data = torch.stack([x[ok], ids[ok].float(), a[ok], b[ok]], 1).cpu().numpy()
    if len(data) < 10:
        return None
    matches = {}
    for j, p, a, b in data.tolist():
        q = (int(j), int(p))
        score = (a - b) / max(1.0e-6, 1.0 - b)
        best, count = matches.get(q, (-1.0, 0))
        matches[q] = (max(best, score), count + 1)
    pairs = [(u + 0.12 * min(v - 1, 4), j, p) for (j, p), (u, v) in matches.items()]
    pairs.sort(reverse=True)
    picked = []
    seen_k = set()
    seen_x = set()
    for a, j, p in pairs:
        if j in seen_k or p in seen_x:
            continue
        seen_k.add(j)
        seen_x.add(p)
        picked.append((j, p))
    if len(picked) < 10:
        return None
    idx, tracks = np.array(picked[:1200], np.int64).T
    a = torch.as_tensor(idx.copy(), device=kp.device)
    b = torch.as_tensor(tracks.copy(), device=kp.device)
    return kp[i, a, :2].contiguous().cpu().numpy(), r.X[b].cpu().numpy(), a, b


def pose(r, i, xy, X, report):
    f = r.fxy[r.ci[i].long()].cpu().numpy()
    pp = r.pp[i].cpu().numpy()
    K = np.array([[f[0], 0, pp[0]], [0, f[1], pp[1]], [0, 0, 1]], np.float64)
    best = None
    # Use strongest matches first. Relax the descriptor score only if needed.
    for m in sorted(set(min(len(X), v) for v in (54, 220, len(X)))):
        ok, rot, t, inlier = cv2.solvePnPRansac(
            X[:m],
            xy[:m],
            K,
            None,
            iterationsCount=1150,
            reprojectionError=3.1,
            confidence=0.999,
            flags=cv2.SOLVEPNP_AP3P,
        )
        if not ok or len(inlier) < 7:
            continue
        # Re-evaluate the last refinement. An inlier to a provisional
        # camera must pass the same pixel tolerance at the accepted pose.
        for tol in (4.0, 2.6, 2.25, None):
            R = cv2.Rodrigues(rot)[0]
            p = X @ R.T + t.reshape(1, 3)
            proj = p[:, :2] / np.maximum(p[:, 2:], 1.0e-8) * f + pp
            error = np.linalg.norm(proj - xy, axis=1)
            mask = (error < (2.25 if tol is None else tol)) & (p[:, 2] > 0)
            if tol is None or mask.sum() < 7:
                break
            rot, t = cv2.solvePnPRefineLM(X[mask], xy[mask], K, None, rot, t)
        score = mask.sum()
        if score < 7:
            continue
        if best is None or score > best[0]:
            best = (score, rot, t, mask, error)
        if score >= 36:
            break
    if best is None:
        return None
    count, rot, t, mask, error = best
    R = cv2.Rodrigues(rot)[0]
    c = -R.T @ t.reshape(3)
    span = np.ptp(xy[mask], axis=0) / r.size[i]
    med = float(np.median(error[mask]))
    report.update(inliers=int(count), median_px=med, extent=span.tolist())
    if count < 14 or med > 1.55 or min(span) < 0.125 or np.prod(span) < 0.055:
        return None
    if not np.isfinite(c).all():
        return None
    return R, c, mask


def repair(r, features, limit=5):
    if not features or r.tracks.node is None:
        return []
    missing = np.flatnonzero(~np.asarray(r.reg, dtype=bool))
    if not len(missing) or len(missing) > limit or len(r.X) < 130:
        return []
    kp = features[0]
    t = r.tracks
    added = []
    log = []
    for i in missing.tolist():
        entry = dict(name=r.names[i], recovered=False)
        log.append(entry)
        query = candidates(r, features, i)
        if query is None:
            continue
        xy, X, idx, tracks = query
        entry.update(candidates=len(xy))
        result = pose(r, i, xy, X, entry)
        if result is None:
            continue
        R, c, mask = result
        mask = torch.as_tensor(mask, device=kp.device)
        r.R[i] = r.R.new_tensor(R)
        r.c[i] = r.c.new_tensor(c)
        node = i * kp.shape[1] + idx[mask]
        added.append((i, node, tracks[mask]))
        entry.update(recovered=True)
    if added:
        keep = torch.ones_like(t.img, dtype=torch.bool)
        for i, _, _ in added:
            keep &= t.img != i
            r.reg[i] = True
        node = torch.cat([t.node[keep]] + [a[1] for a in added])
        track = torch.cat([t.tid()[keep]] + [a[2] for a in added])
        ln = torch.bincount(track, minlength=t.nt)
        order = ln.argsort(descending=True, stable=True)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=order.device)
        q = torch.argsort(rank[track], stable=True)
        node = node[q]
        new = Tracks(
            (node // kp.shape[1]).int(),
            kp.view(-1, 4)[node, :2].contiguous(),
            ln[order].int(),
            node,
        )
        r.tracks, r.X = new.filter(torch.ones_like(node, dtype=torch.bool), minlen=2, X=r.X[order])
    return log
