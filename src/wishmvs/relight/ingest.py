"""Read a real photo directory, independently of the CUDA / torch startup.

The front end gets one virtual sensor size. Cropping uses the principal point
at the image center. Roll is kept in the camera axes for mixed orientations.
"""

import io
import math
import os
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import simplejpeg


def choose(names, cap):
    if len(names) <= cap:
        return list(names)
    return [names[i] for i in np.linspace(0, len(names) - 1, cap).round().astype(int)]


@dataclass(frozen=True)
class Header:
    path: Path
    width: int
    height: int
    orientation: int
    focal_mm: float


def header(p, data):
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            if min(w, h) < 64 or w * h > 100000000 or max(w, h) > 4 * min(w, h):
                return "size or aspect outside supported range"
            try:
                exif = im.getexif()
                o = int(exif.get(274, 1))
                focal = float(exif.get_ifd(34665).get(41989, 0)) if 34665 in exif else 0.0
            except (TypeError, ValueError, KeyError, OverflowError, AttributeError, IndexError):
                o, focal = 1, 0.0
            if o < 1 or o > 8:
                o = 1
            if not 0 < focal < 5000:
                focal = 0.0
            if o in (5, 6, 7, 8):
                w, h = h, w
            return Header(p, w, h, o, focal)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        return "bad header or missing decoder: " + str(e).split(":")[0][:90]


def orient(a, exif):
    if exif == 2:
        return a[:, ::-1]
    if exif == 3:
        return a[::-1, ::-1]
    if exif == 4:
        return a[::-1]
    if exif == 5:
        return a.transpose(1, 0, 2)
    if exif == 6:
        return np.rot90(a, -1)
    if exif == 7:
        return a.transpose(1, 0, 2)[::-1, ::-1]
    if exif == 8:
        return np.rot90(a)
    return a


def decode(info, out, raw):
    """Decode at the smallest sufficient DCT scale, then center crop."""
    import cv2

    try:
        H, W = out.shape[:2]
        rotate = (info.height > info.width) != (H > W)
        th, tw = (W, H) if rotate else (H, W)
        h, w = info.height, info.width
        if raw[:2] == b"\xff\xd8":
            # Avoid materializing the full 20+ MP raster when a smaller
            # libjpeg IDCT preserves all the resolution used by the baker.
            factor = min(1.0, max(tw / w, th / h))
            dh, dw = (w, h) if info.orientation >= 5 else (h, w)
            if (dh, dw) == (H, W) and info.orientation == 1 and not rotate:
                simplejpeg.decode_jpeg(raw, "RGB", buffer=out)
                a = out
            else:
                a = simplejpeg.decode_jpeg(
                    raw, "RGB", min_width=round(dw * factor), min_height=round(dh * factor)
                )
        else:
            a = cv2.imdecode(
                np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
            )
            if a is None:
                from PIL import Image

                with Image.open(io.BytesIO(raw)) as image:
                    a = np.asarray(image.convert("RGB"))
            else:
                a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
        a = orient(a, info.orientation)
        if rotate:
            a = np.rot90(a, -1)
        h, w = a.shape[:2]
        if (h, w) != (H, W):
            scale = min(h / H, w / W)
            sh, sw = max(1, round(scale * H)), max(1, round(scale * W))
            y, x = (h - sh) // 2, (w - sw) // 2
            cv2.resize(
                a[y : y + sh, x : x + sw],
                (W, H),
                dst=out,
                interpolation=cv2.INTER_AREA if scale > 1 else cv2.INTER_LINEAR,
            )
        elif a is not out:
            np.copyto(out, a)
        # Skip exact duplicates on normalized RGB, confirming equality on
        # checksum hits. Never silently drop distinct near-duplicate views.
        thumb = np.ascontiguousarray(out[::13, ::13])
        if np.all(thumb == thumb[0, 0]) and np.all(out == out[0, 0]):
            return "constant image"
        return zlib.crc32(thumb)
    except Exception as e:
        return "decode failed: " + type(e).__name__


def progressive_order(n):
    """A nested temporal sample. Even an early stop spans the whole sequence."""
    if n <= 24:
        return list(range(n))
    seen = set()
    order = []
    step = 16
    while step < n * 2:
        # Bisect each interval, interleaving subdivisions across the sequence.
        count = min(step + 1, n)
        new = [i for i in choose(list(range(n)), count) if i not in seen]
        while new:
            take = new[::4] if len(new) > 12 else new
            order.extend(take)
            seen.update(take)
            new = [i for i in new if i not in seen]
        if count == n:
            break
        step *= 2
    return order


def read_file(p):
    try:
        if p.stat().st_size > 160 * 1024**2:
            return "file exceeds 160 MiB", None
        data = p.read_bytes()
        return header(p, data), data
    except OSError as e:
        return "unreadable image: " + type(e).__name__, None


def read(folder, names, cap=320, max_side=2432, threads=None):
    from collections import deque

    import cv2
    from PIL import Image

    cv2.setNumThreads(1)
    if len(names) < 4:
        raise ValueError("Need at least 4 overlapping photos in the given folder.")
    if any(Path(p).suffix.lower() in (".heic", ".heif") for p in names):
        try:
            import pillow_heif

            pillow_heif.register_heif_opener()
        except ImportError:
            pass
    Image.init()
    skipped = {}
    chosen = choose(names, cap)
    n = len(chosen)
    order = iter(progressive_order(n))
    meta = {}
    loaded = 0
    total_bytes = 0
    jobs = {}
    rgb = None
    threads = threads or min(32, len(os.sched_getaffinity(0)))
    # Keep the queue short on a mechanical drive. Starting all requests
    # together can make every thread wait for seconds on scattered reads.
    waiting = deque()
    pending = []
    window = min(10, threads)
    with ThreadPoolExecutor(max_workers=window) as io_pool, ThreadPoolExecutor(threads) as pool:

        def enqueue():
            i = next(order, None)
            if i is not None:
                waiting.append((i, io_pool.submit(read_file, folder / chosen[i])))

        for _ in range(window):
            enqueue()
        while waiting:
            i, job = waiting.popleft()
            q, raw = job.result()
            loaded += 1
            if raw:
                total_bytes += len(raw)
            if not isinstance(q, Header):
                skipped[chosen[i]] = q
            else:
                pending.append((i, q, raw))
                meta[i] = replace(q, path=Path(chosen[i]))
            enqueue()
            if rgb is None and (len(meta) >= min(12, n) or not waiting):
                if len(meta) < 4:
                    raise ValueError(
                        f"Only {len(meta)} readable headers. Check image dimensions or codecs."
                    )
                first = list(meta.values())
                portrait = sum(h.height > h.width for h in first) > len(first) / 2
                aspect = float(
                    np.median([min(h.height, h.width) / max(h.height, h.width) for h in first])
                )
                native = round(float(np.median([max(h.height, h.width) for h in first])))
                w = min(native, max_side, int(math.sqrt(1.15e9 / (n * aspect))))
                h = round(w * aspect)
                if portrait:
                    w, h = h, w
                rgb = np.empty((n, h, w, 3), np.uint8)
            if rgb is not None:
                for j, info, data in pending:
                    jobs[j] = pool.submit(decode, info, rgb[j], data)
                pending.clear()
        status = {i: job.result() for i, job in jobs.items()}
    seen = {}
    keep = []
    for i in sorted(meta):
        result = status[i]
        name = chosen[i]
        if isinstance(result, str):
            skipped[name] = result
        elif result in seen and np.array_equal(rgb[seen[result]], rgb[i]):
            skipped[name] = "duplicate of " + meta[seen[result]].path.as_posix()
        else:
            seen[result] = i
            keep.append(i)
    if len(keep) < 4:
        raise ValueError("Need at least 4 different, readable, non-flat views of a static subject.")
    if len(keep) < n:
        for dst, src in enumerate(keep):
            if src != dst:
                rgb[dst] = rgb[src]
        rgb = rgb[: len(keep)]
    good = [meta[i] for i in keep]
    selection = "all" if len(names) == len(chosen) else "uniform in natural filename order"
    return (
        rgb,
        good,
        dict(
            found=len(names),
            sampled=loaded,
            decoded=len(good),
            skipped=skipped,
            read_bytes=total_bytes,
            dimensions=[w, h],
            rotated=sum((a.height > a.width) != portrait for a in good),
            source_long_side=native,
            orientations_corrected=sum(q.orientation != 1 for q in good),
            selection=selection,
            unselected=len(names) - loaded,
        ),
    )
