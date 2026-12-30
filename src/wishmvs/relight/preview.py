"""Produce a compact preview from our own single-atlas scene GLBs.

Keep the original full-resolution files for editors. Position and triangle
buffers are byte identical. Quantize tangent frames and UVs for the browser,
and ask libjpeg for a smaller IDCT when decoding large texture atlases.
"""

import json
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import simplejpeg


class SingleScene:
    def __init__(self, path):
        data = memoryview(path.read_bytes())
        magic, ver, total, size, tag = struct.unpack_from("<4s4I", data)
        if (magic, ver, total, tag) != (b"glTF", 2, len(data), 0x4E4F534A):
            raise ValueError("Expected a glTF 2.0 binary")
        self.doc = json.loads(bytes(data[20 : 20 + size]))
        self.body = data[28 + size :]
        if len(self.doc["meshes"]) != 1 or len(self.doc["meshes"][0]["primitives"]) != 1:
            raise ValueError("A web preview requires a single UV atlas")
        self.prim = self.doc["meshes"][0]["primitives"][0]
        self.views = self.doc["bufferViews"]
        if any(v.get("byteStride") or v.get("buffer", 0) != 0 for v in self.views):
            raise ValueError("Expected separate, tightly packed vertex streams")
        self.parts = []
        for v in self.views:
            start = v.get("byteOffset", 0)
            a = self.body[start : start + v["byteLength"]]
            if len(a) != v["byteLength"]:
                raise ValueError("Invalid bufferView")
            self.parts.append(a)

    def attr(self, key):
        i = self.prim["indices"] if key == "indices" else self.prim["attributes"][key]
        return self.doc["accessors"][i]

    def texture(self, item, limit):
        if item["mimeType"] != "image/jpeg":
            raise ValueError("The compact viewer needs JPEG atlases")
        src = bytes(self.parts[item["bufferView"]])
        h, w, *_ = simplejpeg.decode_jpeg_header(src)
        if min(h, w) <= limit:
            return src
        if h != w or h % limit:
            raise ValueError("Expected square power-of-two UV textures")
        mip = simplejpeg.decode_jpeg(src, min_height=limit, min_width=limit)
        if mip.shape != (limit, limit, 3):
            raise ValueError(f"Unexpected mip dimensions {mip.shape}")
        return simplejpeg.encode_jpeg(mip, quality=94, colorsubsampling="444")

    def quantize(self):
        for key, n in [("TEXCOORD_0", 2), ("NORMAL", 3), ("TANGENT", 4)]:
            if key not in self.prim["attributes"]:
                continue
            a = self.attr(key)
            k = a["bufferView"]
            if a["componentType"] != 5126 or a.get("byteOffset"):
                raise ValueError("Expected float32 UV and tangent streams")
            src = np.frombuffer(self.parts[k], "<f4").reshape(a["count"], n)
            if not np.isfinite(src).all():
                raise ValueError("Nonfinite vertex attribute")
            if n == 2:
                if src.min() < 0 or src.max() > 1:
                    raise ValueError("Atlas coordinates out of bounds")
                dst = np.rint(65535.0 * src).astype("<u2")
                a.update(componentType=5123, normalized=True)
            else:
                # glTF attributes are aligned to four bytes, including VEC3.
                dst = np.zeros((len(src), 4), "<i2")
                dst[:, :n] = np.rint(32767.0 * np.clip(src, -1, 1)).astype("<i2")
                a.update(componentType=5122, normalized=True)
                if n == 3:
                    self.views[k]["byteStride"] = 8
                for prop in ("extensionsUsed", "extensionsRequired"):
                    entries = self.doc.setdefault(prop, [])
                    if "KHR_mesh_quantization" not in entries:
                        entries.append("KHR_mesh_quantization")
            self.parts[k] = memoryview(dst).cast("B")

    def blocks(self):
        chunks = []
        offset = 0
        for view, part in zip(self.views, self.parts):
            view.update(byteOffset=offset, byteLength=len(part))
            pad = b"\0" * (-len(part) % 4)
            chunks.extend((part, pad))
            offset += len(part) + len(pad)
        self.doc["buffers"][0]["byteLength"] = offset
        text = json.dumps(
            self.doc, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        ).encode()
        text += b" " * (-len(text) % 4)
        head = struct.pack("<4s4I", b"glTF", 2, 28 + len(text) + offset, len(text), 0x4E4F534A)
        return (head, text, struct.pack("<2I", offset, 0x004E4942), *chunks)


def compact(src, width=4096):
    lit = SingleScene(src)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [
            (item["bufferView"], pool.submit(lit.texture, item, width // 2 if i == 1 else width))
            for i, item in enumerate(lit.doc["images"])
        ]
        lit.quantize()
        for idx, j in jobs:
            lit.parts[idx] = j.result()
    return lit.blocks()


def page(glb, destination, title, result):
    """Stream the compact GLB into one offline document without duplicating the mesh."""
    from pathlib import Path

    try:
        from pybase64 import b64encode
    except ImportError:
        from base64 import b64encode
    from ..config import ROOT

    frontend = Path(__file__).with_name("web")
    vendor = ROOT / "third_party/three"
    metadata = dict(
        title=title,
        cameras=result["frame"]["views"],
        views=result["sfm"]["registered"],
        faces=result["surface"]["faces"],
        aspect=result["depth"][0] / result["depth"][1],
    )
    # Escape HTML end tags even when a photo folder contains untrusted text.
    state = json.dumps(metadata, allow_nan=False, ensure_ascii=True).replace("<", r"\u003c")
    header, footer = (frontend / "index.html").read_text().split("__ASSET__")
    header = header.replace("/* STYLE */", (frontend / "style.css").read_text())
    header = header.replace(
        "<!-- MARK -->", (frontend.parents[1] / "frontend/mark.svg").read_text()
    )
    header = header.replace("__METADATA__", state)
    license_text = (vendor / "LICENSE").read_text()
    library = "/*\n" + license_text + "\n*/\n" + (vendor / "three.min.js").read_text()
    footer = footer.replace("/* THREE */", library).replace(
        "/* APP */", (frontend / "viewer.js").read_text()
    )
    with destination.open("wb") as handle:
        handle.write(header.encode("utf-8"))
        # A single base64 stream requires three-byte boundaries across GLB chunks.
        tail = b""
        for block in compact(glb):
            view = memoryview(block).cast("B")
            if tail:
                n = min(3 - len(tail), len(view))
                tail += bytes(view[:n])
                view = view[n:]
                if len(tail) < 3:
                    continue
                handle.write(b64encode(tail))
                tail = b""
            stop = len(view) // 3 * 3
            handle.write(b64encode(view[:stop]))
            tail = bytes(view[stop:])
        handle.write(b64encode(tail))
        handle.write(footer.encode("utf-8"))
