"""Small glTF 2.0 writer. One binary chunk, no side files or runtime dependencies."""

import json
import os
import struct
from pathlib import Path

import numpy as np


class GLB:
    def __init__(self, name):
        self.info = dict(
            asset=dict(version="2.0", generator="WishMVS"),
            scene=0,
            scenes=[dict(name=name, nodes=[])],
            nodes=[],
            meshes=[],
            accessors=[],
            materials=[],
            bufferViews=[],
            buffers=[dict(byteLength=0)],
        )
        self.chunks = []
        self.offset = 0

    def chunk(self, data, target=None):
        if isinstance(data, np.ndarray):
            data = memoryview(np.ascontiguousarray(data)).cast("B")
        size = len(data)
        record = dict(buffer=0, byteOffset=self.offset, byteLength=size)
        if target:
            record["target"] = target
        self.chunks.extend([data, b"\0" * (-size % 4)])
        self.offset += size + (-size % 4)
        self.info["bufferViews"].append(record)
        return len(self.info["bufferViews"]) - 1

    def accessor(self, array, kind, typ=5126, bounds=False, normalized=False, limits=None):
        ix = kind == "SCALAR"
        array = np.ascontiguousarray(
            array, {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[typ]
        )
        view = self.chunk(array, 34963 if ix else 34962)
        entry = dict(bufferView=view, componentType=typ, type=kind, count=len(array))
        if bounds:
            a, b = limits if limits is not None else (array.min(0), array.max(0))
            entry.update(min=np.asarray(a).tolist(), max=np.asarray(b).tolist())
        if normalized:
            entry["normalized"] = True
        self.info["accessors"].append(entry)
        return len(self.info["accessors"]) - 1

    def texture(self, name, image, mime):
        desc = dict(name=name, bufferView=self.chunk(image), mimeType=mime)
        self.info.setdefault("images", []).append(desc)
        t = len(self.info["images"]) - 1
        self.info.setdefault(
            "samplers", [dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)]
        )
        self.info.setdefault("textures", []).append(dict(sampler=0, source=t))
        return dict(index=t)

    def material(self, name, image, roughness, normal):
        pbr = dict(
            metallicFactor=0.0,
            roughnessFactor=1.0,
            baseColorTexture=self.texture(name, image, "image/jpeg"),
            metallicRoughnessTexture=self.texture(name + " | Roughness", roughness, "image/jpeg"),
        )
        item = dict(
            name=name,
            doubleSided=True,
            pbrMetallicRoughness=pbr,
            normalTexture=self.texture(name + " | MVS normals", normal, "image/jpeg"),
        )
        self.info["materials"].append(item)
        return len(self.info["materials"]) - 1

    def add(self, name, xyz, normal, tri, material, uv, limits, tangent):
        attrs = {
            "POSITION": self.accessor(xyz, "VEC3", bounds=True, limits=limits),
            "NORMAL": self.accessor(normal, "VEC3"),
            "TANGENT": self.accessor(tangent, "VEC4"),
            "TEXCOORD_0": self.accessor(uv, "VEC2"),
        }
        indices = self.accessor(tri.reshape(-1), "SCALAR", 5125)
        prim = dict(attributes=attrs, indices=indices, material=material, mode=4)
        self.info["meshes"].append(dict(name=name, primitives=[prim]))
        node = dict(name=name, mesh=len(self.info["meshes"]) - 1)
        self.info["nodes"].append(node)
        self.info["scenes"][0]["nodes"].append(len(self.info["nodes"]) - 1)

    def blocks(self):
        self.info["buffers"][0]["byteLength"] = self.offset
        js = json.dumps(
            self.info, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        ).encode()
        js += b" " * (-len(js) % 4)
        return (
            struct.pack("<4sIIII", b"glTF", 2, 28 + len(js) + self.offset, len(js), 0x4E4F534A),
            js,
            struct.pack("<II", self.offset, 0x004E4942),
            *self.chunks,
        )

    def write(self, path, blocks=None):
        with Path(path).open("wb") as fp:
            for chunk in blocks if blocks is not None else self.blocks():
                fp.write(chunk)
            fp.flush()
            os.fsync(fp.fileno())
