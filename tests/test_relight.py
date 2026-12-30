"""CLI checks run without PyTorch. Preview and ingest tests use the optional environment."""

import base64
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np

from wishmvs.config import ROOT
from wishmvs.inputs import output_directory
from wishmvs.relight.cli import parse, photos, run


class RelightTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.images = Path(temp.name) / "photos"
        self.images.mkdir()

    def test_help_without_optional_dependencies(self):
        result = subprocess.run(
            [sys.executable, "-S", "-m", "wishmvs", "images", "--relight", "--help"],
            cwd=ROOT,
            env={"PYTHONPATH": str(ROOT / "src")},
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("GLB", result.stdout)
        self.assertIn("--no-viewer", result.stdout)

    def test_relative_paths_and_order(self):
        names = ["A/2.jpg", "A/12.png", "B/2.jpg", "B/11.TIF"]
        for name in names + ["A/readme.txt", ".cache/hidden.jpg"]:
            path = self.images / name
            path.parent.mkdir(exist_ok=True)
            path.touch()
        self.assertEqual(photos(self.images), names)
        args = parse([str(self.images), "--relight"])
        self.assertFalse(args.no_viewer)
        self.assertEqual(args.images, self.images)

    def test_invalid_inputs_do_not_start_setup(self):
        with patch("wishmvs.relight.cli.prepare_runtime") as setup:
            with self.assertRaisesRegex(ValueError, "four overlapping"):
                run([str(self.images), "--relight"])
            setup.assert_not_called()

    def test_fresh_outputs(self):
        first = output_directory(self.images, None, name="relight")
        self.assertEqual(first, self.images.parent / "relight")
        first.mkdir()
        (first / "asset.glb").write_bytes(b"keep")
        self.assertEqual(
            output_directory(self.images, None, name="relight"), first.with_name("relight-2")
        )
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse([str(self.images), "--relight", "--out", str(first)])
        self.assertEqual((first / "asset.glb").read_bytes(), b"keep")

    @unittest.skipUnless(
        importlib.util.find_spec("simplejpeg") and importlib.util.find_spec("PIL"),
        "optional photo codecs",
    )
    def test_multifolder_decode_and_duplicate_filter(self):
        from PIL import Image

        from wishmvs.relight.ingest import read

        names = ["a/1.png", "a/2.png", "b/1.png", "b/2.png"]
        for index, name in enumerate(names):
            path = self.images / name
            path.parent.mkdir(exist_ok=True)
            pixels = np.random.default_rng(index).integers(0, 256, (72, 96, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(path)
        (self.images / "copy.png").write_bytes((self.images / names[0]).read_bytes())
        (self.images / "bad.png").write_bytes(b"not an image")
        rgb, meta, inputs = read(self.images, photos(self.images))
        self.assertEqual([m.path.as_posix() for m in meta], names)
        self.assertEqual(rgb.shape, (4, 72, 96, 3))
        self.assertEqual(inputs["decoded"], 4)
        self.assertEqual(inputs["skipped"]["copy.png"], "duplicate of a/1.png")
        self.assertIn("bad.png", inputs["skipped"])

    @unittest.skipUnless(importlib.util.find_spec("simplejpeg"), "optional compression package")
    def test_textured_glb_and_offline_preview(self):
        import simplejpeg

        from wishmvs.relight.gltf import GLB
        from wishmvs.relight.preview import page

        glb = self.images.parent / "asset.glb"
        html = glb.with_suffix(".html")
        img = simplejpeg.encode_jpeg(np.full((8, 8, 3), 120, dtype=np.uint8))
        scene = GLB("Smoke test")
        mat = scene.material("Test", img, img, img)
        points = np.eye(3, dtype=np.float32)
        scene.add(
            "Triangle",
            points,
            np.tile([0, 0, 1.0], (3, 1)),
            np.array([[0, 1, 2]]),
            mat,
            uv=points[:, :2],
            limits=None,
            tangent=np.tile([1.0, 0, 0, 1.0], (3, 1)),
        )
        scene.write(glb)
        report = {
            "frame": {"views": []},
            "sfm": {"registered": 4},
            "surface": {"faces": 1},
            "depth": [96, 72],
        }
        page(glb, html, "</script><script>alert(1)</script>", report)
        text = html.read_text()
        self.assertNotIn("<script>alert(1)", text)
        self.assertNotIn("<script src=", text)
        metadata = json.loads(text.split('id="metadata">')[1].split("</script>")[0])
        self.assertEqual(metadata["faces"], 1)
        binary = base64.b64decode(text.split('id="mesh">')[1].split("</script>")[0], validate=True)
        for blob, component in ((glb.read_bytes(), 5126), (binary, 5122)):
            self.assertEqual(blob[:4], b"glTF")
            self.assertEqual(int.from_bytes(blob[8:12], "little"), len(blob))
            header_size = int.from_bytes(blob[12:16], "little")
            doc = json.loads(blob[20 : 20 + header_size])
            material = doc["materials"][0]
            self.assertIn("baseColorTexture", material["pbrMetallicRoughness"])
            self.assertIn("metallicRoughnessTexture", material["pbrMetallicRoughness"])
            self.assertIn("normalTexture", material)
            prim = doc["meshes"][0]["primitives"][0]
            self.assertEqual(doc["accessors"][prim["indices"]]["count"], 3)
            for key in ("TANGENT", "NORMAL", "TEXCOORD_0", "POSITION"):
                attr = doc["accessors"][prim["attributes"][key]]
                self.assertEqual(attr["count"], 3)
                if key == "NORMAL":
                    self.assertEqual(attr["componentType"], component)
                    view = doc["bufferViews"][attr["bufferView"]]
                    self.assertEqual(view.get("byteStride", 12), 8 if component == 5122 else 12)
