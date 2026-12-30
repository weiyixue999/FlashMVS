"""CPU-only checks. The separate wishmvs demo command exercises the CUDA kernels."""

import base64
import csv
import io
import json
import statistics
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np
from benchmarks.run import SCENES, summarize

from wishmvs import backend, formats, scene, synthetic, viewer
from wishmvs.cli import parse_run
from wishmvs.config import Settings
from wishmvs.inputs import _cache_path, output_directory, resolve_album
from wishmvs.validation import metrics, validate

ROOT = Path(__file__).resolve().parents[1]


class OutputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.camera = dict(
            name="images/test.png",
            width=3,
            height=2,
            K=np.eye(3).tolist(),
            R=np.eye(3).tolist(),
            C=[0, 0, 0],
            neighbors=[],
        )
        self.depth = np.array([[2, 0, 1], [2, 2, 1]], dtype=np.float32)
        normals = np.zeros((3, 2, 3), np.float32)
        normals[2] = -(self.depth > 0).astype(np.float32)
        formats.save_maps(self.root, self.camera, self.depth, normals)
        formats.write_json(self.root / "cameras.json", [self.camera])
        points = np.zeros(2, dtype=viewer.POINT)
        points["xyz"][:, 2] = [1, 2]
        points["normal"][:, 2] = -1
        formats.save_cloud(self.root, points)
        labels = np.zeros((1, 4, 4), dtype="u1")
        labels[0, :2, :3] = [[2, 0, 1], [2, 255, 2]]
        np.save(self.root / "provenance.npy", labels)
        report = dict(
            views=1, points=2, planar_pixels=1, recovered_pixels=1, metrics=dict(valid_pixels=5)
        )
        (self.root / "run.json").write_text(json.dumps(report))

    def test_map_layout_and_validation(self):
        path = self.root / "stereo/depth_maps/images/test.png.geometric.bin"
        self.assertEqual(path.read_bytes(), b"3&2&1&" + self.depth.astype("<f4").tobytes())
        np.testing.assert_array_equal(formats.read_map(path), self.depth[None])
        self.assertEqual(validate(self.root)["coverage"], 5 / 6)

    def test_missing_or_inconsistent_maps(self):
        path = self.root / "provenance.npy"
        arr = np.load(path)
        arr[0, 0, 0] = 0
        np.save(path, arr)
        with self.assertRaisesRegex(ValueError, "support mask"):
            validate(self.root)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            validate(self.root)

    def test_truncated_cloud(self):
        path = self.root / "fused.ply"
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "fused.ply"):
            validate(self.root)

    def test_self_contained_viewer(self):
        dest = self.root / "preview.html"
        title = "A & B </script><b>"
        viewer.export(self.root, dest, 1, title=title)
        page = dest.read_text(encoding="utf-8")
        self.assertNotIn(title, page)
        payload = json.loads(page.split('id="dataset">')[1].split("</script>")[0])
        self.assertEqual(payload["title"], title)
        self.assertEqual(payload["count"], 2)
        self.assertEqual(len(base64.b64decode(payload["data"])), 9)
        self.assertNotIn("FONT_DATA_HERE", page)
        with self.assertRaisesRegex(ValueError, "zero-based"):
            viewer.export(self.root, dest, 1, start=1)

    def test_missing_depth_counts_as_failure(self):
        uv = np.array([[0, 0], [1, 0]])
        result = metrics([self.camera], [self.depth], [(uv, np.array([2.0, 2.0]))])["holdout"]
        self.assertEqual(result["valid_within_2pct"], 1.0)
        self.assertEqual(result["all_within_2pct"], 0.5)


class PipelineTests(unittest.TestCase):
    args = ["-i", "images", "-s", "sparse/0", "-o", "output"]

    def test_synthetic_priors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic.create(root)
            model = root / "sparse/0"
            images = root / "images"
            cfg = Settings(images, model, root / "dense", width=383, holdout=0.15, threads=2)
            prepared = scene.prepare(cfg)
            self.assertEqual(prepared.photos.shape, (9, 260, 384, 3))
            self.assertEqual(prepared.seeds.shape, (9, 65, 96))
            self.assertTrue(np.isfinite(prepared.cameras).all() and (prepared.seeds > 0).all())
            self.assertGreater(prepared.voxel, 0)
            self.assertGreater(sum(len(z) for _, z in prepared.heldout), 0)
            for i, m in enumerate(prepared.metadata):
                self.assertNotIn(i, m["neighbors"])
                self.assertEqual(len(m["neighbors"]), 8)

    def test_benchmark_protocol(self):
        args = parse_run(self.args, benchmark=True)
        self.assertTrue(args.fsync)
        self.assertEqual(args.repeat, 5)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_run(self.args + ["--repeat", "0"], benchmark=True)
        report = dict(
            options=dict(fsync=True, repeat=2),
            timing_seconds=[dict(total=2.0), dict(total=1.0)],
            protocol=dict(warmup_runs=1, measured_runs=2, warm_only=False, includes_fsync=True),
        )
        with self.assertRaisesRegex(ValueError, "warm samples"):
            summarize("scene", report, {})

    def test_grid_capacity(self):
        slots = backend.grid_slots(292 * 512 * 344)
        self.assertEqual(slots, 2**25)
        self.assertGreater(slots, 18663846)
        with self.assertRaisesRegex(ValueError, "power of two"):
            Settings(ROOT, ROOT, ROOT, slots=1200)

    def test_published_samples(self):
        bench = ROOT / "benchmarks/data"
        quality = json.loads((bench / "quality.json").read_text())
        for name in ["garden", "mipnerf360"]:
            with (bench / (name + ".csv")).open() as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                times = [float(row[f"warm_{k}_s"]) for k in range(1, 6)]
                self.assertEqual(statistics.median(times), float(row["warm_median_s"]))
                self.assertGreater(min(times), 0.0)
                if row["width"] == "512":
                    q = quality["mipnerf360"][row["scene"]]
                else:
                    q = quality["garden_other_widths"][row["width"]]
                self.assertEqual(int(row["points"]), q["validation"]["ply_vertices"])
                self.assertEqual(int(row["images"]), q["validation"]["nonempty"])
                self.assertAlmostEqual(
                    float(row["coverage_pct"]), q["validation"]["coverage"] * 100, places=4
                )
                self.assertAlmostEqual(
                    float(row["within_2pct"]),
                    q["metrics"]["holdout"]["all_within_2pct"] * 100,
                    places=4,
                )
            if name == "mipnerf360":
                self.assertCountEqual([r["scene"] for r in rows], SCENES)

    def test_single_command(self):
        args = parse_run(["photos"])
        self.assertEqual(args.images, Path.cwd() / "photos")
        self.assertIsNone(args.sparse)
        self.assertIsNone(args.out)
        self.assertEqual(args.width, 512)
        self.assertEqual(args.repeat, 0)
        self.assertFalse(args.no_viewer)

    def test_automatic_model_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic.create(root)
            images = root / "images"
            model = root / "sparse/0"
            self.assertEqual(resolve_album(images, None, 0, 2).sparse, model)
            names = sorted(p.name for p in images.iterdir())
            key = _cache_path(images, names)
            key.parent.mkdir()
            model.rename(key)
            self.assertEqual(resolve_album(images, None, 0, 2).source, "cached")
            self.assertEqual(key.parent, root / ".wishmvs")
            key.parent.rename(root / ".flashmvs")
            legacy = resolve_album(images, None, 0, 2)
            self.assertEqual(legacy.source, "cached")
            self.assertEqual(legacy.sparse, root / ".flashmvs" / key.name)
            photo = images / names[0]
            photo.write_bytes(b"changed")
            self.assertNotEqual(key, _cache_path(images, names))

    def test_repeated_invocations_preserve_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            first = output_directory(images, None)
            self.assertEqual(first, root / "dense")
            first.mkdir()
            (first / "existing").write_text("keep")
            self.assertEqual(output_directory(images, None), root / "dense-2")
            with self.assertRaises(FileExistsError):
                output_directory(images, first)

    def test_readme_table_matches_measurements(self):
        readme = (ROOT / "README.md").read_text()
        with (ROOT / "benchmarks/data/mipnerf360.csv").open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            expected = f"| {row['scene'].capitalize()} | {row['images']} | {float(row['warm_median_s']):.3f} s |"
            self.assertIn(expected, readme)
        self.assertIn(
            f"**{statistics.mean(float(r['warm_median_s']) for r in rows):.3f} s**", readme
        )


if __name__ == "__main__":
    unittest.main()
