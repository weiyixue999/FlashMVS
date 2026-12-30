# Relightable mesh export

```bash
./wishmvs images --relight
```

Give WishMVS overlapping photographs of a static scene. Keep the lighting and zoom steady and move the camera between shots. The directory can contain multiple subfolders. WishMVS preserves relative filenames, skips duplicates and unreadable photos, and samples at most 320 files in natural filename order. It needs at least four distinct overlapping views.

## Output

WishMVS creates `relight/` beside the photo directory. Subsequent runs use `relight-2/`, `relight-3/` and so on. Use `-o PATH` to choose an empty output directory.

| File | What it contains |
| --- | --- |
| `asset.glb` | Editable triangle mesh, UVs, tangents, embedded base color, normal, roughness and occlusion maps, and up to four cameras. |
| `preview.html` | Standalone WebGL 2 viewer with a compact copy of the same mesh. Use the light presets, adjust the sun, or switch to clay to check the geometry. |
| `report.json` | Registered views, skipped files, estimated lighting, mesh coverage, depth completion status and stage timings. |

In Blender, choose **File → Import → glTF 2.0**, add a **Sun** and switch to **Rendered** shading. Rotating the light changes the shadows. Blender is optional. Use `--no-viewer` to skip the HTML file.

## What the flag changes

The default command exports per-view depth, normals, support labels and a fused point cloud. With `--relight`, WishMVS takes a separate high-resolution path from the photos. It estimates cameras with [FlashSfM](../third_party/FlashSfM/UPSTREAM.md), corrects exposure and lens distortion, then runs the shared [stereo kernels](../src/cuda/stereo.cuh) once. The depth and normal maps stay on the GPU for sparse TSDF fusion, mesh simplification, UV layout and texture baking. No existing `dense/` folder is required or read.

Lighting and surface color are ambiguous under one captured lighting condition. The exporter fits directional lighting using mesh visibility and estimates roughness from variation across views. It assumes nonmetallic surfaces and arbitrary scene scale. Original shadows can remain in the base color, and reflections, thin objects and unseen surfaces can produce holes. The warm MVS table on the homepage covers only the default stereo export.

## First run

Use Linux, Python 3.10–3.13 with venv, an NVIDIA GPU, a compatible driver, the CUDA toolkit including nvcc and nvJPEG, GNU make and a C++17 compiler. The tested setup used a 24 GB RTX 4090 and CUDA Toolkit 12.6. Resolution adapts to available memory.

The first run builds native libraries under `build/relight/` and installs optional Python packages in `.venv-relight/`. A compatible CUDA PyTorch installation is reused when visible to that environment. Otherwise the first download can be several gigabytes. Set `PYTHON` to select a base interpreter or `WISHMVS_RELIGHT_PYTHON` to use a prepared interpreter with CUDA PyTorch and [these packages](../scripts/relight/requirements.txt). The dense-only command uses a separate environment.

The optional [Depth Anything V2 Small checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/tree/03876f8651c73a60fe4c2c48294e09fcb6838fcf) is cached under `build/weights/` and checked against a pinned SHA-256. It proposes depths in weakly observed regions. Stereo establishes the scale. A failed download leaves stereo and plane completion available. To retry, run `PYTHONPATH=src python3 -m wishmvs.relight.weights`. Set `WISHMVS_WEIGHTS` to a local directory containing `depth_anything_v2_vits.pth` or to an empty directory to skip downloading and disable this prior.

All photos and reconstruction data stay local. The generated viewer embeds the mesh, textures and Three.js and works offline.
