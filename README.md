# WishMVS: Wishing Is All You Need

Done by GPT-Astra, no paper, just a wish.

## Inference

```bash
./wishmvs images
```

`images` is the path to a folder of overlapping photos of one scene. Photos can be spread across multiple subfolders.

**[Relightable 3D asset export](docs/relighting.md)** *(under exploration)*

```bash
./wishmvs images --relight
```

Open `relight/asset.glb` in Blender or `relight/preview.html` in a browser. The first run sets up the optional dependencies.

[Garden video (3× speed, 1080p MP4)](https://github.com/weiyixue999/WishMVS/raw/refs/heads/main/docs/garden-relighting-3x.mp4)

<a href="https://github.com/weiyixue999/WishMVS/raw/refs/heads/main/docs/garden-relighting-3x.mp4">
  <picture>
    <source media="(prefers-reduced-motion: no-preference)" type="image/avif" srcset="docs/garden-relighting-3x.avif">
    <img src="docs/garden-relighting.jpg" width="100%" alt="Garden relighting demo. As the sun moves, the vase casts a moving shadow across the table.">
  </picture>
</a>

## Result

![Garden, 185 views. Depth-tested projection of the fused point cloud, inverse depth and camera-space normals.](docs/garden.jpg)

## Warm MVS time

[Mip-NeRF 360](https://jonbarron.info/mipnerf360/) · Single RTX 4090 · 512 px long edge

| Scene | Images | [Warm MVS](benchmarks/data/mipnerf360.csv) |
|:------|-------:|---------:|
| Bicycle | 194 | 0.638 s |
| Bonsai | 292 | 1.467 s |
| Counter | 240 | 0.933 s |
| Flowers | 173 | 0.530 s |
| Garden | 185 | 0.617 s |
| Kitchen | 279 | 0.946 s |
| Room | 311 | 1.117 s |
| Stump | 125 | 0.461 s |
| Treehill | 141 | 0.572 s |
| **Mean per scene** | | **0.809 s** |

Each time is the median of five warm runs with 15% of sparse tracks held out. Timing includes image decoding, stereo, fusion and disk sync. It excludes camera estimation and HTML preview.
