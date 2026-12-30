# FlashMVS

CUDA multi-view stereo for calibrated photos. Read a COLMAP-compatible sparse model and export per-view depth, normals, support labels and a fused RGB point cloud.

从已注册的照片和 COLMAP 稀疏模型，生成每个视角的 **float32 深度图、相机法线、深度来源标签**，再融合为带 RGB 和世界坐标系法线的 PLY。使用单卡 CUDA、经典几何和多视图 PatchMatch。算法本身无需训练、权重、PyTorch 或 COLMAP 可执行文件。

**实测建议**　对 [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) 的 Garden 全部 185 张照片，优先亚秒响应可用 512 长边。常驻进程推荐 640。768 能保留更多细节，部分轮次落盘超过 1 秒。不同数据、机器与文件系统需重新测量。

## 和 FlashSfM 的稠密补点有什么区别

[FlashSfM](https://github.com/harryzhangzhx/FlashSfM) 可以提供相机内外参和稀疏点。它还提供一个独立的可选补点模块。两种实现都用相邻照片的局部相关性寻找深度，下面仅比较相机已经求好之后的步骤。

| | FlashSfM 的 [dense.py](https://github.com/harryzhangzhx/FlashSfM/blob/eefa597536ebf11c272cc613cd42bde6b11905ae/flashsfm/dense.py) 和 [dense.cu](https://github.com/harryzhangzhx/FlashSfM/blob/eefa597536ebf11c272cc613cd42bde6b11905ae/csrc/dense.cu) | FlashMVS 的 [mvs.cu](src/mvs.cu) |
|---|---|---|
| 搜索位置 | 在选定视图中抽样像素 | 在每张已注册照片的目标分辨率上逐像素搜索 |
| 搜索变量 | 从附近 8 个稀疏点确定范围，默认试 24 个逆深度，再局部细化 | 联合估计逆深度和两个方向的斜率，从四分之一到原目标尺寸传播局部平面 |
| 筛选方式 | 默认最多 4 个邻图，取最高两个相关性分数的平均值并按阈值筛选 | 默认最多 6 个邻图做匹配，再用最多 20 个邻图检查深度和双向投影，默认要求至少 2 个支持视图 |
| 最终结果 | 现有稀疏点和新增的彩色点，函数默认最多增加 10 万个 | 逐视图深度、法线、来源标签和经过体素融合的彩色点云 |

可以直接把 FlashSfM 的 `write_colmap` 导出结果交给 FlashMVS，跳过可选补点。FlashMVS 不需要重新估计相机。点的数量、像素覆盖率和几何精度是不同指标。下文的计时只覆盖 FlashMVS，尚未对这两种稠密算法做同条件速度或精度测试。

## 运行

Linux，NVIDIA GPU，CUDA Toolkit，Python 3.10+。实测用 CUDA 12.6、GCC 11、Python 3.13、NumPy 2.5、OpenCV 5。默认编译 sm_89。其他架构可设置 `CUDA_ARCH`，也可用 `NVCC` 指定工具链。

```bash
python3 -m pip install -r requirements.txt
bash build.sh

python3 run.py --images /path/to/images --sparse /path/to/sparse/0 \
    --out results/scene --width 640 --threads 40 --fsync

python3 validate.py results/scene
python3 viewer.py results/scene inspect.html
```

- 输入目录中应有 `cameras.bin`、`images.bin`、`points3D.bin`。也支持 [FlashSfM 的 write_colmap](https://github.com/harryzhangzhx/FlashSfM/blob/main/flashsfm/export.py) 导出的模型。照片相对路径和朝向需与模型一致。可用等比例缩放的图像。
- `--width` 指输出长边，默认 768。以上限与相机原始尺寸中的较小者为准。若提供了更小的照片，请指定匹配的长边，以免上采样。支持 SIMPLE_PINHOLE、PINHOLE、SIMPLE_RADIAL、RADIAL 和 OPENCV。后端按针孔模型计算，输入带径向等畸变时会先用 OpenCV 校正。其他模型建议先跑 COLMAP image_undistorter。
- 每次请使用新目录。可用 `CUDA_VISIBLE_DEVICES=1` 选卡。默认启用至多 32 个解码线程，按 CPU 核心数酌情调节。每张图至少需要 3 个有效训练点和足够的共视邻居。对重叠不足的输入会报错。
- 在浏览器打开生成的 `inspect.html` 即可切换相机、旋转点云和查看深度来源。交互点云最多随机抽样 140 万点，`--points` 可调整。显示用图经过编码，原始数值请从二进制文件读取。[静态预览](preview.py) 也可用 `python3 preview.py results/scene preview.png --index 0` 生成。查看器内嵌的 Noto Sans SC 字形子集采用 [SIL OFL 1.1](FONT-LICENSE.txt)。

## 性能实测

使用官方 `garden/images_4` 全部 185 张 JPEG 和随数据提供的 `sparse/0`，输入照片实际尺寸 1297×840。单张 GeForce RTX 4090，设备报告约 48 GiB 显存。主机为 Xeon Platinum 8473C，解码使用 40 个线程。每轮都重新读图、读取模型、做 MVS 和写出所有结果。测试期间未清空文件系统缓存。

| 长边 | 首轮含同步落盘 | 热运行 GPU 结果就绪 | 热运行含同步落盘 | 热运行小于 1 s | 有效像素 | 融合点 |
|---|---:|---:|---:|---:|---:|---:|
| [512 × 332](benchmarks/final_512.json) | **0.728 s** | 0.370 s | **0.535 s** | 5 / 5 | 97.20% | 3,460,371 |
| [640 × 415](benchmarks/final_640.json) | 1.228 s | 0.417 s | **0.670 s** | 7 / 7 | 97.28% | 5,701,338 |
| [768 × 498](benchmarks/final_768.json) | 1.254 s | 0.487 s | **0.878 s** | 5 / 6 | 97.27% | 8,659,292 |
| [1297 × 840](benchmarks/final_1297.json) | 4.092 s | 0.933 s | 2.588 s | 0 / 3 | 96.87% | 29,863,070 |

热运行取首轮之后的中位数。GPU 就绪从读模型前开始，计到所有深度、法线、来源标签和融合点云已算完并同步的内部时间点，尚需回传和写盘。完整总时长另含这些工作，并对每个深度、法线、来源、相机及点云文件执行 fsync。分块导出和 GPU 回传重叠。计时不含启动 Python、导入模块、编译、SfM、末尾统计及预览。首轮包含 CUDA 初始化，和预处理并行。未承诺冷盘或任何输入都低于 1 秒。高分辨率输出超过 4 GB，写入吞吐会影响很大。

```bash
# GARDEN 指向含 images_4 和 sparse/0 的目录
for pair in 512,6 640,8 768,7 1297,4; do
    side=${pair%,*}
    python3 run.py --images "$GARDEN/images_4" --sparse "$GARDEN/sparse/0" \
        --out "results/garden_$side" --width "$side" --threads 40 \
        --holdout 0.15 --runs "${pair#*,}" --fsync
    python3 validate.py "results/garden_$side"
done
```

首版 768 的 [热运行中位数](benchmarks/garden_768.json) 为 1.162 s，有效像素 81.63%。[第一轮优化](benchmarks/iteration1_768.json) 先让照片解码和轨迹解析并行，之后拓展几何验证范围、增加空洞恢复和来源标注，再将融合点云与分块深度图提前送入写盘队列。最终版有效率的提升主要来自跨视图检查。768 的 70,755,840 个像素中有 58,913 个来自平面推算，占约 0.083%。参见[回读记录](benchmarks/final_768_check.json)。早期日志中 `garden_*` 的名称保留用于对照，最终四档为 `final_*`。

## 与 COLMAP 的质量对照

真实场景用固定的 24 张 Garden 子集，按文件名排序后取零基索引 30、32、…、76。分辨率均为 768×498，使用相同输入、内参和位姿。设置 `--holdout 0.15` 时按三维点 ID 排序，用种子 2026 留出约 15% 的点及其在所有视图的观测。留出点不参与本程序的选图、深度范围或初始化，也从 COLMAP 输入模型移除。对 12,349 个留出观测，先用相机和三维位置计算参考 Z 及像素，再读取该像素的预测。

| 配置 | 全图非零覆盖率 | 有效抽检点绝对相对误差中位数 | 有效抽检点 P90 | 全部抽检点中误差 ≤2%，无效算失败 |
|---|---:|---:|---:|---:|
| [COLMAP 4.2.1](benchmarks/colmap_garden24.json) | 85.14% | 0.167% | 0.680% | 94.06% |
| [FlashMVS 默认](benchmarks/garden24.json) | 83.31% | 0.139% | 0.535% | 94.74% |
| [FlashMVS 加强匹配](benchmarks/garden24_more.json) | 85.49% | 0.136% | 0.532% | 95.90% |

加强配置的非零覆盖率含约 0.51 个百分点的平面推算，去掉这部分为 84.97%。COLMAP 用自动选择最多 20 个源视图及默认几何一致性与融合选项，在另一张同型号的单卡上跑 PatchMatch 用时约 235 s，融合用时 1.64 s。其计时不包含准备工作区。这里不直接比较融合点数，体素尺度和剔除策略不同。

本项目曾用这些场景选参数，参考相机和点源自同一份 SfM，特征多分布在纹理丰富的区域。留出点结果只能衡量稀疏位置的一致性。尚未验证真实场景的逐像素真值或激光扫描误差，无法推断全场景几何都优于 COLMAP。高覆盖率也不保证没有漂浮点或深度错误。

### 复现对照

```bash
# 下列依赖只用于官方对照
python3 -m pip install pycolmap-cuda12==4.2.1 Pillow
python3 subset.py "$GARDEN/sparse/0" results/subset
python3 colmap_ref.py --images "$GARDEN/images_4" --sparse results/subset \
    --out results/colmap24 --holdout .15 --width 768 --threads 12
python3 run.py --images "$GARDEN/images_4" --sparse results/subset \
    --out results/flash24 --holdout .15 --width 768 --threads 32 \
    --views 10 --extra 1 --relative .02 --reproj 1.5 --ncc .45 \
    --slots 4194304 --runs 3 --fsync
```

对照脚本只支持无畸变针孔相机。请为新的对照实验指定新目录，以免 COLMAP 跳过已有结果。COLMAP 与本实现都在单张 4090 上测试。

### 已知几何真值的测试

[生成器](synthetic.py) 构造 9 个相机、两层互相遮挡的斜面、非中心主点和奇数尺寸。射线与平面求交得到稠密真值。用相同的评分脚本评估两种方法。此简单的平面场景不能代表一般实景。

| 方法 | 覆盖率 | 深度相对误差中位数 | 法线角误差中位数 | 所有像素中深度误差 ≤1% 且法线误差 ≤10° |
|---|---:|---:|---:|---:|
| [COLMAP](benchmarks/colmap_planes.json) | 95.61% | 0.0666% | 2.21° | 84.49% |
| [FlashMVS](benchmarks/final_planes.json) | 95.64% | 0.0349% | 1.07° | 92.66% |

FlashMVS 在合成数据上约 3.15 个百分点由平面推算提供。两类误差的中位数均只统计有效像素。验证还包括所有导出文件的尺寸、有限值、深度和法线掩码、法线朝向及点云顶点数量。合成测试已通过 NVIDIA Compute Sanitizer memcheck。

```bash
python3 synthetic.py test_scene
python3 run.py --images test_scene/images --sparse test_scene/sparse/0 \
    --out results/synthetic --width 383 --holdout .15
python3 validate.py results/synthetic --gt test_scene/gt
python3 colmap_ref.py --images test_scene/images --sparse test_scene/sparse/0 \
    --out results/reference --width 383 --holdout .15 --threads 12
python3 score_planes.py results/reference test_scene/gt
python3 score_planes.py results/synthetic test_scene/gt
```

## 计算流程

1. [预处理](scene.py) 并发读取完整相册与可变长度的稀疏轨迹。按共视点数和有效基线为每张图排序。大模型等间隔抽样计算共视矩阵。将稀疏点投到四分之一尺寸，以最近种子提供逆深度初值。
2. [CUDA 匹配](src/mvs.cu) 为每个像素保存逆深度、两个方向的逆深度斜率和相似度。平面在相机中的逆深度是像素坐标的仿射函数，可以平移到邻居的像素中心。预计算相对相机矩阵，用纹理硬件在倾斜平面上投影 5×5 范围内的 13 个位置。默认对最多六张源图计算 ZNCC，取最好的两项平均。
3. 四分之一、二分之一和全尺寸分别做 5、3、2 轮并行搜索。大范围随机假设集中在粗层。细层继承邻近的四个父平面，再传播邻域解、扰动斜率、测试相邻逆深度并做抛物线插值。双缓冲避免读写竞争，无需完整深度代价体。
4. 用最多 20 张邻图进行深度反投影检查。默认至少两个源视图满足 1.5% 相对深度和 1.25 像素回投误差限制，在参考坐标系平均深度。缺失处用已验证邻图的前向投影提出候选，再用独立源深度和亮度确认。
5. 剩余小空洞可用周围深度拟合局部平面。检查支持点数、二维分布、残差和外推距离。推算点不参与点云融合，也不会继续向外传播。使用 9×9 邻域估算法线，排除大幅深度突变，条件不足时使用匹配平面。GPU 体素哈希表按支持数和相似度选择代表点，以参考像素着色。
6. [导出](run.py) 先回传点云，再每八张回传深度和法线。后台线程并发写入。重复运行复用主机目标缓冲区，每次都重新解码照片并计算，不缓存匹配结果。

## 格式与调参

- `stereo/depth_maps/<照片名>.geometric.bin` 和 `stereo/normal_maps/<照片名>.geometric.bin` 使用 [COLMAP 的数组格式](https://colmap.github.io/format.html#depth-and-normal-maps)，ASCII 宽高与通道头，逐通道小端 float32 数据。无效像素为零。深度是相机坐标 Z，尺度来自 SfM。法线在相机坐标系内指向相机。
- `provenance.npy` 为 uint8，形状为视图数 × 补齐高 × 补齐宽。按 `cameras.json` 顺序并裁至对应尺寸。默认 0 表示无效，1 表示跨视图恢复，2 至 20 为直接匹配的支持视图数，255 为平面推算。若手动设 `--min-views 1`，单源直接匹配也记为 1。可用 `--no-planar` 关闭平面推算，`--no-recover` 关闭两种恢复。
- `cameras.json` 保存每张照片的名字、实际输出宽高、内参 K、世界到相机旋转 R、相机中心 C 和零基邻图索引。Xcam = R (Xworld − C)，像素中心为 (x+0.5,y+0.5)。`fused.ply` 是世界系二进制点云，含 XYZ、单位法线和 RGB。`run.json` 是参数与计时记录。未复制去畸变照片或重写 sparse 模型，也不生成 COLMAP 一致性图和网格。
- `--views` 调节光度匹配数，`--check-views` 调节几何检查数。`--extra` 增加每个尺度的轮数。增大 `--min-views` 或 `--ncc` 可收紧过滤。调大 `--voxel-px` 可减小点云，默认边长为场景中值深度处约 1.5 像素。哈希表溢出时增加体素尺寸或将 `--slots` 调到更大的 2 的幂。
- 所有视图在同一张卡上，宽高用最大图像尺寸补齐到 4 的倍数。补齐后的总像素数为 P，哈希槽数为 S，设备主要分配约为 38P + 16S + 27min(S,P) 字节，另需驱动和纹理对齐开销。最多 2048 张且 P < 2³⁰，实际还受显存限制。未做超大相册外存分块。

```python
from run import read_map
z = read_map("results/garden_768/stereo/depth_maps/DSC07956.JPG.geometric.bin")[0]
n = read_map("results/garden_768/stereo/normal_maps/DSC07956.JPG.geometric.bin").transpose(1,2,0)
mask = z > 0
```

## 许可和参考

FlashMVS 源码采用 [Apache-2.0](LICENSE)。离线查看器附带的字体子集遵循 [SIL OFL 1.1](FONT-LICENSE.txt)。

算法设计参考 [FlashSfM](https://arxiv.org/abs/2612.45186) 的 GPU 批处理与稀疏先验，以及[多尺度几何一致性 MVS](https://arxiv.org/abs/1904.08103) 的粗到细搜索。这里的稠密匹配与融合代码由 FlashMVS 独立实现。
