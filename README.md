# 单卡多视图立体重建

输入已配准的照片和 COLMAP 二进制稀疏模型。程序处理每张注册照片的每个像素，保留通过几何检查的深度、相机坐标系法线，融合为带颜色和世界坐标系法线的点云。无需训练或下载权重。

[运行入口](run.py) · [相机与稀疏先验](scene.py) · [CUDA 实现](src/mvs.cu) · [回读校验](validate.py) · [实测记录](benchmarks/)

## 快速运行

Linux、NVIDIA GPU、CUDA Toolkit 和 Python 3.10+。实测使用 CUDA 12.6、GCC 11、Python 3.13、NumPy 2.5、OpenCV 5。当前目录中的动态库适用于本次测试环境。在其他机器上建议重新编译。默认编译目标为 RTX 4090 的 sm_89。

```bash
python3 -m pip install -r requirements.txt
bash build.sh
python3 run.py --images /path/to/images --sparse /path/to/sparse/0 \
  --out results/scene --width 1297 --fsync
python3 validate.py results/scene
python3 preview.py results/scene preview.png --index 0
```

- 修改编译目标可用 `CUDA_ARCH=sm_86 bash build.sh`。也可通过 `NVCC` 指定编译器。多 GPU 主机可设 `CUDA_VISIBLE_DEVICES=1`，默认使用可见设备中的第 0 张。
- `--images` 指向照片根目录，文件名包含相对路径且必须与模型匹配。可使用等比例缩放后的照片。把 `--width` 设为目标长边，默认 768，最大不超过模型记录的尺寸。若照片实际更小，请手动限制长边，避免上采样。
- `--sparse` 目录下要有 `cameras.bin`、`images.bin`、`points3D.bin`。也可直接用 [FlashSfM](https://github.com/harryzhangzhx/FlashSfM/blob/main/flashsfm/export.py) 的 `write_colmap(result, "sparse/0")` 生成这三个文件。无需 SQLite、PyTorch 或 COLMAP 可执行文件。
- 支持 SIMPLE_PINHOLE、PINHOLE、SIMPLE_RADIAL、RADIAL、OPENCV。带畸变的照片会在内存中去畸变。其他模型可先使用 COLMAP 的 image_undistorter。每张图至少需要 3 个有效训练点和足够的共视邻居。对重叠不足的输入会报错。
- 每次指定新的输出目录。`--runs 4` 会在同一进程内完整执行四遍，重复写同一套结果，报告首次和后三次的中位数。`--fsync` 额外等待每个数据文件同步到存储。默认 `--holdout 0` 使用全部稀疏点。

## 实测

[Mip-NeRF 360](https://jonbarron.info/mipnerf360/) 的 Garden，使用官方 `images_4` 的全部 185 张照片和配套的 `sparse/0`。照片实际尺寸为 1297×840。单卡 NVIDIA GeForce RTX 4090，主机报告约 48 GiB 显存，Xeon Platinum 8473C，12 个读图线程。此处使用数据集自带位姿，未在计时中运行 FlashSfM。硬件、磁盘、系统缓存及图像内容会影响结果。

| 输出尺寸 | 首轮含同步 | 后三轮含同步 | 含同步总耗时中位数¹ | 缓存写入总时长中位数¹ | 有效像素占比 | 点云 |
|---|---:|---|---:|---:|---:|---:|
| 768×498 | 1.65 s | 1.20 / 1.12 / 1.16 s | **1.16 s** | 1.07 s | 81.63% | 7,072,187 |
| 1297×840 | 3.06 s | 2.36 / 2.63 / 2.69 s | **2.63 s** | 2.28 s | 79.37% | 24,034,275 |

¹ 第一轮单列。计时从读取稀疏模型开始，覆盖读图、缩放、选图、先验、GPU 传输、计算、全部深度图和法线图写入、融合点云写入和相机参数写入。同步总时长还含逐文件 fsync。未清空系统缓存。首次指该进程内的第一次调用，不含启动 Python、导入模块、编译、SfM、验证和生成预览。各项计时可查 [768 日志](benchmarks/garden_768.json) 和 [1297 日志](benchmarks/garden_1297.json)。开发早期的 768 首轮曾因回传耗时达到 8.50 s，随后加入了并行预触碰主机输出内存页。不同硬件的首轮延迟仍可能波动。

高分辨率下，后三轮的预处理耗时中位数 0.44 s，GPU 调用及内存传输 0.90 s。单就三层匹配、几何检查、法线及融合约 0.31 s。GPU 计算这一部分不能代表用户等待完整文件的时间。各阶段分别取中位数，合计不一定等于总时长中位数。

```bash
# GARDEN 是包含 images_4 和 sparse/0 的目录
for side in 768 1297; do
  python3 run.py --images "$GARDEN/images_4" --sparse "$GARDEN/sparse/0" \
    --out "results/garden_$side" --width "$side" --holdout 0.15 --runs 4 --fsync
  python3 validate.py "results/garden_$side"
done
python3 preview.py results/garden_1297 garden.png --index 40
```

### 质量检查

以固定种子 2026 对整个场景按三维点 ID 随机留出约 15%。在所有视图中排除这些点，不参与选图、深度范围或初始化。把留出点按给定相机重新投影到目标分辨率，读取对应像素的深度。对有效预测计算绝对相对误差 |Z−Zref| / Zref。两档均检查 145,558 个留出观测。

| 分辨率 | 留出观测有深度 | 有效预测误差中位数 | 有效预测 P90 | 全部观测中误差 ≤2%，无效算失败 |
|---|---:|---:|---:|---:|
| 768×498 | 91.84% | 0.158% | 0.645% | 90.57% |
| 1297×840 | 89.08% | 0.148% | 0.678% | 87.48% |

同一 SfM 模型的位姿仍来自全部观测，稀疏特征偏向纹理丰富区域。该检查只衡量局部几何一致性。真实场景没有逐像素真值，本测试也没有证明与 COLMAP PatchMatch 的几何质量相当。枝叶、反光、遮挡边缘和弱纹理区域仍可能有空洞或离群点。两个分辨率均重新读回了全部 370 张图和整份 PLY，检查尺寸、有效掩码、数值有限性、单位法线和点数。

### 独立的合成几何测试

```bash
python3 synthetic.py test_scene
python3 run.py --images test_scene/images --sparse test_scene/sparse/0 \
  --out results/synthetic --width 383 --holdout 0.15
python3 validate.py results/synthetic --gt test_scene/gt
```

[测试生成器](synthetic.py) 生成 9 个视角、两层有遮挡的倾斜纹理平面、非中心主点和非整齐尺寸，使用射线与平面交点构造逐像素深度和法线真值。只给算法提供间隔采样的稀疏点。实测有效像素占 88.58%，有效区域深度相对误差中位数 0.034%，法线角误差中位数 2.65°，P90 为 6.82°。[完整指标](benchmarks/two_planes.json)。这一测试在 NVIDIA Compute Sanitizer 的 memcheck 下通过。平面测试无法代表真实反光和复杂纹理场景。

## 算法选择

1. **共视选图**。用共享稀疏点数量和垂直于光轴的有效基线给邻图打分。大模型按排序后的点 ID 等间隔抽样计算共视矩阵。前四张用于光度比较，最多六张用于几何检查。稀疏点投影到 1/4 分辨率网格，用最近种子提供逆深度初值。
2. **三层并行 PatchMatch**。每像素储存逆深度 q、沿两个图像轴的导数及相似度。利用透视相机下平面的逆深度是仿射函数这一性质，传播时可把同一平面移到当前像素。用预计算的相对投影矩阵和分层 CUDA 纹理进行斜面重投影。13 个采样位置覆盖 5×5 窗口，取最优两个邻图的零均值归一化互相关均值。每次只读上轮平面、写下一轮平面，不创建完整的深度代价体。
3. **分配搜索预算**。1/4、1/2 和全尺寸各做 5、3、2 轮。粗层同时尝试局部与全范围随机深度，后两层由四个相邻父平面提出候选。细化结合邻域传播、斜率扰动、逆深度双侧搜索和抛物线插值。
4. **一致性与融合**。在邻图投影处用该像素的局部平面计算亚像素深度，再反投回参考图。默认至少两个源视图同时满足深度偏差 ≤1.5% 和回投偏差 ≤1.25 像素。对通过的观测在参考坐标系平均 Z。几何验证是匹配后的独立一轮。法线通过 5×5 邻域逆深度斜率重拟合，跳过较大的深度突变。条件不足时回退到匹配平面。GPU 哈希表在每个体素选择支持视图数多、相关性高的一条观测，取其颜色、融合深度和法线。哈希表溢出会明确报错。

思路参考 [FlashSfM](https://arxiv.org/abs/2612.45186) 的稀疏先验和 GPU 批处理，以及 [多尺度 MVS](https://arxiv.org/abs/1904.08103) 的粗到细搜索。此目录为独立实现。

## 结果读取

- 每张照片对应 `stereo/depth_maps/<原文件名>.geometric.bin` 和 `stereo/normal_maps/<原文件名>.geometric.bin`。使用 [COLMAP 深度图与法线图布局](https://colmap.github.io/format.html#depth-and-normal-maps)，三段 ASCII 头后是逐通道的 float32 小端矩阵。
- 深度是相机坐标 Z，沿用稀疏模型尺度。无效深度为零，法线为零向量。有效法线在相机坐标系内指向相机。像素中心为 (x+0.5,y+0.5)。
- `cameras.json` 按文件名排序，含每幅去畸变图的实际输出尺寸、内参 K、世界到相机旋转 R、相机中心 C 和邻居的零基序号。相机坐标满足 Xcam = R (Xworld − C)。这里提供的是深度产品和相机元数据，未复制去畸变照片、重写 sparse 模型或导出 COLMAP consistency graph。
- `fused.ply` 为世界坐标系二进制点云，含 XYZ、单位法线和 RGB。`run.json` 记录参数、各轮耗时与统计量。

```python
from run import read_map
z = read_map("results/garden_1297/stereo/depth_maps/DSC07956.JPG.geometric.bin")[0]
n = read_map("results/garden_1297/stereo/normal_maps/DSC07956.JPG.geometric.bin").transpose(1,2,0)
mask = z > 0
```

## 资源与调参

- 当前实现将全部视图的三层灰度纹理和两份平面状态放在一张卡上。使用最大宽高补齐到 4 的倍数。以补齐后的总像素数 P、哈希槽数 S 估计，主要设备分配约为 38P + 16S + 27min(S,P) 字节，另需驱动及纹理对齐开销。Garden 1297 档约 9.8 GiB 主分配，主机另需图像、输出和缓存空间。显存不足优先调低长边。
- `--views 5 --extra 1` 增加匹配视图和每层迭代次数。`--min-views 3 --ncc 0.65` 收紧筛选，可能增加空洞。默认体素边长等于中值场景深度处约 1.5 个像素的投影尺寸。`--voxel-px 2.5` 可减小点云，不改变深度图分辨率。若哈希表溢出，可增大体素或把 `--slots` 提至更大的 2 的幂。
- 最多支持 2048 张图且补齐后少于 2³⁰ 个像素，实际受显存和硬件纹理上限限制。当前版本未实现分块外存重建，未测试超大相册、鱼眼或滚动快门。
