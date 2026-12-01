# SPEC-MFE-GRAPH-GRAY · RANSAC CUDA Graph 与融合灰度

`spec_version: 0.2.1` · `branch: master` · 实验基线 `6d7147a`

## 0. 维护

遵循仓库 [AGENTS.md](../../AGENTS.md) 和 [SPEC-ROS §0](SPEC-ROS.md#0-版本与维护约定硬性)。每轮更新版本、修正记录与受影响验收项。实现、规格和验证摘要同一次提交。提交前检查 Git 差异和暂存清单，提交后用 `git show --stat HEAD` 核对。完整日志、视频和构建产物保存在测试环境，版本库保存精简验证摘要。

## 1. 流水线实现

- `ransac_graph:=true` 在每个 MFE 实例初始化时为 FP64 单应拟合预热并捕获 CUDA Graph。每个方向在所属计算流上复制 LK 点和状态到固定输入缓冲区，重放后按同流顺序提交 warp，下一次重放才复用输出地址。
- `gray_library:=<共享库路径>` 在派发流上把打包 BGR 转成灰度。内核接受实际行步长，保持原整数权重与舍入规则，沿用窗口缓存。其他张量布局使用原 Torch 转换。
- `showcase.launch` 和 `track_gpu.launch` 默认启用 RANSAC CUDA Graph 和融合灰度。单流和双流的 MFE 实例分别拥有自己的图和固定缓冲区。部署后运行 `bash scripts/build_cuda_replay.sh`，两入口从 `cuda_library_dir` 加载默认 CUDA 库。

```bash
source scripts/showcase_env.sh
/usr/local/cuda/bin/nvcc -O3 --shared -Xcompiler -fPIC -arch=sm_86 \
  mgmd_onnx/cuda_gray.cu -o /tmp/mgmd-mfe-gray.so
roslaunch mav_tracker_nodes showcase.launch dual_stream:=false \
  ransac_graph:=true gray_library:=/tmp/mgmd-mfe-gray.so
```

## 2. 验收

- 对拍 `phantom30`、`phantom70`、`phantom76` 各前 40 个有效窗口，比较灰度、运动掩膜、候选框、分数和计数。另测带行填充的 BGR 张量。
- 固定窗口实验关闭实时节拍，每个视频与配置处理相同的 150 窗，比较基线、仅 Graph、仅融合灰度及组合。记录 MFE、RANSAC、灰度用时和节点 FPS。
- 在相同配置下以 29.97 Hz 单流连接 FFplay 完整回放，比较基线与组合的处理 FPS、跳窗率和 ROS 预览发布延迟。

### 2.1 固定窗口结果

在 RTX 3050 Laptop GPU、1080p、单流、GPU 常驻、LAD 拆头及三帧确认复用下，每种配置每片运行一次，预热 12 窗。保留 ROS 预览发布。每片按相同的 150 个窗口计时，三片等权取平均，没有跳窗。

| 配置 | 处理 FPS | MFE ms/窗 | RANSAC ms/窗 | 灰度 ms/窗 |
|---|---:|---:|---:|---:|
| 基线 | 31.06 | 22.38 | 6.71 | 1.52 |
| 仅 Graph | 35.11 | 19.15 | 2.62 | 1.51 |
| 仅融合灰度 | 32.34 | 20.95 | 6.68 | 0.24 |
| 组合 | 35.62 | 18.11 | 2.51 | 0.23 |

组合的 MFE 平均缩短 4.27 ms/窗，处理 FPS 增加 14.7%。逐元素对拍覆盖三个视频的 120 窗及带填充的 BGR 行步长。双流与单流 legacy 入口的组合冒烟测试分别处理 30 窗、12 窗，均无跳窗。

```bash
python3 scripts/verify_mfe_optimizations.py \
  --gray-library /tmp/mgmd-mfe-gray.so --resident-library /tmp/mgmd-resident.so
```

### 2.2 单流实时原生预览

每片基线和组合各完整运行一次，源帧率为 29.97 Hz。两轮都通过 Windows FFplay 窗口响应检查。P95 的终点是 ROS 预览发布返回。

| 视频 | 处理 FPS | MFE ms/窗 | 跳窗数 | 预览 P95 ms |
|---|---:|---:|---:|---:|
| phantom30 | 20.70 → 24.00 | 27.89 → 20.87 | 461 → 296 | 140.58 → 132.79 |
| phantom70 | 20.93 → 23.97 | 27.58 → 20.61 | 404 → 268 | 138.56 → 128.15 |
| phantom76 | 24.65 → 26.93 | 27.63 → 21.21 | 184 → 104 | 125.44 → 117.00 |

三片等权平均的处理速度为 **22.09 → 24.97 FPS**（+13.0%），MFE 为 **27.70 → 20.90 ms/窗**。RANSAC 为 9.53 → 2.84 ms/窗，灰度为 2.45 → 0.44 ms/窗。合并三个视频的跳窗率为 26.97% → 17.17%。实时调度会接纳不同的窗口，逐窗一致性以 §2.1 的固定输入对拍为准。详见 [逐轮验证摘要](../outputs/tables/mfe_graph_gray_20261129.json)。

## 3. 修正记录

| 日期 | 版本 | 变更 | 验收范围 |
|---|---|---|---|
| 2026-11-29 | 0.1.0 | 将 RANSAC CUDA Graph 和融合灰度接入 ROS GPU 文件回放 | 固定窗口逐元素对拍、分项计时与实时预览 |
| 2026-11-29 | 0.2.0 | 加入二值形态学及融合 warp、差分和阈值 | 边界与插值对拍、三个视频固定窗口及实时预览 |
| 2026-12-01 | 0.2.1 | 两个 ROS 回放入口默认启用四项 MFE 优化 | 五视频单流精度验收见 [SPEC-ROS §8](SPEC-ROS.md#8-修正记录每轮必填) |

## 4. 二值形态学与融合运动掩膜

- `morphology_library` 启用 CUDA 二值开闭运算。奇数矩形邻域拆成水平和垂直邻域，连续同类运算合并半径，图像外按原池化的中性值处理。默认配置从八次全图浮点池化变为六次全图字节运算。
- `warp_diff_library` 启用融合 warp 与差分。内核按 Torch 的 FP32 坐标计算顺序和 OpenCV CUDA 的双线性取整计算像素，写入绝对差和有效位。图像外取零，越界差分仍进入原自适应均值。每块写一个部分和，归约后进行阈值判断与可选的 5×5 多数判定。当前支持 OpenCV warp 和关闭或 5×5 中值滤波。
- 两个参数可单独传给 `track_gpu.launch` 和 `showcase.launch`，默认使用同一个共享库 `mgmd-mfe-motion.so`。当 `track_gpu.launch` 选择其他 warp 后端时，默认关闭融合 warp。要恢复此前的 MFE 默认路径，使用 `gpu_optimizations:=false`。

```bash
source scripts/showcase_env.sh
/usr/local/cuda/bin/nvcc -O3 --fmad=false --shared -Xcompiler -fPIC -arch=sm_86 \
  mgmd_onnx/cuda_motion.cu -o /tmp/mgmd-mfe-motion.so
roslaunch mav_tracker_nodes showcase.launch dual_stream:=false \
  ransac_graph:=true gray_library:=/tmp/mgmd-mfe-gray.so \
  morphology_library:=/tmp/mgmd-mfe-motion.so warp_diff_library:=/tmp/mgmd-mfe-motion.so
python3 scripts/verify_mfe_optimizations.py \
  --gray-library /tmp/mgmd-mfe-gray.so --motion-library /tmp/mgmd-mfe-motion.so \
  --resident-library /tmp/mgmd-resident.so
```

逐窗对拍包括三个 1080p 视频各 40 窗，比较灰度、每个方向的运动掩膜、最终掩膜、候选框、分数和计数。合成用例覆盖填充行步长、亚像素插值、投影变换、方向越界、关闭和开启自适应阈值，以及稠密、稀疏、全零和全一掩膜。

### 4.1 固定窗口结果

在 RTX 3050 Laptop GPU 上使用与 §2.1 相同的三个视频、分辨率、模型及跟踪配置。RANSAC Graph 和融合灰度在所有轮次开启。每个配置每片预热 12 窗后处理相同的 150 窗，关闭实时节拍、保留 ROS 预览发布，三片等权取平均。

| 配置 | 处理 FPS | MFE ms/窗 | 形态学 ms/窗 | warp、差分及阈值 ms/窗 |
|---|---:|---:|---:|---:|
| 前两项基线 | 35.56 | 18.07 | 4.22 | 7.27 |
| 加二值形态学 | 41.45 | 14.44 | 0.64 | 7.32 |
| 加融合 warp、差分和阈值 | 44.91 | 12.11 | 4.38 | 0.90 |
| 四项组合 | 58.15 | 8.14 | 0.68 | 0.85 |

新增两项合计把 MFE 从 18.07 降到 8.14 ms/窗，降幅 54.9%。融合路径把重采样和差分计入 warp 区间，跨实现比较使用 warp 与阈值两段合计。四项同时开启的双流短测完成 30 窗且无跳窗。

### 4.2 单流实时原生预览

基线启用前两项，实验启用全部四项。每片每配置各完整回放一次，源帧率 29.97 Hz。六轮均通过 Windows FFplay 窗口响应检查。P95 以 ROS 预览发布返回为终点。

| 视频 | 处理 FPS | MFE ms/窗 | 跳窗数 | 预览 P95 ms |
|---|---:|---:|---:|---:|
| phantom30 | 23.25 → 26.04 | 20.67 → 11.00 | 334 → 194 | 134.49 → 123.56 |
| phantom70 | 24.22 → 25.11 | 20.02 → 11.06 | 257 → 217 | 132.76 → 130.72 |
| phantom76 | 27.98 → 28.98 | 19.71 → 11.25 | 68 → 33 | 112.64 → 107.16 |

三片等权平均处理速度 **25.15 → 26.71 FPS**（+6.2%），MFE **20.13 → 11.10 ms/窗**。合并跳窗率 **16.94% → 11.41%**。实时运行的逐轮数据及固定窗口四组单项结果见 [验证摘要](../outputs/tables/mfe_motion_20261129.json)。
