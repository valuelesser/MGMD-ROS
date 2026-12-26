# MGMD GPU 展示版

> 1080p 和 4K 共用的 NVENC 异步预览及全片评分见 [交付说明](../DELIVERY.md#回放与评分)。下文介绍 Windows 原生播放器和 ROS 展示入口。

默认单流回放 `phantom30.mp4`。ROS 发布带轨迹 ID 的检测框和原尺寸 1920×1080 BGR 图像，HUD 显示实际处理 FPS、跳过窗口数、各阶段均值及 MFE 分项。默认开启 LAC、LAD 和三帧确认后的模型跳过。MFE 默认开启 RANSAC CUDA Graph、融合灰度、二值形态学及融合 warp、差分和阈值，GPU 常驻 LAD 默认开启单候选 CUDA Graph。

## Windows 一键展示

[阶段成果、验收指标与现场讲解顺序](docs/SHOWCASE-PROGRESS.md)

只看终端检测结果时，在仓库根目录执行 `.\mgmd-linux\scripts\showcase_terminal.ps1`。该命令关闭图像预览，每个有检测结果的帧打印一行 `DETECTIONS`。可用 `-Video` 和 `-Rate` 更换容器内的视频路径和帧率。

在仓库根目录用 PowerShell 执行。启动前打开 Docker Desktop，确认本机已配置 `mgmd-ros`、`mgmd-ros-display` 和所需 CUDA 库。脚本会按需启动两个容器，打开一个 1280×720 的 Qt 窗口。默认端口为 11530，可通过 `-MasterPort` 修改。播完或关闭窗口会结束本次展示。

```powershell
.\mgmd-linux\scripts\showcase_wslg.ps1
```

使用 `-Video` 和 `-Rate` 换片。需要全屏 rqt 时，可显式加上 `-Viewer rqt`。

```powershell
.\mgmd-linux\scripts\showcase_wslg.ps1 -Video /data/videos/phantom70.mp4
```

旧的 `showcase.ps1` 仍可用作 Windows FFplay 对照，要求输入为 1920×1080，并且 Windows PATH 中有 `ffplay.exe`。下面是该入口的实验参数示例。

```powershell
# 单流，两级模型每次都运行
pwsh -File .\mgmd-linux\scripts\showcase.ps1 skip_confirmed:=false
# 只用 LAC 筛选 TF 框
pwsh -File .\mgmd-linux\scripts\showcase.ps1 enable_lad:=false
# 直接用 LAD 处理 TF 候选
pwsh -File .\mgmd-linux\scripts\showcase.ps1 enable_lac:=false
# 查看 MFE + TF 的输出
pwsh -File .\mgmd-linux\scripts\showcase.ps1 enable_lac:=false enable_lad:=false
```

## ROS 入口与参数

本机的 `mgmd-ros-display` 将容器内 Qt 窗口接到 WSLg。订阅和绘制在 Linux 容器内完成。

```powershell
docker start mgmd-ros mgmd-ros-display
docker exec -u valuelesser -e DISPLAY=127.0.0.1:47 -e QT_X11_NO_MITSHM=1 -e ROS_MASTER_URI=http://127.0.0.1:11841 -e ROS_IP=127.0.0.1 mgmd-ros bash -lc 'source ~/mgmd-showcase/mgmd-linux/scripts/showcase_env.sh && exec roslaunch -p 11841 mav_tracker_nodes showcase.launch'
```

轻量 Qt 与全屏 rqt 的初步试跑记录见 [WSLg 测量摘要](outputs/tables/wslg_preview_20261207.json)。

`showcase.launch` 提供演示默认值，包括 29.97 Hz 回放、12 窗预热和默认视频的 25 帧解码对齐。它调用底层的 `track_gpu.launch`。需要直接控制解码、计算流数或调度方式时，可使用 `track_gpu.launch`。

在已配置图形显示的 ROS 环境中，launch 默认打开轻量 Qt 窗口。传 `viewer:=rqt` 使用全屏 rqt，按 Esc 可切回普通窗口。容器没有图形显示时可加 `rqt:=false`，图像仍发布到 `/mav/debug_image`。

```bash
# 在 mgmd-ros 内，以 valuelesser 运行
source ~/mgmd-showcase/mgmd-linux/scripts/showcase_env.sh
roslaunch mav_tracker_nodes showcase.launch
# 例如，关闭复用并更换视频与源帧率
roslaunch mav_tracker_nodes showcase.launch video:=/data/videos/example.mp4 rate:=25 skip_confirmed:=false
```

| 参数 | 默认 | 对展示的影响 |
|---|---|---|
| `enable_lac` | true | 对 TF 候选运行 LAC 分类，关闭后跳过分类且不加载 LAC 模型 |
| `enable_lad` | true | 对保留的框运行 LAD 精修，关闭后不加载 LAD 模型 |
| `dual_stream` | false | 单流在一条计算流上处理灰度、MFE、TF 和模型。传 true 切换为共享有序 TF 的双流 |
| `viewer`、`rqt` | qt、true | 选择轻量 Qt 或 rqt。传 `rqt:=false` 可关闭容器内查看器 |
| `gpu_optimizations` | true | 同时启用五项优化和对应的 GPU 常驻、LAD 拆头默认值。传 false 可恢复此前的默认计算路径 |
| `cuda_library_dir` | `MGMD_GPU_LIBRARY_DIR` 或 `/tmp` | 三个默认 CUDA 动态库所在目录 |
| `resident_library` | `mgmd-all-in-gpu.so` | GPU 常驻 CUDA 库，启用设备计数、GPU 确认缓存及 GPU NMS |
| `resident_split_head` | true | 启用 GPU 常驻路径时，使用拆分的 LAD 输出头 |
| `lad_batch` | false | GPU 常驻 LAD 按当前视频窗口的实际候选数提交批次，单批最多 4 个 |
| `lad_graph` | GPU 常驻 LAD 开启时为 true | GPU 常驻 LAD 对单候选推理及后处理重放 CUDA Graph |
| `skip_confirmed` | true | 同一 ID 在三个连续源帧都有 LAD 检出后，后续可用当前 TF 框和最近一次 LAD 置信度。仅当两级模型都开启时生效；false 让所有 TF 候选继续走启用的模型 |
| `video`、`rate` | `/data/videos/phantom30.mp4`、29.97002997 Hz | 填容器内视频路径及该视频源帧率；rate 控制播放节拍 |
| `decoder_leading_frames` | 默认视频 25，其他路径 0 | 对齐此前 phantom30 的测试区间；填 0 可从解码器第一帧开始 |
| `realtime`、`limit` | true、0 | 实时模式会跳过过期窗口的检测，并在预览中按源帧顺序发布无框原画面。false 顺序检测全部窗口。limit 限制读入帧数，0 表示读到结尾 |

[LAD 配置、结果对拍与性能对照](docs/SPEC-LAD-BATCH-GRAPH.md)

**怎样读检测结果。** `/mav/detections` 的 `source=lad` 表示 LAD 输出的精修框与置信度。只开 LAC 时，`source=lac` 使用 TF 框和 LAC 的分类概率。两级都关时，`source=tf` 使用 TF 框，置信度 0 表示没有模型评分。两级都开且复用已确认轨迹时，`source=tf` 使用最近 LAD 置信度。已确认的 ID 从有序输出中消失后要重新确认；已派发的窗口可能仍做一次推理。关闭模型的阶段耗时显示为 0。

## 做过哪些优化

| 环节 | 当前展示版采用的做法 |
|---|---|
| 解码与 MFE | OpenCV cudacodec 用 NVDEC 解码，BGR 图像在显存中直接交给 PyTorch。相邻三帧窗口共享按帧号缓存的灰度图。透视坐标在 GPU 计算，OpenCV CUDA remap 执行采样，移除了 warp 后的显式流同步。 |
| 连通域与 TF | 每条计算流独立运行 BUF 连通域，消除了该路径的共享锁。TF 的卡尔曼预测和匹配在 GPU 上运行，按窗口顺序更新同一份轨迹状态。 |
| 双流与模型 | 空闲的计算流可以接下一窗口，ROS 按序发布。LAC、LAD 使用绑定到对应 CUDA 流的 ONNX Runtime 会话。三帧确认后可省去该轨迹的两级推理。 |
| 启动与预览 | 正式回放前用 12 个窗口预热，随后重置跟踪器和灰度缓存并重放这些帧。GPU 合成框和透明 HUD，最后下载到主机并发布 ROS 图像。 |

同一台 RTX 3050 Laptop、同一 1080p 视频和 Windows FFplay 环境下，此前完整回放的双流 / 单流分别达到 **22.68 / 18.70 处理 FPS**，源帧到发布的 P95 为 **193.69 / 150.44 ms**。双流让更多窗口并行完成，也会因 GPU 竞争拉长单个窗口的 MFE 耗时。这两组均开启两级模型与三帧复用。关闭模型会改变检测语义，各模式的识别精度尚未统一评测。2026-11-24 将 RANSAC 的 FP64 尺度常量移到各计算流初始化阶段，去除每次拟合的同步复制。CUDA Graph 的结果来自独立诊断实验。[完整对照与实验条件](docs/SPEC-PERF-CONFIRMED-SINGLE-STREAM.md)

## 在当前 Docker 环境重新部署此分支

源码位于 Windows 工作树，容器使用独立的运行副本。更新分支后，从仓库根目录执行以下 PowerShell 命令。容器使用现有 Noetic 消息工作区、CUDA 版 OpenCV、TF/BUF/HUD 动态库和 ONNX 权重。动态库的构建命令见 [GPU 环境规格](docs/SPEC-PERF-GPU.md)。

```powershell
$bundle = Join-Path $env:TEMP 'mgmd-showcase.tgz'
tar -czf $bundle -C mgmd-linux mgmd mgmd_onnx ros1_ws/src/mav_tracker scripts/showcase_env.sh scripts/build_cuda_preview.sh scripts/build_cuda_replay.sh
docker cp $bundle mgmd-ros:/tmp/mgmd-showcase.tgz
docker exec -u valuelesser mgmd-ros bash -c 'set -e; d="$HOME/mgmd-showcase/mgmd-linux"; mkdir -p "$d"; cd "$d"; tar xzf /tmp/mgmd-showcase.tgz; sed -i "s/\r$//" scripts/*.sh ros1_ws/src/mav_tracker/mav_tracker_nodes/scripts/*.py; chmod +x ros1_ws/src/mav_tracker/mav_tracker_nodes/scripts/*.py'
```

在容器运行目录构建跟踪配对、BUF 连通域、GPU 常驻算子、融合灰度和运动掩膜所需的五个 CUDA 库。构建默认使用 `sm_86`，适用于 RTX 3050 Laptop GPU。可用 `MGMD_CUDA_ARCH` 指定其他架构，或设置 `MGMD_GPU_LIBRARY_DIR` 指定构建及运行目录。

```bash
cd ~/mgmd-showcase/mgmd-linux
bash scripts/build_cuda_replay.sh
```

如果从 Windows 启动时使用了自定义容器库目录，把同一路径传给 `showcase.ps1` 的 `cuda_library_dir:=<容器目录>` 参数。
