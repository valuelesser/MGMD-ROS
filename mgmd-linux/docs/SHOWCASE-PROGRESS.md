# MGMD 阶段成果与现场演示

2026-12-07 · 默认 WSLg 图形预览 · ROS Noetic · RTX 3050 Laptop GPU

## 可现场展示的成果

现有系统可以逐帧回放 1080p 无人机视频，在 Windows 窗口实时显示检测框、轨迹 ID 和处理统计。ROS 同时发布结构化检测结果 `/mav/detections` 与带叠加标记的预览 `/mav/debug_image`。默认演示使用 ARD-MAV 的 `phantom30`，按源视频的 29.97 Hz 节拍运行。

流水线先从相邻三帧估计相机运动并提取运动候选，再由跟踪器关联目标，最后用 LAC 分类和 LAD 精修检测框。连续三帧确认的轨迹可复用 TF 框和最近一次 LAD 置信度。演示默认使用单条 CUDA 计算流，开启 RANSAC CUDA Graph、融合灰度、二值形态学、融合 warp／差分／阈值以及 LAD 单候选 CUDA Graph。LAD 按候选数组批可通过 `lad_batch:=true` 开启。 [回放与参数说明](../README-showcase.md)

## 实测数据

五段 ARD-MAV 1080p 全片的单流精度对照采用 IoU 0.25 一对一匹配。五项优化开启后共得到 4,747 个真阳性、1,046 个误检和 3,161 个漏检，较基线减少 9 个误检。逐片 P、R、F1 最大跌幅约 0.06 个百分点。 [五视频精度记录](../outputs/tables/single_stream_five_optimizations_20261201.json)

| 单流配置 | P | R | F1 |
|---|---:|---:|---:|
| 优化前基线 | 81.82% | 60.03% | 69.25% |
| 当前五项优化 | 81.94% | 60.03% | 69.29% |

`phantom30` 的单流全片测速保留 ROS 预览发布，播放器未连接。不限速测到的 41.82 FPS 是处理吞吐。实时回放的延迟从源帧计至 ROS 预览发布，P50 为 55.04 ms、P95 为 71.19 ms。 [全片测速记录](../outputs/tables/single_stream_default_speed_20261202.json)

| 模式 | 平均处理 FPS | 已处理 / 可处理窗口 | 跳窗 |
|---|---:|---:|---:|
| 不限速 | **41.82** | 1,496 / 1,496 | 0 |
| 29.97 Hz 实时回放 | **28.46** | 1,422 / 1,496 | 74（4.95%） |

用当前默认的轻量 Qt／WSLg 窗口回放 `phantom30` 原片，ROS 发布、Qt 接收及绘制均为 **1,496 帧**，其中 10 帧是跳过检测后的无框原图。Qt 绘制速率为 **29.98 FPS**，绘制间隔 P95 为 **45.03 ms**。计时到 Qt 绘制完成。 [WSLg 验收记录](../outputs/tables/wslg_preview_20261207.json)

## 一键启动终端检测

在 Windows 工作区根目录运行以下命令。默认用 `phantom30` 按 29.97 Hz 实时检测，终端每个有结果的帧输出一行 `DETECTIONS`。其中 `frame` 是回放源帧号，`id` 是轨迹 ID，`bbox_xyxy` 是左上和右下像素坐标，`score` 是置信度，`source` 是结果来源。

```powershell
.\mgmd-all-in-gpu\mgmd-linux\scripts\showcase_terminal.ps1
```

换片时传入容器内的视频路径。视频帧率与默认值不同时，追加 `-Rate` 与实际帧率。

```powershell
.\mgmd-all-in-gpu\mgmd-linux\scripts\showcase_terminal.ps1 -Video /data/videos/phantom70.mp4
```

## 默认图形预览与讲解顺序

打开 Docker Desktop，在当前 Windows 工作区根目录执行以下命令。脚本会按需启动已配置的 `mgmd-ros` 和 `mgmd-ros-display`。预览在容器内订阅 ROS 图像并绘制，通过 WSLg 打开 1280×720 的窗口，播完自动退出。

```powershell
.\mgmd-all-in-gpu\mgmd-linux\scripts\showcase_wslg.ps1
```

1. 先指出跟随目标移动的框和轨迹 ID，说明系统从运动候选持续关联同一目标。
2. 再看 HUD 上的处理 FPS、跳窗和各阶段耗时，讲清楚实时节拍如何影响实际处理的窗口数。
3. 最后展示五视频精度表和不限速吞吐，用全片实测说明当前阶段的速度与精度。

需要对照全屏 rqt 时，给同一条 PowerShell 命令加上 `-Viewer rqt`。 [部署与其它展示模式](../README-showcase.md)

## 更换展示视频

以下命令均在 Windows 工作区根目录执行。现场演示使用已验收的 **1920×1080** 素材。

**使用容器内已有的视频。** 用 `-Video` 指定容器路径。例如播放 ARD-MAV 的 `phantom70`：

```powershell
.\mgmd-all-in-gpu\mgmd-linux\scripts\showcase_wslg.ps1 -Video /data/videos/phantom70.mp4
```

**使用 Windows 本地视频。** 先把视频复制到 `mgmd-ros`，再把容器内的路径传给启动脚本。下面以 25 FPS 的视频为例。

```powershell
docker cp "D:\videos\demo.mp4" mgmd-ros:/tmp/demo.mp4
.\mgmd-all-in-gpu\mgmd-linux\scripts\showcase_wslg.ps1 -Video /tmp/demo.mp4 -Rate 25
```

`-Rate` 填视频的实际帧率，省略时按 **29.97 Hz** 回放。默认路径 `/data/videos/phantom30.mp4` 会跳过解码器开头的 25 帧，以对齐其 MP4 播放起点。换成其他路径时默认跳过 0 帧。只换视频和帧率时，仍使用默认单流检测配置。

## 60 Hz 加速回放测试与预览

将三段 1080p 测试视频按原帧序重定时至 **59.94 Hz（60000/1001）**，帧数不变，播放时长约减半。使用默认单流、五项 GPU 优化开启、LAD 批处理关闭。下表保留 ROS 预览发布，测试时未连接 Windows 播放器。汇总 FPS 按总处理窗口数除以总耗时计算。 [逐片测速记录](../outputs/tables/single_stream_60hz_20261202.json)

| 视频 | 不限速处理 FPS | 59.94 Hz 实时处理 FPS | 实时跳窗 |
|---|---:|---:|---:|
| phantom30 | 46.49 | 44.85 | 375 / 1,496（25.1%） |
| phantom58 | 60.77 | 56.79 | 115 / 2,216（5.2%） |
| phantom70 | 45.96 | 44.46 | 346 / 1,347（25.7%） |
| **汇总** | **51.65** | **49.97** | **836 / 5,059（16.5%）** |

在 Windows 工作区根目录运行下面的命令，预览带检测框和 HUD 的加速版 `phantom30`。换片时将第一行改成 `phantom58` 或 `phantom70`。

```powershell
$clip = 'phantom30'
.\mgmd-all-in-gpu\mgmd-linux\scripts\showcase_wslg.ps1 -Video "/tmp/mgmd-1080p-60hz-20261202/videos/${clip}_1080p_60hz.mp4" -Rate 59.94005994005994
```

早期 Windows FFplay 对照中，`phantom30` 全片预览实测 ROS 检测 **33.18 FPS**，处理 830 窗、跳过 666 窗。源帧到 ROS 预览发布的 P95 延迟为 **71.47 ms**。这组数字对应旧转发路径。

新窗口已用 `phantom70` 的 59.94 Hz 素材验证换片命令。短测中 Qt 收到并绘制了全部 120 张预览帧，其中 44 张是无框原图。 [WSLg 验收记录](../outputs/tables/wslg_preview_20261207.json)

若容器内的副本已清理，先用下面两行从工作区恢复选中的视频，再运行预览命令。

```powershell
docker exec -u valuelesser mgmd-ros mkdir -p /tmp/mgmd-1080p-60hz-20261202/videos
docker cp ".\ard-mav-1080p-60hz\${clip}_1080p_60hz.mp4" "mgmd-ros:/tmp/mgmd-1080p-60hz-20261202/videos/${clip}_1080p_60hz.mp4"
```
