# MGMD 阶段成果与现场演示

2026-12-02 · 主分支运行基线 `0273b1e` · ROS Noetic · RTX 3050 Laptop GPU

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

现场一键启动已在 Windows FFplay 上实测。全片平均处理 **27.62 FPS**，处理 1,380 窗，跳过 116 窗（7.75%）。源帧到 ROS 预览发布的延迟为 P50 **70.30 ms**、P95 **103.08 ms**。播放器窗口响应正常，脚本播放完成后退出码为 0。 [一键启动实测记录](../outputs/tables/showcase_windows_20261202.json)

## 一键启动与讲解顺序

在当前 Windows 工作区根目录打开 PowerShell 7，确认 Docker Desktop 和 `mgmd-ros` 正在运行，然后执行这条命令。脚本会启动独立 ROS master 和 Windows FFplay，播完自动退出。

```powershell
pwsh -File .\mgmd-all-in-gpu\mgmd-linux\scripts\showcase.ps1
```

1. 先指出跟随目标移动的框和轨迹 ID，说明系统从运动候选持续关联同一目标。
2. 再看 HUD 上的处理 FPS、跳窗和各阶段耗时，讲清楚实时节拍如何影响实际处理的窗口数。
3. 最后展示五视频精度表和不限速吞吐，用全片实测说明当前阶段的速度与精度。

也可在容器内加载 `scripts/showcase_env.sh` 后执行 `roslaunch mav_tracker_nodes showcase.launch rqt:=false`，启动 ROS 回放和预览话题。Windows 窗口由上面的 PowerShell 命令创建。 [部署与其它展示模式](../README-showcase.md)

## 更换展示视频

以下命令均在 Windows 工作区根目录执行。Windows FFplay 预览要求视频为 **1920×1080**。

**使用容器内已有的视频。** 用 `video:=` 指定容器路径。例如播放 ARD-MAV 的 `phantom70`：

```powershell
pwsh -File .\mgmd-all-in-gpu\mgmd-linux\scripts\showcase.ps1 video:=/data/videos/phantom70.mp4
```

**使用 Windows 本地视频。** 先把视频复制到 `mgmd-ros`，再把容器内的路径传给启动脚本。下面以 25 FPS 的视频为例。

```powershell
docker cp "D:\videos\demo.mp4" mgmd-ros:/tmp/demo.mp4
pwsh -File .\mgmd-all-in-gpu\mgmd-linux\scripts\showcase.ps1 video:=/tmp/demo.mp4 rate:=25
```

`rate:=` 填视频的实际帧率，省略时按 **29.97 Hz** 回放。默认路径 `/data/videos/phantom30.mp4` 会跳过解码器开头的 25 帧，以对齐其 MP4 播放起点。换成其他路径时默认跳过 0 帧。只换视频和帧率时，仍使用默认单流检测配置。

### 展示工作区中的 4K 30 Hz 素材

在 Windows 工作区根目录运行下面的示例。它读取 `ard-mav-4k-30hz` 中的 4K 原片，生成 **1080p、29.97 Hz** 展示副本，再用现有的一键启动脚本播放。检测和预览都使用这个 1080p 副本。

```powershell
$clip = 'phantom70'
$source = ".\ard-mav-4k-30hz\${clip}_4k_30hz.mp4"
$preview = Join-Path $env:TEMP "${clip}_showcase_1080p.mp4"
ffmpeg -hide_banner -loglevel error -y -i $source -vf "scale=1920:1080,fps=30000/1001" -an -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p $preview
if ($LASTEXITCODE -ne 0) { throw '视频转换失败' }
docker cp $preview "mgmd-ros:/tmp/${clip}_showcase_1080p.mp4"
if ($LASTEXITCODE -ne 0) { throw '复制视频到容器失败' }
pwsh -File .\mgmd-all-in-gpu\mgmd-linux\scripts\showcase.ps1 "video:=/tmp/${clip}_showcase_1080p.mp4" rate:=29.97002997002997
```

换片时只改第一行的 `$clip`，可选 `phantom08`、`phantom30`、`phantom58`、`phantom63` 或 `phantom70`。
