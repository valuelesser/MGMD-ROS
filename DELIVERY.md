# MGMD GPU 视频检测部署与评测

## 全片评测

| 数据集 | P | R | F1 | 实际检测 FPS | 跳窗 / 中心窗 |
|---|---:|---:|---:|---:|---:|
| [1080p ARD-MAV 15 段](mgmd-linux/outputs/tables/hd_score_nvenc_20261221.md) | 75.10% | 62.88% | 68.45% | 28.92 | 948 / 28,307 |
| [4K ARD-MAV 5 段](mgmd-linux/docs/MGMD-4K-PROGRESS.md) | 78.17% | 48.79% | 60.08% | 29.39 | 155 / 8,355 |
| [4K MvDT Cam3](mgmd-linux/outputs/tables/mfe_4k_cam3_live_20261218.json) | 92.58% | 58.68% | 71.83% | 21.23 | 0 / 10,931 |

表中沿用 2026-12-21 的 1080p 和 12-18 的 4K 全片记录。ARD-MAV 按全时间轴评分，1080p 使用 IoU ≥ 0.25，4K 使用 IoU ≥ 0.50，跳窗中的标注计为漏检，累计 TP、FP、FN 后计算指标。Cam3 只有中心点标注，此处选 20 px 半径，历史测试按平均 21.237426 Hz 回放。检测 FPS 为处理窗口数除以检测用时，播放器可继续显示跳窗帧。

两种分辨率均保留原图检测，采用 NVDEC、MFE `score`、TF 稀疏行筛选、直接裁剪、TensorRT FP16、LAD 批处理与 CUDA Graph。单检测流按各片节拍运行，候选最小面积分别为 15 和 60 平方像素。上述历史评测的 4K 查看器使用 1280×720 画布。当前主分支用 ffprobe 读取源尺寸和逐帧时间戳，NVENC 和 Qt 解码保留源分辨率，首帧到达后窗口居中显示，默认最多占可用宽高的三分之二，按 F11 切换全屏。

2026-12-26 从干净副本回放 phantom70 的两种分辨率，各读入 1,349 帧，实测检测速度分别为 29.92 和 29.89 FPS。退出后查看器和预览管道均已清理。另用原日志复核 1080p 三段对照和十五段全量评分。[本次验收 JSON](mgmd-linux/outputs/tables/release_smoke_20261226.json)

## 在当前工作站部署

在仓库根目录打开 PowerShell。需要已配置的 Docker Desktop、WSLg、ROS Noetic、TensorRT 10.7、已挂载的视频和标注。`$assets` 指向本机已有的运行库和引擎。系统 CUDA 12.1 可继续编译预览模块。1080p 和 4K 均默认使用方案 B，另用 CUDA 12.4 编译条件图。将 `$graphCuda` 指向容器中包含 nvcc、cudart 和 CCCL 的目录。当前构建目标为 SM 86。原有部署目录需要重新部署才能使用新代码。

两种分辨率的预览都需要支持 CUDA 硬件解码的 FFmpeg、可用的 NVDEC 及 NVENC。查看器只接受 CUDA NV12 硬件帧。旧的 `viewer.so` 必须与新查看器脚本一起更新。成功回放后检查 `*-summary.json` 中的 `decoder` 为 `NVDEC` 且 `cuda_frames` 等于 `frames_encoded`。历史评测见 [4K 部署说明](mgmd-linux/docs/MGMD-4K-PROGRESS.md#在当前工作站部署)。

```powershell
# 显示容器共享主容器的网络，需按顺序启动
docker start mgmd-ros
if ($LASTEXITCODE) { throw 'mgmd-ros failed to start' }
docker start mgmd-ros-display
if ($LASTEXITCODE) { throw 'mgmd-ros-display failed to start' }
$assets = '/tmp/mgmd-4k-master-20261218'
$graphCuda = '/home/valuelesser/mgmd-conditional-b/toolkit'
$stage = docker exec -u valuelesser mgmd-ros mktemp -d /home/valuelesser/mgmd-release.XXXXXX
$archive = Join-Path $env:TEMP 'mgmd-gpu-replay.tar'
git -c core.autocrlf=false archive --format=tar --output=$archive HEAD mgmd-linux tracking/data_derived/gt/D4_cam3.csv
docker cp $archive "mgmd-ros:$stage/source.tar"
docker exec -u valuelesser mgmd-ros tar xf "$stage/source.tar" -C $stage
docker exec -u valuelesser -e HOME=/home/valuelesser -e "MGMD_GRAPH_CUDA_HOME=$graphCuda" mgmd-ros bash "$stage/mgmd-linux/scripts/prepare_gpu_replay.sh" $assets
```

使用源码 ZIP 时，在解压后的项目根目录用 `tar -cf $archive mgmd-linux tracking/data_derived/gt/D4_cam3.csv` 替换上面的 `git archive` 命令。确认最后输出 `Ready` 后，在同一 PowerShell 窗口继续。

## 回放与评分

手动选择时，在 `preview.ps1` 参数后加 `-Choose`，或分别使用 `-LAC On|Off`、`-LAD On|Off` 和 `-Preview On|Off`。默认全开。容器内的 `hd_native/run.sh` 和 `mfe_4k/run_4k.sh` 在片名后接受 `--no-lac`、`--no-lad`、`--no-preview` 的任意组合。关闭项依次在日志文件名中追加 `-no-lac`、`-no-lad`、`-headless`。下文标准评分命令只针对全开日志。

新版 `graph.so` 导出 `build_modes`。升级需同步重建 CUDA 库并更新启动脚本。工作站默认目录为 `/home/valuelesser/mgmd-demo-options`，旧部署保留。

重新打开 PowerShell 时，先按上面的顺序启动两个容器，再将部署时输出的 `Ready` 目录赋给 `$stage`，然后执行下面的命令。

```powershell
$hd = "$stage/project/scripts/experiments/hd_native"
$uhd = "$stage/project/scripts/experiments/mfe_4k"
# 单段展示，两条命令依次运行
.\preview.ps1 1080p phantom70 -Stage $stage
.\preview.ps1 4K phantom70 -Stage $stage

# 1080p 全部 15 段
docker exec -u valuelesser -e HOME=/home/valuelesser mgmd-ros bash "$hd/run.sh" $stage
docker exec -u valuelesser -e HOME=/home/valuelesser mgmd-ros bash -lc 'set -e; cd "$1/project"; source scripts/showcase_env.sh; python3 scripts/experiments/hd_native/score.py "$1" /data/annotations > "$1/hd.json"' score $stage
docker cp "mgmd-ros:$stage/hd.json" ./mgmd-hd-summary.json

# 4K 全部 6 段
docker exec -u valuelesser -e HOME=/home/valuelesser mgmd-ros bash "$uhd/run_4k.sh" $stage all
```

4K 跑完后沿用 `$stage`，按 [4K 评分命令](mgmd-linux/docs/MGMD-4K-PROGRESS.md#演示与重新评分) 分别导出 ARD-MAV 和 Cam3 报告。同一目录复跑同一视频会更新日志，需保留多轮结果时为每轮创建独立目录。

---

# 历史归档 · ros-video-v2.4.3

## 交付范围

本版提供阶段一 MGMD 离线复现、ROS1 Noetic 三节点视频/本机摄像头检测与展示、15 视频实时负载评测，以及单视频降速对照。项目目前是**已配置机器上的视频演示和研究复现版本**，没有完成 TT 实机、室外飞行、正式 rosbag E3 验收或通用安装包。生产算法与启动参数在本次整理中未改动。

| 内容 | 入口或结果 |
|---|---|
| 源码与启动说明 | [README](README.md)；版本标签 `ros-video-v2.4.3` |
| 阶段一结果与口径 | [SPEC](mgmd-linux/docs/SPEC.md) §10.12–10.13，F1=0.6752 |
| ROS 实现与维护约定 | [SPEC-ROS](mgmd-linux/docs/SPEC-ROS.md) §0、§32–§34 |
| 15 视频 30 Hz 完整 ROS 链路 | [报告](mgmd-linux/outputs/tables/ros_testset_30hz_20261108.md)；P=0.8349、R=0.1083、F1=0.1917，处理覆盖率 21.11% |
| phantom70 2 Hz/30 Hz 对照 | [报告](mgmd-linux/outputs/tables/ros_nodrop_phantom70_20261108.md)；2 Hz 中心帧覆盖 100%，F1=0.8091，与同配置独立离线逐帧评测计数一致 |

论文 Table 1 的 P/R/F1=0.84/0.59/0.69 与本工程的模型、数据划分和运行条件存在差异。30 Hz 结果代表实时负载下的全帧统计；低速单视频结果不能外推到全测试集。

## 大文件归档

以下文件在仓库根目录 `deliverables/`，按 SPEC-ROS V6 不进入 Git。两份 SHA256 已核对，归档目录及关键结果文件已检查。

| 文件 | 大小 | SHA256 | 包含内容 |
|---|---:|---|---|
| `mgmd_ros_testset_30hz_20261108_v2.tar.gz` | 1,479,309,462 字节 | `557a69be8958fe1792d6934a6129e2dcebd85f870fcee1d29dc7391a98c141bf` | 15 段录制、捕获/检测结果、时间戳映射、节点日志、汇总及清单；运行源码 `570b801` |
| `mgmd_ros_nodrop_phantom70_2hz_20261108.tar.gz` | 639,863,794 字节 | `a9c85ef2687954af5f7a45c635aec84da9b228958579c807feff4d1163d4af7e` | 2 Hz 与 30 Hz 录制和结果、同配置离线框、数值审计、日志及清单；2 Hz 运行源码 `7f357ae`，30 Hz 控制运行源码见包内结果 |

各归档旁有同名 `.sha256` 和 `_MANIFEST.md`。在 `deliverables/` 执行：

```bash
sha256sum -c mgmd_ros_testset_30hz_20261108_v2.tar.gz.sha256
sha256sum -c mgmd_ros_nodrop_phantom70_2hz_20261108.tar.gz.sha256
```

## 接收后运行

旧版归档需另备 ARD-MAV 原始视频与标注、模型权重/ONNX 文件、Python 虚拟环境和 ROS 编译产物。先按 [README 的环境与外部资产表](README.md#环境与外部资产)准备依赖；部分脚本仍引用本机绝对路径。随后可在已配置机器上执行：

```bash
cd mgmd-linux
bash scripts/demo_live.sh phantom70 6 1349 rqt
```

窗口选择 `/mav/debug_image`，结束后运行 `bash scripts/demo_live.sh stop`。GPU 环境需核对日志里 LAC 和 LAD 均使用 `CUDAExecutionProvider`。本机摄像头已验证出图与窗口，但当时没有目标验证识别准确率。

## 当时的后续工作

ID 保持/恢复、静止目标发现和高速目标的定量诊断仍待完成；性能优化候选按用户决定暂不实施。完整待办与验收边界见 [SPEC-ROS §34](mgmd-linux/docs/SPEC-ROS.md)。
