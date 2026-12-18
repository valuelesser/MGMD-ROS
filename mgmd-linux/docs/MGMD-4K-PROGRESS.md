# MGMD 4K 进展、全片评测与演示

截至 2026-12-18，`master` 已快进合入 `origin/exp/mfe-4k-cuda`（`69696e4`）。4K 专用入口默认开启该分支 §11 的异步预览。NVDEC 解码帧经 CUDA 共享显存交给独立进程画框和编码，Qt 窗口实时播放 4K H.264 码流。检测仍发布到 `/mav/detections`。本轮沿用该预览原型的 MFE `score`、TensorRT FP16 LAC/LAD、单检测流、最小候选面积 60 和 12 窗预热。

## 分支进度

| 分支 | 检查时提交 | 进度 |
|---|---|---|
| `master` | `ee31df8` | 原主线已有 4K TF、BUF 和候选筛选优化。本次可快进合入最新实验链路。 |
| `exp/mfe-4k-cuda` | `69696e4` | 包含 TensorRT 分支，增加 MFE CUDA 优化和异步预览实验。历史不限速五片中 `solve` 达到 44.61 FPS、F1 60.47%。4K 实时 NVENC 原型使用 `score`，本轮沿用同一配置。 |
| `exp/lad-tensorrt-fp16` | `657d8e3` | TensorRT FP16、直接裁剪和 TF 行筛选的组合在不限速五片中为 32.09 FPS、F1 60.27%。 |
| `exp/mfe-ransac-graph-fused-gray` | `3b14d78` | 含独立的双向掩膜与首遍形态学融合提交。后续 4K 分支有独立的 MFE 分步验证和全片数据。 |
| `exp/gpu-imu-mfe` | `3cc9dea` | GPU IMU、视觉对齐和 bag 预览实验，评测覆盖与本轮 4K 视频不同。 |
| `docker` | 本地 `ed8cb69`，远端 `7e6cee1` | 容器工作区和实时桌面预览记录，本地多一个文档提交。 |
| `backup-before-onnx` | `330c400` | ONNX 迁移前的 ROS1 阶段备份。 |
| `result` | `36f8292` | 冻结的离线论文复现结果，历史 F1 为 67.52%。 |

选择 4K 分支依据同类五片全长评测、它对 TensorRT 分支的继承关系，以及共享解码帧的预览验证状态。历史指标与本次实时评测的节拍及预览负载有差异。[MFE 分步与预览规格](SPEC-MFE-4K-CUDA.md) · [ROS 规格 §8](SPEC-ROS.md#8-修正记录每轮必填)

另核对了游离工作树。`9aa2c04` 是独立的 LAD 多流历史实验，`046323d`、`d4a93f7`、`a6729bd` 均已在旧主线的提交历史中。

## 4K 全片实测

ARD-MAV 评测覆盖 `phantom08`、`phantom30`、`phantom58`、`phantom63`、`phantom70`，3840×2160，按 30000/1001 Hz 回放，各一轮。工作区中 `ard-mav-4k-2x` 和 `ard-mav-4k-30hz` 对应同五段画面，封装时间戳尺度不同。评测使用 29.97 Hz 版本。

| ARD-MAV 视频 | 已处理 / 中心窗 | 跳窗 | 检测 FPS | Qt 绘制 FPS | P | R | F1 | 源到绘制 P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| phantom08 | 1,345 / 1,499 | 154 | 26.86 | 29.98 | 65.15% | 48.21% | 55.41% | 146.73 ms |
| phantom30 | 1,496 / 1,496 | 0 | 29.94 | 29.98 | 97.00% | 69.05% | 80.67% | 104.23 ms |
| phantom58 | 2,216 / 2,216 | 0 | 29.95 | 29.99 | 85.59% | 56.27% | 67.90% | 94.44 ms |
| phantom63 | 1,797 / 1,797 | 0 | 29.94 | 29.97 | 40.34% | 10.68% | 16.89% | 104.32 ms |
| phantom70 | 1,346 / 1,347 | 1 | 29.91 | 29.95 | 78.94% | 65.40% | 71.54% | 106.24 ms |
| **合计** | **8,200 / 8,355** | **155** | **29.39** | **29.93** | **78.17%** | **48.79%** | **60.08%** | — |

检测跳窗率 1.86%，其中 154 个发生在 phantom08。预览替换 3 帧，编码与 Qt 绘制均为 8,352 帧。整套 Qt FPS 以累计绘制帧除以累计检测壁钟时间计算。已处理窗口的 F1 为 60.74%。

P/R/F1 以 XML 标注为准，按源帧做 IoU ≥ 0.50 的最大数量一对一匹配。首尾帧无三帧中心窗。全时间轴口径将跳过窗口的标注计为漏检，汇总按 TP、FP、FN 相加后计算。源到 Qt P95 从该源帧的计划播放时间算到绘制回调完成。[逐片指标、计数和延迟 JSON](../outputs/tables/mfe_4k_master_live_20261218.json)

### MvDT dataset4/cam3

工作区另有一段 3840×2160 的 MvDT `dataset4/cam3`。原视频为变帧率，程序按视频平均帧率 21.237426 Hz 匀速回放，用零基源帧号与仓库内 `D4_cam3.csv` 对齐。该 CSV 只有目标中心点，因此按检测框中心与可见标注点的欧氏距离匹配，同一帧最多计一个 TP，其余检测框计 FP。分别报告 10、20、50、100 像素半径的指标。

全片读入 10,933 帧，检测 10,931 / 10,931 窗（21.23 FPS），跳过 0 窗（0.00%）。Qt 绘制 10,931 帧（21.24 FPS），预览替换 0 帧，源到绘制 P95 为 102.28 ms。

| 中心距离阈值 | 全时间轴 P | R | F1 | 已处理窗 F1 |
|---|---:|---:|---:|---:|
| 10 px | 89.57% | 56.77% | 69.49% | 69.49% |
| 20 px | 92.58% | 58.68% | 71.83% | 71.83% |
| 50 px | 93.90% | 59.52% | 72.86% | 72.86% |
| 100 px | 94.23% | 59.73% | 73.11% | 73.11% |

[MvDT Cam3 计数和延迟 JSON](../outputs/tables/mfe_4k_cam3_live_20261218.json)

## 在当前工作站部署

本次测试的容器目录为 `/tmp/mgmd-4k-master-20261218`。在同一台机器上继续演示，可将 `$stage` 设为该目录并直接运行下一节的命令。

重新部署时，在 Windows PowerShell 中进入项目的 `mgmd-all-in-gpu` 仓库。需要 Docker Desktop、已有的 `mgmd-ros` 和 `mgmd-ros-display` 容器，以及分支 §11 实验环境里的模型、TensorRT 引擎和 CUDA 库。下面从 Git 提取本次代码，用实验环境的运行依赖创建一个独立目录。

```powershell
docker desktop start
docker start mgmd-ros mgmd-ros-display
$stage = '/tmp/mgmd-4k-demo'
$archive = Join-Path ([IO.Path]::GetTempPath()) ('mgmd-4k-' + [guid]::NewGuid() + '.tar')
git -c core.autocrlf=false archive --format=tar --output=$archive HEAD:mgmd-linux scripts/experiments ros1_ws/src/mav_tracker/mav_tracker_nodes/scripts/cuda_pipeline_node.py
docker cp $archive "mgmd-ros:${stage}.tar"
docker exec -u valuelesser -e HOME=/home/valuelesser mgmd-ros bash -lc 'set -e; live=/tmp/mgmd-live-nvenc-c9fa3e5; mkdir "$1"; cp -a "$live/project" "$1/project"; for x in packages engines crop.so edge.so motion.so score.so sparse.so; do cp -a "$live/$x" "$1/"; done; tar xf "$1.tar" -C "$1/project"' prepare $stage
docker exec mgmd-ros bash -lc 'install -d -m 755 "$1/include/ffnvcodec"; install -m 644 /tmp/mgmd-g0-ffmpeg.eD5BZg/prefix/include/ffnvcodec/nvEncodeAPI.h "$1/include/ffnvcodec/"' prepare $stage
docker exec -u valuelesser -e HOME=/home/valuelesser mgmd-ros bash -lc 'NV_CODEC_INCLUDE="$1/include" bash "$1/project/scripts/experiments/mfe_4k/preview/build_native.sh"' build $stage
```

如果需重建 TensorRT、CUDA 或 OpenCV 依赖，沿用 [TensorRT 复现步骤](SPEC-ROS.md#82-五段-4k-视频的优化对照) 和 [MFE 实验环境](SPEC-MFE-4K-CUDA.md#2-复现)。本机测试使用 WSL2、ROS Noetic、CUDA 12.1、TensorRT 10.7、WSLg 和 RTX 3050 Laptop GPU。NVENC 原生模块需要 CUDA Driver 头文件及库、`nvEncodeAPI.h`、FFmpeg 开发库和 Qt 查看器依赖。

## 演示与重新评分

以下命令沿用上面的 `$stage`。单片参数支持 `08`、`30`、`58`、`63`、`70`、`cam3`。用 `ard` 可只跑 ARD-MAV 五段。

```powershell
# 播放 phantom08，默认弹出异步 Qt 预览
docker exec -u valuelesser -e HOME=/home/valuelesser mgmd-ros bash "$stage/project/scripts/experiments/mfe_4k/run_4k.sh" $stage 08

# 六段 4K 源视频全片，逐片打开预览
docker exec -u valuelesser -e HOME=/home/valuelesser mgmd-ros bash "$stage/project/scripts/experiments/mfe_4k/run_4k.sh" $stage all

# 读取整套输出，生成包含精度、覆盖和时延的 JSON
docker exec -u valuelesser -e HOME=/home/valuelesser mgmd-ros bash -lc 'set -e; python3 "$1/project/scripts/experiments/mfe_4k/score_4k_preview.py" "$1/project" "$1/logs" /data/annotations > "$1/summary.json"' score $stage
docker cp "mgmd-ros:$stage/summary.json" ./mgmd-4k-summary.json

# 单独按 MvDT 中心点标签评分
docker cp tracking/data_derived/gt/D4_cam3.csv "mgmd-ros:$stage/D4_cam3.csv"
docker exec -u valuelesser -e HOME=/home/valuelesser mgmd-ros bash -lc 'set -e; python3 "$1/project/scripts/experiments/mfe_4k/score_cam3_preview.py" "$1/logs" "$1/D4_cam3.csv" > "$1/cam3-summary.json"' score $stage
docker cp "mgmd-ros:$stage/cam3-summary.json" ./mgmd-4k-cam3-summary.json

# 跑同一段检测对照，关闭预览
docker exec -u valuelesser -e HOME=/home/valuelesser mgmd-ros bash "$stage/project/scripts/experiments/mfe_4k/run_4k.sh" $stage 08 --no-preview
```

入口从容器内的 `/tmp/mgmd-ard-30-phantomXX.mp4` 读取视频，标注位于 `/data/annotations/phantomXX`。原始检测结果、NVENC 和 Qt 计时保存在 `$stage/logs`。可用环境变量 `MGMD_4K_VIDEO_PREFIX` 指定视频路径中编号之前的部分，用 `MGMD_REPLAY_PORT` 指定本地 ROS 端口。Cam3 默认从 `/tmp/mgmd-cam3-20261130.mp4` 读取，可用 `MGMD_CAM3_VIDEO` 指定容器内的路径。


容器缺少视频时，可从当前仓库旁的 29.97 Hz 数据目录导入五片。

```powershell
foreach ($id in '08','30','58','63','70') {
    docker cp "../ard-mav-4k-30hz/phantom${id}_4k_30hz.mp4" "mgmd-ros:/tmp/mgmd-ard-30-phantom$id.mp4"
}
docker cp '../数据集/dataset4/cam3/cam3.mp4' 'mgmd-ros:/tmp/mgmd-cam3-20261130.mp4'
```
