# ARD-MAV 1080p 原帧率加速评测

2026-12-21 · RTX 3050 Laptop GPU · 1080p 三片配对及 15 片完整实时测试集

两种配置均使用 1920×1080 输入与 H.264 编码、单检测流、12 窗预热、15 平方像素的候选下限、12,288 条轨迹和 3,072 个候选的 TF 工作区，以及共享帧 NVENC 异步预览。14 段按 30000/1001 Hz 播放，`phantom47` 按 29.77 Hz 播放，沿用同一套源帧与标注对齐清单。

基线使用 ONNX Runtime CUDA 的 1080p 配置。加速组启用与 4K 相同的 LAC/LAD TensorRT 10.7 FP16、原图直接裁剪、TF 稀疏行筛选、MFE `score`、LAD 批处理和 CUDA Graph，沿用 1080p 候选下限。P、R、F1 采用 IoU ≥ 0.25 的逐帧匈牙利匹配，首尾帧和跳窗的标注均计入全时间轴。实际检测 FPS 为处理窗口数除以回放检测墙钟时间。

## 三段同条件对照

同一容器串行运行。05、41 先走基线，08 先走加速，各配置每片一轮。两组实时跳窗不同，评分覆盖同一标注时间轴。

| 视频 | 实际检测 FPS，基线 → 加速 | 跳窗，基线 → 加速 | 基线 P / R / F1 | 加速 P / R / F1 |
|---|---:|---:|---:|---:|
| phantom05 | 22.13 → 29.63 | 468 → 19 | 60.94% / 45.19% / 51.90% | 57.16% / 65.26% / 60.94% |
| phantom08 | 22.40 → 29.94 | 377 → 0 | 67.15% / 55.65% / 60.86% | 64.87% / 76.84% / 70.35% |
| phantom41 | 21.90 → 29.73 | 482 → 13 | 51.36% / 36.82% / 42.89% | 37.12% / 43.27% / 39.96% |
| **合计** | 22.13 → 29.75 | 1,327 → 32 | 59.62% / 45.16% / 51.39% | 52.19% / 60.67% / 56.11% |

## 加速配置完整 15 段

三片对照和评分完成后，用独立输出目录从 `phantom05` 重新播放全部 15 段。汇总按计数合并。两轮各自保留实测结果，例如 `phantom08` 在配对加速轮为 29.94 FPS、全量轮为 27.82 FPS，`phantom41` 分别为 29.73 和 25.87 FPS。

- 全时间轴 P **75.10%**，R **62.88%**，F1 **68.45%**。TP 17,661，FP 5,857，FN 10,427。
- 实际检测 **28.92 FPS**，处理 27,359 / 28,307 窗，跳窗 **948**，覆盖率 96.65%。
- NVENC 编码 28,075 帧，Qt 实际绘制 28,067 帧，按累计检测墙钟折算为 29.67 FPS。

| 视频 | 源帧率 Hz | 已处理 / 中心窗 | 跳窗 | 实际检测 FPS | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| phantom05 | 29.970 | 1,750 / 1,797 | 47 | 29.16 | 57.01% | 63.54% | 60.09% |
| phantom08 | 29.970 | 1,393 / 1,499 | 106 | 27.82 | 65.59% | 72.35% | 68.80% |
| phantom09 | 29.970 | 1,797 / 1,797 | 0 | 29.94 | 82.74% | 83.44% | 83.09% |
| phantom10 | 29.970 | 1,796 / 1,796 | 0 | 29.95 | 74.87% | 85.98% | 80.04% |
| phantom19 | 29.970 | 2,059 / 2,156 | 97 | 28.59 | 81.47% | 58.67% | 68.21% |
| phantom30 | 29.970 | 1,496 / 1,496 | 0 | 29.94 | 85.70% | 80.44% | 82.99% |
| phantom41 | 29.970 | 1,552 / 1,796 | 244 | 25.87 | 45.45% | 40.55% | 42.86% |
| phantom43 | 29.970 | 1,797 / 1,797 | 0 | 29.95 | 72.29% | 40.47% | 51.89% |
| phantom46 | 29.970 | 1,765 / 1,796 | 31 | 29.43 | 84.00% | 39.22% | 53.48% |
| phantom47 | 29.770 | 2,476 / 2,885 | 409 | 25.54 | 80.60% | 69.05% | 74.38% |
| phantom58 | 29.970 | 2,216 / 2,216 | 0 | 29.95 | 92.97% | 62.04% | 74.42% |
| phantom63 | 29.970 | 1,797 / 1,797 | 0 | 29.94 | 50.72% | 33.07% | 40.04% |
| phantom65 | 29.970 | 2,334 / 2,336 | 2 | 29.92 | 80.74% | 70.83% | 75.46% |
| phantom70 | 29.970 | 1,347 / 1,347 | 0 | 29.94 | 88.21% | 73.24% | 80.03% |
| phantom86 | 29.970 | 1,784 / 1,796 | 12 | 29.74 | 87.94% | 72.19% | 79.29% |
| **合计** | — | **27,359 / 28,307** | **948** | **28.92** | **75.10%** | **62.88%** | **68.45%** |

[完整计数、处理帧精度和延迟 JSON](hd_score_nvenc_20261221.json)

## 复跑命令

在已配置的 `mgmd-ros` 容器运行。工作目录的 `project` 为当前代码与 1080p 模型/CUDA 运行副本，根目录复用 4K 的 `packages`、TensorRT 引擎及 `crop.so`、`sparse.so`、`edge.so`、`motion.so`、`score.so`。预览准备见 [共享 NVENC 环境](../../docs/MGMD-4K-PROGRESS.md#在当前工作站部署)。

```bash
root=/tmp/mgmd-hd-score.0kuJB2
pair="$root/paired"
full="$root/full"
entry=scripts/experiments/hd_native/run.sh
score=scripts/experiments/hd_native/score.py
cd "$pair/project"
source scripts/showcase_env.sh
bash "$entry" "$pair" --baseline phantom05
bash "$entry" "$pair" phantom05
bash "$entry" "$pair" phantom08
bash "$entry" "$pair" --baseline phantom08
bash "$entry" "$pair" --baseline phantom41
bash "$entry" "$pair" phantom41
python3 "$score" "$pair" /data/annotations --baseline --videos phantom05 phantom08 phantom41 > "$root/baseline.json"
python3 "$score" "$pair" /data/annotations --videos phantom05 phantom08 phantom41 > "$root/optimized.json"

cd "$full/project"
source scripts/showcase_env.sh
bash "$entry" "$full"
python3 "$score" "$full" /data/annotations > "$root/full.json"
```
