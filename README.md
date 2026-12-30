# MGMD 小型无人机检测与跟踪

本项目复现论文 *Motion-Guided Small MAV Detection in Complex and Non-Planar Scenes*（arXiv:2410.10527v1），利用连续视频帧中的相对运动发现小型无人机，再通过轨迹过滤和局部检测确定目标位置。项目支持 **1080p 和 4K 原分辨率 GPU 检测**、ROS1 视频回放及离线评测。

[交付版 ros-video-v2.4.41](DELIVERY.md) · [运行演示](#运行演示) · [1080p 逐段结果](mgmd-linux/outputs/tables/hd_score_nvenc_20261221.md) · [4K 逐段结果](mgmd-linux/docs/MGMD-4K-PROGRESS.md)

## 全片实测

测试平台为 RTX 3050 Laptop GPU、WSL2、ROS Noetic、CUDA 12.1 和 TensorRT 10.7。各组均开启 NVENC 异步预览，使用单检测流。

| 视频 | 匹配条件 | P | R | F1 | 实际检测 FPS | 跳窗 / 总窗口 |
|---|---|---:|---:|---:|---:|---:|
| ARD-MAV · 1080p · 15 段 | IoU ≥ 0.25 | 75.10% | 62.88% | **68.45%** | **28.92** | 948 / 28,307 |
| ARD-MAV · 4K · 5 段 | IoU ≥ 0.50 | 78.17% | 48.79% | **60.08%** | **29.39** | 155 / 8,355 |
| MvDT · 4K · Cam3 | 中心距离 ≤ 20 px | 92.58% | 58.68% | **71.83%** | **21.23** | 0 / 10,931 |

P、R、F1 分别为精确率、召回率和两者的调和平均值。全时间轴评分将跳过窗口中的目标计入漏检。各组的视频和匹配条件不同，表中的 F1 不能直接用于判断分辨率对精度的影响。

**如何看帧率和跳窗？** 每三个相邻帧组成一个检测窗口，首尾两帧无法作为中心帧。检测跟不上播放进度时，系统会跳过过期窗口，预览仍可显示对应画面。实际检测 FPS 按处理窗口数除以检测总用时计算。

ARD-MAV 按各片源帧率回放，多数为 29.97 FPS，1080p 的 `phantom47` 为 29.77 FPS。Cam3 是变帧率视频，表中的历史测试按平均 21.237 FPS 匀速回放，每帧间隔约 47.1 ms。该次运行处理了全部 10,931 个窗口，因此跳窗为 0。[Cam3 原始统计](mgmd-linux/outputs/tables/mfe_4k_cam3_live_20261218.json)

## 运行演示

### 本机一键预览与换片

**默认窗口播放。** 预览按源分辨率编码和解码，按源视频显示时间戳（PTS）调度，Cam3 保留变帧间隔。首帧到达后窗口在鼠标所在屏幕居中显示，初始尺寸最多占可用宽高的三分之二，宽度上限 1920 像素。可拖动窗口边缘缩放，按 `F11` 切换全屏，按 `Esc` 返回窗口。

左上角 `Detect FPS` 显示过去一秒内完成的检测窗口数，包含无目标的检测，跳窗不计。首秒显示 `--`。`Source` 显示源帧率，变帧率视频显示平均值。

在 `mgmd-all-in-gpu` 目录打开 PowerShell，启动 Docker Desktop。已部署的工作站直接运行下面任一条命令。脚本会依次启动主容器和显示容器，按原始分辨率检测并开启 NVENC 异步预览。

```powershell
.\preview.ps1 1080p phantom70
.\preview.ps1 4K phantom70
```

**手动选择 LAC、LAD 和预览**。使用 `-Choose` 在启动前依次输入 `On` 或 `Off`，直接回车保留提示中的值。也可以在命令行分别指定，未指定的项默认开启。

```powershell
.\preview.ps1 4K phantom08 -Choose
.\preview.ps1 1080p phantom30 -LAC On -LAD Off -Preview On
.\preview.ps1 4K phantom08 -Preview Off
```

| LAC | LAD | 发布内容 |
|---|---|---|
| On | On | 方案 B 完整检测，连续三帧确认后复用 |
| On | Off | 通过 LAC 的 TF 轨迹框和分类概率 |
| Off | On | 对所有 TF 候选直接执行 LAD，候选密集时可能明显降速 |
| Off | Off | 全部 TF 轨迹框，分数 0 表示没有模型评分 |

关闭任意模型时不复用已确认轨迹。关闭预览时继续检测、发布 ROS 消息并保存日志，不启动显示容器或查看器。选项在启动时生效，下一次启动可重新选择。

**第一个参数选分辨率，第二个参数选视频。** 换片时用片单中的完整名称，如 `phantom08`，保留前导零，省略 `.mp4`。默认播放 1080p 的 `phantom70`。等上一段播放结束后再启动下一段。

```powershell
# 查看各自的片单
.\preview.ps1 1080p -List
.\preview.ps1 4K -List
```

1080p 提供 15 段 ARD-MAV 视频。4K 提供 `phantom08`、`phantom30`、`phantom58`、`phantom63`、`phantom70` 和 `cam3`。两种分辨率分别读取对应的源文件。

本机默认运行目录为 `/home/valuelesser/mgmd-demo-options`。首次部署请按 [工作站部署步骤](DELIVERY.md#在当前工作站部署) 准备环境，在命令末尾加 `-Stage $stage` 指定部署目录。批量运行与导出 JSON 见 [全量回放与评分](DELIVERY.md#回放与评分)。


## GPU 检测流程

| 环节 | 实现 |
|---|---|
| 解码 | NVDEC 将视频解码到显存，检测与预览复用原始帧。 |
| 运动前景提取（MFE） | 全分辨率 LK 配准后计算双向差分。CUDA 合并掩膜、执行形态学操作，并用 `score` 内核为 RANSAC 假设评分。 |
| 轨迹过滤（TF） | 用运动轨迹筛选候选，关联前过滤无可用匹配的行。1080p 和 4K 的候选最小面积分别为 15 和 60 平方像素。 |
| 局部分类与检测（LAC / LAD） | 1080p 和 4K 默认使用[方案 B](mgmd-linux/docs/SPEC-CONDITIONAL-CUDA.md)与 TensorRT FP16，GPU 决定轨迹复用、筛选和分批。部署时需用 CUDA 12.4 或更高版本编译条件图。 |
| 异步预览 | GPU 叠加目标框和运行信息，NVENC 按原始分辨率编码 H.264。查看器用 NVDEC 解码预览流，CUDA 转换为 RGB 后传给 Qt 缩放绘制。预览队列可替换等待帧，实际绘制 FPS 可能低于源帧率。 |

[优化细节](mgmd-linux/docs/MGMD-4K-PROGRESS.md#当前主分支的优化) · [三段同条件对照](mgmd-linux/outputs/tables/hd_score_nvenc_20261221.md#三段同条件对照) · [Windows 原生播放器与 ROS 展示](mgmd-linux/README-showcase.md)

## ROS 与离线复现

以下内容介绍 ROS 三节点演示和离线论文复现。ROS 演示通过话题传递图像与检测结果，可使用 rqt 调试或录制视频。

<details>
<summary>ROS 三节点流程与仓库目录</summary>


```text
视频文件
        ↓
video_source → /camera/image_raw
        ↓
detector_node：MFE → SORT/TF → LAC → LAD
        ↓
/mav/detections
        ↓
visualize_node → /mav/debug_image → rqt_image_view
        └─────→ 带框视频，可选 NVENC 编码
```

- **MFE**：通过帧间运动、图像配准和差分生成候选区域。
- **TF**：使用 SORT 和轨迹运动判据过滤候选。
- **LAC**：分类候选是否可能为无人机。
- **LAD**：局部检测并精修目标框。

ROS 检测使用 Python 3.8 和 ONNX Runtime，直接在检测节点内调用算法。离线版使用独立的 Python 3.11 环境。

## 目录

| 路径 | 内容 |
|---|---|
| `mgmd-linux/mgmd/` | 阶段一算法、标注加载和评测实现 |
| `mgmd-linux/mgmd_onnx/` | ROS 使用的 ONNX 模型包装、加速跟踪器、帧窗口 |
| `mgmd-linux/ros1_ws/` | ROS 节点、消息和 launch 文件 |
| `mgmd-linux/scripts/` | 环境、启动、评测、导出和打包脚本 |
| `mgmd-linux/tests/` | 算法与帧窗口测试 |
| `mgmd-linux/outputs/` | 运行日志、结果表格和演示视频 |
| `mgmd-linux/docs/SPEC.md` | 阶段一规格、结果与论文偏差记录 |
| `mgmd-linux/docs/SPEC-ROS.md` | 当前 ROS 阶段的事实源和维护记录 |
| `paper/` | PRD 和论文资料 |
| `tracking/` | 历史工程与第三方代码，非当前主开发入口 |
| `deliverables/` | 单独分发的演示视频交付包 |

</details>

## 环境与外部资产

<details>
<summary>ROS 与离线环境、数据路径及构建命令</summary>


已验证环境为 Ubuntu 20.04、ROS1 Noetic、NVIDIA RTX 3050 Laptop GPU。ROS 使用 `.venv38`（Python 3.8、PyTorch 2.4.0、ONNX Runtime GPU 1.19.2）；离线使用 `.venv`（Python 3.11、PyTorch 2.5.1）。FFmpeg 用于视频编码，`rqt_image_view` 用于实时显示。

下文的 ROS 示例使用已配置工作站的路径。数据集、模型权重、虚拟环境和编译产物需要另行准备，部分脚本仍含本机绝对路径。

| 资产 | 配置方式 / 当前位置 |
|---|---|
| ARD-MAV 视频与 XML 标注 | `MGMD_ARD_ROOT` 指向包含 `videos/`、`Annotations/` 的目录；未设置时自动探测本机数据盘 |
| 模型权重 | `mgmd-linux/mgmd/config.py` 中 `WEIGHTS_DIR`，当前为 `/home/gaoduan/tracking/data_raw/mgmd_weights` |
| ROS ONNX 模型 | 权重目录下的 `lac.onnx`、`yolov5s_GLAD-crop.onnx` |
| YOLOv5 v6.0 源码 | `MGMD_YOLOV5_DIR` 可覆盖，默认 `/home/gaoduan/tracking/third_party/yolov5-v6.0` |

在已安装 Noetic 的 Ubuntu 20.04 上，可参考以下命令重建 ROS Python 环境与工作区。新机器应先核对上述路径，以及 `scripts/env_setup_ros38.sh`、`scripts/ros_env.sh` 中的工程路径。

```bash
cd /home/gaoduan/毕业设计/mgmd-linux
bash scripts/setup_env38.sh
source /opt/ros/noetic/setup.bash
cd ros1_ws
catkin_make -DPYTHON_EXECUTABLE=/home/gaoduan/毕业设计/mgmd-linux/.venv38/bin/python
```

需要重新导出模型时，使用准备好依赖和原始权重的离线环境执行 `scripts/export_onnx.py`；详细要求见 [SPEC-ROS §13–15](mgmd-linux/docs/SPEC-ROS.md)。

</details>

## ROS 视频演示

<details>
<summary>使用 rqt 回放、录制与配置分辨率</summary>


```bash
cd /home/gaoduan/毕业设计/mgmd-linux
bash scripts/demo_live.sh phantom70 6 1349 rqt
```

脚本加载 ROS 与 CUDA 环境，启动三个节点、NVENC 录制和展示窗口。窗口下拉框选择 **`/mav/debug_image`**。

参数依次为视频名、源发布频率、最多发布帧数、是否打开窗口。该脚本固定输出 **960×720**，录制文件为 `outputs/ros_viz/live_demo.mp4`，再次启动会覆盖；脚本也会停止此前的项目 ROS 演示进程。

```bash
# 查看日志
tail -f /tmp/demo_live/launch.log

# 停止演示并完成录制收尾
bash scripts/demo_live.sh stop
```

### 手动启动与分辨率设置

```bash
cd /home/gaoduan/毕业设计/mgmd-linux
source /opt/ros/noetic/setup.bash
source ros1_ws/devel/setup.bash
source scripts/env_setup_ros38.sh

roslaunch mav_tracker_nodes track.launch \
  video:=phantom68 rate:=6 limit:=1349 loop:=false \
  width:=1920 height:=1080 device:=cuda \
  out_video:=/home/gaoduan/毕业设计/mgmd-linux/outputs/ros_viz/phantom70_manual.mp4
```

`roslaunch` 可在本机没有 ROS master 时自动启动它。另开终端显示结果：

```bash
source /opt/ros/noetic/setup.bash
rosrun rqt_image_view rqt_image_view /mav/debug_image
```

在 `roslaunch` 终端按 **Ctrl+C** 停止，等待视频保存完成。视频源到达帧数上限后停止发送，其他节点可能继续等待，仍需结束 launch。

| 参数 | 含义 | `track.launch` 默认值 |
|---|---|---|
| `video` | 数据集视频短名或视频完整路径 | `phantom30` |
| `rate` | 视频源发布频率，不是检测 FPS 保证值 | `30` |
| `limit` | 最多发送帧数，0 表示不限 | `0` |
| `loop` | 文件结束后循环播放 | `true` |
| `width` / `height` | 输入图像缩放尺寸，两者设为 0 保持原图 | `960` / `720` |
| `device` | 推理设备 | `cuda` |
| `visualize` | 启用画框、调试图发布与可选录制节点 | `true` |
| `out_video` | 带框视频保存路径 | 项目下 `outputs/ros_viz/track.mp4` |
| `encoder` | 编码方式 | `nvenc` |
| `frame_delta_predict` | 跟踪按实际视频帧间隔预测 | `true` |
| `association_radius_factor` | 未匹配框补关联的距离门限系数，0 关闭 | `2.0` |

**CUDA 环境脚本不能省略。** 即使设置 `device:=cuda`，动态库加载失败时仍可能退回 CPU。日志中应确认 `LAC provider=CUDAExecutionProvider` 和 `LAD provider=CUDAExecutionProvider`。

</details>

## 离线评测

以下命令使用已有 `.venv`，按推荐配置评测单个视频：

```bash
cd /home/gaoduan/毕业设计/mgmd-linux
source scripts/env_setup.sh
"$PY" scripts/run_testset.py --video phantom70 \
  --modules mfe,tf,lac,lad --mfe-preset recommended \
  --d-min 0.02 --device cuda --out-suffix manual --force
```

去掉 `--video phantom70` 会运行配置中的 15 个测试视频。输出位于 `outputs/logs/testset/manual/`。评测使用 **IoU≥0.25、匈牙利一对一匹配**。

离线脚本默认只评测实际处理的中心帧。与 ROS 比较时应统一标注帧范围，把未处理帧计入漏检；ROS 图像与检测结果用 `header.stamp` 对齐，不能直接用检测消息的 `header.seq` 作为原视频帧号。

## 检查与交付

```bash
cd /home/gaoduan/毕业设计/mgmd-linux
# 运行轨迹与帧窗口测试
.venv/bin/python -m pytest tests/test_tf_fast_gap.py tests/test_ros_frame_window.py tests/test_tf.py -q

# 加载 ROS 环境后查看话题
rostopic list
rostopic hz /mav/detections

# 打包演示视频
bash scripts/pack_deliverables.sh
```

需求背景见 [PRD](paper/prd_mgmd_reproduction.md)，阶段一详见 [SPEC](mgmd-linux/docs/SPEC.md)，ROS 的实际实现、偏差和当前状态以 [SPEC-ROS](mgmd-linux/docs/SPEC-ROS.md) 为准。
