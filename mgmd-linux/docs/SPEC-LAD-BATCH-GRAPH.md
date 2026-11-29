# SPEC-LAD-BATCH-GRAPH · LAD 实际候选数组批与单候选 CUDA Graph

版本 0.1.0，2026-11-29。基线为实验分支 `8257d56`。两项由 GPU 常驻 ROS 文件回放路径提供，`track_gpu.launch` 和 `showcase.launch` 均支持，开关默认关闭。

| 参数 | 生效方式 |
|---|---|
| `lad_batch:=true` | 对确认复用和 LAC 筛选之后需要 LAD 的候选，按当前视频窗口的实际数量提交。支持 2、3、4 候选，超过 4 的候选依序分组，末组按剩余数量提交。 |
| `lad_graph:=true` | 对单候选和多候选分组后的单候选余数，重放固定输入输出地址的 CUDA Graph。每条计算流分别初始化会话、Graph 和缓冲区。 |

组批裁剪在显存内完成，候选按原顺序做各自的 NMS 并还原坐标。启动时对 2、3、4 三种批大小各预热一次。组批会改变实际的卷积批形状，因此浮点结果可能发生变化。单候选 CUDA Graph 使用原先的 FP32 模型，捕获推理、拆头拼接和 NMS，重放后先复制选中框，再还原坐标。两项可以独立打开或同时使用。

在容器内加载 `scripts/showcase_env.sh` 后，使用独立 ROS master 端口启动单流回放。下例使用当前实验容器中构建的 CUDA 库，Windows 原生预览通过 `preview_ros_native.ps1 -MasterPort 11805 -FrameRate 30000/1001` 接收。

```bash
ROS_MASTER_URI=http://127.0.0.1:11805 ROS_IP=127.0.0.1 \
roslaunch -p 11805 mav_tracker_nodes showcase.launch rqt:=false dual_stream:=false \
  resident_library:=/tmp/mgmd-current-6d7147a.WDwkk8/resident.so resident_split_head:=true \
  ransac_graph:=true gray_library:=/tmp/mgmd-mfe-exp-gray.so \
  morphology_library:=/tmp/mgmd-mfe-motion.so warp_diff_library:=/tmp/mgmd-mfe-motion.so \
  lad_batch:=true lad_graph:=true
```

## 结果对拍

在 phantom30、phantom70、phantom76 各连续处理 150 个窗口，并保留 12 窗预热。用同一批经过确认复用和 LAC 筛选的候选，分别执行原路径和优化路径。对拍时将原路径的检测返回给跟踪确认，确保后续窗口的候选相同。

- 每种配置均覆盖 193 次有候选的 LAD 调用，共 357 个候选。候选数覆盖 1–6，包含整批及分组余数。
- 仅 Graph 的 193 次调用输出逐值相同。
- 两种组批配置的检测行数、轨迹 ID 和输出顺序全部一致。最大框坐标偏差为 1 像素，最大置信度绝对偏差为 0.00071。

## 固定窗口吞吐

RTX 3050 Laptop GPU，1080p，单流，开启 GPU 常驻、LAD 拆头、三帧确认复用与已有四项 MFE 优化。三段视频各使用相同的 150 个源窗口，每种配置每片运行一次。保留 ROS 预览发布，Windows 播放器未订阅。下表按视频等权平均，LAD 均值包含该窗无候选进入 LAD 的情况。

| 配置 | 处理 FPS | LAD 均值 |
|---|---:|---:|
| 基线 | 52.59 | 4.46 ms |
| 仅组批 | 52.13 | 3.24 ms |
| 仅 Graph | 53.99 | 2.67 ms |
| 组批与 Graph | 56.47 | 2.58 ms |

## 实时原生预览

Windows FFplay 订阅 1080p BGR 预览，源节拍 30000/1001 Hz。每片每种配置从相同起点读入 452 帧，形成 450 个源窗口。三个视频的处理 FPS、阶段耗时及各片延迟 P95 等权平均，跳窗数跨片合计。延迟终点为 ROS 预览发布。

| 配置 | 处理 FPS | LAD 均值 | LAD P95 | 跳窗 / 1,350 | 预览发布 P95 |
|---|---:|---:|---:|---:|---:|
| 基线 | 27.58 | 5.90 ms | 24.12 ms | 103 | 111.21 ms |
| 仅组批 | 28.27 | 4.43 ms | 15.18 ms | 71 | 110.92 ms |
| 仅 Graph | 28.62 | 2.76 ms | 9.47 ms | 55 | 105.48 ms |
| 组批与 Graph | 28.48 | 3.14 ms | 12.63 ms | 62 | 108.63 ms |

每片各运行一次，实时调度会随运行耗时处理不同的窗口。仅 Graph 在这组实时预览中平均处理 FPS 最高，两项同时开启在固定窗口组的平均吞吐最高。另用 phantom30 验证两项同时开启的双流路径及单流未拆头路径，分别处理 80 窗和 30 窗，均零跳窗。

[逐片数据与对拍记录](../outputs/tables/lad_batch_graph_20261129.json)
