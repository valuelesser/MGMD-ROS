# 方案 C · 自定义 CUDA 推理和轨迹复用

`spec_version: 0.5.0` · `SPEC-ROS: 2.4.49` · 2026-12-30 · `master` · 混合精度实现 `67ae7e9`

主分支默认运行 §11 的混合精度实现，工作站入口见 §12。§10 保留 FP32 基准（`0cf12f2`），早期实验保留在 `exp/custom-cuda-inference`（`c273d5f`）。

主分支的 1080p、4K 与 ROS GPU 回放默认使用方案 C。TF 数量、候选分流、LAC 和 LAD 推理、轨迹确认与复用留在显存。现行运行和验收见 §11–13，历史结果见 §7–10。相关记录见 [GPU 常驻计算实验](SPEC-ALL-IN-GPU.md) 和 [ROS 规格 §36](SPEC-ROS.md#36-自定义-cuda-推理实验2026-12-29)。

## 0. 维护与提交

1. 遵循 [根目录 AGENTS.md](../../AGENTS.md) 和 [SPEC-ROS §0](SPEC-ROS.md)。每轮功能变更递增本规格及阶段二版本，在本文 §6 和 SPEC-ROS §0.1、§8 追加日期、原因、影响的验收项和结论。偏差同步写入 SPEC-ROS §7。保留历史测量值，纯文档变更说明范围。阶段一代码和 PRD 保持冻结。切换默认后端须记录决策和对照结果。
2. 在独立目录核对源码、依赖和模型，并记录运行命令、设备、输入范围、阈值、对照方法及失败项。每次改动至少跑受影响用例。改推理或复用逻辑时复测 §4 全片。未测项必须注明。诊断失败或对照差异如实归档，不得将实验通过等同于允许切换默认后端。
3. 实现、两份规格和轻量测试摘要同一次提交。只显式暂存相关文件，检查 `git diff --check`、`git diff --cached --check` 和 `git diff --cached --name-status`。模型、引擎、动态库、视频、rosbag、原始日志及第三方依赖不入库。新增演示按主规格登记。
4. 提交格式为 `ros: <变更> (SPEC-ROS §36)`，纯文档可加 `[doc-only]`。提交后执行 `git show --stat HEAD` 和 `git status -sb`。按 V9 推送当前分支至 origin，用 `git ls-remote origin refs/heads/<当前分支>` 对照 `git rev-parse HEAD`。报告哈希、测试、未提交内容与推送状态。禁止强推。

§1–5 保留 0.1.0 的设计、实验和当时的限制，后续实现及验收以 §7 起的记录为准。

## 1. 范围与接口

- [run.sh](../scripts/experiments/custom_cuda/run.sh) 编译隔离的共享库。[verify.py](../scripts/experiments/custom_cuda/verify.py) 读取一次 NVDEC 视频流，使用 1080p 的 score MFE、最小面积 15 和稀疏 TF，向自编引擎和 TensorRT 10.7 FP16 分别交付相同的 TF 缓冲区。两边独立维护确认状态，按中心帧顺序推进。跳过片头 25 帧后，第一幅图像序号为 0，XML 帧号为序号加 1。
- [engine.py](../scripts/experiments/custom_cuda/engine.py) 仅在初始化解析两份固定的 ONNX 导出，按 SHA-256 拒绝未知文件，预分配显存，捕获静态 CUDA Graph。每窗口在同一非默认流提交 BGR 帧、TF 的 xyxy、ID、有效数、状态和帧号。窗口提交和外部验证仍由 CPU 执行。
- [engine.cu](../scripts/experiments/custom_cuda/engine.cu) 按有效数稳定划分已确认和新轨迹。前一窗口同 ID 已确认时保留当前 TF 坐标、历史置信度。未确认轨迹须连续三帧通过，断帧重计，空窗清空确认。只以最终输出构造下一次快照。先输出新验证结果，再输出复用结果。
- LAC 沿用原裁剪插值，新增可选的设备计数参数，保留原 `crop` 导出接口。FP32 CUDA 实现两次卷积池化和三层全连接，以第二个 logit 大于等于第一个判断概率达到 0.5。LAD 按 320×320 裁剪，自编卷积、SiLU、残差、池化、拼接、最近邻放大和三尺度解码。复用 GPU 稳定排序与现有 CUDA NMS，置信度严格大于 0.5，IoU 阈值 0.45，取最靠近裁剪中心的框。
- 自编路径没有调用 TensorRT 或 ONNX Runtime 执行网络。PyTorch 管理张量、图回放和排序。无效槽位的卷积块提前返回。零有效数仍提交固定图、清零、排序和 NMS，仍有固定开销。当前按顺序扫描分流，尚未优化大规模轨迹关联。

## 2. 容量、错误和数据传输

TF 轨迹池 12288，检测容量 3072。后端为每个窗口预留 3072 条有效轨迹、8 个 LAD 槽位。使用双精度结果矩阵，首行为帧号、输出数、待分类数、待 LAD 数、复用数、错误码、保留位。后续每行存 xyxy、分数、ID、连续次数。下一次提交会复用输出缓冲区。

错误 1、2 沿用 TF 状态，3 表示输入数越界，4 表示 LAD 超限。发生错误时输出行数为零，保留错误码与前一有效快照，验证程序停止并报告。禁止裁掉多余目标后继续评分。生产化需补齐 GPU 续批及极端容量验证。

探针只包围 `Engine.step`。覆盖设备输入复制、图提交和状态更新所在的主线程 CUDA Runtime 调用。开始前执行 16 字节回传作阳性对照。事件计时结束后才读取结果矩阵，执行参考推理、独立数值检查及评分。探针不覆盖驱动内部、其他线程或图中所有操作，不能据此证明全系统总线零传输。当前未将上游 MFE/TF、ROS、预览和输出回读纳入计时或传输统计。

## 3. 复现

使用现有 `mgmd-ros` 容器的 valuelesser 用户及 Linux LF 源码副本。在容器的独立 `mgmd-linux` 目录执行下列命令。运行副本需包含本次实验代码及同版本的 mgmd、mgmd_onnx 和 scripts。预先部署的 `$HOME/mgmd-demo` 提供环境、模型访问路径、TensorRT 包、引擎缓存、OpenCV CUDA 和 CUDA 动态库。实验只读取部署目录，编译和日志写到每次独立的临时目录。

```bash
export HOME=/home/valuelesser
export MGMD_RUNTIME="$HOME/mgmd-demo"
bash scripts/experiments/custom_cuda/run.sh --windows 32
bash scripts/experiments/custom_cuda/run.sh --windows 1496
```

环境为 RTX 3050 Laptop、sm_86、CUDA 12.1、PyTorch 2.4.1+cu121。输入为 `/data/videos/phantom30.mp4`，SHA-256 为 `be5cc749038bfc664e094cf463129b5f044400d3d4c3a0f2fe239acd9be8d8a9`，标注在 `/data/annotations/phantom30`。运行会打印临时目录，其中 `trace.log` 保存探针调用，`summary.json` 保存对照结果。Windows 复制时应保留 shell 脚本的 LF 行尾。

## 4. 验收与实测

2026-12-29，先跑 32 窗冒烟，再做 1496 窗全片对照。32 窗输出 31 行、复用 27 行，数量、坐标和 ID 一致。全片结果以增加独立数值检查后的[最后一次完整记录](../outputs/tables/custom_cuda_phantom30_20261229.json)为准。逐窗结构差异计入摘要，程序成功退出只表示完成测试和硬断言，不能替代下表的发布判定。

| 验收项 | 实测 | 结论 |
|---|---|---|
| A1 真实输入吞吐量与边界 | 1496 窗累计 112601 条 TF 有效轨迹，1880 次 LAD 裁剪，单窗最多 7，8 槽未溢出。输出 1408 行，其中 1107 行复用 | 该片容量足够 |
| A2 状态与异常 | 真实目标重复构造，覆盖空窗、断帧、三帧确认、全复用、混合顺序、消失重现、满槽、超限不覆盖状态、TF 计数越界与错误传递 | 通过 |
| A3 FP32 前向计算 | 用 ORT CPU FP32 对照首个有效 LAD 批次和结构差异窗口中本引擎的全部有效裁剪。2172 条 LAC 的 logit 最大绝对差 8.82e-6，二分类判断一致。53 条 LAD 的 xywh 最大绝对差 0.000592 像素以内，概率差 2.81e-6 以内 | 通过，logit 和概率上限 1e-4，xywh 上限 0.05 像素 |
| A4 主机交互 | 已知 D2H 和等待被探针捕获。1496 次 step 仅拦截到 5984 次设备间复制，未捕获 H2D、D2H、流或事件主机等待 | 限 §2 标记范围通过 |
| A5 与 TensorRT 逐窗一致 | 25 窗存在数量、ID 序列或坐标差异。8 窗 LAD 输入数不同，1 窗输出 ID 序列不同，17 窗 ID 相同但框不同。分类可重叠。ID 相同窗口最大坐标差 2 像素、置信度差 0.005819 以内 | 未通过 |
| A6 门限与评分 | 同一组 MFE 和 TF 输入，全时间轴包含首尾帧，沿用 1080p 的 IoU ≥ 0.25，方案 C 多 1 个误检 | F1 不下降要求未通过 |

| 后端 | TP | FP | FN | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 自编 CUDA FP32 | 1205 | 203 | 293 | 85.5824% | 80.4406% | 82.9319% |
| TensorRT FP16 | 1205 | 202 | 293 | 85.6432% | 80.4406% | 82.9604% |

摘要中的 `seq` 从 0 起算。两组计数数组按待分类、待 LAD、复用排列，`rows` 按自编、TensorRT 排列。第 1180 帧（seq 1179）两边都有 104 条待分类轨迹和 1 条复用轨迹，LAD 输入分别为 3 和 2，输出分别为 2 和 1。其余窗口输出 ID 序列一致。全片待分类与复用数逐窗一致。候选数量的差异发生在 LAC 筛选处，尚未逐层证明其根因。不同 ID 序列下不计算位移，摘要中的零值为占位值。

CUDA 事件剔除前两窗后，1494 窗 step 平均 14.80 ms、P95 34.18 ms。无 LAD 输入的 429 窗平均 2.79 ms，有 LAD 输入的 1065 窗平均 19.64 ms。结果仅用于本机离线诊断。两后端交替执行且有额外对照，未测端到端实时 FPS 或对 TensorRT 的加速比。

## 5. 发布限制和后续验证

当前保留为独立原型。进一步工作依次检查第 1180 帧的阈值边界、实现设备端续批，复测精度与容量，再扩大到 1080p 和 4K 测试集。接入 ROS 前需要对完整计算区间做驱动级传输与同步检查，验证异步输出、跳帧、预览、显存峰值和实时吞吐。未经验证不得将本片结果推广到其他模型、视频或默认部署。

## 6. 版本与修正记录

| 版本 | 日期 | 对应提交 | 内容与原因 | 影响 |
|---|---|---|---|---|
| 0.1.0 | 2026-12-29 | 548ab1b | 首次实现自编 CUDA 推理和显存确认状态，验证动态筛选能否脱离主机计数 | A1–A6，A5/A6 未通过，未切换默认后端 |
| 0.2.0 | 2026-12-29 | 基于 548ab1b | 定位 LAC 边界差异，GPU 自主续批，调整卷积计算分块，增加跨片验证及 ROS 显式接入 | A1–A6、§7–9，保留 FP32 判定 |
| 0.3.0 | 2026-12-29 | 基于 b95e563 | 按用户决定统一 GPU 回放后端，隔离旧对照，补齐评分与部署脚本 | §10、RD-15。保留原 A5/A6 结论 |
| 0.4.0 | 2026-12-29 | 基于 0cf12f2 | 验证 57 层 LAD 卷积采用 FP16 操作数的收益和误差 | §11、RD-16、A1–A6。原 FP32 数值等价条件未通过 |
| 0.5.0 | 2026-12-29 | 基于 67ae7e9 | 主分支默认使用混合精度，统一 Windows 原生回放及 ROS 展示入口 | §12、RD-17，沿用 §11 的误差记录 |
| 0.5.0 验证 | 2026-12-29 | 06ba1bb | 增补全测试集配对结果、ROS 订阅和带预览回放 | §13，仅补充验证记录 |
| 0.5.0 验证 | 2026-12-30 | 06ba1bb | 复测历史低帧率 4K phantom08 | §14，仅补充五轮实播对照 |

## 7. 定位、续批和卷积

### 7.1 第 1180 帧

使用 §3 同一片源，对 LAD 输入数量不同的窗口取出 32×32 的同一组 RGB 裁剪。确认两种实现的待分类 ID 及顺序相同，并验证 TensorRT 直接使用自编后端的裁剪张量和使用其原裁剪函数的分数相同。逐个收集分类结果跨过 0.5 的轨迹，见[续批版全片诊断](../outputs/tables/custom_cuda_batch_20261229.json)的 `lac_boundaries`。

第 1180 帧 ID 27376 的 TF 框为 [652,751,658,759]。自编 CUDA FP32 的正类概率为 0.50440753，ORT CPU FP32 为 0.50440721，TensorRT FP16 为 0.49703983。该帧 XML 仅有 [399,453,440,474]，该轨迹对应的裁剪范围覆盖不到标注。两条路径在分类门限处已经分歧。由此定位到后端数值差异，未将误差进一步归因到某个内部层。全片 8 个数量差异窗口中两种 FP32 实现的门限决策均相同。维持原权重与 0.5 门限，不针对单帧调参。

### 7.2 设备端续批

采用 CUDA 12.1 支持的[设备图尾启动](https://developer.nvidia.com/blog/enabling-dynamic-control-flow-in-cuda-graphs-with-device-graph-launch/)。脚本用 `-rdc=true` 编译并在单一流上传两张图。第一张执行有序划分、LAC 和压紧，只有 LAD 数量为正才从设备启动第二张。第二张每批最多 2 个 ROI，按原始索引裁剪、计算、稳定排序和 NMS，追加结果后更新偏移与剩余数。尚有输入就从设备重新启动自身。CPU 只提交入口图和后续结果处理，不读取批次数。

输出索引、原点和结果按有效轨迹容量 3072 分配，复用与新结果只在所有批次完成后合并一次。计数向量分别存待分类数、剩余数、复用数、错误码、已处理数和 LAD 总数。输出包使用总数。错误 4 从本版开始表示设备图调度失败。原有状态 1–3 保留。处理失败时不更新有效快照。

测试覆盖零输入、复用与新目标混合、跨批及尾批、25 个重复真实目标跨 13 批的 ID 顺序与框分数一致性、越界和 TF 错误。验证中发现并修正了首次续批原型把处理后的剩余数写入总数字段的问题。0.2.0 的独立 FP32 对照覆盖所选窗口的全部 LAC 输入和每个窗口最后一批 LAD 暂存输入，分别为 2172 和 37 条。其余批次通过全片最终结果及跨批用例检查。

### 7.3 计算与验证

卷积每块由 16×16 个线程计算 64×64 个输出，每线程保留 4×4 个累加器，按原 K 顺序累加，对 1×1 卷积直接索引。推理分数排序只保留能进入 NMS 的项，同分按原始顺序处理。无 LAD 输入时不启动第二张图。图内缓冲区由引擎持有，跨帧复用。

复跑 §3 全片，剔除前两窗的 step 均值从 14.80 ms 降至 9.36 ms，P95 从 34.18 ms 降至 22.74 ms，无 LAD 输入均值从 2.79 ms 降至 0.94 ms。这是整组修改的同片测量，未单独分离卷积、缓存及调度收益。回传阳性对照改为 24 字节，标记范围仍仅观察到 5984 笔 D2D。相比 §4，同一片上的输出行数、复用数、评分和对照差异统计均保持不变。A5、A6 仍未通过。

## 8. 全测试集离线验证

在 §3 的环境下运行 `bash scripts/experiments/custom_cuda/run.sh suite`。脚本在每段开始前重置 TF、灰度缓存和确认状态。每个分辨率使用独立进程，同窗共享 MFE/TF，保留两边独立的三帧确认。按源序号连续处理全部中心窗口，不启用实时丢窗、ROS 和预览。每片完成后写 JSON，使用 `python3 scripts/experiments/custom_cuda/report.py <实验目录>` 检查覆盖率和两边 GT 数量并按 TP、FP、FN 汇总。分段计时仅覆盖方案 C 的 step。

1080p 采用既有 manifest、片头偏移和全时间轴 IoU ≥ 0.25，4K ARD-MAV 使用 5 段转码源、缩放标注和中心帧 IoU ≥ 0.5。Cam3 的 10933 帧采用可见且未出框中心、半径 20 px，每帧至多一个匹配。默认读取 `/workspace/MGMD-ROS/tracking/data_derived/gt/D4_cam3.csv`，可用 `MGMD_CAM3_GT` 覆盖。本机演示目录中的 CSV 软链接失效，已核对工作区与两份历史数据的 SHA-256 一致。

[全片逐段统计](../outputs/tables/custom_cuda_suite_20261229.json)共 21 段、47593 个中心窗口。8360 窗需要多批，最大窗口有 24 个 LAD 输入。单窗差异按框坐标或 ID 序列变化统计，不包含单纯置信度变化。不同组的匹配规则不同，分别汇总。

| 视频组 | 窗口 | 续批窗口 | 框或 ID 差异窗口 | 方案 C 的 TP / FP / FN | 方案 C F1 | TensorRT F1 |
|---|---:|---:|---:|---|---:|---:|
| 1080p ARD-MAV | 28307 | 6332 | 459 | 18185 / 6810 / 9903 | 68.5153% | 68.5217% |
| 4K ARD-MAV | 8355 | 1837 | 75 | 4102 / 1245 / 4177 | 60.2084% | 60.2466% |
| 4K Cam3 | 10931 | 191 | 50 | 4263 / 344 / 3010 | 71.7677% | 71.8337% |

三组均未达到 F1 不下降的原切换条件，后续采用方案 C 的决定见 RD-15。离线评分没有实时跳窗，不能直接与默认预览的实播指标对比。

## 9. ROS 接入

在容器的实验副本进入 `mgmd-linux`，确保 `ros1_ws/src` 包含本版脚本和 launch 文件，已配置 ROS Noetic 和生成的消息。保留 Linux 可执行权限。脚本编译到独立目录，借用已部署的 MFE、TF、NMS 库，ROS 分支不加载 TensorRT 引擎。默认绑定本机 11964 端口，可通过 `MGMD_REPLAY_PORT` 覆盖。端口已有 master 时拒绝启动。

```bash
# 1080p 实时，无预览
bash scripts/experiments/custom_cuda/run.sh ros video:=/data/videos/phantom30.mp4 decoder_leading_frames:=25 limit:=1498 rate:=29.97002997002997
# 4K 对应片源
bash scripts/experiments/custom_cuda/run.sh ros video:=/tmp/mgmd-ard-30-phantom30.mp4 limit:=1498 rate:=29.97002997002997
# 自动启动独立 master、真实订阅器和三次回放
bash scripts/experiments/custom_cuda/run.sh ros-test
```

0.2.0 接口为 `track_gpu.launch` 的可选参数 `custom_cuda_library`。仅支持单流 parity、OpenCV NVDEC、驻留库、score MFE、两级模型和三帧确认。独立 LAD 图和批处理开关关闭。新适配器从显存 TF 计数进入引擎，预热结束重置 TF、灰度缓存和确认状态。为分开记录 LAC 与 LAD，ROS 模式在调度图前单独提交同一组 LAC 内核并记录 CUDA 事件。整个窗口仍由主机提交。结果包的保留位在发布前填入 MFE 候选数。

ROS 边界每处理窗口异步复制一次固定结果缓冲区（3073×7×8 = 172088 字节），在构建消息前等待该复制完成。主机解析有效行并通过 `/mav/detections` 发布 DetectionArray。未将这个等待或 ROS 通信计入 §7 的探针范围。此版本没有消除输出等待或将原有预览全部迁往 GPU。

### 9.1 实测与限制

对 phantom30 的两份源视频各读 1498 帧，单流、预热 12 窗、关闭预览，实时目标为 29.9700 FPS。[ROS 订阅摘要](../outputs/tables/custom_cuda_ros_20261229.json)来自真实 rospy 订阅器。断言覆盖消息数、图像尺寸、非空消息数、分阶段计时、ID 唯一性、置信度、框边界与来源。不限速的 1080p 还要求总检测数及复用数等于 §7 全片结果。

| 模式 | 收到消息 | 跳窗 | 输出行 | 复用行 | 检测 FPS |
|---|---:|---:|---:|---:|---:|
| 1080p 不限速 | 1496 | 0 | 1408 | 1107 | 59.83 |
| 1080p 实时 | 1496 | 0 | 1408 | 1107 | 29.94 |
| 4K 实时 | 1490 | 6 | 1057 | 902 | 29.82 |

三次订阅均与处理窗口数相符，4K 跳过 6 个窗口。原 `track_gpu.launch` 不传 `custom_cuda_library` 的 34 帧回归完成 32 窗、跳窗 0，仍使用原图优化。首次接入时传入了 CudaMfe 不支持的 stream 参数，已改为在目标流上下文中构造。测试脚本沿用源码目录及隔离库目录的导入优先级，避免 4K 评分工具修改导入路径导致找不到裁剪库。

接入后再次执行 §3 的 1496 窗离线对照，摘要除 step 计时外与 §7 完全一致，复测均值 8.62 ms、P95 20.25 ms。两轮计时展示单机运行波动。

本轮未测试启用 GUI 或 NVENC 的新后端实播，未验证超过 24 个真实目标的场景及所有 3072 槽同时通过筛选的最坏时延，未对整条 ROS 链路作驱动级传输审计。

2026-12-29，`master` 从 `f0aa49e` 快进至 `c273d5f`，保留实验分支及原始测试摘要。在该合并点，方案 C 仍需显式启用，默认回放继续使用 TensorRT。此次仅更新合并状态和维护说明，保留 A5、A6 的验收结论。

## 10. 主分支默认方案

本节记录 0.3.0 时的 FP32 方案。当前默认精度见 §12。

用户指定方案 C 为主分支实现，取代 §9 的显式启用方式。采用 §7 的 FP32 内核、每批两个 LAD 候选和设备续批。保留 §8 中相对 TensorRT FP16 低 0.0064、0.0382 和 0.0660 个百分点的 F1 差异。本次没有改动网络、阈值、确认策略或评分口径，没有重跑 21 段离线评测。CPU 仍需解析模型、解码调度、提交窗口、等待输出、发布 ROS 消息并管理预览。

### 10.1 部署与维护

按[交付说明](../../DELIVERY.md#在当前工作站部署)在干净目录部署。编译脚本将 `mgmd-custom-cuda.so`、`sparse.so`、`edge.so`、`motion.so`、`score.so` 放在同一库目录，运行时从 `MGMD_GPU_LIBRARY_DIR` 读取。仅支持 1920×1080 和 3840×2160，最小面积分别为 15 和 60。新库或权重缺失时应中止。不得静默回退。LAD 使用设备图，原来的独立 `lad_graph`、`lad_batch` 保持关闭。

默认入口直接运行 `preview.ps1`、`track_gpu.launch` 或 `showcase.launch`，无需传入库名。检查日志中的 `Custom CUDA FP32`、`MFE experiment=score`、候选最小面积和退出状态。保留旧版作为对照，ROS 传 `legacy_comparison:=true`，1080p 的启动及评分可用 `--baseline` 或 `--tensorrt`，分别写入 `logs-baseline` 或 `logs-tensorrt`。历史日志仍能评分，同组禁止混合不同后端。当前 Qt 允许缩放，1080p 评分使用编码和解码尺寸，旧日志缺解码尺寸时检查显示尺寸。帧率按浮点近似比较。

### 10.2 验收

在 RTX 3050 Laptop、CUDA 12.1、ROS Noetic 容器的独立目录 `~/mgmd-demo-cuda`，使用与 §8 相同的数据源和匹配阈值。以下命令在容器内执行。ROS 验证未传入后端、推理库或 TF 库参数。首轮评分发现 Qt 实际窗口 1280×720 与原图尺寸不同，修正校验后使用同一份原始记录复评。

```bash
cd ~/mgmd-demo-cuda
bash project/scripts/experiments/hd_native/run.sh "$PWD" phantom70
bash project/scripts/experiments/mfe_4k/run_4k.sh "$PWD" 70
source project/scripts/showcase_env.sh
python3 project/scripts/experiments/hd_native/score.py "$PWD" /data/annotations --videos phantom70
PYTHONPATH="$PWD/project/scripts/experiments/mfe_4k:$PYTHONPATH" python3 -c 'from score_4k_preview import score, Path; print(score(Path("logs"), Path("/data/annotations"), "70"))'
export ROS_IP=127.0.0.1 ROS_MASTER_URI=http://127.0.0.1:11964
mkdir -p roscases
python3 project/scripts/experiments/custom_cuda/ros_test.py "$PWD/roscases" roslaunch -p 11964 mav_tracker_nodes track_gpu.launch preview:=false rqt:=false profile_mfe:=false warmup_frames:=12
```

[回放与订阅摘要](../outputs/tables/custom_cuda_default_20261229.json)。phantom70 读入 1349 帧，按源 PTS 调度并启用 NVENC 和 Qt。两次 4K 分开保存，检测跳窗与预览替换分别统计。

| 分辨率 | 检测 FPS | 处理 / 跳窗 | 全时间轴 F1 | Qt 绘制 |
|---|---:|---:|---:|---:|
| 1080p | 29.96 | 1347 / 0 | 79.95% | 1330 |
| 4K 第一轮 | 20.76 | 1105 / 242 | 66.93% | 1107 |
| 4K 第二轮 | 28.53 | 1283 / 64 | 70.71% | 1272 |

phantom30 真实 ROS 订阅关闭预览，读入 1498 帧。1080p 不限速和实时均收到 1496 条消息、1408 个框，其中复用 1107 个，分别为 62.33 和 29.94 FPS。4K 实时为 29.88 FPS，收到 1493 条消息、1059 个框，复用 903 个，跳过 3 窗。另测 `showcase_terminal.ps1 -Limit 34` 命中方案 C，显式 ROS 旧后端对照也通过，两次均处理 32 窗，跳窗 0。

### 10.3 4K 性能对照

从旧版 `~/mgmd-demo` 和新版分别复制独立运行目录，核对预览的会话、时间戳、编码和查看器源码一致，先后用各自的 `run_4k.sh` 对同一 phantom70 执行一次带预览回放。两边均编码、解码 3840×2160，显示 1280×720。分项为 GPU 事件均值 / P95，单位 ms。记录在同一摘要的 `sequential_4k_phantom70_nvenc_qt`。

| 实现 | FPS | 跳窗 | MFE | TF | LAC | LAD | 全时间轴 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TensorRT FP16 | 29.96 | 0 | 7.74 / 10.84 | 3.14 / 7.47 | 2.08 / 3.86 | 1.80 / 6.12 | 71.56% |
| 方案 C FP32 | 28.22 | 78 | 10.10 / 16.08 | 2.86 / 8.34 | 2.26 / 5.16 | 7.16 / 22.61 | 69.86% |

LAD 均值增加 5.36 ms，MFE 增加 2.36 ms。源帧间隔约 33.37 ms，耗时较长的窗口影响实时覆盖。两次运行实际处理的窗口集合、内核、批次和精度都有差别，不能把全部差异归因于 FP32。§8 的同片离线结果中有 156 个窗口需要多批，两个实现完整处理时 F1 同为 71.56%。混合精度的后续验证见 §11。

## 11. LAD 混合精度实验

混合精度实现替换 LAD 的 57 层带 SiLU 卷积。权重在初始化转换为 FP16，输入在装入共享内存时转换为 FP16。每块 4 个 warp 计算 64×64 输出，WMMA 使用 FP32 累加。偏置、SiLU、层间缓冲、三个检测头、解码与 NMS 仍为 FP32。LAC、TF、确认、复用、设备续批和 ROS 调度均不变。选择精度发生在 CUDA Graph 捕获前。使用旧版库时需要重新编译。

### 11.1 复现

按 §10 在独立目录部署本分支，环境同 §3。工作站使用 `~/mgmd-demo-fp16`，`~/mgmd-demo` 仅为离线 TensorRT 对照提供依赖。当前 Windows 入口默认指向 `~/mgmd-demo-fp16`。容器内命令如下，复跑不同精度前分开保存输出。

```bash
cd ~/mgmd-demo-fp16
source project/scripts/showcase_env.sh
export MGMD_LAD_PRECISION=fp16
python3 project/scripts/experiments/custom_cuda/check_mixed.py "$PWD/project/lib"
MGMD_RUNTIME="$HOME/mgmd-demo" bash project/scripts/experiments/custom_cuda/run.sh pair
for prec in fp16 fp32; do
    export MGMD_LAD_PRECISION=$prec
    MGMD_RUNTIME="$HOME/mgmd-demo" bash project/scripts/experiments/custom_cuda/run.sh --windows 1496
    bash project/scripts/experiments/mfe_4k/run_4k.sh "$PWD" 70
    mkdir -p "$prec"
    cp logs/phantom70-live* "$prec/"
done
```

两种精度的 ROS 日志分别含 `Custom CUDA FP16/FP32`、`Custom CUDA FP32`。回放评分和离线汇总区分精度，避免合并不同精度的片段。

### 11.2 验收

[原始测试摘要](../outputs/tables/custom_cuda_mixed_20261229.json)。RTX 3050 Laptop，sm_86，CUDA 12.1，PyTorch 2.4.1+cu121。使用 `cuobjdump --dump-sass` 在编译库内确认 `HMMA.16816.F32`。独立逐层测试以随机输入和真实权重作对照，先舍入到 FP16 再以 PyTorch FP32 卷积计算，关闭 TF32。57 层共 26 种形状，覆盖 0、1、2 个有效槽位，检查无效输出未写入。最大绝对差 0.00013733，通过 `atol=1e-4, rtol=1e-4` 的联合比较。

按 §4 在 phantom30 的 1496 窗上复测。混合精度累计 112601 条 TF 轨迹、1880 个 LAD 输入，峰值 7，输出 1408 行、复用 1107 行。状态与越界用例通过。主机探针阳性对照有效，step 内只拦截到 5984 次 D2D。A3 按原 FP32 严格限值未通过。对照 ORT CPU 时，2022 条 LAC 的分类一致，35 条抽检 LAD 输入中原始候选 xywh 最大差 1.380 像素，概率最大差 0.002067 以内。混合精度验证保留有限性、分类与状态断言，单独报告原 FP32 限值的结果，不能将脚本正常退出解释为 FP32 数值等价。

混合精度与同窗 TensorRT 比较有 24 窗存在结构差异，F1 为 82.9319% 和 82.9604%，A5、A6 未通过。单独重跑自编 FP32 得到 112550 条 TF 轨迹，说明这两次独立运行输入已不同。使用 `pair` 模式在同一次解码和 TF 输出上比较自编的两种精度，分别维护确认状态。每窗先执行混合精度，再执行 FP32。两者只计 `Engine.step`，去掉头两个窗口的计时，精度覆盖全部窗口。新命令封装本轮直接调用的两条 `suite.py --pair-fp32` 测试，输出文件后缀为 `-mixed-vs-fp32.json`。

| 同输入片源 | 窗口 | 混合精度均值 / P95（ms） | FP32 均值 / P95（ms） | 框或 ID 有差异的窗口 | 两种精度 TP / FP / FN | 两种精度 F1 |
|---|---:|---:|---:|---:|---:|---:|
| 1080p phantom30 | 1496 | 6.86 / 16.12 | 8.99 / 21.43 | 3 | 1205 / 203 / 293 | 82.9319% |
| 4K phantom70 | 1347 | 6.95 / 18.29 | 8.58 / 22.93 | 1 | 882 / 236 / 465 | 71.5619% |

4K phantom70 的 NVENC/Qt 实播对照各一轮，均读取 1349 帧。先运行混合精度，再运行 FP32，保留原有调度和计时。两次处理的窗口不同，实播结果不用于推断纯数值误差。

| 精度 | LAD 均值 / P95（ms） | 检测 FPS | 处理 / 跳窗 | 全时间轴 F1 |
|---|---:|---:|---:|---:|
| 混合精度 | 5.47 / 17.21 | 28.99 | 1304 / 43 | 71.2003% |
| FP32 | 7.16 / 23.39 | 28.20 | 1268 / 79 | 71.2077% |

以上只验证两个片源，未重跑 21 段、Cam3、完整 ROS 订阅和所有容量的极限时延。本次实验完成后，用户指定混合精度为主分支默认方案。

## 12. 混合精度默认入口

`master` 已快进至 `67ae7e9`。工作站的 `preview.ps1`、`showcase.ps1`、`showcase_terminal.ps1`、`showcase_wslg.ps1` 统一使用 `/home/valuelesser/mgmd-demo-fp16`。原 `mgmd-demo-cuda` 保留为 FP32 历史部署。新部署须重新编译库，见[交付说明](../../DELIVERY.md#在当前工作站部署)。引擎启动时默认采用 `fp16`，如需同版本 FP32 对照，可在容器内设置 `MGMD_LAD_PRECISION=fp32` 后启动新进程。

本轮仅更新入口和文档。容器中 `engine.py`、`engine.cu` 和 `cuda_pipeline_node.py` 与主分支按 LF 规范化后 SHA-256 一致。四个 PowerShell 脚本语法检查通过，两个片单分别包含 15、6 段。通过以下命令验证 ROS 终端入口，不传精度或库路径。

```powershell
.\mgmd-linux\scripts\showcase_terminal.ps1 -Video /data/videos/phantom30.mp4 -Limit 34 -MasterPort 11532
.\mgmd-linux\scripts\showcase_terminal.ps1 -Video /tmp/mgmd-ard-30-phantom70.mp4 -Limit 34 -MasterPort 11532
```

两次均输出 `Custom CUDA FP16/FP32`，读取 34 帧、处理 32 窗、跳过 0 窗，进程正常退出。仅验证启动和后端选择，未重跑 GUI、全片或全测试集。见[启动摘要](../outputs/tables/custom_cuda_default_mixed_smoke_20261229.json)。

## 13. 混合精度全测试集验证

2026-12-29，仅做验证与记录，不改代码和默认参数。[逐片数据、各组汇总、ROS 订阅及预览摘要](../outputs/tables/mixed_validation_06ba1bb.json)中 `custom` 表示默认混合精度，`fp32` 表示同一版本的自编 FP32。此处对照对象与 §8 的 TensorRT 不同。

### 13.1 验证环境和复现

测试对象为 `master` 提交 `06ba1bb`。按[工作站部署步骤](../../DELIVERY.md#在当前工作站部署)使用独立副本。GPU 为 RTX 3050 Laptop，容器为 `mgmd-ros`。从 Git 归档提取 `mgmd-linux/{mgmd,mgmd_onnx,configs,scripts,ros1_ws/src}` 和 `tracking/data_derived/gt/D4_cam3.csv`，通过 `prepare_gpu_replay.sh` 复用已有基础库并重编方案 C、MFE、稀疏 TF 和原生预览。未设置精度覆盖参数。ROS 订阅使用 §10.2 的命令，带预览回放分别运行 `hd_native/run.sh "$PWD" phantom70` 和 `mfe_4k/run_4k.sh "$PWD" 70`。ROS 订阅、预览回放与离线推理按顺序进行。

离线对照从部署目录运行以下命令。沿用 `suite.py` 的初始化，需准备 TensorRT 对照依赖。启用 `--pair-fp32` 时，每个检测窗口的两组推理都调用本次编译的自定义 CUDA 库。每段开始前清空 TF、灰度与两份确认状态。两种精度共享同一份解码、MFE 和 TF 输出，先执行混合精度，再执行 FP32，各自更新复用状态。

```bash
source project/scripts/showcase_env.sh
unset MGMD_LAD_PRECISION
mkdir paired
cp project/scripts/experiments/{lad_tensorrt/multi_ops,mfe_4k/mfe_experiment}.py paired/
cp project/lib/{edge,score,motion}.so crop.so paired/
ln -s ../project/lib/mgmd-custom-cuda.so paired/engine.so
export PYTHONPATH="$PWD/project:$PWD/paired:$PWD/packages:$PYTHONPATH"
export LD_LIBRARY_PATH="$PWD/packages/tensorrt_libs:$LD_LIBRARY_PATH"
export MFE_CASE=score LAD_TRT_ENGINE_DIR="$PWD/engines" MGMD_CAM3_GT="$PWD/D4_cam3.csv"
for resolution in hd 4k; do
    python3 -u project/scripts/experiments/custom_cuda/suite.py "$PWD" "$PWD/paired" "$resolution" --pair-fp32
done
```

各片读取 `paired/*-mixed-vs-fp32.json`，严格核对片名、窗口数、两组 GT 数量及 F1。按 §8 的数据集和匹配规则分别汇总 TP、FP、FN，重新计算 P、R、F1。框或 ID 差异指一窗内输出框坐标或 ID 序列不同，单纯置信度变化不计入。计时只覆盖引擎 `step`。每片剔除前两个窗口后按剩余窗口数加权，单片 P95 保留在摘要中。计时顺序固定，未进行反序交叉测试。

### 13.2 实时回放与订阅

`phantom30` 每次读入 1498 帧，关闭预览，预热 12 个窗口。订阅脚本逐次核对消息数量、非空消息、坐标范围、轨迹 ID 唯一性、置信度、来源和阶段计时。通过单独端口运行 ROS master。三次均收到 1496 条消息，没有检测跳窗。

| 模式 | 检测 FPS | 非空消息 | 检测框 | 轨迹复用框 |
|---|---:|---:|---:|---:|
| 1080p 不限速 | 77.65 | 1245 | 1408 | 1107 |
| 1080p 实时 | 29.94 | 1245 | 1408 | 1107 |
| 4K 实时 | 29.94 | 1049 | 1066 | 911 |

`phantom70` 每次读入 1349 帧，启用 NVENC 与 Qt，按原始 PTS 运行。两次都处理全部 1347 个中心窗口。编码和解码均保留源分辨率，Qt 最终绘制尺寸为 1920×1080。预览排队时允许新帧替换旧帧，检测零跳窗不代表每帧都已绘制。

| 模式 | 检测 FPS | 全时间轴 F1 | 源到检测 P95（ms） | 源到绘制 P95（ms） | 编码 / 解码 / 绘制 | 预览替换 |
|---|---:|---:|---:|---:|---:|---:|
| 1080p | 29.96 | 79.9514% | 22.68 | 44.01 | 1338 / 1338 / 1334 | 9 |
| 4K | 29.96 | 71.5619% | 33.52 | 100.72 | 1336 / 1336 / 1335 | 11 |

本节只记录各配置的一轮实播。§11.2 曾记录同片 4K 混合精度跳过 43 窗。两轮实测存在波动，不能据此承诺持续零跳窗。

### 13.3 同输入对照

21 段均完整执行。每片均读取预期的全部源帧，覆盖 47593 个中心窗口，实际参与引擎计时的是 47551 个窗口。其中 8343 个窗口的混合精度路径需要 LAD 续批，单窗最多 24 个输入。各组的 F1 按组内累计计数计算。1080p 采用 IoU ≥ 0.25，4K ARD-MAV 使用 IoU ≥ 0.50，Cam3 使用 20 像素中心距离。

| 片组 | 窗口 | 框或 ID 差异窗 | 混合精度 TP / FP / FN | FP32 TP / FP / FN | 混合精度 F1 | FP32 F1 |
|---|---:|---:|---|---|---:|---:|
| 1080p ARD-MAV 15 段 | 28307 | 61 | 18211 / 6811 / 9877 | 18210 / 6810 / 9878 | 68.5784% | 68.5772% |
| 4K ARD-MAV 5 段 | 8355 | 14 | 4094 / 1248 / 4185 | 4095 / 1251 / 4184 | 60.1131% | 60.1101% |
| 4K Cam3 | 10931 | 14 | 4263 / 344 / 3010 | 4263 / 344 / 3010 | 71.7677% | 71.7677% |

| 片组 | 混合精度引擎均值（ms） | FP32 引擎均值（ms） | 耗时降幅 |
|---|---:|---:|---:|
| 1080p ARD-MAV | 7.526 | 10.094 | 25.43% |
| 4K ARD-MAV | 8.684 | 11.289 | 23.08% |
| 4K Cam3 | 3.843 | 4.803 | 19.98% |

**结论。** 三组汇总 F1 均未低于本轮自编 FP32，各片的混合精度引擎平均耗时均下降。89 个窗口（0.187%）存在框或 ID 差异。逐片 F1 有 4 段上升、13 段不变、4 段下降。下降的 1080p phantom05、46、47 各多 1 个误报，4K phantom58 少检出 1 个目标，降幅约 0.0360 个百分点。后者在 4K 组汇总中被 phantom08 减少的 3 个误报抵消。

本轮确认了默认混合精度的运行、ROS 接口和全测试集相对自编 FP32 的总体表现。未证明逐窗等价或每片 F1 不下降。§11 对 ORT 和 TensorRT 的 A3、A5、A6 结论仍保留。未重测驱动全链路传输、最坏容量或其余片源的实时预览。

## 14. 4K phantom08 低帧率片源对照

2026-12-30 选取旧版 4K ARD-MAV 实播中掉速最明显的 `phantom08`。在 [2026-12-18 的五片记录](../outputs/tables/mfe_4k_master_live_20261218.json)中，这段处理了 1345 / 1499 窗、26.86 FPS，五片合计 155 个检测跳窗中有 154 个来自该片。旧记录采用不同的预览画布，以下对照重新运行了本机保留的 TensorRT 副本。

[五次实播统计](../outputs/tables/phantom08_4k_live_20261230.json)。RTX 3050 Laptop，输入 `/tmp/mgmd-ard-30-phantom08.mp4`，3840×2160、30000/1001 Hz、1501 帧、1499 个中心窗口。方案 C 来自 §13 的 `06ba1bb`，TensorRT FP16 来自旧部署 `~/mgmd-demo`。在独立目录顺序运行，核对新旧预览的会话、时间戳、编码和查看器源码一致。预热 12 窗，候选最小面积 60。启用预览按源 PTS 调度，关闭预览按固定帧率调度。按原始帧号和 IoU ≥ 0.50 评分，1423 个标注目标全部纳入分母，检测跳窗中的目标计为漏检。

以各自副本为当前目录执行 `bash project/scripts/experiments/mfe_4k/run_4k.sh "$PWD" 08`。混合精度使用默认环境，关闭预览时追加 `--no-preview`，同版 FP32 对照使用 `MGMD_LAD_PRECISION=fp32`。下表按实际运行顺序排列。

| 推理与预览 | 检测 FPS | 处理 / 跳窗 | Qt 绘制 FPS | 预览替换 | LAD 均值 / P95（ms） | 跳窗中目标数 | 全时间轴 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 混合精度，开启 | 22.42 | 1122 / 377 | 22.74 | 361 | 16.88 / 34.81 | 353 | 52.77% |
| 混合精度，关闭 | 24.48 | 1226 / 273 | — | — | 16.24 / 33.39 | 256 | 54.83% |
| 方案 C FP32，开启 | 19.40 | 971 / 528 | 20.48 | 478 | 23.10 / 47.92 | 499 | 49.21% |
| TensorRT FP16，开启 | 27.72 | 1387 / 112 | 27.08 | 151 | 7.01 / 15.08 | 108 | 54.95% |
| 混合精度，开启复测 | 22.18 | 1110 / 389 | 22.10 | 390 | 16.85 / 34.70 | 368 | 52.18% |

开启预览的各轮均按 4K 编解码，Qt 最后绘制尺寸为 1920×1080，最后一轮为 1902×1070。检测跳窗和预览替换分别计数。主对照采用相同最终绘制尺寸的前三个带预览结果，末轮补充观察波动。各次实播处理的窗口集合不同，F1 也受检测覆盖率影响。

混合精度开启预览两次平均 22.30 FPS，关闭预览一次为 24.48 FPS，仍未达到片源的 29.97 FPS。各轮的计时、负载和采样窗口存在差异，不能将差值全归因于显示。开启预览时混合精度相对旧版 TensorRT 最大的分项耗时差距在 LAD，首轮平均高 9.87 ms。§13 中同片的离线混合精度共有 1120 / 1499 窗需要多批，峰值 17 个候选。相较之下，phantom70 为 156 / 1347 窗，峰值 6 个。两片的 LAD 负载不同。
