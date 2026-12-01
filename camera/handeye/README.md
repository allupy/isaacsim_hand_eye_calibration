# FR3 + RealSense 手眼标定与点击抓取

同一套工具支持两种相机安装方式(用 `--mount` 切换, 页面/求解器/位姿集全部复用):

| | **眼在手外** `eye_to_hand`（默认） | **眼在手上** `eye_in_hand`（腕部相机） |
|---|---|---|
| 相机 | 固定在臂外 | 刚性装在末端, 随臂运动 |
| 标定板 | 夹在夹爪上 | 平放固定在桌面 |
| 解什么 | **`bTc`**（相机在基座系） | **`gTc`**（相机在 TCP 系）, 另得 `bTt`（板在基座系） |
| 用法 | `X_base = bTc · X_cam` | `X_base = bTg(FK 实时) · gTc · X_cam` |
| 结果 / 采样 | `result/calibration.json` / `data/` | `result/calibration_eye_in_hand.json` / `data_eye_in_hand/` |

两者是**同一个方程的对偶**(见 solver.py 文件头): 眼在手外是
`inv(bTg_i)·X·cTt_i = Z`, 眼在手上是 `gTb_i·X·cTt_i = Z` —— 求解器把每个样本的
`bTg` 取逆后走完全相同的数值流程。腕部相机的具体做法见下面
[「眼在手上（腕部相机）标定」](#眼在手上腕部相机标定)。

```
眼在手外机器人链: bTg_i · gTt = bTc · cTt_i      （两条链必须给出同一块板）
  bTg_i  末端TCP位姿   ← /compute_fk（关节编码器正解）
  cTt_i  板在相机系    ← ChArUco 检测 + solvePnP
  bTc    ★ 待求（相机在基座系）
  gTt    顺带解出（板在TCP系, 无需预先知道板贴哪了）
```

## 文件

| 文件 | 运行处 | 作用 |
|---|---|---|
| `make_board.py` | 宿主机 | 生成 A4 ChArUco 标定板（PDF/PNG/SVG + 标尺自校验条；`--fill-a4` 铺满版） |
| `robot_bridge.py` | 容器 | 机器人 HTTP 桥 :8091（/joint_states + /compute_fk + /move_action + 夹爪 + 机器人模式） |
| `handeye_app.py` | 宿主机 | Desk 风格 Web UI :8092：自检 / 标定（两种安装方式）/ 分割 / 抓取 |
| `app_page.html` | — | 上面这个 UI 的页面 |
| `solver.py` | 宿主机 | 手眼求解库：光束法平差 + 留一法不确定度 + 打印比例校验 |
| `calib_poses.py` | 桥+仿真共用 | 位姿合成 `compose()` 与各安装方式的采集位姿集、目录/结果文件名 |
| `analyze_calibration.py` | 宿主机 | **离线**分析已有采样数据：不确定度、逐视图误差分解（横向/距离/形状）、两种解法对比、畸变 k1 剖面 |
| `calib_design_study.py` | 宿主机 | **离线**蒙特卡洛：评估不同采集位姿设计的精度（`--mount eye_in_hand`） |
| `grasp_geom.py` | 宿主机 | 抓取几何：畸变感知反投影、深度去噪、顶面中心、PCA 朝向 |
| `segmenter.py` `sam_worker.py` | 宿主机 | SAM 分割（推理在独立子进程，卡死可超时强杀） |
| `synth_handeye.py` | 宿主机 | 合成手眼世界（真值 + ChArUco 渲染 + 可见性模型），测试/仿真共用 |
| `test_solver.py` `test_grasp_geom.py` | 宿主机 | 合成数据自测（**改任何几何/求解代码前后都要全过**） |
| `test_calib_poses.py` | 宿主机 | 位姿合成与位姿集约束自测（与桥的原式逐位一致、不卡限幅） |
| `sim_backend.py` `test_app_offline.py` | 宿主机 | **离线端到端**：真 App 接合成相机和合成机器人，整机流程回归（不需硬件） |
| `probe_state.py` | 容器 | 只读探针：同时订阅三路关节状态，判断哪路是活的 |
| `data/` `data_eye_in_hand/` `result/` | — | 采样数据（图像+深度+.json）、标定结果 |

## 快速启动（开机顺序）

```bash
# 0) 机器人上电、Desk 里解锁(激活 FCI); 确认能 ping 通 172.16.0.2
ping -c 2 172.16.0.2

# 1) franka 栈(容器内)。joint_state_source 是可选的省 CPU 参数, 见"性能基线"
docker exec -d franka_ros2 bash -lc "source /ros2_ws/install/setup.bash && \
  ros2 launch franka_fr3_moveit_config moveit.launch.py robot_ip:=172.16.0.2 load_gripper:=true \
  > /ros2_ws/src/stack_restart.log 2>&1"
# 等 ~1 分钟; 日志里应有 "Successfully connected to robot"
docker exec franka_ros2 bash -lc "strings /ros2_ws/src/stack_restart.log | grep -E 'Successfully connected|died'"

# 2) 机器人桥(容器内)。栈重启后桥也必须重启(DDS 缓存会脏)
docker exec -d franka_ros2 bash -lc "source /ros2_ws/install/setup.bash && \
  python3 /ros2_ws/src/camera/handeye/robot_bridge.py > /tmp/bridge.log 2>&1"

# 3) 标定/抓取 Desk(宿主机, 独占相机)
cd /data/franka_ros2/camera/handeye && python3 handeye_app.py      # http://127.0.0.1:8092
```

4) 浏览器打开页面 → 顶部「系统自检」会自动跑一次 → 全绿后点
**「微动自检」**（唯一能证明"指令真的能驱动机械臂"的检查；反射后关节状态
照常流动，其它检查全是绿的）。

一台机器**只能跑一个栈**。关掉 RViz 能省 ~70% CPU（栈每次启动会把它带起来）。

## 手眼标定

### 打印与安装标定板

```bash
python3 make_board.py             # 默认版式: 7x5 方格 @25mm, 图案 175x125mm, 24 角点
python3 make_board.py --fill-a4   # 铺满版:   8x10 方格 @24mm, 图案 192x240mm, 63 角点
```
打印 `board/charuco_A4_*.pdf`（**100% / 实际大小，勿"适应页面"**）。
用直尺量页面标尺条 = 100mm、方格 = 标称值 —— 打印比例错了相机距离会系统性偏掉
同样比例（0.78m 时 4% 就是 31mm），而手眼残差对此完全不敏感（求解器现在会用
深度帧自动校验并告警，但自己先量最省事）。

整页贴到**足够硬**的底板上（≥3mm 亚克力/KT板），夹爪夹 A4 下方的空白条。
板子是悬臂安装，倾斜时会受重力挠曲 —— 这是实测中系统误差的重要来源，
越硬越好。

**铺满版（推荐）**：图案面积 ×2.1、角点 24→63，同噪声合成实验精度 ×2~4
（相机挪近 + 铺满版合计 ~×5）；悬臂更长，贴硬底板从"建议"升级为**前提**。
换用流程：打印 `charuco_A4_8x10_24mm.pdf` → 贴硬底板 →
`python3 make_board.py --fill-a4 --as-default`（把默认 `board_spec.json` 换成新
规格；app 也可 `--board` 临时指定）。采集会话会把板规格记进 samples.json；
旧会话离线复查用 `analyze_calibration.py 旧会话 --board board_spec_7x5_25mm.json`。
角点数下限、页面显示都会随板自动适配。

### 页面流程

1. **系统自检**全绿 + 微动自检通过
2. **板检测自检**：画面出现绿色角点叠加（角点尽量全部检出，页面显示 N/M）
3. **记录基准位姿**：把臂摆到「板正对相机、**板在画面里尽量大**」，点记录
4. **自动采集**：32 个位姿（倾角 ±30°、偏航 ±50°、含推近/拉远），失败的自动跳过；
   每位姿静止后采 6 帧角点取平均，同时保存深度帧
5. **求解**：看「标定质量」和「工作区定位不确定度」（见下）
6. **验证**：验证模式下点画面任意像素 → 显示基座坐标

### 怎么读结果：不确定度才是真实精度

求解卡片里两个数字含义完全不同：

- **板区自洽残差**（几 mm）：只说明"板所在的那一小块区域，两条链算出来一致"。
  它**不检验相机位姿本身**，是个乐观指标。2026-11-27 首次标定曾据此报
  "2.35mm"，而真实不确定度是它的 3~4 倍。
- **工作区定位不确定度**（留一法）：依次去掉一个样本重解，看工作区里的点
  最多会差多少。`板下30cm` 是桌面抓取区的代理指标 —— **抓取精度以它为准**。

| 质量 | 板下30cm 不确定度 | 含义 |
|---|---|---|
| good | < 5 mm | 可以放心抓 |
| fair | 5~15 mm | 能抓，但张爪要留足余量（代码已自动留 ≥1cm/侧） |
| poor | > 15 mm | 建议重标 |

其它指标：**角点噪声底**（每帧单应拟合残差，衡量图像质量）与**拟合比**
（平差残差 ÷ 噪声底，≈1 说明模型解释了数据，>1.5 说明有未建模的系统误差，
此时不确定度是乐观的）。有任何 `⚠` 警告都要先处理。

当前这份标定（2026-11-27 采集）：质量 fair，板区 ±5.1mm / 板下30cm ±9.8mm /
板下60cm ±15.5mm。最大漂移由两个视图主导（逐个去掉：`0:7.5 10:9.8`，其余 8 个都
≤4mm）。另外它是**离线按畸变 = 0** 解的 —— 这批数据定不了畸变，相机开机后在页面
点一次「求解」带上出厂畸变（见下面第 5 条）。

**换求解方法救不回来**：同一批数据用早期的闭环 LM 解，板下30cm 留一法漂移 5.0mm
（光束法平差 9.8mm），两解在同一物点上差 5~9mm。数据里有逐视图的系统误差时，两种
解法都只在数据允许的精度内。`analyze_calibration.py` 第 5 节把这个"解法间差异"算出
来，它与新解自身的留一法漂移同量级，就说明瓶颈在数据而不在求解。

### 想更准：按收益排序

证据来自 `calib_design_study.py`（用真实相机几何做的蒙特卡洛）和对实测数据的
逐视图分析：

1. **让板在画面里变大**（收益最大）。实测板只有 170~252px 宽（占画面 9~13%），
   每个 marker 的一个 bit 才 4~6 像素，角点噪声底 0.9px。仿真是线性的：
   噪声减半 → 误差减半。三条路：相机挪近到 ~0.45m（板 ~400px）、换 A3 板、
   或打印 `--fill-a4` 铺满版（同距离 ×2~4，见"打印与安装标定板"）。
   之前说的"A4 在 0.5~1m 够用"是按**能否检测**判断的，对标定**精度**不够。
2. **板子够硬、够平**。实测拟合比 1.40，且 3 个视图的形状残差 2.1~2.4px，是噪声底
   0.9px 的两倍多 —— 已经有逐视图的朝向不一致（悬臂纸板挠曲 / 没夹紧），不只是
   噪声。板变大、噪声下降后它会成为主导。
3. **用 v2 位姿集**（已是默认）。同样的噪声下比旧位姿集准 2.5~3 倍。
4. **样本多一点**。32 个位姿尽量多成功（有效 ≥20）。
5. **核对内参/畸变**。用页面上的「求解」而不是离线脚本：app 会把相机报告的
   出厂内参**和畸变**一起传给求解器。2026-11-27 这批数据**定不了畸变**（k1 剖面
   很平：±0.15 内重投影 RMS 只变 9%，但物点坐标会随之偏几十 mm）—— 所以"畸变
   按 0 处理可忽略"不成立，必须带上出厂畸变。

离线复查已有数据（不动机器人、不开相机）：

```bash
python3 analyze_calibration.py            # 最近一次会话
python3 analyze_calibration.py data/20261127_205641
python3 calib_design_study.py 6           # 位姿设计对比(几分钟)
```

### 结果格式（result/calibration.json）

```json
{
  "bTc": [[...]],                 // X_base = bTc @ X_cam
  "gTt": [[...]],                 // X_tcp = gTt @ X_board
  "intrinsics": {"K": ..., "dist": ..., "source": "factory|calibrated",
                 "ba_rms_px": ..., "noise_floor_px": ..., "fit_ratio": ...},
  "residuals_mm": {"mean": ..., "per_sample": [...], "dropped_indices": [...]},
  "uncertainty": {"quality": "good|fair|poor", "spread_max_mm": {"at_board": ..., "below_30cm": ..., "below_60cm": ...}},
  "print_scale": {"k": 1.0, "views": 10},
  "warnings": []
}
```

## 眼在手上（腕部相机）标定

相机刚性装在末端、**标定板平放固定在桌面**, 机械臂带着相机围绕板运动。解出
**`gTc`（相机在 TCP 坐标系下的位姿; TCP = `/compute_fk` 用的连杆, 默认
`fr3_hand_tcp`）**, 同时顺带解出 `bTt`（板在基座系）。使用时:

```
X_base = bTg(当前 FK) · gTc · X_cam
```

`bTg` 每一帧都不同 —— 所以**采图时机械臂必须静止**(页面/接口会检查, 运动中的帧直接拒绝)。

### 和眼在手外的差别（为什么位姿集不能照搬）

| | 眼在手外 | 眼在手上 |
|---|---|---|
| 待求量 | 相机在**基座系**（不随臂变） | 相机在 **TCP 系**（跟臂走） |
| 板 | 夹在夹爪上, 悬臂会挠曲（主要系统误差源） | 平放桌面, 又平又稳 |
| 板在画面里 | 0.78m 处只有 170~250px 宽 | 0.25~0.5m 处 420~950px, 角点噪声小一个量级 |
| 相机平移怎么观测 | 靠板（夹爪）朝向/远离相机的平移 | 靠工具**旋转时相机绕 TCP 的弧移**（半径仅几 cm）→ 靠多轴向的大角度旋转 |
| 沿光轴推近/拉远 | 决定相机位置（必须有） | 约束光轴方向, 并校验板的打印比例 |
| 板出界时 | 丢角点 | 一样丢, 而且 16:9 画面垂直半视场只有 ~22°: 板在 0.35m 处倾角 >~12° 就开始丢, 所以倾角只到 ±20° |

ChArUco 的一条实测规则（OpenCV 5.1.0）: **角点的两个相邻 marker 都在画面内才会被
输出** —— 板出界时角点丢得比"角点自己还在画面里"早得多。

预期精度: 位姿设计的蒙特卡洛仿真里（理想 FK）`gTc` 位置误差 0.02~0.14 mm、旋转
<0.02°; 真机受 FK 绝对精度、板平整度、支架刚性限制, 量级在亚毫米 —— 比眼在手外的
±5~10 mm 好一个数量级（同一台 D435I 装到腕上）。

### 准备

1. **板**: 同一块 A4 ChArUco 板（带硬衬板）**图案面朝上平放**在桌面, 四角/边缘用胶带
   压住, 不能翘、不能动; 放在机械臂方便正对的位置。
2. **相机支架**: 锁紧。采集中相机相对法兰有任何松动, 结果作废。
3. **运动范围**: 采集时相机绕板做 ±20° 倾斜、±60° 偏航、±8 cm 平移（相对基准位姿）。
   机械臂/手指/相机支架扫过的范围里不要有铝型材、线缆、工具 —— 俯视画面里看着很远的
   东西, 实际可能就在手指下方。
4. 同时接着外部相机时: 用 `--serial` 指定腕部相机。

### 操作

```bash
python3 handeye_app.py --list-cameras                        # 在线相机 + 它们支持的流模式
python3 handeye_app.py --mount eye_in_hand [--serial <序列号>] [--port 8094]
```

页面顶部显示「眼在手上 · 腕部相机」。流程与眼在手外相同, 多了一步**基准位姿检查**:

1. 系统自检全绿 + 微动自检通过
2. **板检测自检**: 画面 24/24 角点, 板距 0.40~0.55 m（D435I 定焦, 更近 RGB 会糊;
   深度 <0.28 m 无效）
3. **记录基准位姿**（页面会检查, 不过关直接拒绝并说明怎么调）:
   - 画面上**黄十字（板中心）对到蓝十字（画面中心）**, 偏离 >30% 拒绝
   - 角点 ≥12（建议 24 全检出）, 板距 0.20~0.70 m
   - 腕关节 j7 离 0 太远会**警告**（±60° 偏航位姿可能无逆解被跳过）: 先用 jog 的 Yaw 转回 0 附近
4. **自动采集**: 37 个位姿（中心 + ±10° 环 + ±20° 环 + 偏航 ±30/45/60° + 沿光轴推近/拉远
   ±8cm + 横向铺开）, 约 1~2 分钟; 板出画/无逆解的位姿自动跳过, 目标 ≥30 个有效
5. **求解**: 看「定位不确定度」
6. **验证**: 机械臂静止时点画面上的板角点 → 显示基座坐标与 TCP 坐标。**换一个位姿
   再点同一个点, 基座坐标应当一致** —— 差值就是腕部相机的实际定位误差, 这是最直接的检验

### 怎么读结果

| 质量 | 定位不确定度（留一法, 全部测试点的最大漂移） | 含义 |
|---|---|---|
| good | < 0.8 mm | 可以放心用于精细抓取 |
| fair | 0.8~3 mm | 能用; 抓取余量按它留 |
| poor | > 3 mm | 看采集日志丢了多少位姿; 板放平固定、相机离板 0.40~0.55 m、板中心对正后重采 |

测试点是相机系光轴上 20/35/50 cm 处 + 画幅四角（离 TCP 远, 旋转误差的力臂大, 漂移
最大）。阈值由 `calib_design_study.py` 的退化场景定: 健康数据自评 ~0.035 mm（真实
~0.05 mm）; 图像糊到 σ=1.5 px 自评 0.2~0.3 mm（真实 0.3~0.45 mm）; 糊到 σ=3 px 自评
1.3~2.3 mm（真实 1.6~2.5 mm）→ 必须落到 fair, 所以 good 上限定 0.8 mm。留一法自评约为
真实误差的 1/1.1~1/1.8。

**腕部相机对机械臂位姿误差更敏感**（相机随臂动, 每个样本的 `bTg` 都直接进方程）:
仿真里给每个位姿加 1 mm / 0.2° 的位姿误差, 真实定位误差就到 6~12 mm, 留一法自评
4.6~6.9 mm → poor。所以采集时机械臂要停稳（页面已检查 settled）, 别在臂还在抖/
有残留轨迹时采图。和眼在手外一样, 留一法发现不了"模型错了"（板不平、支架松动、
FK 系统偏差）—— 拟合比 >1.5 时要警惕。

### 结果格式（result/calibration_eye_in_hand.json）

```json
{
  "mount": "eye_in_hand",
  "gTc": [[...]],                 // X_tcp  = gTc @ X_cam
  "bTt": [[...]],                 // X_base = bTt @ X_board (板中心: uncertainty.board_center_base)
  "tcp_link": "fr3_hand_tcp",     // gTc 相对这个连杆
  "camera": {"name": ..., "serial": ..., "image_size": [1920, 1080], "factory_K": ...},
  "intrinsics": {"K": ..., "dist": ..., "fit_ratio": ..., "noise_floor_px": ...},
  "uncertainty": {"quality": "good|fair|poor",
                  "spread_max_mm": {"axis_20cm": ..., "axis_35cm": ..., "axis_50cm": ...,
                                    "corner_20cm": ..., "corner_50cm": ...}},
  "warnings": []
}
```

`gTc` 只对**这台相机 + 这个装法**有效: 相机拆装、支架变动、换相机后都要重标
（结果文件里记了序列号）。在自己的代码里用:

```python
import json, numpy as np
r = json.load(open("result/calibration_eye_in_hand.json"))
gTc = np.asarray(r["gTc"])                # bTg 取自 robot_bridge 的 /state (pos, quat)
X_base = bTg @ gTc @ np.r_[X_cam, 1.0]
```

### 离线复查 / 无硬件验证

```bash
python3 analyze_calibration.py                   # 最近一次会话（按会话里的 mount 自动选）
python3 analyze_calibration.py data_eye_in_hand/20261128_153000
python3 calib_design_study.py 6 --mount eye_in_hand [--loo]   # 位姿集的蒙特卡洛（约 20 分钟）
python3 test_solver.py && python3 test_calib_poses.py && python3 test_app_offline.py
python3 sim_backend.py --serve --mount eye_in_hand --port 8099  # 浏览器里试整个流程（合成相机/机器人）
```

`test_app_offline.py` 把**真的** App 类接到合成相机和合成机器人上（`sim_backend.py`）,
按页面顺序走一遍: 记录基准 → 自动采集 → 求解 → 验证 → HTTP 接口 → 重启恢复, 两种安装
方式都跑, 约 4 分钟。改 `handeye_app.py / solver.py / calib_poses.py / synth_handeye.py`
之后都要跑。`sim_backend.py --serve` 起的是真页面 + 真 HTTP 服务, 仿真数据只写 `/tmp`。

## 安全

- 所有真实运动入口都在网页上有显式确认；「微动自检」「确认抓取」都弹窗二次确认
- 采集自动运动范围限制在基准位姿附近（倾角至 ±30°、平移 ±10cm）
- 抓取运动分三档容差：过渡 10mm / 悬停 10mm / **下降与抬升 5mm**（TCP 停在哪
  手指就在哪）；紧容差无逆解时自动退档并在日志里注明
- 速度比例 0.1~0.15，MoveIt 碰撞检查开启；抓取开始前若腕关节 j7 接近限位自动回中
- 运动时你必须在场，手边有 Desk 急停；**无人时不要留着桥运行**
  （:8091 没有鉴权，任何能访问主机的人都能让它动机器人）

## 应急：机械臂卡死处置（分级，从轻到重）

**先判断类型再动手**（顶着物理障碍发指令只会更糟）：

| 现象 | 类型 | 级别 |
|---|---|---|
| 臂停在半空，settled 长时间 False，没夹东西 | 僵尸轨迹残留（慢速轨迹超时后未被取消） | 一级 |
| 指令报"成功"但臂纹丝不动（写路径僵尸） | 控制回路死亡 | 二级 |
| 手指/臂**物理卡在物体上**，电机还在使劲 | 物理卡死 | 三级 |

```bash
# 判据: settled 持续 False = 有残留或阻塞; 再采两次 q 对比,
# q 完全不变 + settled False = 物理卡死或数据冻结
curl http://127.0.0.1:8091/state
```

### 一级：控制器重置（杀僵尸轨迹，不重启栈）

```bash
docker exec franka_ros2 bash -lc "source /ros2_ws/install/setup.bash && \
ros2 service call /controller_manager/switch_controller controller_manager_msgs/srv/SwitchController \
'{activate_controllers: [], deactivate_controllers: [fr3_arm_controller], strictness: 1}' && sleep 1 && \
ros2 service call /controller_manager/switch_controller controller_manager_msgs/srv/SwitchController \
'{activate_controllers: [fr3_arm_controller], deactivate_controllers: [], strictness: 1}'"
# 停用会中止执行中的轨迹目标（臂保持当前位置），重新激活后恢复受控
```

### 二级：重启栈 + 桥（写路径僵尸；用户停止/解锁后也必须做这步）

```bash
# 用户停止 → 手动引导 → Desk 解锁 之后, 控制回路已死, 必须完整重启:
# (别用 pkill -f 'ros2 launch' —— 模式串就在这条命令自己的命令行里, pkill 会先杀掉
#  自己所在的 shell, 后面的重启命令根本执行不到。按 PID 列表杀:)
docker exec franka_ros2 bash -lc 'for P in $(ps -eo pid,cmd | grep -E "[r]os/humble|[r]viz2" | awk "{print \$1}"); do kill -9 $P 2>/dev/null; done; rm -f /dev/shm/fastrtps_* /dev/shm/sem.*; sleep 2' 
docker exec -d franka_ros2 bash -lc "source /ros2_ws/install/setup.bash && ros2 launch franka_fr3_moveit_config moveit.launch.py robot_ip:=172.16.0.2 load_gripper:=true > /ros2_ws/src/stack_restart.log 2>&1"
docker exec franka_ros2 bash -lc 'for P in $(pgrep -f "[r]obot_bridge.py"); do kill -9 $P 2>/dev/null; done; sleep 1' 
docker exec -d franka_ros2 bash -lc "source /ros2_ws/install/setup.bash && python3 /ros2_ws/src/camera/handeye/robot_bridge.py > /tmp/bridge.log 2>&1"
# 等 1 分钟验证: list_controllers 里 fr3_arm_controller = active 且日志有 Successfully connected to robot
```

### 三级前置：物理解脱（卡在物体上时，先做这个再做二级）

1. 按底座**圆形用户停止按钮**（非红色急停）→ 机械臂立刻松劲
2. 用手把臂引导离开障碍物
3. Franka Desk 上 Unlock 解锁
4. 然后执行二级（用户停止会杀掉控制回路，软件必须重启）

### 恢复后自检（每次处置完必做）

**页面有一键恢复按钮**：「系统自检」卡片里的红色「一键恢复(重启栈+桥)」= 运行
`recover_robot.py`（也可命令行 `python3 recover_robot.py` 单独执行，`--check` 只读检查）。
它按顺序做：查链路(carrier+ping)与容器 → 按 PID 精确杀旧栈/RViz/旧桥 → 起唯一栈
(load_gripper:=true) → 起桥 → 验证控制器与写路径。**机械臂保持当前位置不动**；
页面在宿主机上，不受影响。采集/抓取进行中会被拒绝（HTTP 409）。

自检里的「写路径」项是**只读**判据（桥的 `/status.write_path`）：
`desired−measured` 超过 0.05 rad 且关节不动 = 硬件不执行命令，
**不用动机械臂就能发现僵尸**；此时 `switch_controller` 返回 ok=True 也没用，
`effort` 接口仍是 `[unavailable][unclaimed]`，只能重启栈。

```bash
# 读路径: q 有数值、js_age < 0.1s
curl http://127.0.0.1:8091/state
# 写路径: 微动 1cm, 前后对比 q 必须变化（僵尸态下其他检查全"绿"，只有这个能识破）
curl -X POST http://127.0.0.1:8091/jog -H "Content-Type: application/json" -d '{"dz":0.01}'
```

两条铁律：**① 物理卡死永远先解脱再动软件；② 一台机器永远只跑一个栈**
（双栈并发曾导致控制器卡死、夹爪节点消失等连锁故障）。

## 点击抓取（SAM 分割 + 顶向下）

标定完成后，页面相机卡片下把模式切到「**抓取**」：

1. **点击画面中的物体** → SAM 分割（模型常驻子进程，~2s）
2. **确认卡片**：冻结帧叠加（绿色掩膜 + 黄色抓取十字/手指线）、物体尺寸、抓取中心、
   预张爪宽度、下降深度、主轴朝向，以及**抓取精度评估**（标定不确定度 vs 每侧余量）
3. 第一次用先点**「演练」**——只打印执行计划，不动机械臂
4. **「确认抓取」**执行序列（2026-11-30 改为**先观察再抓**）：

```
腕关节回中(若 j7 接近限位) → 阶梯插值到**观察位姿**(物体正上方 30cm)
→ 等静止 → **再观察修正目标位置** → 悬停(顶面上方 10cm)
→ 【张开夹爪到 物体宽+2cm】→ 下降(顶面下 min(40%高, 4cm), 容差 5mm)
→ 闭合 40N → 抬升
```

**为什么要观察位姿**：初次点击时相机可能离物体较远/较斜，位置估计有误差；
移动到正上方后再观察一次，能显著修正目标位置。

**"正上方"指的是相机正对物体，不是末端执行器在正上方**：腕部相机偏置安装
（`gTc` 有平移+旋转），只把 TCP 移到物体正上方时相机仍是斜的。代码用
`bTg_target = bTc_target · inv(gTc)` 反推：让相机光心位于物体正上方 h 处、
光轴竖直向下，TCP 自动让位到 `p_cam − R_g · t_gc`（仿真验证 XY 偏差 0.00 mm）。

观察位姿比悬停高（30cm），因为 D435I 定焦且深度下限 0.28m——悬停 10cm 时相机
离物体太近对不了焦。再观察与初次估计差 >30mm 才更新目标（避免把噪声当修正）。

任何一步失败都会中止并给出提示；抬升失败会自动松开夹爪，避免夹着物体卡在低位。

### 几何链路

掩膜像素 →（去畸变）→ 相机系 3D 点 → `bTc` → 基座系点云：

- **深度**先做 5×5 中值滤波去散斑，再剔除离掩膜中位深度超过 12cm 的飞点
- **中心**取顶面点沿两主轴的 2%~98% 分位中点。相机斜着看时能看见物体侧面，
  用全部点的均值会把中心拉向可见侧（合成测试里偏 14mm）
- **朝向**由顶面点的 PCA 给出，夹爪闭合轴自动对齐物体**短边**
- **张爪**：闭合目标 = 短边 + 1cm，下降前预张开到 短边 + 2cm（每侧 ≥1cm 余量，
  用来吸收标定和深度误差）
- 桌面高度由非掩膜区域的 z 直方图估计，下降深度不低于桌面 +1cm

`test_grasp_geom.py` 的 J 组用真实相机位姿渲染一个已知盒子（含侧面、可含畸变），
走完整条链路：中心误差 2mm、宽度 59/60mm、顶面高 80/80mm。

### 关于 SAM 的稳定性

SAM 推理跑在独立子进程 `sam_worker.py` 里，app 启动时后台预热。曾发生在主进程里
CUDA 自旋、占 254% CPU 把整机卡死的事故；现在推理超时（60s）会 SIGKILL 子进程
并自动重生，不会拖垮 app。

依赖（宿主机）：`torch==2.7.1`（cu126 构建；pip 最新的 torch 是 cu13，本机 12.8
驱动用不了 CUDA）、`torchvision==0.22.1`、`segment-anything`；模型
`models/sam_vit_b_01ec64.pth`（375MB）。磁盘紧张时 pip 加 `--no-cache-dir`
（site-packages 在 /data 盘，缓存却在快满的根盘）。

## 排障速查

先看页面顶部的**系统自检**，它会把下面大多数情况直接指出来。

| 现象 | 含义 | 处理 |
|---|---|---|
| 桥 `/jog` 返回 `超时` | 桥的 FK 等不到 move_group（栈重启后桥的 DDS 缓存脏了） | `kill -9` 旧桥，重新拉起 |
| 指令返回成功但机械臂不动；两次读 q 完全一样 | **写路径僵尸**：反射后控制线程死了，但读路径照常服务缓存，所有检查都显示"正常" | 自检的「写路径」项会标红（只读判据）→ 点「一键恢复」→ 微动自检确认 |
| 日志 `communication_constraints_violation` | 1kHz 实时控制环被 CPU 饿死（主机负载 >~10） | 关 RViz / Firefox / 多余浏览器标签；见性能基线 |
| 栈启动即死，日志 `"User stopped"` | 底座圆形用户停止按钮没完全弹起 | 弹起按钮 + Desk 解锁 |
| 日志 `Connection timeout`，`172.16.0.2` ping 不通 | 机器人断电或网线断了（检查有线网卡是否 DOWN） | 机器人上电后再启动栈 |
| 抓取下降/抬升卡住，机械臂顶着物体 | 见上面"应急"一节 | 用户停止 → 手动抬起 → Desk 解锁 → 重启栈和桥 |
| 抓取失败提示 `目标无逆解` | 物体位置对当前臂姿不可达，或 j7 缠到限位 | 换个点击位置；j7 回中已自动化 |
| 标定卡片出现 `⚠ 重投影误差是噪声底的 N 倍` | 有未建模的系统误差（板挠曲/打印比例/畸变） | 板加硬、量标尺条、用页面求解以带上厂畸变 |
| 标定卡片 `质量 poor` | 位姿多样性不足或板在画面里太小 | 相机挪近、用新位姿集重采 |
| `SAM worker` 相关报错 / 点了分割没反应 | 子进程卡死 | 会自动重启；反复出现就重启 app |
| 腕部相机: 点「记录基准位姿」被拒 | 板没看全/没对正/太近太远（页面会写明原因） | 按提示 jog：板中心黄十字对到画面中心蓝十字、板距 0.40~0.55 m |
| 腕部相机: 验证/分割提示"请等机械臂完全静止" | 相机随臂动，运动中的帧和 FK 位姿对不上 | 等 settled（有残留轨迹时见"应急"一级） |
| 腕部相机: 采集丢了很多位姿 | 板在大倾角下出画，或 j7 接近限位使偏航位姿无逆解 | 相机抬远一点、板中心对正；j7 先用 jog 的 Yaw 转回 0 附近 |
| 换了相机/拆装了支架后结果不对 | `gTc` 只对那台相机+那个装法有效（结果里记了序列号） | 重标；接两台相机时 `--serial` 别指错 |

## 性能基线（这台 6 核/12 线程笔记本）

Franka 的实时控制环需要稳定的 CPU 时间，整机负载超过 ~10 就可能触发反射。
各部分的典型占用：

| 组件 | 优化前 | 优化后 | 做法 |
|---|---|---|---|
| `handeye_app` | 217% | ~104% | 15fps（1080p/30fps 光 SDK 采集对齐就吃 1.3 核）、推流 960 宽、角点检测 5Hz 半分辨率、深度统计 1Hz |
| SAM | 254%（卡死） | 子进程，异常可杀 | 见上 |
| RViz | 70% | 关掉 | `pgrep -f "[r]viz2.*moveit"` 后 kill |
| `joint_state_publisher` | ~90% | ~15%（预计） | 见下 |
| `ros2_control_node` | 60~90% | — | 实时环本身，不要动 |

`joint_state_publisher` 是 Python 节点，订阅 `/franka/joint_states`。标准
`joint_state_broadcaster`（Humble 版**没有**限频参数）按控制器更新率 1kHz 发布，
它逐条处理这 1000 msg/s，而输出 `/joint_states` 只有 30Hz —— 970 条/秒是白烧的。

两处改动（都在仓库里，**默认行为不变**，仿真栈已验证，真机未验证）：

1. **`franka_robot_state_broadcaster` 补丁**：新增 `full_state_publish_rate` 参数
   （默认 1000 = 原行为）。这个 ~3kB 的状态消息原来写死 1kHz 广播，发布线程还在
   `ros2_control_node` 进程内和实时环抢 CPU。已在
   `franka_fr3_moveit_config/config/fr3_ros_controllers.yaml` 里把两类话题都设为 100Hz。
   日志里应出现 `Convenience topics at 100 Hz, full state at 100 Hz`。
2. **启动参数 `joint_state_source`**：让 `joint_state_publisher` 改订上面这个限频话题。

   > **⚠ 2026-11-28 下午真机实测：这个参数目前有害，不要用。**
   > 话题带全部 7 个关节名、`joint_state_publisher` 的 CPU 确实从 105% 降到 20%，
   > 但 `/joint_states` **停在默认值** `[0,0,0,-1.597,0,2.5307,0]` 不再跟随真实关节
   > （与 1kHz 源差 0.6 rad）。桥的 FK 和 MoveIt 的当前状态因此全错（报 TCP
   > `[0.69,0,0.667]`，真实 `[0.30,-0.10,0.34]`）—— 此时规划运动会从错误的起点出发。
   > 已回退到不带该参数。**只查"话题带关节名"不够**，必须比对数值：
   >
   > ```bash
   > # 同时读 /franka/joint_states 与 /joint_states, 逐关节比对; 差 >0.01 rad 就是坏了
   > ```
   >
   > 要省桥的 CPU（它订阅 100Hz 的完整 `FrankaRobotState` 只为读 `robot_mode`，
   > 实测吃 ~93%），应把 yaml 里的 `full_state_publish_rate` 降到 10Hz，而不是动这个参数。

   ```bash
   ros2 launch franka_fr3_moveit_config moveit.launch.py robot_ip:=172.16.0.2 \
     load_gripper:=true \
     joint_state_source:=franka_robot_state_broadcaster/measured_joint_states
   ```

   不传这个参数就是上游原行为（**当前真机用的就是这个**）。

> 广播器补丁（`full_state_publish_rate`）真机已验证生效：日志有
> `Convenience topics at 100 Hz, full state at 100 Hz`，`/franka/joint_states` 不再是 1kHz。
> `joint_state_source` 参数则如上所述在真机上会破坏 `/joint_states`，待查清
> （疑似 QoS 不匹配导致 `joint_state_publisher` 收不到消息而回落到默认值）后再启用。

## 设计备注

- **手眼求解为什么自己写**：本机 OpenCV 5.1.0 pip 轮子的 `calibrateHandEye` /
  `calibrateRobotWorldHandEye` 绑定实测损坏（原生问题都解错、method 参数无效）。
- **求解流程**：鲁棒初值（RANSAC + Park-Martin 线性解 + 闭环 LM）→ **纯最小二乘
  光束法平差**（像素空间，找对盆地）→ Huber 光束法平差（抗差精化）→ 按逐视图
  重投影 RMS 剔离群视图 → 留一法不确定度。只有 12 个未知量（bTc、gTt），
  每帧板的位姿由机器人位姿约束。
- **为什么不能一步到位用 Huber**：高噪声下初值偏差大，大量角点被降权，问题被
  少数"内点"主导，会收敛到重投影误差看似正常、实际差 2° 的错误解；先做一轮
  纯最小二乘就能落到正确盆地（合成实验 2.19° → 0.08°）。
- **闭环残差 vs 像素残差**：早期版本在闭环方程上做 LM，把旋转（1 rad）和平移
  （1 m）等权处理，得到的解对样本选择极敏感（合成数据留一法 bTc 漂 ±26mm）；换成
  像素空间的平差后降到 ±3mm。**但别把这当成"真实数据上也更准"**：2026-11-27 的
  真实数据上两者互换（板下30cm 留一法 旧 5.0 / 新 9.8mm，两解差 5~9mm）——
  闭环 LM 的 LTS 截断对逐视图系统误差不敏感，而像素平差是模型成立时的最大似然。
  数据干净时新解明显更稳，数据有系统误差时两者半斤八两，见 `analyze_calibration.py`
  第 5 节。
- **内参怎么选**：出厂内参优先，判据是"出厂内参的重投影误差 ≈ 角点噪声底
  （每帧单应拟合残差）"。之前用绝对阈值 1.5px，角点噪声一大就误判出厂内参坏了，
  切到过拟合的自标定内参，解随之歪掉数度。
- **留一法的盲区**：它只能发现"数据不够"，发现不了"模型错了"（比如内参错、
  板子在挠曲）—— 所有子集共享同一个错误。所以另加"拟合比"指标。
- **留一法的重解必须迭代到收敛**：早期只跑 12 次单阶段，重解没走到留一最优解
  就停了，漂移被系统性低估（真实数据 7.5mm vs 收敛后 9.8mm）；现在与主流程同一套
  两阶段。最大值常由一两个视图主导，判读时结合 `analyze_calibration.py` 第 7 节。
- **为什么走 MoveIt 而非 pylibfranka 直连**：FCI 单连接被 ros2_control 占用，
  `teleop.py` 已验证这套接口；MoveIt 提供碰撞检查与限速。
- **眼在手上为什么不用另写一套求解器**：`inv(bTg_i)·X·cTt_i = Z`（手外）与
  `gTb_i·X·cTt_i = Z`（手上）是同一个方程，把样本的 `bTg` 取逆即可复用全部数值流程
  （RANSAC 初值 / Park-Martin / 两阶段光束法平差 / 离群剔除 / 留一法）。两套约定都由
  `test_solver.py` 的合成数据锁死；**mount 选错会直接报"双链残差异常"**，不会静默给错解。
- **位姿合成只有一处**：`calib_poses.compose()`。桥的 `/poses/generate`、App 的本地
  生成、离线仿真都调它（App 改本地生成是为了位姿集随安装方式变化时不必重启桥）。
  `test_calib_poses.py` 断言它与桥原来的内联公式逐位一致。
- **位姿集不能卡在桥的限幅上**：桥对单步运动限幅 0.25 m / 100°（严格大于才拒）。
  V2 里 `(0,0,+50°)→(0,0,−50°)` 相邻时相对转角恰为 100°，浮点舍入后约一半情况会被
  "安全限幅拒绝"而白丢一个位姿 —— 已调整遍历顺序（位姿集合不变），现在最大 91.7°；
  眼在手上那套最大 60°。`test_calib_poses.py` 会盯住这条。
- **ChArUco 可见性 / PnP 的两个坑**（OpenCV 5.1.0 实测，`test_solver.py` J 组对拍）：
  角点的**两个相邻 marker 都在画面内**才会被输出；`SOLVEPNP_IPPE` 在"相机严格正对板
  + 零噪声"时返回 NaN（`solver.pnp_pose()` 已兜底退到 ITERATIVE，别绕过它直接调 IPPE）。
- 标定板规格单一事实来源：`board/board_spec.json`；采集位姿：`calib_poses.py`。
