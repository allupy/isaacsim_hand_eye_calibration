#!/usr/bin/env python3
"""手眼标定 Desk（FR3 + RealSense + ChArUco 板）。相机装在臂外还是腕上都用它。

眼在手外 eye_to_hand（默认, 行为与以前一致）: 相机固定在臂外, 标定板夹在夹爪上,
    解 bTc（相机在基座系）。结果 result/calibration.json, 采样 data/。
眼在手上 eye_in_hand（腕部相机）: 相机刚性装在末端, 标定板平放固定在桌面,
    解 gTc（相机在 TCP 系）。结果 result/calibration_eye_in_hand.json, 采样
    data_eye_in_hand/。使用时 X_base = bTg(FK 实时) · gTc · X_cam。

宿主机运行（相机原生环境）:
    python3 handeye_app.py                          # 眼在手外, 0.0.0.0:8092
    python3 handeye_app.py --mount eye_in_hand      # 腕部相机
    python3 handeye_app.py --mount eye_in_hand --serial 419122270712 --port 8094
    python3 handeye_app.py --list-cameras           # 看在线相机和它们支持的流模式

接了两台相机时必须用 --serial 指定。彩色/深度分辨率不指定时按设备能力自动选
(彩色最高分辨率, 深度优先 848x480, 帧率取最接近 --fps 的), 要手动指定用 --width 等。

浏览器打开页面按步骤:
  1 板检测自检（实时角点叠加 + 板距）
  2 记录基准位姿（用页面 jog / teleop.py / RViz 摆好后点按钮）
  3 自动采集（机械臂围绕基准走位姿集, 每位姿等静止后采 6 帧角点平均）
  4 求解（内参/光束法平差/剔除离群视图/留一法不确定度）
  5 验证（在画面上点任意像素 -> 基座坐标）

前提: 相机已连接(宿主机), robot_bridge.py 已在容器内启动(:8091)。
真机运动入口都有确认/开关; 采集时速度比例 0.15。
"""
import argparse
import base64
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pyrealsense2 as rs

import calib_poses
import solver
import grasp_geom
import segmenter as segmenter_mod

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data")          # 截图等杂项输出

# 每种安装方式各自的采样目录与结果文件(名字定义在 calib_poses.MOUNTS), 互不覆盖,
# 两台相机可以各标各的
MOUNT_LABEL = {m: v["label"] for m, v in calib_poses.MOUNTS.items()}


def layout_for(mount, override=None):
    """该安装方式的 (采样目录, 结果文件)。override 供测试指到临时目录。"""
    m = calib_poses.MOUNTS[mount]
    data = override["data"] if override and "data" in override else os.path.join(HERE, m["data_dir"])
    result = (override["result"] if override and "result" in override
              else os.path.join(HERE, "result", m["result_file"]))
    return data, result

# 采集参数
AVG_FRAMES = 6            # 每位姿采多少帧做角点平均
FRAME_GAP = 0.12          # 帧间隔
SETTLE_TIMEOUT = 25.0     # 等机器人静止超时
SETTLE_GRACE = 0.6        # 静止后再等(消振)
MIN_CORNERS = 12          # 有效帧角点数下限(旧板 24 角点); 大板按半数收紧 → Camera.n_min
MIN_SHARPNESS = 25.0      # Laplacian 方差下限(D435I 定焦@0.8m 实测 ~55; 真模糊/失焦 <20)
# 采图期间的"画面在动"判据(2026-11-28 真机事故: CPU 饿死 -> 轨迹超时 -> 残留轨迹,
# settled 被冻结的反馈骗过, 14 个样本里 6 个运动模糊, 拟合比冲到 10.3)。
# 只看图像本身, 不依赖机器人反馈, 所以反馈冻结时也能挡住。
GRAB_MAX_IMG_MOTION_PX = 1.0   # 首末帧共同角点的最大位移(px)
GRAB_MAX_Q_DRIFT_RAD = 0.002   # 首末关节角最大变化(rad), 反馈活着时的第二道判据

# Home 位姿(关节角, rad): Franka FR3 的 ready/起始姿态 —— 抬起、向前、远离桌面。
# 抓取完成后回到这里, 避免停在物体上方/桌面附近。
HOME_Q = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
MOVE_VEL = 0.15           # 采集运动速度比例
CONTAINER = os.environ.get("FRANKA_CONTAINER", "franka_ros2")   # franka 栈所在容器
LOAD_WARN = 9.0           # 宿主机 1 分钟负载超过此值时, 实时控制环有被饿死的风险
DEFAULT_STREAM = (1920, 1080, 848, 480)     # 查不到设备能力时的回退(D435I 的常用配置)

# 眼在手上记录基准位姿时的检查项与阈值(自动采集都围绕基准做, 基准不好会大片丢位姿)
EIH_REF = {"min_dist": 0.20, "max_dist": 0.70,    # 相机到板距离 m
           "max_off": 0.30,                        # 板中心偏离画面中心的程度(0 中心, 1 边缘)
           "j7_warn": 1.9}                         # |j7| 超过则 ±60° 偏航位姿会无逆解


# ---------------------------------------------------------------- 小工具
def quat_pos_to_T(pos, quat):
    """(pos, quat xyzw) -> 4x4（ROS geometry_msgs 惯例）。"""
    x, y, z, w = quat
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    T = np.eye(4)
    T[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T[:3, 3] = pos
    return T


def T_to_euler_deg(T):
    r = cv2.Rodrigues(T[:3, :3])[0].ravel()
    ang = np.degrees(np.linalg.norm(r))
    axis = r / max(np.linalg.norm(r), 1e-12)
    return ang, [round(float(a), 2) for a in axis]


def bridge_call(base, method, path, body=None, timeout=10.0):
    url = base.rstrip("/") + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp), None
    except urllib.error.HTTPError as e:
        # 400 响应体里带真实原因(ok:false + msg), 优先透传而非裸 "HTTP 400"
        try:
            return json.load(e), None
        except Exception:                       # noqa: BLE001
            return None, f"HTTP {e.code}"
    except Exception as e:                      # noqa: BLE001
        return None, str(e)


def rs_dist_to_cv(intr):
    """RealSense 内参 -> OpenCV 畸变向量。"""
    if intr.model == rs.distortion.brown_conrady:
        c = list(intr.coeffs) + [0.0] * (5 - len(intr.coeffs))
        return np.array(c[:5])
    return np.zeros(5)


# ---------------------------------------------------------------- 设备发现与流模式
def query_cameras():
    """在线 RealSense 设备及其彩色/深度流模式。不连任何流, 只读设备描述。

    返回 [{serial, name, firmware, usb, color: [(w,h,fps)], depth: [...]}]。
    """
    out = []
    try:
        devices = list(rs.context().query_devices())
    except Exception:                            # noqa: BLE001
        return out
    for dev in devices:
        info = {"serial": None, "name": None, "color": [], "depth": []}
        for key, label in ((rs.camera_info.name, "name"),
                           (rs.camera_info.serial_number, "serial"),
                           (rs.camera_info.firmware_version, "firmware"),
                           (rs.camera_info.usb_type_descriptor, "usb")):
            try:
                if dev.supports(key):
                    info[label] = dev.get_info(key)
            except RuntimeError:                 # 该设备不提供这项信息
                pass
        # 真实 profile 对象上 format().name 是字符串属性, 与静态枚举 rs.format.bgr8
        # (那是方法)不一样; 统一用枚举相等比较。同一 (分辨率,帧率) 会按 rgb8/bgr8
        # 各列一遍, 用 set 去重。
        color, depth = set(), set()
        for sensor in dev.query_sensors():
            for prof in sensor.get_stream_profiles():
                try:
                    if not prof.is_video_stream_profile():
                        continue
                    vp = prof.as_video_stream_profile()
                    kind, fmt = vp.stream_type(), vp.format()
                    if kind == rs.stream.color and fmt in (rs.format.bgr8, rs.format.rgb8):
                        color.add((vp.width(), vp.height(), vp.fps()))
                    elif kind == rs.stream.depth and fmt == rs.format.z16:
                        depth.add((vp.width(), vp.height(), vp.fps()))
                except RuntimeError:
                    continue
        info["color"] = sorted(color)
        info["depth"] = sorted(depth)
        out.append(info)
    return out


def choose_stream_mode(modes, want_fps, want_size=None, prefer=None):
    """从设备支持的 (w,h,fps) 里选一个; 没有合适的返回 None。

    want_size 给了就只用该分辨率; 否则优先 prefer, 再否则取最高分辨率。
    帧率取最接近 want_fps 的。
    """
    modes = set(modes)
    if want_size is not None:
        cand = [m for m in modes if (m[0], m[1]) == tuple(want_size)]
    elif prefer and any((m[0], m[1]) == prefer for m in modes):
        cand = [m for m in modes if (m[0], m[1]) == prefer]
    elif modes:
        best = max(m[0] * m[1] for m in modes)
        cand = [m for m in modes if m[0] * m[1] == best]
    else:
        cand = []
    if not cand:
        return None
    return min(cand, key=lambda m: (abs(m[2] - want_fps), m[2]))


def print_cameras(cams):
    if not cams:
        print("没有检测到 RealSense 设备。检查 USB(要 3.0 口/线)、`rs-enumerate-devices -s`。")
        return
    for i, c in enumerate(cams):
        print(f"[{i}] {c['name']}  序列号 {c['serial']}  固件 {c['firmware']}  USB {c['usb']}")
        for kind in ("color", "depth"):
            by_size = {}
            for w, h, fps in c[kind]:
                by_size.setdefault((w, h), []).append(fps)
            print(f"     {kind:5s}: " + "  ".join(f"{w}x{h}@{'/'.join(map(str, sorted(f)))}"
                                                   for (w, h), f in sorted(by_size.items(),
                                                                           key=lambda kv: -kv[0][0] * kv[0][1])))
    if len(cams) > 1:
        print(f"接了 {len(cams)} 台: 启动时用 --serial <序列号> 指定要用哪一台。")


def resolve_streams(args, cams):
    """定下实际使用的 (序列号, width, height, depth_width, depth_height, fps)。

    两路流要用同一个帧率(align 按时间戳配对), 所以先定帧率: 两路都支持的、
    最接近 --fps 的那个; 再在该帧率下按 choose_stream_mode 的规则选分辨率。
    查不到设备(相机没接)时用 DEFAULT_STREAM, 保持"页面能开、相机线程自己重试"
    的旧行为。显式指定的分辨率设备不支持时直接报错退出。
    """
    if args.serial:
        dev = next((c for c in cams if c["serial"] == args.serial), None)
        if dev is None:
            sys.exit(f"没有序列号为 {args.serial} 的设备。在线设备: "
                     + ", ".join(f"{c['name']}({c['serial']})" for c in cams))
    elif cams:
        dev = cams[0]
        if len(cams) > 1:
            print(f"⚠ 接了 {len(cams)} 台相机且未指定 --serial, 使用 {dev['name']} "
                  f"({dev['serial']}); 要用另一台请加 --serial")
    else:
        dev = None
        print("⚠ 未检测到 RealSense 设备(相机没接?): 按默认流参数启动, "
              "页面里会显示相机错误")
    if dev is None:
        return args.serial, *DEFAULT_STREAM, args.fps
    want_c = (args.width, args.height) if args.width and args.height else None
    want_d = ((args.depth_width, args.depth_height)
              if args.depth_width and args.depth_height else None)

    def pick(kind, want_size, prefer, fps=None):
        modes = dev[kind] if fps is None else [m for m in dev[kind] if m[2] == fps]
        return choose_stream_mode(modes, args.fps, want_size=want_size, prefer=prefer)

    common = sorted({f for _, _, f in dev["color"]} & {f for _, _, f in dev["depth"]})
    fps = min(common, key=lambda f: (abs(f - args.fps), f)) if common else args.fps
    color = pick("color", want_c, None, fps) or pick("color", want_c, None)
    depth = pick("depth", want_d, (848, 480), fps) or pick("depth", want_d, (848, 480))
    if color is None:
        sys.exit(f"相机 {dev['serial']}({dev['name']}) 不支持彩色 "
                 f"{want_c[0]}x{want_c[1]}。用 --list-cameras 看支持的模式。")
    if depth is None:
        sys.exit(f"相机 {dev['serial']}({dev['name']}) 不支持深度 "
                 f"{want_d[0]}x{want_d[1]}。用 --list-cameras 看支持的模式。")
    print(f"相机: {dev['name']} 序列号 {dev['serial']}  彩色 {color[0]}x{color[1]}  "
          f"深度 {depth[0]}x{depth[1]}  {fps} fps  (USB {dev['usb']})")
    if str(dev["usb"]).startswith("2."):
        print("⚠ 相机枚举在 USB 2 上, 高分辨率流可能起不来: 换 USB 3 口/线")
    return dev["serial"], color[0], color[1], depth[0], depth[1], fps


def _sizes_text(modes):
    by_size = {}
    for w, h, fps in modes:
        by_size.setdefault((w, h), []).append(fps)
    return "  ".join(f"{w}x{h}@{'/'.join(map(str, sorted(f)))}"
                     for (w, h), f in sorted(by_size.items(), key=lambda kv: -kv[0][0] * kv[0][1]))


def _stream_error_hint(serial, width, height, dw, dh):
    """相机起不来时给一句可执行的提示(查一次设备描述, 不连流)。"""
    cams = query_cameras()
    if not cams:
        return " —— 没有检测到 RealSense 设备: 检查 USB 线/口(要 3.0), rs-enumerate-devices -s"
    if serial and all(c["serial"] != serial for c in cams):
        return (f" —— 没有序列号 {serial} 的设备, 在线: "
                + ", ".join(f"{c['name']}({c['serial']})" for c in cams))
    for c in cams:
        if serial and c["serial"] != serial:
            continue
        if not any((w, h) == (width, height) for w, h, _ in c["color"]):
            return (f" —— {c['name']}({c['serial']}) 不支持彩色 {width}x{height}, 支持: "
                    f"{_sizes_text(c['color'])}; 用 --width/--height 指定")
        if not any((w, h) == (dw, dh) for w, h, _ in c["depth"]):
            return (f" —— {c['name']}({c['serial']}) 不支持深度 {dw}x{dh}, 支持: "
                    f"{_sizes_text(c['depth'])}; 用 --depth-width/--depth-height 指定")
    return " —— 两路流可能因 USB 带宽起不来: 换 USB 3 口, 或降低分辨率/帧率"


# ---------------------------------------------------------------- 相机
class Camera:
    """采集线程（结构沿用 web_viewer.py）+ 检测线程（~10Hz ChArUco 叠加）。

    彩色流与深度流分辨率独立配置：彩色用高分辨率（角点亚像素精度更高、
    画面更清晰），深度保持较低分辨率即可（align 会重投影到彩色帧）。
    """

    def __init__(self, width, height, depth_width, depth_height, fps, board,
                 serial=None, board_spec=None):
        self.width, self.height, self.fps = width, height, fps
        self.depth_width, self.depth_height = depth_width, depth_height
        self.board = board
        self.board_spec = board_spec        # 板规格 dict(存进 samples.json; None = 默认板)
        try:
            self.n_corners = len(board.getChessboardCorners())
        except Exception:                  # noqa: BLE001
            self.n_corners = 24
        self.n_min = max(MIN_CORNERS, self.n_corners // 2)   # 有效帧角点下限(随板放大)
        self.serial = serial            # 多台相机时指定序列号; None = 第一台
        self._hint_done = False
        self.show_center = False        # 画面上画出板中心与画面中心(对基准位姿用)
        self.detector = cv2.aruco.CharucoDetector(board)
        self.lock = threading.Lock()
        self.color_raw = None
        self.depth_raw = None
        self.frame_id = 0
        self.stats = {}
        self.info = {}
        self.factory_K = None
        self.factory_dist = None
        self.detect = {"n": 0}          # 最新检测结果(角点数/ids/corners)
        self.error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._det_thread = threading.Thread(target=self._detect_loop, daemon=True)
        self._overlay_cache = {}
        self._enc_cache = None

    def start(self):
        self._thread.start()
        self._det_thread.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        while not self._stop.is_set():
            pipeline = rs.pipeline()
            cfg = rs.config()
            if self.serial:
                cfg.enable_device(self.serial)
            cfg.enable_stream(rs.stream.depth, self.depth_width, self.depth_height,
                               rs.format.z16, self.fps)
            cfg.enable_stream(rs.stream.color, self.width, self.height,
                              rs.format.bgr8, self.fps)
            try:
                profile = pipeline.start(cfg)
            except Exception as e:                   # noqa: BLE001
                msg = f"启动失败: {e}"
                if not self._hint_done:              # 只在第一次失败时查一次设备
                    self._hint_done = True
                    msg += _stream_error_hint(self.serial, self.width, self.height,
                                              self.depth_width, self.depth_height)
                with self.lock:
                    self.error = msg
                time.sleep(2)
                continue
            try:
                dev = profile.get_device()
                depth_scale = dev.first_depth_sensor().get_depth_scale()
                cp = profile.get_stream(rs.stream.color).as_video_stream_profile()
                intr = cp.get_intrinsics()
                self.factory_K = np.array([[intr.fx, 0, intr.ppx],
                                           [0, intr.fy, intr.ppy],
                                           [0, 0, 1.0]])
                self.factory_dist = rs_dist_to_cv(intr)
                info = {}
                for key, label in ((rs.camera_info.name, "name"),
                                   (rs.camera_info.serial_number, "serial"),
                                   (rs.camera_info.firmware_version, "firmware")):
                    try:
                        info[label] = dev.get_info(key)
                    except RuntimeError:
                        pass
                info["depth_scale"] = depth_scale
                info["resolution"] = f"{self.width}x{self.height}"
                info["distortion_model"] = intr.model.name() if callable(intr.model.name) else str(intr.model)
                info["factory_dist"] = np.asarray(self.factory_dist).tolist()
                with self.lock:
                    self.info = info
                    self.error = None

                align = rs.align(rs.stream.color)
                while not self._stop.is_set():
                    frames = pipeline.wait_for_frames(timeout_ms=5000)
                    aligned = align.process(frames)
                    depth_f = aligned.get_depth_frame()
                    color_f = aligned.get_color_frame()
                    if not depth_f or not color_f:
                        continue
                    c = np.asanyarray(color_f.get_data()).copy()
                    d = np.asanyarray(depth_f.get_data()).copy()
                    with self.lock:
                        self.color_raw, self.depth_raw = c, d
                        self.frame_id += 1
                        fid = self.frame_id
                        # 深度统计: 仅每 30 帧(1Hz)在 4x 降采样上算 ——
                        # 每帧对 200 万像素做多遍运算曾让本线程吃满一核
                        if fid % 30 == 0 or not self.stats:
                            ds = d[::4, ::4].astype(np.float32) * depth_scale
                            valid = ds[ds > 0]
                            center = float(ds[ds.shape[0] // 2, ds.shape[1] // 2])
                            self.stats = {
                                "ts": time.time(),
                                "depth_valid_pct": round(100.0 * valid.size / ds.size, 1),
                                "depth_mean_m": round(float(valid.mean()), 3) if valid.size else None,
                                "depth_min_m": round(float(valid.min()), 3) if valid.size else None,
                                "depth_max_m": round(float(valid.max()), 3) if valid.size else None,
                                "depth_center_m": round(center, 3) if center > 0 else None,
                            }
            except Exception as e:                   # noqa: BLE001
                with self.lock:
                    self.error = f"采集异常: {e}"
            finally:
                try:
                    pipeline.stop()
                except Exception:                    # noqa: BLE001
                    pass
            if not self._stop.is_set():
                time.sleep(1)

    def _detect_loop(self):
        """~10Hz 对最新彩色帧做 ChArUco 检测(带 PnP 板距离)。"""
        while not self._stop.is_set():
            with self.lock:
                c = self.color_raw if self.color_raw is not None else None
                K = self.factory_K
                dist = self.factory_dist
            if c is not None and K is not None:
                try:
                    # 半分辨率检测(ArUco 在 1080p 全分辨率上很重), 角点坐标放大回全分辨率
                    small = cv2.resize(c, (c.shape[1] // 2, c.shape[0] // 2),
                                       interpolation=cv2.INTER_AREA)
                    corners, ids = solver.detect_charuco(small, self.board, self.detector)
                    if len(ids):
                        corners = corners * 2.0
                    det = {"n": int(len(ids)), "ids": ids.tolist() if len(ids) else [],
                           "corners": corners.tolist() if len(ids) else [],
                           "ts": time.time()}
                    if len(ids):
                        # 板中心像素(给"记录基准位姿"时的居中检查用; 板只露一半时会有偏)
                        det["center_uv"] = [float(corners[:, 0].mean()),
                                            float(corners[:, 1].mean())]
                    if len(ids) >= 6:
                        obj = solver.board_objpoints(self.board)[np.asarray(ids, int)]
                        # 走 solver.pnp_pose: 它对"相机正对板"的退化情形有兜底,
                        # 而直接调 IPPE 在这种视图上可能吐 NaN(NaN 进 JSON 会让页面轮询挂掉)
                        _, _, tvec = solver.pnp_pose(
                            obj, np.ascontiguousarray(corners, np.float64), K, dist)
                        if np.all(np.isfinite(tvec)):
                            det["board_dist_m"] = float(np.linalg.norm(tvec))
                    with self.lock:
                        self.detect = det
                except Exception:                    # noqa: BLE001
                    pass
            time.sleep(0.2)

    def get_frame(self):
        with self.lock:
            return (self.color_raw.copy() if self.color_raw is not None else None,
                    self.depth_raw.copy() if self.depth_raw is not None else None,
                    self.frame_id)

    def depth_scale(self):
        with self.lock:
            return self.info.get("depth_scale", 0.001)

    def draw_overlay(self, img):
        """把检测结果画到帧上（角点 + id + 状态角标）。"""
        with self.lock:
            det = dict(self.detect)
            K = self.factory_K
            dist = self.factory_dist
        n = det.get("n", 0)
        if n:
            corners = np.asarray(det["corners"], np.float32)
            ids = np.asarray(det["ids"], int)
            cv2.aruco.drawDetectedCornersCharuco(img, corners.reshape(-1, 1, 2), ids)
        color = (0, 200, 0) if n >= self.n_min else ((0, 165, 255) if n else (0, 0, 220))
        txt = f"corners {n}/{self.n_corners}"
        if det.get("board_dist_m"):
            txt += f"  board {det['board_dist_m']:.2f}m"
        cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if n and det.get("center_uv") and getattr(self, "show_center", False):
            cv2.drawMarker(img, tuple(int(round(v)) for v in det["center_uv"]),
                           (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
            cv2.drawMarker(img, (img.shape[1] // 2, img.shape[0] // 2),
                           (255, 255, 0), cv2.MARKER_CROSS, 24, 1)
        return img

    def jpeg(self):
        # 按帧缓存编码: 多客户端/同帧重复调用共享一次编码, 大幅降 CPU
        with self.lock:
            fid = self.frame_id
            if self._enc_cache and self._enc_cache[0] == fid:
                return self._enc_cache[1], fid
            c = self.color_raw.copy() if self.color_raw is not None else None
        if c is None:
            return None, fid
        img = self.draw_overlay(c)
        # 推流用半分辨率(实时预览够用, 编码开销降至 1/4); 分割/求解仍用全分辨率帧
        img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2),
                         interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        data = enc.tobytes() if ok else None
        with self.lock:
            self._enc_cache = (fid, data)
        return data, fid


# ---------------------------------------------------------------- 应用状态
class App:
    def __init__(self, camera, bridge_url, no_sam=False, mount="eye_to_hand", layout=None):
        if mount not in calib_poses.MOUNTS:
            raise ValueError(f"未知 mount {mount!r}, 可选 {sorted(calib_poses.MOUNTS)}")
        self.camera = camera
        self.bridge = bridge_url
        self.mount = mount
        self.eih = mount == "eye_in_hand"
        self.design, self.offset_frame = calib_poses.design_for(mount)
        self.data_dir, self.result_path = layout_for(mount, layout)
        self.ref = self._load_ref()           # 基准位姿(持久化, 重启不丢)
        self.result = self._load_result()     # 上次标定结果(重启不丢)
        self.session, self.samples = self._load_last_session()
        self.capture = None                   # 进行中的采集线程句柄
        self.capture_log = []                 # 活动日志(采集/抓取共用)
        self.segmenter = segmenter_mod.Segmenter()
        # 后台预热 SAM(子进程加载模型 ~20s+), 用户首次点击时已就绪
        if not no_sam:
            threading.Thread(target=self.segmenter.warmup, daemon=True).start()
        self.grasp_pending = None             # 待确认的分割结果
        self.grasp_thread = None
        # 抓取取消: 置位后 _run_grasp 在下一个检查点退出, 并取消正在执行的轨迹。
        # 之前 /api/grasp/cancel 只清 grasp_pending, 运动照跑完(2026-12-01 发现)。
        self.grasp_cancel = threading.Event()
        self._ee_link = None                  # FK 用的 TCP 连杆名(采到第一个样本时填)
        self._meta = None                     # 相机身份(开采集时填)
        # 一键恢复(重启栈+桥)的状态; 页面"恢复"按钮驱动, 不影响本进程
        self.recover_proc = None
        self.recover_state = None             # running / ok / failed
        # 腕部相机: 画面上画出板中心/画面中心, 摆基准位姿时知道往哪 jog
        if self.eih:
            camera.show_center = True

    # ---- 各安装方式各自的持久化文件 ----
    @property
    def _ref_path(self):
        return os.path.join(self.data_dir, "last_reference.json")

    def _load_result(self):
        try:
            if os.path.exists(self.result_path):
                with open(self.result_path) as f:
                    r = json.load(f)
                # 结果的安装方式必须与当前一致(文件放错目录时不要将错就错)
                if r.get("mount", "eye_to_hand") == self.mount:
                    return r
                print(f"⚠ {self.result_path} 是 {r.get('mount')} 的结果, 与当前 "
                      f"{self.mount} 不符, 不加载")
        except Exception:                      # noqa: BLE001
            pass
        return None

    def _load_last_session(self):
        """重启后恢复最近一次采集的样本(可重新求解)。"""
        try:
            import glob
            sessions = sorted(glob.glob(os.path.join(self.data_dir, "2*")))
            for s in reversed(sessions):
                path = os.path.join(s, "samples.json")
                if os.path.exists(path):
                    with open(path) as f:
                        meta = json.load(f)
                    # 记住这批样本是用哪块板采的: 换板后角点编号对不上, 不能拿来求解
                    self._samples_board = meta.get("board")
                    return s, meta.get("samples", [])
        except Exception:                      # noqa: BLE001
            pass
        return None, []

    @staticmethod
    def _board_key(spec):
        """板规格的可比较指纹(方格数 + 方格/marker 边长)。"""
        if not spec:
            return None
        return (tuple(spec.get("squares") or ()),
                round(float(spec.get("square_mm", 0)), 3),
                round(float(spec.get("marker_mm", 0)), 3))

    def _load_ref(self):
        try:
            if os.path.exists(self._ref_path):
                with open(self._ref_path) as f:
                    return json.load(f)
        except Exception:                      # noqa: BLE001
            pass
        return None

    def _save_ref(self):
        try:
            os.makedirs(self.data_dir, exist_ok=True)
            with open(self._ref_path, "w") as f:
                json.dump(self.ref, f)
        except Exception:                      # noqa: BLE001
            pass

    def camera_meta(self):
        """写进采样/结果文件里的相机身份(结果只对这台相机、这个装法有效)。"""
        with self.camera.lock:
            info = dict(getattr(self.camera, "info", {}) or {})
            K = getattr(self.camera, "factory_K", None)
            dist = getattr(self.camera, "factory_dist", None)
        meta = {"name": info.get("name"), "serial": info.get("serial"),
                "firmware": info.get("firmware"),
                "image_size": [self.camera.width, self.camera.height],
                "depth_size": [self.camera.depth_width, self.camera.depth_height]}
        if K is not None:
            meta["factory_K"] = np.asarray(K, np.float64).tolist()
            meta["factory_dist"] = np.asarray(dist, np.float64).ravel().tolist()
        return meta

    # ---- 采集编排 ----
    def start_capture(self):
        if self.capture and self.capture.is_alive():
            return False, "采集已在进行中"
        if self.ref is None:
            return False, "尚未记录基准位姿"
        self.capture = threading.Thread(target=self._capture_worker, daemon=True)
        self.capture.start()
        return True, "已开始"

    def stop_capture(self):
        if self.capture and self.capture.is_alive():
            self._abort = True
            return True, "停止请求已发出(完成当前位姿后停止)"
        return False, "没有进行中的采集"

    _abort = False

    # ---- 一键恢复(重启栈+桥, 不动机械臂; 本进程在宿主机, 不会被杀) ----
    def start_recovery(self):
        if self.capture and self.capture.is_alive():
            return False, "采集进行中, 拒绝恢复(先停止采集)"
        if self.grasp_thread and self.grasp_thread.is_alive():
            return False, "抓取进行中, 拒绝恢复"
        if self.recover_proc is not None and self.recover_proc.poll() is None:
            return False, "恢复已在进行中"
        script = os.path.join(HERE, "recover_robot.py")
        if not os.path.exists(script):
            return False, f"恢复脚本不存在: {script}"
        self.recover_state = "running"
        self._log("[恢复] 开始: 杀旧栈/旧桥 → 重新启动 → 验证(机械臂不动)")
        self.recover_proc = subprocess.Popen(
            [sys.executable, "-u", script], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=self._recovery_reader, daemon=True).start()
        return True, "恢复已开始, 约 1 分钟; 日志会滚动显示进度"

    def _recovery_reader(self):
        proc = self.recover_proc
        try:
            for line in proc.stdout:
                self._log(line.rstrip())      # 进页面日志, 用户看得到每一步
            code = proc.wait()
            self.recover_state = "ok" if code == 0 else f"failed({code})"
            self._log(f"[恢复] {'✔ 完成, 请点「微动自检」确认' if code == 0 else f'✘ 失败(返回码 {code}), 看日志'}")
        except Exception as e:                 # noqa: BLE001
            self.recover_state = "failed"
            self._log(f"[恢复] 读取输出异常: {e}")

    def recovering(self):
        return self.recover_proc is not None and self.recover_proc.poll() is None

    def _log(self, msg):
        self.capture_log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        self.capture_log = self.capture_log[-50:]
        # flush: stdout 重定向到文件时默认块缓冲, 日志会滞后数分钟(2026-12-01 踩到,
        # 抓取已经跑完但日志停在中间, 让人误以为卡住)
        print("[capture]", msg, flush=True)

    def _wait_settled(self):
        t0 = time.time()
        while time.time() - t0 < SETTLE_TIMEOUT:
            st, err = bridge_call(self.bridge, "GET", "/state", timeout=6.0)
            if err or not st.get("settled") or (st.get("js_age") or 9) > 0.5:
                time.sleep(0.2)
                continue
            return st
        return None

    def _capture_worker(self):
        self._abort = False
        try:
            self._run_capture()
        except Exception as e:                        # noqa: BLE001
            self._log(f"采集异常终止: {type(e).__name__}: {e}")

    def _run_capture(self):
        # 会话目录(各安装方式各自的目录)
        self.session = os.path.join(self.data_dir, time.strftime("%Y%m%d_%H%M%S"))
        img_dir = os.path.join(self.session, "images")
        os.makedirs(img_dir, exist_ok=True)
        self.samples = []
        self._samples_board = getattr(self.camera, "board_spec", None)  # 这批样本用的板
        self._meta = self.camera_meta()      # 相机身份 + 出厂内参, 随样本一起落盘
        self._log(f"新会话 {self.session}  [{MOUNT_LABEL[self.mount]}]")

        poses, err = self._gen_poses()
        if err:
            self._log(f"位姿生成失败: {err}")
            return
        self._log(f"生成 {len(poses)} 个标定位姿(围绕基准: "
                  f"{calib_poses.design_scope(self.design)['text']})")

        # 先回基准位姿(记录时验证过可达), 从已知良好状态开始序列
        self._log("先回基准位姿…")
        ok, msg = self._move_to({"pos": self.ref["pos"], "quat": self.ref["quat"]},
                                first=True)
        if not ok:
            self._log(f"回基准失败({msg}), 仍继续尝试位姿序列")

        for i, pose in enumerate(poses):
            if self._abort:
                self._log("用户请求停止")
                break
            # 1) 运动
            ok, msg = self._move_to(pose, i == 0)
            if not ok:
                self._log(f"位姿 {i + 1}/{len(poses)}: 运动失败({msg}) -> 跳过")
                continue
            self._log(f"位姿 {i + 1}/{len(poses)}: 运动 ok, 等静止…")
            # 2) 等静止
            st = self._wait_settled()
            if st is None:
                self._log(f"位姿 {i + 1}: 等待静止超时 -> 跳过")
                continue
            time.sleep(SETTLE_GRACE)
            # 3) 采图(多帧角点平均)
            sample, why = self._grab_average(st, i)
            if sample is None:
                self._log(f"位姿 {i + 1}: 采样丢弃({why})")
                continue
            # 4) 落盘(深度帧存 .npy, JSON 里只放路径 —— 200 万像素不能进 JSON)
            img_path = os.path.join(img_dir, f"pose_{i:02d}.png")
            cv2.imwrite(img_path, sample.pop("image"))
            sample["image"] = os.path.relpath(img_path, HERE)
            d_arr = sample.pop("depth", None)
            if d_arr is not None:
                d_path = os.path.join(img_dir, f"pose_{i:02d}_depth.npy")
                np.save(d_path, np.asarray(d_arr, np.uint16))
                sample["depth_file"] = os.path.relpath(d_path, HERE)
                sample["depth_scale"] = self.camera.depth_scale()
            self.samples.append(sample)
            self._save_samples()
            self._log(f"位姿 {i + 1}: 采样有效(角点 {sample['n_corners']}, "
                      f"清晰度 {sample['sharpness']:.0f}) -> 共 {len(self.samples)}")

        # 无论如何都回基准(下次采集/手动操作从良好状态开始)
        if self.ref and not self._abort:
            self._log("采集结束, 回基准位姿…")
            self._move_to({"pos": self.ref["pos"], "quat": self.ref["quat"]}, first=False)

        n = len(self.samples)
        if n >= 12:
            self._log(f"采集完成: {n} 个有效样本(建议 ≥12)。可执行求解。")
        else:
            self._log(f"采集结束: 仅 {n} 个有效样本(<12)。建议调整基准/相机后重采。")
        if self.eih and n >= 12:
            skipped = len(self.design) - n
            if skipped > len(self.design) // 3:
                self._log(f"提示: {len(self.design)} 个位姿里有 {skipped} 个没采到。多半是板在"
                          "大倾角下出了画面 —— 把相机抬远一点(板距 0.35~0.45m)、板中心对正"
                          "画面中心后重采, 精度会更好。")

    def _gen_poses(self):
        """围绕基准位姿生成采集位姿。本地计算, 与 robot_bridge 的 /poses/generate
        用的是同一个 compose(): 位姿设计随安装方式变化时不必重启桥。"""
        return calib_poses.compose_all(self.ref["pos"], self.ref["quat"], self.design,
                                       self.offset_frame), None

    def _move_to(self, pose, first):
        # 标定采集用松容差(10mm/0.10rad): 记录的是 FK 实际位姿, 目标容差不进入
        # 标定数据; 大倾角位姿用抓取级紧容差会 IK 无解
        r, err = bridge_call(self.bridge, "POST", "/move/cartesian",
                             {"pos": pose["pos"], "quat": pose["quat"], "vel": MOVE_VEL,
                              "box": self.TOL["transit"][0], "tol_rot": self.TOL["transit"][1]},
                             timeout=100.0)
        if err:
            return False, err
        return bool(r.get("ok")), r.get("msg", "?")

    def _grab_average(self, st, idx):
        """静止后采 AVG_FRAMES 帧, 角点按 id 平均; 结合机器人位姿成样本。

        采图期间画面若在动(残留轨迹/没停稳)就丢弃整个样本: 角点平均会把不同时刻
        的板位姿混在一起, 而 bTg 只取一个时刻 —— 这种样本是标定的系统误差源。
        """
        acc, sharp = {}, []
        first_frame, last_frame = {}, {}
        for _ in range(AVG_FRAMES):
            c, _, _ = self.camera.get_frame()
            if c is None:
                continue
            gray = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if c.ndim == 3 else c
            sharp.append(cv2.Laplacian(gray, cv2.CV_64F).var())
            corners, ids = solver.detect_charuco(c, self.camera.board,
                                                 self.camera.detector)
            frame = {int(cid): corners[k] for k, cid in enumerate(ids.tolist())}
            if not first_frame:
                first_frame = frame
            last_frame = frame
            for cid, pt in frame.items():
                acc.setdefault(cid, []).append(pt)
            time.sleep(FRAME_GAP)
        if not acc:
            return None, "无检测"
        n = len(acc)
        if n < self.camera.n_min:
            return None, f"角点不足 {n}/{self.camera.n_min}"
        sharpness = float(np.mean(sharp)) if sharp else 0.0
        if sharpness < MIN_SHARPNESS:
            return None, f"清晰度不足 {sharpness:.0f}/{MIN_SHARPNESS}"
        common = set(first_frame) & set(last_frame)
        img_motion = max((float(np.linalg.norm(np.asarray(first_frame[i], float)
                                               - np.asarray(last_frame[i], float)))
                          for i in common), default=0.0)
        if img_motion > GRAB_MAX_IMG_MOTION_PX:
            return None, (f"采图期间画面在动({img_motion:.1f}px > "
                          f"{GRAB_MAX_IMG_MOTION_PX}px) — 机械臂没停稳, 丢弃")
        ids_out = sorted(acc.keys())
        corners_out = np.array([np.mean(acc[i], axis=0) for i in ids_out])
        # 同步重读机器人位姿(FK 用的就是当前关节)
        st2, err = bridge_call(self.bridge, "GET", "/state", timeout=6.0)
        if err or "pos" not in (st2 or {}):
            st2 = st
        q0 = np.asarray(st.get("q") or [], float)
        q1 = np.asarray(st2.get("q") or [], float)
        if q0.size and q0.size == q1.size:
            q_drift = float(np.abs(q1 - q0).max())
            if q_drift > GRAB_MAX_Q_DRIFT_RAD:
                return None, (f"采图期间关节角变了({q_drift:.4f}rad > "
                              f"{GRAB_MAX_Q_DRIFT_RAD}) — 机械臂没停稳, 丢弃")
        if (st2 or {}).get("ee_link"):
            self._ee_link = st2["ee_link"]     # gTc/bTc 是相对这个连杆定义的
        bTg = quat_pos_to_T(st2["pos"], st2["quat"]).tolist()
        c, d_at_capture, _ = self.camera.get_frame()
        return {
            "index": idx, "bTg": bTg, "q": st2.get("q"),
            "corners": corners_out.tolist(), "ids": ids_out,
            "n_corners": n, "sharpness": sharpness, "img_motion_px": round(img_motion, 3),
            "image": c if c is not None else np.zeros((10, 10, 3), np.uint8),
            "depth": d_at_capture,       # 对齐深度(原始 uint16), 供打印比例校验/离线复查
        }, None

    def _save_samples(self):
        if self.session:
            with open(os.path.join(self.session, "samples.json"), "w") as f:
                json.dump({"bridge": self.bridge, "mount": self.mount,
                           "reference": self.ref,
                           "camera": getattr(self, "_meta", None),
                           "board": getattr(self.camera, "board_spec", None),
                           "ee_link": getattr(self, "_ee_link", None),
                           "design": {"offset_frame": self.offset_frame,
                                      "scope": calib_poses.design_scope(self.design)["text"],
                                      "entries": [list(e[:3]) + [list(e[3])]
                                                  for e in self.design]},
                           "samples": self.samples}, f, indent=1)

    # ---- 求解 ----
    def do_solve(self):
        if len(self.samples) < 6:
            return None, f"样本不足({len(self.samples)} < 6), 先采集"
        cam = self.camera
        # 换板后旧样本的角点编号与新板对不上, 解出来是垃圾 —— 直接拒绝
        cur = self._board_key(getattr(cam, "board_spec", None))
        old = self._board_key(getattr(self, "_samples_board", None))
        if old and cur and old != cur:
            return None, (f"这批样本是用 {old[0][0]}x{old[0][1]} @{old[1]:g}mm 的板采的, "
                          f"当前装的是 {cur[0][0]}x{cur[0][1]} @{cur[1]:g}mm —— "
                          "角点编号对不上, 请用新板重新采集")
        image_size = (cam.width, cam.height)
        try:
            result = solver.solve(self.samples, cam.board, image_size,
                                  factory_K=cam.factory_K,
                                  factory_dist=cam.factory_dist, mount=self.mount)
        except RuntimeError as e:
            # 求解器只在数据自相矛盾时抛错(样本不足/约定被破坏/残差异常), 原样透传
            return None, f"求解失败: {e}"
        result["camera"] = self.camera_meta()
        if getattr(self.camera, "board_spec", None):
            result["board"] = dict(self.camera.board_spec)   # 结果元数据跟实际板走
        if getattr(self, "_ee_link", None):
            result["tcp_link"] = self._ee_link
        self.result = result
        solver.save_result(self.result_path, result)
        if self.session:
            with open(os.path.join(self.session, "result.json"), "w") as f:
                json.dump(result, f, indent=1)
        return result, None

    # ---- 坐标链路 ----
    def cam_to_base_T(self, st=None):
        """相机系 → 基座系 的 4x4。返回 (T, 机器人状态, 错误)。

        眼在手外: bTc, 标定常数。
        眼在手上: bTg(当前 FK) · gTc —— 相机随臂动, 每一帧对应的 bTg 都不同, 所以
        必须用采帧那一刻的位姿, 并且要求机械臂静止(动着的帧和位姿对不上)。
        """
        if self.result is None:
            return None, None, "尚未标定, 先求解"
        if not self.eih:
            return np.asarray(self.result["bTc"], np.float64), None, None
        err = None
        if st is None:
            st, err = bridge_call(self.bridge, "GET", "/state", timeout=6.0)
        if err or "pos" not in (st or {}):
            return None, None, f"读机器人位姿失败({err or 'FK 不可用'})"
        if not st.get("settled") or (st.get("js_age") or 9) > 0.5:
            return None, st, "腕部相机随臂一起动: 请等机械臂完全静止后再点"
        gTc = np.asarray(self.result["gTc"], np.float64)
        return quat_pos_to_T(st["pos"], st["quat"]) @ gTc, st, None

    # ---- 验证 ----
    def verify_point(self, u, v):
        """像素 -> 相机系 3D(深度) -> 基座坐标(腕部相机另给 TCP 系坐标)。"""
        if self.result is None:
            return None, "尚未标定, 先求解"
        K = np.asarray(self.result["intrinsics"]["K"], np.float64)
        c, d, _ = self.camera.get_frame()
        if c is None or d is None:
            return None, "无帧"
        bTc, st, err = self.cam_to_base_T()     # 先取帧再读位姿(与 segment 同序)
        if err:
            return None, err
        r = 2
        u_i, v_i = int(round(u)), int(round(v))
        patch = d[max(0, v_i - r):v_i + r + 1, max(0, u_i - r):u_i + r + 1].astype(np.float32)
        scale = self.camera.depth_scale()
        valid = patch[patch > 0] * scale
        if valid.size < 5:
            return None, "该处无有效深度"
        z = float(np.median(valid))
        Xc = grasp_geom.pixels_to_cam([u], [v], [z], K, self._dist())[0]
        Xb = (bTc @ np.append(Xc, 1.0))[:3]
        out = {"cam_m": [round(x, 4) for x in Xc],
               "base_m": [round(x, 4) for x in Xb]}
        if self.eih:
            gTc = np.asarray(self.result["gTc"], np.float64)
            out["tcp_m"] = [round(x, 4) for x in (gTc @ np.append(Xc, 1.0))[:3]]
            out["tcp_pose"] = {"pos": st["pos"], "quat": st["quat"]}
        return out, None

    def _dist(self):
        """标定结果里的畸变系数(旧结果没有则按 0)。"""
        return np.asarray(self.result["intrinsics"].get("dist", [0] * 5), np.float64)

    # ---- 点击分割 ----
    def segment(self, u, v):
        """点击像素 -> SAM 掩膜 -> 抓取参数 + 叠加图(base64 JPEG)。"""
        if self.result is None:
            return None, "尚未标定, 先完成手眼标定"
        c, d, _ = self.camera.get_frame()
        if c is None or d is None:
            return None, "相机无帧"
        # 取到帧立刻读机器人位姿(腕部相机的相机→基座变换随位姿变, 且要求静止),
        # 不能等 SAM 跑完再读
        bTc, _, err = self.cam_to_base_T()
        if err:
            return None, err
        try:
            mask = self.segmenter.predict(c, [(int(u), int(v))])
        except Exception as e:                        # noqa: BLE001
            return None, f"分割失败: {e}"
        if int(mask.sum()) < 500:
            return None, f"掩膜过小({int(mask.sum())}px), 点在物体中间再试"
        K = np.asarray(self.result["intrinsics"]["K"], np.float64)
        dist = self._dist()
        scale = self.camera.depth_scale()
        d_clean = grasp_geom.clean_depth(d)          # 去散斑(飞点会让质心偏移)
        points = grasp_geom.mask_to_base_points(mask, d_clean, scale, K, bTc, dist,
                                                stride=2)
        if len(points) < 30:
            return None, "物体处无有效深度(太近/太远/反光?)"
        table_z = grasp_geom.estimate_table_z(d_clean, scale, K, bTc, mask, dist)
        try:
            params = grasp_geom.grasp_params(points, table_z)
        except RuntimeError as e:
            return None, str(e)
        ov = grasp_geom.draw_grasp_overlay(c, mask, params, bTc, K, dist)
        ok, enc = cv2.imencode(".jpg", ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None, "叠加图编码失败"
        self.grasp_pending = {"params": params, "ts": time.time()}
        p = dict(params)
        p["center"] = [round(x, 4) for x in params["center"]]
        for k in ("size_major", "size_minor", "top_z", "height",
                  "table_z", "grasp_z", "grasp_width", "open_width"):
            p[k] = round(params[k], 4) if params[k] is not None else None
        p["yaw"] = round(params["yaw"], 1)
        return {"params": p, "overlay": base64.b64encode(enc).decode(),
                "mask_px": int(mask.sum()),
                "uncertainty": solver.headline_mm(self.result)}, None

    # ---- 基准位姿 ----
    def record_reference(self):
        """把当前 TCP 位姿记为基准。返回 (ok, 提示, 检查信息)。"""
        st, err = bridge_call(self.bridge, "GET", "/state", timeout=6.0)
        if err or "pos" not in (st or {}):
            return False, err or "FK 不可用", {}
        if not st.get("settled"):
            return False, "机器人未静止", {}
        info = {}
        if self.eih:
            ok, msg, info = self._check_reference_eih(st)
            if not ok:
                return False, msg, info
        self.ref = {"pos": st["pos"], "quat": st["quat"], "q": st["q"], "check": info}
        self._save_ref()
        return True, "", info

    def _check_reference_eih(self, st):
        """腕部相机的基准位姿检查: 自动采集全都围绕它做, 板没看全/没对正/太近太远
        都会让大片位姿丢掉。不过关的拒绝记录并给出怎么调; 能过关但有隐患的给 warn。"""
        cam = self.camera
        with cam.lock:
            det = dict(cam.detect)
        info, warn = {}, None
        n = int(det.get("n", 0))
        info["corners"] = n
        if time.time() - (det.get("ts") or 0.0) > 2.0:
            return False, "相机没有在出图(2 秒内没有检测结果), 先看相机状态", info
        if n < cam.n_min:
            return False, (f"画面里板角点只有 {n} 个(至少 {cam.n_min}): 用 jog 让腕部相机"
                           "正对标定板、板完整入画, 再记录"), info
        w, h = cam.width, cam.height
        cu, cv_ = det.get("center_uv") or [w / 2.0, h / 2.0]
        off = [abs(cu - w / 2.0) / (w / 2.0), abs(cv_ - h / 2.0) / (h / 2.0)]
        info["center_off"] = [round(x, 2) for x in off]
        if max(off) > EIH_REF["max_off"]:
            side_x = "右" if cu > w / 2 else "左"
            side_y = "下" if cv_ > h / 2 else "上"
            return False, (f"板中心偏到画面{side_x}{side_y}方 {max(off) * 100:.0f}%"
                           f"(应 < {EIH_REF['max_off'] * 100:.0f}%): 相机朝那一侧平移"
                           "(画面上黄十字=板中心, 蓝十字=画面中心, 两个对上)"), info
        dist_m = det.get("board_dist_m")
        info["board_dist_m"] = round(dist_m, 3) if dist_m else None
        if dist_m is None:
            warn = "板距测不出, 采集时远近位姿可能丢"
        elif dist_m < EIH_REF["min_dist"]:
            return False, (f"相机离板只有 {dist_m:.2f} m, 太近(大倾角时板会出画, "
                           f"深度也可能无效): 抬高到 0.25~0.45 m"), info
        elif dist_m > EIH_REF["max_dist"]:
            return False, f"相机离板 {dist_m:.2f} m, 太远(板在画面里太小): 降到 0.25~0.45 m", info
        if n < 24:
            warn = (warn + ";" if warn else "") + \
                f"板只有 {n}/24 个角点在画面里: 大倾角位姿会丢一些, 最好退远一点让板完整入画"
        q = st.get("q") or []
        if len(q) == 7 and abs(q[6]) > EIH_REF["j7_warn"]:
            # ±60° 偏航位姿要靠 j7 转, j7 贴着限位时一半的偏航位姿会无逆解被跳过
            warn = (warn + ";" if warn else "") + (
                f"腕关节 j7={q[6]:.2f} rad 离 0 较远: 偏航位姿可能因接近限位(±2.90)被跳过, "
                "先用 jog 的 Yaw 把它转回 0 附近更稳")
        if warn:
            info["warn"] = warn
        return True, "", info

    # ---- 抓取执行 ----
    def start_grasp(self, dry):
        if self.grasp_thread and self.grasp_thread.is_alive():
            return False, "抓取已在进行中"
        if self.grasp_pending is None:
            return False, "没有待确认的目标, 先在抓取模式下点击物体"
        if self.result is None:
            return False, "尚未标定"
        params = dict(self.grasp_pending["params"])
        self.grasp_cancel.clear()             # 新一轮抓取, 清掉上次的取消请求
        self.grasp_thread = threading.Thread(
            target=self._grasp_worker, args=(params, dry), daemon=True)
        self.grasp_thread.start()
        return True, "演练模式(不动机器人)…" if dry else "抓取已开始"

    def _grasp_worker(self, params, dry):
        try:
            self._run_grasp(params, dry)
        except Exception as e:                        # noqa: BLE001
            self._log(f"抓取异常终止: {type(e).__name__}: {e}")

    # 运动目标容差档: 抓取位 5mm(TCP 停在哪手指就在哪), 过渡 10mm(IK 好解)
    TOL = {"grasp": (0.005, 0.05), "transit": (0.010, 0.10)}

    def _bridge_line(self, pos, quat, vel, timeout=120.0):
        """笛卡尔直线运动(走桥的 /move/line): 真正的直线插值, 不会先抬腕再下降。
        用于竖直下降/抬升这类需要直线的动作; 与 OMPL 的笛卡尔约束规划不同。"""
        r, err = bridge_call(self.bridge, "POST", "/move/line",
                             {"pos": list(pos), "quat": list(quat), "vel": vel},
                             timeout=timeout)
        if err:
            return False, err
        return bool(r.get("ok")), str(r.get("msg", "?"))

    def _bridge_move(self, pos, quat, vel, tol="grasp", timeout=120.0):
        """发笛卡尔运动。紧容差因 IK 无解失败时自动退一档松容差重试。"""
        box, rot = self.TOL[tol]
        r, err = bridge_call(self.bridge, "POST", "/move/cartesian",
                             {"pos": list(pos), "quat": list(quat), "vel": vel,
                              "box": box, "tol_rot": rot}, timeout=timeout)
        if err:
            return False, err
        msg = str(r.get("msg", "?"))
        if r.get("ok"):
            return True, msg
        # 仅对"目标无逆解"退档; 超时/-6 是机器人状态问题, 重试无意义
        if tol == "grasp" and ("33102" in msg or "规划失败" in msg or "-1" in msg):
            box, rot = self.TOL["transit"]
            r, err = bridge_call(self.bridge, "POST", "/move/cartesian",
                                 {"pos": list(pos), "quat": list(quat), "vel": vel,
                                  "box": box, "tol_rot": rot}, timeout=timeout)
            if err:
                return False, err
            if r.get("ok"):
                self._log("  (紧容差无逆解, 已用 10mm 松容差到位 —— 精度略降)")
            return bool(r.get("ok")), str(r.get("msg", "?"))
        return False, msg

    # 抓取策略: 先移动到物体正上方的"观察位姿"再观察一次, 然后垂直下降抓取。
    # 观察位姿比悬停高(0.30 m): D435I 定焦 + 深度下限 0.28m, 悬停 0.10m 时相机
    # 离物体太近对不了焦; 0.30m 时相机距物体 ~0.38m, 清晰且深度有效。
    LOOK_HEIGHT = 0.30           # 观察位姿相对物体顶面的高度(m)
    REOBSERVE_UPDATE_MM = 30.0   # 再观察与初次估计差异超过此值才更新目标(mm)
    # 抓取深度: TCP(fr3_hand_tcp=指尖中心) 下降到物体顶面下方多少米。
    # 用户确认: 固定深度 2cm 是对的——指尖要**低于**物体顶面约 2cm, 进入物体侧面
    # 区域, 夹爪闭合时接触物体侧面; 若指尖停在顶面高度则夹爪在顶面上方闭合 = 夹空气。
    GRASP_DEPTH_M = 0.02         # 顶面下固定深度(m); 且不低于桌面+1cm(下面有钳制)

    def _look_pose(self, c, params, quat):
        """观察位姿: 让**相机光心**位于物体正上方、光轴竖直向下 —— 不是把 TCP 移到正上方。

        腕部相机偏置安装(gTc 有平移+旋转), 若只把 TCP 移到物体正上方, 相机仍是斜着看,
        再观察的精度就打折。正确做法: 给相机定目标位姿 bTc_target(光心在物体正上方 h 处,
        朝向与抓取姿态一致), 反推 bTg_target = bTc_target @ inv(gTc)。
        推导: bTg.pos = p_cam − R_g @ t_gc (t_gc = gTc 的平移, R_g = 抓取姿态旋转)。
        """
        if self.result is None or "gTc" not in self.result:
            # 眼在手外模式: 相机不随臂动, 无所谓"观察位姿", 退回旧行为(TCP 到正上方)
            return [c[0], c[1], round(params["top_z"] + self.LOOK_HEIGHT, 4)], quat
        gTc = np.asarray(self.result["gTc"], np.float64)
        Rg = quat_pos_to_T([0, 0, 0], quat)[:3, :3]       # 抓取姿态(工具 z 向下)
        p_cam = np.array([c[0], c[1], params["top_z"] + self.LOOK_HEIGHT])
        p_tcp = p_cam - Rg @ gTc[:3, 3]
        return p_tcp.tolist(), quat

    def _reobserve(self, c_est, quat):
        """观察位姿下的二次观测: 把上次估计的物体中心投到当前画面做分割,
        返回 (新中心, 是否更新, 说明)。分割失败/深度无效时返回 (旧中心, False, ...)。
        """
        # 当前位姿下, 上次估计的物体中心在画面里的像素位置
        st, err = bridge_call(self.bridge, "GET", "/state", timeout=6.0)
        if err or "pos" not in (st or {}):
            return c_est, False, f"读状态失败({err}), 用初次估计"
        bTc, st2, err = self.cam_to_base_T(st)     # 已含 settled 检查
        if err:
            return c_est, False, err
        # 基座系点 -> 当前相机系 -> 像素
        Xc = solver.T_inv(bTc) @ np.append(np.asarray(c_est, float), 1.0)
        if Xc[2] <= 0.05:
            return c_est, False, "物体不在相机前方, 用初次估计"
        K = np.asarray(self.result["intrinsics"]["K"], np.float64)
        dist = self._dist()
        uv = grasp_geom.project_base_to_pixels([c_est], bTc, K, dist)[0]
        u, v = float(uv[0]), float(uv[1])
        W, H = self.camera.width, self.camera.height
        if not (0 <= u < W and 0 <= v < H):
            return c_est, False, "物体不在画面内, 用初次估计"
        out, err = self.segment(u, v)
        if err:
            return c_est, False, f"再观察失败({err}), 用初次估计"
        new_c = out["params"]["center"]
        diff = float(np.linalg.norm(np.asarray(new_c) - np.asarray(c_est))) * 1000.0
        if diff > self.REOBSERVE_UPDATE_MM:
            return new_c, True, f"再观察修正 {diff:.0f} mm → 更新目标"
        return c_est, False, f"再观察与初次估计差 {diff:.0f} mm(≤{self.REOBSERVE_UPDATE_MM:.0f}), 沿用初次"

    def _grasp_abort_check(self, stage):
        """抓取取消检查点。返回 True 表示已请求取消, 调用方应立即 return。

        取消只置 Event, 不杀线程: 让流程在安全的位置退出(不在运动中途抛异常),
        已经夹住物体时由调用方负责松开。
        """
        if self.grasp_cancel.is_set():
            self._log(f"[取消] 在「{stage}」处停止抓取")
            return True
        return False

    def _run_grasp(self, params, dry):
        HOVER = 0.10                 # 悬停高度(物体顶面上方)
        quat = grasp_geom.topdown_quat(params["yaw"])     # 闭合轴对齐物体短边
        c = params["center"]
        hover = [c[0], c[1], round(params["top_z"] + HOVER, 4)]
        # 抓取深度: 顶面下固定 GRASP_DEPTH_M(默认 2cm), 不低于桌面+1cm。
        # 不再用"40%物体高"——固定深度更可控, 且不会随物体高度失控。
        grasp_z = params["top_z"] - self.GRASP_DEPTH_M
        if params.get("table_z") is not None:
            grasp_z = max(grasp_z, params["table_z"] + 0.010)
        grasp = [c[0], c[1], grasp_z]
        width_mm = params["grasp_width"] * 1000.0

        if dry:
            look = [c[0], c[1], round(params["top_z"] + self.LOOK_HEIGHT, 4)]
            self._log(f"[演练] 目标: 中心{[round(x, 3) for x in c]} "
                      f"尺寸 {params['size_major']*1000:.0f}×{params['size_minor']*1000:.0f}mm "
                      f"高 {params['height']*1000:.0f}mm")
            self._log(f"[演练] 序列: 观察位姿 {look} → 再观察修正 → 悬停 {hover} → "
                      f"张爪 {params['open_width']*1000:.0f}mm → 下降 {grasp}(速度10%, 容差5mm) → "
                      f"闭合 {width_mm:.0f}mm/40N → 抬升 {hover}")
            self._log(f"[演练] 姿态四元数(顶向下+主轴对齐): "
                      f"{[round(x, 3) for x in quat]}")
            return

        self._log("开始抓取(确认夹爪已张开、标定板已取下)")
        if self._grasp_abort_check("开始前"):
            return
        st, err = bridge_call(self.bridge, "GET", "/state", timeout=6.0)
        if err or "quat" not in (st or {}):
            self._log(f"读机器人状态失败({err or '无姿态'})" + self._hint(err))
            return

        # 0) 腕关节回中: 顶向下的大角度旋转会把 j7 缠绕到限位(±2.90), 之后
        #    一切笛卡尔目标都无逆解。j7 离限位近时先把它转回 0 再开始。
        qj = st.get("q") or []
        if len(qj) == 7 and abs(qj[6]) > 2.5:
            tgt = list(qj)
            tgt[6] = 0.0
            self._log(f"腕关节 j7={qj[6]:.2f} 接近限位, 先回中…")
            r, err = bridge_call(self.bridge, "POST", "/move/joints",
                                 {"q": tgt, "vel": 0.1}, timeout=120.0)
            if err or not (r or {}).get("ok"):
                self._log(f"腕关节回中失败({err or (r or {}).get('msg')})"
                          + self._hint(err or (r or {}).get("msg")))
                return
            st, err = bridge_call(self.bridge, "GET", "/state", timeout=6.0)
            if err or "quat" not in (st or {}):
                self._log("回中后读状态失败" + self._hint(err))
                return

        # 阶梯接近观察位姿: 位置+姿态同时插值(每段 <=0.2m / <=70°)。
        p0 = np.asarray(st["pos"], float)
        q0 = np.asarray(st["quat"], float)
        look_pos, look_quat = self._look_pose(c, params, quat)   # 相机正对物体
        p1 = np.asarray(look_pos, float)
        dist = float(np.linalg.norm(p1 - p0))
        ang = grasp_geom.quat_angle_deg(q0, quat)
        n = max(math.ceil(dist / 0.20), math.ceil(ang / 70.0), 1)
        if n > 1:
            self._log(f"路径插值 {n} 段(距离 {dist:.2f} m, 姿态差 {ang:.0f}°)")
        for i in range(1, n):
            if self._grasp_abort_check(f"插值段 {i}/{n - 1} 前"):
                return
            t = i / n
            pos = (p0 + t * (p1 - p0)).tolist()
            q = grasp_geom.slerp(q0, quat, t)
            ok, msg = self._bridge_move(pos, q, 0.1, tol="transit")
            if not ok:
                self._log(f"插值段 {i}/{n - 1} 失败({msg}), 中止(未接近物体)"
                          + self._hint(msg))
                return

        ok, msg = self._bridge_move(look_pos, look_quat, 0.1, tol="transit")
        if not ok:
            self._log(f"观察位姿失败({msg}), 中止" + self._hint(msg))
            return
        self._log("观察位姿到位, 等静止后二次观测…")
        time.sleep(0.6)

        # 再观察: 正上方看物体, 修正目标位置(消除初次估计的误差)
        c2, updated, note = self._reobserve(c, quat)
        self._log(note)
        if updated:
            hover = [c2[0], c2[1], round(params["top_z"] + HOVER, 4)]
            grasp = [c2[0], c2[1], grasp_z]     # 用同一个固定深度, 不用旧估计的 grasp_z
            self._log(f"目标已修正: 中心 {[round(x, 3) for x in c2]}")

        ok, msg = self._bridge_move(hover, quat, 0.1, tol="transit")
        if not ok:
            self._log(f"悬停失败({msg}), 中止" + self._hint(msg))
            return
        if self._grasp_abort_check("悬停后"):
            return

        # 张开夹爪(必须在悬停之后、下降之前!): 上一轮闭合后若不张开, 手指会
        # 直接怼在物体顶上 —— 2026-11-27 的卡死事故最可能就是这个原因。
        # 张到**最大开口**(Franka Hand 80mm), 不用"物体宽+2cm": 预开不够时
        # 指尖会蹭到物体顶面, 姿态/标定有偏差时甚至直接压上去(2026-12-01)。
        GRIPPER_MAX_WIDTH = 0.080
        open_mm = GRIPPER_MAX_WIDTH * 1000.0
        self._log(f"悬停到位, 张开夹爪到最大 {open_mm:.0f}mm…")
        r, err = bridge_call(self.bridge, "POST", "/gripper",
                             {"cmd": "open", "width": GRIPPER_MAX_WIDTH},
                             timeout=30.0)
        if err or not (r or {}).get("ok"):
            self._log(f"张开夹爪失败({err or (r or {}).get('msg')}), 中止"
                      + self._hint(err or (r or {}).get("msg")))
            return
        time.sleep(0.8)                       # 等手指完全停稳

        gripped = False
        for tag, pos, vel in (("下降", grasp, 0.1),
                              ("抬升", hover, 0.1)):
            if self._grasp_abort_check(f"{tag}前"):
                if gripped:
                    self._release_gripper("已松开夹爪(取消)")
                return
            # 下降/抬升用**笛卡尔直线**(桥的 /move/line): 保证竖直, 不会先抬腕再下降
            ok, msg = self._bridge_line(pos, quat, vel)
            if not ok:
                self._log(f"{tag}失败({msg}), 中止" + self._hint(msg))
                if gripped:
                    self._release_gripper("已松开夹爪(避免夹着物体卡在低位)")
                return
            if tag == "下降":
                self._log(f"到位, 闭合夹爪(目标 {width_mm:.0f}mm / 40N)…")
                r, err = bridge_call(self.bridge, "POST", "/gripper",
                                     {"cmd": "grasp", "width": params["grasp_width"],
                                      "force": 40.0}, timeout=30.0)
                if err or not (r or {}).get("ok"):
                    self._log(f"夹爪闭合失败({err or (r or {}).get('msg')}), 中止"
                              + self._hint(err or (r or {}).get("msg")))
                    return
                gripped = True
        self._log("抓取完成 ✔ (物体在夹爪中, 注意退出的运动安全)")
        # 抓取完成后自动回 Home: 不停在物体上方/桌面附近, 为下一次操作让出空间
        self._log("自动回 Home…")
        r, err = bridge_call(self.bridge, "POST", "/move/joints",
                             {"q": HOME_Q, "vel": 0.15}, timeout=120.0)
        if err or not (r or {}).get("ok"):
            self._log(f"回 Home 失败({err or (r or {}).get('msg')}), 请手动点「回 Home」")
        else:
            self._log("已回 Home ✔")

    @staticmethod
    def _hint(msg):
        """给失败日志附上排障指引。-6/超时 几乎总是机器人状态问题而非规划问题。"""
        m = str(msg or "")
        if "-6" in m or "超时" in m:
            return "  ← 多为机器人处于用户停止/反射后状态或桥失联: 先重启桥, 不行再重启栈"
        if "33102" in m or "规划失败" in m:
            return "  ← 目标无逆解: 换个点击位置, 或把物体挪到臂展中段"
        return ""

    def _release_gripper(self, reason):
        self._log(reason)
        bridge_call(self.bridge, "POST", "/gripper",
                    {"cmd": "open", "width": 0.08}, timeout=30.0)

    # ---- 系统自检 ----
    @staticmethod
    def _stack_procs():
        """容器内 franka 栈关键进程计数(只读)。失败返回 None。"""
        try:
            out = subprocess.run(
                ["docker", "exec", CONTAINER, "bash", "-lc",
                 "ps -eo cmd | grep -E '[r]os2_control_node|moveit_ros_move_group/[m]ove_group"
                 "|[r]viz2' | awk '{print $1}'"],
                capture_output=True, text=True, timeout=10).stdout
            # 按行计数: 路径 moveit_ros_move_group/move_group 里子串出现两次,
            # 用子串计数会把单栈误报成双栈
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            return {"control": sum(1 for ln in lines if ln.endswith("/ros2_control_node")),
                    "move_group": sum(1 for ln in lines if ln.endswith("/move_group")),
                    "rviz": sum(1 for ln in lines if ln.endswith("/rviz2"))}
        except Exception:                            # noqa: BLE001
            return None

    def health(self):
        """只读自检: 从相机到机械臂逐层检查, 每项给出 ok/问题 + 可执行提示。
        **不动机器人**(写路径是否活着只有"微动自检"能验证, 需你手动触发)。"""
        checks, hints = [], []

        def add(name, ok, detail, hint=None, critical=True):
            checks.append({"name": name, "ok": bool(ok), "detail": detail,
                           "critical": critical})
            if not ok and hint:
                hints.append(f"{name}: {hint}")

        # 1) franka 栈进程
        procs = self._stack_procs()
        if procs is None:
            add("机器人栈", False, "无法查询容器(栈没启动?)",
                "启动栈: ros2 launch franka_fr3_moveit_config moveit.launch.py "
                "robot_ip:=172.16.0.2 load_gripper:=true")
        else:
            dup = procs["control"] > 1 or procs["move_group"] > 1
            add("机器人栈", procs["control"] == 1 and procs["move_group"] == 1,
                f"ros2_control×{procs['control']} move_group×{procs['move_group']}"
                + ("  ← 双栈!" if dup else ""),
                ("同时跑了多个栈(控制器会卡死): 全部杀掉只留一个" if dup
                 else "栈不完整, 重启栈"))
            if procs["rviz"]:
                add("RViz", False, "在运行", "占 ~70% CPU, 用网页时在容器里关掉它",
                    critical=False)

        # 2) 桥 / FK / 机器人模式 / j7
        t0 = time.time()
        st, err = bridge_call(self.bridge, "GET", "/state", timeout=8.0)
        fk_ms = (time.time() - t0) * 1000.0
        if err:
            add("机器人桥", False, f"无响应({err})",
                "重启桥: 容器内 python3 /ros2_ws/src/camera/handeye/robot_bridge.py")
        else:
            if st.get("q") is None:
                add("机器人桥", False, "收不到 /joint_states 里的机械臂关节",
                    "joint_state_source 启动参数指向的话题没数据? 去掉该参数重启栈, "
                    "或检查 franka_robot_state_broadcaster 是否 active")
            elif "pos" not in st:
                add("机器人桥", False, f"FK 失败: {st.get('fk_error')}",
                    "桥的 DDS 缓存脏(FK 等不到 move_group): kill -9 旧桥后重新拉起")
            else:
                add("机器人桥", True, f"FK {fk_ms:.0f} ms")
            mode = st.get("robot_mode_name")
            add("机器人模式", mode in ("MOVE", "IDLE"), str(mode),
                {"USER_STOPPED": "用户停止未解除: 把底座圆按钮完全弹起 + Desk 解锁",
                 "REFLEX": "反射错误: 错误恢复后重启栈",
                 None: "桥收不到机器人状态(栈不完整?)"}.get(mode, "需错误恢复/重启栈"))
            # 写路径只读判据: 不用动机械臂就能发现"指令空转"。控制器跟踪误差大
            # 且关节不动 = 硬件不执行命令; 此时控制器仍报 active, 只查模式查不出来。
            # 误差取控制器 state 的 reference−measured(effort 接口下 franka 的
            # q_d 冻结在启动姿态, 不可用 —— 2026-12-01 修复)
            wp = st.get("write_path") or {}
            if wp.get("available"):
                zombie = wp.get("zombie")
                add("写路径", not zombie,
                    f"跟踪误差 {wp.get('dm_max_rad'):.4f} rad · 关节漂移 "
                    f"{wp.get('measured_drift_rad'):.5f} rad"
                    + (" ← 指令空转" if zombie else ""),
                    "硬件不执行命令(写路径僵尸): 点下方「一键恢复」重启栈和桥, "
                    "别用 RViz 反复试(轨迹会堆积)")
            elif st.get("q"):
                add("写路径", False, "桥没给跟踪误差指标(桥是旧版本)",
                    "重启桥: 容器内 python3 /ros2_ws/src/camera/handeye/robot_bridge.py",
                    critical=False)
            q = st.get("q") or []
            if len(q) == 7:
                add("腕关节 j7", abs(q[6]) < 2.75, f"{q[6]:.2f} rad (限位 ±2.90)",
                    "接近限位, 抓取开始时会自动回中", critical=False)

        # 3) 相机 / SAM
        with self.camera.lock:
            cam_ok = self.camera.color_raw is not None
            cam_err = self.camera.error
            cam_info = dict(getattr(self.camera, "info", {}) or {})
        add("相机", cam_ok, cam_err or "出图中 "
            + " ".join(x for x in (cam_info.get("name"), cam_info.get("serial")) if x))
        add("SAM", self.segmenter.info().get("worker_alive"), "worker 未就绪",
            "首次点击分割时会自动加载(~20s); 若卡住会超时自动重启", critical=False)

        # 4) 负载
        load1 = os.getloadavg()[0]
        add("主机负载", load1 < LOAD_WARN, f"{load1:.1f}",
            f">{LOAD_WARN:.0f}: 实时控制环可能被 CPU 饿死(触发反射后指令发不下去) — "
            "关 RViz/Firefox/多余浏览器标签", critical=False)

        # 5) 标定质量(口径统一走 solver.headline_mm: 眼在手外看板下30cm, 眼在手上
        #    看全部测试点的最大漂移)
        if self.result is None:
            add("标定", False, "未标定", "先完成手眼标定")
        else:
            u = self.result.get("uncertainty") or {}
            sp = solver.headline_mm(self.result)
            label = "板下30cm" if not self.eih else "点位最大"
            add("标定", u.get("quality") in ("good", "fair"),
                f"质量 {u.get('quality')}, {label} ±{sp:.2f} mm" if sp is not None
                else f"质量 {u.get('quality')}",
                ("不确定度偏大: 看采集日志丢了多少位姿; 板要固定牢、放平, 相机离板 "
                 "0.30~0.45 m、板中心对正画面中心后重采" if self.eih else
                 "不确定度偏大: 相机挪近到 ~0.45m + 刚性板 + 新位姿集重标"))
            for w in self.result.get("warnings") or []:
                hints.append(f"标定: {w}")

        critical_ok = all(c["ok"] for c in checks if c["critical"])
        return {"ok": critical_ok, "checks": checks, "hints": hints,
                "ts": time.strftime("%H:%M:%S")}

    def motion_test(self):
        """微动自检(会动机械臂 2cm!): 验证写路径。返回 (ok, msg)。"""
        st, err = bridge_call(self.bridge, "GET", "/state", timeout=6.0)
        if err or "q" not in (st or {}):
            return False, f"读状态失败: {err}"
        q1 = np.asarray(st["q"], float)
        if st.get("robot_mode_name") not in ("MOVE", "IDLE"):
            return False, f"机器人模式 {st.get('robot_mode_name')}, 拒绝运动"
        ok, msg = self._bridge_move(list(st["pos"])[:2] + [st["pos"][2] + 0.02],
                                    st["quat"], 0.1, tol="transit", timeout=45.0)
        if not ok:
            return False, f"运动指令失败({msg}) —— {self._hint(msg).strip(' ←')}"
        time.sleep(0.5)
        st2, err = bridge_call(self.bridge, "GET", "/state", timeout=6.0)
        q2 = np.asarray((st2 or {}).get("q") or q1, float)
        moved = float(np.abs(q2 - q1).max())
        if moved < 1e-3:
            return False, ("指令返回成功但关节没动 = 写路径僵尸(硬件不执行命令): "
                           "请点本页「一键恢复」(重启栈+桥), 恢复后再点一次微动自检")
        return True, f"机械臂可控(关节变化 {math.degrees(moved):.1f}°)"


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    app: App = None

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n)) if n else {}

    def _file(self, path, ctype):
        with open(path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        app = self.app
        cam = app.camera
        if self.path in ("/", "/index.html"):
            self._file(os.path.join(HERE, "app_page.html"), "text/html; charset=utf-8")
        elif self.path == "/stream/color":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last = -1
            while True:
                data, fid = cam.jpeg()
                if data and fid != last:
                    try:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                                         + data + b"\r\n")
                        last = fid
                    except Exception:                # noqa: BLE001
                        return
                time.sleep(0.08)
        elif self.path == "/api/status":
            with cam.lock:
                info = dict(cam.info)
                det = dict(cam.detect)
                err = cam.error
                factory_K = cam.factory_K
                stats = dict(cam.stats)
            st, berr = bridge_call(app.bridge, "GET", "/status", timeout=4.0)
            self._json({
                "camera": {"ok": info != {}, "error": err, "info": info,
                           "resolution": info.get("resolution"),
                           "stream_scale": 2.0,   # 点击坐标: 流像素 x 此值 = 全分辨率像素
                           "stats": stats,
                           "factory_K": None if factory_K is None
                           else np.asarray(factory_K).tolist()},
                "detection": {"n": det.get("n", 0),
                              "total": getattr(cam, "n_corners", 24),
                              "min": getattr(cam, "n_min", MIN_CORNERS),
                              "board_dist_m": det.get("board_dist_m"),
                              "center_uv": det.get("center_uv"),
                              "age": round(time.time() - det.get("ts", 0.0), 2)},
                "bridge": {"ok": bool(st and st.get("ok")), "status": st, "error": berr,
                           "busy": (st or {}).get("busy")},
                "mount": app.mount,
                "mount_label": MOUNT_LABEL[app.mount],
                "capture_scope": calib_poses.design_scope(app.design),
                "result_path": (os.path.relpath(app.result_path, HERE)
                                if app.result_path.startswith(HERE) else app.result_path),
                "reference": app.ref,
                "samples": len(app.samples),
                "capturing": bool(app.capture and app.capture.is_alive()),
                "recovering": app.recovering(),
                "recover_state": app.recover_state,
                "grasp_running": bool(app.grasp_thread and app.grasp_thread.is_alive()),
                "grasp_pending": app.grasp_pending is not None,
                "sam": app.segmenter.info(),
                "calibrated": app.result is not None,
            })
        elif self.path == "/api/capture_log":
            self._json({"log": app.capture_log})
        elif self.path == "/api/health":
            try:
                self._json(app.health())
            except Exception as e:                  # noqa: BLE001
                self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)
        elif self.path == "/api/result":
            if app.result:
                self._json({"ok": True, "summary": self._summary(app.result),
                            "result": app.result})
            else:
                self._json({"ok": False, "error": "尚未标定"})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        app = self.app
        print(f"[api] POST {self.path}", flush=True)
        try:
            self._do_post()
        except Exception as e:                      # noqa: BLE001
            try:
                self._json({"ok": False, "msg": f"{type(e).__name__}: {e}"}, 500)
            except Exception:                        # noqa: BLE001
                pass

    def _do_post(self):
        app = self.app
        if self.path == "/api/reference":
            ok, msg, check = app.record_reference()
            if not ok:
                self._json({"ok": False, "msg": msg, "check": check}, 400)
                return
            self._json({"ok": True, "ref": app.ref, "check": check})
        elif self.path == "/api/home":
            # 回 Home: 固定关节目标, 与当前位置无关(比"回基准位姿"更适合作为收尾)。
            r, err = bridge_call(app.bridge, "POST", "/move/joints",
                                 {"q": HOME_Q, "vel": 0.15}, timeout=120.0)
            self._json({"ok": bool(r and r.get("ok")), "msg": err or (r or {}).get("msg")})
        elif self.path == "/api/goto_reference":
            if app.ref is None:
                self._json({"ok": False, "msg": "尚未记录基准位姿"}, 400)
                return
            # 回基准位姿也走插值: 直接发大距离目标会超桥的 0.25m 单步限幅被拒。
            # 每段 <=0.15m / <=45°, 与抓取接近同一套思路。
            st, err = bridge_call(app.bridge, "GET", "/state", timeout=6.0)
            if err or "pos" not in (st or {}):
                self._json({"ok": False, "msg": err or "读状态失败"}, 400)
                return
            p0 = np.asarray(st["pos"], float)
            q0 = np.asarray(st["quat"], float)
            p1 = np.asarray(app.ref["pos"], float)
            q1 = np.asarray(app.ref["quat"], float)
            dist = float(np.linalg.norm(p1 - p0))
            ang = grasp_geom.quat_angle_deg(q0, q1)
            n = max(math.ceil(dist / 0.15), math.ceil(ang / 45.0), 1)
            for i in range(1, n + 1):
                t = i / n
                pos = (p0 + t * (p1 - p0)).tolist()
                q = grasp_geom.slerp(q0, q1, t)
                r, err = bridge_call(app.bridge, "POST", "/move/cartesian",
                                     {"pos": pos, "quat": q, "vel": 0.15,
                                      "box": 0.010, "tol_rot": 0.10}, timeout=100.0)
                if err or not (r or {}).get("ok"):
                    self._json({"ok": False, "msg": f"第 {i}/{n} 段失败: {err or (r or {}).get('msg')}"})
                    return
            self._json({"ok": True, "msg": f"已回基准位姿({n} 段插值)"})
        elif self.path == "/api/segment":
            b = self._body()
            if "u" not in b or "v" not in b:
                self._json({"ok": False, "msg": "缺少 u/v"}, 400)
                return
            out, err = app.segment(float(b["u"]), float(b["v"]))
            if err:
                self._json({"ok": False, "msg": err}, 400)
            else:
                self._json({"ok": True, **out})
        elif self.path == "/api/grasp/cancel":
            app.grasp_pending = None
            app.grasp_cancel.set()          # 让正在跑的抓取线程在下一个检查点退出
            # 同时通知桥中止正在执行的轨迹: 线程卡在一个长运动里时, 光置标志
            # 要等那段跑完才生效(2026-12-01 踩到)
            r, err = bridge_call(app.bridge, "POST", "/move/cancel", {}, timeout=5.0)
            app._log("[取消] 已请求取消抓取" +
                     ("" if not err else f" (桥通知失败: {err})"))
            self._json({"ok": True})
        elif self.path == "/api/health/motion_test":
            if app.grasp_thread and app.grasp_thread.is_alive():
                self._json({"ok": False, "msg": "抓取进行中, 拒绝微动自检"}, 409)
            elif app.capture and app.capture.is_alive():
                self._json({"ok": False, "msg": "采集进行中, 拒绝微动自检"}, 409)
            else:
                ok, msg = app.motion_test()
                # 注意: _log 在 App 上, 不在 Handler 上。原来写 self._log 会抛
                # AttributeError -> do_POST 兜成 HTTP 500 -> 页面"点了没反应",
                # 而运动其实已经发出去了(2026-11-28 真机踩到)。
                app._log(f"[微动自检] {'✔ ' if ok else '✘ '}{msg}")
                self._json({"ok": ok, "msg": msg})
        elif self.path == "/api/grasp":
            b = self._body()
            ok, msg = app.start_grasp(bool(b.get("dry")))
            self._json({"ok": ok, "msg": msg})
        elif self.path == "/api/recover":
            ok, msg = app.start_recovery()
            self._json({"ok": ok, "msg": msg}, 200 if ok else 409)
        elif self.path == "/api/capture/start":
            ok, msg = app.start_capture()
            self._json({"ok": ok, "msg": msg})
        elif self.path == "/api/capture/stop":
            ok, msg = app.stop_capture()
            self._json({"ok": ok, "msg": msg})
        elif self.path == "/api/solve":
            result, err = app.do_solve()
            if err:
                self._json({"ok": False, "msg": err}, 400)
                return
            self._json({"ok": True, "summary": self._summary(result)})
        elif self.path == "/api/verify":
            b = self._body()
            out, err = app.verify_point(float(b["u"]), float(b["v"]))
            if err:
                self._json({"ok": False, "msg": err}, 400)
            else:
                self._json({"ok": True, **out})
        elif self.path == "/api/jog":
            b = self._body()
            r, err = bridge_call(app.bridge, "POST", "/jog", b, timeout=100.0)
            self._json({"ok": bool(r and r.get("ok")), "msg": err or (r or {}).get("msg")})
        elif self.path == "/api/gripper":
            b = self._body()
            if b.get("cmd") not in ("open", "grasp", "homing"):
                self._json({"ok": False, "msg": "cmd 必须是 open|grasp|homing"}, 400)
                return
            r, err = bridge_call(app.bridge, "POST", "/gripper", b, timeout=30.0)
            self._json({"ok": bool(r and r.get("ok")), "msg": err or (r or {}).get("msg")})
        elif self.path == "/api/snapshot":
            c, d, _ = app.camera.get_frame()
            if c is None:
                self._json({"ok": False}, 400)
                return
            os.makedirs(app.data_dir, exist_ok=True)
            p = os.path.join(app.data_dir, f"snap_{time.strftime('%Y%m%d_%H%M%S')}.png")
            cv2.imwrite(p, app.camera.draw_overlay(c.copy()))
            self._json({"ok": True, "path": p})
        else:
            self._json({"error": "not found"}, 404)

    @staticmethod
    def _summary(r):
        """求解结果摘要(给页面)。相机位姿矩阵的键名随安装方式: 眼在手外 bTc /
        gTt, 眼在手上 gTc / bTt; 页面只认通用的 cam_T / cam_T_name。"""
        cam_T = np.asarray(solver.cam_T(r), np.float64)
        ang, axis = T_to_euler_deg(cam_T)
        eih = r.get("mount") == "eye_in_hand"
        out = {
            "mount": r.get("mount", "eye_to_hand"),
            "cam_T_name": "gTc" if eih else "bTc",
            "cam_T": cam_T.tolist(),
            "cam_T_pos_m": [round(x, 4) for x in cam_T[:3, 3]],
            "cam_T_rot": {"angle_deg": round(ang, 2), "axis": axis},
            "intrinsics": r["intrinsics"],
            "residuals_mm": {k: r["residuals_mm"][k] for k in
                             ("mean", "median", "max", "dropped_indices")},
            # 诚实指标: 换一批样本时工作区里的点会差多少(残差只反映板区自洽)
            "uncertainty": r.get("uncertainty") or {},
            "uncertainty_headline_mm": solver.headline_mm(r),
            "warnings": r.get("warnings") or [],
            "samples_used": r["samples_used"], "samples_total": r["samples_total"],
            "tcp_link": r.get("tcp_link"),       # 眼在手上: gTc 相对的 TCP 连杆
            "camera": r.get("camera") or None,   # 这份结果属于哪台相机
        }
        if not eih:                       # 旧键保留, 眼在手外的下游不受影响
            out["bTc"] = out["cam_T"]
            out["bTc_pos_m"] = out["cam_T_pos_m"]
            out["bTc_rot"] = out["cam_T_rot"]
        if eih:
            out["bTt"] = r["bTt"]
            out["board_center_base"] = [round(x, 4) for x in
                                        (r.get("uncertainty") or {}).get("board_center_base", [])]
        return out

    def log_message(self, fmt, *args):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--bridge", default="http://127.0.0.1:8091")
    ap.add_argument("--mount", choices=sorted(calib_poses.MOUNTS), default="eye_to_hand",
                    help="相机安装方式: eye_to_hand = 相机在臂外、板夹在夹爪上(默认); "
                         "eye_in_hand = 腕部相机、板平放固定在桌面")
    ap.add_argument("--serial", default=None,
                    help="相机序列号(接了多台相机时必须指定; --list-cameras 可查)")
    ap.add_argument("--list-cameras", action="store_true",
                    help="列出在线相机及其支持的流模式后退出")
    ap.add_argument("--width", type=int, default=None,
                    help="彩色流宽(不填则按设备自动选最高分辨率, 如 D435I 1920x1080)")
    ap.add_argument("--height", type=int, default=None, help="彩色流高")
    ap.add_argument("--depth-width", type=int, default=None,
                    help="深度流宽(不填则优先 848x480)")
    ap.add_argument("--depth-height", type=int, default=None, help="深度流高")
    ap.add_argument("--no-sam", action="store_true",
                    help="不预热 SAM(无相机/无 GPU 环境下只跑自检与已有结果)")
    ap.add_argument("--fps", type=int, default=15,
                    help="相机帧率(默认 15: 1080p 下 30fps 会让 SDK 采集/对齐吃掉 1.3 核)")
    ap.add_argument("--board", default=None, metavar="SPEC.json",
                    help="标定板规格 json, 默认 board/board_spec.json "
                         "(换铺满 A4 板时用 make_board.py --as-default 写入默认)")
    args = ap.parse_args()

    cams = query_cameras()
    if args.list_cameras:
        print_cameras(cams)
        return
    serial, w, h, dw, dh, fps = resolve_streams(args, cams)

    spec_path = args.board or os.path.join(HERE, "board", "board_spec.json")
    spec = None
    if os.path.exists(spec_path):
        with open(spec_path) as f:
            spec = json.load(f)
    board = solver.load_board(spec)
    print(f"标定板: {spec or solver.DEFAULT_BOARD_SPEC} "
          f"(角点 {len(board.getChessboardCorners())})")

    cam = Camera(w, h, dw, dh, fps, board, serial=serial, board_spec=spec)
    cam.start()
    app = App(cam, args.bridge, no_sam=args.no_sam, mount=args.mount)
    Handler.app = app

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"手眼标定 Desk [{MOUNT_LABEL[args.mount]}]: http://127.0.0.1:{args.port}  "
          f"(bridge: {args.bridge})")
    print(f"结果文件 {os.path.relpath(app.result_path, HERE)}  采样目录 "
          f"{os.path.relpath(app.data_dir, HERE)}/  采集范围 {calib_poses.design_scope(app.design)['text']}")
    print("浏览器打开后按页面步骤操作; 真机运动需你在场并手边有急停。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        server.shutdown()


if __name__ == "__main__":
    main()
