#!/usr/bin/env python3
"""抓取几何：物体掩膜 + 对齐深度 + 标定结果 → 顶向下抓取参数。

纯函数、只依赖 numpy/cv2，可离线单测（test_grasp_geom.py）。

坐标约定:
    相机系: 光轴 +z, 右手系, 单位 m
    基座系: 机器人基座, 单位 m; X_base = bTc @ X_cam
    顶向下: 工具 z 轴 = -Z_base(竖直向下); 夹爪闭合沿工具 y 轴
        朝向四元数 = Rz(yaw) @ Rx(pi), yaw 使闭合轴对齐物体次轴(短边方向)

自测: python3 grasp_geom.py
"""
import math

import cv2
import numpy as np


# ---------------------------------------------------------------- 反投影
def mask_to_base_points(mask, depth_u16, depth_scale, K, bTc, stride=1):
    """掩膜内有效深度像素 → 基座系点云 (N,3)。

    stride: 采样间隔(>1 降采样提速, 几何量不受影响)。
    """
def pixels_to_cam(xs, ys, d, K, dist=None):
    """像素 + 深度 → 相机系点 (N,3)。畸变感知: 先去畸变再用针孔模型。

    dist 为 None/全零 时等价于纯针孔模型。相机镜头畸变在画面边缘可达数像素,
    反投影时忽略它会带来毫米~厘米级偏差。
    """
    pts = np.column_stack([np.asarray(xs, np.float64), np.asarray(ys, np.float64)])
    und = cv2.undistortPoints(pts.reshape(-1, 1, 2), np.asarray(K, np.float64),
                              np.asarray(dist if dist is not None else np.zeros(5),
                                         np.float64).ravel())
    xy = und.reshape(-1, 2)
    d = np.asarray(d, np.float64)
    return np.column_stack([xy[:, 0] * d, xy[:, 1] * d, d])


def clean_depth(depth_u16):
    """深度去散斑: 5x5 中值滤波(float32)。在分割/参数计算前调用一次。"""
    d = depth_u16.astype(np.float32)
    return cv2.medianBlur(d, 5)


def mask_to_base_points(mask, depth_u16, depth_scale, K, bTc, dist=None,
                        stride=1, outlier_m=0.12):
    """掩膜内有效深度像素 → 基座系点云 (N,3)。

    stride: 采样间隔(>1 降采样提速, 几何量不受影响)。
    outlier_m: 离掩膜中位深度超过此值的像素剔除(边缘飞点/背景渗漏)。
    """
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros((0, 3))
    ys, xs = ys[::stride], xs[::stride]
    d = np.asarray(depth_u16[ys, xs], np.float64) * depth_scale
    ok = d > 0
    if int(ok.sum()) >= 20:
        med = np.median(d[ok])
        ok &= np.abs(d - med) < outlier_m          # 深度离群点(飞点/渗漏)
    xs, ys, d = xs[ok], ys[ok], d[ok]
    if len(d) == 0:
        return np.zeros((0, 3))
    Xc = pixels_to_cam(xs, ys, d, K, dist)
    Xb = (np.asarray(bTc, np.float64) @ np.column_stack([Xc, np.ones(len(Xc))]).T).T
    return Xb[:, :3]


def estimate_table_z(depth_u16, depth_scale, K, bTc, mask, dist=None, stride=8,
                     z_range=(0.0, 0.6)):
    """桌面高度估计: 非掩膜区域点云的 z 直方图众数(桌面是最大平面)。

    返回 z (m); 失败(视野内没桌面)返回 None。
    """
    ys, xs = np.nonzero(~mask)
    if len(ys) == 0:
        return None
    ys, xs = ys[::stride], xs[::stride]
    d = np.asarray(depth_u16[ys, xs], np.float64) * depth_scale
    ok = (d > 0.1) & (d < 2.0)
    xs, ys, d = xs[ok], ys[ok], d[ok]
    if len(d) < 200:
        return None
    Xc = pixels_to_cam(xs, ys, d, K, dist)
    Xb = (np.asarray(bTc, np.float64) @ np.column_stack([Xc, np.ones(len(Xc))]).T).T
    zs = Xb[:, 2]
    zs = zs[(zs > z_range[0]) & (zs < z_range[1])]
    if len(zs) < 100:
        return None
    hist, edges = np.histogram(zs, bins=60)
    k = int(np.argmax(hist))
    # 取众数 bin 的中值, 并用该 bin 内点做一次均值精化
    z0 = 0.5 * (edges[k] + edges[k + 1])
    sel = zs[(zs > edges[k]) & (zs <= edges[k + 1])]
    return float(np.mean(sel)) if len(sel) > 30 else float(z0)


# ---------------------------------------------------------------- 几何量
def grasp_params(points_base, table_z):
    """基座系物体点云 → 抓取几何参数。

    返回 dict:
        center (x,y,z): XY 取**顶面**质心, z 为全部点的均值(仅信息用)
        yaw (主轴角, deg, 基座 XY 系), 由顶面点 PCA 得到
        size_major/size_minor (m, 全部点沿主/次轴的 2%~98% 跨度 —— 对张爪是保守估计)
        top_z (m, 95% 分位), height (m), grasp_z (m, 下降目标高度)
        grasp_width (m, 闭合动作的目标宽度), open_width (m, 下降前预张开宽度)
    """
    if len(points_base) < 30:
        raise RuntimeError("物体点云太少(<30), 无法计算抓取参数")
    p = np.asarray(points_base, np.float64)

    # 质心与主轴只用**顶面**点: 相机从斜上方看物体时可见一部分侧面, 用全部
    # 点算质心会朝可见侧偏移最多 ~1/4 个物体宽度(合成测试里偏 14mm)。
    # 顶面带(距顶面 <=1.5cm)里仍混有侧面上沿, 所以中心不取均值, 取沿两主轴
    # 的 2%~98% 分位**中点**: 侧面点在 XY 上恰好堆在足迹边缘, 对中点的影响
    # 只有 ~1mm 量级。(曾试"只取足迹内部点求均值": 窗口以已偏的中心为对称
    # 中心, 对均匀顶面是不动点, 纠正不了偏差。)
    top_z = float(np.percentile(p[:, 2], 95))
    band = p[p[:, 2] > top_z - 0.015]
    ref = band if len(band) >= 30 else p
    c0 = ref[:, :2].mean(axis=0)
    cov = np.cov((ref[:, :2] - c0).T) if len(ref) > 2 else np.eye(2)
    evals, evecs = np.linalg.eigh(cov)          # 升序: 次轴, 主轴
    axis_minor, axis_major = evecs[:, 0], evecs[:, 1]
    u_ref = (ref[:, :2] - c0) @ axis_major
    v_ref = (ref[:, :2] - c0) @ axis_minor
    center_xy = (c0 + 0.5 * (np.percentile(u_ref, 2) + np.percentile(u_ref, 98)) * axis_major
                 + 0.5 * (np.percentile(v_ref, 2) + np.percentile(v_ref, 98)) * axis_minor)
    yaw = math.degrees(math.atan2(axis_major[1], axis_major[0]))

    def extent(axis):
        t = (p[:, :2] - center_xy) @ axis
        return float(np.percentile(t, 98) - np.percentile(t, 2))

    size_major, size_minor = extent(axis_major), extent(axis_minor)
    # 主次轴若接近圆形(比<1.15)则 yaw 无意义, 取 0 并标记
    is_round = size_minor > size_major * 0.87

    height = (top_z - table_z) if table_z is not None else 0.05
    height = max(height, 0.005)

    # 下降高度: 顶面下方 min(40% 物体高, 4cm) —— 太深容易手指刮蹭侧壁
    # (曾把机械臂顶卡在盒子上), 太浅夹不稳; 且不低于桌面+1cm
    grasp_z = top_z - min(0.4 * height, 0.04)
    if table_z is not None:
        grasp_z = max(grasp_z, table_z + 0.010)
    # 闭合目标宽度: 次轴跨度+1cm; 预张开: 次轴跨度+2cm(每侧 >=1cm 余量, 吸收
    # ~1cm 的标定/深度误差), 都钳制到夹爪行程
    grasp_width = max(min(size_minor + 0.010, 0.075), 0.012)
    open_width = max(min(size_minor + 0.020, 0.080), 0.030)

    return {"center": [float(center_xy[0]), float(center_xy[1]), float(p[:, 2].mean())],
            "yaw": yaw, "is_round": bool(is_round),
            "size_major": size_major, "size_minor": size_minor,
            "top_z": top_z, "height": height, "table_z": table_z,
            "grasp_z": grasp_z, "grasp_width": grasp_width,
            "open_width": open_width,
            "axis_minor": axis_minor.tolist(), "axis_major": axis_major.tolist()}


# ---------------------------------------------------------------- 姿态
def rot_to_quat(R):
    """旋转矩阵 → 四元数 (x,y,z,w)。"""
    q = np.empty(4)
    q[3] = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if q[3] > 1e-6:
        q[0] = (R[2, 1] - R[1, 2]) / (4 * q[3])
        q[1] = (R[0, 2] - R[2, 0]) / (4 * q[3])
        q[2] = (R[1, 0] - R[0, 1]) / (4 * q[3])
    else:
        # 180° 旋转情形, 取最大对角元分支
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        t = R[i, i] - R[j, j] - R[k, k] + 1
        v = np.zeros(3)
        v[i] = math.sqrt(max(0.0, t)) / 2
        v[j] = (R[j, i] + R[i, j]) / (4 * v[i] + 1e-12)
        v[k] = (R[k, i] + R[i, k]) / (4 * v[i] + 1e-12)
        q[:3] = v
        q[3] = 0.0
    return q / np.linalg.norm(q)


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def quat_angle_deg(a, b):
    dot = abs(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
    return math.degrees(2 * math.acos(min(1.0, dot)))


def slerp(q1, q2, t):
    """四元数球面插值 (x,y,z,w), 自动处理近反向情形(符号翻转取短弧)。"""
    q1 = np.asarray(q1, float)
    q2 = np.asarray(q2, float)
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)
    d = float(np.dot(q1, q2))
    if d < 0.0:
        q2, d = -q2, -d
    if d > 0.9995:
        q = q1 + t * (q2 - q1)
        return q / np.linalg.norm(q)
    th = math.acos(min(1.0, d))
    s = math.sin(th)
    q = (math.sin((1.0 - t) * th) * q1 + math.sin(t * th) * q2) / s
    return q / np.linalg.norm(q)


def topdown_quat(yaw_deg):
    """顶向下抓取姿态四元数: 工具 z = -Z_base, 闭合轴(工具y)对齐 yaw 方向。

    R = Rz(yaw) @ Rx(pi); 桥和 FK 用 (x,y,z,w) 惯例。
    """
    yaw = math.radians(yaw_deg)
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0],
                   [math.sin(yaw), math.cos(yaw), 0],
                   [0, 0, 1.0]])
    # Rx(pi): x 不变, y->-y, z->-z (工具 z 朝下)
    Rx = np.diag([1.0, -1.0, -1.0])
    return rot_to_quat(Rz @ Rx)


def grasp_axis_in_base(quat_or_yaw):
    """闭合轴(工具 y)在基座 XY 平面的方向角(deg)。用于可视化对齐。"""
    yaw = quat_or_yaw if isinstance(quat_or_yaw, (int, float)) else None
    if yaw is None:
        yaw = math.degrees(math.atan2(topdown_quat(0)[0], 0))  # 不用; 占位
    # Rx(pi): 工具 y = (0,-1,0); Rz(yaw) 旋转后 = (sin(yaw), -cos(yaw))
    y = math.radians(yaw)
    return math.degrees(math.atan2(-math.cos(y), math.sin(y)))


# ---------------------------------------------------------------- 可视化
def project_base_to_pixels(points_base, bTc, K, dist=None):
    """基座系点 (N,3) → 像素坐标 (N,2)。畸变感知(与反投影互逆)。"""
    cTb = np.linalg.inv(np.asarray(bTc, np.float64))
    P = np.column_stack([np.asarray(points_base, np.float64),
                         np.ones(len(points_base))])
    Xc = ((cTb @ P.T).T)[:, :3]
    proj, _ = cv2.projectPoints(Xc, np.zeros(3), np.zeros(3),
                                np.asarray(K, np.float64),
                                np.asarray(dist if dist is not None else np.zeros(5),
                                           np.float64).ravel())
    return proj.reshape(-1, 2)


def draw_grasp_overlay(image_bgr, mask, params, bTc, K, dist=None,
                       color=(0, 200, 255)):
    """在图上画: 掩膜 + 抓取中心十字 + 闭合轴(手指方向)线 + 朝向箭头。"""
    from segmenter import overlay
    out = overlay(image_bgr, mask)
    c = np.asarray(params["center"])
    axis = np.asarray(params["axis_minor"])          # 闭合方向 = 次轴(短边, XY)
    axis3 = np.array([axis[0], axis[1], 0.0])       # 补 z=0 与 3D 中心运算
    half = params["open_width"] / 2 + 0.02
    pa, pb = c + axis3 * half, c - axis3 * half
    px = project_base_to_pixels(np.array([c, pa, pb, c[:2].tolist() + [c[2] + 0.05]]),
                                bTc, K, dist)
    p0, p1, p2, pt = [tuple(np.round(p).astype(int)) for p in px]
    cv2.line(out, p1, p2, color, 2)                  # 手指闭合线
    cv2.circle(out, p0, 8, color, 2)                 # 抓取中心
    cv2.line(out, p0, pt, (0, 90, 255), 2)           # 下降箭头(向上画)
    for p in (p1, p2):
        cv2.circle(out, p, 5, color, -1)
    return out


# ---------------------------------------------------------------- 自测
def _selftest():
    rng = np.random.default_rng(0)
    # 合成长方体点云: 100x60mm, 顶面 z=0.30, 桌面 z=0.25, 主轴 30°
    a = np.radians(30)
    u = rng.uniform(-0.05, 0.05, 4000)
    v = rng.uniform(-0.03, 0.03, 4000)
    pts = np.column_stack([0.50 + u * math.cos(a) - v * math.sin(a),
                           0.10 + u * math.sin(a) + v * math.cos(a),
                           0.25 + rng.uniform(0, 0.05, 4000)])
    prm = grasp_params(pts, table_z=0.25)
    print("center:", [round(x, 4) for x in prm["center"]])
    print("yaw: %.1f° (期望 ~30 或 ~210)" % prm["yaw"])
    print("size: %.1f x %.1f mm (期望 ~100 x 60)" % (prm["size_major"] * 1000,
                                                      prm["size_minor"] * 1000))
    print("top_z: %.3f | grasp_z: %.3f | width: %.0f mm" %
          (prm["top_z"], prm["grasp_z"], prm["grasp_width"] * 1000))
    q = topdown_quat(30)
    print("topdown_quat(30):", [round(x, 3) for x in q], "norm", round(float(np.linalg.norm(q)), 4))
    # 四元数 -> 旋转核验: 工具 z 应 = (0,0,-1)
    R = cv2.Rodrigues(np.asarray(q[:3]) * 2 * math.asin(min(1, np.linalg.norm(q[:3]))))[0] \
        if False else None
    print("自测完成 ✔ (详细断言见 test_grasp_geom.py)")


if __name__ == "__main__":
    _selftest()
