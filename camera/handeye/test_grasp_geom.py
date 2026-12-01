#!/usr/bin/env python3
"""grasp_geom.py 单测 —— 合成点云验证抓取几何与四元数约定。

用法: python3 test_grasp_geom.py
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
import solver
import grasp_geom as gg

OK = True


def check(name, cond, detail=""):
    global OK
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    OK &= bool(cond)


def main():
    rng = np.random.default_rng(0)

    # 合成长方体点云: 100×60mm, 高 50mm, 顶面 z=0.30, 桌面 z=0.25, 主轴 30°
    a = np.radians(30)
    u = rng.uniform(-0.05, 0.05, 6000)
    v = rng.uniform(-0.03, 0.03, 6000)
    pts = np.column_stack([0.50 + u * math.cos(a) - v * math.sin(a),
                           0.10 + u * math.sin(a) + v * math.cos(a),
                           0.25 + rng.uniform(0, 0.05, 6000)])
    p = gg.grasp_params(pts, table_z=0.25)

    print("A) 抓取几何")
    check("质心", np.allclose(p["center"][:2], [0.50, 0.10], atol=3e-3),
          str([round(x, 4) for x in p["center"]]))
    yaw_mod = abs((p["yaw"] - 30) % 180)
    check("主轴角(30° 或 +180°)", yaw_mod < 2 or yaw_mod > 178, f"{p['yaw']:.1f}°")
    check("尺寸 100×60mm", abs(p["size_major"] - 0.096) < 0.008
          and abs(p["size_minor"] - 0.057) < 0.006,
          f"{p['size_major']*1000:.1f}×{p['size_minor']*1000:.1f}mm")
    check("顶面 z≈0.30", abs(p["top_z"] - 0.298) < 0.004, f"{p['top_z']:.3f}")
    check("张爪 60+10mm", abs(p["grasp_width"] - 0.0675) < 0.004,
          f"{p['grasp_width']*1000:.0f}mm")
    check("下降目标(顶面下 40%高=20mm)", abs(p["grasp_z"] - (0.298 - 0.020)) < 0.004,
          f"{p['grasp_z']:.3f}")

    print("B) 顶向下四元数约定")
    q = gg.topdown_quat(30)
    # 四元数 -> 旋转矩阵, 验证工具轴方向
    R = np.zeros((3, 3))
    w, x, y, z = q[3], q[0], q[1], q[2]
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                  [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                  [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
    tool_z = R[:, 2]
    tool_y = R[:, 1]
    check("工具 z = -Z_base(竖直向下)", np.allclose(tool_z, [0, 0, -1], atol=1e-9),
          str(np.round(tool_z, 3)))
    # 闭合轴(工具y)应与物体次轴平行: 次轴角 = 30+90 = 120°
    minor = np.array([math.cos(math.radians(120)), math.sin(math.radians(120))])
    dot = abs(np.dot(tool_y[:2], minor))
    check("闭合轴对齐物体短边(120°方向)", dot > 0.999, f"cos={dot:.4f}")
    check("四元数归一", abs(np.linalg.norm(q) - 1) < 1e-9)

    print("C) 姿态角计算")
    q2 = gg.topdown_quat(120)
    ang = gg.quat_angle_deg(q, q2)
    check("两朝向夹角=90°", abs(ang - 90) < 0.5, f"{ang:.1f}°")

    print("D) 反投影往返")
    # 人造深度图+掩膜: 4x4 像素块, 像素中心 (u=959.5, v=539.5), d=0.8m
    K = np.array([[1355.9, 0, 979.5], [0, 1355.4, 592.1], [0, 0, 1.0]])
    bTc = np.eye(4)
    bTc[:3, 3] = [1.0, 0.0, 0.5]
    depth = np.zeros((1080, 1920), np.uint16)
    mask = np.zeros((1080, 1920), bool)
    depth[538:542, 958:962] = int(0.8 / 0.001)     # 1mm scale
    mask[538:542, 958:962] = True
    pts = gg.mask_to_base_points(mask, depth, 0.001, K, bTc)
    Xc = np.array([(959.5-979.5)/1355.9*0.8, (539.5-592.1)/1355.4*0.8, 0.8])
    Xb = bTc @ np.append(Xc, 1)
    check("反投影质心", np.allclose(pts.mean(axis=0), Xb[:3], atol=1e-6),
          str(np.round(pts.mean(axis=0), 4)))

    print("E) 桌面估计")
    depth2 = np.full((1080, 1920), int(0.7 / 0.001), np.uint16)   # 0.7m 平面
    mask2 = np.zeros((1080, 1920), bool)
    tz = gg.estimate_table_z(depth2, 0.001, K, bTc, mask2, z_range=(0.0, 1.5))
    check("桌面高度", tz is not None and abs(tz - (0.5 + 0.7)) < 0.01, f"{tz}")

    # ================= 以下为 2026-11-28 抓取精度修复的新增测试 =================
    print("F) 顶面质心: 可见侧面不应把中心拉偏")
    rng2 = np.random.default_rng(1)
    top = np.column_stack([rng2.uniform(-0.03, 0.03, 3000), rng2.uniform(-0.06, 0.06, 3000),
                           np.full(3000, 0.10)])
    side = np.column_stack([np.full(1500, 0.03), rng2.uniform(-0.06, 0.06, 1500),
                            rng2.uniform(0.04, 0.10, 1500)])       # +x 侧面可见
    pf = gg.grasp_params(np.vstack([top, side]), table_z=0.04)
    check("中心 x 不被 +x 侧面拉偏", abs(pf["center"][0]) < 0.002,
          f"{pf['center'][0]*1000:.1f} mm (旧逻辑会被拉到 ~+6mm)")
    check("尺寸仍取全部点(保守)", abs(pf["size_minor"] - 0.060) < 0.008,
          f"{pf['size_minor']*1000:.0f} mm")

    print("G) 预张开宽度")
    check("open_width = 宽+2cm", abs(pf["open_width"] - 0.080) < 1e-9 or abs(pf["open_width"] - (pf["size_minor"] + 0.02)) < 1e-9,
          f"{pf['open_width']*1000:.0f} mm (闭合目标 {pf['grasp_width']*1000:.0f} mm)")
    check("open_width > grasp_width", pf["open_width"] > pf["grasp_width"])

    print("H) 深度离群点剔除")
    mask3 = np.zeros((60, 60), bool)
    mask3[10:50, 10:50] = True
    depth3 = np.full((60, 60), int(0.8 / 0.001), np.uint16)
    depth3[20:30, 20:30] = int(1.2 / 0.001)        # 一块"背景渗漏"的飞点
    pts3 = gg.mask_to_base_points(mask3, depth3, 0.001, K, np.eye(4), stride=1)
    check("飞点被剔除", len(pts3) == 1600 - 100, f"{len(pts3)} 点 (期望 1500)")

    print("I) 畸变感知往返: 反投影 <-> 投影 互逆")
    dist_d = np.array([-0.08, 0.03, 0.001, -0.001, 0.0])
    res_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "result", "calibration.json")
    if os.path.exists(res_path):
        real = solver.load_result(res_path)
        bTc_r = np.asarray(real["bTc"])
        K_r = np.asarray(real["intrinsics"]["K"])
    else:
        # Synthetic overhead camera for the workspace used in sections I and J.
        bTc_r = np.eye(4)
        bTc_r[:3, :3] = np.diag([1., -1., -1.])
        bTc_r[:3, 3] = [0.35, -0.08, 0.85]
        K_r = K
    # 用画面内的真实工作区点(画面外很远处的多项式畸变模型外推不准, 不是实现问题)
    pts_b = np.array([[0.40, -0.28, 0.05], [0.55, 0.05, 0.03], [0.30, -0.10, 0.20],
                      [0.45, -0.22, 0.08]])
    uv = gg.project_base_to_pixels(pts_b, bTc_r, K_r, dist_d)
    in_img = ((uv[:, 0] > 50) & (uv[:, 0] < 1870) & (uv[:, 1] > 50) & (uv[:, 1] < 1030)).all()
    check("测试点在画面内(测试有效)", in_img, f"像素 {uv.round(0).tolist()}")
    cTb = np.linalg.inv(bTc_r)
    zc = ((cTb @ np.column_stack([pts_b, np.ones(len(pts_b))]).T).T)[:, 2]
    back = (bTc_r[:3, :3] @ gg.pixels_to_cam(uv[:, 0], uv[:, 1], zc, K_r, dist_d).T).T + bTc_r[:3, 3]
    check("畸变往返误差 <0.01mm", np.allclose(back, pts_b, atol=1e-5),
          f"max {np.abs(back - pts_b).max()*1000:.4f} mm")
    uv0 = gg.project_base_to_pixels(pts_b, bTc_r, K_r, None)
    check("有/无畸变结果确实不同(测试有效)", np.abs(uv - uv0).max() > 1.0,
          f"最大差 {np.abs(uv - uv0).max():.1f} px")

    print("J) 端到端: 合成渲染一个已知盒子 → 完整感知几何链路")
    bTc_r, K_r = bTc_r, K_r
    box = dict(c=(0.45, -0.22), size=(0.12, 0.06, 0.08), yaw=30.0)   # 长x宽x高 mm 级
    table = 0.0
    for tag, dist_j in (("无畸变", None), ("有畸变", dist_d)):
        depth_j, mask_j = render_box_scene(K_r, dist_j, bTc_r, box, table)
        d_clean = gg.clean_depth(depth_j)
        pts_j = gg.mask_to_base_points(mask_j, d_clean, 0.001, K_r, bTc_r, dist_j, stride=3)
        tz_j = gg.estimate_table_z(d_clean, 0.001, K_r, bTc_r, mask_j, dist_j)
        pj = gg.grasp_params(pts_j, tz_j)
        cx = pj["center"][0] - box["c"][0]
        cy = pj["center"][1] - box["c"][1]
        sw = pj["size_minor"] - min(box["size"][:2])
        sz_err = pj["top_z"] - (table + box["size"][2])
        ok_j = (abs(cx) < 0.003 and abs(cy) < 0.003 and abs(sw) < 0.008 and abs(sz_err) < 0.004)
        check(f"[{tag}] 中心/宽度/顶面高", ok_j,
              f"中心偏差 ({cx*1000:+.1f},{cy*1000:+.1f}) mm, 宽 {pj['size_minor']*1000:.0f}mm"
              f"(真 {min(box['size'][:2])*1000:.0f}), 顶面 {pj['top_z']*1000:.0f}mm, "
              f"桌面估计 {tz_j*1000 if tz_j is not None else float('nan'):.0f}mm, {len(pts_j)} 点")
        # 畸变在这个位置的影响有多大(信息性: 画面中心附近通常 <1mm, 边缘才显著)
        if dist_j is not None:
            pts_bad = gg.mask_to_base_points(mask_j, d_clean, 0.001, K_r, bTc_r, None, stride=3)
            p_bad = gg.grasp_params(pts_bad, tz_j)
            e_bad = math.hypot(p_bad["center"][0] - box["c"][0], p_bad["center"][1] - box["c"][1])
            e_ok = math.hypot(cx, cy)
            print(f"  [信息] 该位置忽略畸变 {e_bad*1000:.1f} mm vs 正确处理 {e_ok*1000:.1f} mm "
                  f"(畸变在画面中心附近影响小, 靠近边缘才显著)")

    print()
    print("全部通过 ✔" if OK else "存在失败 ✘")
    return 0 if OK else 1


def render_box_scene(K, dist, bTc, box, table_z, W=1920, H=1080, scale=0.001):
    """渲染(盒子+桌面)的深度图与盒子掩膜。逐像素: 去畸变得光线, 转到基座系,
    与轴对齐盒子(绕 z 旋转 yaw)和桌面求交, 深度 = 相机系 z。"""
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    flat_u, flat_v = us.ravel().astype(np.float64), vs.ravel().astype(np.float64)
    pts = np.column_stack([flat_u, flat_v]).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K, dist if dist is not None else np.zeros(5)).reshape(-1, 2)
    dirs_c = np.column_stack([und, np.ones(len(und))])            # 相机系光线(z=1)
    R = bTc[:3, :3]
    dirs_b = dirs_c @ R.T                                         # 基座系方向
    orig = bTc[:3, 3]
    # 盒子: 绕 z 旋转 yaw, 所以把光线转到"盒子系"
    a = math.radians(box["yaw"])
    Rz = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
    d_box = dirs_b @ Rz.T
    o_box = Rz @ (orig - np.array([box["c"][0], box["c"][1], 0.0]))
    half = np.array(box["size"]) / 2
    lo = np.array([-half[0], -half[1], table_z])
    hi = np.array([half[0], half[1], table_z + box["size"][2]])
    eps = 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - o_box) / (d_box + eps)
        t2 = (hi - o_box) / (d_box + eps)
    tmin = np.fmin(t1, t2).max(axis=1)
    tmax = np.fmax(t1, t2).min(axis=1)
    hit_box = (tmax > np.maximum(tmin, 0.0)) & (d_box[:, 2] < 0)
    t_box = np.where(tmin > 0, tmin, tmax)
    # 桌面: z = table_z
    with np.errstate(divide="ignore", invalid="ignore"):
        t_tab = (table_z - orig[2]) / (dirs_b[:, 2] + eps)
    hit_tab = (t_tab > 0) & (dirs_b[:, 2] < 0)
    depth = np.full(len(dirs_b), np.inf)
    depth = np.where(hit_tab, np.minimum(depth, t_tab), depth)
    depth = np.where(hit_box, np.minimum(depth, t_box), depth)
    valid = np.isfinite(depth)
    # t 是基座系光线参数(方向未归一化), 相机系 z = t * (R^T d_box)_z = t * dirs_c[:,2] = t
    d16 = np.zeros(len(dirs_b), np.uint16)
    d16[valid] = np.clip(np.round(depth[valid] / scale), 1, 65535).astype(np.uint16)
    mask = hit_box & valid & (t_box <= np.where(hit_tab, t_tab, np.inf))
    return d16.reshape(H, W), mask.reshape(H, W)


if __name__ == "__main__":
    raise SystemExit(main())
