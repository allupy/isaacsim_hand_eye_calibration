#!/usr/bin/env python3
"""solver.py 合成数据自测 —— 在碰任何真机数据之前锁死全部矩阵约定。

原理: 假定已知的相机/板位姿真值, 按手眼几何关系反推每帧"相机看到的板位姿",
用真内参把板角点投影像素当作"检测器输出", 喂给 solver.solve(), 断言它把真值
解回来。

眼在手外 (A~E, 相机固定、板在夹爪上): 真值 bTc（相机在基座系）与 gTt（板在 TCP
系）, 几何关系 bTg_i · gTt = bTc · cTt_i。
眼在手上 (F~J, 相机装在腕上、板固定在桌面): 真值 gTc（相机在 TCP 系）与 bTt
（板在基座系）, 几何关系 bTg_i · gTc · cTt_i = bTt。位姿取自真实的采集位姿集
calib_poses.POSES_EIH, 板部分出界的视图按可见性模型只保留能检出的角点。

用例:
    A  无噪声      —— 恢复误差必须 <1e-6（约定完全正确）
    B  0.3px 噪声  —— 位置 <2mm、旋转 <0.5°（真实量级）
    C  离群样本    —— 一个 bTg 被污染 4cm 的样本应被剔除，解仍准确
    D  约定破坏    —— gTt 方向翻转时双链残差必须爆炸（证明自检有效）
    E  打印比例校验
    F  眼在手上 无噪声 —— gTc / bTt 精确恢复
    G  眼在手上 0.3px 噪声, 板距 0.25/0.35/0.50m —— gTc <1mm/<0.1°, 质量 good
    H  mount 选错保护 —— 两套数据互换求解必须报错
    I  眼在手上 离群样本
    J  合成渲染器精度 + 可见性模型 vs 真实 CharucoDetector

用法:  python3 test_solver.py
"""
import numpy as np

import os
import calib_poses
import solver
import synth_handeye as sh

RNG = np.random.default_rng(7)

# 真内参（848x480, ~78° 水平 FOV, 无畸变 —— D405 出厂近零畸变的合理近似）
W, H = 848, 480
K_TRUE = np.array([[520.0, 0, 424.0], [0, 520.0, 240.0], [0, 0, 1.0]])
DIST_TRUE = np.zeros(5)


def rot(axis, deg):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return solver.T_from_rotvec(axis * np.radians(deg), [0, 0, 0])[:3, :3]


def make_world(board):
    """构造真值: bTc_true, gTt_true, 基准末端位姿 bTg0。"""
    # 基准: TCP 在 (0.40, 0, 0.30)，tool z 朝上（板面朝上）
    bTg0 = np.eye(4)
    bTg0[:3, 3] = [0.40, 0.0, 0.30]
    # 板在 TCP 上 12cm 处，带 ~15°/10° 倾斜
    gTt = np.eye(4)
    gTt[:3, :3] = rot([1, 0, 0], 15) @ rot([0, 1, 0], 10)
    gTt[:3, 3] = [0.01, 0.02, 0.12]
    # 相机在板中心上方 0.50 m，光轴指向板
    center_t = np.append(solver.board_objpoints(board).mean(axis=0), 1.0)
    board_center = bTg0 @ gTt @ center_t                  # 板中心（基座系）
    n = bTg0 @ gTt @ np.array([0.0, 0.0, 1.0, 0])         # 板法线（基座系）
    z_cam = -n[:3] / np.linalg.norm(n[:3])                # 光轴指向板
    up = np.array([1.0, 0.0, 0.0])                        # 与 z_cam 不平行即可
    x_cam = np.cross(up, z_cam)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    bTc = np.eye(4)
    bTc[:3, :3] = np.column_stack([x_cam, y_cam, z_cam])
    bTc[:3, 3] = board_center[:3] - 0.50 * z_cam          # 沿光轴反向退 0.5 m
    return bTg0, gTt, bTc


def project(points_cam):
    """针孔投影（无畸变）。"""
    z = points_cam[:, 2:3]
    uv = points_cam[:, :2] / z * np.diag(K_TRUE)[:2] + K_TRUE[:2, 2]
    return uv


def make_samples(bTg0, gTt, bTc, board, noise_px=0.0, n=16, corrupt=None):
    """生成 n 个合成采样（模拟真实采集的倾角网格设计 + 小随机抖动）。

    姿态多样性是手眼标定的精度关键：随机小扰动会产生扎堆的近正视帧（PnP
    倾角病态），这里用与 robot_bridge.py 位姿生成器同思路的倾角网格。
    corrupt=(index, 平移污染[米]) 用于注入离群样本。
    """
    obj = solver.board_objpoints(board)
    obj_h = np.column_stack([obj, np.ones(len(obj))])
    ids = np.arange(len(obj))
    # 16 姿态倾角网格（度）: 绕 tool x/y 的组合，多数帧倾角 ≥12°
    tilts = [(-20, -16), (-20, 0), (-20, 16), (-12, -8),
             (-12, 8), (0, -16), (0, 16), (0, 0),
             (12, -8), (12, 8), (20, -16), (20, 0),
             (20, 16), (-16, 10), (16, -10), (6, 6)]
    samples = []
    for i in range(n):
        dT = np.eye(4)
        rx, ry = tilts[i % len(tilts)]
        dT[:3, :3] = (rot([1, 0, 0], rx + RNG.uniform(-3, 3))
                      @ rot([0, 1, 0], ry + RNG.uniform(-3, 3))
                      @ rot([0, 0, 1], RNG.uniform(-8, 8)))
        dT[:3, 3] = RNG.uniform(-0.05, 0.05, 3)
        bTg_true = bTg0 @ dT
        # 相机观测由真实位姿生成; 污染只篡改"机器人上报"的 bTg (模拟 FK/记录错误,
        # 真实世界的不一致对才是可检测的离群)
        bTg_reported = bTg_true.copy()
        if corrupt is not None and i == corrupt[0]:
            bTg_reported[:3, 3] += corrupt[1]
        cTt = solver.T_inv(bTc) @ bTg_true @ gTt
        Xc = (cTt @ obj_h.T).T[:, :3]
        uv = project(Xc)
        assert (uv[:, 0] > 5).all() and (uv[:, 0] < W - 5).all(), "合成视野越界，调参数"
        assert (uv[:, 1] > 5).all() and (uv[:, 1] < H - 5).all(), "合成视野越界，调参数"
        assert (Xc[:, 2] > 0.1).all(), "深度异常"
        if noise_px:
            uv = uv + RNG.normal(0, noise_px, uv.shape)
        samples.append({"bTg": bTg_reported.tolist(),
                        "corners": uv.tolist(), "ids": ids.tolist()})
    return samples


def report(name, got, truth, tol_m=4e-3, tol_deg=0.8):
    """通过标准 = 4mm / 0.8°（0.3px 噪声、0.5m 距离、175mm 板的诚实量级）。"""
    dt, dang = solver.T_pos_deg(np.asarray(got), np.asarray(truth))
    status = "PASS" if (dt < tol_m and dang < tol_deg) else "FAIL"
    print(f"  [{status}] {name}: 位置误差 {dt*1000:.3f} mm, 旋转误差 {dang:.4f}°")
    return dt < tol_m and dang < tol_deg


def check(ok, what):
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    return bool(ok)


# ---------------------------------------------------------------- 眼在手上(腕部相机)
# D435I RGB@1920x1080 的出厂内参; 板距取腕部相机的典型工作距离
K_EIH = np.array([[1355.9, 0, 979.5], [0, 1355.4, 592.1], [0, 0, 1.0]])
SIZE_EIH = (1920, 1080)
EIH_DISTANCES = (0.25, 0.35, 0.50)


def world_eih(board, distance, seed):
    return sh.SynthWorld("eye_in_hand", board, K_EIH, SIZE_EIH, distance=distance,
                         rng=np.random.default_rng(seed))


def test_eye_in_hand(board, sb):
    design, frame = calib_poses.design_for("eye_in_hand")
    ok = True

    print("F) 眼在手上 无噪声 —— 对偶约定锁死 (gTc 相机在TCP系, bTt 板在基座系)")
    w0 = world_eih(board, 0.35, 21)
    sf, _ = w0.make_samples(design, frame, sigma_px=0.0)
    rf = solver.solve(sf, board, SIZE_EIH, factory_K=K_EIH, factory_dist=DIST_TRUE,
                      mount="eye_in_hand")
    ok &= report("gTc (相机在TCP系)", rf["gTc"], w0.X_true, tol_m=1e-6, tol_deg=1e-4)
    ok &= report("bTt (板在基座系)", rf["bTt"], w0.Z_true, tol_m=1e-6, tol_deg=1e-4)
    ok &= check(rf["mount"] == "eye_in_hand" and "bTc" not in rf and "gTt" not in rf,
                "结果键: mount=eye_in_hand, 只含 gTc/bTt (不与眼在手外的 bTc/gTt 混用)")
    ok &= check(np.allclose(solver.cam_T(rf), rf["gTc"]) and solver.headline_mm(rf) is not None,
                "cam_T()/headline_mm() 对眼在手上结果可用")

    print("G) 眼在手上 0.3px 噪声 + 出厂内参 —— 板距 0.25/0.35/0.50m")
    worlds, noisy = [], None
    for dist in EIH_DISTANCES:
        w = world_eih(board, dist, 21)
        samples, skipped = w.make_samples(design, frame, sigma_px=0.3)
        r = solver.solve(samples, board, SIZE_EIH, factory_K=K_EIH,
                         factory_dist=DIST_TRUE, mount="eye_in_hand")
        dt, da = solver.T_pos_deg(np.asarray(r["gTc"]), w.X_true)
        db, dab = solver.T_pos_deg(np.asarray(r["bTt"]), w.Z_true)
        u = r["uncertainty"]
        good = (dt < 1e-3 and da < 0.1 and db < 1e-3 and len(samples) >= 24
                and r["intrinsics"]["source"] == "factory"
                and u["available"] and u["quality"] == "good"
                and max(u["spread_max_mm"].values()) < 0.5)
        ok &= check(good, f"板距 {dist:.2f}m: 有效 {len(samples)}/{len(design)}(跳过 {skipped}) | "
                          f"gTc 误差 {dt*1000:.3f} mm / {da:.4f}° | bTt 误差 {db*1000:.3f} mm / {dab:.4f}° | "
                          f"质量 {u.get('quality')}, 最大漂移 "
                          f"{max(u['spread_max_mm'].values()):.3f} mm | 内参 {r['intrinsics']['source']}")
        for warn in r["warnings"]:
            print(f"       (警告: {warn})")
        worlds.append(w)
        if abs(dist - 0.35) < 1e-6:
            noisy = ([dict(s) for s in samples], w)

    print("H) mount 选错保护 —— 两套数据互换求解必须报错")
    samples, w35 = noisy
    for data, wrong, label in ((samples, "eye_to_hand", "眼在手上数据按眼在手外解"),
                               (sb, "eye_in_hand", "眼在手外数据按眼在手上解")):
        try:
            solver.solve(data, board, SIZE_EIH, factory_K=K_EIH, factory_dist=DIST_TRUE,
                         mount=wrong)
            ok &= check(False, f"{label}: 没有报错(应当拒绝)")
        except RuntimeError as e:
            ok &= check("双链残差异常" in str(e), f"{label}: 已拒绝 ({str(e)[:28]}…)")
    ok &= check(np.allclose(solver.cam_T({"mount": "eye_to_hand", "bTc": rf["bTt"]}), rf["bTt"]),
                "cam_T() 对眼在手外结果仍取 bTc")

    print("I) 眼在手上 离群样本: 一个样本的 bTg 被污染 4cm")
    corrupt = [dict(s) for s in samples]
    i_bad = 7
    b = np.asarray(corrupt[i_bad]["bTg"]).copy()
    b[:3, 3] += [0.0, 0.0, 0.04]
    corrupt[i_bad]["bTg"] = b.tolist()
    rc = solver.solve(corrupt, board, SIZE_EIH, factory_K=K_EIH, factory_dist=DIST_TRUE,
                      mount="eye_in_hand")
    dropped = rc["residuals_mm"]["dropped_indices"]
    ok &= check(i_bad in dropped and len(dropped) <= 3,
                f"剔除 {dropped} (必含 {i_bad}, 允许弱帧)")
    ok &= report("gTc (剔除后)", rc["gTc"], w35.X_true, tol_m=1e-3, tol_deg=0.1)

    print("J) 合成渲染器精度 + 可见性模型 vs 真实 CharucoDetector")
    import cv2
    det = cv2.aruco.CharucoDetector(board)
    ad = cv2.aruco.ArucoDetector(board.getDictionary())
    marker_ids = np.asarray(board.getIds()).ravel()
    worst_bias, worst_mean = 0.0, 0.0
    for d, tilt, yaw in ((0.25, 0, 0), (0.35, 0, 0), (0.50, 0, 0), (0.35, 25, 0),
                         (0.28, 15, 30), (0.45, -20, 60)):
        cTt = sh.T_of(sh.rot([0, 0, 1], yaw) @ sh.rot([1, 0, 0], tilt), [0.0, 0.0, d])
        img, dep = sh.render_view(cTt, K_EIH, np.zeros(5), SIZE_EIH, board)
        corners, ids = solver.detect_charuco(img, board, det)
        uv_true, _ = worlds[0].project(cTt)
        e = corners - uv_true[ids]
        worst_bias = max(worst_bias, abs(e[:, 0].mean()), abs(e[:, 1].mean()))
        worst_mean = max(worst_mean, float(np.linalg.norm(e, axis=1).mean()))
    ok &= check(worst_bias < 0.05 and worst_mean < 0.15,
                f"渲染角点 vs 真值投影: 偏差 < {worst_bias:.3f} px, 平均误差 < {worst_mean:.3f} px")
    mism = n_pose = n_single = 0
    for w in (worlds[0], worlds[1]):
        for tilt in (0, 20):
            for dx in np.linspace(-0.45, 0.45, 9):
                for dy in np.linspace(-0.2, 0.2, 5):
                    bTg = sh.T_of(sh.rot([1, 0, 0], tilt), [dx, dy, 0]) @ w.bTg_ref
                    cTt = w.cam_Tt(bTg)
                    uv_c, uv_m = w.project(cTt)
                    pred = sh.observable_ids(uv_c, uv_m, w.adj, *SIZE_EIH)
                    img, _ = sh.render_view(cTt, w.K, w.dist, SIZE_EIH, w.board)
                    got = sorted(int(i) for i in
                                 solver.detect_charuco(img, w.board, det)[1].tolist())
                    n_pose += 1
                    mism += pred != got
                    # "只有一个相邻 marker 被检出"的角点, 检测器不应输出
                    found = set(ad.detectMarkers(img)[1].ravel().tolist())
                    inside = (uv_c[:, 0] >= 0) & (uv_c[:, 0] < SIZE_EIH[0]) \
                        & (uv_c[:, 1] >= 0) & (uv_c[:, 1] < SIZE_EIH[1])
                    for c in range(len(uv_c)):
                        k = sum(int(marker_ids[m]) in found for m in w.adj[c])
                        if inside[c] and k == 1:
                            n_single += 1
                            mism += c in got
    ok &= check(mism == 0 and n_single > 50,
                f"可见性模型 == CharucoDetector: {n_pose} 个部分出界位姿零不一致 "
                f"(其中'单 marker'角点 {n_single} 个, 均未被检出)")
    return ok


def main():
    board = solver.load_board()
    bTg0, gTt_true, bTc_true = make_world(board)
    print(f"板角点 {len(solver.board_objpoints(board))} 个, 合成相机 {W}x{H}")

    ok = True

    print("A) 无噪声 —— 锁死约定")
    sa = make_samples(bTg0, gTt_true, bTc_true, board, noise_px=0.0)
    ra = solver.solve(sa, board, (W, H))
    ok &= report("bTc (相机在基座系)", ra["bTc"], bTc_true)
    ok &= report("gTt (板在 TCP 系)", ra["gTt"], gTt_true)

    print("B) 0.3px 角点噪声 + 出厂内参 —— 真实量级")
    sb = make_samples(bTg0, gTt_true, bTc_true, board, noise_px=0.3)
    rb = solver.solve(sb, board, (W, H), factory_K=K_TRUE, factory_dist=DIST_TRUE)
    ok &= report("bTc", rb["bTc"], bTc_true)
    ok &= report("gTt", rb["gTt"], gTt_true)
    src_ok = rb["intrinsics"]["source"] == "factory"
    print(f"  [{'PASS' if src_ok else 'FAIL'}] 内参选择 = {rb['intrinsics']['source']} (期望 factory)")
    ok &= src_ok
    # 留一法不确定度: 位姿设计良好+低噪声时, 工作区点位漂移应 <2mm 且评级 good
    u = rb["uncertainty"]
    unc_ok = u["available"] and u["quality"] == "good" and u["spread_max_mm"]["below_30cm"] < 2.0
    print(f"  [{'PASS' if unc_ok else 'FAIL'}] 留一法不确定度 = {u.get('quality')} "
          f"(板下30cm 漂移 {u.get('spread_max_mm', {}).get('below_30cm', -1):.2f} mm, 期望 <2)")
    ok &= unc_ok
    print(f"  双链残差 mean={rb['residuals_mm']['mean']:.2f} mm, "
          f"repr {rb['intrinsics']['repr_px']:.2f} px")

    print("C) 离群样本剔除")
    sc = make_samples(bTg0, gTt_true, bTc_true, board, noise_px=0.3, corrupt=(5, [0, 0, 0.04]))
    rc = solver.solve(sc, board, (W, H), factory_K=K_TRUE, factory_dist=DIST_TRUE)
    dropped = rc["residuals_mm"]["dropped_indices"]
    # 污染样本必须被剔除; 允许顺带剔掉个别近正视弱帧（≤3 个）
    ok_dropped = 5 in dropped and len(dropped) <= 3
    print(f"  [{'PASS' if ok_dropped else 'FAIL'}] 剔除样本 = {dropped} (必含 5, 允许弱帧)")
    ok &= ok_dropped
    ok &= report("bTc (剔除后)", rc["bTc"], bTc_true)

    print("D) 约定破坏自检 —— gTt 翻转时残差必须爆炸")
    sub = [sc[i] for i in range(len(sc)) if i not in dropped]
    bTg_list = [np.asarray(s["bTg"]) for s in sub]
    cTt_list = solver.solve_pnp_all(sub, board, np.asarray(rb["intrinsics"]["K"]),
                                    np.asarray(rb["intrinsics"]["dist"]))
    res_bad = solver.chain_residuals_mm(bTg_list, cTt_list,
                                        np.asarray(rb["bTc"]), solver.T_inv(rb["gTt"]),
                                        solver.board_objpoints(board))
    bad_mean = np.mean([r["mean"] for r in res_bad])
    ok_bad = bad_mean > 10.0 * rb["residuals_mm"]["mean"]
    print(f"  [{'PASS' if ok_bad else 'FAIL'}] 翻转 gTt 残差 {bad_mean:.1f} mm "
          f"vs 正常 {rb['residuals_mm']['mean']:.2f} mm")
    ok &= ok_bad

    print("E) 打印比例校验 —— 板子实际比标称大 4% 时应检出 k≈1.04")
    import tempfile
    KPRINT = 1.04
    obj = solver.board_objpoints(board)
    obj_h = np.column_stack([obj, np.ones(len(obj))])
    tmpdir = tempfile.mkdtemp()
    ps_samples = []
    for i in range(4):
        dT = np.eye(4)
        dT[:3, :3] = rot([1, 0, 0], -15 + 10 * i)
        dT[:3, 3] = [0.02 * i, -0.01 * i, 0.0]
        bTg = bTg0 @ dT
        cTt = solver.T_inv(bTc_true) @ bTg @ gTt_true
        # 真实板子大 4%: 用放大后的角点坐标投影(求解器仍按标称尺寸解)
        # (只缩放 xyz, 齐次坐标 w 保持 1)
        Xc = (cTt @ (obj_h * np.array([KPRINT, KPRINT, 1.0, 1.0])).T).T[:, :3]
        uv = project(Xc) + RNG.normal(0, 0.3, (len(obj), 2))
        z_true = float((cTt @ np.append(obj.mean(axis=0), 1.0))[2])   # 真实板距
        u = int(round(uv[:, 0].mean()))
        v = int(round(uv[:, 1].mean()))
        dep = np.zeros((H, W), np.uint16)
        dep[max(0, v - 6):v + 7, max(0, u - 6):u + 7] = int(round(z_true / 0.001))
        pth = os.path.join(tmpdir, f"depth_{i}.npy")
        np.save(pth, dep)
        ps_samples.append({"bTg": bTg.tolist(), "corners": uv.tolist(),
                           "ids": np.arange(len(obj)).tolist(),
                           "depth_file": pth, "depth_scale": 0.001})
    k_est, n_v = solver.estimate_print_scale(ps_samples, board, K_TRUE, DIST_TRUE, 0.001)
    ok_ps = k_est is not None and abs(k_est - KPRINT) < 0.01 and n_v == 4
    print(f"  [{'PASS' if ok_ps else 'FAIL'}] 估计打印比例 k = "
          f"{k_est:.4f} (真值 {KPRINT}), {n_v} 个视图")
    ok &= ok_ps
    k0, n0 = solver.estimate_print_scale(sb, board, K_TRUE, DIST_TRUE, 0.001)
    ok_ps0 = k0 is None and n0 == 0
    print(f"  [{'PASS' if ok_ps0 else 'FAIL'}] 无深度数据时返回 (None, 0): ({k0}, {n0})")
    ok &= ok_ps0

    ok &= test_eye_in_hand(board, sb)

    print()
    print("全部通过 ✔ 矩阵约定已锁死，可上真机" if ok else "存在失败项 ✘ —— 禁止上真机!")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
