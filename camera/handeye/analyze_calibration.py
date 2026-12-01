#!/usr/bin/env python3
"""手眼标定精度离线分析（不需要机器人和相机）。

对一次采集会话的样本重新求解, 回答: 这标定到底准不准? 眼在手外 / 眼在手上
两种安装方式都支持, 按会话里记的 mount 自动选择(老会话没记 = 眼在手外)。

  - 双链残差 / 逐视图重投影: 板所在区域两条链是否自洽(乐观指标, 不检验相机位姿本身)
  - 留一法不确定度: 换一批样本, 测试点会差多少
        眼在手外: 板中心及其下方 30/60cm(桌面抓取区)
        眼在手上: 相机系光轴上 20/35/50cm 及画幅四角(与机械臂位姿无关)
  - 逐视图误差分解: 每个视图里板相对机器人链偏了多少(mm), 分清是噪声还是系统误差
  - 两种解法对比: 闭环 LM 与像素光束法平差各解一遍; 差多少 = 换解法也消不掉的部分
  - 径向畸变 k1 剖面: 固定 k1 逐个重解, 看这批数据能不能定畸变
  - 去掉最差视图后重解

用法:
    python3 analyze_calibration.py                       # 两种安装方式里最近的一次会话
    python3 analyze_calibration.py [会话目录|samples.json] [--mount eye_in_hand]
    python3 analyze_calibration.py 会话目录 --board board_spec_7x5_25mm.json
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib_poses
import solver

HERE = os.path.dirname(os.path.abspath(__file__))
# 老会话(没有记录相机内参的)都是 D435I 彩色流 @1920x1080; 畸变按 0
LEGACY_K = np.array([[1355.9, 0, 979.5], [0, 1355.4, 592.1], [0, 0, 1.0]])
# 眼在手外留一法的测试点: 板中心及其正下方(与 solver._loo_uncertainty 同一套)
ETH_TESTS = (("at_board", 0.0), ("below_30cm", 0.30), ("below_60cm", 0.60))
ETH_LABEL = {"at_board": "板所在区域", "below_30cm": "板下 30cm", "below_60cm": "板下 60cm"}


def find_sessions(mount=None):
    """全部会话的 samples.json 路径, 按时间先后。"""
    paths = []
    for m in (calib_poses.MOUNTS if mount is None else [mount]):
        paths += glob.glob(os.path.join(HERE, calib_poses.MOUNTS[m].get("data_dir", ""),
                                        "2*", "samples.json"))
    return sorted(paths)


def load_session(target):
    with open(target) as f:
        meta = json.load(f)
    mount = meta.get("mount", "eye_to_hand")
    cam = meta.get("camera") or {}
    K = np.asarray(cam.get("factory_K") or LEGACY_K, np.float64)
    dist = np.asarray(cam.get("factory_dist") or [0.0] * 5, np.float64)
    size = tuple(cam.get("image_size") or (1920, 1080))
    return meta, mount, K, dist, size


def _drift(Xref, Zref, feed, center_t, sols, eih, K, size):
    """参照解 Xref/Zref 与 sols 里每个解的差别(mm), 测试点与留一法相同:
    眼在手外 = 板中心及其正下方 30/60cm(基座系, 经 Xref 转到相机系再映回基座系比);
    眼在手上 = 相机系光轴上 20/35/50cm 及画幅四角(比它们在 TCP 系的位置)。
    feed 是喂给求解器的内部位姿(眼在手外 = bTg, 眼在手上 = inv(bTg))。
    返回 {测试点名: ndarray(len(sols))}。"""
    if eih:
        pts = solver._eih_test_points(K, size)             # noqa: SLF001
    else:
        c_h = np.append(center_t, 1.0)
        bc = np.mean([(b @ Zref @ c_h)[:3] for b in feed], axis=0)
        base = np.array([bc + [0, 0, -d] for _, d in ETH_TESTS])
        cam = (solver.T_inv(Xref) @ np.column_stack([base, np.ones(len(base))]).T).T[:, :3]
        pts = {name: cam[i][None, :] for i, (name, _) in enumerate(ETH_TESTS)}
    out = {name: np.zeros(len(sols)) for name in pts}
    for name, pc in pts.items():
        hom = np.column_stack([pc, np.ones(len(pc))])
        ref = (Xref @ hom.T).T[:, :3]
        for n, X in enumerate(sols):
            out[name][n] = float(np.linalg.norm((X @ hom.T).T[:, :3] - ref,
                                                axis=1).max() * 1000.0)
    return out


def _view_breakdown(feed, corners_list, ids_list, obj, K, dist, X, Z):
    """逐视图: 测得角点 vs 模型投影, 拟合一个 2D 相似变换(平移/缩放/旋转)。
    平移 = 板相对机器人链的横向偏移, 缩放 = 沿光轴的距离偏移(正 = 比模型近),
    拟合后剩余 = 形状残差(板的朝向对不上, 相似变换吸收不了)。
    返回 [(板距m, 横向mm, 距离mm, 绕光轴deg, 重投影RMS px, 形状残差 px)]。"""
    cTb = solver.T_inv(X)
    out = []
    for P, corners, ids in zip(feed, corners_list, ids_list):
        Xb = (P @ Z @ np.column_stack([obj[ids], np.ones(len(ids))]).T).T[:, :3]
        pts_c = (cTb[:3, :3] @ Xb.T).T + cTb[:3, 3]            # 角点 → 相机系
        uv = cv2.projectPoints(pts_c, np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)
        m = np.asarray(corners, float)
        z = float(pts_c[:, 2].mean())
        c0 = uv.mean(axis=0)
        z0 = (uv - c0)[:, 0] + 1j * (uv - c0)[:, 1]
        z1 = (m - c0)[:, 0] + 1j * (m - c0)[:, 1]
        a = np.vdot(z0, z1) / np.vdot(z0, z0)                   # 复数最小二乘: s·e^{iθ}
        out.append((z,
                    float(np.linalg.norm((m - uv).mean(axis=0))) * z * 1000 / K[0, 0],
                    (abs(a) - 1) * z * 1000,
                    float(np.degrees(np.angle(a))),
                    float(np.sqrt(((m - uv) ** 2).sum(axis=1).mean())),
                    float(np.sqrt((np.abs(z1 - a * z0) ** 2).mean()))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="?", help="会话目录或 samples.json; 不填 = 最近一次")
    ap.add_argument("--mount", choices=sorted(calib_poses.MOUNTS), default=None,
                    help="只看某种安装方式的会话")
    ap.add_argument("--board", default=None, metavar="SPEC.json",
                    help="标定板规格 json; 默认用会话里记录的板, 没有记录则 board_spec.json")
    args = ap.parse_args()

    sessions = find_sessions(args.mount)
    if args.session:
        path = args.session
        if os.path.isdir(path):
            path = os.path.join(path, "samples.json")
        elif not os.path.basename(path).startswith("2"):
            sessions = []                            # 显式给了文件就不再挑最近的
    else:
        if not sessions:
            sys.exit("没有采样数据")
        path = sessions[-1]
    meta, mount, K, dist, size = load_session(path)
    samples = meta["samples"]
    # 板规格: 优先 --board, 其次会话里记录的(换板后旧会话仍能正确复查), 最后默认
    board_spec = None
    if args.board:
        with open(args.board) as f:
            board_spec = json.load(f)
    elif meta.get("board"):
        board_spec = meta["board"]
    board = solver.load_board(board_spec)
    eih = mount == "eye_in_hand"
    cam_name = "gTc" if eih else "bTc"
    cam_desc = "相机在 TCP 系" if eih else "相机在基座系"
    board_name = "bTt" if eih else "gTt"
    board_src = args.board or ("会话记录的规格" if board_spec else "默认 board_spec.json")
    print(f"板: {board_src}, 角点 {len(board.getChessboardCorners())}")
    print(f"会话: {os.path.dirname(path)}  [{calib_poses.MOUNTS[mount].get('label', mount)}]"
          f"  样本 {len(samples)} 个  相机 {size[0]}x{size[1]} "
          f"{(meta.get('camera') or {}).get('name') or '(未记录)'}"
          f"{' 序列号 ' + meta['camera']['serial'] if (meta.get('camera') or {}).get('serial') else ''}\n")

    r = solver.solve(samples, board, size, factory_K=K, factory_dist=dist,
                     mount=mount)
    res = r["residuals_mm"]
    print(f"双链残差(自洽性): mean {res['mean']:.2f} / max {res['max']:.2f} mm, "
          f"BA 重投影 RMS {r['intrinsics']['ba_rms_px']:.3f} px")
    u = r["uncertainty"]
    print(f"\n留一法不确定度: 质量 {u.get('quality')}")
    print(f"  {cam_name} 本身: 位置 1σ ±{u['loo_pos_std_mm']:.2f} mm (最大 {u['loo_pos_max_mm']:.2f}), "
          f"旋转 1σ ±{u['loo_rot_std_deg']:.3f}° (最大 {u['loo_rot_max_deg']:.3f}°)")
    if eih:
        T = np.asarray(r["gTc"])
        axis = T[:3, :3] @ np.array([0.0, 0.0, 1.0])       # 光轴在 TCP 系的方向
        tilt = float(np.degrees(np.arccos(np.clip(axis[2], -1, 1))))
        print(f"  {cam_name}: 相机原点在 TCP 系 [{', '.join(f'{v:+.4f}' for v in T[:3, 3])}] m, "
              f"离 TCP {np.linalg.norm(T[:3, 3]) * 1000:.1f} mm; 光轴相对工具 z 偏 {tilt:.1f}°")
        print("  点位漂移(换一批样本时最多差多少):")
        for k, v in u["spread_max_mm"].items():
            where = {"axis": "光轴上", "corner": "画幅四角 @"}[k.split("_")[0]]
            print(f"    {where + k.split('_')[1]:14s} ±{v:6.2f} mm")
        print(f"  标定板中心(基座系): [{', '.join(f'{x:.4f}' for x in u['board_center_base'])}] m")
    else:
        bc = np.asarray(u["board_center_base"])
        print(f"  标定板中心(基座系): [{bc[0]:.3f}, {bc[1]:.3f}, {bc[2]:.3f}] m")
        for k, v in u["spread_max_mm"].items():
            print(f"  {ETH_LABEL[k]:10s} 点位漂移最大 {v:6.2f} mm")
    print(f"  定位不确定度(定级用的那个数): ±{solver.headline_mm(r):.2f} mm")
    it = r["intrinsics"]
    nf = it["noise_floor_px"]
    print(f"\n模型拟合: 角点噪声底 {nf:.2f} px / BA 残差 {it['ba_rms_px']:.2f} px "
          f"= 拟合比 {it['fit_ratio']:.2f} (≈1 表示模型解释了全部数据; >1.5 有系统误差)")
    for w in r.get("warnings", []):
        print(f"  ⚠ {w}")
    print("\n" + u.get("note", ""))
    print("判读: 抓取时实际定位误差的量级就是上面的'点位漂移', 而不是双链残差。"
          "quality=poor 说明有效位姿太少或板太小太远, 需重标。")

    # ---------- 系统误差诊断 ----------
    obj = solver.board_objpoints(board)
    dropped = set(res["dropped_indices"])
    kept = [s for i, s in enumerate(samples) if i not in dropped]
    bTg_list = [np.asarray(s["bTg"], float) for s in kept]
    corners_list = [np.asarray(s["corners"], float) for s in kept]
    ids_list = [np.asarray(s["ids"], int) for s in kept]
    X0 = np.asarray(r[cam_name])
    Z0 = np.asarray(r[board_name])
    # 眼在手上的求解器把 inv(bTg) 当作内部位姿喂进去, 这里沿用 solve() 的同一口径
    feed = [solver.T_inv(b) for b in bTg_list] if eih else bTg_list
    cTt_list = solver.solve_pnp_all(kept, board, K, dist)

    print("\n4) 逐视图误差分解 —— 每个视图里板相对机器人链偏了多少(按光束法平差解)")
    print("   位姿    板距    横向     距离   绕光轴   重投影RMS → 形状残差")
    rows = _view_breakdown(feed, corners_list, ids_list, obj, K, dist, X0, Z0)
    for s, (z, lat, dep, roll, r0, r1) in zip(kept, rows):
        print(f"   {s['index']:4d}   {z:.2f}m  {lat:4.1f}mm  {dep:+6.1f}mm  {roll:+.2f}°   "
              f"{r0:.2f} → {r1:.2f} px")
    worst = int(np.argmax([x[4] for x in rows]))
    print(f"   横向 中位 {np.median([x[1] for x in rows]):.1f} mm (应 ≲1 mm; 偏大 = "
          f"{'板被动过' if eih else '板在夹爪里动过'} / FK 误差)")
    print(f"   距离 离散 ±{np.std([x[2] for x in rows]):.1f} mm (板在画面里越小, 单视图的距离"
          "信息越弱 —— 板太远/太小的直接表现)")
    print(f"   形状残差 中位 {np.median([x[5] for x in rows]):.2f} px vs 噪声底 {nf:.2f} px "
          "(明显更大 = 该视图板的朝向与机器人链对不上: 板不平 / 没夹紧)")
    print(f"   重投影最差: 位姿 {kept[worst]['index']} ({rows[worst][4]:.2f}px); "
          f"中位 {np.median([x[4] for x in rows]):.2f}px")

    print("\n5) 两种解法对比 —— 闭环 LM(旧) vs 像素光束法平差(新); 差多少 = 换解法也消不掉的部分")
    Xc, Zc = solver.solve_handeye(feed, cTt_list)
    dp, da = solver.T_pos_deg(Xc, X0)
    n = len(kept)
    cl_sols = [solver.solve_handeye(feed[:k] + feed[k + 1:], cTt_list[:k] + cTt_list[k + 1:])[0]
               for k in range(n)]
    gap = _drift(X0, Z0, feed, obj.mean(axis=0), [Xc], eih, K, size)
    cl_loo = _drift(Xc, Zc, feed, obj.mean(axis=0), cl_sols, eih, K, size)
    print(f"   两解的 {cam_name}({cam_desc}) 相差 {dp * 1000:.1f} mm / {da:.2f}°; "
          "同一个物点两解给出的坐标:")
    for name in gap:
        label = name if eih else ETH_LABEL[name]
        print(f"     {label:10s} 相差 {gap[name][0]:6.2f} mm   "
              f"(留一法漂移: 新 {u['spread_max_mm'][name]:.2f} / 旧 {cl_loo[name].max():.2f} mm)")
    names = list(gap) if eih else ["below_30cm", "below_60cm"]
    worst_gap = max(gap[k][0] for k in names)
    loo_new = max(u["spread_max_mm"][k] for k in names)
    if worst_gap < 2.0:
        print("   → 两解一致到 2 mm 内: 解法之间的差异可以忽略")
    elif worst_gap <= 3.0 * loo_new:
        # 差异与新解自身的留一法漂移同量级: 哪个解都只在数据允许的精度内
        print(f"   → 两解相差 {worst_gap:.0f} mm, 与新解自身的留一法漂移(±{loo_new:.0f} mm)同量级: "
              "瓶颈在数据(板太小/太远/不够平), 不在求解方法 —— 重采(让板在画面里更大)才有用")
    else:
        print(f"   → 新解自身很稳(留一法 ±{loo_new:.2f} mm), 两解差异主要来自闭环 LM 的次优加权: "
              "以光束法平差解为准"
              + ("" if it["fit_ratio"] <= 1.5 else
                 f"; 但拟合比 {it['fit_ratio']:.2f} > 1.5, 模型有系统误差, 两个解都可能偏"))

    print("\n6) 径向畸变 k1 剖面 —— 固定 k1 逐个重解, 看 RMS 有没有明确的极小值")
    prof, prof_X = [], []
    for dk in (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15):
        d = dist.copy()
        d[0] += dk
        Xi, Zi = solver.solve_handeye(feed, solver.solve_pnp_all(kept, board, K, d))
        _, _, rms = solver.bundle_adjust(feed, corners_list, ids_list, obj, K, d, Xi, Zi,
                                         iters=60, huber_px=1e9)
        prof.append((d[0], rms))
        prof_X.append(Xi)
    print("   " + "  ".join(f"{k:+.3f}:{e:.3f}px" for k, e in prof))
    ref_rms = prof[3][1]
    best_k, best_rms = min(prof, key=lambda x: x[1])
    rise = max(e for _, e in prof) / ref_rms - 1.0      # 离开当前值后 RMS 最多升高多少
    gain = 1.0 - best_rms / ref_rms
    if gain >= 0.10:
        print(f"   → RMS 在 k1={best_k:+.3f} 处比当前值({dist[0]:+.3f})低 {gain:.0%}: "
              "当前畸变取值不对, 用出厂畸变(页面「求解」自动带上)")
    elif rise >= 0.25:
        print(f"   → 极小值就在当前值 {dist[0]:+.3f} 附近(偏到 ±0.15 会让 RMS 升高 {rise:.0%}): "
              "当前畸变取值可信")
    else:
        shift = _drift(X0, Z0, feed, obj.mean(axis=0), prof_X, eih, K, size)
        shift = max(shift[k].max() for k in names)
        print(f"   → 剖面很平(±0.15 内 RMS 最多只变 {rise:.0%}): 这批数据定不了畸变。若真实 k1 落在"
              f"这个范围,\n     物点坐标最多随之偏 {shift:.0f} mm —— 不能据此说畸变可忽略, "
              "必须带上出厂畸变(页面「求解」会带上)")

    # 去掉最差视图后重解, 看不确定度是否明显改善(是 → 该视图有系统问题)
    sub = [s for s in kept if s is not kept[worst]]
    r2 = solver.solve(sub, board, size, factory_K=K, factory_dist=dist, mount=mount)
    u2 = r2["uncertainty"]
    h1, h2 = solver.headline_mm(r) or float("nan"), solver.headline_mm(r2) or float("nan")
    print(f"\n7) 去掉最差视图(位姿 {kept[worst]['index']})后重解: "
          f"质量 {u2.get('quality')}, 定位不确定度 {h2:.2f} mm (原 {h1:.2f} mm)")


if __name__ == "__main__":
    main()
