#!/usr/bin/env python3
"""标定采集位姿的蒙特卡洛设计研究（不需要机器人和相机）。

用几何模型模拟采集: 对某套位姿设计, 加角点噪声生成样本 -> solver.solve ->
衡量**真实定位误差**, 多随机种子取统计, 对比不同设计, 给出有依据的采集方案。

眼在手外(默认): 用真实几何(当前 bTc、板在 TCP 的位姿、出厂内参、基准位姿),
    衡量桌面抓取区测试点的定位误差。
    python3 calib_design_study.py [每设计种子数, 默认 6]
眼在手上: 没有真机结果可用, 用参数化几何 —— 相机刚性装在 TCP 上(偏置/倾角/
    滚转每个种子随机, 模拟"不知道相机怎么装"), 板平放桌面, 相机在给定板距正对
    板中心。板部分出界的视图按 synth_handeye 的可见性模型只保留能检出的角点
    (该模型与真实 CharucoDetector 对拍过)。
    python3 calib_design_study.py [种子数] --mount eye_in_hand [--loo] [--only-full]
    --loo 额外算留一法自评(慢 8 倍左右), 用来看"自评漂移"和"真实误差"的比例,
    据此定 solver.EIH_GOOD_MM / EIH_FAIR_MM。

注: 仿真假设机器人 FK 精确、内参=出厂值、无畸变、角点噪声高斯; 真实误差会更大,
但各设计之间的相对优劣可信。
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib_poses
import solver
import synth_handeye as sh

HERE = os.path.dirname(os.path.abspath(__file__))
K = np.array([[1355.9, 0, 979.5], [0, 1355.4, 592.1], [0, 0, 1.0]])
DIST = np.zeros(5)
W, H = 1920, 1080

# 桌面抓取区的测试点(基座系, m)
TEST_POINTS = {
    "盒子处(0.40,-0.28)": [0.40, -0.28, 0.05],
    "(0.50,-0.15)": [0.50, -0.15, 0.03],
    "(0.55, 0.05)": [0.55, 0.05, 0.03],
    "(0.35,-0.35)": [0.35, -0.35, 0.08],
}


def quat_to_T(pos, quat):
    x, y, z, w = quat
    T = np.eye(4)
    T[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T[:3, 3] = pos
    return T


def rot_xyz(tx, ty, tz):
    cx, sx = math.cos(math.radians(tx)), math.sin(math.radians(tx))
    cy, sy = math.cos(math.radians(ty)), math.sin(math.radians(ty))
    cz, sz = math.cos(math.radians(tz)), math.sin(math.radians(tz))
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def load_geometry():
    res = solver.load_result(os.path.join(HERE, "result", "calibration.json"))
    bTc = np.asarray(res["bTc"], float)
    gTt = np.asarray(res["gTt"], float)
    with open(os.path.join(HERE, "data", "last_reference.json")) as f:
        ref = json.load(f)
    bTg_ref = quat_to_T(ref["pos"], ref["quat"])
    return bTc, gTt, bTg_ref


def make_samples(design, bTc_true, gTt_true, bTg_ref, obj, ids, rng, sigma_px,
                 ref_shift=(0, 0, 0)):
    cTb = solver.T_inv(bTc_true)
    shift = np.eye(4)
    shift[:3, 3] = ref_shift
    bTg_ref = shift @ bTg_ref
    samples, skipped = [], 0
    for tx, ty, yaw, off in design:
        dT = np.eye(4)
        dT[:3, :3] = rot_xyz(tx, ty, yaw)
        offT = np.eye(4)
        offT[:3, 3] = off
        bTg = offT @ bTg_ref @ dT
        rvec, tvec = solver.rotvec_from_T(cTb @ bTg @ gTt_true)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, DIST)
        uv = proj.reshape(-1, 2)
        if (uv[:, 0] < 40).any() or (uv[:, 0] > W - 40).any() \
                or (uv[:, 1] < 40).any() or (uv[:, 1] > H - 40).any():
            skipped += 1
            continue
        samples.append({"bTg": bTg.tolist(), "ids": ids.tolist(),
                        "corners": (uv + rng.normal(0, sigma_px, uv.shape)).tolist()})
    return samples, skipped


def errs_at_tests(bTc_est, bTc_true):
    cTb = solver.T_inv(bTc_true)
    out = []
    for p in TEST_POINTS.values():
        pc = cTb @ np.append(p, 1.0)
        pb = (bTc_est @ pc)[:3]
        out.append(np.linalg.norm(pb - np.asarray(p)) * 1000.0)
    return out


def evaluate(name, design, geo, board, seeds, sigma_px, ref_shift=(0, 0, 0)):
    bTc_true, gTt_true, bTg_ref = geo
    obj = solver.board_objpoints(board)
    ids = np.arange(len(obj))
    all_err, spreads, ns, skips = [], [], [], []
    for s in range(seeds):
        rng = np.random.default_rng(100 + s)
        samples, sk = make_samples(design, bTc_true, gTt_true, bTg_ref, obj, ids,
                                   rng, sigma_px, ref_shift)
        if len(samples) < 6:
            continue
        try:
            r = solver.solve(samples, board, (W, H), factory_K=K, factory_dist=DIST)
        except RuntimeError:
            continue
        all_err.append(errs_at_tests(np.asarray(r["bTc"]), bTc_true))
        u = r["uncertainty"]
        spreads.append(u.get("spread_max_mm", {}).get("below_30cm", np.nan))
        ns.append(r["samples_used"])
        skips.append(sk)
    if not all_err:
        print(f"{name:34s} 全部种子失败")
        return
    e = np.asarray(all_err)
    print(f"{name:34s} 有效样本 {np.mean(ns):4.1f} (视野外 {np.mean(skips):3.1f}) | "
          f"抓取区真实误差: 均值 {e.mean():5.1f} mm, 最差 {e.max():5.1f} mm | "
          f"自评漂移 {np.nanmean(spreads):5.1f} mm")


def study_eye_to_hand(seeds):
    board = solver.load_board()
    geo = load_geometry()
    print(f"每设计 {seeds} 个种子; 测试点 {len(TEST_POINTS)} 个(桌面抓取区)\n")

    v1, v2 = calib_poses.POSES_V1, calib_poses.POSES_V2
    only20 = [p for p in v2 if abs(p[0]) <= 20 and abs(p[1]) <= 20]
    no_dist = [p for p in v2 if abs(p[3][0]) < 0.05]
    no_yaw = [p for p in v2 if abs(p[2]) < 1]
    first16 = v2[:16]

    for sigma in (0.5, 1.0):
        print(f"--- 角点噪声 σ={sigma}px ---")
        evaluate("V1 首次标定(±20°/±5cm)", v1, geo, board, seeds, sigma)
        evaluate("V2 完整(32位姿)", v2, geo, board, seeds, sigma)
        evaluate("V2 去掉大倾角(仅≤20°)", only20, geo, board, seeds, sigma)
        evaluate("V2 去掉远近平移", no_dist, geo, board, seeds, sigma)
        evaluate("V2 去掉偏航", no_yaw, geo, board, seeds, sigma)
        evaluate("V2 仅前16个", first16, geo, board, seeds, sigma)
        print()
    print("--- 基准位姿下移 20cm(板更靠近桌面抓取区), σ=0.5px ---")
    evaluate("V1 基准下移20cm", v1, geo, board, seeds, 0.5, (0, 0, -0.20))
    evaluate("V2 基准下移20cm", v2, geo, board, seeds, 0.5, (0, 0, -0.20))
    print("\n注: 仿真假设机器人 FK 精确、内参=出厂值、无畸变、角点噪声高斯; "
          "真实误差会更大, 但各设计之间的相对优劣可信。")


# ---------------------------------------------------------------- 眼在手上
# 两种可能的腕部相机: 外部那台 D435I 挪到腕上, 或近距的 D405
EIH_CAMERAS = {
    "D435I@1920x1080": (K, (W, H)),
    "D405@1280x800": (np.array([[670.0, 0, 640.0], [0, 670.0, 400.0], [0, 0, 1.0]]),
                      (1280, 800)),
}
EIH_DISTANCES = (0.25, 0.35, 0.50)          # 相机到板的距离(基准位姿)
EIH_NOISES = (0.3, 1.0)                     # 角点噪声 σ(px)


def eih_designs():
    full = calib_poses.POSES_EIH
    zero = (0.00, 0.00, 0.00)
    return [
        ("EIH 完整", full),
        ("EIH 去掉±20°倾角", [e for e in full if abs(e[0]) <= 10 and abs(e[1]) <= 10]),
        ("EIH 去掉偏航", [e for e in full if e[2] == 0]),
        ("EIH 去掉远近变化", [e for e in full if e[3][2] == 0]),
        ("EIH 只绕TCP旋转(不平移)", [e for e in full if e[3] == zero]),
        ("EIH 倾角×1.5(至±30°)", [(round(e[0] * 1.5), round(e[1] * 1.5), e[2], e[3])
                                  for e in full]),
        ("EIH 仅两个环形(17位姿)", full[:17]),
    ]


def random_mount(rng):
    """不知道相机怎么装: 原点在 TCP 后上方几 cm、光轴相对工具 z 偏 ±15°、滚转任意。"""
    return dict(cam_offset=(rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05),
                            rng.uniform(-0.12, -0.02)),
                cam_tilt_deg=(rng.uniform(-15, 15), rng.uniform(-15, 15)),
                cam_roll_deg=rng.uniform(0, 360), board_yaw_deg=rng.uniform(0, 360))


def eih_errors(world, r, pts_h):
    gTc = np.asarray(r["gTc"], float)
    dt, da = solver.T_pos_deg(gTc, world.X_true)
    diff = (gTc @ pts_h.T).T[:, :3] - (world.X_true @ pts_h.T).T[:, :3]
    return dt * 1000.0, da, float(np.linalg.norm(diff, axis=1).max()) * 1000.0


def evaluate_eih(name, design, board, Kc, size, distance, seeds, sigma, loo):
    pts = np.vstack(list(solver._eih_test_points(Kc, size).values()))
    pts_h = np.column_stack([pts, np.ones(len(pts))])
    rows, spreads, ns, skips, fac = [], [], [], [], 0
    for s in range(seeds):
        rng = np.random.default_rng(1000 + s)
        world = sh.SynthWorld("eye_in_hand", board, Kc, size, distance=distance,
                              rng=rng, **random_mount(rng))
        samples, sk = world.make_samples(design, "tool", sigma_px=sigma)
        try:
            r = solver.solve(samples, board, size, factory_K=Kc, factory_dist=DIST,
                             mount="eye_in_hand", uncertainty=loo)
        except RuntimeError:
            continue
        rows.append(eih_errors(world, r, pts_h))
        ns.append(len(samples))
        skips.append(len(sk))
        fac += r["intrinsics"]["source"] == "factory"
        if loo:
            sp = r["uncertainty"].get("spread_max_mm") or {}
            spreads.append(max(sp.values()) if sp else np.nan)
    if not rows:
        print(f"{name:26s} 全部种子失败")
        return
    e = np.asarray(rows)                      # 列: gTc 位置(mm), 旋转(°), 点位最差(mm)
    line = (f"{name:26s} 有效 {np.mean(ns):4.1f} (跳过 {np.mean(skips):3.1f}) | "
            f"gTc 位置 {e[:, 0].mean():6.3f}/{e[:, 0].max():6.3f} mm, "
            f"旋转 {e[:, 1].mean():6.4f}/{e[:, 1].max():6.4f}° | "
            f"点位 {e[:, 2].mean():6.3f}/{e[:, 2].max():6.3f} mm")
    if loo:
        sp = np.asarray(spreads)
        line += (f" | 自评漂移 {np.nanmean(sp):6.3f} mm (真实/自评 中位 "
                 f"{np.nanmedian(e[:, 2] / sp):4.1f}×)")
    print(line + f" | 出厂内参 {fac}/{len(rows)}")


def study_eye_in_hand(seeds, loo, only_full):
    board = solver.load_board()
    designs = eih_designs()
    if only_full:
        designs = designs[:1]
    print(f"眼在手上: 每格 {seeds} 个种子(相机安装偏置/倾角/滚转每个种子随机); "
          f"留一法 {'开' if loo else '关'}\n")
    for cam_name, (Kc, size) in EIH_CAMERAS.items():
        for d in EIH_DISTANCES:
            for sigma in EIH_NOISES:
                print(f"--- {cam_name}, 板距 {d:.2f} m, 角点噪声 σ={sigma}px ---")
                for name, design in designs:
                    evaluate_eih(name, design, board, Kc, size, d, seeds, sigma, loo)
                print()
    print("gTc 位置/旋转 = 相机相对 TCP 位姿的真值误差; 点位 = 相机系里光轴上 20/35/50cm "
          "及画幅四角的测试点经 gTc 映射后的最大误差(与机械臂位姿无关)。\n"
          "注: 仿真假设 FK 精确、内参=出厂值、无畸变、角点噪声高斯; 真实误差会更大, "
          "但各设计之间的相对优劣可信。")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seeds", nargs="?", type=int, default=6)
    ap.add_argument("--mount", choices=solver.MOUNTS, default="eye_to_hand")
    ap.add_argument("--loo", action="store_true",
                    help="眼在手上: 同时算留一法自评(慢约 8 倍)")
    ap.add_argument("--only-full", action="store_true",
                    help="眼在手上: 只评估完整位姿集")
    args = ap.parse_args()
    t0 = time.time()
    if args.mount == "eye_to_hand":
        study_eye_to_hand(args.seeds)
    else:
        study_eye_in_hand(args.seeds, args.loo, args.only_full)
    print(f"\n(耗时 {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
