#!/usr/bin/env python3
"""calib_poses.py 自测 —— 位姿合成公式与采集位姿设计的运动范围约束。

  1. compose() 与 robot_bridge.py 里 /poses/generate 的原始内联公式逐位一致
     (App 改为本地生成位姿后, 机器人走的路径必须和以前完全相同);
  2. synth_handeye.pose_matrix (矩阵版) 与 compose() (四元数版) 一致 ——
     离线仿真/单测用的位姿就是真机会走的位姿;
  3. 每套位姿设计: 相邻位姿(含回基准)的相对运动不超过桥的安全限幅
     (单步 <=0.25 m 且 <=100°, 否则真机上会被"安全限幅拒绝"而白白跳过);
  4. 工具系平移的含义: 基准位姿工具 z 朝下时, (0,0,+0.08) 让 TCP 向下走 8cm。

用法:  python3 test_calib_poses.py
"""
import math

import numpy as np

import calib_poses
import synth_handeye as sh

# ---- robot_bridge.py 里的四元数工具, 原样抄来当参照 ----
def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz]


def quat_axis(axis, ang):
    s = math.sin(ang / 2)
    return [axis[0] * s, axis[1] * s, axis[2] * s, math.cos(ang / 2)]


def quat_angle_between(a, b):
    dot = max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))
    return math.degrees(2.0 * math.acos(abs(dot)))


def bridge_original(pos0, quat0, design):
    """robot_bridge.py /poses/generate 改用 compose() 之前的内联实现(逐字保留)。"""
    poses = []
    for tx, ty, yaw, off in design:
        qd = quat_mul(quat_mul(quat_axis((0, 0, 1), math.radians(yaw)),
                               quat_axis((0, 1, 0), math.radians(ty))),
                      quat_axis((1, 0, 0), math.radians(tx)))
        quat = quat_mul(quat0, qd)
        p = [pos0[0] + off[0], pos0[1] + off[1], pos0[2] + off[2]]
        poses.append({"pos": p, "quat": quat, "tilt": [tx, ty],
                      "yaw": yaw, "offset": off})
    return poses


def random_pose(rng):
    T = sh.T_of(sh.rot([0, 0, 1], rng.uniform(0, 360))
                @ sh.rot([0, 1, 0], rng.uniform(-90, 90))
                @ sh.rot([1, 0, 0], rng.uniform(-160, 160)),
                rng.uniform(-0.4, 0.6, 3))
    q = sh.T_to_quat(T)
    return T[:3, 3].tolist(), q


def check(ok, what):
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    return bool(ok)


def main():
    rng = np.random.default_rng(5)
    ok = True

    print("1) compose() vs robot_bridge 原始内联公式 (基座系平移)")
    worst_pos = worst_quat = 0.0
    for design in (calib_poses.POSES_V1, calib_poses.POSES_V2):
        for _ in range(20):
            pos0, quat0 = random_pose(rng)
            for a, b in zip(calib_poses.compose_all(pos0, quat0, design, "base"),
                            bridge_original(pos0, quat0, design)):
                worst_pos = max(worst_pos, max(abs(x - y) for x, y in zip(a["pos"], b["pos"])))
                worst_quat = max(worst_quat, max(abs(x - y) for x, y in zip(a["quat"], b["quat"])))
    ok &= check(worst_pos < 1e-12 and worst_quat < 1e-12,
                f"V1/V2 × 20 个随机基准位姿: pos 最大差 {worst_pos:.1e}, quat 最大差 {worst_quat:.1e}")

    print("2) compose() (四元数) vs synth_handeye.pose_matrix (矩阵) —— 仿真位姿 = 真机位姿")
    board = __import__("solver").load_board()
    K = np.array([[1355.9, 0, 979.5], [0, 1355.4, 592.1], [0, 0, 1.0]])
    worst = 0.0
    for mount, m in calib_poses.MOUNTS.items():
        design, frame = m["design"], m["offset_frame"]
        world = sh.SynthWorld(mount, board, K, (1920, 1080))
        for entry in design:
            p = calib_poses.compose(world.bTg_ref[:3, 3].tolist(),
                                    sh.T_to_quat(world.bTg_ref), entry, frame)
            T = sh.quat_to_T(p["pos"], p["quat"])
            worst = max(worst, float(np.abs(T - world.pose_matrix(entry, frame)).max()))
    ok &= check(worst < 1e-9, f"全部设计的全部条目: 4x4 最大差 {worst:.1e}")

    print("3) 相邻位姿的相对运动 <= 桥的安全限幅 (0.25 m / 100°)")
    for name, design in (("V1", calib_poses.POSES_V1), ("V2", calib_poses.POSES_V2),
                         ("EIH", calib_poses.POSES_EIH)):
        pos0, quat0 = random_pose(rng)
        poses = calib_poses.compose_all(pos0, quat0, design, "base")
        ref = {"pos": pos0, "quat": quat0}
        worst_rot = worst_dpos = 0.0
        worst_at = None
        seq = [ref] + poses + [ref]
        for i in range(len(seq) - 1):
            rot = quat_angle_between(seq[i]["quat"], seq[i + 1]["quat"])
            dpos = math.dist(seq[i]["pos"], seq[i + 1]["pos"])
            if rot > worst_rot:
                worst_rot, worst_at = rot, i
            worst_dpos = max(worst_dpos, dpos)
        # 桥的限幅是"严格大于 100° 才拒"; 设计上留 5° 余量, 不让任何一步卡在限幅上
        # (V2 曾有 +50°→-50° 偏航相邻的一步, 恰为 100°, 真机基准位姿下算出
        #  100.00000000000003° 而被拒)
        ok &= check(worst_rot <= 95.0 and worst_dpos <= 0.25,
                    f"{name} ({len(design)} 位姿): 最大相对旋转 {worst_rot:.2f}° "
                    f"(第 {worst_at} 步, 要求 <=95°), 最大相对平移 {worst_dpos:.3f} m")

    print("4) 工具系平移的含义")
    # 工具 z 朝下的基准位姿: R = Rx(180°) => quat (1,0,0,0)
    down = calib_poses.compose([0.4, 0.0, 0.4], [1, 0, 0, 0], (0, 0, 0, (0, 0, 0.08)), "tool")
    base = calib_poses.compose([0.4, 0.0, 0.4], [1, 0, 0, 0], (0, 0, 0, (0, 0, 0.08)), "base")
    ok &= check(abs(down["pos"][2] - 0.32) < 1e-12 and abs(base["pos"][2] - 0.48) < 1e-12
                and down["quat"] == [1, 0, 0, 0],
                f"工具系 (0,0,+0.08): z 0.40 -> {down['pos'][2]:.2f} (朝板推近); "
                f"基座系: z -> {base['pos'][2]:.2f}")

    print("5) design_for / design_scope")
    design, frame = calib_poses.design_for("eye_in_hand")
    scope = calib_poses.design_scope(design)
    try:
        calib_poses.design_for("wrist")
        raised = False
    except ValueError:
        raised = True
    ok &= check(frame == "tool" and len(design) >= 32 and raised
                and scope["tilt_deg"] == 20 and scope["yaw_deg"] == 60
                and abs(scope["offset_m"] - 0.08) < 1e-9 and scope["n"] == len(design),
                f"眼在手上: {scope['n']} 位姿, {scope['text']}; 未知 mount 报错 = {raised}")

    print()
    print("全部通过 ✔" if ok else "存在失败项 ✘")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
