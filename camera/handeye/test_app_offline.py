#!/usr/bin/env python3
"""handeye_app 的离线端到端回归 —— 不接相机、不接机器人、不进容器。

用 sim_backend 把**真的** App 类接到合成相机和合成机器人上, 按页面的顺序走一遍:
    记录基准 → 自动采集 → 求解 → 验证 → HTTP 接口 → 重启后恢复
眼在手外 / 眼在手上两种安装方式都跑。断言的是整条链路的结果: 解出的相机位姿对得上
真值、验证点的基座坐标对得上、位姿集每一步都能被桥的限幅放行、注入的运动失败会被
跳过而不中断、文件落在该落的地方。

改 handeye_app.py / solver.py / calib_poses.py / synth_handeye.py 之后都要跑:
    python3 test_app_offline.py            # 约 1~2 分钟
"""
import json
import math
import os
import shutil
import tempfile
import threading
import time
import urllib.request

import cv2
import numpy as np

import calib_poses
import handeye_app
import sim_backend as sim
import solver
import synth_handeye as sh

# 让仿真跑得快(这些常量都是调用时才读, 所以改模块属性即可生效)
handeye_app.SETTLE_GRACE = 0.05
handeye_app.FRAME_GAP = 0.02
# 自检里的"栈进程"检查会 docker exec 真容器; 测试里给一个健康的假结果
handeye_app.App._stack_procs = staticmethod(lambda: {"control": 1, "move_group": 1, "rviz": 0})


def check(ok, what):
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    return bool(ok)


def http(base, method, path, body=None, timeout=60.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method)
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def wait_frames(cam, timeout=15.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cam.get_frame()[0] is not None and cam.detect.get("ts"):
            return True
        time.sleep(0.1)
    return False


def pixel_of(world, bTg, corner_id):
    """板角点 corner_id 在位姿 bTg 这一帧里的像素, 以及它在基座系里的真值。"""
    ids, uv = world.observe(bTg)
    assert corner_id in ids, "测试角点不在画面内"
    uv_c, _ = world.project(world.cam_Tt(bTg))
    if world.mount == "eye_in_hand":
        p_base = (world.Z_true @ np.append(world.obj[corner_id], 1.0))[:3]
    else:
        Xc = (world.cam_Tt(bTg) @ np.append(world.obj[corner_id], 1.0))[:3]
        p_base = (world.X_true @ np.append(Xc, 1.0))[:3]
    return uv_c[corner_id], p_base


def run_mount(mount, root, seed=0):
    design, frame = calib_poses.design_for(mount)
    eih = mount == "eye_in_hand"
    ok = True
    tmp = os.path.join(root, mount)
    layout = {"data": os.path.join(tmp, "data"), "result": os.path.join(tmp, "result.json")}
    world, bridge, cam = sim.build(handeye_app, mount, seed=seed)
    saved_call = handeye_app.bridge_call
    server = None
    try:
        cam.start()
        app = handeye_app.App(cam, "http://sim-bridge", no_sam=True, mount=mount,
                              layout=layout)
        ok &= check(app.mount == mount and app.result is None and app.ref is None,
                    f"[{mount}] 启动: 未标定、无基准; 采样目录 {os.path.basename(app.data_dir)}")
        ok &= check(wait_frames(cam), f"[{mount}] 合成相机出图 + 检测线程在跑")

        # ---- 1) 基准位姿 ----
        ok1, msg1, _ = app.record_reference()
        if eih:
            ok &= check(not ok1 and ("角点" in msg1 or "偏离" in msg1),
                        f"[{mount}] 板没对正时拒绝记录基准: {msg1[:46]}")
        else:
            ok &= check(ok1, "[eye_to_hand] 眼在手外不附加检查(与以前一致), 任意位姿可记录")
        bridge.teleport(world.bTg_ref)                # 真机上由人 jog 过来; 这里直接摆到位
        time.sleep(0.6)                              # 等检测线程刷新一帧
        ok1, msg1, info = app.record_reference()
        ok &= check(ok1 and "warn" not in info, f"[{mount}] 对正后记录基准: {msg1 or json.dumps(info, ensure_ascii=False)}")
        if eih:
            ok &= check(info.get("corners") == 24 and 0.2 < info.get("board_dist_m", 0) < 0.7,
                        f"[{mount}] 基准检查信息: 角点 {info.get('corners')}/24, 板距 {info.get('board_dist_m')} m")
            ok &= check(os.path.exists(os.path.join(layout["data"], "last_reference.json")),
                        "[eye_in_hand] 基准位姿落在自己的目录里(不碰眼在手外的 data/)")

        # ---- 2) 自动采集(注入一个"目标无逆解"的运动失败) ----
        bad = calib_poses.compose(app.ref["pos"], app.ref["quat"], design[2], frame)
        bad_key = np.round(np.r_[bad["pos"], bad["quat"]], 9).tobytes()
        bridge.fail_if = lambda pos, quat: ("MoveIt 错误码 -6 (注入: 模拟无逆解)"
                                            if np.round(np.r_[pos, quat], 9).tobytes() == bad_key else None)
        t0 = time.time()
        app._run_capture()
        dt = time.time() - t0
        n = len(app.samples)
        logs = "\n".join(app.capture_log)
        ok &= check(n >= len(design) - 5 and len(bridge.rejected) == 0,
                    f"[{mount}] 采集 {n} 个有效样本 / {len(design)} 个位姿, 用时 {dt:.0f}s; "
                    f"被桥限幅拒绝的步数 {len(bridge.rejected)}(必须为 0)")
        ok &= check(all(s["index"] != 2 for s in app.samples) and len(bridge.failed) == 1
                    and any(s["index"] > 2 for s in app.samples),
                    f"[{mount}] 注入「无逆解」的第 3 个位姿被跳过(桥记录到 {len(bridge.failed)} 个此类目标), 之后的位姿照常采集")
        # 每个样本记的 bTg 就是设计里对应那个位姿(本地 compose 与采集走的是同一条路)
        worst = 0.0
        for s in app.samples:
            p = calib_poses.compose(app.ref["pos"], app.ref["quat"], design[s["index"]], frame)
            worst = max(worst, float(np.abs(sh.quat_to_T(p["pos"], p["quat"])
                                            - np.asarray(s["bTg"])).max()))
        ok &= check(worst < 1e-6, f"[{mount}] 样本里的机器人位姿 == 设计位姿 (最大差 {worst:.1e})")
        bridge.wait_settled()
        ok &= check(any("采集结束, 回基准位姿" in l for l in app.capture_log)
                    and bool(app.ref) and math.dist(bridge.state()["pos"], app.ref["pos"]) < 1e-6,
                    f"[{mount}] 采集结束回到基准位姿")
        with open(os.path.join(app.session, "samples.json")) as f:
            meta = json.load(f)
        ok &= check(meta.get("mount") == mount and (meta.get("camera") or {}).get("factory_K")
                    and meta.get("ee_link") == "fr3_hand_tcp"
                    and len(meta.get("design", {}).get("entries", [])) == len(design),
                    f"[{mount}] samples.json 记了 mount / 相机内参 / TCP 连杆 / 位姿集")
        n_img = len([f for f in os.listdir(os.path.join(app.session, "images")) if f.endswith(".png")])
        ok &= check(n_img == n and all(s.get("depth_file") for s in app.samples),
                    f"[{mount}] 每个样本落了图 + 深度 ({n_img} 张)")

        # ---- 3) 求解 ----
        result, err = app.do_solve()
        ok &= check(err is None and result is not None, f"[{mount}] 求解: {err or 'ok'}")
        cam_T = np.asarray(solver.cam_T(result), float)
        dt_, da_ = solver.T_pos_deg(cam_T, world.X_true)
        tol_m, tol_deg = (1.5e-3, 0.15) if eih else (3e-3, 0.3)
        ok &= check(dt_ < tol_m and da_ < tol_deg,
                    f"[{mount}] {'gTc' if eih else 'bTc'} 真值误差 {dt_ * 1000:.3f} mm / {da_:.4f}° "
                    f"(门限 {tol_m * 1000:.1f} mm / {tol_deg}°)")
        u = result["uncertainty"]
        ok &= check(u.get("quality") in ("good", "fair") and solver.headline_mm(result) is not None,
                    f"[{mount}] 质量 {u.get('quality')}, 定位不确定度 ±{solver.headline_mm(result):.2f} mm, "
                    f"残差 {result['residuals_mm']['mean']:.2f} mm, 内参 {result['intrinsics']['source']}")
        if eih:
            dbc = np.linalg.norm(np.asarray(u["board_center_base"])
                                 - (world.Z_true @ np.append(world.obj.mean(axis=0), 1.0))[:3])
            ok &= check(dbc < 2e-3 and "bTc" not in result,
                        f"[eye_in_hand] 解出的板中心(基座系)与真值差 {dbc * 1000:.2f} mm; 结果只含 gTc/bTt")
        ok &= check(os.path.exists(layout["result"]) and result.get("camera", {}).get("serial") == "SIM",
                    f"[{mount}] 结果写到 {os.path.relpath(layout['result'], root)} 并带相机身份")

        # ---- 4) 验证: 点画面上的板角点 -> 基座坐标 ----
        bridge.wait_settled()
        uv, p_true = pixel_of(world, world.bTg_ref, 13)
        out, err = app.verify_point(float(uv[0]), float(uv[1]))
        e1 = np.linalg.norm(np.asarray(out["base_m"]) - p_true) if out else 9.0
        ok &= check(err is None and e1 < 2e-3,
                    f"[{mount}] 验证: 点角点13 -> 基座 {out and out['base_m']}, 真值 {np.round(p_true, 4).tolist()}, "
                    f"差 {e1 * 1000:.2f} mm")
        if eih:
            ok &= check("tcp_m" in out, f"[eye_in_hand] 验证同时给出 TCP 系坐标 {out['tcp_m']}")
            # 换一个位姿看同一个点: 基座坐标必须一致(腕部相机标定的核心检验)
            p30 = calib_poses.compose(app.ref["pos"], app.ref["quat"],
                                      (0, 0, 30, (0.00, 0.00, 0.00)), frame)
            other = sh.quat_to_T(p30["pos"], p30["quat"])
            bridge.goto(other)
            bridge.wait_settled()
            uv2, p2 = pixel_of(world, other, 13)
            out2, err2 = app.verify_point(float(uv2[0]), float(uv2[1]))
            e2 = np.linalg.norm(np.asarray(out2["base_m"]) - p2) if out2 else 9.0
            ok &= check(err2 is None and e2 < 2e-3,
                        f"[eye_in_hand] 偏航 30° 的位姿再看同一个点: 基座 {out2 and out2['base_m']}, 差 {e2 * 1000:.2f} mm")
            bridge.moving_until = time.time() + 2.0
            out3, err3 = app.verify_point(float(uv2[0]), float(uv2[1]))
            ok &= check(out3 is None and "静止" in (err3 or ""), f"[eye_in_hand] 机械臂在动时拒绝换算: {err3}")
            bridge.wait_settled()

        # ---- 5) HTTP 接口 + 页面 ----
        handeye_app.Handler.app = app
        server = handeye_app.ThreadingHTTPServer(("127.0.0.1", 0), handeye_app.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        st = http(base, "GET", "/api/status")
        ok &= check(st["mount"] == mount and st["calibrated"] and st["samples"] == n
                    and st["capture_scope"]["n"] == len(design) and st["result_path"],
                    f"[{mount}] /api/status: mount={st['mount']}, 标注={st['mount_label']}, "
                    f"范围「{st['capture_scope']['text']}」")
        rs = http(base, "GET", "/api/result")["summary"]
        ok &= check(rs["cam_T_name"] == ("gTc" if eih else "bTc")
                    and np.allclose(rs["cam_T"], cam_T) and rs["tcp_link"] == "fr3_hand_tcp"
                    and (("bTc" in rs) is (not eih)),
                    f"[{mount}] /api/result: 通用键 cam_T({rs['cam_T_name']}); 旧键 bTc {'保留' if not eih else '不出现'}")
        page = urllib.request.urlopen(base + "/", timeout=10).read().decode()
        ok &= check("badge_mount" in page and "applyMountText" in page and "cam_T_name" in page,
                    f"[{mount}] 页面已按安装方式改造")
        hv = http(base, "GET", "/api/health")
        cal_ok = [c for c in hv["checks"] if c["name"] == "标定"][0]["ok"]
        ok &= check(cal_ok and [c for c in hv["checks"] if c["name"] == "相机"][0]["ok"],
                    f"[{mount}] /api/health: 相机/标定两项为 ok")
        ok &= check("recovering" in st and st["recovering"] is False
                    and any(c["name"] == "写路径" for c in hv["checks"]),
                    f"[{mount}] 新增: /api/status 有 recovering 字段, 自检含「写路径」项")
        # 忙时拒绝恢复 —— 守卫在拉起恢复脚本之前, 所以不会真的动栈
        class _FakeBusy:
            @staticmethod
            def is_alive():
                return True
        saved_capture = app.capture
        app.capture = _FakeBusy()
        try:
            rj = http(base, "POST", "/api/recover")
            ok &= check(not rj.get("ok") and "采集" in (rj.get("msg") or ""),
                        f"[{mount}] 采集中点恢复被拒绝: {rj.get('msg')}")
        except urllib.error.HTTPError as e:
            body = json.load(e)
            ok &= check(e.code == 409 and not body.get("ok"),
                        f"[{mount}] 采集中点恢复返回 409 + ok=false({body.get('msg')})")
        finally:
            app.capture = saved_capture
        vr = http(base, "POST", "/api/verify", {"u": float(uv[0]), "v": float(uv[1])})
        ok &= check(vr["ok"] and "base_m" in vr, "[{}] POST /api/verify".format(mount))
        rf = http(base, "POST", "/api/reference")
        ok &= check(rf["ok"] and "check" in rf, "[{}] POST /api/reference".format(mount))
        with urllib.request.urlopen(base + "/stream/color", timeout=10) as resp:
            head = resp.read(200)
        j0 = head.find(b"\xff\xd8")
        ok &= check(head.startswith(b"--frame") and j0 > 0, f"[{mount}] /stream/color MJPEG 流在推帧")
        server.shutdown()
        server.server_close()

        # ---- 6) 重启后恢复 + 放错目录的结果不被加载 ----
        app2 = handeye_app.App(cam, "http://sim-bridge", no_sam=True, mount=mount, layout=layout)
        ok &= check(app2.result is not None and app2.ref is not None and len(app2.samples) == n,
                    f"[{mount}] 重启: 结果/基准/样本({len(app2.samples)}) 都恢复")
        other = "eye_to_hand" if eih else "eye_in_hand"
        os.makedirs(os.path.join(root, "mixed", "result"), exist_ok=True)
        app3 = handeye_app.App(cam, "http://sim-bridge", no_sam=True, mount=other,
                               layout={"data": os.path.join(root, "mixed", "data"),
                                       "result": layout["result"]})
        ok &= check(app3.result is None,
                    f"[{mount}] 把它的结果文件放到 {other} 的位置: 不加载(两种安装方式的结果不混用)")
    finally:
        if server:
            server.shutdown()
            server.server_close()
        cam.stop()
        handeye_app.bridge_call = saved_call
    return ok


def main():
    root = tempfile.mkdtemp(prefix="handeye_e2e_")
    print(f"临时目录 {root}\n")
    ok = True
    t0 = time.time()
    try:
        ok &= run_mount("eye_in_hand", root, seed=0)
        print()
        ok &= run_mount("eye_to_hand", root, seed=0)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n(耗时 {time.time() - t0:.0f} s)")
    print("全部通过 ✔" if ok else "存在失败项 ✘")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
