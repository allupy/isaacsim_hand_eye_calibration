#!/usr/bin/env python3
"""离线端到端仿真后端 —— 不接相机、不接机器人, 让 handeye_app 的**真实代码**
(App 类 / HTTP 接口 / 页面) 在合成世界里把整个流程跑一遍。

用途:
  * test_app_offline.py: 无硬件回归(改 App / 求解器 / 位姿集之后必须全过)
  * python3 sim_backend.py --serve --mount eye_in_hand [--port 8099]
        起一个真的 Desk 页面(真 HTTP 服务 + 真 app_page.html), 在浏览器里把
        "记录基准 → 自动采集 → 求解 → 验证" 点一遍, 用来验收页面改动。

组成:
  SimCamera  继承 handeye_app.Camera, 只把"从 RealSense 取帧"换成"按当前机械臂
             位姿渲染标定板"(synth_handeye.render_view)。检测线程/叠加图/推流/
             取帧接口全是真 Camera 的代码, 所以接口永远和真机一致。
  SimBridge  替换 handeye_app.bridge_call, 接管 App 对 robot_bridge 的 HTTP 调用
             (/state /status /move/cartesian /jog /gripper …)。/move/cartesian
             复刻了真桥的安全限幅(单步 <= 0.25 m 且 <= 100°), 所以位姿集里要是有
             一步会被真桥拒绝, 这里同样会拒绝、同样会在采集日志里显示跳过。
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib_poses
import solver
import synth_handeye as sh

ROBOT_MODE_NAME_MOVE = "MOVE"
CART_MAX_DPOS = 0.25            # 与 robot_bridge.py 保持一致
CART_MAX_DROT_DEG = 100.0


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


# ---------------------------------------------------------------- 合成机器人
class SimBridge:
    """robot_bridge.py 的替身: 记一个 TCP 位姿当 FK 结果, 带运动耗时和安全限幅。

    fail_if(pos, quat) -> 原因或 None: 注入"目标无逆解"之类的运动失败。
    """

    def __init__(self, world, j7=0.2, motion_speed=0.12, ee_link="fr3_hand_tcp"):
        self.world = world
        self.ee_link = ee_link
        self.bTg = np.eye(4)
        self.bTg[:3, :3] = world.bTg_ref[:3, :3]
        self.bTg[:3, 3] = [0.15, -0.35, 0.45]         # 从一个远离基准的位姿出发
        self.q = [0.0, 0.2, 0.0, -1.9, 0.0, 2.1, j7]  # 假关节值(只有 j7 会被用到)
        self.motion_speed = motion_speed
        self.moving_until = 0.0
        self.js_time = time.time()
        self.busy = False
        self.gripper_cmd = None
        self.fail_if = None
        self.calls = []                              # [(method, path, body)]
        self.rejected = []                           # 被安全限幅拒绝的目标
        self.failed = []                               # fail_if 判定失败的目标
        self.lock = threading.Lock()

    # ---- 状态 ----
    def _moving(self):
        return time.time() < self.moving_until

    def state(self):
        moving = self._moving()
        with self.lock:
            T = self.bTg.copy()
        pos, quat = T[:3, 3].tolist(), sh.T_to_quat(T)
        return {"js_age": 0.01, "q": list(self.q),
                "dq": [0.05 if moving else 0.0] * 7, "ee_link": self.ee_link,
                "settled": not moving,
                "robot_mode": 2, "robot_mode_name": "MOVE" if moving else "IDLE",
                "robot_mode_age": 0.01, "pos": pos, "quat": quat}

    # ---- 运动 ----
    def _move(self, pos, quat):
        cur = self.state()
        T = sh.quat_to_T(pos, quat)
        d = math.dist(cur["pos"], list(pos))
        ang = sh.quat_angle_deg(cur["quat"], list(quat))
        if d > CART_MAX_DPOS or ang > CART_MAX_DROT_DEG:
            self.rejected.append({"pos": list(pos), "dpos": d, "drot": ang})
            return {"ok": False,
                    "msg": f"安全限幅拒绝: Δpos {d:.3f} m (>{CART_MAX_DPOS}) "
                           f"或 Δrot {ang:.0f}° (>{CART_MAX_DROT_DEG:.0f}°)"}
        if self.fail_if is not None:
            why = self.fail_if(list(pos), list(quat))
            if why:
                self.failed.append(list(pos))
                return {"ok": False, "msg": why}
        secs = max(0.05, d / self.motion_speed, math.radians(ang) / 0.6)
        with self.lock:
            self.bTg = T
        self.moving_until = time.time() + secs       # 运动期间 dq 非零(未静止)
        return {"ok": True, "msg": "ok"}

    def teleport(self, T):
        """直接摆到位姿(不走限幅/运动耗时), 给测试摆初始条件用。"""
        with self.lock:
            self.bTg = np.asarray(T, float).copy()
        self.moving_until = 0.0

    def goto(self, T):
        pos, quat = T[:3, 3].tolist(), sh.T_to_quat(T)
        return self._move(pos, quat)

    def wait_settled(self, timeout=30.0):
        t0 = time.time()
        while self._moving() and time.time() - t0 < timeout:
            time.sleep(0.05)

    # ---- handeye_app.bridge_call 的返回约定: (响应 dict 或 None, 错误串或 None) ----
    def handle(self, base, method, path, body=None, timeout=10.0):
        """签名与 handeye_app.bridge_call 一致(首参是桥的 base URL, 这里忽略)。"""
        self.calls.append((method, path, body))
        try:
            if method == "GET" and path == "/state":
                return self.state(), None
            if method == "GET" and path == "/status":
                return {"ok": True, "move_group": True, "fk": True, "js_ok": True,
                        "busy": self.busy, "q": list(self.q), "ee_link": self.ee_link}, None
            if method == "POST" and path == "/move/cartesian":
                return self._move(body["pos"], body["quat"]), None
            if method == "POST" and path == "/jog":
                st = self.state()
                pos = list(st["pos"])
                pos[0] += float(body.get("dx", 0.0))
                pos[1] += float(body.get("dy", 0.0))
                pos[2] += float(body.get("dz", 0.0))
                quat = list(st["quat"])
                for axis, ang in (((1, 0, 0), body.get("droll", 0.0)),
                                  ((0, 1, 0), body.get("dpitch", 0.0)),
                                  ((0, 0, 1), body.get("dyaw", 0.0))):
                    if ang:
                        quat = quat_mul(quat_axis(axis, float(ang)), quat)
                return self._move(pos, quat), None
            if method == "POST" and path == "/move/joints":
                return {"ok": True, "msg": "ok"}, None
            if method == "POST" and path == "/gripper":
                self.gripper_cmd = body.get("cmd")
                return {"ok": True, "msg": "ok"}, None
            if method == "POST" and path == "/poses/generate":
                # 真桥的这一支只认基座系平移的眼在手外位姿集
                return {"ok": True, "poses": calib_poses.compose_all(
                    body["pos"], body["quat"], calib_poses.POSES_V2, "base")}, None, None
            return None, f"HTTP 404"
        except Exception as e:                       # noqa: BLE001
            return {"ok": False, "msg": f"{type(e).__name__}: {e}"}, None

    def install(self, app_module):
        app_module.bridge_call = self.handle


# ---------------------------------------------------------------- 合成相机
def make_sim_camera(app_module, world, bridge, fps=15.0):
    """handeye_app.Camera 的子类: 采集线程改为按当前位姿渲染。"""
    W, H = world.image_size

    class SimCamera(app_module.Camera):
        def __init__(self):
            super().__init__(W, H, W, H, fps, world.board, serial="SIM")
            self.world, self.sim_bridge = world, bridge
            self.render_ms = 0.0
            self._last_key = None

        def _run(self):
            # 真Camera._run 在这里连 RealSense; 仿真直接给出"出厂内参"
            self.factory_K = self.world.K.copy()
            self.factory_dist = self.world.dist.copy()
            self.info = {"name": f"SimCamera({self.world.mount})", "serial": "SIM",
                         "firmware": "sim", "depth_scale": 0.001,
                         "resolution": f"{self.width}x{self.height}"}
            with self.lock:
                self.error = None
            period = 1.0 / fps
            while not self._stop.is_set():
                t0 = time.time()
                with self.sim_bridge.lock:
                    bTg = self.sim_bridge.bTg.copy()
                key = bTg.tobytes()
                if key != self._last_key:            # 位姿变了才重新渲染(35ms/帧)
                    t1 = time.time()
                    c, d = self.world.render(bTg)
                    self.render_ms = (time.time() - t1) * 1000.0
                    self._last_key = key
                with self.lock:
                    self.color_raw, self.depth_raw = c, d
                    self.frame_id += 1
                    ds = d[::4, ::4].astype(np.float32) * 0.001
                    valid = ds[ds > 0]
                    self.stats = {"ts": time.time(),
                                  "depth_valid_pct": round(100.0 * valid.size / ds.size, 1),
                                  "depth_center_m": round(float(ds[ds.shape[0] // 2,
                                                                           ds.shape[1] // 2]), 3)}
                time.sleep(max(0.0, period - (time.time() - t0)))

    return SimCamera()


def make_world(mount, seed=0, distance=0.45):
    """给端到端仿真用的合成世界(D435I@1080p 的内参; 安装方式随机化模拟"不知道怎么装")。"""
    import calib_design_study as study
    board = solver.load_board()
    K = study.K
    rng = np.random.default_rng(seed)
    kw = study.random_mount(rng) if mount == "eye_in_hand" else {}
    return sh.SynthWorld(mount, board, K, (study.W, study.H), distance=distance,
                         rng=rng, **kw)


def build(app_module, mount, seed=0, distance=0.45, j7=0.2):
    """组装 (App, SimBridge, SimCamera, world)。调用方负责 camera.start()。"""
    world = make_world(mount, seed=seed, distance=distance)
    bridge = SimBridge(world, j7=j7)
    bridge.install(app_module)
    cam = make_sim_camera(app_module, world, bridge)
    return world, bridge, cam


def serve(mount="eye_in_hand", port=8099, seed=0, distance=0.45, layout=None):
    """用真 HTTP 服务 + 真页面起一个仿真 Desk(给浏览器验收用)。不返回。

    仿真数据只写临时目录(不传 layout 时), 绝不写进真实的 result/ 与 data*/。
    另有一个仿真专用接口 POST /api/sim/teleport_to_reference: 把合成机器人直接
    摆到基准位姿(真机上这一步是人用 jog 摆的)。
    """
    import tempfile
    import handeye_app
    if layout is None:
        tmp = tempfile.mkdtemp(prefix=f"handeye_sim_{mount}_")
        layout = {"data": os.path.join(tmp, "data"), "result": os.path.join(tmp, "result.json")}
    world, bridge, cam = build(handeye_app, mount, seed=seed, distance=distance)
    cam.start()
    app = handeye_app.App(cam, "http://sim-bridge", no_sam=True, mount=mount,
                          layout=layout)
    # 自检里的"栈进程"检查会去 docker exec 真容器; 仿真里直接给一个健康的假结果
    handeye_app.App._stack_procs = staticmethod(
        lambda: {"control": 1, "move_group": 1, "rviz": 0})
    handeye_app.Handler.app = app

    class SimHandler(handeye_app.Handler):
        def do_POST(self):
            if self.path == "/api/sim/teleport_to_reference":
                bridge.teleport(world.bTg_ref)
                self._json({"ok": True, "msg": "合成机器人已摆到基准位姿"})
                return
            super().do_POST()

    server = handeye_app.ThreadingHTTPServer(("127.0.0.1", port), SimHandler)
    x = world.X_true
    print(f"仿真 Desk [{mount}]: http://127.0.0.1:{port}")
    print(f"  真值({'gTc 相机在TCP系' if mount == 'eye_in_hand' else 'bTc 相机在基座系'}): "
          f"位置 [{', '.join(f'{v:+.4f}' for v in x[:3, 3])}] m, 板距 {distance} m")
    print(f"  结果文件 {app.result_path}  采样目录 {app.data_dir}")
    print("  页面上走: 记录基准位姿 → 开始自动采集 → 开始求解 → 点画面验证")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        server.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serve", action="store_true", help="起 HTTP 服务(否则只自检)")
    ap.add_argument("--mount", choices=sorted(calib_poses.MOUNTS), default="eye_in_hand")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--distance", type=float, default=0.45)
    args = ap.parse_args()
    if not args.serve:
        sys.exit(__doc__)
    serve(args.mount, args.port, args.seed, args.distance)
