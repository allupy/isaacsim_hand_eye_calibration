#!/usr/bin/env python3
"""手眼标定机器人桥（容器内运行，HTTP JSON 服务）。

在容器内启动:
    docker exec -it franka_ros2 bash
    source /ros2_ws/install/setup.bash
    python3 /ros2_ws/src/camera/handeye/robot_bridge.py

或宿主机一条命令后台启动:
    docker exec -d franka_ros2 bash -lc \
      "source /ros2_ws/install/setup.bash && python3 /ros2_ws/src/camera/handeye/robot_bridge.py"

宿主机访问: http://127.0.0.1:8091 （容器是 host 网络）

前提: franka 栈已启动（franka.launch.py，含 move_group 与 ros2_control）。
本桥完全走 ROS 接口（/joint_states, /compute_fk, /move_action），
与栈共存、不抢唯一的 FCI 连接。控制模式复用 teleop.py 的已验证调用。

端点:
  GET  /status             健康: move_group/joint_states/FK 状态、当前关节
  GET  /state              当前 q, dq, TCP 位姿（/compute_fk 正解）
  POST /move/joints        {q:[7], vel}      关节目标（速度比例默认 0.2）
  POST /move/cartesian     {pos:[3], quat:[4 xyzw], vel}   笛卡尔目标
  POST /jog                {dx,dy,dz,droll,dpitch,dyaw}    微步进（基座系）
  POST /gripper            {cmd: open|grasp|homing, width?, speed?, force?}
                           夹爪遥控; grasp 用力控闭合(接触即停, 40N)
  POST /poses/generate     {pos, quat}       围绕基准生成 ~16 个标定位姿

安全: 速度比例钳制 [0.02, 0.25]; 关节目标钳制在 URDF 限位内;
笛卡尔单步位移 <= 0.25 m 且旋转 <= 60°; 同一时刻只执行一个运动。
"""
import json
import math
import os
import threading
import time
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rclpy
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (Constraints, JointConstraint, OrientationConstraint,
                             PositionConstraint)
from moveit_msgs.srv import GetPositionFK, GetCartesianPath
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from geometry_msgs.msg import PoseStamped
from line_timing import slow_trajectory
from franka_msgs.action import Move as GripperMove
from franka_msgs.action import Grasp as GripperGrasp
from franka_msgs.action import Homing as GripperHoming
from franka_msgs.msg import GraspEpsilon
from franka_msgs.msg import FrankaRobotState

PORT = int(os.environ.get("BRIDGE_PORT", "8091"))
JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]
BASE_FRAME = "fr3_link0"
MAX_VEL = 0.25
MOVE_TIMEOUT = 90.0            # 单次运动(规划+执行)超时
CART_MAX_DPOS = 0.25           # 单步笛卡尔安全限幅
CART_MAX_DROT_DEG = 100.0      # 回基准等合法大幅旋转(±20° 倾角采集后可达 ~72°); MoveIt 规划含碰撞检查
# franka_msgs/RobotMode: 0 OTHER, 1 IDLE, 2 MOVE, 3 GUIDING, 4 REFLEX,
#                        5 USER_STOPPED, 6 AUTOMATIC_ERROR_RECOVERY, 7 MANUAL_ERROR_RECOVERY
ROBOT_MODE_NAME = {0: "OTHER", 1: "IDLE", 2: "MOVE", 3: "GUIDING", 4: "REFLEX",
                   5: "USER_STOPPED", 6: "AUTO_RECOVERY", 7: "MANUAL_RECOVERY"}


# ---------------------------------------------------------------- 四元数工具（抄自 teleop.py）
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
    """两四元数夹角(度)。"""
    dot = max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))
    return math.degrees(2.0 * math.acos(abs(dot)))


# 标定位姿设计来自 calib_poses.py(与离线仿真 calib_design_study.py 共用)
from calib_poses import CURRENT as POSE_DESIGN
from calib_poses import compose_all


class BridgeNode(Node):
    """rclpy 节点: 状态订阅 + FK 服务 + MoveGroup action。由后台 executor 驱动。"""

    def __init__(self):
        super().__init__("handeye_bridge")
        self.q = None
        self.dq = None
        self.js_time = 0.0
        self.limits = {}
        self.tcp_link = "fr3_hand_tcp"
        self.lock = threading.Lock()
        self.busy = False
        # 当前活跃的 goal handle + 取消标志: /move/cancel 用它中止正在执行的轨迹。
        # 之前的 /api/grasp/cancel 只清目标, 已发出的运动照跑完(2026-12-01 修复)。
        self.active_gh = None
        self.cancel_requested = False
        self.robot_mode = None            # franka_msgs/RobotMode(见 ROBOT_MODE_NAME)
        self.robot_mode_time = 0.0
        # 控制器跟踪误差(error.positions = reference − measured)。注意不能用
        # franka 的 desired_joint_state(q_d): 本栈走 effort 接口, 纯力矩控制下
        # q_d 恒冻结在控制环启动姿态(2026-12-01 实测: 机械臂移到别处后差值恒
        # 1.127 rad, 导致每次运动都被误判"被挡住"而取消)。
        self.track_err = None             # [7] reference−measured, 来自控制器 state
        self.track_err_time = 0.0
        self.q_hist = []                  # [(t, q)] 近 4 秒, 判断关节是否真的在动
        self.create_subscription(JointState, "/joint_states", self._js_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(
            String, "/robot_description", self._urdf_cb,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # 机器人模式(直接来自 libfranka): 自检用 —— "User stopped"/REFLEX 时
        # 所有运动指令都会失败, 而关节状态照常流动, 从外面看毫无异常
        self.create_subscription(FrankaRobotState,
                                 "/franka_robot_state_broadcaster/robot_state",
                                 self._mode_cb, qos_profile_sensor_data)
        # 控制器跟踪误差: 判断"跟得准不准"/是否被挡住的可信来源
        self.create_subscription(JointTrajectoryControllerState,
                                 "/fr3_arm_controller/state",
                                 self._ctrl_state_cb, qos_profile_sensor_data)
        self.move_client = ActionClient(self, MoveGroup, "/move_action")
        self.fk_client = self.create_client(GetPositionFK, "/compute_fk")
        self.grip_move = ActionClient(self, GripperMove, "/franka_gripper/move")
        self.grip_grasp = ActionClient(self, GripperGrasp, "/franka_gripper/grasp")
        self.grip_home = ActionClient(self, GripperHoming, "/franka_gripper/homing")
        # 笛卡尔直线: GetCartesianPath 在笛卡尔空间插值出真正直线(非 OMPL 采样),
        # 再用 FollowJointTrajectory 执行。用于"竖直下降"这类需要直线的动作。
        self.cart_client = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.fjt_client = ActionClient(self, FollowJointTrajectory,
                                       "/fr3_arm_controller/follow_joint_trajectory")

    # ---- 订阅回调 ----
    def _mode_cb(self, msg):
        with self.lock:
            self.robot_mode = int(msg.robot_mode)
            self.robot_mode_time = time.time()
    def _ctrl_state_cb(self, msg):
        """控制器跟踪误差 reference−measured。这是本栈唯一可信的"跟得准不准"信号:
        effort 接口下 franka 的 q_d 不随指令变化, 不能用作判据。"""
        idx = {n: i for i, n in enumerate(msg.joint_names)}
        err = msg.error.positions
        with self.lock:
            if all(n in idx for n in JOINT_NAMES) and len(err) == len(msg.joint_names):
                self.track_err = [float(err[idx[n]]) for n in JOINT_NAMES]
            else:
                self.track_err = None
            self.track_err_time = time.time()
    def _urdf_cb(self, msg):
        if self.limits:
            return
        try:
            root = ET.fromstring(msg.data)
            for j in root.iter("joint"):
                lim = j.find("limit")
                if lim is not None and j.get("name") in JOINT_NAMES:
                    self.limits[j.get("name")] = (float(lim.get("lower")),
                                                  float(lim.get("upper")))
            links = {l.get("name") for l in root.iter("link")}
            if self.tcp_link not in links:
                self.tcp_link = "fr3_link8"
        except ET.ParseError:
            pass

    def _js_cb(self, msg):
        idx = {n: i for i, n in enumerate(msg.name)}
        if not all(n in idx for n in JOINT_NAMES):
            return
        with self.lock:
            self.q = [msg.position[idx[n]] for n in JOINT_NAMES]
            self.dq = ([msg.velocity[idx[n]] for n in JOINT_NAMES]
                       if msg.velocity else None)
            self.js_time = time.time()
            now = time.time()
            self.q_hist.append((now, list(self.q)))
            self.q_hist = [(t, qq) for t, qq in self.q_hist if t >= now - 4.0]

    def write_path_status(self):
        """只读的写路径判据: 控制器跟踪误差是否过大, 以及关节是否真的在动。

        正常: |reference−measured| <0.05 rad(实测空闲 ~0.007)。
        **误差大且关节不动 = 硬件不执行命令**。

        注意不能用 franka 的 desired_joint_state(q_d): 本栈走 effort 接口,
        q_d 恒冻结在控制环启动姿态, 差值不反映任何东西(2026-12-01 实测)。
        """
        with self.lock:
            err = self.track_err
            hist = list(self.q_hist)
            mode_age = (time.time() - self.robot_mode_time) if self.robot_mode_time else None
        out = {"available": False, "zombie": None}
        if err and len(err) == 7:
            out["available"] = True
            out["track_err_max_rad"] = round(max(abs(e) for e in err), 6)
            # 兼容旧字段名(页面/恢复脚本仍读 dm_max_rad)
            out["dm_max_rad"] = out["track_err_max_rad"]
        if len(hist) >= 2:
            out["measured_drift_rad"] = round(
                max(abs(a - b) for a, b in zip(hist[0][1], hist[-1][1])), 6)
        out["mode_age_s"] = round(mode_age, 2) if mode_age is not None else None
        if out.get("available") and "measured_drift_rad" in out:
            out["zombie"] = (out["track_err_max_rad"] > 0.05
                             and out["measured_drift_rad"] < 0.001)
        return out

    # ---- 异步调用封装（HTTP 线程发起, executor 线程完成, Event 通知）----
    def _wait_event(self, setup, timeout):
        done = threading.Event()
        box = {}

        def _cb(fut):
            try:
                box["res"] = fut.result()
            except Exception as e:                      # noqa: BLE001
                box["err"] = str(e)
            done.set()

        setup(_cb)
        if not done.wait(timeout):
            return None, "超时"
        if "err" in box:
            return None, box["err"]
        return box.get("res"), None

    def fk(self, q):
        """TCP 正解: 返回 (pos[3], quat[4]) 或 (None, err)。"""
        if not self.fk_client.wait_for_service(timeout_sec=2.0):
            return None, "FK 服务不可用(move_group 没起来?)"
        req = GetPositionFK.Request()
        req.header.frame_id = BASE_FRAME
        req.fk_link_names = [self.tcp_link]
        req.robot_state.joint_state.name = JOINT_NAMES
        req.robot_state.joint_state.position = list(q)
        resp, err = self._wait_event(lambda cb: self.fk_client.call_async(req).add_done_callback(cb), 5.0)
        if err:
            return None, err
        if resp is None or not resp.pose_stamped:
            return None, "FK 失败"
        pose = resp.pose_stamped[0].pose
        return ([pose.position.x, pose.position.y, pose.position.z],
                [pose.orientation.x, pose.orientation.y,
                 pose.orientation.z, pose.orientation.w]), None

    def move_line(self, pos, quat, vel=0.1, max_step=0.005):
        """笛卡尔直线运动: GetCartesianPath 插值出直线 -> FollowJointTrajectory 执行。

        与 OMPL 的 PositionConstraint+OrientationConstraint 规划不同: 那个在关节空间
        采样, 不保证笛卡尔直线(会先抬腕再下降); 这个在笛卡尔空间插值, 轨迹是直线。
        返回 (ok, msg)。
        """
        with self.lock:
            if self.busy:
                return False, "上一个运动还没结束"
            self.busy = True
        try:
            return self._execute_line(pos, quat, vel, max_step)
        finally:
            with self.lock:
                self.active_gh = None
                self.busy = False

    def _execute_line(self, pos, quat, vel, max_step):
        if not self.cart_client.wait_for_service(timeout_sec=3.0):
            return False, "compute_cartesian_path 服务不可用(move_group 没起来?)"
        req = GetCartesianPath.Request()
        req.group_name = "fr3_arm"
        req.header.frame_id = BASE_FRAME
        req.link_name = self.tcp_link
        req.start_state.is_diff = True
        req.max_step = float(max_step)          # 插值步长(m): 越小越精确但轨迹点越多
        req.jump_threshold = 0.0                # MoveIt relative jump filter disabled
        req.avoid_collisions = True
        wp = PoseStamped()
        wp.header.frame_id = BASE_FRAME
        wp.pose.position.x, wp.pose.position.y, wp.pose.position.z = [float(v) for v in pos]
        (wp.pose.orientation.x, wp.pose.orientation.y,
         wp.pose.orientation.z, wp.pose.orientation.w) = [float(v) for v in quat]
        req.waypoints = [wp.pose]
        resp, err = self._wait_event(lambda cb: self.cart_client.call_async(req).add_done_callback(cb), 15.0)
        if err:
            return False, f"笛卡尔路径规划失败: {err}"
        if resp is None or resp.error_code.val != 1 or not resp.fraction >= 1.0 - 1e-6:
            return False, f"直线规划未完成 (fraction={resp.fraction:.4f}, code={resp.error_code.val})" if resp else "无响应"
        if not resp.solution.joint_trajectory.points:
            return False, "规划出空轨迹"
        if not self.fjt_client.wait_for_server(timeout_sec=3.0):
            return False, "follow_joint_trajectory 服务不可用"
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = resp.solution.joint_trajectory
        slow_trajectory(goal.trajectory, vel)
        accepted_evt = threading.Event()
        gh_box = {}
        def _goal_cb(fut):
            try: gh_box["gh"] = fut.result()
            except Exception as e: gh_box["err"] = str(e)
            accepted_evt.set()
        self.fjt_client.send_goal_async(goal).add_done_callback(_goal_cb)
        if not accepted_evt.wait(10.0):
            return False, "发送轨迹目标超时"
        if "err" in gh_box:
            return False, f"轨迹目标被拒绝: {gh_box['err']}"
        gh = gh_box["gh"]
        if gh is None or not gh.accepted:
            return False, "轨迹目标被拒绝"
        res_evt = threading.Event()
        res_box = {}
        def _res_cb(f):
            try: res_box["res"] = f.result()
            except Exception as e: res_box["err"] = str(e)
            res_evt.set()
        gh.get_result_async().add_done_callback(_res_cb)
        with self.lock:
            self.active_gh = gh
            self.cancel_requested = False
        # 等待期间轮询取消标志(下降/抬升是最需要能中途叫停的动作)
        t0 = time.time()
        while not res_evt.wait(0.1):
            with self.lock:
                cancel = self.cancel_requested
            if cancel:
                try: gh.cancel_goal()
                except Exception: pass
                res_evt.wait(2.0)
                return False, "已被用户取消"
            if time.time() - t0 > MOVE_TIMEOUT:
                try: gh.cancel_goal()
                except Exception: pass
                return False, "直线轨迹执行超时(已取消)"
        with self.lock:
            self.active_gh = None
        if "err" in res_box:
            return False, f"轨迹执行异常: {res_box['err']}"
        res = res_box["res"]
        if res and res.result and res.result.error_code == 0:
            return True, "ok"
        return False, f"轨迹执行错误码 {res.result.error_code if res and res.result else '?'}"

    def run_move_goal(self, goal, timeout=MOVE_TIMEOUT):
        """执行 MoveGroup goal 到完成。返回 (ok, msg)。"""
        if self.busy:
            return False, "上一个运动还没结束"
        if not self.move_client.wait_for_server(timeout_sec=5.0):
            return False, "move_action 服务不可用(move_group 没起来?)"
        self.busy = True
        try:
            accepted_evt = threading.Event()
            gh_box = {}

            def _goal_cb(fut):
                try:
                    gh_box["gh"] = fut.result()
                except Exception as e:                  # noqa: BLE001
                    gh_box["err"] = str(e)
                accepted_evt.set()

            fut = self.move_client.send_goal_async(goal)
            fut.add_done_callback(_goal_cb)
            if not accepted_evt.wait(10.0):
                return False, "发送运动目标超时"
            if "err" in gh_box:
                return False, f"运动目标被拒绝: {gh_box['err']}"
            gh = gh_box["gh"]
            if gh is None or not gh.accepted:
                return False, "运动目标被 move_group 拒绝"
            with self.lock:
                self.active_gh = gh
                self.cancel_requested = False

            result_evt = threading.Event()
            res_box = {}

            def _res_cb(f):
                try:
                    res_box["res"] = f.result()
                except Exception as e:                  # noqa: BLE001
                    res_box["err"] = str(e)
                result_evt.set()

            gh.get_result_async().add_done_callback(_res_cb)
            # 执行期间做"被挡住就停"监测: 控制器跟踪误差持续 >0.15 rad
            # (约 8.6°)说明机械臂被物体/桌面挡住, 立即取消轨迹。这比等 Franka
            # 碰撞反射更早, 也不会把反射搞成写路径僵尸。
            # 误差取 /fr3_arm_controller/state 的 error.positions(reference−measured);
            # 不能用 franka q_d —— effort 接口下它冻结在启动姿态(见 _ctrl_state_cb)。
            t0 = time.time()
            stall_since = None
            while not result_evt.wait(0.1):
                if time.time() - t0 > timeout:
                    try:
                        gh.cancel_goal()
                    except Exception:                    # noqa: BLE001
                        pass
                    result_evt.wait(5.0)
                    return False, "运动执行超时(已发送取消; 若机械臂仍在动请 Desk 停止)"
                with self.lock:
                    terr = list(self.track_err) if self.track_err else None
                    terr_age = (time.time() - self.track_err_time) if self.track_err_time else None
                    cancel = self.cancel_requested
                if cancel:
                    try:
                        gh.cancel_goal()
                    except Exception:                    # noqa: BLE001
                        pass
                    result_evt.wait(2.0)
                    return False, "已被用户取消"
                if terr and len(terr) == 7 and terr_age is not None and terr_age < 1.0:
                    gap = max(abs(e) for e in terr)
                    if gap > 0.15:
                        if stall_since is None:
                            stall_since = time.time()
                        elif time.time() - stall_since > 0.25:
                            try:
                                gh.cancel_goal()
                            except Exception:            # noqa: BLE001
                                pass
                            return False, (f"检测到被挡住(跟踪误差 {gap:.2f} rad "
                                           "持续 0.25s), 已取消轨迹")
                    else:
                        stall_since = None
            if "err" in res_box:
                return False, f"运动执行异常: {res_box['err']}"
            res = res_box["res"]
            code = res.result.error_code.val if res and res.result else -1
            if code == 1:                                # MoveItErrorCodes.SUCCESS
                return True, "ok"
            return False, f"MoveIt 错误码 {code} (1=成功, 常见: -1 失败, -3 规划失败, 33102 无解)"
        finally:
            with self.lock:
                self.active_gh = None
                self.cancel_requested = False
            self.busy = False

    # ---- 夹爪遥控 ----
    def gripper(self, cmd, width=None, speed=0.08, force=40.0, timeout=25.0):
        """开爪/夹紧/归零。返回 (ok, msg)。闭合用 Grasp(带力控, 接触即停)。"""
        if cmd == "homing":
            if not self.grip_home.wait_for_server(timeout_sec=2.0):
                return False, "gripper homing 服务不可用"
            goal = GripperHoming.Goal()
            client = self.grip_home
        elif cmd == "open":
            if not self.grip_move.wait_for_server(timeout_sec=2.0):
                return False, "gripper move 服务不可用"
            goal = GripperMove.Goal()
            goal.width = float(width) if width is not None else 0.08
            goal.speed = float(speed)
            client = self.grip_move
        elif cmd == "grasp":
            if not self.grip_grasp.wait_for_server(timeout_sec=2.0):
                return False, "gripper grasp 服务不可用"
            goal = GripperGrasp.Goal()
            # 不估计目标宽度: 直接闭合力控到接触(触觉感知)。
            # width=0 = 目标最小宽度; epsilon.inner/outer=0.1 让"碰到物体即成功"。
            # 这样不需要知道物体多宽, 也不会因估计错误而夹坏/夹不住。
            goal.width = 0.0
            goal.speed = float(speed)
            goal.force = float(force)
            goal.epsilon.inner = 0.1          # 接触即停且判成功
            goal.epsilon.outer = 0.1
            client = self.grip_grasp
        else:
            return False, f"未知 cmd: {cmd}"

        accepted_evt = threading.Event()
        gh_box = {}

        def _goal_cb(fut):
            try:
                gh_box["gh"] = fut.result()
            except Exception as e:                  # noqa: BLE001
                gh_box["err"] = str(e)
            accepted_evt.set()

        fut = client.send_goal_async(goal)
        fut.add_done_callback(_goal_cb)
        if not accepted_evt.wait(10.0):
            return False, "发送夹爪目标超时"
        if "err" in gh_box:
            return False, f"夹爪目标被拒绝: {gh_box['err']}"
        gh = gh_box["gh"]
        if gh is None or not gh.accepted:
            return False, "夹爪目标被拒绝"

        res_evt = threading.Event()
        res_box = {}

        def _res_cb(f):
            try:
                res_box["res"] = f.result()
            except Exception as e:                  # noqa: BLE001
                res_box["err"] = str(e)
            res_evt.set()

        gh.get_result_async().add_done_callback(_res_cb)
        if not res_evt.wait(timeout):
            return False, "夹爪执行超时"
        if "err" in res_box:
            return False, f"夹爪执行异常: {res_box['err']}"
        res = res_box["res"]
        if res and res.result and res.result.success:
            return True, "ok"
        err = getattr(res.result, "error", "?") if res and res.result else "?"
        return False, f"夹爪动作失败 (error: {err})"

    # ---- goal 构造（复用 teleop.py 的已验证结构）----
    def joint_goal(self, q_target, vel):
        c = Constraints()
        for n, q in zip(JOINT_NAMES, q_target):
            lo, hi = self.limits.get(n, (-3.0, 3.0))
            q = max(lo + 0.02, min(hi - 0.02, q))
            jc = JointConstraint()
            jc.joint_name = n
            jc.position = q
            jc.tolerance_above = jc.tolerance_below = 0.01
            jc.weight = 1.0
            c.joint_constraints.append(jc)
        return self._wrap(c, vel)

    # 目标容差分层(调用方按用途显式传):
    #   抓取下降/闭合位: box 5mm / 0.05rad —— 抓 60mm 盒子时 8mm 的位置误差
    #   足以让手指怼在盒壁上; 悬停/过渡/标定采集: 10mm / 0.10rad, IK 好解
    TOL_GRASP = (0.005, 0.05)
    TOL_TRANSIT = (0.010, 0.10)

    def cart_goal(self, pos, quat, vel, box=None, tol_rot=None):
        """笛卡尔目标。box/tol_rot None 时用抓取级紧容差; 标定采集应显式传
        TOL_TRANSIT。求解端记录的是 FK 实际位姿, 标定目标容差放宽无精度代价,
        但抓取运动必须紧 —— TCP 停在哪, 手指就在哪。"""
        if box is None:
            box, tol_rot = self.TOL_GRASP
        elif tol_rot is None:
            tol_rot = self.TOL_GRASP[1]
        c = Constraints()
        pc = PositionConstraint()
        pc.header.frame_id = BASE_FRAME
        pc.link_name = self.tcp_link
        pc.target_point_offset.x = pc.target_point_offset.y = pc.target_point_offset.z = 0.0
        prim = SolidPrimitive()
        prim.type = SolidPrimitive.BOX
        prim.dimensions = [box, box, box]
        pc.constraint_region.primitives.append(prim)
        pp = PoseStamped()
        pp.header.frame_id = BASE_FRAME
        pp.pose.position.x, pp.pose.position.y, pp.pose.position.z = pos
        pp.pose.orientation.w = 1.0
        pc.constraint_region.primitive_poses.append(pp.pose)
        pc.weight = 1.0
        c.position_constraints.append(pc)
        oc = OrientationConstraint()
        oc.header.frame_id = BASE_FRAME
        oc.link_name = self.tcp_link
        oc.orientation.x, oc.orientation.y, oc.orientation.z, oc.orientation.w = quat
        oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = \
            oc.absolute_z_axis_tolerance = tol_rot
        oc.weight = 1.0
        c.orientation_constraints.append(oc)
        return self._wrap(c, vel)

    @staticmethod
    def _wrap(constraints, vel):
        goal = MoveGroup.Goal()
        goal.request.group_name = "fr3_arm"
        goal.request.num_planning_attempts = 5
        goal.request.allowed_planning_time = 5.0
        goal.request.max_velocity_scaling_factor = vel
        goal.request.max_acceleration_scaling_factor = vel
        goal.planning_options.plan_only = False
        goal.request.goal_constraints.append(constraints)
        return goal

    def state_dict(self):
        with self.lock:
            q, dq, js_time = self.q, self.dq, self.js_time
            mode, mode_t = self.robot_mode, self.robot_mode_time
        out = {
            "js_age": round(time.time() - js_time, 3) if js_time else None,
            "q": q, "dq": dq, "ee_link": self.tcp_link,
            "settled": bool(dq and max(abs(v) for v in dq) < 0.005),
            "robot_mode": mode,
            "robot_mode_name": ROBOT_MODE_NAME.get(mode, "UNKNOWN") if mode is not None else None,
            "robot_mode_age": round(time.time() - mode_t, 3) if mode_t else None,
            "write_path": self.write_path_status(),
        }
        if q:
            pq, err = self.fk(q)
            if pq:
                out["pos"], out["quat"] = pq
            else:
                out["fk_error"] = err
        return out


class Handler(BaseHTTPRequestHandler):
    node: BridgeNode = None      # 类属性注入

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n)) if n else {}

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        node = self.node
        if self.path == "/status":
            with node.lock:
                q = node.q
            self._json({
                "ok": q is not None,
                "move_group": node.move_client.wait_for_server(timeout_sec=0.5),
                "fk": node.fk_client.service_is_ready(),
                "js_ok": node.js_time and (time.time() - node.js_time) < 1.0,
                "busy": node.busy, "line_timing": "uniform-v1",
                "q": q,
                "ee_link": node.tcp_link,
                "write_path": node.write_path_status(),
            })
        elif self.path == "/state":
            self._json(node.state_dict())
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        node = self.node
        try:
            if self.path == "/move/joints":
                b = self._body()
                vel = min(max(float(b.get("vel", 0.2)), 0.02), MAX_VEL)
                ok, msg = node.run_move_goal(node.joint_goal(b["q"], vel))
                self._json({"ok": ok, "msg": msg})
            elif self.path == "/move/line":
                # 笛卡尔直线: 真正的直线插值(非 OMPL 采样), 用于竖直下降等需要直线的动作
                b = self._body()
                st = node.state_dict()
                if "pos" not in st:
                    self._json({"ok": False, "msg": st.get("fk_error", "FK 不可用")}, 400)
                    return
                d = math.dist(st["pos"], b["pos"])
                ang = quat_angle_between(st["quat"], b["quat"])
                if d > CART_MAX_DPOS or ang > CART_MAX_DROT_DEG:
                    self._json({"ok": False,
                                "msg": f"安全限幅拒绝: Δpos {d:.3f} m (>{CART_MAX_DPOS}) "
                                       f"或 Δrot {ang:.0f}° (>{CART_MAX_DROT_DEG}°)"}, 400)
                    return
                vel = min(max(float(b.get("vel", 0.1)), 0.02), MAX_VEL)
                ok, msg = node.move_line(b["pos"], b["quat"], vel,
                                         max_step=float(b.get("max_step", 0.005)))
                self._json({"ok": ok, "msg": msg})
            elif self.path == "/move/cartesian":
                b = self._body()
                st = node.state_dict()
                if "pos" not in st:
                    self._json({"ok": False, "msg": st.get("fk_error", "FK 不可用")}, 400)
                    return
                d = math.dist(st["pos"], b["pos"])
                ang = quat_angle_between(st["quat"], b["quat"])
                if d > CART_MAX_DPOS or ang > CART_MAX_DROT_DEG:
                    self._json({"ok": False,
                                "msg": f"安全限幅拒绝: Δpos {d:.3f} m (>{CART_MAX_DPOS}) "
                                       f"或 Δrot {ang:.0f}° (>{CART_MAX_DROT_DEG}°)"}, 400)
                    return
                vel = min(max(float(b.get("vel", 0.2)), 0.02), MAX_VEL)
                box = b.get("box")
                tol = b.get("tol_rot")
                ok, msg = node.run_move_goal(node.cart_goal(
                    b["pos"], b["quat"], vel,
                    box=None if box is None else float(box),
                    tol_rot=None if tol is None else float(tol)))
                self._json({"ok": ok, "msg": msg})
            elif self.path == "/move/cancel":
                # 中止正在执行的运动(MoveGroup 或直线轨迹)。从另一个 HTTP 线程
                # 置标志, 执行线程在下一个轮询点 cancel_goal 并返回"已被用户取消"。
                with node.lock:
                    node.cancel_requested = True
                    has_active = node.active_gh is not None
                self._json({"ok": True,
                            "msg": "已请求取消" + ("" if has_active else "(当前无执行中的运动)")})
            elif self.path == "/jog":
                b = self._body()
                st = node.state_dict()
                if "pos" not in st:
                    self._json({"ok": False, "msg": st.get("fk_error", "FK 不可用")}, 400)
                    return
                pos = list(st["pos"])
                quat = list(st["quat"])
                pos[0] += float(b.get("dx", 0.0))
                pos[1] += float(b.get("dy", 0.0))
                pos[2] += float(b.get("dz", 0.0))
                for axis, ang in (((1, 0, 0), b.get("droll", 0.0)),
                                  ((0, 1, 0), b.get("dpitch", 0.0)),
                                  ((0, 0, 1), b.get("dyaw", 0.0))):
                    if ang:
                        quat = quat_mul(quat_axis(axis, float(ang)), quat)
                vel = min(max(float(b.get("vel", 0.15)), 0.02), MAX_VEL)
                ok, msg = node.run_move_goal(node.cart_goal(pos, quat, vel, *node.TOL_TRANSIT))
                self._json({"ok": ok, "msg": msg})
            elif self.path == "/gripper":
                b = self._body()
                ok, msg = node.gripper(b.get("cmd", ""),
                                       width=b.get("width"),
                                       speed=float(b.get("speed", 0.08)),
                                       force=float(b.get("force", 40.0)))
                self._json({"ok": ok, "msg": msg})
            elif self.path == "/poses/generate":
                b = self._body()
                # 与 handeye_app 的本地生成、离线仿真共用 calib_poses.compose()。
                # App 现在在本地算位姿(位姿集随相机安装方式变化), 这一接口保留给脚本用;
                # 只认基座系平移的眼在手外位姿集。
                poses = compose_all(b["pos"], b["quat"], POSE_DESIGN, "base")
                self._json({"ok": True, "poses": poses,
                            "note": "先回基准位姿再逐个执行; 每个位姿后等 settled 再采图"})
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:                          # noqa: BLE001
            self._json({"ok": False, "msg": f"{type(e).__name__}: {e}"}, 500)

    def log_message(self, fmt, *args):
        print("[bridge]", fmt % args)


def main():
    rclpy.init()
    node = BridgeNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_t = threading.Thread(target=executor.spin, daemon=True)
    spin_t.start()

    Handler.node = node
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"handeye robot bridge 已启动: http://0.0.0.0:{PORT} "
          f"(宿主机 http://127.0.0.1:{PORT})")
    print(f"EE link: {node.tcp_link} (由 /robot_description 决定), 基座系: {BASE_FRAME}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
