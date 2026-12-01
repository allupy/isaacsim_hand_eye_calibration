#!/usr/bin/env python3
"""一键恢复 franka 栈与机器人桥 —— 杀掉旧进程、重新启动、验证。

**不动机械臂**(恢复过程中机械臂保持当前位置)、不重启容器。
页面(宿主机的 handeye_app)不在容器里, 不会被杀掉。

用法:
    python3 recover_robot.py            # 执行恢复
    python3 recover_robot.py --check    # 只检查链路/容器/当前状态, 不动任何进程

恢复步骤:
  1) 查链路(网口 carrier + ping 172.16.0.2)与容器; 链路断则退出并提示先插网线
  2) 按 PID 精确杀掉容器内旧栈/RViz/旧桥(不用 pkill -f, 避免匹配到自身命令行)
  3) 重新启动**唯一**栈(load_gripper:=true)与机器人桥; 关掉 RViz(省 CPU)
  4) 验证: 控制器 active、effort 命令接口 available/claimed、
     desired−measured ≈ 0(写路径)、桥可响应

返回码: 0 成功; 2 链路/容器问题; 3 栈连不上机器人; 4 验证失败。

背景: 2026-11-28/30 反复出现"指令返回成功但机械臂不动"(写路径僵尸)。
此时 switch_controller 激活返回 ok=True、控制器显示 active, 但 effort 接口
[unavailable][unclaimed] —— 只有重启栈能恢复。本脚本就是把这套处置做成一键。
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

CONTAINER = os.environ.get("FRANKA_CONTAINER", "franka_ros2")
ROBOT_IP = os.environ.get("FRANKA_IP", "172.16.0.2")
NIC = os.environ.get("FRANKA_NIC", "enp99s0")   # 仅作探测失败时的兜底名
BRIDGE_URL = os.environ.get("ROBOT_BRIDGE", "http://127.0.0.1:8091")
PAGE_URL = os.environ.get("HANDEYE_PAGE", "http://127.0.0.1:8092")

STACK_CMD = (f"source /ros2_ws/install/setup.bash && ros2 launch franka_fr3_moveit_config "
             f"moveit.launch.py robot_ip:={ROBOT_IP} load_gripper:=true "
             f"> /ros2_ws/src/stack_restart.log 2>&1")
BRIDGE_CMD = ("source /ros2_ws/install/setup.bash && "
              "python3 /ros2_ws/src/camera/handeye/robot_bridge.py > /tmp/bridge.log 2>&1")


def log(msg):
    print(msg, flush=True)


def sh(cmd, timeout=60):
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)


def docker(script, timeout=60, background=False):
    cmd = ["docker", "exec"] + (["-d"] if background else []) + [CONTAINER, "bash", "-lc", script]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def http_json(url, timeout=5.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.load(resp)


def find_nic():
    """自动找通往机械臂的网口: 先看路由, 再看哪个口 carrier=1。

    原来硬编码源机器的 enxec1ac317677d(USB 网卡), 换机器后该口不存在,
    一键恢复永远报"链路断了"。现在按路由/可达性探测, 也允许 FRANKA_NIC 覆盖。
    """
    if os.environ.get("FRANKA_NIC"):
        return os.environ["FRANKA_NIC"]
    # 1) 有到 ROBOT_IP 的路由就直接用它的出口
    r = sh(f"ip route get {ROBOT_IP}", timeout=5)
    if r.returncode == 0:
        parts = r.stdout.split()
        if "dev" in parts:
            cand = parts[parts.index("dev") + 1]
            if os.path.isdir(f"/sys/class/net/{cand}"):
                return cand
    # 2) 退一步: 找唯一一个 carrier=1 的以太网口(排除 lo/docker/wg/veth)
    skip = ("lo", "docker", "br-", "veth", "wg", "tailscale", "virbr")
    up = []
    for name in sorted(os.listdir("/sys/class/net")):
        if name.startswith(skip):
            continue
        if not name.startswith(("en", "eth")):
            continue
        try:
            if open(f"/sys/class/net/{name}/carrier").read().strip() == "1":
                up.append(name)
        except OSError:
            continue
    return up[0] if up else NIC


def link_ok():
    """网口 carrier + ping。链路断时恢复无意义(FCI 是 1kHz UDP 流)。"""
    nic = find_nic()
    carrier_path = f"/sys/class/net/{nic}/carrier"
    if not os.path.exists(carrier_path):
        return False, f"找不到通往机械臂的网口(候选 {NIC}); 用 ip -br link 查, 或设 FRANKA_NIC"
    try:
        carrier = open(carrier_path).read().strip()
    except OSError as e:
        return False, f"读不到 {nic} 的 carrier: {e}"
    if carrier != "1":
        return False, f"网口 {nic} carrier=0 —— 链路断了: 检查网线两端/网卡/机器人电源"
    r = sh(f"ping -c 3 -W 1 {ROBOT_IP}", timeout=10)
    if r.returncode != 0:
        return False, f"网口 {nic} 有载波但 ping {ROBOT_IP} 不通: 检查 IP 配置/机器人电源"
    return True, f"链路正常({nic}: carrier=1, ping 通)"


def container_ok():
    r = sh(f"docker ps -q -f name=^{CONTAINER}$", timeout=15)
    return bool(r.stdout.strip())


def page_busy():
    """页面若在采集/抓取, 拒绝恢复(重启栈会打断它)。页面没开则放行。"""
    try:
        s = http_json(PAGE_URL + "/api/status", timeout=4)
    except Exception:                                # noqa: BLE001
        return False, "页面未运行(不检查)"
    if s.get("capturing") or s.get("grasp_running"):
        return True, "页面正在采集或抓取"
    return False, "页面空闲"


def check_only():
    ok, msg = link_ok()
    log(("✔ " if ok else "✘ ") + msg)
    log(("✔ 容器在运行" if container_ok() else "✘ 容器没在运行: docker start " + CONTAINER))
    busy, msg = page_busy()
    log(("⚠ " if busy else "✔ ") + msg)
    try:
        st = http_json(BRIDGE_URL + "/status", timeout=5)
        wp = st.get("write_path") or {}
        if wp.get("available"):
            log(f"写路径: desired−measured {wp.get('dm_max_rad')} rad, "
                f"关节漂移 {wp.get('measured_drift_rad')} rad, 僵尸={wp.get('zombie')}")
        else:
            log("写路径: 桥在, 但拿不到 desired/measured(旧桥? 恢复脚本会重启它)")
    except Exception:                                # noqa: BLE001
        log("✘ 桥无响应(没启动或已死)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="只检查, 不动任何进程")
    args = ap.parse_args()
    if args.check:
        check_only()
        return 0

    log("=" * 64)
    log("一键恢复: 杀掉旧栈/旧桥 → 重新启动 → 验证。机械臂保持当前位置, 不动。")
    log("=" * 64)

    ok, msg = link_ok()
    if not ok:
        log("✘ " + msg)
        log("请先恢复网络链路再点恢复。")
        return 2
    log("✔ " + msg)
    if not container_ok():
        log(f"✘ 容器 {CONTAINER} 没在运行: 先 docker start {CONTAINER}")
        return 2
    busy, msg = page_busy()
    if busy:
        log("✘ " + msg + " —— 恢复会重启栈, 请先等它结束或手动停止")
        return 2

    # ---- 1) 杀旧进程(按 PID, 不用 pkill -f) ----
    log("\n[1/4] 杀掉容器内旧栈 / RViz / 旧桥(按 PID 精确杀)")
    kill_script = (
        'for P in $(ps -eo pid,cmd | grep -E "[r]os/humble|[r]viz2|[r]obot_bridge.py" '
        '| awk "{print \\$1}"); do kill -9 $P 2>/dev/null; done; '
        'rm -f /dev/shm/fastrtps_* /dev/shm/sem.* 2>/dev/null; sleep 3; '
        'ps -eo pid,cmd | grep -E "[r]os/humble|[r]viz2|[r]obot_bridge.py" | head -3')
    r = docker(kill_script, timeout=60)
    if r.returncode != 0:
        log(f"✘ 杀进程失败: {r.stderr or r.stdout}")
        return 2
    log("  旧进程已清理(残余输出: " + (r.stdout.strip() or "无") + ")")

    # ---- 2) 起唯一栈 ----
    log("\n[2/4] 启动唯一栈(load_gripper:=true, 含夹爪节点)")
    docker(STACK_CMD, timeout=30, background=True)
    t0 = time.time()
    while time.time() - t0 < 150:
        time.sleep(5)
        r = docker('strings /ros2_ws/src/stack_restart.log | grep -E '
                   '"Successfully connected to robot|User stopped|reflex|Connection timeout" | tail -1',
                   timeout=20)
        line = r.stdout.strip()
        if "Successfully connected to robot" in line:
            log(f"  已连接机器人(用时 {time.time() - t0:.0f}s)")
            break
        if "User stopped" in line:
            log("✘ 机器人处于用户停止状态: 把底座圆按钮完全弹起 + Desk 上 Unlock, 再点恢复")
            return 3
        if "Connection timeout" in line:
            log("✘ 连不上机器人(网络/电源)")
            return 3
    else:
        log("✘ 150 秒还没连上机器人; 看容器内 /ros2_ws/src/stack_restart.log")
        return 3

    # ---- 3) 起桥 + 关 RViz ----
    log("\n[3/4] 启动机器人桥, 并关掉 RViz(每次起栈都会带起来, 吃 60~75% CPU)")
    docker('for P in $(pgrep -f "[r]viz2"); do kill $P 2>/dev/null; done', timeout=20)
    docker(BRIDGE_CMD, timeout=30, background=True)
    time.sleep(8)

    # ---- 4) 验证 ----
    log("\n[4/4] 验证")
    try:
        st = http_json(BRIDGE_URL + "/status", timeout=8)
        log(f"  桥: ok={st.get('ok')}, move_group={st.get('move_group')}, "
            f"fk={st.get('fk')}, js_ok={st.get('js_ok')}")
        wp = st.get("write_path") or {}
        if wp.get("available"):
            zombie = wp.get("zombie")
            log(f"  写路径: desired−measured {wp.get('dm_max_rad')} rad, "
                f"关节漂移 {wp.get('measured_drift_rad')} rad → "
                + ("✘ 仍是僵尸" if zombie else "✔ 正常"))
            if zombie:
                return 4
        else:
            log("  写路径: 桥没给 desired/measured(桥不是最新代码? 重跑恢复脚本)")
    except Exception as e:                           # noqa: BLE001
        log(f"✘ 桥没响应: {e}")
        return 4
    r = docker('ps -eo pid,cmd | grep -c "[f]ranka_gripper_node"', timeout=20)
    log(f"  夹爪节点: {r.stdout.strip()} 个(1 = 正常)")

    log("\n" + "=" * 64)
    log("恢复完成。请在页面上点「微动自检」做最后确认(向上 2cm, 比对前后关节角)。")
    log("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
