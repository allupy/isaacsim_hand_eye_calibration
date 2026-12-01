import rclpy, time, os
from rclpy.node import Node
from sensor_msgs.msg import JointState
from franka_msgs.msg import FrankaRobotState

rclpy.init()
n = Node('probe3')
data = {}

def cb_js(msg):
    data.setdefault('merged_js', []).append(list(msg.position[:3]))

def cb_franka_js(msg):
    data.setdefault('franka_js', []).append(list(msg.position[:3]))

def cb_state(msg):
    data.setdefault('fci_mode', []).append(msg.robot_mode)
    data.setdefault('fci_q', []).append(list(msg.measured_joint_state.position[:3]))

n.create_subscription(JointState, '/joint_states', cb_js, 10)
n.create_subscription(JointState, '/franka/joint_states', cb_franka_js, 10)
n.create_subscription(FrankaRobotState, '/franka_robot_state_broadcaster/robot_state', cb_state, 10)

t0 = time.time()
while time.time() - t0 < 8:
    rclpy.spin_once(n, timeout_sec=0.1)

print("=== 8 秒采样结果 ===")
for k in ('franka_js', 'merged_js', 'fci_q'):
    v = data.get(k, [])
    if len(v) >= 2:
        moved = any(abs(a - b) > 1e-5 for a, b in zip(v[0], v[-1]))
        print(f"{k}: {len(v)}帧 首={v[0][0]:.4f} 末={v[-1][0]:.4f} -> {'在动' if moved else '冻结'}")
    else:
        print(f"{k}: 仅{len(v)}帧 (发现慢或无发布)")
print("fci_mode:", data.get('fci_mode', [])[:1], "(2=MOVE 5=USER_STOPPED 4=REFLEX)")
os._exit(0)
