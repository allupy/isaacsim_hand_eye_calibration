#!/usr/bin/env python3
# keyboard_control_simple.py
"""
最简单的键盘控制脚本
"""
import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import sys
import termios
import tty
import select
import math

class KeyboardControlSimple(Node):
    def __init__(self):
        super().__init__('keyboard_control_simple')
        
        # 创建发布者
        self.publisher = self.create_publisher(
            JointTrajectory,
            '/moveit_trajectory',
            10
        )
        
        # UR5关节
        self.joint_names = [
            'shoulder_pan_joint',
            'shoulder_lift_joint',
            'elbow_joint',
            'wrist_1_joint',
            'wrist_2_joint',
            'wrist_3_joint'
        ]
        
        # 初始关节位置
        self.positions = [0.0, -1.57, 0.0, -1.57, 0.0, 0.0]
        
        # 步长
        self.step = 0.1
        
        # 保存终端设置
        self.settings = termios.tcgetattr(sys.stdin)
        
        self.print_instructions()
    
    def print_instructions(self):
        print("\n" + "="*50)
        print("🎮 UR5键盘控制")
        print("="*50)
        print("1: 肩部旋转   +/-: 增加/减少")
        print("2: 肩部俯仰   +/-: 增加/减少")
        print("3: 肘部       +/-: 增加/减少")
        print("4: 手腕1      +/-: 增加/减少")
        print("5: 手腕2      +/-: 增加/减少")
        print("6: 手腕3      +/-: 增加/减少")
        print("h: 显示帮助")
        print("r: 重置位置")
        print("q: 退出")
        print("="*50)
    
    def get_key(self):
        """获取单个按键"""
        tty.setraw(sys.stdin.fileno())
        rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
        if rlist:
            key = sys.stdin.read(1)
        else:
            key = ''
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
        return key
    
    def send_command(self, duration=0.5):
        """发送关节命令"""
        msg = JointTrajectory()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.joint_names = self.joint_names
        
        point = JointTrajectoryPoint()
        point.positions = self.positions.copy()
        point.time_from_start.sec = int(duration)
        
        msg.points = [point]
        self.publisher.publish(msg)
        
        # 显示当前位置
        print(f"位置: {[f'{p:.2f}' for p in self.positions]}")
        print(f"角度: {[f'{math.degrees(p):.1f}°' for p in self.positions]}")
    
    def run(self):
        """主循环"""
        current_joint = 0
        
        try:
            while True:
                print(f"\n当前控制关节 {current_joint+1} ({self.joint_names[current_joint]})")
                print(f"当前值: {self.positions[current_joint]:.2f} rad "
                      f"({math.degrees(self.positions[current_joint]):.1f}°)")
                
                key = self.get_key()
                if not key:
                    continue
                
                key = key.lower()
                
                if key == 'q':
                    print("\n退出")
                    break
                
                elif key == 'h':
                    self.print_instructions()
                
                elif key == 'r':
                    # 重置
                    self.positions = [0.0, -1.57, 0.0,-1.57, 0.0, 0.0]
                    self.send_command(2.0)
                    print("已重置")
                
                elif key in '123456':
                    current_joint = int(key) - 1
                    print(f"切换到关节 {current_joint+1}")
                
                elif key == '+':
                    self.positions[current_joint] += self.step
                    self.send_command()
                
                elif key == '-':
                    self.positions[current_joint] -= self.step
                    self.send_command()
                
                # 处理ROS事件
                rclpy.spin_once(self, timeout_sec=0.01)
        
        except KeyboardInterrupt:
            print("\n用户中断")
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)

def main():
    rclpy.init()
    
    try:
        controller = KeyboardControlSimple()
        controller.run()
    except Exception as e:
        print(f"错误: {e}")
    finally:
        controller.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()