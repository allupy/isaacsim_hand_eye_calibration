#!/usr/bin/env python3
"""
手眼标定数据采集器
只负责采集图像和机器人位姿，不进行计算
"""
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import tf2_ros
import time
import os
import math
import json
from datetime import datetime

class SimpleDataCollector(Node):
    def __init__(self):
        super().__init__('simple_data_collector')
        
        # 初始化
        self.bridge = CvBridge()
        self.cv_image = None
        self.camera_info = None
        
        # TF相关
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        
        # 坐标系配置
        self.ee_frame = 'wrist_3_link'  # 末端执行器坐标系
        self.base_frame = 'base_link'   # 机器人基座标系
        
        # 棋盘格参数
        self.pattern_size = (6, 10)  # 棋盘格内角点数量
        
        # 数据存储
        self.captured_data = []  # 存储所有采集的数据
        self.capture_count = 0
        
        # 创建输出目录
        self.current_dir = os.path.dirname(os.path.abspath(__file__))
        #self.output_dir = os.path.join(current_dir, "hand_eye_data")  
        self.create_output_directory()
        
        # 订阅话题
        self.image_sub = self.create_subscription(
            Image, '/rgb', self.image_callback, 10)
        
        self.camera_info_sub = self.create_subscription(
            CameraInfo, '/camera_info', self.camera_info_callback, 10)
        
        # 创建显示窗口
        cv2.namedWindow('Camera View', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Camera View', 800, 600)
        
        # 显示使用说明
        self.display_instructions()
    
    def create_output_directory(self):
        """创建输出目录（在当前文件目录下）"""
        # 主目录就在当前Python文件所在目录
        self.base_dir = self.current_dir
        
        # 创建带时间戳的子目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.data_dir = os.path.join(self.base_dir, f"handeye_data_{timestamp}")
        self.images_dir = os.path.join(self.data_dir, "images")
        
        # 创建目录
        os.makedirs(self.images_dir, exist_ok=True)
        
        # 数据文件路径
        self.data_file = os.path.join(self.data_dir, "captured_data.json")
        
        self.get_logger().info(f"数据保存路径: {self.data_dir}")
        print(f"[系统] 数据将保存到: {self.data_dir}")
    
    def display_instructions(self):
        """显示使用说明"""
        print("\n" + "="*60)
        print("手眼标定数据采集器")
        print("="*60)
        print("功能: 只采集图像和机器人位姿，不进行计算")
        print(f"数据保存: {self.data_dir}")
        print("\n快捷键:")
        print("  s - 拍照并记录机器人位姿")
        print("  d - 检测当前图像的棋盘格")
        print("  l - 显示已采集的数据")
        print("  w - 保存数据到文件")
        print("  q - 退出程序")
        print("\n注意: 确保每个位姿都能清晰看到棋盘格")
        print("="*60 + "\n")
    
    def quaternion_to_euler(self, x, y, z, w):
        """四元数转欧拉角"""
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)
        
        sinp = 2.0 * (w * y - z * x)
        if abs(sinp) >= 1.0:
            pitch = math.copysign(math.pi / 2.0, sinp)
        else:
            pitch = math.asin(sinp)
        
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        
        return roll, pitch, yaw
    
    def get_robot_pose(self):
        """
        获取机器人末端执行器位姿
        机械臂末端坐标系相对于基坐标系的旋转矩阵和平移向量
        """
        try:
            # 获取TF变换
            transform = self.tf_buffer.lookup_transform(
                self.base_frame,
                self.ee_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=1.0)
            )
            
            t = transform.transform.translation
            r = transform.transform.rotation
            
            # 转换为欧拉角
            roll, pitch, yaw = self.quaternion_to_euler(r.x, r.y, r.z, r.w)
            
            return True, {
                'position': [float(t.x), float(t.y), float(t.z)],
                'orientation_quat': [float(r.x), float(r.y), float(r.z), float(r.w)],
                'orientation_euler': [
                    float(math.degrees(roll)),
                    float(math.degrees(pitch)), 
                    float(math.degrees(yaw))
                ],
                'base_frame': self.base_frame,
                'ee_frame': self.ee_frame
            }
            
        except Exception as e:
            self.get_logger().error(f"获取机器人位姿失败: {e}")
            return False, None
    
    def image_callback(self, msg):
        """图像回调函数"""
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f"图像转换失败: {e}")
    
    def camera_info_callback(self, msg):
        """相机信息回调函数"""
        self.camera_info = msg
    
    def detect_chessboard(self, image):
        """检测棋盘格（仅用于显示）"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, self.pattern_size, None)
        
        if ret:
            # 亚像素精确化
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            
            # 在原图上绘制
            display_img = image.copy()
            cv2.drawChessboardCorners(display_img, self.pattern_size, corners_refined, ret)
            cv2.putText(display_img, "Chessboard Detected", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            return display_img
        
        return image
    
    def capture_data(self):
        """采集数据：图像 + 机器人位姿"""
        if self.cv_image is None:
            self.get_logger().warn("没有图像")
            return False
        
        if self.camera_info is None:
            self.get_logger().warn("没有相机信息")
            return False
        
        
        # 生成唯一ID和时间戳
        timestamp = int(time.time() * 1000)
        image_filename = f"image_{timestamp}.jpg"
        image_path = os.path.join(self.images_dir, image_filename)
        
        # 保存图像
        cv2.imwrite(image_path, self.cv_image)

        # 获取机器人位姿
        success, robot_pose = self.get_robot_pose()
        if not success:
            self.get_logger().warn("无法获取机器人位姿")
            return False
        
        # 准备数据点
        data_point = {
            'id': self.capture_count + 1,
            'timestamp': timestamp,
            'image_filename': image_filename,
            'image_path': image_path,
            'image_size': {
                'height': int(self.cv_image.shape[0]),
                'width': int(self.cv_image.shape[1]),
                'channels': int(self.cv_image.shape[2])
            },
            
            # 机器人位姿
            'robot_pose': robot_pose,
            
            # 相机参数
            'camera_matrix': np.array(self.camera_info.k).reshape(3, 3).tolist(),
            'distortion_coeffs': [float(d) for d in self.camera_info.d]  # 转换为Python列表
        }
        
        # 保存到内存
        self.captured_data.append(data_point)
        self.capture_count += 1
        
        # 显示采集信息
        self.display_capture_info(data_point)
        
        return True
    
    def display_capture_info(self, data_point):
        """显示采集信息"""
        pos = data_point['robot_pose']['position']
        euler = data_point['robot_pose']['orientation_euler']
        
        print(f"\n[数据点 #{data_point['id']}]")
        print(f"  图像: {data_point['image_filename']}")
        print(f"  位置: [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}] m")
        print(f"  姿态: [{euler[0]:.2f}, {euler[1]:.2f}, {euler[2]:.2f}] deg")
        print(f"  总采集: {self.capture_count} 个点")
    
    def list_captured_data(self):
        """显示已采集的数据"""
        if self.capture_count == 0:
            print("\n[信息] 还没有采集任何数据")
            return
        
        print(f"\n[已采集 {self.capture_count} 个数据点]")
        for i, data in enumerate(self.captured_data):
            pos = data['robot_pose']['position']
            print(f"  #{i+1}: {data['image_filename']} - [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
    
    def save_data_to_file(self):
        """保存数据到JSON文件"""
        if self.capture_count == 0:
            self.get_logger().warn("没有数据可保存")
            return
        
        try:
            # 准备保存的数据
            save_data = {
                'metadata': {
                    'collection_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'total_points': self.capture_count,
                    'base_frame': self.base_frame,
                    'ee_frame': self.ee_frame
                },
                'data_points': self.captured_data
            }
            
            # 保存到JSON文件
            with open(self.data_file, 'w') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False)
            
            print(f"\n[保存完成] 数据已保存到: {self.data_file}")
            print(f"  共保存 {self.capture_count} 个数据点")
            print(f"  图像保存在: {self.images_dir}")
            
        except Exception as e:
            self.get_logger().error(f"保存数据失败: {e}")
    
    def display_live_feed(self):
        """显示实时图像"""
        if self.cv_image is None:
            return
        
        # 检测棋盘格
        display_img = self.detect_chessboard(self.cv_image.copy())
        
        # 添加状态信息
        cv2.putText(display_img, f"Captured: {self.capture_count}", 
                   (10, display_img.shape[0] - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.putText(display_img, "Press 's' to capture, 'q' to quit", 
                   (10, display_img.shape[0] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Camera View', display_img)
    
    def process_keyboard(self):
        """处理键盘输入"""
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            return False
        elif key == ord('s'):
            self.capture_data()
        elif key == ord('d'):
            if self.cv_image is not None:
                # 检测棋盘格但不保存
                display_img = self.detect_chessboard(self.cv_image.copy())
                cv2.imshow('Camera View', display_img)
                print("[检测] 棋盘格检测完成")
        elif key == ord('l'):
            self.list_captured_data()
        elif key == ord('w'):
            self.save_data_to_file()
        
        return True
    
    def run(self):
        """主循环"""
        print("[系统] 数据采集器启动中...")
        time.sleep(2)  # 等待系统初始化
        
        try:
            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.01)
                
                if self.cv_image is not None:
                    self.display_live_feed()
                
                if not self.process_keyboard():
                    break
                    
        except KeyboardInterrupt:
            print("\n[系统] 用户中断")
        except Exception as e:
            print(f"[错误] 运行异常: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.cleanup()
    
    def cleanup(self):
        """清理资源"""
        # 自动保存数据
        if self.capture_count > 0:
            self.save_data_to_file()
        
        cv2.destroyAllWindows()
        print(f"\n[系统] 程序退出")
        print(f"[系统] 共采集 {self.capture_count} 个数据点")

def main(args=None):
    rclpy.init(args=args)
    
    try:
        collector = SimpleDataCollector()
        collector.run()
    except Exception as e:
        print(f"[错误] 程序异常: {e}")
        import traceback
        traceback.print_exc()
    finally:
        rclpy.shutdown()

if __name__ == '__main__':
    main()