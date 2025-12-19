#!/usr/bin/env python3
"""
手眼标定数据采集和验证节点
修复版本
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import TransformStamped, PoseStamped
import tf2_ros
import cv2
import numpy as np
import math
from cv_bridge import CvBridge
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
import time
from scipy.spatial.transform import Rotation as R


def build_transform(pos, rot, is_quat=True):
    """
    构建齐次变换矩阵
    rot: w,x,y,z
    """
    T = np.eye(4)
    T[:3, 3] = pos
    
    if is_quat:
        r = R.from_quat([rot[1], rot[2], rot[3],rot[0]]) # 变换为x,y,z,w
    else:
        # 欧拉角转旋转矩阵
        r = R.from_euler('xyz', rot, degrees=True)
    
    T[:3, :3] = r.as_matrix()
    return T

def build_transform_from_matrix(pos, rot_matrix):
    """
    从旋转矩阵和平移向量构建变换矩阵
    """
    T = np.eye(4)
    T[:3, 3] = pos
    T[:3, :3] = rot_matrix
    return T

class Simplecheck(Node):
    def __init__(self):
        super().__init__('check')
        
        # 初始化
        self.bridge = CvBridge()
        self.cv_image = None
        self.tf_listener = None
        self.tf_buffer = None
        
        # 坐标系配置
        self.ee_frame = 'wrist_3_link'  # 末端执行器坐标系
        self.base_frame = 'base_link'   # 机器人基座标系
        
        # 棋盘格参数
        self.pattern_size = (6, 10)  # 棋盘格内角点数量
        self.square_size = 0.03 # 棋盘格方格大小，单位：米（根据实际大小修改）
        
        # 相机内参和畸变系数
        self.camera_matrix = np.array(
                [[634.165821427196, 0.0, 636.8610491500791], 
                 [0.0, 634.0985503275863, 357.7665813647669], 
                 [0.0, 0.0, 1.0]
        ])
        
        self.dist_coeffs = np.array([0.0028141594696008986, -0.006156795039937514, -0.0006492150364271804, -0.0012946439050663806, 0.003993861075015315])
        
        # # 手眼标定参数-通过标定版标定得到
        self.R_cam2gripper = np.array([
                [0.999999, -0.000957, 0.000431],
                [0.000957, 0.999998, -0.001930],
                [-0.000429, 0.001931, 0.999998]
        ])
        self.t_cam2gripper = np.array([0.012594198689928261, -0.11694795616163936, -0.0018124881382033566])

        #世界坐标直接计算得到
        # self.R_cam2gripper = np.array([
        #  [ 0.99037402  ,0.12884513 ,-0.05057897],
        #  [-0.1290904 ,  0.99163154 ,-0.00159914],
        #  [ 0.04994966 , 0.00811301 , 0.99871878]
        # ])
        #self.t_cam2gripper = np.array([-0.045661, -0.100823, -0.008047])
        
        # 数据存储
        self.captured_data = []
        self.capture_count = 0
        
        # 标定板坐标系轴长度
        self.axis_length = 0.1  # 坐标轴长度（米）
        
        # 订阅话题
        self.image_sub = self.create_subscription(
            Image, '/rgb', self.image_callback, 10)
        
        # 发布话题用于可视化
        self.marker_pub = self.create_publisher(MarkerArray, '/calibration_markers', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/calib_board_pose', 10)
        
        # 初始化TF
        self.init_tf()
        
        # 创建显示窗口
        cv2.namedWindow('Camera View', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Camera View', 800, 600)
        
        # 显示使用说明
        self.display_instructions()
        
        # 定时器，用于定期发布标记
        self.timer = self.create_timer(0.1, self.timer_callback)
        
        self.get_logger().info("标定板检测节点已启动")
        
    def init_tf(self):
        """初始化TF"""
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        
        # 等待TF树建立
        time.sleep(2.0)
        self.get_logger().info("TF初始化完成")

    def display_instructions(self):
        """显示使用说明"""
        print("\n" + "="*50)
        print("标定板检测系统")
        print("="*50)
        print("按键说明：")
        print("  's' - 保存当前位姿数据")
        print("  'q' - 退出程序")
        print("  'c' - 清除所有保存的数据")
        print("  'p' - 打印已保存的数据")
        print("="*50)

    def quaternion_to_euler(self, x, y, z, w):
        """四元数转欧拉角 (返回弧度)"""
        # 绕x轴旋转（滚转角）
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)
        
        # 绕y轴旋转（俯仰角）
        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = math.copysign(math.pi / 2, sinp)
        else:
            pitch = math.asin(sinp)
        
        # 绕z轴旋转（偏航角）
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        
        return roll, pitch, yaw

    def euler_to_quaternion(self, roll, pitch, yaw):
        """欧拉角转四元数"""
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)
        
        qw = cy * cp * cr + sy * sp * sr
        qx = cy * cp * sr - sy * sp * cr
        qy = sy * cp * sr + cy * sp * cr
        qz = sy * cp * cr - cy * sp * sr
        
        return qx, qy, qz, qw

    def quaternion_to_rotation_matrix(self, qx, qy, qz, qw):
        """四元数转旋转矩阵"""
        R = np.array([
            [1 - 2*qy*qy - 2*qz*qz, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
            [2*qx*qy + 2*qz*qw, 1 - 2*qx*qx - 2*qz*qz, 2*qy*qz - 2*qx*qw],
            [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx*qx - 2*qy*qy]
        ])
        return R

    def rotation_matrix_to_quaternion(self, R):
        """旋转矩阵转四元数（稳健版本）"""
        # 确保R是有效的旋转矩阵
        R = np.array(R)
        
        # 使用两种方法计算，选择范数更大的
        qw1 = 0.5 * math.sqrt(max(0, 1 + R[0,0] + R[1,1] + R[2,2]))
        qx1 = 0.5 * math.copysort(math.sqrt(max(0, 1 + R[0,0] - R[1,1] - R[2,2])), R[2,1] - R[1,2])
        qy1 = 0.5 * math.copysort(math.sqrt(max(0, 1 - R[0,0] + R[1,1] - R[2,2])), R[0,2] - R[2,0])
        qz1 = 0.5 * math.copysort(math.sqrt(max(0, 1 - R[0,0] - R[1,1] + R[2,2])), R[1,0] - R[0,1])
        
        # 另一种计算方法
        qw2 = 0.5 * math.sqrt(max(0, 1 + R[0,0] + R[1,1] + R[2,2]))
        qx2 = 0.5 * np.sign(R[2,1] - R[1,2]) * math.sqrt(max(0, 1 + R[0,0] - R[1,1] - R[2,2]))
        qy2 = 0.5 * np.sign(R[0,2] - R[2,0]) * math.sqrt(max(0, 1 - R[0,0] + R[1,1] - R[2,2]))
        qz2 = 0.5 * np.sign(R[1,0] - R[0,1]) * math.sqrt(max(0, 1 - R[0,0] - R[1,1] + R[2,2]))
        
        # 选择范数更大的
        norm1 = math.sqrt(qw1*qw1 + qx1*qx1 + qy1*qy1 + qz1*qz1)
        norm2 = math.sqrt(qw2*qw2 + qx2*qx2 + qy2*qy2 + qz2*qz2)
        
        if norm1 > norm2:
            qx, qy, qz, qw = qx1/norm1, qy1/norm1, qz1/norm1, qw1/norm1
        else:
            qx, qy, qz, qw = qx2/norm2, qy2/norm2, qz2/norm2, qw2/norm2
            
        return qx, qy, qz, qw

    def get_robot_pose(self):
        """获取机器人末端执行器位姿"""
        if self.tf_buffer is None:
            self.get_logger().warn("TF缓冲区未初始化")
            return False, None
            
        try:
            # 检查TF是否存在
            if not self.tf_buffer.can_transform(self.base_frame, self.ee_frame, rclpy.time.Time()):
                self.get_logger().warn(f"无法从 {self.base_frame} 变换到 {self.ee_frame}")
                return False, None
                
            transform = self.tf_buffer.lookup_transform(
                self.base_frame,
                self.ee_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=1.0)
            )
            
            t = transform.transform.translation
            r = transform.transform.rotation
            
            # 获取旋转矩阵
            R_ee2base = self.quaternion_to_rotation_matrix(r.x, r.y, r.z, r.w)
            
            return True, {
                'position': [float(t.x), float(t.y), float(t.z)],
                'orientation_quat': [float(r.x), float(r.y), float(r.z), float(r.w)],
                'rotation_matrix': R_ee2base,
                'base_frame': self.base_frame,
                'ee_frame': self.ee_frame
            }
            
        except Exception as e:
            self.get_logger().error(f"获取机器人位姿失败: {e}")
            return False, None


    def check_corner_ordering(self, corners, pattern_size):
        """检查角点排列顺序"""
        rows, cols = pattern_size
        
        if len(corners) < 2:
            return "unknown"
        
        # 检查前两个点的关系
        dx = corners[1][0][0] - corners[0][0][0]
        dy = corners[1][0][1] - corners[0][0][1]
        
        # 检查列跳变点
        for i in range(1, min(rows*cols, len(corners))):
            if i % rows == 0:  # 每列结束后
                dx_col = corners[i][0][0] - corners[i-rows][0][0]
                dy_col = corners[i][0][1] - corners[i-rows][0][1]
                
                if abs(dx_col) > 20:  # X方向有明显变化
                    print(f"检测到列优先排列，每列{rows}个点")
                    return "column-major"
        
        print("检测到行优先排列")
        return "row-major"


    def validate_rotation_result(self, R_board2cam, tvec, corners, objp):
        """验证旋转矩阵计算结果"""
        print("\n=== 旋转矩阵验证 ===")
        
        # 检查平移向量
        t = tvec.flatten()
        print(f"平移向量: [{t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}] m")
        
        # 检查深度
        if t[2] < 0.1:
            print("⚠ 深度异常：标定板距离过近")
        elif t[2] > 3.0:
            print("⚠ 深度异常：标定板距离过远")
        
        # 检查旋转矩阵
        print(f"旋转矩阵 R:")
        for i in range(3):
            print(f"  [{R_board2cam[i,0]:.3f}, {R_board2cam[i,1]:.3f}, {R_board2cam[i,2]:.3f}]")
        
        # 检查坐标轴方向
        x_axis = R_board2cam[:, 0]
        y_axis = R_board2cam[:, 1]
        z_axis = R_board2cam[:, 2]
        
        print(f"\n坐标轴方向向量:")
        print(f"X轴: [{x_axis[0]:.3f}, {x_axis[1]:.3f}, {x_axis[2]:.3f}]")
        print(f"Y轴: [{y_axis[0]:.3f}, {y_axis[1]:.3f}, {y_axis[2]:.3f}]")
        print(f"Z轴: [{z_axis[0]:.3f}, {z_axis[1]:.3f}, {z_axis[2]:.3f}]")
        
        # 检查Z轴方向
        if z_axis[2] > 0.7:  # Z轴应该大致指向相机
            print("✓ Z轴指向相机前方")
        elif z_axis[2] < -0.7:
            print("⚠ Z轴指向相机后方 - 需要修正")
        else:
            print("⚠ Z轴方向异常")
        
        # 计算重投影误差验证
        rvec, _ = cv2.Rodrigues(R_board2cam)
        reprojected, _ = cv2.projectPoints(objp, rvec, tvec, 
                                        self.camera_matrix, self.dist_coeffs)
        
        errors = []
        for i in range(len(corners)):
            orig = corners[i].ravel()
            reproj = reprojected[i].ravel()
            error = np.linalg.norm(orig - reproj)
            errors.append(error)
        
        mean_error = np.mean(errors)
        print(f"重投影误差: {mean_error:.3f} 像素")
        
        if mean_error > 1.0:
            print("⚠ 重投影误差过大")


    def reorder_corners_by_green_block(self, img, corners, pattern_size):
        """
        简化版：假设绿色方块总是在左下角
        """
        h,w = img.shape[:2]

        b, g, r = cv2.split(img)

        green_mask = ((g > r + 5) &  # 绿色比红色至少高15
                  (g > b + 5) &  # 绿色比蓝色至少高10
                  (g > 180) &     # 绿色通道值本身要足够高
                  (g - np.maximum(r, b) > 5))  # 最小差异确保是绿色
    
        green_mask = green_mask.astype(np.uint8) * 255

        # 将角点重塑为网格
        corners_grid = corners.reshape(pattern_size[1], pattern_size[0], 2)
        
        # 获取四个角点
        top_left = corners_grid[0, 0]
        top_right = corners_grid[0, -1]
        bottom_left = corners_grid[-1, 0]
        bottom_right = corners_grid[-1, -1]      
        
        # 检查哪个角点附近有绿色
        corner_positions = [top_left, top_right, bottom_left, bottom_right]
        corner_names = ['top_left', 'top_right', 'bottom_left', 'bottom_right']
        
        green_corner_idx = -1
        for i, corner in enumerate(corner_positions):
            x, y = int(corner[0]), int(corner[1])
            # 检查角点附近区域
            roi = green_mask[max(0, y-100):min(h, y+100), 
                            max(0, x-100):min(w, x+100)]
            if np.sum(roi) > 5:  # 阈值
                green_corner_idx = i
                print(f"找到绿色\n{i}")
                break
        
        # 根据绿色方块位置重新排序
        if green_corner_idx == 2:  # 左下角
            # 顺时针旋转90度
            corners_grid = np.rot90(corners_grid, k=1)
            print("左下角")
        elif green_corner_idx == 0:  # 左上角
            # 旋转180度
            corners_grid = np.rot90(corners_grid, k=2)
            print("左上角")
        elif green_corner_idx == 1:  # 右上角
            # 逆时针旋转90度
            corners_grid = np.rot90(corners_grid, k=3)
            print("右上角")
        elif green_corner_idx == -1:
            print("没有检测到绿色\n")
        # 如果在右下角，不需要旋转
        
        return corners_grid.reshape(-1, 1, 2)
   
    def detect_checkerboard(self, img):
        """修正的棋盘格检测"""

        pattern_size = self.pattern_size
        square_size = self.square_size

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
     
        # 检测棋盘格
        ret, corners = cv2.findChessboardCorners(
            gray, pattern_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        
        if ret:
            # 亚像素精确化
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

            corners_refined = self.reorder_corners_by_green_block(img, corners_refined, pattern_size)


            
            # 生成3D点
            objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
            objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
            objp *= square_size
            

            ret_val, rvec, tvec = cv2.solvePnP(
                objp, corners_refined, 
                self.camera_matrix, self.dist_coeffs
            )

            if ret_val:
                rotation_vector = rvec.flatten()
                translation = tvec.flatten()
                
                # 将旋转向量转换为旋转矩阵
                R_board2cam, _ = cv2.Rodrigues(rvec)          
        else:
            print(f"  图像 检测失败")
        
        # 验证结果
        #self.validate_rotation_result(R_board2cam, tvec, corners_refined, objp)
        
        return True, {
            'corners': corners_refined,
            'rotation_matrix': R_board2cam,
            'translation': translation,
            'rotation_vector': rotation_vector,
        }

    def calculate_board_pose_in_base(self, board_in_cam, ee_in_base):
        """
        计算标定板在基坐标系下的位姿
        base ← ee ← camera ← board
        """
        # 标定板相对于相机的旋转矩阵和平移向量
        R_board2cam = board_in_cam['rotation_matrix']
        t_board2cam = board_in_cam['translation'].flatten()  # 确保是列向量
        T_board2cam = build_transform_from_matrix(t_board2cam, R_board2cam)
        
        # 末端执行器相对于基坐标系的旋转矩阵和平移向量
        R_ee2base = ee_in_base['rotation_matrix']
        t_ee2base = np.array(ee_in_base['position']).flatten()    # 确保是列向量
        T_ee2base = build_transform_from_matrix(t_ee2base, R_ee2base)

        # 相机相对于末端执行器的旋转矩阵和平移向量
        R_cam2ee = self.R_cam2gripper
        t_cam2ee = self.t_cam2gripper.flatten()  # 确保是列向量
        T_cam2ee = build_transform_from_matrix(t_cam2ee, R_cam2ee)
        
        # 1. 计算标定板相对于基坐标系的位姿
        # 变换链: board → camera → ee → base
        T_board2base = T_ee2base @ T_cam2ee @ T_board2cam
        
        # 2. 计算相机在基坐标系下的位姿
        # 变换链: camera → ee → base
        T_cam2base = T_ee2base @ T_cam2ee
        
        # 提取标定板在基坐标系中的旋转矩阵和平移向量
        R_board2base = T_board2base[:3, :3]
        t_board2base = T_board2base[:3, 3].reshape(3, 1)
        
        # 提取相机在基坐标系中的旋转矩阵和平移向量
        R_cam2base = T_cam2base[:3, :3]
        t_cam2base = T_cam2base[:3, 3].reshape(3, 1)


        R_cam2base = R_ee2base @ R_cam2ee
        t_cam2base = t_ee2base + R_ee2base @ t_cam2ee

        print(f"t_cam2base:{t_cam2base},R_cam2base {R_cam2base }/n")
        
        return R_board2base, t_board2base.flatten()

    def draw_coordinate_axes(self, image, board_in_cam):
        """在图像上绘制标定板坐标系轴"""

    
            # 额外绘制：连接同一行的角点，验证X轴方向
        if 'corners' in board_in_cam:
            corners = board_in_cam['corners']

            #             # 打印前几个点的坐标
            # print("\n前10个角点坐标:")
            # for i in range(min(10, len(corners))):
            #     x, y = corners[i].ravel()
            #     print(f"  角点[{i:2d}]: ({x:7.1f}, {y:7.1f})")
            
            # 绘制第一行的前两个角点连线（应该是X轴方向）
            if len(corners) >= 2:
                pt1 = tuple(corners[0].ravel().astype(int))
                pt2 = tuple(corners[1].ravel().astype(int))
                cv2.line(image, pt1, pt2, (255, 255, 0), 2)  # 青色，应该是X方向
            
            # 绘制第一列的前两个角点连线（应该是Y轴方向）
            if len(corners) > self.pattern_size[1]:
                pt1 = tuple(corners[0].ravel().astype(int))
                pt2 = tuple(corners[self.pattern_size[0]].ravel().astype(int))
                print(pt2)
                cv2.line(image, pt1, pt2, (255, 0, 255), 2)  # 紫色，应该是Y方向


        # 标定板在相机坐标系下的位姿
        R = board_in_cam['rotation_matrix']
        t = board_in_cam['translation']
        
        # 坐标系轴点在相机坐标系中的位置
        axis_points = np.float32([
            [0, 0, 0],           # 原点
            [self.axis_length, 0, 0],  # X轴
            [0, self.axis_length, 0],  # Y轴
            [0, 0, self.axis_length]   # Z轴
        ]).reshape(-1, 3)
        
        # 将轴点投影到图像平面
        rvec, _ = cv2.Rodrigues(R)
        axis_points_2d, _ = cv2.projectPoints(axis_points, rvec, t, 
                                             self.camera_matrix, self.dist_coeffs)
        
        # 绘制坐标系轴
        origin = tuple(axis_points_2d[0].ravel().astype(int))
        x_axis = tuple(axis_points_2d[1].ravel().astype(int))
        y_axis = tuple(axis_points_2d[2].ravel().astype(int))
        z_axis = tuple(axis_points_2d[3].ravel().astype(int))
        
        # 绘制坐标轴
        cv2.line(image, origin, x_axis, (0, 0, 255), 3)  # X轴 - 红色
        cv2.line(image, origin, y_axis, (0, 255, 0), 3)  # Y轴 - 绿色
        cv2.line(image, origin, z_axis, (255, 0, 0), 3)  # Z轴 - 蓝色
        
        # 添加标签
        cv2.putText(image, 'X', x_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(image, 'Y', y_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(image, 'Z', z_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        return image

    def create_color(self, r, g, b, a):
        """创建颜色消息 - 修复版本"""
        color = ColorRGBA()
        color.r = float(r)  # 确保是浮点数
        color.g = float(g)
        color.b = float(b)
        color.a = float(a)
        return color

    def publish_marker(self, R_board2base, t_board2base):
        """在RVIZ中发布标定板坐标系标记"""
        # 创建标记数组
        marker_array = MarkerArray()
        
        # 1. 标定板位置标记（球体）
        sphere_marker = Marker()
        sphere_marker.header.frame_id = self.base_frame
        sphere_marker.header.stamp = self.get_clock().now().to_msg()
        sphere_marker.ns = "calibration_board"
        sphere_marker.id = 0
        sphere_marker.type = Marker.SPHERE
        sphere_marker.action = Marker.ADD
        sphere_marker.pose.position.x = float(t_board2base[0])
        sphere_marker.pose.position.y = float(t_board2base[1])
        sphere_marker.pose.position.z = float(t_board2base[2])
        
        # 旋转矩阵转四元数
        try:
            qx, qy, qz, qw = self.rotation_matrix_to_quaternion(R_board2base)
            sphere_marker.pose.orientation.x = float(qx)
            sphere_marker.pose.orientation.y = float(qy)
            sphere_marker.pose.orientation.z = float(qz)
            sphere_marker.pose.orientation.w = float(qw)
        except:
            # 如果转换失败，使用单位四元数
            sphere_marker.pose.orientation.w = 1.0
        
        sphere_marker.scale.x = 0.05
        sphere_marker.scale.y = 0.05
        sphere_marker.scale.z = 0.05
        sphere_marker.color.a = 0.5
        sphere_marker.color.r = 1.0
        sphere_marker.color.g = 0.0
        sphere_marker.color.b = 0.0
        sphere_marker.lifetime.sec = 1
        
        marker_array.markers.append(sphere_marker)
        
        # 2. 坐标系轴标记
        axis_marker = Marker()
        axis_marker.header.frame_id = self.base_frame
        axis_marker.header.stamp = self.get_clock().now().to_msg()
        axis_marker.ns = "calibration_axes"
        axis_marker.id = 1
        axis_marker.type = Marker.LINE_LIST
        axis_marker.action = Marker.ADD
        axis_marker.pose = sphere_marker.pose
        
        # 设置线条属性
        axis_marker.scale.x = 0.01  # 线条粗细
        axis_marker.color.a = 1.0
        
        # 坐标系轴点
        axis_points = []
        # 原点
        origin = Point(x=0.0, y=0.0, z=0.0)
        # X轴
        x_end = Point(x=self.axis_length, y=0.0, z=0.0)
        # Y轴
        y_end = Point(x=0.0, y=self.axis_length, z=0.0)
        # Z轴
        z_end = Point(x=0.0, y=0.0, z=self.axis_length)
        
        # 添加线条（每条线需要两个点）
        # X轴 - 红色
        axis_marker.points.append(origin)
        axis_marker.points.append(x_end)
        # Y轴 - 绿色
        axis_marker.points.append(origin)
        axis_marker.points.append(y_end)
        # Z轴 - 蓝色
        axis_marker.points.append(origin)
        axis_marker.points.append(z_end)
        
        # 设置颜色（每条线一个颜色）
        axis_marker.colors.append(self.create_color(1.0, 0.0, 0.0, 1.0))  # 红色 - X轴
        axis_marker.colors.append(self.create_color(1.0, 0.0, 0.0, 1.0))  # 红色 - X轴
        axis_marker.colors.append(self.create_color(0.0, 1.0, 0.0, 1.0))  # 绿色 - Y轴
        axis_marker.colors.append(self.create_color(0.0, 1.0, 0.0, 1.0))  # 绿色 - Y轴
        axis_marker.colors.append(self.create_color(0.0, 0.0, 1.0, 1.0))  # 蓝色 - Z轴
        axis_marker.colors.append(self.create_color(0.0, 0.0, 1.0, 1.0))  # 蓝色 - Z轴
        
        marker_array.markers.append(axis_marker)
        
        # 发布标记
        self.marker_pub.publish(marker_array)
        
        # 发布位姿
        pose_msg = PoseStamped()
        pose_msg.header.frame_id = self.base_frame
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.pose.position.x = float(t_board2base[0])
        pose_msg.pose.position.y = float(t_board2base[1])
        pose_msg.pose.position.z = float(t_board2base[2])
        
        try:
            pose_msg.pose.orientation.x = float(qx)
            pose_msg.pose.orientation.y = float(qy)
            pose_msg.pose.orientation.z = float(qz)
            pose_msg.pose.orientation.w = float(qw)
        except:
            pose_msg.pose.orientation.w = 1.0
        
        self.pose_pub.publish(pose_msg)
        
        return pose_msg

    def timer_callback(self):
        """定时器回调函数"""
        if self.cv_image is None:
            return
            
        try:
            # 检测棋盘格
            ret, board_in_cam = self.detect_checkerboard(self.cv_image.copy())
            ee_in_base = None
            
            if ret:
                # 获取机械臂位姿
                ret_robot, ee_in_base = self.get_robot_pose()
                
                if ret_robot:
                    # 计算标定板在基坐标系下的位姿
                    R_board2base, t_board2base = self.calculate_board_pose_in_base(
                        board_in_cam, ee_in_base
                    )
                    euler_angles = R.from_matrix(R_board2base).as_euler('xyz', degrees=True)
                    # 在RVIZ中发布标记
                    self.publish_marker(R_board2base, t_board2base)
                    
                    # 在图像上显示位姿信息
                    display_image = self.cv_image.copy()
                    display_image = self.draw_coordinate_axes(display_image, board_in_cam)
                    
                    # 显示位姿信息
                    info_text = f"Board in Base: [{t_board2base[0]:.3f}, {t_board2base[1]:.3f}, {t_board2base[2]:.3f}] m"
                    info_text += f"Rotation (RPY): [{euler_angles[0]:.2f}, {euler_angles[1]:.2f}, {euler_angles[2]:.2f}]°\n"

                    cv2.putText(display_image, info_text, (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # 显示捕获数量
                    cv2.putText(display_image, f"Captured: {len(self.captured_data)}", 
                              (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    cv2.imshow('Camera View', display_image)
                else:
                    display_image = self.cv_image.copy()
                    display_image = self.draw_coordinate_axes(display_image, board_in_cam)
                    cv2.putText(display_image, "TF Error: Cannot get robot pose", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.imshow('Camera View', display_image)
            else:
                cv2.putText(self.cv_image, "No checkerboard detected", (10, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow('Camera View', self.cv_image)
            
            # 处理键盘输入
            self.process_key_input(ret, board_in_cam, ee_in_base)
            
        except Exception as e:
            self.get_logger().error(f"定时器回调错误: {e}")

    def process_key_input(self, board_detected, board_in_cam, ee_in_base):
        """处理键盘输入"""
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s') and board_detected and ee_in_base is not None:
            # 计算标定板在基坐标系下的位姿
            R_board2base, t_board2base = self.calculate_board_pose_in_base(
                board_in_cam, ee_in_base
            )
            
            # 保存数据
            data = {
                'timestamp': time.time(),
                'board_in_cam': {
                    'rotation_matrix': board_in_cam['rotation_matrix'].tolist(),
                    'translation': board_in_cam['translation'].tolist(),
                    'rotation_vector': board_in_cam['rotation_vector'].tolist()
                },
                'ee_in_base': {
                    'position': ee_in_base['position'],
                    'orientation_quat': ee_in_base['orientation_quat'],
                    'rotation_matrix': ee_in_base['rotation_matrix'].tolist()
                },
                'board_in_base': {
                    'rotation_matrix': R_board2base.tolist(),
                    'translation': t_board2base.tolist()
                }
            }
            
            self.captured_data.append(data)
            self.capture_count += 1
            
            self.get_logger().info(f"已保存第{self.capture_count}个位姿")
            print(f"保存位姿 #{self.capture_count}: 位置={t_board2base}")
            
        elif key == ord('q'):
            self.get_logger().info("正在关闭程序...")
            cv2.destroyAllWindows()
            self.save_data()
            rclpy.shutdown()
            
        elif key == ord('c'):
            self.captured_data = []
            self.capture_count = 0
            self.get_logger().info("已清除所有保存的数据")
            
        elif key == ord('p'):
            self.print_captured_data()
    
    def save_data(self):
        """保存数据到文件"""
        if self.captured_data:
            import json
            filename = f"calibration_data_{int(time.time())}.json"
            with open(filename, 'w') as f:
                json.dump(self.captured_data, f, indent=2)
            self.get_logger().info(f"数据已保存到 {filename}")

    def print_captured_data(self):
        """打印已保存的数据"""
        print(f"\n已保存{len(self.captured_data)}个位姿：")
        for i, data in enumerate(self.captured_data):
            t = data['board_in_base']['translation']
            print(f"位姿 {i+1}: [{t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}] m")

    def image_callback(self, msg):
        """图像回调函数"""
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f"图像转换失败: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = Simplecheck()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        node.get_logger().error(f"节点运行错误: {e}")
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()