#!/usr/bin/env python3
"""
完整手眼标定计算器
从采集的数据中提取棋盘格位姿并进行手眼标定
"""
import cv2
import numpy as np
import json
import os
import yaml
from datetime import datetime
import math
import glob
from scipy.spatial.transform import Rotation


class Quaternion:
    def __init__(self, w, x, y, z):
        self.w = w
        self.x = x
        self.y = y
        self.z = z
    
    def to_euler_xyz(self):
        """转换为欧拉角（XYZ顺序）"""
        # 转换为旋转矩阵的元素
        sinr_cosp = 2 * (self.w * self.x + self.y * self.z)
        cosr_cosp = 1 - 2 * (self.x * self.x + self.y * self.y)
        roll = math.atan2(sinr_cosp, cosr_cosp)
        
        sinp = 2 * (self.w * self.y - self.z * self.x)
        if abs(sinp) >= 1:
            pitch = math.copysign(math.pi / 2, sinp)
        else:
            pitch = math.asin(sinp)
        
        siny_cosp = 2 * (self.w * self.z + self.x * self.y)
        cosy_cosp = 1 - 2 * (self.y * self.y + self.z * self.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        
        return [roll, pitch, yaw]

class HandEyeCalibrator:
    def __init__(self, data_file = "./handeye_data_20251216_064330/captured_data.json", pattern_size=(6, 10), square_size=0.03):
        """初始化标定器
        
        Args:
            data_file: JSON数据文件路径
            pattern_size: 棋盘格内角点数量 (width, height)
            square_size: 棋盘格方格大小（米）
        """
        self.data_file = data_file
        self.data = None
        self.pattern_size = pattern_size
        self.square_size = square_size
        
        # 手眼标定结果
        self.R_cam2gripper = None
        self.t_cam2gripper = None
        self.calibration_error = None
        
        # 加载数据
        if not self.load_data():
            print("请检查数据文件路径是否正确")
            exit(1)





    def load_data(self):
        """加载采集的数据"""
        if not os.path.exists(self.data_file):
            print(f"[错误] 数据文件不存在: {self.data_file}")
            return False
        
        try:
            with open(self.data_file, 'r') as f:
                self.data = json.load(f)
            
            num_points = len(self.data['data_points'])
            print(f"\n[成功] 加载 {num_points} 个数据点")
            print(f"  基坐标系: {self.data['metadata']['base_frame']}")
            print(f"  末端坐标系: {self.data['metadata']['ee_frame']}")
            print(f"  采集时间: {self.data['metadata']['collection_date']}")
            
            return True
            
        except Exception as e:
            print(f"[错误] 加载数据失败: {e}")
            return False
    
    def quaternion_to_rotation_matrix(self, x, y, z, w):
        """四元数转旋转矩阵"""
        R = np.array([
            [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
            [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
            [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]
        ])
        return R


    def reorder_corners_by_green_block(self, img, corners, pattern_size):
            """
            简化版：假设绿色方块总是在左下角
            """
            h,w = img.shape[:2]

            b, g, r = cv2.split(img)

            green_mask = ((g > r + 15) &  # 绿色比红色至少高15
                    (g > b + 10) &  # 绿色比蓝色至少高10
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
            
    def recalibrate_camera_from_data(self, data_points):
        """从手眼标定数据中重新标定相机内参"""
        print("\n" + "="*60)
        print("重新标定相机内参")
        print("="*60)
        
        # 准备标定数据
        obj_points = []  # 3D点
        img_points = []  # 2D点
        image_size = None
        
        # 生成棋盘格3D点
        objp = np.zeros((self.pattern_size[0] * self.pattern_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.pattern_size[0], 0:self.pattern_size[1]].T.reshape(-1, 2)
        objp *= self.square_size
        
        valid_images = []
        
        for i, point in enumerate(data_points):
            image_path = os.path.expanduser(point['image_path'])
            
            if not os.path.exists(image_path):
                print(f"  图片 {i+1}: 文件不存在")
                continue
            
            img = cv2.imread(image_path)
            if img is None:
                print(f"  图片 {i+1}: 读取失败")
                continue
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            if image_size is None:
                image_size = gray.shape[::-1]  # (width, height)
            
            # 检测棋盘格
            ret, corners = cv2.findChessboardCorners(
                gray, self.pattern_size,
                cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
            )
            
            if not ret:
                print(f"  图片 {i+1}: 棋盘格检测失败")
                continue
            
            # 亚像素优化,参数可以自由调试筛选
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            #corners2 = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            
            obj_points.append(objp)
            img_points.append(corners2)
            valid_images.append(i + 1)
            
            print(f"  图片 {i+1}: ✓ 检测成功")
        
        if len(obj_points) < 3:
            print(f"[错误] 有效图片不足 ({len(obj_points)} 张)，需要至少3张")
            return None, None, False
        
        print(f"\n[信息] 使用 {len(obj_points)} 张有效图片进行标定")
        print(f"      有效图片编号: {valid_images}")
        
        # 进行相机标定
        print("\n[计算] 进行相机标定...")
        try:
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                obj_points, img_points, image_size, None, None
            )
            
            print(f"[结果] 平均重投影误差: {ret:.4f} 像素")
            print(f"      相机矩阵:\n{mtx}")
            print(f"      畸变系数: {dist.flatten()}")

            return mtx, dist, False
                
        except Exception as e:
            print(f"[错误] 相机标定失败: {e}")
            return None, None, False

    def extract_board_pose(self, image_path, camera_matrix, dist_coeffs):
        """从图像中提取棋盘格位姿"""
        if not os.path.exists(image_path):
            print(f"[警告] 图像文件不存在: {image_path}")
            return None, None, None
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"[警告] 无法读取图像: {image_path}")
            return None, None, None
        
        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 检测棋盘格角点
        ret, corners = cv2.findChessboardCorners(gray, self.pattern_size, 
                                                cv2.CALIB_CB_ADAPTIVE_THRESH + 
                                                cv2.CALIB_CB_NORMALIZE_IMAGE)

        
        
        if not ret:
            print(f"[警告] 未检测到棋盘格: {image_path}")
            return None, None, None
        
        # 亚像素精确化
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        corners_refined = self.reorder_corners_by_green_block(image, corners_refined, self.pattern_size)

        # # 获取标定板角点的位置
        # objp = np.zeros((XX * YY, 3), np.float32)
        # objp[:, :2] = np.mgrid[0:XX, 0:YY].T.reshape(-1, 2)     # 将世界坐标系建在标定板上，所有点的Z坐标全部为0，所以只需要赋值x和y
        # objp = L*objp
            
        # 生成物体点
        objp = np.zeros((self.pattern_size[0] * self.pattern_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.pattern_size[0], 0:self.pattern_size[1]].T.reshape(-1, 2)
        objp *= self.square_size
        
        # 计算棋盘格位姿
        try:
            success, rvec, tvec = cv2.solvePnP(
                objp, corners_refined, 
                np.array(camera_matrix), np.array(dist_coeffs),
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if not success:
                print(f"[警告] 解算PnP失败: {image_path}")
                return None, None, None
            
            # 转换为旋转矩阵
            R_board2cam, _ = cv2.Rodrigues(rvec)      
            # 计算重投影误差
            img_points_projected, _ = cv2.projectPoints(
                objp, rvec, tvec, 
                np.array(camera_matrix), np.array(dist_coeffs)
            )
            reprojection_error = np.mean(
                np.linalg.norm(corners_refined.reshape(-1, 2) - 
                              img_points_projected.reshape(-1, 2), axis=1)
            )

          
            return R_board2cam, tvec, reprojection_error
            
        except Exception as e:
            print(f"[警告] 计算棋盘格位姿失败: {image_path} - {e}")
            return None, None, None
    
    def prepare_calibration_data(self):
        """准备手眼标定所需的数据"""
        if not self.data:
            print("[错误] 没有加载数据")
            return False, [], [], [], []
        
        data_points = self.data['data_points']
        valid_points = []
        R_gripper2base = []
        t_gripper2base = []
        R_target2cam = []
        t_target2cam = []
        reprojection_errors = []

        # 通过标定得到最佳相机参数
        camera_matrix, dist_coeffs, calib_success = self.recalibrate_camera_from_data(data_points)

        # OPTIMIZED_CAMERA_MATRIX = np.array([
        #         [379.95, 0.00, 638.57],
        #         [0.00, 383.67, 378.88],
        #         [0.00, 0.00, 1.00]
        # ])
        
        # OPTIMIZED_DIST_COEFFS = np.array([-0.0020, -0.0493, 0.0054, 0.0017, 0.0373])
        # print(f"[信息] 使用的相机参数:")
        # print(f"  相机矩阵:\n{camera_matrix}")
        # print(f"  畸变系数: {dist_coeffs}")
            
        # print(f"\n[处理] 从 {len(data_points)} 个数据点中提取棋盘格位姿...")

        
        for i, point in enumerate(data_points):
            image_path = os.path.expanduser(point['image_path'])

            # 用isaacsim给出的相机内参
            # camera_matrix = point['camera_matrix']
            # dist_coeffs = point['distortion_coeffs']
            
            # R_correction = np.array([
            #     [0, -1, 0],  # 绕Z轴+90°
            #     [1,  0, 0],
            #     [0,  0, 1]
            # ]) z90
            R_correction = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) #z-90
            # 提取棋盘格位姿
            R_board2cam, t_board2cam, reproj_error = self.extract_board_pose(
                image_path, camera_matrix, dist_coeffs
            )
            #R_board2cam = R_board2cam@R_correction
            
            if R_board2cam is None or t_board2cam is None:
                print(f"  点 #{i+1}: 跳过 - 棋盘格检测失败")
                continue

            # 获取机器人位姿
            q = point['robot_pose']['orientation_quat']
            R_g2b = self.quaternion_to_rotation_matrix(q[0], q[1], q[2], q[3])
            #R_g2b = R_g2b@R_correction
            #R_g2b = self.quaternion_to_rotation_matrix(q[3], q[0], q[1], q[2])
            t_g2b = np.array(point['robot_pose']['position']).reshape(3, 1)
            
            # 存储数据
            R_gripper2base.append(R_g2b)
            t_gripper2base.append(t_g2b)
            R_target2cam.append(R_board2cam)
            t_target2cam.append(t_board2cam)
            reprojection_errors.append(reproj_error)
            valid_points.append(i + 1)
            
            print(f"  点 #{i+1}: 有效 - 重投影误差: {reproj_error:.4f} 像素")
        
        if len(R_gripper2base) < 3:
            print(f"\n[错误] 有效数据点不足 ({len(R_gripper2base)} 个)，需要至少3个")
            return False, [], [], [], []
        
        print(f"\n[完成] 共获得 {len(R_gripper2base)} 个有效数据点")
        print(f"      有效点编号: {valid_points}")
        
        return True, R_gripper2base, t_gripper2base, R_target2cam, t_target2cam
    
    def calculate_handeye_calibration(self, method='tsai'):
        """计算手眼标定矩阵
        
        Args:
            method: 标定方法，可选 'tsai', 'park', 'horaud', 'andreff', 'daniilidis'
        
        Returns:
            success: 是否成功
        """
        # 准备数据
        success, R_gripper2base, t_gripper2base, R_target2cam, t_target2cam = self.prepare_calibration_data()
        
        if not success:
            return False
        # 眼在手上需要使用相对运动公式
        method_map = {
            'tsai': cv2.CALIB_HAND_EYE_TSAI,
            'park': cv2.CALIB_HAND_EYE_PARK,
            'horaud': cv2.CALIB_HAND_EYE_HORAUD,
            'andreff': cv2.CALIB_HAND_EYE_ANDREFF,
            'daniilidis': cv2.CALIB_HAND_EYE_DANIILIDIS
        }
        
        # 选择手眼标定方法

        
        if method.lower() not in method_map:
            print(f"[错误] 不支持的方法: {method}")
            print(f"      可选方法: {list(method_map.keys())}")
            return False
        
        cv2_method = method_map[method.lower()]
        
        # 计算手眼标定
        print(f"\n[计算] 使用 {method.upper()} 方法进行手眼标定...")
        
        try:
            R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
                R_gripper2base, t_gripper2base,
                R_target2cam, t_target2cam,
                method=cv2_method
            )
            
            self.R_cam2gripper = R_cam2gripper
            self.t_cam2gripper = t_cam2gripper
            
            # 计算标定误差
            self.calculate_calibration_error(R_gripper2base, t_gripper2base, 
                                           R_target2cam, t_target2cam)
            
            # 保存结果
            self.save_calibration_results(method)
            
            return True
            
        except Exception as e:
            print(f"[错误] 手眼标定计算失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def calculate_calibration_error(self, R_gripper2base, t_gripper2base,
                                     R_target2cam, t_target2cam):
        """验证标定板的物理位置一致性"""
        
        print("\n" + "="*60)
        print("标定板物理位置一致性验证")
        print("="*60)
        


        # self.R_cam2gripper = np.array([
        #         [ 0.99037402  ,0.12884513 ,-0.05057897],
        #         [-0.1290904 ,  0.99163154 ,-0.00159914],
        #         [ 0.04994966 , 0.00811301 , 0.99871878]


        # ])

        # self.t_cam2gripper = np.array([-0.045661, -0.100823, -0.008047])
        
        if self.R_cam2gripper is None or self.t_cam2gripper is None:
            print("[错误] 尚未标定")
            return
        
        n = len(R_gripper2base)
        if n < 2:
            print("[错误] 数据不足")
            return
        
        # 计算标定板在基座坐标系中的位置
        # 公式: T_target_base = T_gripper_base * T_camera_gripper * T_target_camera
        
        board_in_base_positions = []
        board_in_base_rotations = []
        
        for i in range(n):
            # 1. 构建各个变换矩阵
            T_gripper_base = np.eye(4)
            T_gripper_base[0:3, 0:3] = R_gripper2base[i]
            T_gripper_base[0:3, 3] = t_gripper2base[i].flatten()
            
            T_camera_gripper = np.eye(4)
            T_camera_gripper[0:3, 0:3] = self.R_cam2gripper
            T_camera_gripper[0:3, 3] = self.t_cam2gripper.flatten()
            
            T_target_camera = np.eye(4)
            T_target_camera[0:3, 0:3] = R_target2cam[i]
            T_target_camera[0:3, 3] = t_target2cam[i].flatten()
            
            # 2. 计算标定板在基座中的位姿
            T_target_base = T_gripper_base @ T_camera_gripper @ T_target_camera
            
            board_in_base_positions.append(T_target_base[0:3, 3])
            board_in_base_rotations.append(T_target_base[0:3, 0:3])
            
            print(f"  点{i+1}: 标定板在基座中位置 = [{T_target_base[0,3]:.3f}, "
                f"{T_target_base[1,3]:.3f}, {T_target_base[2,3]:.3f}] m")
        
        # 3. 计算一致性
        positions = np.array(board_in_base_positions)
        mean_position = np.mean(positions, axis=0)
        
        print(f"\n位置一致性分析:")
        print(f"  平均位置: [{mean_position[0]:.3f}, {mean_position[1]:.3f}, {mean_position[2]:.3f}] m")
        
        # 计算每个点到平均点的距离
        distances = np.linalg.norm(positions - mean_position, axis=1)
        
        print(f"  到平均点的距离:")
        for i, dist in enumerate(distances):
            print(f"    点{i+1}: {dist*1000:.2f} mm")
        
        mean_distance = np.mean(distances)
        max_distance = np.max(distances)
        
        print(f"\n  平均距离: {mean_distance*1000:.2f} mm")
        print(f"  最大距离: {max_distance*1000:.2f} mm")
        
        # 4. 评估
        if mean_distance < 0.005:  # 5mm
            print(f"  ✓ 一致性优秀 (<5mm)")
        elif mean_distance < 0.01:  # 10mm
            print(f"  ✓ 一致性良好 (<10mm)")
        elif mean_distance < 0.02:  # 20mm
            print(f"  ⚠ 一致性可接受 (<20mm)")
        else:
            print(f"  ✗ 一致性较差 (>{20}mm)")
        
        return mean_distance, max_distance
         
    def save_calibration_results(self, method):
        """保存标定结果"""
        if self.R_cam2gripper is None or self.t_cam2gripper is None:
            return
        
        # 准备结果数据
        results = {
            'metadata': {
                'calculation_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'method': method,
                'num_points_used': len(self.data['data_points']),
                'pattern_size': self.pattern_size,
                'square_size': self.square_size
            },
            'camera_to_gripper': {
                'rotation_matrix': self.R_cam2gripper.tolist(),
                'translation_vector': self.t_cam2gripper.flatten().tolist(),
                'translation_magnitude': float(np.linalg.norm(self.t_cam2gripper)),
                'quaternion': self.rotation_matrix_to_quaternion(self.R_cam2gripper)
            },
            'gripper_to_camera': {
                'rotation_matrix': self.R_cam2gripper.T.tolist(),
                'translation_vector': (-self.R_cam2gripper.T @ self.t_cam2gripper).flatten().tolist()
            },
            'calibration_error': self.calibration_error,
            'data_source': {
                'data_file': self.data_file,
                'base_frame': self.data['metadata']['base_frame'],
                'ee_frame': self.data['metadata']['ee_frame']
            }
        }
        
        # 保存为YAML文件
        data_dir = os.path.dirname(self.data_file)
        output_file = os.path.join(data_dir, f"handeye_calibration_{method}.yaml")
        
        with open(output_file, 'w') as f:
            yaml.dump(results, f, default_flow_style=False)
        
        print(f"\n[成功] 标定结果已保存到: {output_file}")
        
        # 同时保存为JSON格式
        json_file = os.path.join(data_dir, f"handeye_calibration_{method}.json")
        with open(json_file, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"[成功] 标定结果(JSON)已保存到: {json_file}")
    
    def rotation_matrix_to_quaternion(self, R):
        """旋转矩阵转四元数"""
        # 使用scipy的Rotation类
        try:
            from scipy.spatial.transform import Rotation
            r = Rotation.from_matrix(R)
            quat = r.as_quat()  # 返回 [x, y, z, w]
            return quat.tolist()
        except ImportError:
            # 如果没有scipy，使用简单实现
            w = np.sqrt(1 + R[0,0] + R[1,1] + R[2,2]) / 2
            x = (R[2,1] - R[1,2]) / (4 * w)
            y = (R[0,2] - R[2,0]) / (4 * w)
            z = (R[1,0] - R[0,1]) / (4 * w)
            return [float(x), float(y), float(z), float(w)]
    
    def display_results(self):
        """显示标定结果"""
        if self.R_cam2gripper is None or self.t_cam2gripper is None:
            print("[错误] 没有可显示的标定结果")
            return
        
        print("\n" + "="*60)
        print("手眼标定结果")
        print("="*60)
        
        print(f"\n相机到末端执行器的变换矩阵 (相机坐标系 -> 末端坐标系):")
        print(f"\n1. 旋转矩阵 R_cam2gripper:")
        for i, row in enumerate(self.R_cam2gripper):
            print(f"    [{row[0]:.6f}, {row[1]:.6f}, {row[2]:.6f}]")
        
        print(f"\n2. 平移向量 t_cam2gripper (单位: 米):")
        t = self.t_cam2gripper.flatten()
        print(f"    X: {t[0]:.6f} m")
        print(f"    Y: {t[1]:.6f} m") 
        print(f"    Z: {t[2]:.6f} m")
        print(f"    平移距离: {np.linalg.norm(t):.6f} m")




        
        # 获取四元数表示
        quat = self.rotation_matrix_to_quaternion(self.R_cam2gripper)
        print(f"\n4. 四元数 (x, y, z, w):")
        print(f"    [{quat[0]:.6f}, {quat[1]:.6f}, {quat[2]:.6f}, {quat[3]:.6f}]")
        
        quat = Quaternion(quat[3],quat[0],quat[1],quat[2])
        # quat = Quaternion(0,1,0,0)
        euler = quat.to_euler_xyz()
        euler_deg = [math.degrees(angle) for angle in euler]

        print(f"欧拉角xyz（弧度）: {euler}")
        print(f"欧拉角（度xyz: {euler_deg}")

        # 验证结果
        print(f"\n5. 验证:")
        print(f"    旋转矩阵行列式: {np.linalg.det(self.R_cam2gripper):.6f} (应为±1)")
        print(f"    是否为正交矩阵: {np.allclose(np.eye(3), self.R_cam2gripper @ self.R_cam2gripper.T)}")
        
        # 显示标定误差
        if self.calibration_error:
            print(f"\n6. 标定误差:")
            print(f"    平均角度误差: {self.calibration_error['mean_angle_error']:.4f}°")
            # print(f"    角度误差标准差: {self.calibration_error['std_angle_error']:.4f}°")
            #print(f"    最大角度误差: {self.calibration_error['max_angle_error']:.4f}°")
            print(f"    平均平移误差: {self.calibration_error['mean_translation_error']*1000:.2f} mm")
            # print(f"    平移误差标准差: {self.calibration_error['std_translation_error']*1000:.2f} mm")
            #print(f"    最大平移误差: {self.calibration_error['max_translation_error']*1000:.2f} mm")
        
        print("\n" + "="*60)
    
    def run_calibration(self, method='daniilidis'):
        """运行完整的标定流程"""
        print("\n" + "="*60)
        print("手眼标定计算器")
        print("="*60)
        
        # 1. 加载数据
        if not self.load_data():
            return False
        
        # 2. 计算标定
        if not self.calculate_handeye_calibration(method):
            return False
        
        # 3. 显示结果
        self.display_results()
        
        return True
    
    def test_calibration(self, test_image_path, camera_matrix, dist_coeffs):
        """测试标定结果"""
        if self.R_cam2gripper is None or self.t_cam2gripper is None:
            print("[错误] 请先计算标定矩阵")
            return
        
        # 检测棋盘格
        R_board2cam, t_board2cam, _ = self.extract_board_pose(
            test_image_path, camera_matrix, dist_coeffs
        )
        
        if R_board2cam is None or t_board2cam is None:
            print("[错误] 无法从测试图像中检测棋盘格")
            return
        
        # 计算棋盘格相对于基座的位置
        R_base2board = self.R_cam2gripper.T @ R_board2cam.T
        t_base2board = -R_base2board @ t_board2cam + self.t_cam2gripper
        
        print(f"\n棋盘格相对于基座的位置:")
        print(f"  位置: [{t_base2board.flatten()[0]:.3f}, {t_base2board.flatten()[1]:.3f}, {t_base2board.flatten()[2]:.3f}] m")

def main():
    """主函数"""
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='手眼标定计算器')
    parser.add_argument('--data_file', default = "./handeye_data_20251219_074001/captured_data.json",
                        help='数据文件路径 (JSON格式)')
    parser.add_argument('--method', default='daniilidis', 
                       choices=['tsai', 'park', 'horaud', 'andreff', 'daniilidis'],
                       help='手眼标定方法 (默认: daniilidis)')
    parser.add_argument('--pattern-size', nargs=2, type=int, default=[6, 10],
                       help='棋盘格内角点数量 (默认: 6 10)')
    parser.add_argument('--square-size', type=float, default=0.03,
                       help='棋盘格方格大小，单位: 米 (默认: 0.03)')
    
    args = parser.parse_args()
    
    # 检查依赖
    try:
        import cv2
    except ImportError:
        print("[错误] 需要安装OpenCV: pip install opencv-python")
        return
    
    # 创建标定器
    calibrator = HandEyeCalibrator(
        args.data_file, 
        pattern_size=tuple(args.pattern_size),
        square_size=args.square_size
    )
    
    # 运行标定
    calibrator.run_calibration(args.method)

if __name__ == '__main__':

    main()