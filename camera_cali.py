#!/usr/bin/env python3
# calibrate_camera.py
import cv2
import numpy as np
import glob
import os

def calibrate_camera(image_dir, pattern_size=(6, 10), square_size=0.03):
    """精确标定相机内参"""
    
    # 获取所有图像
    images = glob.glob(os.path.join(image_dir, "*.jpg"))
    print(f"找到 {len(images)} 张图像")
    
    # 准备标定数据
    objpoints = []  # 3D点
    imgpoints = []  # 2D点
    
    for i, fname in enumerate(images):
        img = cv2.imread(fname)
        if img is None:
            continue
            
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
            
            # 生成3D点
            objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
            objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
            objp *= square_size
            
            objpoints.append(objp)
            imgpoints.append(corners_refined)
            
            print(f"  图像 {i+1}: 检测成功")
        else:
            print(f"  图像 {i+1}: 检测失败 - {os.path.basename(fname)}")
    
    if len(objpoints) < 10:
        print("错误: 有效图像不足，需要至少10张")
        return None, None
    
    # 标定相机
    print(f"\n使用 {len(objpoints)} 张图像进行相机标定...")
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, gray.shape[::-1], None, None
    )
    
    print(f"\n=== 相机标定结果 ===")
    print(f"重投影误差: {ret:.4f} 像素")
    print("期望: < 0.5 像素")
    
    print(f"\n相机内参矩阵:")
    print(f"fx = {mtx[0,0]:.2f}")
    print(f"fy = {mtx[1,1]:.2f}")
    print(f"cx = {mtx[0,2]:.2f}")
    print(f"cy = {mtx[1,2]:.2f}")
    
    print(f"\n畸变系数 (k1,k2,p1,p2,k3):")
    print(f"[{dist[0,0]:.6f}, {dist[0,1]:.6f}, {dist[0,2]:.6f}, {dist[0,3]:.6f}, {dist[0,4]:.6f}]")
    
    # 验证：计算每个图像的重投影误差
    print(f"\n=== 各图像误差验证 ===")
    mean_error = 0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
        mean_error += error
        print(f"  图像 {i+1}: {error:.4f} 像素")
    
    print(f"\n平均重投影误差: {mean_error/len(objpoints):.4f} 像素")
    
    return mtx, dist

if __name__ == "__main__":
    # 使用您采集的图像
    image_dir = "./handeye_data_20251217_112040/images"
    mtx, dist = calibrate_camera(image_dir, pattern_size=(6, 10), square_size=0.03)
    
    if mtx is not None:
        print(f"\n=== 标定完成 ===")
        print("将以下参数替换到手眼标定数据中:")
        print(f"相机矩阵: {mtx.tolist()}")
        print(f"畸变系数: {dist.flatten().tolist()}")



#相机矩阵: [[634.165821427196, 0.0, 636.8610491500791], [0.0, 634.0985503275863, 357.7665813647669], [0.0, 0.0, 1.0]]
#畸变系数: [0.0028141594696008986, -0.006156795039937514, -0.0006492150364271804, -0.0012946439050663806, 0.003993861075015315]

