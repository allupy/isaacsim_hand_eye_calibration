## FR3 实机标定

[FR3 + RealSense 实机标定说明](camera/handeye/README.md)涵盖腕部相机和固定相机两种安装方式。部署时将本分支的 `camera/handeye` 目录放到现有 `franka_ros2` 工作区的 `camera/handeye` 位置。采样图像、实机外参和可选的 SAM 权重需在本地准备。

# 在isaacsim 中完成手眼标定

## 1.放置 添加了摄像头的机械臂资产进入世界舞台

> ur5_depth.usd # 添加了夹爪和摄像头,以及标定版;摄像头和机械臂关节都完成了动作图的发布


注意,添加地面以保证正常的物理反馈


![alt text](./img/image-4.png)

> 棋盘格尺寸:6*10,边长0.03m

机械臂控制需要用到ros2以及moveit,请确保安装成功,并且能够在
> ros2 topic list 

中看到需要订阅的摄像头节点/rgb,以及机械臂控制节点

## 2. 启动仿真以及moveit,完成数据采集

打开终端,进入ros2的工作区,运行机械臂运动控制,实现多角度照片拍摄
>contro.py

## 3.根据采集到的数据完成手眼转换矩阵计算

> process.py

注意修改数据集文件路径 --data_file

## 4. 可选 验证

> diagnose.py # 一个可视化的,实时棋盘格位置姿态检测脚本

注意在代码中放入之前得到的手眼转换矩阵计算

### 手眼标定中容易忽视的问题-棋盘格的对称性

棋盘格位置姿态由于中心180度对称,不容易分辨正反,需要添加参考物
![alt text](./img/image-2.png)
![alt text](./img/image-3.png)

以上两张图片中,棋盘位姿不一致,出现了旋转180度的翻转


git remote add origin https://github.com/allupy/isaacsim_hand_eye_calibration.git




