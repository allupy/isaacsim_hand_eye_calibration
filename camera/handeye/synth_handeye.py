#!/usr/bin/env python3
"""合成手眼世界（纯几何 + ChArUco 渲染）—— 单测、位姿设计仿真、离线端到端共用。

不依赖相机和机器人。给定"真值"（相机位姿、板位姿）和采集位姿设计，生成与
真机采集**同格式**的样本（bTg / corners / ids），或渲染整帧画面（给 handeye_app
的离线端到端用）。眼在手外与眼在手上两种安装方式都支持。

可见性模型(与 OpenCV CharucoDetector 的行为一致, 由 test_solver.py 的 J 组用
渲染图实测核对):
  - marker 四个角都在画面内才会被检出;
  - chessboard 角点只要在画面内且**至少一个相邻 marker 被检出**就能插值出来。
"""
import math

import cv2
import numpy as np

import calib_poses
import solver

PX_PER_MM = 20                      # 板图渲染分辨率
MIN_CORNERS = 12                    # 与 handeye_app.MIN_CORNERS 一致


# ---------------------------------------------------------------- 位姿工具
def rot(axis, deg):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return solver.T_from_rotvec(axis * np.radians(deg), [0, 0, 0])[:3, :3]


def T_of(R, t):
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, float)
    T[:3, 3] = np.asarray(t, float)
    return T


def quat_to_T(pos, quat):
    """xyzw 四元数 + 位置 → 4x4（与 handeye_app.quat_pos_to_T 同式）。"""
    x, y, z, w = quat
    T = np.eye(4)
    T[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T[:3, 3] = pos
    return T


def T_to_quat(T):
    """旋转矩阵(或 4x4) → xyzw 四元数(与 quat_to_T 互逆)。"""
    R = np.asarray(T, float)[:3, :3]
    w = math.sqrt(max(0.0, 1.0 + np.trace(R))) / 2.0
    x = math.copysign(math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0,
                      R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0,
                      R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0,
                      R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return (q / np.linalg.norm(q)).tolist()


def quat_angle_deg(a, b):
    """两四元数(xyzw)夹角(度), 与 robot_bridge.quat_angle_between 同式。"""
    dot = max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))
    return math.degrees(2.0 * math.acos(abs(dot)))


def design_R(entry):
    """设计条目的旋转 Rz(yaw)·Ry(tilt_y)·Rx(tilt_x)（矩阵版, 与 compose 同式）。"""
    tx, ty, yaw, _ = entry
    return rot([0, 0, 1], yaw) @ rot([0, 1, 0], ty) @ rot([1, 0, 0], tx)


# ---------------------------------------------------------------- 可见性模型
def marker_adjacency(board):
    """每个 chessboard 角点相邻的 marker 下标。

    marker 的方格下标由 marker 中心反推; 角点落在该方格的哪个角上, 就算相邻。
    (OpenCV 内部用 getNearestMarkerIdx 表达同一件事, 但本机绑定没暴露。)
    """
    obj = solver.board_objpoints(board)
    s = board.getSquareLength()
    markers = np.asarray(board.getObjPoints(), dtype=np.float64)   # (M,4,3)
    # 全部换算成"方格下标"再比较(板参数来自 float32, 直接比坐标会被舍入误差坑)
    corner_cell = [tuple(int(round(v)) for v in (p[0] / s, p[1] / s)) for p in obj]
    adj = [[] for _ in range(len(obj))]
    for m, corners in enumerate(markers):
        ci = int(round(corners[:, 0].mean() / s - 0.5))
        cj = int(round(corners[:, 1].mean() / s - 0.5))
        cells = {(ci, cj), (ci + 1, cj), (ci + 1, cj + 1), (ci, cj + 1)}
        for c in range(len(obj)):
            if corner_cell[c] in cells:
                adj[c].append(m)
    return adj


def observable_ids(uv_corners, uv_markers, adj, w, h, margin=3.0):
    """按可见性模型给出能检出的角点 id 下标。

    实测规则(OpenCV 5.1.0 CharucoDetector 默认参数, test_solver.py J 组核对):
    角点在画面内, 且它的**两个相邻 marker 都**被检出(marker 四角都在画面内,
    且离边缘 >= ArUco 的 minDistanceToBorder=3px) —— 只检出一个时该角点不输出。
    ArUco 的边界检查是 min <= x <= w - min(画面连续坐标范围 [0, w)), 照此写。
    """
    def inside(p, m):
        return (p[..., 0] >= m) & (p[..., 0] <= w - m) \
            & (p[..., 1] >= m) & (p[..., 1] <= h - m)
    marker_ok = inside(uv_markers, margin).all(axis=1)            # (M,)
    corner_ok = inside(uv_corners, 0.0)
    return [c for c in range(len(uv_corners))
            if corner_ok[c] and all(marker_ok[m] for m in adj[c])]


# ---------------------------------------------------------------- 渲染
_BOARD_IMG = {}


def board_image(board):
    key = id(board)
    if key not in _BOARD_IMG:
        s = board.getSquareLength()
        nx, ny = board.getChessboardSize()
        w, h = int(round(nx * s * 1000 * PX_PER_MM)), int(round(ny * s * 1000 * PX_PER_MM))
        img = board.generateImage((w, h), marginSize=0, borderBits=1)
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _BOARD_IMG[key] = img
    return _BOARD_IMG[key]


def render_view(cTt, K, dist, image_size, board, depth_scale=0.001, background=128,
                blur_sigma=0.7, supersample=1):
    """把板按 cTt 画进一帧画面。返回 (BGR 图, 对齐深度 uint16)。

    平面板 + 针孔模型下单应是精确的, 精度只取决于重采样。对锐利的板图直接做
    双线性采样, 边缘位置会有 ~0.3px 且随位置变化的偏差(实测), 所以:
      ① 板图先按"最终像素里的点扩散"预模糊(镜头+像素积分的量级 σ≈0.7px);
      ② 在 supersample 倍画布上做双线性透视变形(信号已平滑, 插值近乎精确);
      ③ 面积插值降采样回目标分辨率。
    深度图在板的多边形内填板中心深度(打印比例校验只读中心小块)。
    """
    W, H = image_size
    S = int(supersample)
    img = board_image(board)
    hs, ws = img.shape[:2]
    s = board.getSquareLength()
    nx, ny = board.getChessboardSize()
    outer = np.array([[0, 0, 0], [nx * s, 0, 0], [nx * s, ny * s, 0], [0, ny * s, 0]], np.float64)
    rvec, tvec = solver.rotvec_from_T(cTt)
    # 超采样画布上的等效内参。resize 保持像素中心对齐: 画布坐标 = S·x + (S−1)/2,
    # 所以主点要加 (S−1)/2(漏掉它会带来 (1−1/S)/2 px 的整体偏移, 实测)
    KS = np.asarray(K, np.float64).copy()
    KS[0] *= S
    KS[1] *= S
    KS[0, 2] += (S - 1) / 2.0
    KS[1, 2] += (S - 1) / 2.0
    uv, _ = cv2.projectPoints(outer, rvec, tvec, KS, dist)
    uv = uv.reshape(-1, 2)
    color = np.full((H, W, 3), background, np.uint8)
    depth = np.zeros((H, W), np.uint16)
    depth_outer = (cTt[:3, :3] @ outer.T + cTt[:3, 3:]).T[:, 2]
    if (depth_outer > 0.05).all() and uv[:, 0].max() > 0 and uv[:, 0].min() < W * S \
            and uv[:, 1].max() > 0 and uv[:, 1].min() < H * S:
        width_px = max(np.linalg.norm(uv[1] - uv[0]), np.linalg.norm(uv[2] - uv[3])) / S
        # ① 预模糊: 让板图在"最终像素"尺度上的点扩散达到 blur_sigma
        if blur_sigma > 0:
            sig = blur_sigma * ws / max(width_px, 1.0)
            img = cv2.GaussianBlur(img, (0, 0), sig)
        # 板图缩放到画布上目标宽度的 ~1.5 倍
        k = float(np.clip(1.5 * width_px * S / ws, 0.02, 8.0))
        if k != 1.0:
            img = cv2.resize(img, (max(2, int(round(ws * k))), max(2, int(round(hs * k)))),
                             interpolation=cv2.INTER_AREA)
        hs, ws = img.shape[:2]
        # 板的外沿是像素 0 的外侧边 = 像素中心坐标里的 −0.5(resize 保持这一对齐)
        src = np.array([[-0.5, -0.5], [ws - 0.5, -0.5], [ws - 0.5, hs - 0.5],
                        [-0.5, hs - 0.5]], np.float32)
        M = cv2.getPerspectiveTransform(src, uv.astype(np.float32))
        # 边缘复制: 板图外的像素延续板边, 模糊后才不会在板边出现黑边
        canvas = cv2.warpPerspective(img, M, (W * S, H * S), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.warpPerspective(np.full((hs, ws), 255, np.uint8), M, (W * S, H * S),
                                   flags=cv2.INTER_NEAREST, borderValue=0)
        if S > 1:
            canvas = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_AREA)
        gray = np.where(mask >= 128, canvas, background).astype(np.uint8)
        color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # 深度: 板所在平面的逐像素深度(板斜着时各处深度不同, 填常量会让验证测试失真)
        uv_final = (uv + 0.5) / S - 0.5
        _fill_plane_depth(depth, uv_final, cTt, K, depth_scale)
    return color, depth


def _fill_plane_depth(depth, quad_uv, cTt, K, depth_scale):
    """把板平面的深度写进深度图: 平面方程 n·X = n·t, 像素 (u,v) 的视线 X = z·K⁻¹(u,v,1)。"""
    h, w = depth.shape
    x0, y0 = np.floor(quad_uv.min(axis=0)).astype(int)
    x1, y1 = np.ceil(quad_uv.max(axis=0)).astype(int) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return
    K = np.asarray(K, np.float64)
    us, vs = np.meshgrid(np.arange(x0, x1, dtype=np.float64),
                         np.arange(y0, y1, dtype=np.float64))        # 像素中心 = 整数坐标
    dirs = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], -1)
    n = cTt[:3, :3] @ np.array([0.0, 0.0, 1.0])                       # 板法线(相机系)
    d = float(n @ cTt[:3, 3])
    denom = dirs @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        z = d / denom
    inside = np.zeros(z.shape, np.uint8)                           # 只覆盖包围盒
    cv2.fillConvexPoly(inside, np.round(quad_uv - [x0, y0]).astype(np.int32), 1)
    z[(inside == 0) | (denom * d <= 0) | (z <= 0.05)] = 0.0
    depth[y0:y1, x0:x1] = np.round(z / depth_scale).astype(np.uint16)


# ---------------------------------------------------------------- 合成世界
class SynthWorld:
    """给定真值的合成手眼世界。

    eye_to_hand: 相机固定在基座系(bTc_true), 板夹在 TCP 上(gTt_true)。
    eye_in_hand: 相机刚性装在 TCP 上(gTc_true), 板平放固定在桌面(bTt_true)。

    真值的 X/Z 命名与 solver 一致: X = 相机位姿(基座系或 TCP 系), Z = 板位姿。
    bTg_ref 是"基准位姿": eye_in_hand 时相机正对板中心、距离 distance。
    """

    def __init__(self, mount, board, K, image_size, distance=0.35, rng=None,
                 cam_offset=(0.012, -0.034, -0.075), cam_tilt_deg=(6.0, -8.0),
                 cam_roll_deg=90.0, board_yaw_deg=15.0):
        if mount not in solver.MOUNTS:
            raise ValueError(f"未知 mount {mount!r}")
        self.mount, self.board = mount, board
        self.K = np.asarray(K, np.float64)
        self.dist = np.zeros(5)
        self.image_size = tuple(image_size)
        self.rng = rng or np.random.default_rng(0)
        self.adj = marker_adjacency(board)
        self.markers = np.asarray(board.getObjPoints(), dtype=np.float64)
        self.obj = solver.board_objpoints(board)
        self.distance = distance
        if mount == "eye_to_hand":
            self._make_eye_to_hand()
        else:
            self._make_eye_in_hand(cam_offset, cam_tilt_deg, cam_roll_deg, board_yaw_deg)

    # ---- 真值构造 ----
    def _make_eye_to_hand(self):
        """沿用 test_solver.make_world 的几何量级(相机在板上方 0.5m 俯视)。

        板系 z 轴指向板内(背对看印刷面的人), 印有图案的一面在 -z 侧。要让上方的
        相机看到图案面: 板的 z 轴朝下(gTt 里加一个 Rx(180°)), 相机光轴沿 +z_board
        朝下、位置在板中心上方 0.5m。原 make_world 只做投影、不在乎正反面, 这里的
        相机却在板的背面一侧 —— 渲染整帧时就会画出左右镜像的板(marker 全部检不出)。
        """
        bTg0 = T_of(np.eye(3), [0.40, 0.0, 0.30])            # tool z 朝上
        gTt = T_of(rot([1, 0, 0], 15) @ rot([0, 1, 0], 10) @ rot([1, 0, 0], 180),
                   [0.01, 0.02, 0.12])
        center = (bTg0 @ gTt @ np.append(self.obj.mean(axis=0), 1.0))[:3]
        n = (bTg0 @ gTt @ np.array([0.0, 0.0, 1.0, 0]))[:3]   # 板 z 轴(基座系), 朝下
        z_cam = n / np.linalg.norm(n)                        # 沿 +z_board 看 = 看印刷面
        x_cam = np.cross([1.0, 0.0, 0.0], z_cam)
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        bTc = T_of(np.column_stack([x_cam, y_cam, z_cam]), center - 0.50 * z_cam)
        self.X_true, self.Z_true, self.bTg_ref = bTc, gTt, bTg0

    def _make_eye_in_hand(self, cam_offset, cam_tilt_deg, cam_roll_deg, board_yaw_deg):
        # 相机在 TCP 系: 原点后上方几 cm、光轴相对工具 z 略偏、绕光轴任意滚转
        R = rot([0, 0, 1], cam_roll_deg) @ rot([0, 1, 0], cam_tilt_deg[1]) \
            @ rot([1, 0, 0], cam_tilt_deg[0])
        gTc = T_of(R, cam_offset)
        # 板平放在桌面(z=0), 板面朝上: 板系 x 右 y 下 z 朝里 => Rz(yaw)·Rx(180°)
        bTt = T_of(rot([0, 0, 1], board_yaw_deg) @ rot([1, 0, 0], 180), [0.45, 0.05, 0.0])
        center = (bTt @ np.append(self.obj.mean(axis=0), 1.0))[:3]
        # 基准位姿: 相机在板中心正上方 distance 处、竖直向下看
        R_cam = np.column_stack([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        bTc_ref = T_of(R_cam, center + [0.0, 0.0, self.distance])
        self.X_true, self.Z_true = gTc, bTt
        self.bTg_ref = bTc_ref @ solver.T_inv(gTc)

    # ---- 几何 ----
    def pose_matrix(self, entry, offset_frame):
        """设计条目 → 末端位姿(矩阵版 compose)。"""
        bTg0 = self.bTg_ref
        off = np.asarray(entry[3], float)
        if offset_frame == "tool":
            off = bTg0[:3, :3] @ off
        return T_of(np.eye(3), off) @ bTg0 @ T_of(design_R(entry), [0, 0, 0])

    def cam_Tt(self, bTg):
        """板在相机系的位姿 cTt (X_cam = cTt @ X_board)。"""
        if self.mount == "eye_to_hand":
            return solver.T_inv(self.X_true) @ bTg @ self.Z_true
        return solver.T_inv(self.X_true) @ solver.T_inv(bTg) @ self.Z_true

    def project(self, cTt):
        rvec, tvec = solver.rotvec_from_T(cTt)
        uv_c, _ = cv2.projectPoints(self.obj, rvec, tvec, self.K, self.dist)
        uv_m, _ = cv2.projectPoints(self.markers.reshape(-1, 3), rvec, tvec, self.K, self.dist)
        return uv_c.reshape(-1, 2), uv_m.reshape(-1, 4, 2)

    def observe(self, bTg):
        """该位姿下能检出的角点 (ids, corners)。"""
        cTt = self.cam_Tt(bTg)
        uv_c, uv_m = self.project(cTt)
        W, H = self.image_size
        if cTt[2, 3] <= 0.05:
            return [], np.zeros((0, 2))
        ids = observable_ids(uv_c, uv_m, self.adj, W, H)
        return ids, uv_c[ids]

    # ---- 批量生成样本 ----
    def make_samples(self, design, offset_frame, sigma_px=0.3, min_corners=MIN_CORNERS,
                     noise=None):
        """按位姿设计生成样本(格式同 handeye_app 采集)。

        noise(px, n) 角点噪声函数, 默认高斯; 返回 (samples, skipped 下标)。
        """
        noise = noise or (lambda n: self.rng.normal(0.0, sigma_px, (n, 2)))
        samples, skipped = [], []
        for idx, entry in enumerate(design):
            bTg = self.pose_matrix(entry, offset_frame)
            ids, uv = self.observe(bTg)
            if len(ids) < min_corners:
                skipped.append(idx)
                continue
            uv = uv + noise(len(ids))
            samples.append({"index": idx, "bTg": bTg.tolist(),
                            "ids": [int(i) for i in ids],
                            "corners": uv.tolist(), "n_corners": len(ids)})
        return samples, skipped

    def render(self, bTg):
        """整帧画面: (BGR uint8, 深度 uint16)。"""
        return render_view(self.cam_Tt(bTg), self.K, self.dist, self.image_size,
                           self.board)
