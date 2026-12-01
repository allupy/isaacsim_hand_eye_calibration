#!/usr/bin/env python3
"""手眼标定求解管线。相机装在臂外(眼在手外)还是装在腕上(眼在手上)共用同一个
求解器 —— 两者是同一个方程的对偶:

    眼在手外 eye_to_hand (相机固定, 标定板夹在夹爪上):
        inv(bTg_i) · X · cTt_i = Z      X = bTc(相机在基座系)  Z = gTt(板在 TCP 系)
    眼在手上 eye_in_hand (相机刚性装在 TCP 上, 标定板固定在桌面):
        gTb_i · X · cTt_i = Z           X = gTc(相机在 TCP 系)  Z = bTt(板在基座系)

第二式就是第一式把 bTg_i 换成 inv(bTg_i)。所以 solve(mount="eye_in_hand") 只是把
每个样本的 bTg 取逆再喂给同一套代码, 解出的 X/Z 改名输出, 数值流程完全一致
(两份约定都由 test_solver.py 的合成数据锁死)。

输入 samples（list[dict]，每条一个采样位姿）:
    bTg      : (4,4) 末端(TCP)在基座坐标系下的位姿（/compute_fk 正解，点变换 X_base = bTg @ X_tcp）
    corners  : (N,2) ChArUco 角点像素坐标
    ids      : (N,)   角点 id（对应 board.getChessboardCorners() 下标）

求解链条:
    1. 内参: 出厂内参与 cv2.calibrateCamera 自标定同口径比较, 以角点噪声底为裁判取优
    2. 初值: 逐帧 cv2.solvePnP -> cTt; RANSAC + Park-Martin 线性解 + 闭环 LM
       (OpenCV 5.1.0 pip 轮子的 calibrateHandEye 系列绑定实测损坏, 故自实现)
    3. 精化: 像素空间光束法平差(先纯最小二乘找盆地, 再 Huber 抗差)
    4. 剔离群视图后重解; 双链残差自检(离谱即报错); 留一法不确定度

矩阵约定（由 test_solver.py 的合成数据锁死，勿随意改动）:
    眼在手外: bTc: X_base = bTc @ X_cam;  gTt: X_tcp = gTt @ X_board
    眼在手上: gTc: X_tcp  = gTc @ X_cam;  bTt: X_base = bTt @ X_board
              (gTc 相对 /compute_fk 用的 TCP 连杆, 默认 fr3_hand_tcp; 机械臂当前
               位姿 bTg 由 FK 实时给出: X_base = bTg · gTc · X_cam)
"""
import json
import os
import time

import cv2
import numpy as np

# 与 make_board.py 的板参数保持一致（board_spec.json 为准，这里是回退默认值）
DEFAULT_BOARD_SPEC = {
    "squares": [7, 5],
    "square_mm": 25.0,
    "marker_mm": 20.0,
    "dict": "DICT_5X5_100",
}


# ---------------------------------------------------------------- 4x4 位姿工具
def T_from_rotvec(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))[0]
    T[:3, 3] = np.asarray(tvec, dtype=np.float64).ravel()
    return T


def rotvec_from_T(T):
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    return rvec.ravel(), T[:3, 3]


def T_inv(T):
    """刚体变换求逆（比 np.linalg.inv 数值更稳，接受 ndarray/list）。"""
    T = np.asarray(T, np.float64)
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def T_pos_deg(a, b):
    """两个 4x4 位姿的差异：平移 (m) 与旋转 (deg)。"""
    d_t = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    R = a[:3, :3].T @ b[:3, :3]
    ang = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    return d_t, float(np.degrees(ang))


MOUNTS = ("eye_to_hand", "eye_in_hand")

# 眼在手上留一法的测试点深度(m): 相机系光轴上的点, 另在最浅/最深处取画幅四角。
# 腕部相机的工作距离近(D405 0.07~0.5m, D435I 定焦 >=0.4m 才锐), 20/35/50cm 覆盖两者。
EIH_TEST_DEPTHS = (0.20, 0.35, 0.50)
# 眼在手上质量分级(留一法点位漂移, 所有测试点取最大)。腕部相机离板近、板在画面里
# 大, 精度量级远好于眼在手外, 阈值相应收紧。数值依据(calib_design_study.py 的退化
# 场景, 留一法用与主流程同一套收敛重解): 健康数据自评 ~0.035mm(真实 ~0.05mm) → good;
# 图像糊到 σ=1.5px 自评 0.2~0.3mm(真实 0.3~0.45mm) → good; σ=3px 自评 1.3~2.3mm
# (真实 1.6~2.5mm) → 必须落到 fair, 所以 good 上限定 0.8mm; 机械臂位姿带 1mm/0.2°
# 误差时自评 4.6~6.9mm(真实 6~12mm) → poor。留一法约为真实误差的 1/1.1~1/1.8。
EIH_GOOD_MM, EIH_FAIR_MM = 0.8, 3.0


# ---------------------------------------------------------------- 标定板
def load_board(spec=None):
    """按 spec（board_spec.json 内容或默认值）构建 CharucoBoard。"""
    spec = spec or DEFAULT_BOARD_SPEC
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dict"]))
    board = cv2.aruco.CharucoBoard(
        (int(spec["squares"][0]), int(spec["squares"][1])),
        float(spec["square_mm"]) * 1e-3,
        float(spec["marker_mm"]) * 1e-3,
        dictionary,
    )
    return board


def board_objpoints(board):
    """全部 ChArUco 角点在板坐标系下的 3D 坐标 (N,3)，按角点 id 索引。"""
    return np.asarray(board.getChessboardCorners(), dtype=np.float64)


def board_spec_of(board):
    """从 CharucoBoard 对象反推规格, 供结果元数据用。

    换板(如 7x5@25mm → 8x10@24mm, 角点 24→63)时结果里必须记实际用的板,
    不能写死 DEFAULT_BOARD_SPEC。字典名无法从对象反查, 由调用方(app)用完整 spec 覆盖。
    """
    nx, ny = board.getChessboardSize()
    return {"squares": [int(nx), int(ny)],
            "square_mm": round(float(board.getSquareLength()) * 1000, 4),
            "marker_mm": round(float(board.getMarkerLength()) * 1000, 4),
            "chessboard_corners": int(len(board.getChessboardCorners()))}


def detect_charuco(image, board, detector=None):
    """检测灰度/彩色图中的 ChArUco 角点。返回 (corners Nx2, ids N,)。"""
    if detector is None:
        detector = cv2.aruco.CharucoDetector(board)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _, _ = detector.detectBoard(image)
    if ids is None or len(ids) == 0:
        return np.empty((0, 2), np.float32), np.empty((0,), np.int32)
    return corners.reshape(-1, 2), ids.ravel()


# ---------------------------------------------------------------- PnP
def _finite(v):
    return np.all(np.isfinite(np.asarray(v, np.float64)))


def pnp_pose(objp, imgp, K, dist):
    """解平面目标 PnP（板在相机系位姿）。IPPE 闭式解 + ITERATIVE 精化。"""
    objp = np.ascontiguousarray(np.asarray(objp, np.float64))
    imgp = np.ascontiguousarray(np.asarray(imgp, np.float64))
    ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok or not (_finite(rvec) and _finite(tvec)):
        # IPPE 在"相机严格正对板"时会返回 NaN(零噪声的合成/仿真数据必现, 实测)。
        # 眼在手上恰好以正对板的位姿为中心, 所以兜一层底: 退到迭代法。
        ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or not (_finite(rvec) and _finite(tvec)):
        raise RuntimeError("solvePnP 失败（角点质量差?）")
    # 用闭式解作初值做一次迭代精化
    cv2.solvePnP(objp, imgp, K, dist, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE)
    return T_from_rotvec(rvec, tvec), rvec, tvec


# ---------------------------------------------------------------- 内参
def calibrate_intrinsics(samples, board, image_size):
    """用全部样本的 ChArUco 角点标定内参。返回 K, dist。"""
    obj = board_objpoints(board)
    objpts, imgpts = [], []
    for s in samples:
        objpts.append(np.ascontiguousarray(obj[np.asarray(s["ids"], int)], np.float32))
        imgpts.append(np.ascontiguousarray(
            np.asarray(s["corners"], np.float32).reshape(-1, 1, 2)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-6)
    _, K, dist, _, _ = cv2.calibrateCamera(
        objpts, imgpts, image_size, None, None, criteria=criteria)
    return K, np.asarray(dist).ravel()


def mean_repr_px(samples, board, K, dist):
    """统一口径比较内参优劣：逐帧 solvePnP 后的平均重投影像素误差。"""
    obj = board_objpoints(board)
    errs = []
    for s in samples:
        objp = obj[np.asarray(s["ids"], int)]
        cTt, rvec, tvec = pnp_pose(objp, s["corners"], K, dist)
        proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
        errs.append(np.linalg.norm(proj.reshape(-1, 2)
                                   - np.asarray(s["corners"], np.float64), axis=1).mean())
    return float(np.mean(errs)) if errs else float("nan")


# ---------------------------------------------------------------- 手眼
def solve_pnp_all(samples, board, K, dist):
    """逐帧解板在相机坐标系下的位姿 cTt（solvePnP 原始方向: X_cam = cTt @ X_board）。"""
    obj = board_objpoints(board)
    poses = []
    for s in samples:
        objp = obj[np.asarray(s["ids"], int)]
        cTt, _, _ = pnp_pose(objp, s["corners"], K, dist)
        poses.append(cTt)
    return poses


def _log_so3(R):
    return cv2.Rodrigues(np.asarray(R, np.float64))[0].ravel()


def _so3_mean(R_list):
    """旋转平均（投影到 SO(3) 的算术均值）。"""
    M = np.mean([R[:3, :3] for R in R_list], axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    return R


def _solve_handeye_linear(bTg_list, cTt_list):
    """Park-Martin 线性解 AX=XB。

    眼在手外闭环: gTb_i · bTc · cTt_i = gTt（常数）
    两两做差得: A_ij · X = X · B_ij, 其中 X = bTc,
        A_ij = inv(gTb_j) · gTb_i,  B_ij = cTt_j · inv(cTt_i)
    旋转: log(A_ij) 的轴角向量 α 与 log(B_ij) 的 β 满足 α = X_R · β
          -> 正交 Procrustes（SVD）
    平移: (I - R_A) t_X = R_X t_B - t_A -> 线性最小二乘
    """
    gTb_list = [T_inv(np.asarray(b, np.float64)) for b in bTg_list]
    alphas, betas = [], []
    tA_rows, tB_rows = [], []                     # 平移方程 (I - R_A) tX = R_X tB - t_A
    for j in range(len(gTb_list)):
        for i in range(j):
            A = T_inv(gTb_list[j]) @ gTb_list[i]
            B = np.asarray(cTt_list[j], np.float64) @ T_inv(np.asarray(cTt_list[i], np.float64))
            alphas.append(_log_so3(A[:3, :3]))
            betas.append(_log_so3(B[:3, :3]))
            tA_rows.append(A)
            tB_rows.append(B)

    # 旋转: min Σ ||α_k − R β_k||²  ->  C = Σ β α^T = U S V^T, R = V U^T
    C = np.zeros((3, 3))
    for a, b in zip(alphas, betas):
        C += np.outer(b, a)
    U, _, Vt = np.linalg.svd(C)
    D = np.diag([1.0, 1.0, np.linalg.det(Vt.T @ U.T)])
    RX = Vt.T @ D @ U.T

    # 平移: (I − R_A) t_X = t_A − R_X t_B
    L, rhs = [], []
    for A, B in zip(tA_rows, tB_rows):
        L.append(np.eye(3) - A[:3, :3])
        rhs.append(A[:3, 3] - RX @ B[:3, 3])
    L = np.asarray(L).reshape(-1, 3)
    rhs = np.asarray(rhs).reshape(-1, 1)
    tX, *_ = np.linalg.lstsq(L, rhs, rcond=None)

    X = np.eye(4)
    X[:3, :3] = RX
    X[:3, 3] = tX.ravel()
    return X


def _closure(pX, pZ, bTg_list, cTt_list, X0, Z0):
    """残差: r_i = [log(R_err), t_err] of inv(bTg_i)·X·cTt_i·Z⁻¹（应为恒等）。"""
    X = _exp_se3(pX) @ X0
    Z = _exp_se3(pZ) @ Z0
    out = []
    for bTg, cTt in zip(bTg_list, cTt_list):
        M = T_inv(np.asarray(bTg, np.float64)) @ X @ np.asarray(cTt, np.float64) @ T_inv(Z)
        out.append(np.concatenate([_log_so3(M[:3, :3]), M[:3, 3]]))
    return np.asarray(out)


def _exp_se3(p):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(p[:3], np.float64))[0]
    T[:3, 3] = p[3:6]
    return T


def _closure_res_per_sample(X, Z, bTg_list, cTt_list):
    """逐样本闭环残差范数（rad/m 混合 6 向量）。"""
    out = []
    for bTg, cTt in zip(bTg_list, cTt_list):
        M = T_inv(bTg) @ X @ cTt @ T_inv(Z)
        out.append(np.linalg.norm(np.concatenate([_log_so3(M[:3, :3]), M[:3, 3]])))
    return np.asarray(out)


def _robust_init(bTg_list, cTt_list, trials=30, subset=11, thr=0.008):
    """RANSAC 一致性初始化：随机大子集跑线性解，内点数最多者胜出。

    Park-Martin 线性解本身不抗差，一个被污染的机器人位姿就能把初始化
    带进错误盆地；随机子集 + 全体内点投票可避开。子集取大（~2/3）：
    小子集的线性解自身噪声太大，共识分不聚焦。
    """
    N = len(bTg_list)
    rng = np.random.default_rng(7)
    best_X, best_score = None, -1
    for _ in range(trials):
        sel = sorted(rng.choice(N, min(subset, N), replace=False))
        try:
            Xc = _solve_handeye_linear([bTg_list[i] for i in sel],
                                       [cTt_list[i] for i in sel])
        except np.linalg.LinAlgError:
            continue
        Zs = [T_inv(bTg_list[i]) @ Xc @ cTt_list[i] for i in sel]
        Zc = np.mean(Zs, axis=0)
        Zc[:3, :3] = _so3_mean(Zs)
        res = _closure_res_per_sample(Xc, Zc, bTg_list, cTt_list)
        score = int((res < thr).sum())
        if score > best_score:
            best_X, best_score = Xc, score
    if best_X is None:
        best_X = _solve_handeye_linear(bTg_list, cTt_list)
    return best_X


def solve_handeye(bTg_list, cTt_list, refine_iters=15):
    """眼在手外手眼求解（自实现，不依赖 OpenCV 手眼函数）。

    输入: bTg_i（末端在基座系位姿）、cTt_i（板在相机系位姿）
    返回: bTc（相机在基座系）、gTt（板在 TCP 系）

    三阶段: RANSAC 一致性初始化 -> Park-Martin 线性解 -> 闭环方程
    inv(bTg_i)·bTc·cTt_i = gTt 上的 Levenberg-Marquardt 精化
    （有限差分雅可比、LTS 硬截断权重：残差最大的少数帧不进目标函数，
    离群帧无法被吸收，其残差随后在 solve() 里被硬剔除）。
    眼在手上经 solve() 取逆后走的是同一个函数(对偶, 见模块 docstring)。
    注: OpenCV 5.1.0 pip 轮子的 calibrateHandEye/calibrateRobotWorldHandEye
    绑定实测损坏（原生问题解错、method 参数无效），故自行实现。
    """
    bTg_list = [np.asarray(b, np.float64) for b in bTg_list]
    cTt_list = [np.asarray(c, np.float64) for c in cTt_list]

    X = _robust_init(bTg_list, cTt_list)
    Zs = [T_inv(b) @ X @ c for b, c in zip(bTg_list, cTt_list)]
    Z = np.mean(Zs, axis=0)
    Z[:3, :3] = _so3_mean(Zs)

    # LM + LTS 截断精化 (12 参数: X 6 + Z 6 的 se3 左扰动)
    N = len(bTg_list)
    n_trim = max(1, N // 8)                      # 每次迭代剔除最差的 ~12%
    keep = max(N - n_trim, 4)
    p = np.zeros(12)
    lam = 1e-4

    def closure_at(pp):
        return _closure(pp[:6], pp[6:], bTg_list, cTt_list, X, Z)

    r_mat = closure_at(p)
    for _ in range(refine_iters):
        # LTS 截断: 残差最小的 keep 帧进目标函数, 其余权重 0
        norms = np.linalg.norm(r_mat, axis=1)
        order = np.argsort(norms)
        w = np.zeros(N)
        w[order[:keep]] = 1.0

        def trimmed_cost(rr, ww):
            return float(((rr * ww[:, None]) ** 2).sum())

        c0 = trimmed_cost(r_mat, w)
        r = (r_mat * w[:, None]).ravel()
        J = np.zeros((r.size, 12))
        for k in range(12):
            dp = np.zeros(12)
            dp[k] = 1e-6
            d = _closure(p[:6] + dp[:6], p[6:] + dp[6:], bTg_list, cTt_list, X, Z) - r_mat
            J[:, k] = (d * w[:, None]).ravel() / 1e-6
        try:
            step = np.linalg.solve(J.T @ J + lam * np.eye(12), -(J.T @ r))
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        # LM: 按同一截断集比较代价, 下降则接受并放宽, 否则回退并收紧
        r1 = closure_at(p + step)
        if trimmed_cost(r1, w) <= c0:
            p, r_mat = p + step, r1
            lam = max(lam * 0.3, 1e-9)
        else:
            lam = min(lam * 10.0, 1e6)
            continue
        if np.linalg.norm(step) < 1e-12:
            break

    X = _exp_se3(p[:6]) @ X
    Z = _exp_se3(p[6:]) @ Z
    return X, Z


def chain_residuals_mm(bTg_list, cTt_list, bTc, gTt, pts_t):
    """双链残差：板角点经两条链到基座坐标的偏差 (mm)。

    相机链: X_b = bTc  @ cTt_i @ X_t
    机器人链: X_b = bTg_i @ gTt @ X_t
    每样本返回 {mean, max}（角点平均/最大偏差）。
    """
    pts_h = np.column_stack([np.asarray(pts_t, np.float64),
                             np.ones(len(pts_t))])              # (N,4) 齐次
    out = []
    for bTg, cTt in zip(bTg_list, cTt_list):
        Xa = (bTc @ cTt @ pts_h.T).T[:, :3]       # 相机链
        Xb = (bTg @ gTt @ pts_h.T).T[:, :3]       # 机器人链
        e = np.linalg.norm(Xa - Xb, axis=1) * 1000.0
        out.append({"mean": float(e.mean()), "max": float(e.max())})
    return out


# ---------------------------------------------------------------- 光束法平差
def _ba_residuals(p, bTg_list, corners_list, ids_list, obj, K, dist, X0, Z0,
                  huber_px, fit_k1=False):
    """全部角点的重投影残差(像素, 逐角点 Huber 加权)。

    p: 12 维 se3 左扰动(bTc 6, gTt 6); fit_k1 时追加第 13 维 = 径向畸变 k1。
    与闭环残差的本质区别: 在像素空间度量, 自动给"板远/小/斜"的视图降权,
    并正确处理 PnP 沿光轴误差远大于横向的各向异性 —— 闭环 LM 把旋转(1 rad)
    与平移(1 m)等权, 是次优估计。
    """
    X = _exp_se3(p[:6]) @ X0
    Z = _exp_se3(p[6:12]) @ Z0
    if fit_k1:
        dist = np.array([p[12], 0.0, 0.0, 0.0, 0.0])
    cTb = T_inv(X)
    out = []
    for bTg, corners, ids in zip(bTg_list, corners_list, ids_list):
        rvec, tvec = rotvec_from_T(cTb @ bTg @ Z)
        proj, _ = cv2.projectPoints(obj[ids], rvec, tvec, K, dist)
        out.append((proj.reshape(-1, 2) - corners).ravel())
    r = np.concatenate(out).reshape(-1, 2)
    nrm = np.linalg.norm(r, axis=1)
    w = np.minimum(1.0, huber_px / np.maximum(nrm, 1e-9))
    return (r * w[:, None]).ravel()


def bundle_adjust(bTg_list, corners_list, ids_list, obj, K, dist, bTc, gTt,
                  iters=30, huber_px=3.0, fit_k1=False):
    """光束法平差: 在 (bTc, gTt) 上最小化全部角点重投影误差(Huber)。

    返回 (bTc, gTt, rms_px[, k1])。bTg_i 由机器人给定不是未知量, 所以只有
    12 个参数; fit_k1=True 时把径向畸变 k1 也当未知量(用于检验"畸变被当成 0"
    是否成立 —— 每帧姿态被机器人位姿约束, 条件数远好于单独的内参标定)。
    """
    n_par = 13 if fit_k1 else 12
    args = (bTg_list, corners_list, ids_list, obj, K, dist, bTc, gTt, huber_px, fit_k1)
    p = np.zeros(n_par)
    lam = 1e-3
    r = _ba_residuals(p, *args)
    c0 = float(r @ r)
    for _ in range(iters):
        J = np.zeros((r.size, n_par))
        for k in range(n_par):
            dp = np.zeros(n_par)
            dp[k] = 1e-6
            J[:, k] = (_ba_residuals(p + dp, *args) - r) / 1e-6
        try:
            step = np.linalg.solve(J.T @ J + lam * np.eye(n_par), -(J.T @ r))
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        r1 = _ba_residuals(p + step, *args)
        c1 = float(r1 @ r1)
        if c1 < c0:
            p, r, c0 = p + step, r1, c1
            lam = max(lam * 0.3, 1e-9)
            if np.linalg.norm(step) < 1e-10:
                break
        else:
            lam = min(lam * 10.0, 1e6)
    bTc = _exp_se3(p[:6]) @ bTc
    gTt = _exp_se3(p[6:12]) @ gTt
    d_eff = np.array([p[12], 0.0, 0.0, 0.0, 0.0]) if fit_k1 else dist
    raw = _ba_residuals(np.zeros(n_par), bTg_list, corners_list, ids_list, obj, K,
                        d_eff, bTc, gTt, 1e9, fit_k1)     # huber=极大 => 不加权
    rms = float(np.sqrt(np.mean(raw ** 2)))
    return (bTc, gTt, rms, float(p[12])) if fit_k1 else (bTc, gTt, rms)


def per_view_rms(bTg_list, corners_list, ids_list, obj, K, dist, bTc, gTt):
    """各视图的角点重投影 RMS(像素) —— 用来找拖后腿的视图。"""
    cTb = T_inv(bTc)
    out = []
    for bTg, corners, ids in zip(bTg_list, corners_list, ids_list):
        rvec, tvec = rotvec_from_T(cTb @ bTg @ gTt)
        proj, _ = cv2.projectPoints(obj[ids], rvec, tvec, K, dist)
        e = proj.reshape(-1, 2) - corners
        out.append(float(np.sqrt(np.mean(np.sum(e ** 2, axis=1)))))
    return out


def _eih_test_points(K, image_size):
    """眼在手上的测试点(相机系): 光轴上 20/35/50cm, 以及最浅/最深处的画幅四角。

    点的定位误差 = ‖(gTc_留一 − gTc_全量)·p‖(在 TCP 系里度量, 与机械臂当时
    位姿无关)。旋转误差的力臂是从 **TCP 原点** 到点的距离, 所以离光轴远、
    深度大的点(画幅四角)漂移最大 —— 抓取时物体若在画面边缘就要看这个数。
    """
    w, h = image_size
    fx, cx, fy, cy = K[0, 0], K[0, 2], K[1, 1], K[1, 2]
    tag = lambda d: f"{int(round(d * 100))}cm"            # noqa: E731
    tests = {f"axis_{tag(d)}": np.array([[0.0, 0.0, d]]) for d in EIH_TEST_DEPTHS}
    for d in (EIH_TEST_DEPTHS[0], EIH_TEST_DEPTHS[-1]):
        tests[f"corner_{tag(d)}"] = np.array(
            [[(u - cx) / fx * d, (v - cy) / fy * d, d]
             for u, v in ((0, 0), (w, 0), (0, h), (w, h))])
    return tests


def _loo_uncertainty(bTg_list, corners_list, ids_list, obj, K, dist, bTc, gTt,
                     board_center_t, mount="eye_to_hand", image_size=None):
    """留一法不确定度: 依次去掉一个样本重解, 看相机位姿及测试点的漂移。

    眼在手外: 测试点是基座系里固定的点(板中心及其下方), 经全量解转到相机系,
              每个留一解再把它们映回基座系比较。
    眼在手上: 测试点是相机系里固定的点(光轴/画幅四角), 每个留一解把它们映到
              TCP 系比较。
    (bTc, gTt) 在这里是求解器内部的名字: 眼在手上调用时传入的实参其实是 gTc、bTt。
    """
    eih = mount == "eye_in_hand"
    N = len(bTg_list)
    if N < 8:
        return {"available": False, "reason": f"样本 {N} < 8, 无法做留一法"}
    c_h = np.append(board_center_t, 1.0)
    if eih:
        # 测试点在相机系; 参照 = 全量解把它们映到 TCP 系的结果
        pts = _eih_test_points(K, image_size)            # name -> (M,3) 相机系
        board_c = (gTt @ c_h)[:3]                        # 板中心(基座系) = bTt · 板中心
        cam_pts = {k: np.asarray(p, np.float64) for k, p in pts.items()}
    else:
        # 测试点在基座系; 先用全量解转到相机系, 每个留一解再映回基座系比较
        board_c = np.mean([(b @ gTt @ c_h)[:3] for b in bTg_list], axis=0)
        tests = {"at_board": board_c,
                 "below_30cm": board_c + [0, 0, -0.30],
                 "below_60cm": board_c + [0, 0, -0.60]}
        cTb_full = T_inv(bTc)
        cam_pts = {k: np.asarray((cTb_full @ np.append(p, 1.0))[:3], np.float64)[None, :]
                   for k, p in tests.items()}
    ref_pts = {k: (bTc @ np.column_stack([p, np.ones(len(p))]).T).T[:, :3]
               for k, p in cam_pts.items()}
    shifts_pos, shifts_rot, spreads = [], [], {k: [] for k in cam_pts}
    for k in range(N):
        keep = [i for i in range(N) if i != k]
        # 与主流程同一套两阶段(纯 LS → Huber)并迭代到收敛。早先只跑 12 次单阶段:
        # 留一最优解离全量解有十几毫米, LM 没走到就停, 漂移被系统性低估
        # (真实数据 7.5 mm vs 收敛后 9.8 mm)。
        sub = lambda L: [L[i] for i in keep]                # noqa: E731
        Xk, Zk, _ = bundle_adjust(sub(bTg_list), sub(corners_list), sub(ids_list),
                                  obj, K, dist, bTc, gTt, iters=40, huber_px=1e9)
        Xk, Zk, _ = bundle_adjust(sub(bTg_list), sub(corners_list), sub(ids_list),
                                  obj, K, dist, Xk, Zk, iters=20, huber_px=3.0)
        dt, da = T_pos_deg(Xk, bTc)
        shifts_pos.append(dt * 1000.0)
        shifts_rot.append(da)
        for name, pc in cam_pts.items():
            pb = (Xk @ np.column_stack([pc, np.ones(len(pc))]).T).T[:, :3]
            spreads[name].append(float(np.linalg.norm(pb - ref_pts[name],
                                                      axis=1).max()) * 1000.0)
    sp_max = {k: float(np.max(v)) for k, v in spreads.items()}
    if eih:
        worst = max(sp_max.values())
        quality = "good" if worst < EIH_GOOD_MM else ("fair" if worst < EIH_FAIR_MM else "poor")
        note = ("spread_max_mm = 换一批样本时该处的点最多会差多少(mm); axis_* 是光轴上的点, "
                "corner_* 是画幅四角(视场边缘, 误差最大); 质量按全部测试点的最大值定级")
    else:
        sp = np.array(spreads["below_30cm"])
        quality = "good" if sp.max() < 5.0 else ("fair" if sp.max() < 15.0 else "poor")
        note = ("spread_max_mm = 换一批样本时该处的点最多会差多少(mm); "
                "below_30cm 是桌面抓取区的代理指标")
    return {
        "available": True,
        "loo_pos_std_mm": float(np.std(shifts_pos)),
        "loo_rot_std_deg": float(np.std(shifts_rot)),
        "loo_pos_max_mm": float(np.max(shifts_pos)),
        "loo_rot_max_deg": float(np.max(shifts_rot)),
        "board_center_base": [float(x) for x in board_c],
        "spread_max_mm": sp_max,
        "quality": quality,
        "note": note,
    }


def corner_noise_floor(samples, board):
    """角点噪声底(像素): 每帧用单应矩阵拟合板平面(8 自由度, 不依赖任何相机
    模型和机器人), 残差 RMS 的中位数。平面板 + 针孔相机下单应吸收全部
    透视几何, 剩下的基本就是角点定位噪声(畸变会同时出现在这里和出厂内参
    的重投影误差里, 所以两者比较仍然公平)。

    用途: (a) 判断出厂内参是否可信(其重投影误差应 ≈ 噪声底);
          (b) 光束法平差残差 / 噪声底 = 模型拟合比, >1.5 说明存在未建模的
              系统误差(板挠曲/比例/FK), 此时自评不确定度不可信。
    """
    obj = board_objpoints(board)
    rms_list = []
    for s in samples:
        ids = np.asarray(s["ids"], int)
        c = np.asarray(s["corners"], np.float32)
        if len(ids) < 6:
            continue
        o2 = obj[ids][:, :2].astype(np.float32)
        H, _ = cv2.findHomography(o2, c, cv2.LMEDS)
        if H is None:
            H, _ = cv2.findHomography(o2, c, 0)
        if H is None:
            continue
        proj = cv2.perspectiveTransform(o2.reshape(-1, 1, 2), H).reshape(-1, 2)
        rms_list.append(float(np.sqrt(np.mean(np.sum((proj - c) ** 2, axis=1)))))
    return float(np.median(rms_list)) if rms_list else float("nan")


# ---------------------------------------------------------------- 打印比例
def estimate_print_scale(samples, board, K, dist, depth_scale):
    """用深度图校验标定板打印比例(不需要额外采集, 采集时已顺手存了深度帧)。

    原理: 按"标称尺寸"解 PnP 得到的板距, 与 RealSense 立体深度实测的板距
    之比 = 实际打印比例。打印缩放错误(如 A4 选成 Letter, 差 4%)会让相机距离
    等比例偏掉(0.78m 时 31mm), 而**手眼残差对此完全不敏感** —— 这是个
    隐蔽的系统性偏差来源。

    返回 (k, n_views); 没有深度数据时 (None, 0)。k = 实际边长 / 标称边长。
    """
    obj = board_objpoints(board)
    center_t = np.append(obj.mean(axis=0), 1.0)
    ratios = []
    for s in samples:
        depth = None
        if s.get("depth_file"):                   # 深度存成 .npy(JSON 里只放路径)
            path = s["depth_file"]
            if not os.path.isabs(path):
                path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
            if os.path.exists(path):
                depth = np.load(path)
        elif s.get("depth") is not None:          # 内存里(刚采完尚未落盘)
            depth = np.asarray(s["depth"])
        if depth is None:
            continue
        ids = np.asarray(s["ids"], int)
        corners = np.asarray(s["corners"], np.float64)
        try:
            cTt, rvec, tvec = pnp_pose(obj[ids], corners, K, dist)
        except RuntimeError:
            continue
        z_pnp = float((cTt @ center_t)[2])
        px, _ = cv2.projectPoints(obj.mean(axis=0, keepdims=True), rvec, tvec, K, dist)
        u, v = int(round(px[0, 0, 0])), int(round(px[0, 0, 1]))
        r = 5
        h, w = depth.shape
        if not (r <= u < w - r and r <= v < h - r):
            continue
        patch = np.asarray(depth[v - r:v + r + 1, u - r:u + r + 1], np.float64) * depth_scale
        valid = patch[patch > 0.05]
        if valid.size < 20:
            continue
        # 板子实际比标称大 => 看起来更大 => 按标称模型解 PnP 会把它算得更近
        # => k = 实测距离 / PnP 距离 = 实际边长 / 标称边长
        ratios.append(float(np.median(valid)) / z_pnp)
    if len(ratios) < 3:
        return None, len(ratios)
    return float(np.median(ratios)), len(ratios)


# ---------------------------------------------------------------- 主入口
def solve(samples, board, image_size, factory_K=None, factory_dist=None,
          min_samples=6, drop_sigma=2.0, max_refit=3, mount="eye_to_hand",
          uncertainty=True):
    """完整求解。samples 字段见模块 docstring。

    mount="eye_to_hand" (默认, 行为与以前完全一致): 解 bTc、gTt;
    mount="eye_in_hand": 解 gTc、bTt —— 把每个样本的 bTg 取逆当作"眼在手外的 bTg"
    喂给同一套流程(对偶关系见模块 docstring)。
    uncertainty=False 跳过留一法(只给位姿设计仿真提速用; 结果里 quality 为 None)。

    返回 result dict（可 json 序列化，含相机/板位姿/内参/残差/不确定度/剔除明细）。
    抛 RuntimeError: 样本不足、约定校验失败(含 mount 选错)、残差异常。
    """
    if mount not in MOUNTS:
        raise ValueError(f"未知 mount {mount!r}, 可选 {MOUNTS}")
    eih = mount == "eye_in_hand"
    if len(samples) < min_samples:
        raise RuntimeError(f"样本不足: {len(samples)} < {min_samples}")
    obj = board_objpoints(board)

    # --- 1) 内参：出厂优先，以角点噪声底为裁判 ---
    # 出厂内参是逐台高精度标定的物理值; 平面目标的自标定在有限角度/小画幅
    # 下极易过拟合(同数据评估天然乐观)。正确判据: 出厂内参的重投影误差应
    # ≈ 角点噪声底(单应拟合残差)。只有它明显超过噪声底(>2 倍且多出 0.5px)
    # 才说明出厂内参/畸变不适用。此前用绝对阈值 1.5px: 角点噪声一大就误判
    # 出厂内参"坏了"而切到过拟合的自标定内参, 解随之歪掉数度。
    noise_floor = corner_noise_floor(samples, board)
    K_cal, dist_cal = calibrate_intrinsics(samples, board, image_size)
    repr_cal = mean_repr_px(samples, board, K_cal, dist_cal)
    if factory_K is not None:
        K_fac = np.asarray(factory_K, np.float64)
        dist_fac = np.asarray(factory_dist, np.float64).ravel()
        repr_fac = mean_repr_px(samples, board, K_fac, dist_fac)
        limit = max(2.0 * noise_floor, noise_floor + 0.5)
        factory_ok = (not np.isnan(repr_fac) and not np.isnan(noise_floor)
                      and repr_fac <= limit)
        if factory_ok:
            src, K, dist, repr_px = "factory", K_fac, dist_fac, repr_fac
        else:
            src, K, dist, repr_px = "calibrated", K_cal, dist_cal, repr_cal
    else:
        repr_fac = None
        src, K, dist, repr_px = "calibrated", K_cal, dist_cal, repr_cal

    # --- 1b) 打印比例校验(有深度帧才做) ---
    dscale = None
    for s in samples:
        if s.get("depth_scale"):
            dscale = float(s["depth_scale"])
            break
    print_k, print_n = (None, 0)
    if dscale is not None:
        try:
            print_k, print_n = estimate_print_scale(samples, board, K, dist, dscale)
        except Exception:                          # noqa: BLE001
            print_k, print_n = None, 0

    # --- 2) 求解 + 剔离群视图 ---
    # 流程: 鲁棒初值(闭环 LM) -> 纯最小二乘 BA(找盆地) -> Huber BA(抗差精化)
    # -> 按逐视图重投影 RMS 剔离群视图后重解。
    # 不能一步到位用 Huber: 高噪声下初值偏差大, 大量角点被降权, 加权问题被
    # 少数"内点"主导, 会收敛到重投影 RMS 看似正常、实际差几度的错误解
    # (合成实验: Huber 直接精化差 2.19°, 先做一轮纯最小二乘则 0.08°)。
    idx = list(range(len(samples)))
    dropped = []
    for _ in range(max_refit + 1):
        sub = [samples[i] for i in idx]
        # 眼在手上: 喂进去的是 gTb_i = inv(bTg_i)(对偶, 见模块 docstring)
        bTg_list = [np.asarray(T_inv(s["bTg"]) if eih else s["bTg"], np.float64)
                    for s in sub]
        corners_list = [np.asarray(s["corners"], np.float64) for s in sub]
        ids_list = [np.asarray(s["ids"], int) for s in sub]
        cTt_list = solve_pnp_all(sub, board, K, dist)
        bTc, gTt = solve_handeye(bTg_list, cTt_list)      # 眼在手上: 这里实为 gTc, bTt
        bTc, gTt, _ = bundle_adjust(bTg_list, corners_list, ids_list, obj, K, dist,
                                    bTc, gTt, iters=40, huber_px=1e9)
        bTc, gTt, ba_rms = bundle_adjust(bTg_list, corners_list, ids_list, obj, K,
                                         dist, bTc, gTt, iters=20, huber_px=3.0)
        res = chain_residuals_mm(bTg_list, cTt_list, bTc, gTt, obj)
        means = np.array([r["mean"] for r in res])

        # 约定自检：正确约定下双链残差应为毫米级；若离谱说明矩阵方向/主序有误
        if means.mean() > 50.0:
            raise RuntimeError(
                f"双链残差异常 ({means.mean():.1f} mm) —— 矩阵约定被破坏、数据坏, "
                f"或 mount 选错(当前 {mount}: 眼在手外=板在夹爪上, 眼在手上=板固定在桌面), "
                "或**标定板规格与采样时不一致**(换板后拿旧样本求解: 角点编号对不上)。"
                "请运行 test_solver.py 排查")

        # 离群视图: 逐视图重投影 RMS 超过 [稳健 z>3] 与 [2.5 倍中位数] 中
        # **较严**的那个。用重投影而非双链残差判定, 且阈值完全相对 —— 固定
        # 毫米下限在高噪声数据上会把好视图当离群点误剔(实测 33 个剔掉 14 个)。
        # 纯噪声下逐视图 RMS 的相对离散仅 ~14%, 两个判据都远不会触发。
        if len(idx) > min_samples:
            pv = np.asarray(per_view_rms(bTg_list, corners_list, ids_list, obj, K,
                                         dist, bTc, gTt))
            med = float(np.median(pv))
            mad = float(np.median(np.abs(pv - med))) * 1.4826 + 1e-9
            thr = min(med + 3.0 * mad, 2.5 * med)
            bad = [i for i, v in zip(idx, pv) if v > thr]
            if bad and len(bad) <= max(1, len(idx) // 5):
                dropped.extend(bad)
                idx = [i for i in idx if i not in bad]
                continue
        break

    # --- 3) 留一法不确定度: 诚实回答"这标定到底准不准" ---
    if uncertainty:
        unc = _loo_uncertainty(bTg_list, corners_list, ids_list, obj, K, dist, bTc,
                               gTt, obj.mean(axis=0), mount=mount, image_size=image_size)
    else:
        unc = {"available": False, "skipped": True}

    res = [dict(r, index=i, repr_rms_px=float(v))
           for i, r, v in zip(idx, res, per_view_rms(bTg_list, corners_list, ids_list,
                                                     obj, K, dist, bTc, gTt))]
    means = np.array([r["mean"] for r in res])

    # --- 4) 模型拟合比 + 警告 ---
    fit_ratio = (ba_rms / noise_floor) if (noise_floor and not np.isnan(noise_floor)
                                           and noise_floor > 1e-6) else float("nan")
    sys_err = ("板没固定/板不平/打印比例/畸变/FK" if eih
               else "板挠曲/打印比例/畸变/FK")
    warnings = []
    if not np.isnan(fit_ratio) and fit_ratio > 1.5:
        warnings.append(
            f"重投影误差 {ba_rms:.2f}px 是角点噪声底 {noise_floor:.2f}px 的 "
            f"{fit_ratio:.1f} 倍: 存在未建模的系统误差({sys_err}), "
            "下方的不确定度是乐观估计")
    if factory_K is not None and src != "factory":
        warnings.append(
            f"出厂内参重投影 {repr_fac:.2f}px 超过噪声底 {noise_floor:.2f}px 的 2 倍, "
            "已改用自标定内参(小画幅下易过拟合, 建议核对内参/畸变)")
    if unc.get("quality") == "poor":
        warnings.append(
            "留一法不确定度 poor: " + (
                "位姿多样性不足(有效位姿太少? 看采集日志里被跳过的位姿)、板太小, "
                "或相机离板太远, 建议重标" if eih
                else "位姿多样性不足或板太小太远, 建议重标"))
    if unc.get("available") is False and not unc.get("skipped"):
        warnings.append(unc.get("reason", ""))
    if print_k is not None and abs(print_k - 1.0) > 0.02:
        warnings.append(
            f"标定板实际尺寸约为标称的 {print_k:.3f} 倍(打印比例不是 100%?): "
            f"相机距离会因此系统性偏掉 {abs(print_k - 1.0) * 100:.1f}%, "
            "请用直尺量页面标尺条(应为 100mm)后决定是否重打")

    out = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mount": mount,
        "print_scale": {"k": print_k, "views": print_n},
        "intrinsics": {
            "source": src,
            "K": np.asarray(K, np.float64).tolist(),
            "dist": np.asarray(dist, np.float64).ravel().tolist(),
            "repr_px": float(repr_px),
            "ba_rms_px": ba_rms,
            "noise_floor_px": float(noise_floor),
            "fit_ratio": float(fit_ratio),
            "calibrated_repr_px": float(repr_cal),
            "factory_repr_px": float(repr_fac) if factory_K is not None else None,
            "image_size": [int(image_size[0]), int(image_size[1])],
        },
        "warnings": warnings,
    }
    if eih:
        out["gTc"] = np.asarray(bTc, np.float64).tolist()   # X_tcp  = gTc @ X_cam
        out["bTt"] = np.asarray(gTt, np.float64).tolist()   # X_base = bTt @ X_board
        out["frames"] = {
            "g": "TCP (/compute_fk 的末端连杆, 默认 fr3_hand_tcp)",
            "c": "相机光学系 (z 光轴, x 右, y 下)",
            "usage": "X_base = bTg(FK 实时) · gTc · X_cam; 机械臂静止时采图",
        }
    else:
        out["bTc"] = np.asarray(bTc, np.float64).tolist()   # X_base = bTc @ X_cam
        out["gTt"] = np.asarray(gTt, np.float64).tolist()   # X_tcp  = gTt @ X_board
    out.update({
        "residuals_mm": {
            "mean": float(means.mean()),
            "median": float(np.median(means)),
            "max": float(means.max()),
            "per_sample": res,
            "dropped_indices": sorted(dropped),
        },
        "uncertainty": unc,
        "samples_used": len(idx),
        "samples_total": len(samples),
        "board": board_spec_of(board),   # 跟实际用的板走, 不是写死的默认板
    })
    return out


def cam_T(result):
    """标定结果里"相机位姿"矩阵: 眼在手外 bTc(相机在基座系), 眼在手上 gTc(相机在 TCP 系)。"""
    return np.asarray(result["gTc" if result.get("mount") == "eye_in_hand" else "bTc"],
                      np.float64)


def headline_mm(result):
    """「工作区定位不确定度」的唯一口径 —— 定质量等级的那个数(mm), 页面/自检/
    抓取余量提示都引用它, 不要各自去 spread_max_mm 里挑键。不可用时返回 None。"""
    unc = result.get("uncertainty") or {}
    sp = unc.get("spread_max_mm") or {}
    if "below_30cm" in sp:                       # 眼在手外: 桌面抓取区的代理指标
        return float(sp["below_30cm"])
    if sp:                                       # 眼在手上: 全部测试点的最大漂移
        return float(max(sp.values()))
    return None


def save_result(path, result):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"标定结果已保存: {path}")


def load_result(path):
    with open(path) as f:
        return json.load(f)
