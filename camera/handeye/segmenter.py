#!/usr/bin/env python3
"""SAM 分割封装 —— 点击物体像素得到掩膜。

**子进程隔离**: SAM 推理跑在独立 worker 进程(sam_worker.py)里, 通过
stdin/stdout 通信。若 CUDA 卡死/自旋, 父进程超时后 SIGKILL 子进程并自动
重生 —— 绝不会拖垮主应用或整机(曾发生 SAM 自旋 254% CPU 冻机)。

模型常驻 worker 复用(首次加载 ~15s, 之后每次推理 ~1-2s)。
"""
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "models", "sam_vit_b_01ec64.pth")
WORKER = os.path.join(HERE, "sam_worker.py")
LOAD_TIMEOUT = 240.0       # 模型加载(空载 ~20s; 机器高负载下可拖到数分钟)
INFER_TIMEOUT = 60.0       # 单次推理超时(超过即杀子进程)


class Segmenter:
    def __init__(self, model_path=DEFAULT_MODEL, model_type="vit_b"):
        self.model_path = model_path
        self.model_type = model_type
        self._lock = threading.Lock()
        self._proc = None
        self._q = None
        self.device = None
        self.error = None

    # ---- worker 生命周期 ----
    def _reader(self, proc, q):
        # 注意: Popen(text=True) 时 proc.stdout 已按行返回 str, 不能再 .decode()
        for line in proc.stdout:
            q.put(line.strip())
        q.put("__EOF__")

    def _ensure_worker(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        if not os.path.exists(self.model_path):
            raise RuntimeError(f"SAM 模型不存在: {self.model_path}")
        self._proc = subprocess.Popen(
            [sys.executable, "-u", WORKER, self.model_path, self.model_type],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True)
        self._q = queue.Queue()
        threading.Thread(target=self._reader, args=(self._proc, self._q),
                         daemon=True).start()
        try:
            ready = self._q.get(timeout=LOAD_TIMEOUT)
        except queue.Empty:
            self._kill()
            raise RuntimeError("SAM 模型加载超时")
        if ready != "READY":
            self._kill()
            raise RuntimeError(f"SAM worker 启动异常: {ready}")
        self.device = "cuda(子进程)"

    def _kill(self):
        if self._proc is not None:
            try:
                self._proc.kill()
            except Exception:                        # noqa: BLE001
                pass
            self._proc = None

    # ---- 对外接口 ----
    def warmup(self):
        """后台预加载模型(app 启动时调用), 让用户首次点击无需等待。"""
        try:
            with self._lock:
                self._ensure_worker()
        except Exception as e:                        # noqa: BLE001
            self.error = str(e)

    def predict(self, image_bgr, points):
        with self._lock:
            self._ensure_worker()
            fd, img_path = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            out = img_path + ".npy"
            cv2.imwrite(img_path, image_bgr)
            req = json.dumps({"image": img_path,
                              "points": [list(p) for p in points], "out": out})
            try:
                self._proc.stdin.write(req + "\n")
                self._proc.stdin.flush()
                resp = self._q.get(timeout=INFER_TIMEOUT)
                if resp == "DONE":
                    return np.load(out)              # 必须在清理前读取
                if resp.startswith("ERR"):
                    raise RuntimeError("SAM: " + resp[4:])
                self._kill()
                raise RuntimeError(f"SAM 异常响应: {resp}")
            except queue.Empty:
                self._kill()
                raise RuntimeError("SAM 推理超时, 已终止子进程(防卡死)")
            except (BrokenPipeError, ValueError, OSError) as e:
                self._kill()
                raise RuntimeError(f"SAM 通信失败: {e}")
            finally:
                for p in (img_path, out):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

    def info(self):
        alive = self._proc is not None and self._proc.poll() is None
        return {"model": os.path.basename(self.model_path),
                "type": self.model_type,
                "device": self.device or "未加载",
                "worker_alive": alive,
                "model_exists": os.path.exists(self.model_path)}


def overlay(image_bgr, mask, color=(0, 220, 80)):
    out = image_bgr.copy()
    layer = out.copy()
    layer[mask] = color
    out = cv2.addWeighted(layer, 0.4, out, 0.6, 0)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, 2)
    return out


def main():
    """自检: 用最近一次标定会话的首帧, 点画面中心, 验证子进程 SAM 链路。"""
    import glob
    import time
    if len(sys.argv) >= 2:
        img_path = sys.argv[1]
    else:
        sessions = sorted(glob.glob(os.path.join(HERE, "data", "2*", "images")))
        if not sessions:
            sys.exit("没有可用测试图: python3 segmenter.py <图片>")
        img_path = sorted(glob.glob(os.path.join(sessions[-1], "*.png")))[0]
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    u, v = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) >= 4 else (w // 2, h // 2)

    seg = Segmenter()
    t0 = time.time()
    mask = seg.predict(img, [(u, v)])
    dt = time.time() - t0
    ys, xs = np.nonzero(mask)
    print(f"输入: {img_path} 点击 ({u},{v}) | 耗时 {dt:.1f}s(含首次加载)")
    print(f"worker: {seg.info()}")
    print(f"掩膜: {int(mask.sum())} px (bbox x {xs.min()}~{xs.max()}, y {ys.min()}~{ys.max()})")
    t0 = time.time()
    seg.predict(img, [(u, v)])
    print(f"二次推理(模型已驻留): {time.time() - t0:.2f}s")
    cv2.imwrite("/tmp/sam_selftest.png", overlay(img, mask))


if __name__ == "__main__":
    main()
