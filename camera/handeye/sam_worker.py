#!/usr/bin/env python3
"""SAM 推理 worker（独立子进程，被 segmenter.py 通过 stdin/stdout 驱动）。

独立进程的意义: CUDA 若卡死/自旋, 父进程可超时 SIGKILL 本子进程,
不会拖垮主应用或整机。模型只在本进程加载一次, 常驻复用。

协议(每行一个 JSON 请求 / 响应):
  启动后输出 READY
  请求: {"image": <png路径>, "points": [[u,v],...], "out": <npy路径>}
  成功: DONE   失败: ERR <msg>
"""
import sys
import json

import numpy as np


def main():
    model_path = sys.argv[1]
    model_type = sys.argv[2] if len(sys.argv) > 2 else "vit_b"
    import cv2
    import torch
    from segment_anything import sam_model_registry, SamPredictor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[model_type](checkpoint=model_path)
    sam.to(device=device)
    pred = SamPredictor(sam)
    print("READY", flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            img = cv2.imread(req["image"])
            if img is None:
                print("ERR 读图失败", flush=True)
                continue
            pred.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            pts = np.asarray(req["points"], np.float32)
            masks, _, _ = pred.predict(
                point_coords=pts, point_labels=np.ones(len(pts), np.int32),
                multimask_output=False)
            np.save(req["out"], masks[0].astype(bool))
            print("DONE", flush=True)
        except Exception as e:                      # noqa: BLE001
            print("ERR " + str(e), flush=True)


if __name__ == "__main__":
    main()
