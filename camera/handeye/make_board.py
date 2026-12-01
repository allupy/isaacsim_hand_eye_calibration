#!/usr/bin/env python3
"""生成 A4 ChArUco 手眼标定板（眼在手外：打印后贴硬衬板，固定到夹爪）。

用法:
    python3 make_board.py                    # 默认版式(7x5 @25mm), 输出到 board/
    python3 make_board.py --fill-a4          # 铺满 A4 版式(8x10 @24mm, 角点 24→63)
    python3 make_board.py --squares 8x10 --square-mm 24 --marker-mm 19   # 自定义
    python3 make_board.py --fill-a4 --as-default   # 打印并换上新板后, 设为默认规格

输出(以默认版式为例):
  charuco_A4_7x5_25mm.pdf/png/svg   打印用（务必 100% / "实际大小"，勿选"适应页面"）
  board_spec_7x5_25mm.json          板参数(默认版式同时写 board_spec.json)

铺满版的意义: A4 宽只有 210mm, 宽边最多 +10%; 增量在高度与角点数 ——
8x10@24mm = 图案 192x240mm, 面积 x2.1、角点 24→63, 噪声受限误差约减半。
代价: 悬臂更长、纸板挠曲更严重, **必须**整页贴 >=3mm 硬背板。

打印后用直尺量页面下方的标尺条：总长应正好 100 mm，且标定板任一方格
边长应为方格标称值；不满足说明打印被缩放，请重打。
"""
import argparse
import json
import os

import cv2
import numpy as np

# 板参数（单一事实来源，board_spec.json 与 handeye_app.py 共用）
SQUARES = (7, 5)          # 列 x 行 方格数
SQUARE_MM = 25.0          # 每个方格边长
MARKER_MM = 20.0          # 内部 ArUco marker 边长（与方格同心）
DICT_NAME = "DICT_5X5_100"

A4_W_MM, A4_H_MM = 210.0, 297.0
PX_PER_MM = 20            # 板图分辨率（508 DPI）
PAGE_COMPACT = False      # True = 压缩页面留白, 让板铺满 A4(打印机硬边距仍保留)


def build_board_image():
    """生成 ChArUco 板位图（纯白底 + 黑标记，灰度图）。"""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_NAME))
    board = cv2.aruco.CharucoBoard(SQUARES, SQUARE_MM * 1e-3, MARKER_MM * 1e-3, dictionary)
    w, h = int(SQUARES[0] * SQUARE_MM * PX_PER_MM), int(SQUARES[1] * SQUARE_MM * PX_PER_MM)
    img = board.generateImage((w, h), marginSize=0, borderBits=1)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return board, img


def _pick_cjk_font():
    """找一个可用的中文字体；没有则返回 None（页面退回英文标注）。"""
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei",
                 "Droid Sans Fallback", "AR PL UMing CN", "AR PL UKai CN"):
        if name in available:
            return name
    return None


# 页面文案（中文/英文，取决于字体可用性）
_TEXT = {
    "cell":   ("方格 {n:.0f} mm", "cell {n:.0f} mm"),
    "ruler":  ("标尺条总长 100 mm —— 打印后请用直尺核验（否则打印被缩放）",
               "ruler total 100 mm - verify with a ruler after printing"),
    "title":  (f"ChArUco {SQUARES[0]}×{SQUARES[1]} · {DICT_NAME}",
               f"ChArUco {SQUARES[0]}x{SQUARES[1]} · {DICT_NAME}"),
    "sub":    (f"方格 {SQUARE_MM:.0f} mm · marker {MARKER_MM:.0f} mm · 板面 {SQUARES[0] * SQUARE_MM:.0f}×{SQUARES[1] * SQUARE_MM:.0f} mm",
               f"square {SQUARE_MM:.0f} mm · marker {MARKER_MM:.0f} mm · board {SQUARES[0] * SQUARE_MM:.0f}x{SQUARES[1] * SQUARE_MM:.0f} mm"),
    "print":  ("打印设置：A4 · 100% / 实际大小 · 单面 · 建议激光打印（防洇墨）",
               "Print: A4 · 100% / actual size · single side · laser printer preferred"),
    "mount":  ("整页贴硬纸板/KT板(建议≥3mm)后沿外框裁切 —— 刚性是标定精度的关键",
               "Glue the whole sheet onto rigid backing (>=3mm), then cut - rigidity is critical"),
    "mount_fill": ("铺满版悬臂更长, 挠曲会更严重: 整页贴≥3mm硬纸板/KT板是前提, 不是建议",
                   "Fill-A4 cantilever flexes more: >=3mm rigid backing is REQUIRED"),
}


def configure(squares=None, square_mm=None, marker_mm=None, compact=None):
    """命令行覆盖板参数。build_board_image/_TEXT/draw_page 全部读模块常量,
    改全局即可(只在 main() 里调用)。configure 后须重生成 _TEXT 里的 f-string。"""
    global SQUARES, SQUARE_MM, MARKER_MM, PAGE_COMPACT
    if squares:
        SQUARES = tuple(int(v) for v in str(squares).lower().split("x"))
    if square_mm:
        SQUARE_MM = float(square_mm)
    if marker_mm:
        MARKER_MM = float(marker_mm)
    if compact is not None:
        PAGE_COMPACT = bool(compact)
    _TEXT["title"] = (f"ChArUco {SQUARES[0]}×{SQUARES[1]} · {DICT_NAME}",
                      f"ChArUco {SQUARES[0]}x{SQUARES[1]} · {DICT_NAME}")
    _TEXT["sub"] = (f"方格 {SQUARE_MM:.0f} mm · marker {MARKER_MM:.0f} mm · 板面 {SQUARES[0] * SQUARE_MM:.0f}×{SQUARES[1] * SQUARE_MM:.0f} mm",
                    f"square {SQUARE_MM:.0f} mm · marker {MARKER_MM:.0f} mm · board {SQUARES[0] * SQUARE_MM:.0f}x{SQUARES[1] * SQUARE_MM:.0f} mm")


def draw_page(board_img, out_pdf, out_png, out_svg):
    """A4 页面：标定板居中偏上 + 标尺自校验条 + 打印说明。
    铺满版(PAGE_COMPACT)把顶部压到 20mm、底部压到 ~37mm(标尺+说明, 兼做夹持条)。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    cjk = _pick_cjk_font()
    lang = 0 if cjk else 1
    if cjk:
        matplotlib.rcParams["font.family"] = [cjk, "DejaVu Sans"]

    bw, bh = SQUARES[0] * SQUARE_MM, SQUARES[1] * SQUARE_MM   # 175 x 125 mm
    bx = (A4_W_MM - bw) / 2.0
    if PAGE_COMPACT:       # 铺满版: 顶部只留 20mm(标题+副题), 其余全给板
        by = A4_H_MM - 20.0 - bh
        if by < 36.0:
            raise SystemExit(f"板 {bw:.0f}x{bh:.0f} mm 放不进铺满版 A4(底部还要留标尺+夹持条): "
                             "减一行方格或去掉 --fill-a4")
    else:
        by = A4_H_MM - 40.0 - bh                             # 顶部留 40 mm

    fig = plt.figure(figsize=(A4_W_MM / 25.4, A4_H_MM / 25.4), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, A4_W_MM)
    ax.set_ylim(0, A4_H_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    # 标定板（位图按毫米精确放置）
    ax.imshow(board_img, cmap="gray", vmin=0, vmax=255,
              extent=(bx, bx + bw, by, by + bh), interpolation="none")
    ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec="k", lw=0.4))

    # 板下方的空白条是夹爪夹持区(铺满版 ~37mm, 默认版 ~85mm): 手指不会遮挡任何角点

    # 单格尺寸标注（指向最上一行的一个方格）
    ax.annotate("", xy=(bx, by + bh - SQUARE_MM), xytext=(bx, by + bh),
                arrowprops=dict(arrowstyle="|-|", lw=0.6))
    ax.text(bx - 2, by + bh - SQUARE_MM / 2, _TEXT["cell"][lang].format(n=SQUARE_MM),
            ha="right", va="center", fontsize=8)

    # 标尺自校验条（10 mm 一格，总 100 mm）
    ry = 27.0 if PAGE_COMPACT else 42.0
    rx = (A4_W_MM - 100.0) / 2.0
    ax.add_patch(Rectangle((rx, ry), 100.0, 3.0, fc="k", ec="k"))
    for i in range(11):
        x = rx + i * 10.0
        ax.plot([x, x], [ry + 3.0, ry + 5.0], "k-", lw=0.5)
        if i % 5 == 0:
            ax.text(x, ry + 7.0, f"{i * 10}", ha="center", fontsize=7)
    ax.text(A4_W_MM / 2, ry - 7.0, _TEXT["ruler"][lang],
            ha="center", fontsize=7.5 if PAGE_COMPACT else 8)

    # 标题与打印说明
    ax.text(A4_W_MM / 2, A4_H_MM - 12.0 if PAGE_COMPACT else A4_H_MM - 18.0,
            _TEXT["title"][lang],
            ha="center", fontsize=10 if PAGE_COMPACT else 11, fontweight="bold")
    ax.text(A4_W_MM / 2, A4_H_MM - 5.0 if PAGE_COMPACT else A4_H_MM - 27.0,
            _TEXT["sub"][lang],
            ha="center", fontsize=7.5 if PAGE_COMPACT else 8, color="0.3")
    fs_note = 7.5 if PAGE_COMPACT else 8
    ax.text(A4_W_MM / 2, ry - 14.0, _TEXT["print"][lang],
            ha="center", fontsize=fs_note, color="0.3")
    mount = _TEXT["mount_fill" if PAGE_COMPACT else "mount"][lang]
    ax.text(A4_W_MM / 2, ry - 21.0 if PAGE_COMPACT else ry - 24.0, mount,
            ha="center", fontsize=fs_note, color="0.3")

    fig.savefig(out_pdf)
    fig.savefig(out_png)
    fig.savefig(out_svg)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "board"),
                    help="输出目录（默认 board/）")
    ap.add_argument("--squares", default=None, help="列x行 方格数, 如 8x10 (默认 7x5)")
    ap.add_argument("--square-mm", type=float, default=None, help="方格边长 mm (默认 25)")
    ap.add_argument("--marker-mm", type=float, default=None, help="marker 边长 mm (默认 20)")
    ap.add_argument("--fill-a4", action="store_true",
                    help="铺满 A4 预设: 8x10 方格 @24mm / marker 19mm, 角点 24→63; 悬臂更长, 必须贴硬背板")
    ap.add_argument("--as-default", action="store_true",
                    help="把该规格写成默认 board_spec.json —— 打印并换上新板之后再执行")
    args = ap.parse_args()

    if args.fill_a4:
        configure(squares="8x10", square_mm=24.0, marker_mm=19.0, compact=True)
    if args.squares or args.square_mm or args.marker_mm:
        configure(squares=args.squares, square_mm=args.square_mm, marker_mm=args.marker_mm)

    os.makedirs(args.out, exist_ok=True)
    board, img = build_board_image()
    name = f"{SQUARES[0]}x{SQUARES[1]}_{int(SQUARE_MM)}mm"
    stem = os.path.join(args.out, f"charuco_A4_{name}")

    draw_page(img, stem + ".pdf", stem + ".png", stem + ".svg")

    spec = {
        "squares": list(SQUARES),
        "square_mm": SQUARE_MM,
        "marker_mm": MARKER_MM,
        "dict": DICT_NAME,
        "chessboard_corners": len(board.getChessboardCorners()),
    }
    spec_path = os.path.join(args.out,
                             "board_spec.json" if args.as_default else f"board_spec_{name}.json")
    with open(spec_path, "w") as f:
        json.dump(spec, f, indent=2)

    print(f"标定板已生成到 {args.out}/:")
    print(f"  charuco_A4_{name}.pdf    <- 打印这个（100% 缩放）")
    print(f"  charuco_A4_{name}.png / .svg")
    print(f"  {os.path.basename(spec_path)} (角点数 {spec['chessboard_corners']})")
    print(f"打印后量标尺条 = 100 mm、方格 = {SQUARE_MM:.0f} mm 即为合格。")
    if not args.as_default:
        print(f"换用新板时: python3 make_board.py --fill-a4 --as-default, 再按原流程启动 app。")


if __name__ == "__main__":
    main()
