"""图像区域分割：每区不同颜色标注（独立窗口，不干扰现有相机窗口）。

默认用多级阈值分割（递归 Otsu 自动找阈值，或等分阈值），把灰度分成若干等级，
每个等级染一种不同颜色。可选 --method kmeans 用超像素聚类分割。
默认用左臂相机。

用法:
    .venv/bin/python scripts/region_segmentation.py                    # 多级 Otsu 阈值，5 级
    .venv/bin/python scripts/region_segmentation.py --levels 8
    .venv/bin/python scripts/region_segmentation.py --thresh-mode equal --levels 6
    .venv/bin/python scripts/region_segmentation.py --method kmeans --regions 40
"""

import argparse
import os

import cv2
import numpy as np
import pyrealsense2 as rs

try:
    from scripts._config import get_camera_sn
except ImportError:
    from _config import get_camera_sn

CAMERAS = {
    "right": ("右臂", get_camera_sn(1, "348522071921")),
    "left": ("左臂", get_camera_sn(0, "348522074153")),
}
WIDTH, HEIGHT, FPS = 640, 480, 15
SEG_W, SEG_H = 160, 120


def palette(n, seed=0):
    """生成 n 个在 HSV 色环上均匀分布、亮度饱和度较高的颜色(BGR)。"""
    rng = np.random.RandomState(seed)
    colors = []
    for i in range(n):
        h = int(180 * ((i * 0.61803398875 + seed * 0.13) % 1.0))
        s = int(rng.randint(150, 255))
        v = int(rng.randint(150, 255))
        bgr = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
        colors.append(bgr.tolist())
    return np.uint8(colors)


def otsu_split(gray, lo, hi):
    """在灰度区间 [lo, hi] 内求 Otsu 最佳阈值，返回 (阈值, 两部分类间方差)。"""
    sub = gray[(gray >= lo) & (gray <= hi)]
    if sub.size < 2:
        return (lo + hi) // 2, 0.0
    t, _ = cv2.threshold(sub, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(t), 0.0


def multi_otsu_thresholds(gray, levels):
    """递归 Otsu：每次切分方差/像素数最大的区间，得到 levels-1 个阈值。"""
    segments = [(0, 255)]
    for _ in range(levels - 1):
        # 选区间跨度最大的进行切分（简化且稳定）
        segments.sort(key=lambda s: s[1] - s[0], reverse=True)
        lo, hi = segments.pop(0)
        if hi - lo < 2:
            segments.append((lo, hi))
            break
        t, _ = otsu_split(gray, lo, hi)
        t = max(lo + 1, min(hi - 1, t))
        segments.append((lo, t))
        segments.append((t + 1, hi))
    return [s[0] for s in sorted(segments)[1:]]  # 各级下界


def segment_threshold(gray, levels, mode, seed):
    """多级阈值分割：每个灰度等级赋一种颜色。"""
    if mode == "equal":
        edges = np.linspace(0, 256, levels + 1).astype(np.uint8)
        labels = np.clip((gray // max(1, (256 // levels))), 0, levels - 1).astype(np.uint8)
    else:
        ths = multi_otsu_thresholds(gray, levels)
        labels = np.searchsorted(ths, gray, side="right").astype(np.uint8)
        labels = np.clip(labels, 0, levels - 1)
    colors = palette(levels, seed)
    return colors[labels]


def segment_kmeans(bgr, k, compact, seed):
    small = cv2.resize(bgr, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    yy, xx = np.mgrid[0:SEG_H, 0:SEG_W].astype(np.float32)
    feat = np.dstack([
        lab[:, :, 0], lab[:, :, 1] * 1.5, lab[:, :, 2] * 1.5,
        xx * compact * 255, yy * compact * 255,
    ]).reshape(-1, 5)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, labels, _ = cv2.kmeans(feat, k, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(SEG_H, SEG_W).astype(np.uint8)
    colored = palette(k, seed)[labels]
    return cv2.resize(colored, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)


def main():
    parser = argparse.ArgumentParser(description="图像区域分割着色")
    parser.add_argument("--camera", choices=("right", "left"), default="left", help="默认左臂相机")
    parser.add_argument("--method", choices=("threshold", "kmeans"), default="threshold", help="分割方法")
    parser.add_argument("--levels", type=int, default=5, help="阈值分割等级数(默认 5)")
    parser.add_argument("--thresh-mode", choices=("otsu", "equal"), default="otsu", help="阈值方式")
    parser.add_argument("--regions", type=int, default=40, help="kmeans 区域数(默认 40)")
    parser.add_argument("--compact", type=float, default=0.02, help="kmeans 空间紧致度")
    parser.add_argument("--seed", type=int, default=0, help="调色板随机种子")
    args = parser.parse_args()

    label, serial = CAMERAS[args.camera]
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    pipeline.start(cfg)
    tag = f"Threshold({args.thresh_mode},{args.levels}级)" if args.method == "threshold" else f"KMeans({args.regions})"
    print(f"{label}相机 ({serial}) 已启动，方法={tag}", flush=True)

    window = f"Region Segmentation - {args.camera} arm (s=save, q=quit)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.moveWindow(window, 60, 620)
    try:
        while True:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=10000)
            except RuntimeError:
                continue
            color = frames.get_color_frame()
            if not color:
                continue
            bgr = np.asanyarray(color.get_data())
            if args.method == "threshold":
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(gray, (5, 5), 0)
                out = segment_threshold(blur, args.levels, args.thresh_mode, args.seed)
                ths = multi_otsu_thresholds(blur, args.levels) if args.thresh_mode == "otsu" else []
                info = f"levels:{args.levels} ths:{ths}" if ths else f"levels:{args.levels} (equal)"
            else:
                out = segment_kmeans(bgr, args.regions, args.compact, args.seed)
                info = f"regions:{args.regions}"
            cv2.putText(out, info, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow(window, out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    f"segment_{args.camera}_{int(cv2.getTickCount())}.png",
                )
                cv2.imwrite(path, out)
                print(f"已保存: {path}", flush=True)
            elif key in (ord("q"), 27):
                break
    finally:
        cv2.destroyAllWindows()
        pipeline.stop()
        print("已关闭", flush=True)


if __name__ == "__main__":
    main()
