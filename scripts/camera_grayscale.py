"""从 RealSense 相机画面生成灰度图，可选同时显示深度图，支持滤波稳像。

默认使用右臂相机，可用 --camera left 切换左臂。
加 --filter 开启滤波：深度用时域+空域滤波，灰度用帧间指数平滑(EMA)。

用法:
    .venv/bin/python scripts/camera_grayscale.py
    .venv/bin/python scripts/camera_grayscale.py --live --linear --depth --filter
    .venv/bin/python scripts/camera_grayscale.py --camera left --live --depth --filter --smooth 0.7
"""

import argparse
import os
import time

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
DEPTH_W, DEPTH_H = 640, 480


def open_camera(serial: str, with_depth: bool = False, use_filter: bool = False):
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    if with_depth:
        # 深度用较低分辨率，减轻双流 USB 带宽压力，再 align 到彩色
        cfg.enable_stream(rs.stream.depth, DEPTH_W, DEPTH_H, rs.format.z16, FPS)
    profile = pipeline.start(cfg)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color) if with_depth else None

    temporal = spatial = None
    if use_filter and with_depth:
        temporal = rs.temporal_filter()
        temporal.set_option(rs.option.filter_smooth_alpha, 0.4)   # 时域平滑系数，越小越稳
        temporal.set_option(rs.option.filter_smooth_delta, 20)    # 深度变化阈值(mm)
        temporal.set_option(rs.option.holes_fill, 2)              # 空洞填充
        spatial = rs.spatial_filter()
        spatial.set_option(rs.option.filter_magnitude, 2)         # 空域平滑强度
        spatial.set_option(rs.option.filter_smooth_alpha, 0.5)
        spatial.set_option(rs.option.filter_smooth_delta, 20)
        spatial.set_option(rs.option.holes_fill, 2)
    return pipeline, align, depth_scale, temporal, spatial


def grab_frames(pipeline, align, temporal, spatial):
    try:
        frames = pipeline.wait_for_frames(timeout_ms=10000)
    except RuntimeError:
        return None, None
    if align is not None:
        frames = align.process(frames)
    color = frames.get_color_frame()
    depth = frames.get_depth_frame() if align is not None else None
    if not color:
        return None, None
    gray = cv2.cvtColor(np.asanyarray(color.get_data()), cv2.COLOR_BGR2GRAY)

    if depth and temporal is not None:
        depth = temporal.process(depth)
        depth = spatial.process(depth)
    depth_img = np.asanyarray(depth.get_data()) if depth else None
    return gray, depth_img


def linear_stretch(gray, low_pct=2.0, high_pct=98.0):
    """线性灰度变换：把 [low_pct, high_pct] 分位数的灰度线性拉伸到 0~255。"""
    lo, hi = np.percentile(gray, (low_pct, high_pct))
    if hi <= lo:
        return gray
    stretched = (gray.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def ema_smooth(gray, state, alpha):
    """帧间指数平滑：state = alpha*state + (1-alpha)*gray，alpha 越大越稳。"""
    cur = gray.astype(np.float32)
    if state is None or state.shape != cur.shape:
        return cur, cur.copy()
    smoothed = alpha * state + (1.0 - alpha) * cur
    return np.clip(smoothed, 0, 255).astype(np.uint8), smoothed


def depth_to_color(depth_img, scale, max_dist):
    """把深度(uint16)按 0~max_dist 线性映射为伪彩色(JET)，无效深度显示为黑。"""
    meters = depth_img.astype(np.float32) * scale
    norm = np.clip(meters / max_dist, 0, 1)
    vis = (norm * 255).astype(np.uint8)
    vis[depth_img == 0] = 0
    return cv2.applyColorMap(vis, cv2.COLORMAP_JET)


def save_img(img, path):
    cv2.imwrite(path, img)
    print(f"已保存: {path}  ({img.shape[1]}x{img.shape[0]})", flush=True)


def main():
    parser = argparse.ArgumentParser(description="相机画面生成灰度图（可选深度图与滤波）")
    parser.add_argument("--camera", choices=("right", "left"), default="right", help="右臂/左臂相机")
    parser.add_argument("--live", action="store_true", help="实时窗口，按 s 保存、q 退出")
    parser.add_argument("--linear", action="store_true", help="线性灰度变换（对比度拉伸到 0~255）")
    parser.add_argument("--low-pct", type=float, default=2.0, help="线性拉伸下限分位数（默认 2）")
    parser.add_argument("--high-pct", type=float, default=98.0, help="线性拉伸上限分位数（默认 98）")
    parser.add_argument("--depth", action="store_true", help="同时开深度图窗口（伪彩色）")
    parser.add_argument("--max-dist", type=float, default=6.0, help="深度图显示上限距离（米，默认 6）")
    parser.add_argument("--filter", action="store_true", help="开启稳像滤波（深度时域+空域，灰度帧间EMA）")
    parser.add_argument("--smooth", type=float, default=0.6, help="灰度帧间平滑系数 0~0.95（默认 0.6，越大越稳）")
    parser.add_argument("--output", default=None, help="灰度图输出 PNG 路径")
    args = parser.parse_args()

    label, serial = CAMERAS[args.camera]
    out_dir = os.path.dirname(os.path.abspath(__file__))
    prefix = "gray_linear" if args.linear else "gray"
    ts = int(time.time())
    gray_out = args.output or os.path.join(out_dir, f"{prefix}_{args.camera}_{ts}.png")
    depth_out = os.path.join(out_dir, f"depth_{args.camera}_{ts}.png")

    process = (lambda g: linear_stretch(g, args.low_pct, args.high_pct)) if args.linear else (lambda g: g)

    pipeline, align, depth_scale, temporal, spatial = open_camera(
        serial, with_depth=args.depth, use_filter=args.filter
    )
    print(f"{label}相机 ({serial}) 已启动，深度比例 {depth_scale:.6f} m/单位，滤波={'开' if args.filter else '关'}", flush=True)
    ema_state = None
    try:
        if not args.live:
            for _ in range(10):
                gray, depth_img = grab_frames(pipeline, align, temporal, spatial)
                if gray is not None:
                    if args.filter:
                        # 静态模式多帧平滑
                        for _ in range(8):
                            g, _ = grab_frames(pipeline, align, temporal, spatial)
                            if g is not None:
                                gray, ema_state = ema_smooth(g, ema_state, args.smooth)
                    save_img(process(gray), gray_out)
                    if args.depth and depth_img is not None:
                        save_img(depth_to_color(depth_img, depth_scale, args.max_dist), depth_out)
                    break
            else:
                print("取帧失败", flush=True)
            return

        win_gray = f"Grayscale{' Linear' if args.linear else ''}{' Filtered' if args.filter else ''} - {args.camera} arm (s=save, q=quit)"
        cv2.namedWindow(win_gray, cv2.WINDOW_NORMAL)
        cv2.moveWindow(win_gray, 40, 60)
        if args.depth:
            win_depth = f"Depth{' Filtered' if args.filter else ''} - {args.camera} arm (0~{args.max_dist:g}m)"
            cv2.namedWindow(win_depth, cv2.WINDOW_NORMAL)
            cv2.moveWindow(win_depth, 720, 60)
        print("按 s 保存，q 退出", flush=True)

        while True:
            gray, depth_img = grab_frames(pipeline, align, temporal, spatial)
            if gray is None:
                continue
            if args.filter:
                gray, ema_state = ema_smooth(gray, ema_state, args.smooth)
            out = process(gray)
            cv2.imshow(win_gray, out)
            if args.depth and depth_img is not None:
                dvis = depth_to_color(depth_img, depth_scale, args.max_dist)
                cx, cy = WIDTH // 2, HEIGHT // 2
                d = float(depth_img[cy, cx]) * depth_scale
                txt = f"center {d:.3f} m" if depth_img[cy, cx] > 0 else "center --"
                cv2.putText(dvis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.imshow(win_depth, dvis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                save_img(out, gray_out)
                if args.depth and depth_img is not None:
                    save_img(dvis, depth_out)
            elif key in (ord("q"), 27):
                break
        cv2.destroyAllWindows()
    finally:
        pipeline.stop()
        print("相机已关闭", flush=True)


if __name__ == "__main__":
    main()
