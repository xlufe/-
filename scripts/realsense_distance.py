"""右臂 RealSense D435 测距工具。

用法:
    .venv/bin/python scripts/realsense_distance.py            # 鼠标点击测距
    .venv/bin/python scripts/realsense_distance.py --center   # 只测中心点（无界面）
    .venv/bin/python scripts/realsense_distance.py --region 300 200 50   # 区域平均测距

交互窗口:
    鼠标左键点击画面任意位置 -> 显示该点距离（米）
    按 q 或 ESC 退出

相机序列号固定为右臂相机 (USB 8-1.1)，如设备更换可用 --serial 覆盖。
"""

import argparse
import time

import numpy as np

try:
    import cv2
    import pyrealsense2 as rs
except ImportError as exc:
    raise SystemExit("需要 pyrealsense2 和 opencv-python（在项目 .venv 中）") from exc

try:
    from scripts._config import get_camera_sn
except ImportError:
    from _config import get_camera_sn

RIGHT_ARM_SERIAL = get_camera_sn(1, "348522071921")
WIDTH, HEIGHT, FPS = 640, 480, 30


def open_camera(serial: str, width: int, height: int, fps: int):
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    return pipeline, align, depth_scale


def point_distance(depth_image, x: int, y: int, scale: float) -> float:
    """读取深度图上 (x, y) 处的距离（米）。"""
    h, w = depth_image.shape
    if not (0 <= x < w and 0 <= y < h):
        return 0.0
    return float(depth_image[y, x]) * scale


def region_mean_distance(depth_image, cx: int, cy: int, radius: int, scale: float) -> tuple[float, int]:
    """以 (cx, cy) 为中心、边长 2*radius+1 的有效深度均值（米）及有效像素数。"""
    h, w = depth_image.shape
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    region = depth_image[y0:y1, x0:x1]
    valid = region[region > 0]
    if valid.size == 0:
        return 0.0, 0
    return float(np.mean(valid)) * scale, int(valid.size)


def main() -> None:
    parser = argparse.ArgumentParser(description="右臂 RealSense D435 测距")
    parser.add_argument("--serial", default=RIGHT_ARM_SERIAL, help="相机序列号")
    parser.add_argument("--center", action="store_true", help="只测中心点，无显示窗口")
    parser.add_argument("--samples", type=int, default=30, help="--center 模式采样帧数")
    parser.add_argument("--region", type=int, nargs=3, metavar=("X", "Y", "R"),
                        help="区域平均测距: 中心x 中心y 半径")
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    parser.add_argument("--fps", type=int, default=FPS)
    args = parser.parse_args()

    pipeline, align, depth_scale = open_camera(args.serial, args.width, args.height, args.fps)
    print(f"相机 {args.serial} 已启动，深度比例 {depth_scale:.6f} m/单位")

    try:
        if args.center:
            dists = []
            for _ in range(args.samples):
                frames = pipeline.wait_for_frames()
                frames = align.process(frames)
                depth = frames.get_depth_frame()
                if depth:
                    img = np.asanyarray(depth.get_data())
                    d = point_distance(img, args.width // 2, args.height // 2, depth_scale)
                    if d > 0:
                        dists.append(d)
            if dists:
                print(f"中心点距离: 均值 {np.mean(dists):.3f} m, 中位数 {np.median(dists):.3f} m, "
                      f"最小 {min(dists):.3f} m, 最大 {max(dists):.3f} m ({len(dists)} 帧)")
            else:
                print("中心点无有效深度（可能超出测量范围或对着无纹理/吸光表面）")
            return

        if args.region:
            cx, cy, radius = args.region
            dists, counts = [], []
            for _ in range(args.samples):
                frames = pipeline.wait_for_frames()
                frames = align.process(frames)
                depth = frames.get_depth_frame()
                if depth:
                    img = np.asanyarray(depth.get_data())
                    d, n = region_mean_distance(img, cx, cy, radius, depth_scale)
                    if d > 0:
                        dists.append(d)
                        counts.append(n)
            if dists:
                print(f"区域 ({cx},{cy}) r={radius}: 均值 {np.mean(dists):.3f} m, "
                      f"中位数 {np.median(dists):.3f} m, 平均有效像素 {np.mean(counts):.0f} ({len(dists)} 帧)")
            else:
                print("区域内无有效深度")
            return

        # 交互模式：鼠标点击测距
        selected = {"point": None}
        window = "Right-arm Camera - click to measure"

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                selected["point"] = (x, y)

        cv2.namedWindow(window)
        cv2.setMouseCallback(window, on_mouse)

        print("鼠标点击画面测距，按 q 退出")
        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)
            color = frames.get_color_frame()
            depth = frames.get_depth_frame()
            if not color or not depth:
                continue
            color_img = np.asanyarray(color.get_data())
            depth_img = np.asanyarray(depth.get_data())

            cx, cy = args.width // 2, args.height // 2
            d_center = point_distance(depth_img, cx, cy, depth_scale)
            cv2.putText(color_img, f"Center: {d_center:.3f} m" if d_center > 0 else "Center: --",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            pt = selected["point"]
            if pt is not None:
                x, y = pt
                d = point_distance(depth_img, x, y, depth_scale)
                label = f"{d:.3f} m" if d > 0 else "--"
                cv2.circle(color_img, (x, y), 5, (0, 0, 255), -1)
                cv2.putText(color_img, f"({x},{y}) {label}", (x + 10, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow(window, color_img)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
        cv2.destroyAllWindows()
    finally:
        pipeline.stop()
        print("相机已关闭")


if __name__ == "__main__":
    main()
