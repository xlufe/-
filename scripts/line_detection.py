"""灰度图上的霍夫直线检测（独立窗口，不干扰现有相机窗口）。

默认用左臂相机，避免与右臂相机的灰度/深度窗口争抢设备。
流程：灰度 -> 高斯模糊 -> Canny -> HoughLinesP 画线，叠加在灰度图上。

用法:
    .venv/bin/python scripts/line_detection.py
    .venv/bin/python scripts/line_detection.py --min-line 40 --max-gap 10
    .venv/bin/python scripts/line_detection.py --camera right   # 右臂相机空闲时可用
"""

import argparse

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


def main():
    parser = argparse.ArgumentParser(description="灰度图线段检测")
    parser.add_argument("--camera", choices=("right", "left"), default="left", help="默认左臂相机")
    parser.add_argument("--min-line", type=int, default=30, help="最短线段长度(像素，默认 30)")
    parser.add_argument("--max-gap", type=int, default=10, help="线段最大断点(像素，默认 10)")
    parser.add_argument("--canny-low", type=int, default=50)
    parser.add_argument("--canny-high", type=int, default=150)
    parser.add_argument("--hough-threshold", type=int, default=20, help="霍夫累加器阈值(默认 20)")
    args = parser.parse_args()

    label, serial = CAMERAS[args.camera]
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    pipeline.start(cfg)
    print(f"{label}相机 ({serial}) 已启动，灰度图线段检测", flush=True)

    window = f"Line Detection (Gray) - {args.camera} arm (q=quit)"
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
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)

            # 直接对灰度图做 Canny 边缘 + 霍夫直线检测
            edges = cv2.Canny(blur, args.canny_low, args.canny_high)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=args.hough_threshold,
                                    minLineLength=args.min_line, maxLineGap=args.max_gap)

            # 在灰度图上叠加红线
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            n = 0
            if lines is not None:
                for l in lines[:, 0]:
                    x1, y1, x2, y2 = l
                    cv2.line(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    n += 1
            cv2.putText(vis, f"lines: {n}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(window, vis)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cv2.destroyAllWindows()
        pipeline.stop()
        print("已关闭", flush=True)


if __name__ == "__main__":
    main()
