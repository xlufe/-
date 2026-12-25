"""Left / right arm RealSense camera dual-window preview.

Bound by serial number to avoid /dev/videoX renumbering:
    Left arm : 348522074153 (USB 8-1.2)
    Right arm: 348522071921 (USB 8-1.1)

One independent window per camera. Press q or ESC to quit.
"""

import cv2
import numpy as np
import pyrealsense2 as rs

try:
    from scripts._config import get_camera_sn
except ImportError:
    from _config import get_camera_sn

CAMERAS = [
    ("Left arm", get_camera_sn(0, "348522074153"), 40, 60),
    ("Right arm", get_camera_sn(1, "348522071921"), 720, 60),
]
WIDTH, HEIGHT, FPS = 640, 480, 30


def open_camera(serial: str):
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    pipeline.start(cfg)
    return pipeline


def main() -> None:
    pipelines = []
    try:
        for name, serial, _, _ in CAMERAS:
            pipelines.append((name, serial, open_camera(serial)))
            print(f"{name} ({serial}) started", flush=True)
    except Exception as exc:
        print(f"Start failed: {exc}", flush=True)
        for _, _, p in pipelines:
            p.stop()
        return

    windows = [f"{name} ({serial})" for name, serial, _, _ in CAMERAS]
    for (name, serial, x, y), win in zip(CAMERAS, windows):
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, WIDTH, HEIGHT)
        cv2.moveWindow(win, x, y)
    print("Press q or ESC to quit", flush=True)

    try:
        while True:
            for (name, serial, _, _), win, (_, _, pipe) in zip(CAMERAS, windows, pipelines):
                frames = pipe.wait_for_frames()
                color = frames.get_color_frame()
                if not color:
                    continue
                img = np.asanyarray(color.get_data()).copy()
                cv2.putText(img, f"{name} ({serial})", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow(win, img)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cv2.destroyAllWindows()
        for _, _, p in pipelines:
            p.stop()
        print("Cameras closed", flush=True)


if __name__ == "__main__":
    main()
