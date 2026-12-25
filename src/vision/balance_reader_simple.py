# -*- coding: utf-8 -*-
"""极简天平读数：拍一张摄像头画面，交给视觉大模型读取数字。"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.request

DEFAULT_PROVIDER = os.getenv("BALANCE_READER_PROVIDER", "doubao").strip().lower()
PROVIDERS = {
    "doubao": {
        "api_key": os.getenv(
            "VVEAI_API_KEY",
            "sk-xGaKDGeZMhr2DGaLC0B897FeAd9041Ff9a90070672C0A4E9",
        ),
        "base_url": os.getenv("VVEAI_BASE_URL", "https://api.vveai.com/v1"),
        "model": os.getenv("VVEAI_MODEL", "doubao-seed-2-1-lite-260915"),
    },
    "qwen": {
        "api_key": os.getenv(
            "QWEN_API_KEY",
            "sk-ws-H.EMEMLHX.aoox.MEQCIC3Ty11AA2ISPT5oIDYqgQIGDF6YRK2LqZ0RbbXKx2XqAiBtUrLKWiql72qZ5_JhCw2PZjWKryHaEfXCrXyzkupEHg",
        ),
        "base_url": os.getenv(
            "QWEN_BASE_URL",
            "https://llm-jsczn3ka5kx5ibia.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        ),
        "model": os.getenv("QWEN_MODEL", "qwen3.6-flash"),
    },
}


def get_provider_config(provider: str | None = None) -> dict:
    name = (provider or DEFAULT_PROVIDER).strip().lower()
    if name not in PROVIDERS:
        raise ValueError(f"未知 provider: {provider}; 可选: {', '.join(PROVIDERS)}")
    cfg = PROVIDERS[name].copy()
    cfg["base_url"] = cfg["base_url"].rstrip("/")
    if not cfg["api_key"]:
        raise RuntimeError(f"{name} provider 缺少 API key")
    return cfg


def capture_image(camera_index: int = 0):
    import cv2

    cap = cv2.VideoCapture(camera_index)
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"无法读取摄像头 index={camera_index}")
        return frame
    finally:
        cap.release()


def capture_manager_jpeg(
    camera_name: str,
    wait_timeout_s: float = 2.0,
    manager_factory=None,
) -> bytes:
    """Read one unmodified JPEG from the named shared camera."""
    name = str(camera_name or "").strip()
    if not name:
        raise ValueError("天平相机名称不能为空")

    if manager_factory is None:
        from src.cameras.camera_factory import get_camera_manager

        manager_factory = get_camera_manager
    manager = manager_factory()
    if manager is None:
        raise RuntimeError("相机管理器未初始化，无法读取天平画面")

    deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
    while True:
        frames = manager.get_latest_jpegs() if hasattr(manager, "get_latest_jpegs") else []
        for serial, frame_name, jpeg_bytes in frames:
            if str(serial) == name or str(frame_name) == name:
                return bytes(jpeg_bytes)
        if time.monotonic() >= deadline:
            break
        time.sleep(0.1)

    info = manager.get_cameras_info() if hasattr(manager, "get_cameras_info") else "未知"
    raise RuntimeError(f"未获取到天平相机 {name} 的原始画面，相机状态: {info}")


def frame_to_jpeg(frame) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("图片编码失败")
    return bytes(buf)


def prepare_balance_ocr_jpeg(
    jpeg_bytes: bytes,
    rotation_degrees: int = 180,
) -> bytes:
    """Rotate only the image sent to the balance-reading model."""
    rotation = int(rotation_degrees) % 360
    if rotation == 0:
        return bytes(jpeg_bytes)
    if rotation not in (90, 180, 270):
        raise ValueError("BALANCE_IMAGE_ROTATION 只支持 0、90、180、270")

    import cv2
    import numpy as np

    frame = cv2.imdecode(
        np.frombuffer(jpeg_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if frame is None:
        raise RuntimeError("天平计数画面无法解码")

    rotate_codes = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    prepared = cv2.rotate(frame, rotate_codes[rotation])
    ok, buffer = cv2.imencode(
        ".jpg",
        prepared,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )
    if not ok:
        raise RuntimeError("天平计数画面JPEG编码失败")
    return bytes(buffer)


def jpeg_to_data_url(jpeg_bytes: bytes) -> str:
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def image_to_data_url(frame) -> str:
    return jpeg_to_data_url(frame_to_jpeg(frame))


def ask_model(image_url: str, provider: str | None = None) -> str:
    cfg = get_provider_config(provider)

    payload = {
        "model": cfg["model"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "读取图中天平显示的数值，只返回数字。"},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 16,
    }

    req = urllib.request.Request(
        f"{cfg['base_url']}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {cfg['api_key']}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def parse_value(text: str) -> float:
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        raise RuntimeError(f"模型返回中没有数字: {text}")
    return float(match.group(0))


def capture_balance_jpeg(
    camera_index: int | None = None,
    *,
    camera_name: str | None = None,
) -> bytes:
    """Capture and orient the balance OCR input independently of bottle vision."""
    from src.core.config_loader import Config

    config = Config.get_instance()
    if camera_index is not None:
        source_jpeg = frame_to_jpeg(capture_image(camera_index))
        return prepare_balance_ocr_jpeg(
            source_jpeg,
            config.BALANCE_IMAGE_ROTATION,
        )

    selected_name = str(
        camera_name
        or config.BALANCE_CAMERA_NAME
        or config.VISION_CAMERA_NAME
        or ""
    ).strip()
    if selected_name:
        source_jpeg = capture_manager_jpeg(
            selected_name,
            wait_timeout_s=config.BALANCE_CAMERA_WAIT_TIMEOUT_S,
        )
        return prepare_balance_ocr_jpeg(
            source_jpeg,
            config.BALANCE_IMAGE_ROTATION,
        )

    source_jpeg = frame_to_jpeg(capture_image(config.BALANCE_CAMERA_INDEX))
    return prepare_balance_ocr_jpeg(
        source_jpeg,
        config.BALANCE_IMAGE_ROTATION,
    )


def read_balance(
    camera_index: int | None = None,
    provider: str | None = None,
    *,
    camera_name: str | None = None,
) -> float:
    jpeg_bytes = capture_balance_jpeg(camera_index, camera_name=camera_name)
    reply = ask_model(jpeg_to_data_url(jpeg_bytes), provider=provider)
    return parse_value(reply)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="极简天平读数：摄像头拍照后交给视觉大模型读取数字")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default=DEFAULT_PROVIDER, help="模型供应商")
    camera_group = parser.add_mutually_exclusive_group()
    camera_group.add_argument(
        "--camera-name",
        default=None,
        help="相机管理器中的天平相机名称；默认读取BALANCE_CAMERA_NAME/VISION_CAMERA_NAME",
    )
    camera_group.add_argument(
        "--camera-index",
        type=int,
        default=None,
        help="兼容旧设备：直接使用OpenCV摄像头index",
    )
    args = parser.parse_args()

    value = read_balance(
        camera_index=args.camera_index,
        camera_name=args.camera_name,
        provider=args.provider,
    )
    print(value)
