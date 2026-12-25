"""scripts 目录共享配置：统一从项目根 config.env / 环境变量读取设备参数。"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / "config.env", override=False)


def get_robot1_ip(default: str = "192.168.3.19") -> str:
    return os.getenv("ROBOT1_IP", default).strip() or default


def get_robot2_ip(default: str = "192.168.3.18") -> str:
    return os.getenv("ROBOT2_IP", default).strip() or default


def get_robot_port(default: int = 8080) -> int:
    return int(os.getenv("ROBOT1_PORT", default) or default)


def get_realsense_sns() -> list[str]:
    return [s.strip() for s in os.getenv("REALSENSE_DEVICE_SN", "").split(",") if s.strip()]


def get_camera_sn(index: int, default: str = "") -> str:
    sns = get_realsense_sns()
    return sns[index] if index < len(sns) else default
