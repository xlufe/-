#!/usr/bin/env python3
"""Smoke test for the balance camera and bottle perception agent."""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import mimetypes
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents import BottlePerceptionAgent
from src.cameras.camera_factory import stop_camera_manager
from src.core.config_loader import Config
from src.llm.registry import LLMRegistry
from src.llm.tasks.bottle_location import BottleLocationTask
from src.llm.types import LLMContentPart
from src.voice_interaction.adapters import CamerasModuleProvider


class RecordingCameraProvider:
    """Save exactly the image parts passed from the camera tool to the agent."""

    def __init__(self, provider, output_dir: Path) -> None:
        self.provider = provider
        self.output_dir = output_dir
        self.capture_count = 0
        self.saved_files: list[str] = []

    def capture_llm_parts(self):
        parts = [
            BottleLocationTask._prepare_image(part)
            for part in self.provider.capture_llm_parts()
        ]
        self.capture_count += 1
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for index, part in enumerate(parts, start=1):
            metadata = part.metadata or {}
            camera_name = str(metadata.get("name") or metadata.get("serial") or index)
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", camera_name)
            suffix = ".png" if part.mime_type == "image/png" else ".jpg"
            if Path(safe_name).suffix.lower() in (".jpg", ".jpeg", ".png"):
                suffix = ""
            path = self.output_dir / (
                f"capture_{self.capture_count:02d}_{index:02d}_{safe_name}{suffix}"
            )
            path.write_bytes(base64.b64decode(part.data or ""))
            self.saved_files.append(str(path.resolve()))
        return parts


class ImageFileProvider:
    """Expose one saved image through the same interface as a live camera."""

    def __init__(self, image_path: Path, *, prepared: bool = False) -> None:
        self.prepared = prepared
        self.image_path = image_path.expanduser().resolve()

    def capture_llm_parts(self):
        if not self.image_path.is_file():
            raise FileNotFoundError(f"测试图片不存在: {self.image_path}")
        mime_type = mimetypes.guess_type(self.image_path.name)[0] or "image/jpeg"
        if not mime_type.startswith("image/"):
            raise ValueError(f"不支持的测试图片格式: {self.image_path.suffix or '无扩展名'}")
        return [
            LLMContentPart(
                type="image",
                data=base64.b64encode(self.image_path.read_bytes()).decode("ascii"),
                mime_type=mime_type,
                metadata={
                    "serial": f"file:{self.image_path}",
                    "name": self.image_path.name,
                    **(
                        {"preprocessing": "right_half_then_rotate_90_clockwise"}
                        if self.prepared
                        else {}
                    ),
                },
            )
        ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="测试固定全景摄像头取帧和瓶子场景判断",
    )
    parser.add_argument(
        "--camera",
        default=None,
        help="摄像头名称；默认使用config.env中的VISION_CAMERA_NAME",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="直接分析已有图片；设置后不启动摄像头",
    )
    parser.add_argument(
        "--image-prepared",
        action="store_true",
        help="输入图片已是调试目录中保存的模型实际输入，不再裁剪旋转",
    )
    parser.add_argument(
        "--provider",
        default="balance_qwen",
        help="视觉模型provider，默认balance_qwen（与天平读数共用Qwen模型）",
    )
    parser.add_argument("--attempts", type=int, default=1, help="视觉判断尝试次数")
    parser.add_argument(
        "--minimum-confidence",
        type=float,
        default=0.7,
        help="接受ON_BALANCE/NOT_ON_BALANCE的最低置信度",
    )
    parser.add_argument(
        "--save-dir",
        default="data/perception_debug",
        help="保存实际送入模型的JPEG目录",
    )
    parser.add_argument(
        "--camera-only",
        action="store_true",
        help="只测试摄像头并保存画面，不调用视觉模型",
    )
    return parser


async def run_test(args: argparse.Namespace) -> int:
    config = Config.get_instance()
    camera_name = args.camera
    if camera_name is None:
        camera_name = config.VISION_CAMERA_NAME or None
    if args.image is not None:
        camera_name = None

    base_camera = (
        ImageFileProvider(args.image, prepared=args.image_prepared)
        if args.image is not None
        else CamerasModuleProvider(camera_name=camera_name)
    )
    camera = RecordingCameraProvider(base_camera, Path(args.save_dir))

    try:
        if args.camera_only:
            parts = list(camera.capture_llm_parts())
            result = {
                "camera_name_filter": camera_name,
                "input_image": (
                    str(args.image.expanduser().resolve()) if args.image else None
                ),
                "input_image_prepared": args.image_prepared,
                "image_count": len(parts),
                "camera_names": [
                    (part.metadata or {}).get("name")
                    or (part.metadata or {}).get("serial")
                    or "unknown"
                    for part in parts
                ],
                "saved_files": camera.saved_files,
            }
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if parts else 2

        registry = LLMRegistry.from_config(config)
        agent = BottlePerceptionAgent(
            vision_task=registry.bottle_location,
            camera_provider=camera,
            model_provider=args.provider,
            minimum_confidence=args.minimum_confidence,
            max_attempts=args.attempts,
        )
        observation = await agent.run()
        result = observation.to_dict()
        result["camera_name_filter"] = camera_name
        result["input_image"] = (
            str(args.image.expanduser().resolve()) if args.image else None
        )
        result["input_image_prepared"] = args.image_prepared
        result["saved_files"] = camera.saved_files
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if observation.is_reliable else 2
    finally:
        if args.image is None:
            stop_camera_manager()


def main() -> int:
    args = build_parser().parse_args()
    try:
        return asyncio.run(run_test(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
