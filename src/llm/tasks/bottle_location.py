"""Structured bottle-scene classification for the perception agent."""
from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional, Sequence

from ..base import BaseLLMClient
from ..errors import LLMError
from ..types import LLMCapability, LLMContentPart, LLMMessage
from .profiles import TaskProfile

logger = logging.getLogger(__name__)
ClientResolver = Callable[[TaskProfile, Optional[str]], BaseLLMClient]


class BottleSceneState(str, Enum):
    ON_BALANCE = "ON_BALANCE"
    NOT_ON_BALANCE = "NOT_ON_BALANCE"
    UNKNOWN = "UNKNOWN"


class BottleLocation(str, Enum):
    """Bottle state relative to the balance."""

    ON_BALANCE = "ON_BALANCE"
    NOT_ON_BALANCE = "NOT_ON_BALANCE"
    UNKNOWN = "UNKNOWN"


_SCENE_EVIDENCE = {
    BottleSceneState.ON_BALANCE: "天平秤盘上有瓶子",
    BottleSceneState.NOT_ON_BALANCE: "天平秤盘上没有瓶子",
    BottleSceneState.UNKNOWN: "无法可靠判断天平秤盘上是否有瓶子",
}


@dataclass(frozen=True)
class BottleLocationResult:
    scene_state: BottleSceneState
    confidence: float = 0.0
    provider: str = ""
    model: str = ""
    raw_text: str = ""
    error: Optional[str] = None

    @property
    def balance_occupied(self) -> Optional[bool]:
        if self.scene_state == BottleSceneState.UNKNOWN:
            return None
        return self.scene_state == BottleSceneState.ON_BALANCE

    @property
    def bottle_visible(self) -> Optional[bool]:
        return self.balance_occupied

    @property
    def evidence(self) -> str:
        return _SCENE_EVIDENCE[self.scene_state]

    @property
    def location(self) -> BottleLocation:
        if self.scene_state == BottleSceneState.ON_BALANCE:
            return BottleLocation.ON_BALANCE
        if self.scene_state == BottleSceneState.NOT_ON_BALANCE:
            return BottleLocation.NOT_ON_BALANCE
        return BottleLocation.UNKNOWN


BOTTLE_LOCATION_PROFILE = TaskProfile(
    name="bottle_location",
    temperature=0.0,
    max_tokens=128,
    response_format="json",
    default_provider="balance_qwen",
    required_capabilities=(LLMCapability.CHAT, LLMCapability.VISION_CHAT),
    response_mode="text",
    enable_thinking=False,
    system_prompt_template="""你是固定实验台的瓶子场景感知模块。

输入是摄像头原图右半部分经过顺时针旋转后的画面。你只判断电子天平秤盘上是否有可用于加粉的实验瓶，不判断其他位置。

固定画面布局：
- 电子天平的圆形金属秤盘和数字显示屏会出现在画面中。
- 只有圆形金属秤盘是瓶子承载区域，数字显示屏不属于秤盘。

判断规则：
- 瓶底实际放置在圆形金属秤盘上，算天平有瓶子。
- 不要因为瓶身或瓶口在二维画面中与秤盘重叠，就判断瓶子在天平上。
- 不要把秤盘反光、显示屏、机械臂、夹爪或线缆识别成瓶子。

场景状态必须严格选择以下一个：
- ON_BALANCE：天平秤盘上明确有瓶子。
- NOT_ON_BALANCE：天平秤盘上明确没有瓶子。
- UNKNOWN：画面遮挡、模糊或其他原因导致无法可靠判断。

只返回以下JSON对象，不要返回布尔字段、位置字段、说明文字或其他内容：
{
  "scene_state": "ON_BALANCE | NOT_ON_BALANCE | UNKNOWN",
  "confidence": 0.0
}
""",
)


class BottleLocationTask:
    """Convert one camera observation into a single bottle scene state."""

    def __init__(
        self,
        llm: Optional[BaseLLMClient] = None,
        profile: TaskProfile = BOTTLE_LOCATION_PROFILE,
        client_resolver: Optional[ClientResolver] = None,
    ) -> None:
        self._llm = llm
        self._profile = profile
        self._client_resolver = client_resolver

    async def observe(
        self,
        images: Sequence[LLMContentPart],
        *,
        goal: str = "判断天平秤盘上是否有瓶子",
        observation_context: str = "",
        profile: Optional[TaskProfile] = None,
        provider: Optional[str] = None,
        **chat_options: Any,
    ) -> BottleLocationResult:
        active_profile = profile or self._profile
        llm = self._resolve_llm(active_profile, provider)
        if not llm.is_available():
            return self._unknown(f"{llm.get_provider_name()} 视觉模型不可用")
        if not images:
            return self._unknown("没有可用的摄像头画面")

        context = observation_context.strip() or "当前画面来自固定全景摄像头。"
        question = f"感知目标：{goal}\n观察信息：{context}\n请返回场景状态JSON。"
        prepared_images = [self._prepare_image(image) for image in images]
        messages = [
            LLMMessage(role="system", content=active_profile.render_system_prompt()),
            LLMMessage(
                role="user",
                content=[LLMContentPart(type="text", text=question), *prepared_images],
            ),
        ]
        try:
            response = await llm.chat(
                messages,
                **active_profile.chat_options(**chat_options),
            )
            return self._parse_response(
                response.text,
                provider=response.provider,
                model=response.model,
            )
        except LLMError as exc:
            logger.warning("瓶子场景视觉调用失败: %s", exc)
            return self._unknown(str(exc))
        except Exception as exc:
            logger.warning("瓶子场景视觉判断失败: %s", exc, exc_info=True)
            return self._unknown(str(exc))

    def _resolve_llm(
        self,
        profile: TaskProfile,
        provider: Optional[str],
    ) -> BaseLLMClient:
        if self._client_resolver is not None:
            return self._client_resolver(profile, provider)
        if self._llm is None:
            raise ValueError("BottleLocationTask 未配置 LLM client")
        return self._llm

    @staticmethod
    def _prepare_image(image: LLMContentPart) -> LLMContentPart:
        """Keep the right half of a camera frame, then rotate it clockwise."""
        if image.type != "image" or not image.data:
            return image
        metadata = dict(image.metadata or {})
        if metadata.get("preprocessing") == "right_half_then_rotate_90_clockwise":
            return image

        import cv2
        import numpy as np

        encoded = image.data
        if encoded.startswith("data:"):
            _, encoded = encoded.split(",", 1)
        source = cv2.imdecode(
            np.frombuffer(base64.b64decode(encoded), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if source is None or source.shape[1] < 2:
            raise ValueError("瓶子感知画面无法解码或宽度不足")

        right_half = source[:, source.shape[1] // 2:]
        prepared = cv2.rotate(right_half, cv2.ROTATE_90_CLOCKWISE)
        ok, buffer = cv2.imencode(
            ".jpg",
            prepared,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        if not ok:
            raise ValueError("瓶子感知画面JPEG编码失败")

        metadata["preprocessing"] = "right_half_then_rotate_90_clockwise"
        metadata["source_size"] = [int(source.shape[1]), int(source.shape[0])]
        metadata["prepared_size"] = [int(prepared.shape[1]), int(prepared.shape[0])]
        return LLMContentPart(
            type="image",
            data=base64.b64encode(buffer.tobytes()).decode("ascii"),
            mime_type="image/jpeg",
            metadata=metadata,
        )

    @classmethod
    def _parse_response(
        cls,
        text: str,
        *,
        provider: str = "",
        model: str = "",
    ) -> BottleLocationResult:
        try:
            data = json.loads(cls._extract_json(text))
            if not isinstance(data, dict):
                raise ValueError("视觉结果必须是JSON对象")

            raw_state = str(data.get("scene_state") or "UNKNOWN").strip().upper()
            aliases = {
                "BALANCE": BottleSceneState.ON_BALANCE,
                "NONE": BottleSceneState.NOT_ON_BALANCE,
                "NO_BOTTLE": BottleSceneState.NOT_ON_BALANCE,
            }
            try:
                scene_state = BottleSceneState(raw_state)
            except ValueError:
                scene_state = aliases.get(raw_state)
                if scene_state is None:
                    raise ValueError(f"未知scene_state: {raw_state}")

            confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
            return BottleLocationResult(
                scene_state=scene_state,
                confidence=confidence,
                provider=provider,
                model=model,
                raw_text=text,
            )
        except Exception as exc:
            logger.warning("瓶子场景结果解析失败: %s; raw=%s", exc, text)
            return BottleLocationResult(
                scene_state=BottleSceneState.UNKNOWN,
                raw_text=text,
                error=f"无法解析瓶子场景结果: {exc}",
            )

    @staticmethod
    def _extract_json(text: str) -> str:
        stripped = (text or "").strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if len(lines) >= 3:
                stripped = "\n".join(lines[1:-1]).strip()
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start >= 0 and end > start:
            return stripped[start:end + 1]
        return stripped

    @staticmethod
    def _unknown(error: str) -> BottleLocationResult:
        return BottleLocationResult(
            scene_state=BottleSceneState.UNKNOWN,
            error=error,
        )
