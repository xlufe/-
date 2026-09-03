"""Specialized child agent for observing the target bottle location."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..llm.tasks.bottle_location import (
    BottleLocation,
    BottleLocationResult,
    BottleSceneState,
)


@dataclass(frozen=True)
class BottlePerceptionResult:
    scene_state: BottleSceneState = BottleSceneState.UNKNOWN
    confidence: float = 0.0
    camera_names: tuple[str, ...] = field(default_factory=tuple)
    image_count: int = 0
    attempts: int = 0
    elapsed_ms: float = 0.0
    provider: str = ""
    model: str = ""
    error: Optional[str] = None
    observed_at: float = field(default_factory=time.time)

    @property
    def balance_occupied(self) -> Optional[bool]:
        if self.scene_state == BottleSceneState.UNKNOWN:
            return None
        return self.scene_state == BottleSceneState.ON_BALANCE

    @property
    def bottle_visible(self) -> Optional[bool]:
        return self.balance_occupied

    @property
    def location(self) -> BottleLocation:
        if self.scene_state == BottleSceneState.ON_BALANCE:
            return BottleLocation.ON_BALANCE
        if self.scene_state == BottleSceneState.NOT_ON_BALANCE:
            return BottleLocation.NOT_ON_BALANCE
        return BottleLocation.UNKNOWN

    @property
    def evidence(self) -> str:
        evidence_by_state = {
            BottleSceneState.ON_BALANCE: "天平秤盘上有瓶子",
            BottleSceneState.NOT_ON_BALANCE: "天平秤盘上没有瓶子",
            BottleSceneState.UNKNOWN: "无法可靠判断天平秤盘上是否有瓶子",
        }
        return evidence_by_state[self.scene_state]

    @property
    def is_reliable(self) -> bool:
        return self.error is None and self.scene_state != BottleSceneState.UNKNOWN

    @property
    def is_actionable(self) -> bool:
        return self.is_reliable

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_state": self.scene_state.value,
            "bottle_location": self.location.value,
            "confidence": self.confidence,
            "bottle_visible": self.bottle_visible,
            "balance_occupied": self.balance_occupied,
            "evidence": self.evidence,
            "camera_names": list(self.camera_names),
            "image_count": self.image_count,
            "attempts": self.attempts,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "provider": self.provider,
            "model": self.model,
            "error": self.error,
            "observed_at": self.observed_at,
            "source_agent": "bottle_perception",
            "reliable": self.is_reliable,
            "actionable": self.is_actionable,
        }


class BottlePerceptionAgent:
    """Run a bounded observe-evaluate-retry loop using camera and vision tools."""

    def __init__(
        self,
        vision_task,
        camera_provider,
        *,
        model_provider: str = "balance_qwen",
        minimum_confidence: float = 0.7,
        max_attempts: int = 2,
        retry_delay_s: float = 0.2,
    ) -> None:
        self.vision_task = vision_task
        self.camera_provider = camera_provider
        self.model_provider = model_provider
        self.minimum_confidence = max(0.0, min(1.0, float(minimum_confidence)))
        self.max_attempts = max(1, int(max_attempts))
        self.retry_delay_s = max(0.0, float(retry_delay_s))

    async def run(
        self,
        goal: str = "判断天平秤盘上是否有瓶子",
    ) -> BottlePerceptionResult:
        started = time.perf_counter()
        last_result = BottleLocationResult(BottleSceneState.UNKNOWN)
        last_error: Optional[str] = None
        camera_names: tuple[str, ...] = ()
        image_count = 0

        if self.camera_provider is None:
            return self._finish(
                started,
                last_result,
                attempts=0,
                error="摄像头未初始化",
            )

        for attempt in range(1, self.max_attempts + 1):
            try:
                images = list(self.camera_provider.capture_llm_parts())
                image_count = len(images)
                camera_names = self._camera_names(images)
                if not images:
                    last_error = "没有获取到摄像头画面"
                    last_result = BottleLocationResult(BottleSceneState.UNKNOWN)
                else:
                    last_result = await self.vision_task.observe(
                        images,
                        goal=goal,
                        observation_context=self._observation_context(camera_names),
                        provider=self.model_provider,
                    )
                    last_error = last_result.error
            except Exception as exc:
                last_error = str(getattr(exc, "technical_detail", "") or exc)
                last_result = BottleLocationResult(
                    BottleSceneState.UNKNOWN,
                    error=last_error,
                )

            if self._accept(last_result):
                return self._finish(
                    started,
                    last_result,
                    attempts=attempt,
                    camera_names=camera_names,
                    image_count=image_count,
                )
            if attempt < self.max_attempts and self.retry_delay_s:
                await asyncio.sleep(self.retry_delay_s)

        return self._finish(
            started,
            last_result,
            attempts=self.max_attempts,
            camera_names=camera_names,
            image_count=image_count,
            error=last_error or "视觉模型无法可靠判断天平秤盘上是否有瓶子",
        )

    def _accept(self, result: BottleLocationResult) -> bool:
        base_valid = (
            result.error is None
            and result.scene_state != BottleSceneState.UNKNOWN
            and result.confidence >= self.minimum_confidence
        )
        return base_valid

    @staticmethod
    def _camera_names(images: Sequence[Any]) -> tuple[str, ...]:
        names = []
        for image in images:
            metadata = image.metadata or {}
            name = str(metadata.get("name") or metadata.get("serial") or "unknown")
            if name not in names:
                names.append(name)
        return tuple(names)

    @staticmethod
    def _observation_context(camera_names: tuple[str, ...]) -> str:
        names = ", ".join(camera_names) if camera_names else "未命名摄像头"
        return (
            f"当前画面来自固定天平摄像头：{names}；"
            "画面只用于判断天平秤盘上是否有瓶子。"
        )

    @staticmethod
    def _finish(
        started: float,
        result: BottleLocationResult,
        *,
        attempts: int,
        camera_names: tuple[str, ...] = (),
        image_count: int = 0,
        error: Optional[str] = None,
    ) -> BottlePerceptionResult:
        return BottlePerceptionResult(
            scene_state=(
                result.scene_state if error is None else BottleSceneState.UNKNOWN
            ),
            confidence=result.confidence,
            camera_names=camera_names,
            image_count=image_count,
            attempts=attempts,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            provider=result.provider,
            model=result.model,
            error=error,
        )
