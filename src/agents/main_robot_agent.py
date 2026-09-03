"""Main robot agent that delegates bounded environment observation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ..llm.tasks.bottle_location import BottleSceneState
from .bottle_perception_agent import BottlePerceptionAgent, BottlePerceptionResult


@dataclass(frozen=True)
class CommandContext:
    user_text: str
    required_context: tuple[str, ...]
    bottle: Optional[BottlePerceptionResult] = None
    bottle_state_source: str = ""

    @property
    def requires_bottle_state(self) -> bool:
        return "bottle_location" in self.required_context

    @property
    def can_plan(self) -> bool:
        return (
            not self.requires_bottle_state
            or (self.bottle is not None and self.bottle.is_actionable)
        )

    def world_state(self) -> dict[str, Any]:
        if self.bottle is None:
            return {}
        bottle = self.bottle.to_dict()
        if self.bottle_state_source:
            bottle["state_source"] = self.bottle_state_source
        return {"bottle": bottle}


@dataclass(frozen=True)
class PlannedTaskCall:
    """One allowlisted saved task selected by the main agent."""

    task_name: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StateDrivenTaskPlan:
    """Deterministic task composition derived from the perceived bottle state."""

    tasks: tuple[PlannedTaskCall, ...]
    message: str = ""


class MainRobotAgent:
    """Coordinate command preparation and delegate perception to a child agent."""

    BOTTLE_CONTEXT_KEY = "bottle_location"
    SUPPORTED_CONTEXT = frozenset({BOTTLE_CONTEXT_KEY})
    TASK_NAMES = {
        "left1.task": "left1.task",
        "left2.task": "left2.task",
        "add_powder_a.task": "add_powder_A.task",
        "add_powder_b.task": "add_powder_B.task",
    }

    def __init__(self, bottle_perception_agent: BottlePerceptionAgent) -> None:
        self.bottle_perception_agent = bottle_perception_agent
        self.latest_bottle_state: Optional[BottlePerceptionResult] = None
        self.latest_bottle_state_source = ""

    async def prepare_context(
        self,
        user_text: str,
        required_context: list[str] | tuple[str, ...],
    ) -> CommandContext:
        required = tuple(dict.fromkeys(
            str(name).strip()
            for name in required_context
            if str(name).strip()
        ))
        unsupported = set(required).difference(self.SUPPORTED_CONTEXT)
        if unsupported:
            names = ", ".join(sorted(unsupported))
            raise ValueError(f"Unsupported environment context: {names}")

        bottle = None
        bottle_state_source = ""
        if self.BOTTLE_CONTEXT_KEY in required:
            if self.can_reuse_context(required):
                bottle = self.latest_bottle_state
                bottle_state_source = self.latest_bottle_state_source
            else:
                bottle = await self.bottle_perception_agent.run(
                    goal=(
                        "Determine whether the bottle is on the balance for "
                        f"robot command: {user_text}"
                    ),
                )
                self.latest_bottle_state = bottle
                bottle_state_source = "perception"
                self.latest_bottle_state_source = bottle_state_source

        return CommandContext(
            user_text=user_text,
            required_context=required,
            bottle=bottle,
            bottle_state_source=bottle_state_source,
        )

    def can_reuse_context(
        self,
        required_context: list[str] | tuple[str, ...],
    ) -> bool:
        required = {str(name).strip() for name in required_context}
        return (
            self.BOTTLE_CONTEXT_KEY in required
            and self.latest_bottle_state is not None
            and self.latest_bottle_state.is_actionable
            and self.latest_bottle_state_source.startswith("execution:")
        )

    def record_successful_tasks(
        self,
        task_names: list[str] | tuple[str, ...],
    ) -> Optional[BottlePerceptionResult]:
        scene_state = None
        state_source = ""
        for task_name in task_names:
            canonical_name = self.TASK_NAMES.get(str(task_name or "").casefold())
            if canonical_name == "left1.task":
                scene_state = BottleSceneState.ON_BALANCE
                state_source = "execution:left1.task"
            elif canonical_name == "left2.task":
                scene_state = BottleSceneState.NOT_ON_BALANCE
                state_source = "execution:left2.task"

        if scene_state is None:
            return None

        result = BottlePerceptionResult(
            scene_state=scene_state,
            confidence=1.0,
            provider="execution",
            model="task_state",
        )
        self.latest_bottle_state = result
        self.latest_bottle_state_source = state_source
        return result

    @staticmethod
    def format_observation(
        result: BottlePerceptionResult,
        *,
        state_source: str = "",
    ) -> str:
        if result.error is not None or result.scene_state == BottleSceneState.UNKNOWN:
            return "当前瓶子位置：无法可靠判断。本次不会生成机器人动作计划。"

        state_text = {
            BottleSceneState.ON_BALANCE: "瓶子在天平上",
            BottleSceneState.NOT_ON_BALANCE: "瓶子不在天平上",
        }[result.scene_state]

        if state_source.startswith("execution:"):
            task_name = state_source.split(":", 1)[1]
            return f"当前瓶子位置：{state_text}（根据已成功执行的 {task_name} 更新）。"

        confidence = round(result.confidence * 100)
        return f"当前瓶子位置：{state_text}（识别置信度 {confidence}%）。"

    @classmethod
    def compose_task_plan(
        cls,
        selected_task_name: str,
        parameters: Optional[dict[str, Any]],
        world_state: dict[str, Any],
    ) -> StateDrivenTaskPlan:
        """Apply the four-task bottle policy independently of the LLM planner."""
        canonical_name = cls.TASK_NAMES.get(str(selected_task_name or "").casefold())
        if canonical_name is None:
            raise ValueError("瓶子相关指令只允许调用四个已注册任务。")

        bottle = (world_state or {}).get("bottle") or {}
        raw_state = bottle.get("scene_state") or bottle.get("bottle_location")
        try:
            scene_state = BottleSceneState(str(raw_state))
        except ValueError as exc:
            raise ValueError("无法确认瓶子位置，已停止生成动作。") from exc

        if scene_state == BottleSceneState.UNKNOWN:
            raise ValueError("无法确认瓶子位置，已停止生成动作。")

        selected = PlannedTaskCall(canonical_name, dict(parameters or {}))
        if canonical_name == "left1.task":
            if scene_state == BottleSceneState.ON_BALANCE:
                return StateDrivenTaskPlan(
                    tasks=(),
                    message="当前瓶子位置：瓶子在天平上，无需再次拿取。",
                )
            return StateDrivenTaskPlan(tasks=(selected,))

        if canonical_name == "left2.task":
            if scene_state == BottleSceneState.NOT_ON_BALANCE:
                return StateDrivenTaskPlan(
                    tasks=(),
                    message="当前瓶子位置：瓶子不在天平上，无需执行放回任务。",
                )
            return StateDrivenTaskPlan(tasks=(selected,))

        if scene_state == BottleSceneState.NOT_ON_BALANCE:
            return StateDrivenTaskPlan(
                tasks=(PlannedTaskCall("left1.task"), selected),
            )
        return StateDrivenTaskPlan(tasks=(selected,))
