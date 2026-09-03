"""
Intent router for wake-session interaction.
"""
from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any, Callable, Optional

from ...llm import LLMCapability, LLMMessage, LLMPlanResult, LLMStreamEvent, VOICE_FEEDBACK_PROFILE
from ...skill_system.models import SkillMatchResult
from ..adapters import CameraCaptureError
from .session import VoiceSession
from .types import VoiceEvent, VoiceSessionState

logger = logging.getLogger(__name__)

CancelCallback = Callable[[], Any]


def _format_mg(value: float) -> str:
    return f"{value:g}"


def build_command_execution_summary(
    skill_info: dict[str, Any],
    sequence: list[Any],
    extracted_params: dict[str, Any],
) -> dict[str, Any]:
    """Build a user-facing summary from the resolved action sequence."""
    skill_name = str(skill_info.get("name") or "未知任务")
    display_name = skill_name
    for example in skill_info.get("examples", []):
        text = str(example or "").strip()
        if text and text != skill_name and not text.startswith(("执行任务 ", "运行任务 ")):
            display_name = text
            break

    powder_actions = []
    for item in sequence:
        parameters = item.definition.parameters
        if parameters.get("执行器") != "智能加粉":
            continue
        try:
            target_mg = float(parameters["目标重量mg"])
            tolerance_mg = float(parameters["容差mg"])
        except (KeyError, TypeError, ValueError):
            continue
        powder_actions.append({
            "target_mg": target_mg,
            "tolerance_mg": tolerance_mg,
            "minimum_mg": target_mg - tolerance_mg,
            "maximum_mg": target_mg + tolerance_mg,
            "target_source": "user" if "target_mg" in extracted_params else "default",
            "tolerance_source": (
                "user" if "tolerance_mg" in extracted_params else "default"
            ),
        })

    return {
        "task_name": skill_name,
        "display_name": display_name,
        "step_count": len(sequence),
        "powder_dispense": powder_actions,
    }


def format_command_preview_feedback(summary: dict[str, Any]) -> str:
    lines = [f"已识别任务：{summary.get('display_name') or summary.get('task_name', '未知任务')}"]
    bottle_state = (summary.get("environment_state") or {}).get("bottle") or {}
    scene_state = bottle_state.get("scene_state")
    if scene_state:
        scene_text = {
            "ON_BALANCE": "瓶子在天平上",
            "NOT_ON_BALANCE": "瓶子不在天平上",
            "UNKNOWN": "无法可靠判断瓶子位置",
        }.get(scene_state, str(scene_state))
        lines.append(f"当前瓶子位置：{scene_text}")
    else:
        location = bottle_state.get("bottle_location")
        if location:
            location_text = {
                "ON_BALANCE": "瓶子在天平上",
                "NOT_ON_BALANCE": "瓶子不在天平上",
                "UNKNOWN": "无法确认瓶子位置",
            }.get(location, str(location))
            lines.append(f"当前瓶子位置：{location_text}")
    planned_tasks = summary.get("planned_tasks") or []
    if planned_tasks:
        lines.append(f"计划任务顺序：{' → '.join(planned_tasks)}")
    powder_actions = summary.get("powder_dispense") or []
    for powder in powder_actions:
        target_source = "用户指定" if powder.get("target_source") == "user" else "任务默认值"
        tolerance_source = (
            "用户指定" if powder.get("tolerance_source") == "user" else "任务默认值"
        )
        lines.extend([
            f"目标重量：{_format_mg(powder['target_mg'])} mg（{target_source}）",
            f"加粉容差：±{_format_mg(powder['tolerance_mg'])} mg（{tolerance_source}）",
            (
                f"允许范围：{_format_mg(powder['minimum_mg'])}～"
                f"{_format_mg(powder['maximum_mg'])} mg"
            ),
        ])
    lines.append(f"已生成动作预览，共 {summary.get('step_count', 0)} 步，请确认是否执行。")
    return "\n".join(lines)


class VoiceIntentRouter:
    """Route classified user intent to the corresponding LLM or robot task."""

    def __init__(
        self,
        llm_registry,
        session: VoiceSession,
        skill_engine=None,
        camera_provider=None,
        cancel_callback: Optional[CancelCallback] = None,
        tts_enabled: bool = False,
        auto_execute_command: bool = False,
        history_turns: int = 6,
        main_agent=None,
    ) -> None:
        self.llm_registry = llm_registry
        self.session = session
        self.skill_engine = skill_engine
        self.camera_provider = camera_provider
        self.main_agent = main_agent
        self.cancel_callback = cancel_callback
        self.tts_enabled = bool(tts_enabled)
        self.auto_execute_command = bool(auto_execute_command)
        self.history_turns = max(0, int(history_turns))

    async def route(
        self,
        text: str,
        intent: dict[str, Any],
    ) -> AsyncIterator[VoiceEvent]:
        if not intent.get("is_addressed_to_robot", True):
            yield VoiceEvent(type="ignored", text="这句话不是对机器人说的", intent=intent)
            return

        intent_type = str(intent.get("intent", "chat") or "chat")
        if intent_type == "session_control":
            async for event in self._handle_session_control(intent):
                yield event
            return

        if intent_type == "chat":
            async for event in self._handle_chat(text):
                yield event
            return

        if intent_type == "command":
            async for event in self._handle_command(text, intent):
                yield event
            return

        if intent_type == "vision_question":
            async for event in self._handle_vision(text):
                yield event
            return

        yield VoiceEvent(type="error", text=f"未知意图: {intent_type}", intent=intent)

    async def _handle_chat(self, text: str) -> AsyncIterator[VoiceEvent]:
        self.session.responding()
        history = self.session.recent_history(self.history_turns)
        messages = [
            LLMMessage(role=item["role"], content=str(item["content"]))
            for item in history
            if item.get("role") in ("user", "assistant") and item.get("content")
        ]
        try:
            async for event in self.llm_registry.task_runner.stream_chat(
                user_text=text if not messages else None,
                messages=messages or None,
                voice_response=self._chat_voice_response_enabled(),
            ):
                yield self._from_llm_event(event)
        finally:
            self.session.resume()

    async def _handle_command(
        self,
        text: str,
        intent: Optional[dict[str, Any]] = None,
    ) -> AsyncIterator[VoiceEvent]:
        if self.skill_engine is None:
            async for event in self._stream_feedback("技能系统未初始化，暂时无法执行动作。"):
                yield event
            return

        self.session.responding()
        try:
            skill_summaries = self.skill_engine.list_all_skills()
            plan: LLMPlanResult = await self.llm_registry.skill_planner.plan(
                text,
                skill_summaries,
                world_state=(intent or {}).get("environment_state"),
            )

            if not plan.is_valid():
                feedback = plan.error or "没有匹配到可执行技能，请换一种说法。"
                async for event in self._stream_feedback(
                    feedback,
                    data={"plan": plan.__dict__},
                ):
                    yield event
                return

            skill_info = self.skill_engine.get_skill_info(plan.skill_id)
            if skill_info is None:
                async for event in self._stream_feedback(
                    "LLM选择的任务未注册，已停止生成动作。",
                    data={"plan": plan.__dict__},
                ):
                    yield event
                return

            required_context = [
                str(name).strip()
                for name in skill_info.get("required_context", [])
                if str(name).strip()
            ]
            environment_state: dict[str, Any] = {}
            if required_context:
                if self.main_agent is None:
                    async for event in self._stream_feedback(
                        "主Agent未接入环境感知，已停止生成动作。",
                        data={
                            "plan": plan.__dict__,
                            "required_context": required_context,
                        },
                    ):
                        yield event
                    return

                reuse_execution_state = self.main_agent.can_reuse_context(
                    required_context
                )
                if not reuse_execution_state:
                    yield VoiceEvent(
                        type="perception_started",
                        text="主Agent正在根据任务依赖调用瓶子位置感知子Agent",
                        data={
                            "agent": "bottle_perception",
                            "required_context": required_context,
                            "selected_skill": skill_info["name"],
                        },
                    )
                try:
                    command_context = await self.main_agent.prepare_context(
                        text,
                        required_context,
                    )
                except ValueError as exc:
                    async for event in self._stream_feedback(
                        str(exc),
                        data={
                            "plan": plan.__dict__,
                            "required_context": required_context,
                        },
                    ):
                        yield event
                    return

                bottle_result = command_context.bottle
                if bottle_result is not None:
                    observation_text = self.main_agent.format_observation(
                        bottle_result,
                        state_source=command_context.bottle_state_source,
                    )
                    environment_state = command_context.world_state()
                    yield VoiceEvent(
                        type="perception_result",
                        text=observation_text,
                        data={
                            "agent": (
                                "task_execution_state"
                                if command_context.bottle_state_source.startswith("execution:")
                                else "bottle_perception"
                            ),
                            "state_source": command_context.bottle_state_source,
                            "world_state": environment_state,
                            "required_context": required_context,
                            "selected_skill": skill_info["name"],
                        },
                    )
                    if not command_context.can_plan:
                        yield VoiceEvent(
                            type="done",
                            text=observation_text,
                            data={
                                "suppress_message": True,
                                "world_state": environment_state,
                            },
                        )
                        return

            if environment_state:
                try:
                    state_plan = self.main_agent.compose_task_plan(
                        skill_info["name"],
                        plan.parameters,
                        environment_state,
                    )
                except ValueError as exc:
                    async for event in self._stream_feedback(
                        str(exc),
                        data={"plan": plan.__dict__, "environment_state": environment_state},
                    ):
                        yield event
                    return
                if not state_plan.tasks:
                    async for event in self._stream_feedback(
                        state_plan.message,
                        data={"environment_state": environment_state},
                    ):
                        yield event
                    return
                task_calls = [
                    {
                        "task_name": task.task_name,
                        "parameters": task.parameters,
                        "skill_id": self.skill_engine.get_task_skill_id(task.task_name),
                    }
                    for task in state_plan.tasks
                ]
            else:
                task_calls = [{
                    "task_name": skill_info["name"],
                    "parameters": plan.parameters,
                    "skill_id": plan.skill_id,
                }]

            sequence = []
            planned_task_names = []
            all_warnings = []
            validation = None
            for task_call in task_calls:
                task_skill_id = task_call["skill_id"]
                if not task_skill_id:
                    async for event in self._stream_feedback(
                        f"任务 {task_call['task_name']} 未注册，已停止生成动作。",
                        data={"plan": plan.__dict__},
                    ):
                        yield event
                    return
                task_skill_info = self.skill_engine.get_skill_info(task_skill_id)
                task_match = SkillMatchResult(
                    skill_id=task_skill_id,
                    skill_name=(task_skill_info or {}).get("name") or task_call["task_name"],
                    confidence=plan.confidence,
                    extracted_params=task_call["parameters"],
                    reasoning=plan.reasoning,
                )
                task_sequence, validation = self.skill_engine.parse_and_expand(task_match)
                if not validation.is_valid:
                    async for event in self._stream_feedback(
                        validation.message or "动作参数校验未通过，暂时不能执行。",
                        data={"plan": plan.__dict__, "warnings": validation.warnings},
                    ):
                        yield event
                    return
                sequence.extend(task_sequence)
                all_warnings.extend(validation.warnings)
                planned_task_names.append(task_call["task_name"])

            bottle_state = environment_state.get("bottle") or {}
            scene_state = bottle_state.get("scene_state") or bottle_state.get("bottle_location")
            powder_tasks = {"add_powder_A.task", "add_powder_B.task"}
            if (
                scene_state == "NOT_ON_BALANCE"
                and powder_tasks.intersection(planned_task_names)
                and planned_task_names[0] != "left1.task"
            ):
                async for event in self._stream_feedback(
                    "安全校验未通过：瓶子不在天平上时，加粉前必须先执行 left1.task。",
                    data={"plan": plan.__dict__, "environment_state": environment_state},
                ):
                    yield event
                return

            execution_summary = build_command_execution_summary(
                skill_info or {},
                sequence,
                plan.parameters,
            )
            execution_summary["planned_tasks"] = planned_task_names
            if environment_state:
                execution_summary["environment_state"] = environment_state
            preview_skill_info = dict(skill_info or {})
            preview_skill_info["planned_tasks"] = planned_task_names
            feedback_text = format_command_preview_feedback(execution_summary)
            yield VoiceEvent(
                type="command_preview",
                text=feedback_text,
                data={
                    "plan": plan.__dict__,
                    "skill_info": preview_skill_info,
                    "sequence": [item.to_dict() for item in sequence],
                    "validation": {
                        "is_valid": validation.is_valid,
                        "message": validation.message,
                        "warnings": all_warnings,
                    },
                    "execution_summary": execution_summary,
                    "auto_execute": self.auto_execute_command,
                    "suppress_message": False,
                },
            )
            async for event in self._stream_feedback(
                feedback_text,
                humanize=True,
                data={"suppress_message": True},
            ):
                yield event

            if self.auto_execute_command:
                yield VoiceEvent(type="command_started", text="自动执行暂未接入 GUI 第一阶段")
                async for event in self._stream_feedback("自动执行暂未接入当前界面，请手动确认执行。"):
                    yield event
        finally:
            self.session.resume()

    async def _handle_vision(self, text: str) -> AsyncIterator[VoiceEvent]:
        if self.camera_provider is None:
            async for event in self._stream_feedback("视觉系统未初始化，暂时看不到环境。"):
                yield event
            return

        self.session.responding()
        try:
            try:
                images = list(self.camera_provider.capture_llm_parts())
            except CameraCaptureError as exc:
                logger.warning("语音视觉取帧失败: %s", exc.technical_detail or exc.user_message)
                async for event in self._stream_feedback(
                    exc.user_message,
                    data={"technical_detail": exc.technical_detail},
                    humanize_detail=exc.technical_detail,
                ):
                    yield event
                return
            except Exception as exc:
                logger.warning("语音视觉取帧失败: %s", exc)
                async for event in self._stream_feedback(
                    "我现在还没看到摄像头画面，暂时没法回答这个问题。",
                    data={"technical_detail": str(exc)},
                    humanize_detail=str(exc),
                ):
                    yield event
                return

            if not images:
                async for event in self._stream_feedback("没有获取到摄像头画面，暂时无法回答视觉问题。"):
                    yield event
                return

            yield VoiceEvent(
                type="vision_started",
                text=f"已采集 {len(images)} 路视觉输入",
            )
            async for event in self.llm_registry.vision_fusion.stream_observe(
                images=images,
                question=text,
                voice_response=self._vision_voice_response_enabled(),
            ):
                yield self._from_llm_event(event)
        finally:
            self.session.resume()

    async def _handle_session_control(self, intent: dict[str, Any]) -> AsyncIterator[VoiceEvent]:
        action = str(intent.get("session_action", "none") or "none")
        self.session.responding()
        if action == "end_session" or intent.get("should_end_session"):
            async for event in self._stream_feedback("好的，会话已结束。", intent=intent):
                yield event
            self.session.sleep()
            yield VoiceEvent(
                type="session_ended",
                text="会话已结束",
                intent=intent,
                data={"preserve_audio": True},
            )
            return

        if action == "cancel_task":
            await self._cancel_current_task()
            self.session.resume()
            async for event in self._stream_feedback("已取消当前任务。", intent=intent):
                yield event
            return

        if action == "pause":
            async for event in self._stream_feedback("好的，我先暂停回应。", intent=intent):
                yield event
            self.session.pause()
            yield VoiceEvent(type="session_paused", text="会话已暂停", intent=intent)
            return

        async for event in self._stream_feedback("已收到会话控制指令。", intent=intent):
            yield event

    async def _cancel_current_task(self) -> None:
        if self.cancel_callback is None:
            return
        result = self.cancel_callback()
        if hasattr(result, "__await__"):
            await result

    def _chat_voice_response_enabled(self) -> bool:
        return self._repeat_voice_response_enabled("chat")

    def _vision_voice_response_enabled(self) -> bool:
        return self._voice_response_enabled("get_vision_client", "vision")

    def _feedback_voice_response_enabled(self) -> bool:
        return self._repeat_voice_response_enabled("feedback")

    def _repeat_voice_response_enabled(self, task_name: str) -> bool:
        """Enable TaskRunner speech when its RepeatTask backend supports TTS."""
        if not self.tts_enabled:
            logger.info("%s voice stream disabled: VOICE_TTS_ENABLED=false", task_name)
            return False

        if not self._registry_client_supports_tts("get_repeat_client"):
            logger.info("%s voice stream disabled: repeat provider does not support TTS", task_name)
            return False

        return True

    def _voice_response_enabled(self, getter_name: str, task_name: str) -> bool:
        if not self.tts_enabled:
            logger.info("%s voice stream disabled: VOICE_TTS_ENABLED=false", task_name)
            return False

        if not self._registry_client_supports_tts(getter_name):
            logger.info("%s voice stream disabled: current LLM provider does not support TTS", task_name)
            return False

        return True

    def _registry_client_supports_tts(self, getter_name: str) -> bool:
        getter = getattr(self.llm_registry, getter_name, None)
        if getter is None:
            return False
        try:
            return LLMCapability.TTS in getter().capabilities()
        except Exception:
            logger.debug("无法判断 LLM client 是否支持 TTS: %s", getter_name, exc_info=True)
            return False

    async def _stream_feedback(
        self,
        text: str,
        intent: Optional[dict[str, Any]] = None,
        data: Optional[dict[str, Any]] = None,
        humanize_detail: Optional[str] = None,
        humanize: bool = False,
    ) -> AsyncIterator[VoiceEvent]:
        feedback_text = (text or "").strip()
        if not feedback_text:
            return

        if humanize or humanize_detail:
            emitted = False
            try:
                user_text = f"建议回复：{feedback_text}"
                if humanize_detail:
                    user_text = f"{user_text}\n内部详情：{humanize_detail}"
                async for llm_event in self.llm_registry.task_runner.stream_chat(
                    user_text=user_text,
                    profile=VOICE_FEEDBACK_PROFILE,
                    voice_response=self._feedback_voice_response_enabled(),
                ):
                    event = self._from_llm_event(llm_event)
                    event.intent = intent
                    if data:
                        event.data.update(data)

                    if event.type == "error":
                        logger.warning("拟人化反馈生成失败: %s", event.text)
                        break

                    if event.type in ("text_delta", "audio_delta", "done"):
                        emitted = True
                    yield event
            except Exception as exc:
                logger.warning("拟人化反馈生成失败: %s", exc)

            if emitted:
                return

        if not self._feedback_voice_response_enabled():
            yield VoiceEvent(
                type="done",
                text=feedback_text,
                intent=intent,
                data=data or {},
            )
            return

        emitted = False
        try:
            async for llm_event in self.llm_registry.repeat_task.stream_repeat(
                feedback_text,
                voice_response=True,
            ):
                event = self._from_llm_event(llm_event)
                event.intent = intent
                if data:
                    event.data.update(data)

                if event.type == "error":
                    logger.warning("语音反馈生成失败: %s", event.text)
                    break

                if event.type in ("text_delta", "audio_delta", "done"):
                    emitted = True
                yield event
        except Exception as exc:
            logger.warning("语音反馈生成失败: %s", exc)

        if not emitted:
            yield VoiceEvent(
                type="done",
                text=feedback_text,
                intent=intent,
                data=data or {},
            )

    @staticmethod
    def _from_llm_event(event: LLMStreamEvent) -> VoiceEvent:
        if event.type == "text_delta":
            return VoiceEvent(type="text_delta", text_delta=event.text_delta, data={"raw": event.raw})
        if event.type == "audio_delta":
            return VoiceEvent(type="audio_delta", audio_data=event.audio_data, data={"raw": event.raw})
        if event.type == "done":
            return VoiceEvent(
                type="done",
                text=event.text,
                audio_data=event.audio_data,
                data={"metrics": event.metrics, "raw": event.raw},
            )
        if event.type == "error":
            return VoiceEvent(type="error", text=event.error or "LLM 调用失败", data={"raw": event.raw})
        return VoiceEvent(type="done", text=event.text, data={"raw": event.raw, "event_type": event.type})
