"""
机器人技能规划器。

该模块只负责 prompt 构造和规划结果解析；具体模型调用由注入的 LLM
client 完成。
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Optional

from ..base import BaseLLMClient, LLMPlanResult
from ..errors import LLMError
from ..sync_utils import run_coro_sync
from ..types import LLMCapability, LLMMessage
from .profiles import TaskProfile

logger = logging.getLogger(__name__)
ClientResolver = Callable[[TaskProfile, Optional[str]], BaseLLMClient]


ROBOT_PLANNER_PROFILE = TaskProfile(
    name="robot_skill_planner",
    temperature=0.3,
    max_tokens=800,
    response_format="json",
    default_provider="dashscope",
    required_capabilities=(LLMCapability.CHAT, LLMCapability.PLANNING),
    response_mode="text",
    enable_thinking=False,
    system_prompt_template="""你是一个机器人动作规划助手。

项目中有以下技能可用（每个技能由多个原子动作步骤组成）：

$skill_desc

请分析用户的自然语言输入，返回JSON格式的技能调用参数。

返回格式要求（必须严格遵循JSON格式）：
{
  "skill_id": "匹配的技能ID，如果无法匹配任何技能则返回null",
  "skill_name": "技能名称，无法匹配则为空字符串",
  "parameters": {从用户输入中提取的参数值，如果没有参数则为空对象},
  "reasoning": "你的分析思路（1-2句话）",
  "confidence": 置信度0.0~1.0，低于0.5视为无法匹配
}

重要规则：
- 只返回上述JSON格式，不要包含任何其他文字
- 如果无法匹配任何技能，设置skill_id为null并说明原因
- 用户明确指定的名称与某个技能名称完全一致时，优先选择该技能，尤其是“执行动作 <动作名>”和“执行任务 <任务名>”这类指令
- 用户使用自然语言描述任务目标时，应重点比较技能的描述、示例和标签，选择用途最吻合的已保存任务
- 若多个任务用途相近且无法可靠区分，不要猜测；返回无法匹配并在reasoning中说明歧义
- 动作库原子动作使用预设参数，不要自行生成或改写点位；parameters返回空对象
- 已保存复合任务必须保留预设的完整步骤和顺序，不要拆分或重排
- 已保存任务没有声明参数时，parameters返回空对象；声明了参数时，只提取用户明确说出的参数，不要用默认值补全用户没有说出的参数
- parameters中的参数名必须与技能定义中的参数名一致，不要生成技能未声明的参数
- 当前环境状态来自天平瓶子感知子Agent：ON_BALANCE表示天平秤盘上有瓶子，NOT_ON_BALANCE表示天平秤盘上没有瓶子，UNKNOWN表示无法可靠判断
- ON_BALANCE时直接规划加粉，不要规划“把瓶子放到天平”；NOT_ON_BALANCE时加粉前必须先规划“把瓶子放到天平”；UNKNOWN时不得自行猜测或规划机器人动作
- 重量参数统一返回以mg为单位的数字：1g换算为1000mg，1μg或1ug换算为0.001mg
- “目标/重量/加多少”对应target_mg；只有用户明确说“容差/误差/允许偏差”时才返回tolerance_mg
- 例如“加A粉5mg”只返回target_mg=5；“加A粉5mg，容差1mg”返回target_mg=5和tolerance_mg=1""",
)


class SkillPlanner:
    """使用任意支持 chat 的 LLM 客户端完成机器人技能规划。"""

    DEFAULT_MAX_ATTEMPTS = 2

    def __init__(
        self,
        llm: Optional[BaseLLMClient] = None,
        profile: TaskProfile = ROBOT_PLANNER_PROFILE,
        client_resolver: Optional[ClientResolver] = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> None:
        self._llm = llm
        self._profile = profile
        self._client_resolver = client_resolver
        self._max_attempts = max(1, int(max_attempts))

    async def plan(
        self,
        user_text: str,
        skill_summaries: List[Dict[str, Any]],
        system_prompt: str | None = None,
        profile: TaskProfile | None = None,
        provider: str | None = None,
        world_state: Optional[Dict[str, Any]] = None,
        **chat_options: Any,
    ) -> LLMPlanResult:
        """异步规划入口。"""
        active_profile = profile or self._profile
        llm = self._resolve_llm(active_profile, provider)
        if not llm.is_available():
            return LLMPlanResult(
                skill_id=None,
                skill_name="",
                parameters={},
                reasoning="",
                confidence=0.0,
                error=f"{llm.get_provider_name()} LLM 不可用，请检查配置",
            )

        rendered_system_prompt = system_prompt or active_profile.render_system_prompt(
            skill_desc=self._build_skill_desc(skill_summaries)
        )

        messages = [
            LLMMessage(role="system", content=rendered_system_prompt),
            LLMMessage(
                role="user",
                content=self._build_user_prompt(user_text, world_state=world_state),
            ),
        ]

        request_options = active_profile.chat_options(**chat_options)
        last_parse_result: Optional[LLMPlanResult] = None
        last_call_error: Optional[LLMError] = None

        for attempt in range(1, self._max_attempts + 1):
            attempt_messages = list(messages)
            attempt_options = dict(request_options)
            if attempt > 1:
                attempt_messages.append(LLMMessage(
                    role="user",
                    content=(
                        "上一次响应为空或不是有效JSON。请重新完成同一个规划，"
                        "只返回一个JSON对象，不要输出解释、代码围栏或其他文字。"
                    ),
                ))
                attempt_options["temperature"] = 0.0

            try:
                result = await llm.chat(attempt_messages, **attempt_options)
            except LLMError as exc:
                last_call_error = exc
                logger.warning(
                    "LLM规划调用失败，attempt=%d/%d provider=%s model=%s error=%s",
                    attempt,
                    self._max_attempts,
                    llm.get_provider_name(),
                    llm.get_model_name(),
                    exc,
                )
                continue
            except Exception as exc:
                logger.error("LLM规划发生未知错误: %s", exc, exc_info=True)
                return LLMPlanResult(
                    skill_id=None,
                    skill_name="",
                    parameters={},
                    reasoning="",
                    confidence=0.0,
                    error=f"LLM调用失败: {str(exc)}",
                )

            parsed = self._parse_response(result.text)
            if not self._is_retryable_parse_error(parsed):
                return parsed

            last_parse_result = parsed
            logger.warning(
                "LLM规划响应格式无效，attempt=%d/%d provider=%s model=%s "
                "chars=%d finish_reason=%s error=%s",
                attempt,
                self._max_attempts,
                result.provider or llm.get_provider_name(),
                result.model or llm.get_model_name(),
                len(result.text or ""),
                self._response_finish_reason(result.raw),
                parsed.error,
            )

        if last_parse_result is not None:
            return LLMPlanResult(
                skill_id=None,
                skill_name="",
                parameters={},
                reasoning="",
                confidence=0.0,
                error=(
                    f"技能规划模型连续{self._max_attempts}次返回空内容或非JSON，"
                    "请稍后重试。"
                ),
            )

        return LLMPlanResult(
            skill_id=None,
            skill_name="",
            parameters={},
            reasoning="",
            confidence=0.0,
            error=(
                f"LLM调用连续失败{self._max_attempts}次: "
                f"{str(last_call_error) if last_call_error else '未知错误'}"
            ),
        )

    def plan_sync(
        self,
        user_text: str,
        skill_summaries: List[Dict[str, Any]],
        system_prompt: str | None = None,
        profile: TaskProfile | None = None,
        provider: str | None = None,
        world_state: Optional[Dict[str, Any]] = None,
        **chat_options: Any,
    ) -> LLMPlanResult:
        """同步规划入口，用于兼容 GUI 后台线程和旧调用点。"""
        return run_coro_sync(
            self.plan(
                user_text,
                skill_summaries,
                system_prompt=system_prompt,
                profile=profile,
                provider=provider,
                world_state=world_state,
                **chat_options,
            )
        )

    def _resolve_llm(
        self,
        profile: TaskProfile,
        provider: Optional[str],
    ) -> BaseLLMClient:
        if self._client_resolver is not None:
            return self._client_resolver(profile, provider)
        if self._llm is None:
            raise ValueError("SkillPlanner 未配置 LLM client")
        return self._llm

    def _build_skill_desc(self, skill_summaries: List[Dict[str, Any]]) -> str:
        if not skill_summaries:
            return "（暂无可用技能）"

        lines = []
        for skill in skill_summaries:
            param_str = "\n    ".join(skill.get("parameters", [])) or "无"
            example_str = " / ".join(skill.get("examples", [])[:2])

            lines.append(f"""技能ID: {skill['id']}
    名称: {skill['name']}
    分类: {skill['category']}
    描述: {skill['description']}
    参数: {param_str}
    示例: {example_str}""")

        return "\n\n".join(lines)

    def _build_user_prompt(
        self,
        user_text: str,
        world_state: Optional[Dict[str, Any]] = None,
    ) -> str:
        state_text = json.dumps(world_state or {}, ensure_ascii=False)
        return f"""当前环境状态：{state_text}

用户输入："{user_text}"

请分析用户意图并返回技能调用参数（仅返回JSON）："""

    def _parse_response(self, text: str) -> LLMPlanResult:
        cleaned = self._strip_json_text(text)
        if not cleaned:
            return LLMPlanResult(
                skill_id=None,
                skill_name="",
                parameters={},
                reasoning="",
                confidence=0.0,
                error="技能规划模型返回了空内容",
            )

        try:
            data = self._decode_json_object(cleaned)

            skill_id = data.get("skill_id")
            if skill_id is not None:
                skill_id = str(skill_id)

            parameters = data.get("parameters", {})
            if not isinstance(parameters, dict):
                raise ValueError("parameters必须是JSON对象")

            return LLMPlanResult(
                skill_id=skill_id,
                skill_name=data.get("skill_name", ""),
                parameters=parameters,
                reasoning=data.get("reasoning", ""),
                confidence=float(data.get("confidence", 0.0)),
                error=data.get("error"),
                fallback_suggestion=data.get("fallback_suggestion"),
            )

        except json.JSONDecodeError as exc:
            logger.error(
                "JSON解析失败: %s, response_chars=%d",
                exc,
                len(cleaned),
            )
            return LLMPlanResult(
                skill_id=None,
                skill_name="",
                parameters={},
                reasoning="",
                confidence=0.0,
                error=f"无法解析LLM返回结果: {str(exc)}",
            )
        except Exception as exc:
            logger.error("解析LLM响应时发生错误: %s", exc)
            return LLMPlanResult(
                skill_id=None,
                skill_name="",
                parameters={},
                reasoning="",
                confidence=0.0,
                error=f"解析错误: {str(exc)}",
            )

    @staticmethod
    def _decode_json_object(text: str) -> Dict[str, Any]:
        try:
            data = json.loads(text)
            if not isinstance(data, dict):
                raise ValueError("LLM返回的JSON必须是对象")
            return data
        except json.JSONDecodeError as original_error:
            decoder = json.JSONDecoder()
            for index, char in enumerate(text):
                if char != "{":
                    continue
                try:
                    candidate, _ = decoder.raw_decode(text[index:])
                except json.JSONDecodeError:
                    continue
                if isinstance(candidate, dict) and "skill_id" in candidate:
                    return candidate
            raise original_error

    @staticmethod
    def _is_retryable_parse_error(result: LLMPlanResult) -> bool:
        error = str(result.error or "")
        return error.startswith((
            "技能规划模型返回了空内容",
            "无法解析LLM返回结果",
            "解析错误",
        ))

    @staticmethod
    def _response_finish_reason(raw: Any) -> str:
        if not isinstance(raw, dict):
            return "unknown"
        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices:
            return "unknown"
        choice = choices[0]
        if not isinstance(choice, dict):
            return "unknown"
        return str(choice.get("finish_reason") or "unknown")

    @staticmethod
    def _strip_json_text(text: str) -> str:
        text = (text or "").strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 2:
                text = "\n".join(lines[1:-1]).strip()
        return text
