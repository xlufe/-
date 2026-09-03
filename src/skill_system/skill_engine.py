"""
Skill 解析引擎
核心业务逻辑：将 LLM 解析结果展开为可执行的 SequenceItem 列表
"""
from copy import deepcopy
from hashlib import sha256
import logging
import math
from typing import List, Dict, Any, Optional, Tuple
from uuid import uuid4

from ..core.models import SequenceItem, SequenceItemStatus, ActionDefinition, ActionType
from ..core.storage import StorageManager
from .models import (
    Skill,
    SkillCategory,
    SkillMatchResult,
    SkillParameter,
    SkillStep,
    ValidationResult,
)
from .skill_registry import SkillRegistry

logger = logging.getLogger(__name__)


class SkillEngine:
    """
    技能解析引擎
    负责：
    1. 加载技能库
    2. 将 LLM 解析结果展开为动作序列
    3. 验证动作序列的合法性
    """

    ACTION_LIBRARY_SKILL_PREFIX = "action_library__"
    TASK_LIBRARY_SKILL_PREFIX = "task_library__"
    AI_TASK_ALLOWLIST = frozenset({
        "left1.task",
        "left2.task",
        "add_powder_A.task",
        "add_powder_B.task",
    })

    def __init__(self, registry: Optional[SkillRegistry] = None):
        """
        初始化技能引擎

        Args:
            registry: 可选，技能注册表实例。默认为单例
        """
        self._registry = registry or SkillRegistry()
        self._library_actions: Dict[str, ActionDefinition] = {}
        self._library_skill_ids: set[str] = set()
        self._library_tasks: Dict[
            str,
            Tuple[str, List[SequenceItem], List[SkillParameter]],
        ] = {}
        self._task_skill_ids: set[str] = set()
        self._action_type_map = {
            "MOVE": ActionType.MOVE,
            "MOVE_TO_POINT": ActionType.MOVE,
            "BASE_MOVE": ActionType.BASE_MOVE,
            "MANIPULATE": ActionType.MANIPULATE,
            "ARM_ACTION": ActionType.MANIPULATE,
            "INSPECT": ActionType.INSPECT,
            "INSPECT_AND_OUTPUT": ActionType.INSPECT,
            "WAIT": ActionType.WAIT,
            "CHANGE_GUN": ActionType.CHANGE_GUN,
            "VISION_CAPTURE": ActionType.VISION_CAPTURE,
            "VISION_RELOCALIZE": ActionType.VISION_RELOCALIZE,
            "TRAJECTORY": ActionType.TRAJECTORY,
        }
        logger.info("SkillEngine 初始化完成")

    def load_skills(self, json_path: Optional[str] = None) -> int:
        """
        从 JSON 文件加载技能库

        Args:
            json_path: JSON 文件路径，默认为 config 中的路径

        Returns:
            加载的技能数量
        """
        if json_path is None:
            from ..core.config_loader import Config
            json_path = str(Config.get_skill_library_path())

        count = self._registry.load_from_json(json_path)
        if count == 0:
            # 尝试加载默认技能
            from .default_skills import get_default_skills
            default_skills = get_default_skills()
            for skill in default_skills:
                self._registry.register(skill)
            count = len(default_skills)
            logger.info(f"使用默认技能库，共 {count} 个技能")

        action_count = self.refresh_action_library()
        task_count = self.refresh_task_library()
        return count + action_count + task_count

    def refresh_action_library(self) -> int:
        """将动作库中的原子动作同步为可供 LLM 选择的技能。"""
        try:
            actions = StorageManager.load_actions()
        except Exception as exc:
            logger.warning("加载动作库到技能系统失败: %s", exc, exc_info=True)
            return 0

        for skill_id in self._library_skill_ids:
            self._registry.unregister(skill_id)
        self._library_actions.clear()
        self._library_skill_ids.clear()

        duplicate_counts: Dict[str, int] = {}
        for action in actions:
            identity = f"{action.id}\0{action.name}"
            duplicate_counts[identity] = duplicate_counts.get(identity, 0) + 1
            occurrence = duplicate_counts[identity]
            skill_id = self._make_action_skill_id(action, occurrence)
            skill = self._action_to_skill(action, skill_id)

            self._registry.register(skill)
            self._library_actions[skill_id] = deepcopy(action)
            self._library_skill_ids.add(skill_id)

        logger.info("已将动作库中的 %d 个动作同步为 AI 技能", len(actions))
        return len(actions)

    def refresh_task_library(self) -> int:
        """将已保存的 .task 序列同步为可供 LLM 选择的复合技能。"""
        try:
            listed_task_names = sorted(StorageManager.list_tasks())
        except Exception as exc:
            logger.warning("枚举已保存任务失败: %s", exc, exc_info=True)
            return 0

        allowed_names = {name.casefold() for name in self.AI_TASK_ALLOWLIST}
        present_names = {str(name).casefold() for name in listed_task_names}
        task_names = [
            str(name)
            for name in listed_task_names
            if str(name).casefold() in allowed_names
        ]
        ignored_names = [
            str(name)
            for name in listed_task_names
            if str(name).casefold() not in allowed_names
        ]
        missing_names = [
            name
            for name in sorted(self.AI_TASK_ALLOWLIST)
            if name.casefold() not in present_names
        ]
        if ignored_names:
            logger.info("AI任务白名单已忽略: %s", ", ".join(ignored_names))
        if missing_names:
            logger.warning("AI任务白名单文件缺失: %s", ", ".join(missing_names))

        loaded_tasks: List[
            Tuple[
                str,
                List[SequenceItem],
                str,
                List[str],
                List[SkillParameter],
                List[str],
            ]
        ] = []
        for task_name in task_names:
            try:
                sequence = StorageManager.load_sequence(task_name)
                metadata = StorageManager.load_task_metadata(task_name)
            except Exception as exc:
                logger.warning("加载任务 %s 失败，已跳过: %s", task_name, exc)
                continue
            if not sequence:
                logger.warning("任务 %s 为空，未注册为 AI 技能", task_name)
                continue
            loaded_tasks.append((
                task_name,
                sequence,
                metadata["description"],
                metadata["aliases"],
                self._parse_runtime_parameters(
                    task_name,
                    metadata.get("runtime_parameters", []),
                ),
                metadata.get("required_context", []),
            ))

        for skill_id in self._task_skill_ids:
            self._registry.unregister(skill_id)
        self._library_tasks.clear()
        self._task_skill_ids.clear()

        for (
            task_name,
            sequence,
            description,
            aliases,
            runtime_parameters,
            required_context,
        ) in loaded_tasks:
            skill_id = self._make_task_skill_id(task_name)
            skill = self._task_to_skill(
                task_name,
                sequence,
                skill_id,
                description=description,
                aliases=aliases,
                runtime_parameters=runtime_parameters,
                required_context=required_context,
            )
            self._registry.register(skill)
            self._library_tasks[skill_id] = (
                task_name,
                deepcopy(sequence),
                deepcopy(runtime_parameters),
            )
            self._task_skill_ids.add(skill_id)

        logger.info("已将 %d 个保存任务同步为 AI 复合技能", len(loaded_tasks))
        return len(loaded_tasks)

    @classmethod
    def _make_action_skill_id(
        cls,
        action: ActionDefinition,
        occurrence: int = 1,
    ) -> str:
        identity = f"{action.id}\0{action.name}\0{occurrence}".encode("utf-8")
        digest = sha256(identity).hexdigest()[:16]
        return f"{cls.ACTION_LIBRARY_SKILL_PREFIX}{digest}"

    @classmethod
    def _make_task_skill_id(cls, task_name: str) -> str:
        digest = sha256(task_name.encode("utf-8")).hexdigest()[:16]
        return f"{cls.TASK_LIBRARY_SKILL_PREFIX}{digest}"

    def _action_to_skill(self, action: ActionDefinition, skill_id: str) -> Skill:
        detail_keys = ("目标", "臂", "模式", "执行器", "编号", "操作")
        details = [
            f"{key}={action.parameters[key]}"
            for key in detail_keys
            if key in action.parameters
        ]
        detail_text = f" 预设信息：{', '.join(details)}。" if details else ""

        return Skill(
            id=skill_id,
            name=action.name,
            category=self._category_for_action(action.type),
            description=(
                f"动作库中的原子动作“{action.name}”，执行时直接使用动作库预设参数。"
                f" 动作类型：{action.type.value}。{detail_text}"
            ).strip(),
            icon="⚙️",
            steps=[
                SkillStep(
                    step_id="action_library_step",
                    action_name=action.name,
                    action_type=action.type.value,
                    parameters=deepcopy(action.parameters),
                    description=f"执行动作库动作 {action.name}",
                )
            ],
            examples=[
                f"执行动作 {action.name}",
                f"运行 {action.name}",
                action.name,
            ],
            tags=["动作库", "原子动作", action.name, action.type.value],
        )

    def _task_to_skill(
        self,
        task_name: str,
        sequence: List[SequenceItem],
        skill_id: str,
        description: str = "",
        aliases: Optional[List[str]] = None,
        runtime_parameters: Optional[List[SkillParameter]] = None,
        required_context: Optional[List[str]] = None,
    ) -> Skill:
        action_names = [item.definition.name for item in sequence]
        action_preview = "、".join(action_names[:8])
        if len(action_names) > 8:
            action_preview += "等"
        task_stem = task_name[:-5] if task_name.lower().endswith(".task") else task_name

        aliases = aliases or []
        generated_description = (
            f"已保存的复合任务“{task_name}”，共 {len(sequence)} 步。"
            f"按保存顺序执行：{action_preview}。"
        )
        semantic_description = description.strip()
        skill_description = (
            f"任务用途：{semantic_description}。{generated_description}"
            if semantic_description
            else generated_description
        )
        if aliases:
            skill_description += f" 常用说法：{'、'.join(aliases)}。"

        return Skill(
            id=skill_id,
            name=task_name,
            category=SkillCategory.COMPOUND,
            description=skill_description,
            icon="📋",
            parameters=deepcopy(runtime_parameters or []),
            required_context=list(required_context or []),
            steps=[
                SkillStep(
                    step_id=f"task_step_{index + 1}",
                    action_name=item.definition.name,
                    action_type=item.definition.type.value,
                    parameters=deepcopy(item.definition.parameters),
                    description=f"第 {index + 1} 步：{item.definition.name}",
                )
                for index, item in enumerate(sequence)
            ],
            examples=[
                f"执行任务 {task_name}",
                *aliases,
                f"运行任务 {task_stem}",
                task_name,
            ],
            tags=["已保存任务", "复合任务", task_name, task_stem, *aliases],
        )

    @staticmethod
    def _parse_runtime_parameters(
        task_name: str,
        definitions: Any,
    ) -> List[SkillParameter]:
        parameters: List[SkillParameter] = []
        seen_names: set[str] = set()
        for definition in definitions if isinstance(definitions, list) else []:
            try:
                parameter = SkillParameter.from_dict(definition)
                if not parameter.name or parameter.name in seen_names:
                    raise ValueError("参数名为空或重复")
                if parameter.type not in {"str", "int", "float", "bool"}:
                    raise ValueError(f"不支持的参数类型 {parameter.type}")
                if not parameter.target_executor or not parameter.target_field:
                    raise ValueError("缺少 target_executor 或 target_field")
                if parameter.minimum is not None:
                    parameter.minimum = float(parameter.minimum)
                if parameter.maximum is not None:
                    parameter.maximum = float(parameter.maximum)
                if (
                    parameter.minimum is not None
                    and parameter.maximum is not None
                    and parameter.minimum > parameter.maximum
                ):
                    raise ValueError("minimum 不能大于 maximum")
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("任务 %s 的运行参数定义无效，已忽略: %s", task_name, exc)
                continue
            seen_names.add(parameter.name)
            parameters.append(parameter)
        return parameters

    @staticmethod
    def _category_for_action(action_type: ActionType) -> SkillCategory:
        if action_type in (ActionType.MOVE, ActionType.BASE_MOVE):
            return SkillCategory.MOVE
        if action_type in (
            ActionType.INSPECT,
            ActionType.VISION_CAPTURE,
            ActionType.VISION_RELOCALIZE,
        ):
            return SkillCategory.INSPECT
        if action_type in (ActionType.MANIPULATE, ActionType.CHANGE_GUN):
            return SkillCategory.TOOL
        return SkillCategory.COMPOUND

    def parse_and_expand(
        self,
        llm_result: SkillMatchResult
    ) -> Tuple[List[SequenceItem], ValidationResult]:
        """
        核心方法：将 LLM 解析结果展开为可执行的 SequenceItem 列表

        Args:
            llm_result: LLM 解析结果

        Returns:
            (动作序列, 验证结果) 元组
        """
        if not llm_result.is_valid():
            validation = ValidationResult(
                is_valid=False,
                message=f"无效的技能匹配: {llm_result.error or '置信度过低'}",
                warnings=[]
            )
            return [], validation

        # 获取技能定义
        skill = self._registry.get_skill(llm_result.skill_id)
        if skill is None:
            validation = ValidationResult(
                is_valid=False,
                message=f"技能 {llm_result.skill_id} 不存在",
                warnings=[]
            )
            return [], validation

        # 动作库技能必须保留原始动作 ID、类型和全部预设参数。
        library_action = self._library_actions.get(skill.id)
        if library_action is not None:
            items = [SequenceItem.from_definition(deepcopy(library_action))]
        elif skill.id in self._library_tasks:
            task_name, saved_items, runtime_parameters = self._library_tasks[skill.id]
            items = []
            for saved_item in saved_items:
                item = deepcopy(saved_item)
                item.uuid = str(uuid4())
                item.status = SequenceItemStatus.PENDING
                item.source_task_name = task_name
                items.append(item)
            runtime_validation = self._apply_task_runtime_parameters(
                items,
                runtime_parameters,
                llm_result.extracted_params,
            )
            if not runtime_validation.is_valid:
                return [], runtime_validation
        else:
            # 展开普通复合技能步骤为 SequenceItem
            items = self._expand_skill(skill, llm_result.extracted_params)

        # 验证动作序列
        validation = self._validate_sequence(items, skill)

        return items, validation

    def _apply_task_runtime_parameters(
        self,
        items: List[SequenceItem],
        definitions: List[SkillParameter],
        extracted_params: Dict[str, Any],
    ) -> ValidationResult:
        if not isinstance(extracted_params, dict):
            return ValidationResult(False, "任务运行参数必须是对象", [])

        definition_map = {parameter.name: parameter for parameter in definitions}
        unknown = sorted(set(extracted_params) - set(definition_map))
        if unknown:
            return ValidationResult(
                False,
                f"任务不允许修改参数: {', '.join(unknown)}",
                [],
            )

        for parameter in definitions:
            if parameter.required and parameter.default is None:
                if parameter.name not in extracted_params:
                    return ValidationResult(
                        False,
                        f"缺少必填参数: {parameter.param_label}",
                        [],
                    )
            if parameter.name not in extracted_params:
                continue
            raw_value = extracted_params[parameter.name]
            if raw_value is None and not parameter.required:
                continue
            try:
                value = self._coerce_runtime_parameter(parameter, raw_value)
            except (TypeError, ValueError) as exc:
                return ValidationResult(
                    False,
                    f"参数“{parameter.param_label}”无效: {exc}",
                    [],
                )

            matched_items = [
                item
                for item in items
                if item.definition.parameters.get("执行器") == parameter.target_executor
                and parameter.target_field in item.definition.parameters
            ]
            if not matched_items:
                return ValidationResult(
                    False,
                    f"任务中找不到参数“{parameter.param_label}”对应的动作字段",
                    [],
                )
            for item in matched_items:
                item.definition.parameters[parameter.target_field] = value

        for item in items:
            action_params = item.definition.parameters
            if action_params.get("执行器") != "智能加粉":
                continue
            try:
                target_mg = float(action_params["目标重量mg"])
                tolerance_mg = float(action_params["容差mg"])
            except (KeyError, TypeError, ValueError):
                return ValidationResult(False, "智能加粉动作缺少有效的重量或容差", [])
            if not math.isfinite(target_mg) or target_mg <= 0:
                return ValidationResult(False, "智能加粉目标重量必须大于0", [])
            if not math.isfinite(tolerance_mg) or tolerance_mg <= 0:
                return ValidationResult(False, "智能加粉容差必须大于0", [])
            if tolerance_mg >= target_mg:
                return ValidationResult(False, "智能加粉容差必须小于目标重量", [])
            item.definition.name = f"智能加粉-{target_mg:g}mg"

        return ValidationResult(True, "任务运行参数校验通过", [])

    @staticmethod
    def _coerce_runtime_parameter(parameter: SkillParameter, raw_value: Any) -> Any:
        if parameter.type == "str":
            value: Any = str(raw_value).strip()
            if not value:
                raise ValueError("不能为空")
        elif parameter.type == "bool":
            if not isinstance(raw_value, bool):
                raise ValueError("必须是布尔值")
            value = raw_value
        elif parameter.type in {"int", "float"}:
            if isinstance(raw_value, bool):
                raise ValueError("必须是数字")
            number = float(raw_value)
            if not math.isfinite(number):
                raise ValueError("必须是有限数字")
            if parameter.type == "int":
                if not number.is_integer():
                    raise ValueError("必须是整数")
                value = int(number)
            else:
                value = number
        else:
            raise ValueError(f"不支持的类型 {parameter.type}")

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if parameter.minimum is not None and value < parameter.minimum:
                raise ValueError(f"不能小于 {parameter.minimum:g}{parameter.unit}")
            if parameter.maximum is not None and value > parameter.maximum:
                raise ValueError(f"不能大于 {parameter.maximum:g}{parameter.unit}")
        return value

    def _expand_skill(
        self,
        skill: Skill,
        params: Dict[str, Any]
    ) -> List[SequenceItem]:
        """
        将技能展开为 SequenceItem 列表

        Args:
            skill: 技能定义
            params: 从用户输入中提取的参数

        Returns:
            SequenceItem 列表
        """
        items = []

        for step in skill.steps:
            # 将 action_type 字符串映射到 ActionType 枚举
            action_type_str = step.action_type.upper()
            action_type = self._action_type_map.get(
                action_type_str,
                ActionType.MOVE  # 默认值
            )

            # 合并参数：技能定义的参数 + 用户提供的参数
            merged_params = {**step.parameters}

            # 处理参数替换
            for param_name, param_value in params.items():
                # 如果用户提供了参数值，使用用户提供的值
                # 这里可以添加参数映射逻辑
                if param_name == "volume" and "容量" in merged_params:
                    merged_params["容量"] = param_value

            # 创建 ActionDefinition
            action_def = ActionDefinition(
                id="",
                name=step.action_name,
                type=action_type,
                parameters=merged_params
            )

            # 创建 SequenceItem
            item = SequenceItem(
                uuid=str(uuid4()),
                definition=action_def,
                status=SequenceItemStatus.PENDING
            )

            items.append(item)

        logger.debug(f"展开技能 {skill.id} 为 {len(items)} 个动作")
        return items

    def _validate_sequence(
        self,
        items: List[SequenceItem],
        skill: Skill
    ) -> ValidationResult:
        """
        验证动作序列的合法性

        Args:
            items: 动作序列
            skill: 所属技能

        Returns:
            验证结果
        """
        warnings = []

        if not items:
            return ValidationResult(
                is_valid=False,
                message="动作序列为空",
                warnings=[]
            )

        # 检查是否有连续操作同一执行器的动作
        executor_usage: Dict[str, int] = {}
        for item in items:
            params = item.definition.parameters
            executor = params.get("执行器", params.get("目标", ""))
            if executor:
                executor_usage[executor] = executor_usage.get(executor, 0) + 1

        # 检查夹爪操作
        gripper_ops = [
            (i, items[i].definition.parameters.get("操作", ""))
            for i in range(len(items))
            if items[i].definition.parameters.get("执行器") == "夹爪"
        ]

        # 如果有夹爪操作，检查是否有打开操作
        if gripper_ops:
            has_open = any(op == "开" for _, op in gripper_ops)
            has_close = any(op == "关" for _, op in gripper_ops)

            if has_close and not has_open:
                warnings.append("夹爪操作可能需要先打开再关闭")

        # 警告：动作数量过多
        if len(items) > 20:
            warnings.append(f"动作序列较长（{len(items)}步），执行时间可能较长")

        return ValidationResult(
            is_valid=True,
            message=f"动作序列验证通过，共 {len(items)} 个动作",
            warnings=warnings
        )

    def get_skill_preview(
        self,
        skill_id: str,
        params: Optional[Dict[str, Any]] = None
    ) -> Optional[List[Dict[str, Any]]]:
        """
        获取技能预览（不实际执行，只展示步骤）

        Args:
            skill_id: 技能ID
            params: 可选，参数值

        Returns:
            步骤预览列表，不存在则返回 None
        """
        skill = self._registry.get_skill(skill_id)
        if skill is None:
            return None

        params = params or {}
        preview = []

        for step in skill.steps:
            preview.append({
                "step_id": step.step_id,
                "action_name": step.action_name,
                "description": step.description,
                "estimated_time": step.estimated_time,
                "action_type": step.action_type,
            })

        return preview

    def get_skill_info(self, skill_id: str) -> Optional[Dict[str, Any]]:
        """
        获取技能详细信息

        Args:
            skill_id: 技能ID

        Returns:
            技能信息字典，不存在则返回 None
        """
        skill = self._registry.get_skill(skill_id)
        if skill is None:
            return None

        return {
            "id": skill.id,
            "name": skill.name,
            "category": skill.category.value,
            "description": skill.description,
            "icon": skill.icon,
            "parameters": [p.to_dict() for p in skill.parameters],
            "step_count": len(skill.steps),
            "estimated_time": skill.estimate_total_time(),
            "examples": skill.examples,
            "required_context": list(skill.required_context),
        }

    def get_task_skill_id(self, task_name: str) -> Optional[str]:
        """Return the registered AI skill id for an exact saved task name."""
        skill_id = self._make_task_skill_id(str(task_name or ""))
        return skill_id if skill_id in self._library_tasks else None

    def list_all_skills(self) -> List[Dict[str, Any]]:
        """
        列出所有技能

        Returns:
            技能信息列表
        """
        # GUI 中新增、修改动作或保存任务后，无需重启即可用于下一次 AI 规划。
        self.refresh_action_library()
        self.refresh_task_library()
        skills = []
        for skill in self._registry.list_skills():
            summary = skill.get_summary()
            summary.update({
                "icon": skill.icon,
                "estimated_time": skill.estimate_total_time(),
            })
            skills.append(summary)
        return skills
