import sys
import types
import unittest
from unittest.mock import patch

try:
    import dotenv  # noqa: F401
except ModuleNotFoundError:
    dotenv_stub = types.ModuleType("dotenv")
    dotenv_stub.load_dotenv = lambda *args, **kwargs: None
    sys.modules["dotenv"] = dotenv_stub

from src.core.models import (
    ActionDefinition,
    ActionType,
    SequenceItem,
    SequenceItemStatus,
)
from src.skill_system.models import SkillMatchResult
from src.skill_system.skill_engine import SkillEngine


class FakeSkillRegistry:
    def __init__(self):
        self.skills = {}

    def register(self, skill):
        self.skills[skill.id] = skill

    def unregister(self, skill_id):
        return self.skills.pop(skill_id, None) is not None

    def get_skill(self, skill_id):
        return self.skills.get(skill_id)

    def list_skills(self):
        return sorted(self.skills.values(), key=lambda skill: skill.name)


def make_action(
    name="ready_left",
    action_id="shared-action-id",
    action_type=ActionType.MOVE,
    parameters=None,
):
    return ActionDefinition(
        id=action_id,
        name=name,
        type=action_type,
        parameters=parameters
        or {
            "目标": "机械臂",
            "臂": "左",
            "模式": "move_j",
            "点位": "[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]",
            "补偿": {"mode": "none"},
        },
    )


def powder_runtime_parameters():
    return [
        {
            "name": "target_mg",
            "param_label": "目标重量",
            "type": "float",
            "description": "本次需要加入的粉末重量",
            "default": 10.0,
            "required": False,
            "unit": "mg",
            "minimum": 0.1,
            "maximum": 1000.0,
            "target_executor": "智能加粉",
            "target_field": "目标重量mg",
        },
        {
            "name": "tolerance_mg",
            "param_label": "加粉容差",
            "type": "float",
            "description": "允许的加粉重量误差",
            "default": 2.0,
            "required": False,
            "unit": "mg",
            "minimum": 0.01,
            "maximum": 100.0,
            "target_executor": "智能加粉",
            "target_field": "容差mg",
        },
    ]


class SkillEngineActionLibraryTest(unittest.TestCase):
    def setUp(self):
        self.registry = FakeSkillRegistry()
        self.engine = SkillEngine(registry=self.registry)
        task_list_patcher = patch(
            "src.skill_system.skill_engine.StorageManager.list_tasks",
            return_value=[],
        )
        self.mock_list_tasks = task_list_patcher.start()
        self.addCleanup(task_list_patcher.stop)

    def _register_powder_task(self):
        powder_action = make_action(
            name="智能加粉-10mg",
            action_id="powder-action",
            action_type=ActionType.MANIPULATE,
            parameters={
                "执行器": "智能加粉",
                "操作": "加粉到目标重量",
                "目标重量mg": 10.0,
                "容差mg": 2.0,
                "微步步数": 500,
            },
        )
        saved_item = SequenceItem.from_definition(powder_action)
        self.mock_list_tasks.return_value = ["add_powder_A.task"]
        with (
            patch(
                "src.skill_system.skill_engine.StorageManager.load_sequence",
                return_value=[saved_item],
            ),
            patch(
                "src.skill_system.skill_engine.StorageManager.load_task_metadata",
                return_value={
                    "description": "添加A粉",
                    "aliases": ["加A粉"],
                    "runtime_parameters": powder_runtime_parameters(),
                },
            ),
        ):
            self.engine.refresh_task_library()
        skill = next(
            item for item in self.registry.list_skills()
            if item.name == "add_powder_A.task"
        )
        return skill, saved_item

    def _expand_powder_task(self, skill, parameters):
        return self.engine.parse_and_expand(
            SkillMatchResult(
                skill_id=skill.id,
                skill_name=skill.name,
                confidence=0.99,
                extracted_params=parameters,
                reasoning="匹配加A粉任务",
            )
        )

    def test_duplicate_action_ids_create_distinct_ai_skills(self):
        actions = [
            make_action(name="加粉装置-open"),
            make_action(name="加粉装置-close"),
        ]

        with patch(
            "src.skill_system.skill_engine.StorageManager.load_actions",
            return_value=actions,
        ):
            count = self.engine.refresh_action_library()
            summaries = self.engine.list_all_skills()

        self.assertEqual(count, 2)
        self.assertEqual(len(summaries), 2)
        self.assertEqual(len({summary["id"] for summary in summaries}), 2)
        self.assertTrue(
            all(
                summary["id"].startswith(SkillEngine.ACTION_LIBRARY_SKILL_PREFIX)
                for summary in summaries
            )
        )
        open_summary = next(
            summary for summary in summaries if summary["name"] == "加粉装置-open"
        )
        self.assertIn("执行动作 加粉装置-open", open_summary["examples"])

    def test_expansion_preserves_original_action_definition(self):
        action = make_action()
        with patch(
            "src.skill_system.skill_engine.StorageManager.load_actions",
            return_value=[action],
        ):
            summary = self.engine.list_all_skills()[0]

        result = SkillMatchResult(
            skill_id=summary["id"],
            skill_name=summary["name"],
            confidence=0.99,
            extracted_params={},
            reasoning="精确匹配动作名",
        )
        items, validation = self.engine.parse_and_expand(result)

        self.assertTrue(validation.is_valid)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].definition.id, action.id)
        self.assertEqual(items[0].definition.name, action.name)
        self.assertIs(items[0].definition.type, ActionType.MOVE)
        self.assertEqual(items[0].definition.parameters, action.parameters)

        items[0].definition.parameters["补偿"]["mode"] = "changed"
        self.assertEqual(action.parameters["补偿"]["mode"], "none")

    def test_skill_list_refreshes_after_action_library_changes(self):
        first = make_action(name="ready_left", action_id="first")
        second = make_action(
            name="jiazhua-open",
            action_id="second",
            action_type=ActionType.MANIPULATE,
            parameters={"执行器": "夹爪", "编号": 1, "操作": "开"},
        )

        with patch(
            "src.skill_system.skill_engine.StorageManager.load_actions",
            side_effect=[[first], [second]],
        ):
            self.engine.refresh_action_library()
            summaries = self.engine.list_all_skills()

        self.assertEqual([summary["name"] for summary in summaries], ["jiazhua-open"])
        self.assertEqual(summaries[0]["category"], "工具")

    def test_saved_task_is_registered_and_expanded_in_original_order(self):
        first = SequenceItem.from_definition(
            make_action(name="move2scale4", action_id="move-action")
        )
        second = SequenceItem.from_definition(
            make_action(
                name="jiazhua-open",
                action_id="gripper-action",
                action_type=ActionType.MANIPULATE,
                parameters={"执行器": "夹爪", "编号": 1, "操作": "开"},
            )
        )
        first.status = SequenceItemStatus.SUCCESS
        original_uuids = [first.uuid, second.uuid]
        self.mock_list_tasks.return_value = ["left1.task"]

        with (
            patch(
                "src.skill_system.skill_engine.StorageManager.load_actions",
                return_value=[],
            ),
            patch(
                "src.skill_system.skill_engine.StorageManager.load_sequence",
                return_value=[first, second],
            ),
            patch(
                "src.skill_system.skill_engine.StorageManager.load_task_metadata",
                return_value={
                    "description": "左手夹取瓶子放到电子秤上并读取示数",
                    "aliases": ["把瓶子放到电子秤上", "读取瓶子重量"],
                },
            ),
        ):
            count = self.engine.refresh_task_library()
            summary = next(
                item for item in self.engine.list_all_skills() if item["name"] == "left1.task"
            )

        self.assertEqual(count, 1)
        self.assertTrue(summary["id"].startswith(SkillEngine.TASK_LIBRARY_SKILL_PREFIX))
        self.assertEqual(summary["category"], "复合")
        self.assertEqual(summary["step_count"], 2)
        self.assertIn("执行任务 left1.task", summary["examples"])
        self.assertIn("把瓶子放到电子秤上", summary["examples"])
        self.assertIn("左手夹取瓶子放到电子秤上", summary["description"])

        result = SkillMatchResult(
            skill_id=summary["id"],
            skill_name=summary["name"],
            confidence=0.99,
            extracted_params={},
            reasoning="精确匹配任务名",
        )
        items, validation = self.engine.parse_and_expand(result)

        self.assertTrue(validation.is_valid)
        self.assertEqual(
            [item.definition.name for item in items],
            ["move2scale4", "jiazhua-open"],
        )
        self.assertTrue(all(item.status is SequenceItemStatus.PENDING for item in items))
        self.assertTrue(all(item.source_task_name == "left1.task" for item in items))
        self.assertNotEqual([item.uuid for item in items], original_uuids)
        self.assertEqual(items[0].definition.parameters, first.definition.parameters)

    def test_task_library_registers_only_ai_allowlist(self):
        saved_item = SequenceItem.from_definition(make_action(name="allowed-task-step"))
        self.mock_list_tasks.return_value = [
            "111.task",
            "left1.task",
            "left2.task",
            "add_powder_A.task",
            "add_powder_B.task",
            "add_powder_test.task",
        ]

        with (
            patch(
                "src.skill_system.skill_engine.StorageManager.load_sequence",
                return_value=[saved_item],
            ),
            patch(
                "src.skill_system.skill_engine.StorageManager.load_task_metadata",
                return_value={
                    "description": "AI allowlisted task",
                    "aliases": [],
                    "runtime_parameters": [],
                },
            ),
        ):
            count = self.engine.refresh_task_library()

        registered_task_names = {
            summary["name"]
            for summary in self.engine.list_all_skills()
            if summary["id"].startswith(SkillEngine.TASK_LIBRARY_SKILL_PREFIX)
        }
        self.assertEqual(count, 4)
        self.assertEqual(registered_task_names, set(SkillEngine.AI_TASK_ALLOWLIST))

    def test_saved_task_runtime_parameters_keep_defaults_when_omitted(self):
        skill, _ = self._register_powder_task()

        items, validation = self._expand_powder_task(skill, {})

        self.assertTrue(validation.is_valid)
        self.assertEqual(items[0].definition.parameters["目标重量mg"], 10.0)
        self.assertEqual(items[0].definition.parameters["容差mg"], 2.0)
        self.assertEqual([parameter.name for parameter in skill.parameters], [
            "target_mg",
            "tolerance_mg",
        ])

    def test_saved_task_runtime_parameters_override_only_declared_fields(self):
        skill, saved_item = self._register_powder_task()

        items, validation = self._expand_powder_task(
            skill,
            {"target_mg": 5, "tolerance_mg": 1},
        )

        self.assertTrue(validation.is_valid)
        self.assertEqual(items[0].definition.name, "智能加粉-5mg")
        self.assertEqual(items[0].definition.parameters["目标重量mg"], 5.0)
        self.assertEqual(items[0].definition.parameters["容差mg"], 1.0)
        self.assertEqual(items[0].definition.parameters["微步步数"], 500)
        self.assertEqual(saved_item.definition.parameters["目标重量mg"], 10.0)
        self.assertEqual(saved_item.definition.parameters["容差mg"], 2.0)

    def test_saved_task_runtime_parameter_uses_default_tolerance(self):
        skill, _ = self._register_powder_task()

        items, validation = self._expand_powder_task(skill, {"target_mg": 5})

        self.assertTrue(validation.is_valid)
        self.assertEqual(items[0].definition.parameters["目标重量mg"], 5.0)
        self.assertEqual(items[0].definition.parameters["容差mg"], 2.0)

    def test_saved_task_runtime_parameter_can_override_only_tolerance(self):
        skill, _ = self._register_powder_task()

        items, validation = self._expand_powder_task(skill, {"tolerance_mg": 1})

        self.assertTrue(validation.is_valid)
        self.assertEqual(items[0].definition.parameters["目标重量mg"], 10.0)
        self.assertEqual(items[0].definition.parameters["容差mg"], 1.0)

    def test_saved_task_rejects_unknown_or_unsafe_runtime_parameters(self):
        skill, _ = self._register_powder_task()

        items, unknown_validation = self._expand_powder_task(
            skill,
            {"微步步数": 999999},
        )
        self.assertEqual(items, [])
        self.assertFalse(unknown_validation.is_valid)
        self.assertIn("不允许修改参数", unknown_validation.message)

        items, tolerance_validation = self._expand_powder_task(
            skill,
            {"target_mg": 5, "tolerance_mg": 5},
        )
        self.assertEqual(items, [])
        self.assertFalse(tolerance_validation.is_valid)
        self.assertIn("容差必须小于目标重量", tolerance_validation.message)


if __name__ == "__main__":
    unittest.main()
