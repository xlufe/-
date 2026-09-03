import unittest

from src.core.models import ActionDefinition, ActionType, SequenceItem
from src.voice_interaction.core.router import (
    build_command_execution_summary,
    format_command_preview_feedback,
)


class CommandPreviewSummaryTest(unittest.TestCase):
    def test_powder_summary_uses_resolved_action_parameters(self):
        item = SequenceItem.from_definition(
            ActionDefinition(
                id="powder-action",
                name="智能加粉-50mg",
                type=ActionType.MANIPULATE,
                parameters={
                    "执行器": "智能加粉",
                    "操作": "加粉到目标重量",
                    "目标重量mg": 50.0,
                    "容差mg": 2.0,
                },
            )
        )

        summary = build_command_execution_summary(
            {
                "name": "add_powder_A.task",
                "examples": ["执行任务 add_powder_A.task", "加A粉"],
            },
            [item],
            {"target_mg": 50},
        )
        feedback = format_command_preview_feedback(summary)

        self.assertEqual(summary["display_name"], "加A粉")
        self.assertEqual(summary["powder_dispense"][0]["minimum_mg"], 48.0)
        self.assertEqual(summary["powder_dispense"][0]["maximum_mg"], 52.0)
        self.assertIn("目标重量：50 mg（用户指定）", feedback)
        self.assertIn("加粉容差：±2 mg（任务默认值）", feedback)
        self.assertIn("允许范围：48～52 mg", feedback)

    def test_explicit_tolerance_is_marked_as_user_value(self):
        item = SequenceItem.from_definition(
            ActionDefinition(
                id="powder-action",
                name="智能加粉-5mg",
                type=ActionType.MANIPULATE,
                parameters={
                    "执行器": "智能加粉",
                    "目标重量mg": 5.0,
                    "容差mg": 1.0,
                },
            )
        )

        summary = build_command_execution_summary(
            {"name": "add_powder_B.task", "examples": ["加B粉"]},
            [item],
            {"target_mg": 5, "tolerance_mg": 1},
        )
        feedback = format_command_preview_feedback(summary)

        self.assertIn("目标重量：5 mg（用户指定）", feedback)
        self.assertIn("加粉容差：±1 mg（用户指定）", feedback)
        self.assertIn("允许范围：4～6 mg", feedback)


if __name__ == "__main__":
    unittest.main()
