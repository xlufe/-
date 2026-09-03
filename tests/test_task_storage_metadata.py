import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import dotenv  # noqa: F401
except ModuleNotFoundError:
    dotenv_stub = types.ModuleType("dotenv")
    dotenv_stub.load_dotenv = lambda *args, **kwargs: None
    sys.modules["dotenv"] = dotenv_stub

from src.core.models import ActionDefinition, ActionType, SequenceItem
from src.core.storage import StorageManager


def make_entry(name="move2scale1"):
    return SequenceItem.from_definition(
        ActionDefinition(
            id="action-1",
            name=name,
            type=ActionType.MOVE,
            parameters={"臂": "左", "模式": "move_j", "点位": "[0,0,0,0,0,0]"},
        )
    )


class TaskStorageMetadataTest(unittest.TestCase):
    def test_left_tasks_have_user_facing_descriptions(self):
        left1 = StorageManager.load_task_metadata("left1.task")
        left2 = StorageManager.load_task_metadata("left2.task")

        self.assertIn("电子秤", left1["description"])
        self.assertIn("摄像头读取示数", left1["description"])
        self.assertIn("把瓶子放到电子秤上", left1["aliases"])
        self.assertIn("放回原来的位置", left2["description"])
        self.assertIn("把天平上的瓶子拿回来", left2["aliases"])

    def test_powder_tasks_declare_weight_and_tolerance_parameters(self):
        for task_name in ("add_powder_A.task", "add_powder_B.task"):
            metadata = StorageManager.load_task_metadata(task_name)
            parameters = {
                parameter["name"]: parameter
                for parameter in metadata["runtime_parameters"]
            }

            self.assertEqual(set(parameters), {"target_mg", "tolerance_mg"})
            self.assertEqual(parameters["target_mg"]["default"], 10.0)
            self.assertEqual(parameters["target_mg"]["target_field"], "目标重量mg")
            self.assertEqual(parameters["tolerance_mg"]["default"], 2.0)
            self.assertEqual(parameters["tolerance_mg"]["target_field"], "容差mg")

    def test_ai_tasks_declare_expected_bottle_location_context(self):
        for task_name in (
            "left1.task",
            "add_powder_A.task",
            "add_powder_B.task",
        ):
            with self.subTest(task_name=task_name):
                metadata = StorageManager.load_task_metadata(task_name)
                self.assertEqual(
                    metadata["required_context"],
                    ["bottle_location"],
                )

        left2 = StorageManager.load_task_metadata("left2.task")
        self.assertEqual(left2["required_context"], [])

    def test_reads_legacy_array_task(self):
        with tempfile.TemporaryDirectory() as tmpdir, patch.object(
            StorageManager, "TASKS_DIR", Path(tmpdir)
        ):
            path = Path(tmpdir) / "legacy.task"
            path.write_text(
                json.dumps([make_entry().to_dict()], ensure_ascii=False),
                encoding="utf-8",
            )

            self.assertEqual(len(StorageManager.load_entries("legacy.task")), 1)
            self.assertEqual(
                StorageManager.load_task_metadata("legacy.task"),
                {
                    "description": "",
                    "aliases": [],
                    "runtime_parameters": [],
                    "required_context": [],
                },
            )

    def test_saves_and_preserves_task_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir, patch.object(
            StorageManager, "TASKS_DIR", Path(tmpdir)
        ):
            StorageManager.save_entries(
                [make_entry()],
                "left1.task",
                description="左手夹取瓶子放到电子秤上并读取示数",
                aliases=["把瓶子放到电子秤上", "读取瓶子重量"],
                runtime_parameters=[
                    {
                        "name": "target_mg",
                        "type": "float",
                        "target_executor": "智能加粉",
                        "target_field": "目标重量mg",
                    }
                ],
                required_context=["bottle_location"],
            )
            StorageManager.save_entries([make_entry("move2scale2")], "left1.task")

            metadata = StorageManager.load_task_metadata("left1.task")
            entries = StorageManager.load_entries("left1.task")
            document = json.loads((Path(tmpdir) / "left1.task").read_text(encoding="utf-8"))

            self.assertEqual(metadata["aliases"], ["把瓶子放到电子秤上", "读取瓶子重量"])
            self.assertIn("电子秤", metadata["description"])
            self.assertEqual(metadata["runtime_parameters"][0]["name"], "target_mg")
            self.assertEqual(metadata["required_context"], ["bottle_location"])
            self.assertEqual(entries[0].definition.name, "move2scale2")
            self.assertIn("entries", document)
            self.assertIn("runtime_parameters", document)
            self.assertEqual(document["required_context"], ["bottle_location"])
            self.assertNotIn("version", document)


if __name__ == "__main__":
    unittest.main()
