import json
from pathlib import Path
from typing import Any, List, Union
from uuid import uuid4

from .models import ActionDefinition, SequenceItem, LoopBlock, SequenceEntry

# 项目根目录：src/core/storage.py -> parent 为 core，再 parent 为 src，再 parent 为仓库根
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class StorageManager:
    """动作库与任务序列的持久化；路径相对项目根，可在 Windows/Linux 下使用。"""

    ACTIONS_FILE = _PROJECT_ROOT / "data" / "actions_library.json"
    TASKS_DIR = _PROJECT_ROOT / "data" / "tasks"

    @classmethod
    def ensure_directories(cls):
        cls.ACTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        cls.TASKS_DIR.mkdir(parents=True, exist_ok=True)

    @classmethod
    def save_actions(cls, actions: List[ActionDefinition]):
        cls.ensure_directories()
        data = [action.to_dict() for action in actions]
        with open(cls.ACTIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load_actions(cls) -> List[ActionDefinition]:
        if not cls.ACTIONS_FILE.is_file():
            return []
        with open(cls.ACTIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 自动补全缺失的 id（旧数据迁移）
        need_save = any(not item.get("id") for item in data)
        if need_save:
            for item in data:
                if not item.get("id"):
                    item["id"] = str(uuid4())
            with open(cls.ACTIONS_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

        return [ActionDefinition.from_dict(item) for item in data]

    # ────────────────── Entry-based save/load (supports LoopBlock) ──────────────────

    @classmethod
    def save_entries(
        cls,
        entries: List[SequenceEntry],
        filename: str,
        description: str | None = None,
        aliases: List[str] | None = None,
        runtime_parameters: List[dict[str, Any]] | None = None,
        required_context: List[str] | None = None,
    ):
        """保存任务条目和语义元数据，同时兼容旧任务调用方。"""
        cls.ensure_directories()
        filepath = cls._task_path(filename)
        existing_metadata = cls.load_task_metadata(filename)
        task_description = (
            existing_metadata["description"]
            if description is None
            else str(description).strip()
        )
        task_aliases = (
            existing_metadata["aliases"]
            if aliases is None
            else cls._normalize_aliases(aliases)
        )
        task_runtime_parameters = (
            existing_metadata["runtime_parameters"]
            if runtime_parameters is None
            else cls._normalize_runtime_parameters(runtime_parameters)
        )
        task_required_context = (
            existing_metadata["required_context"]
            if required_context is None
            else cls._normalize_string_list(required_context)
        )
        serialized_entries = []
        for entry in entries:
            if isinstance(entry, LoopBlock):
                serialized_entries.append(entry.to_dict())
            elif isinstance(entry, SequenceItem):
                serialized_entries.append(entry.to_dict())

        data = {
            "description": task_description,
            "aliases": task_aliases,
            "runtime_parameters": task_runtime_parameters,
            "required_context": task_required_context,
            "entries": serialized_entries,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load_entries(cls, filename: str) -> List[SequenceEntry]:
        """加载新对象格式或旧顶层数组格式的任务条目。"""
        document = cls._load_task_document(filename)
        data = document["entries"]
        entries: List[SequenceEntry] = []
        for item in data:
            if item.get("kind") == "loop":
                entries.append(LoopBlock.from_dict(item))
            else:
                entries.append(SequenceItem.from_dict(item))
        return entries

    @classmethod
    def load_task_metadata(cls, filename: str) -> dict[str, Any]:
        """读取供 UI 和 AI 使用的任务描述，不加载执行对象。"""
        document = cls._load_task_document(filename)
        return {
            "description": document["description"],
            "aliases": list(document["aliases"]),
            "runtime_parameters": [
                dict(parameter) for parameter in document["runtime_parameters"]
            ],
            "required_context": list(document["required_context"]),
        }

    @classmethod
    def _load_task_document(cls, filename: str) -> dict[str, Any]:
        filepath = cls._task_path(filename)
        if not filepath.is_file():
            return {
                "description": "",
                "aliases": [],
                "runtime_parameters": [],
                "required_context": [],
                "entries": [],
            }

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            return {
                "description": "",
                "aliases": [],
                "runtime_parameters": [],
                "required_context": [],
                "entries": data,
            }
        if not isinstance(data, dict):
            raise ValueError(f"任务文件格式无效: {filepath.name}")

        entries = data.get("entries", [])
        if not isinstance(entries, list):
            raise ValueError(f"任务 entries 必须是数组: {filepath.name}")
        return {
            "description": str(data.get("description") or "").strip(),
            "aliases": cls._normalize_aliases(data.get("aliases", [])),
            "runtime_parameters": cls._normalize_runtime_parameters(
                data.get("runtime_parameters", [])
            ),
            "required_context": cls._normalize_string_list(
                data.get("required_context", [])
            ),
            "entries": entries,
        }

    @classmethod
    def _task_path(cls, filename: str) -> Path:
        filepath = cls.TASKS_DIR / Path(filename).name
        if filepath.suffix != ".task":
            filepath = filepath.with_suffix(".task")
        return filepath

    @staticmethod
    def _normalize_aliases(aliases: Any) -> List[str]:
        return StorageManager._normalize_string_list(aliases)

    @staticmethod
    def _normalize_string_list(values: Any) -> List[str]:
        if not isinstance(values, (list, tuple)):
            return []
        normalized = []
        for value in values:
            text = str(value).strip()
            if text and text not in normalized:
                normalized.append(text)
        return normalized

    @staticmethod
    def _normalize_runtime_parameters(parameters: Any) -> List[dict[str, Any]]:
        if not isinstance(parameters, list):
            return []
        return [dict(parameter) for parameter in parameters if isinstance(parameter, dict)]

    # ────────────────── Legacy flat-sequence API (backward compatible) ──────────────────

    @classmethod
    def save_sequence(
        cls,
        items: List[SequenceItem],
        filename: str,
        description: str | None = None,
        aliases: List[str] | None = None,
        runtime_parameters: List[dict[str, Any]] | None = None,
        required_context: List[str] | None = None,
    ):
        """保存扁平 SequenceItem 列表（旧格式，不含 LoopBlock）"""
        cls.save_entries(
            items,
            filename,
            description=description,
            aliases=aliases,
            runtime_parameters=runtime_parameters,
            required_context=required_context,
        )

    @classmethod
    def load_sequence(cls, filename: str) -> List[SequenceItem]:
        """加载 .task 文件，展开所有 LoopBlock 为扁平 SequenceItem 列表"""
        entries = cls.load_entries(filename)
        flat: List[SequenceItem] = []
        for entry in entries:
            if isinstance(entry, LoopBlock):
                for _ in range(entry.repeat_count):
                    for child in entry.items:
                        flat.append(SequenceItem.from_dict(child.to_dict()))
            elif isinstance(entry, SequenceItem):
                flat.append(entry)
        return flat

    @classmethod
    def list_tasks(cls) -> List[str]:
        if not cls.TASKS_DIR.is_dir():
            return []
        return [p.name for p in cls.TASKS_DIR.glob("*.task")]
