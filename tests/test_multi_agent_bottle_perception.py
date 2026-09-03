import base64
import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

from src.agents import BottlePerceptionAgent, BottlePerceptionResult, MainRobotAgent
from src.core.models import ActionDefinition, ActionType, SequenceItem
from src.llm.base import BaseLLMClient, LLMPlanResult
from src.skill_system.models import ValidationResult
from src.llm.tasks.bottle_location import (
    BottleLocation,
    BottleLocationResult,
    BottleLocationTask,
    BottleSceneState,
)
from src.llm.tasks.classifier import InstructionClassifier
from src.llm.tasks.planner import SkillPlanner
from src.llm.types import LLMCapability, LLMChatResult, LLMContentPart
from src.voice_interaction.core.controller import VoiceInteractionController
from src.voice_interaction.core.router import VoiceIntentRouter
from src.voice_interaction.core.session import VoiceSession
from src.voice_interaction.core.types import VoiceEvent

def make_image_part(width=10, height=4):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, : width // 2] = (255, 0, 0)
    image[:, width // 2:] = (0, 255, 0)
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("测试图片编码失败")
    return LLMContentPart(
        type="image",
        data=base64.b64encode(buffer.tobytes()).decode("ascii"),
        mime_type="image/png",
        metadata={"name": "test-camera"},
    )


class FakeVisionClient(BaseLLMClient):
    def __init__(self, response_text):
        self.response_text = response_text
        self.messages = []
        self.options = {}

    def is_available(self):
        return True

    def get_model_name(self):
        return "fake-vision"

    def get_provider_name(self):
        return "fake"

    def capabilities(self):
        return {LLMCapability.CHAT, LLMCapability.VISION_CHAT}

    async def chat(self, messages, **options):
        self.messages = messages
        self.options = options
        return LLMChatResult(
            text=self.response_text,
            model=self.get_model_name(),
            provider=self.get_provider_name(),
        )


@unittest.skipIf(cv2 is None or np is None, "OpenCV/numpy 未安装")
class BottleLocationTaskTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_scene_states_derive_consistent_fields(self):
        cases = (
            (BottleSceneState.ON_BALANCE, True, BottleLocation.ON_BALANCE),
            (BottleSceneState.NOT_ON_BALANCE, False, BottleLocation.NOT_ON_BALANCE),
        )

        for state, balance_occupied, location in cases:
            with self.subTest(state=state):
                client = FakeVisionClient(
                    f'```json\n{{"scene_state":"{state.value}","confidence":0.93}}\n```'
                )
                result = await BottleLocationTask(llm=client).observe([make_image_part()])

                self.assertEqual(result.scene_state, state)
                self.assertEqual(result.balance_occupied, balance_occupied)
                self.assertEqual(result.bottle_visible, balance_occupied)
                self.assertEqual(result.location, location)
                self.assertAlmostEqual(result.confidence, 0.93)
                self.assertTrue(result.evidence)
                self.assertEqual(client.options["response_format"], "json")

    async def test_invalid_model_output_becomes_unknown(self):
        result = await BottleLocationTask(llm=FakeVisionClient("not json")).observe(
            [make_image_part()]
        )

        self.assertEqual(result.scene_state, BottleSceneState.UNKNOWN)
        self.assertIsNotNone(result.error)

    async def test_image_is_cropped_to_right_half_then_rotated_clockwise(self):
        client = FakeVisionClient(
            "{\"scene_state\":\"ON_BALANCE\",\"confidence\":0.9}"
        )

        await BottleLocationTask(llm=client).observe([make_image_part(10, 4)])

        prepared = client.messages[1].content[1]
        decoded = cv2.imdecode(
            np.frombuffer(base64.b64decode(prepared.data), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        self.assertEqual(decoded.shape[:2], (5, 4))
        self.assertEqual(prepared.mime_type, "image/jpeg")
        self.assertEqual(
            prepared.metadata["preprocessing"],
            "right_half_then_rotate_90_clockwise",
        )
        self.assertEqual(prepared.metadata["source_size"], [10, 4])
        self.assertEqual(prepared.metadata["prepared_size"], [4, 5])

class FakeCameraProvider:
    def __init__(self):
        self.calls = 0

    def capture_llm_parts(self):
        self.calls += 1
        return [
            LLMContentPart(
                type="image",
                data="jpeg-base64",
                metadata={"name": "overview-camera"},
            )
        ]


class SequenceVisionTask:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    async def observe(self, images, **kwargs):
        self.calls.append((images, kwargs))
        return self.results.pop(0)


class BottlePerceptionAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_retries_unknown_then_returns_reliable_state(self):
        camera = FakeCameraProvider()
        vision = SequenceVisionTask([
            BottleLocationResult(BottleSceneState.UNKNOWN, 0.2),
            BottleLocationResult(
                BottleSceneState.NOT_ON_BALANCE,
                0.91,
                provider="fake",
                model="fake-vision",
            ),
        ])
        agent = BottlePerceptionAgent(
            vision,
            camera,
            max_attempts=2,
            retry_delay_s=0,
        )

        result = await agent.run()

        self.assertEqual(result.scene_state, BottleSceneState.NOT_ON_BALANCE)
        self.assertTrue(result.is_reliable)
        self.assertTrue(result.is_actionable)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.camera_names, ("overview-camera",))
        self.assertEqual(camera.calls, 2)
        self.assertEqual(vision.calls[0][1]["provider"], "balance_qwen")

    async def test_not_on_balance_is_reliable_and_actionable(self):
        agent = BottlePerceptionAgent(
            SequenceVisionTask([
                BottleLocationResult(BottleSceneState.NOT_ON_BALANCE, 0.96)
            ]),
            FakeCameraProvider(),
            max_attempts=1,
        )

        result = await agent.run()

        self.assertEqual(result.scene_state, BottleSceneState.NOT_ON_BALANCE)
        self.assertTrue(result.is_reliable)
        self.assertTrue(result.is_actionable)
        self.assertFalse(result.bottle_visible)
        self.assertIsNone(result.error)

    async def test_low_confidence_is_not_exposed_as_known_state(self):
        agent = BottlePerceptionAgent(
            SequenceVisionTask([
                BottleLocationResult(BottleSceneState.ON_BALANCE, 0.4)
            ]),
            FakeCameraProvider(),
            max_attempts=1,
        )

        result = await agent.run()

        self.assertEqual(result.scene_state, BottleSceneState.UNKNOWN)
        self.assertFalse(result.is_reliable)
        self.assertIsNotNone(result.error)


class StubPerceptionAgent:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    async def run(self, goal=""):
        self.calls += 1
        return self.result


class MainRobotAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_on_balance_allows_planning_and_reaches_world_state(self):
        child = StubPerceptionAgent(BottlePerceptionResult(
            scene_state=BottleSceneState.ON_BALANCE,
            confidence=0.94,
        ))
        context = await MainRobotAgent(child).prepare_context(
            "加A粉20mg",
            ["bottle_location"],
        )

        self.assertEqual(child.calls, 1)
        self.assertTrue(context.can_plan)
        bottle = context.world_state()["bottle"]
        self.assertEqual(bottle["scene_state"], "ON_BALANCE")
        self.assertEqual(bottle["bottle_location"], "ON_BALANCE")
        self.assertNotIn("home_occupied", bottle)
        self.assertTrue(bottle["balance_occupied"])

    async def test_not_on_balance_requires_place_and_allows_planning(self):
        result = BottlePerceptionResult(
            scene_state=BottleSceneState.NOT_ON_BALANCE,
            confidence=0.97,
        )
        context = await MainRobotAgent(StubPerceptionAgent(result)).prepare_context(
            "加A粉20mg",
            ["bottle_location"],
        )

        self.assertTrue(result.is_reliable)
        self.assertTrue(context.can_plan)
        self.assertIn("瓶子不在天平上", MainRobotAgent.format_observation(result))

    async def test_unrelated_command_does_not_call_perception(self):
        child = StubPerceptionAgent(BottlePerceptionResult())
        context = await MainRobotAgent(child).prepare_context(
            "机械臂回到安全位置",
            [],
        )

        self.assertEqual(child.calls, 0)
        self.assertTrue(context.can_plan)
        self.assertEqual(context.world_state(), {})

    async def test_successful_left1_state_is_reused_without_calling_child(self):
        child = StubPerceptionAgent(BottlePerceptionResult(
            scene_state=BottleSceneState.NOT_ON_BALANCE,
            confidence=0.97,
        ))
        agent = MainRobotAgent(child)
        recorded = agent.record_successful_tasks(["left1.task"])

        context = await agent.prepare_context(
            "加B粉20mg",
            ["bottle_location"],
        )

        self.assertEqual(recorded.scene_state, BottleSceneState.ON_BALANCE)
        self.assertEqual(child.calls, 0)
        self.assertTrue(context.can_plan)
        self.assertEqual(context.bottle_state_source, "execution:left1.task")
        self.assertEqual(
            context.world_state()["bottle"]["scene_state"],
            "ON_BALANCE",
        )

    async def test_successful_left2_records_not_on_balance(self):
        child = StubPerceptionAgent(BottlePerceptionResult())
        agent = MainRobotAgent(child)

        recorded = agent.record_successful_tasks(["left2.task"])

        self.assertEqual(recorded.scene_state, BottleSceneState.NOT_ON_BALANCE)
        self.assertEqual(agent.latest_bottle_state_source, "execution:left2.task")

    def test_state_driven_four_task_policy(self):
        cases = (
            (BottleSceneState.ON_BALANCE, "left1.task", ()),
            (BottleSceneState.ON_BALANCE, "left2.task", ("left2.task",)),
            (BottleSceneState.ON_BALANCE, "add_powder_A.task", ("add_powder_A.task",)),
            (BottleSceneState.ON_BALANCE, "add_powder_B.task", ("add_powder_B.task",)),
            (BottleSceneState.NOT_ON_BALANCE, "left1.task", ("left1.task",)),
            (BottleSceneState.NOT_ON_BALANCE, "left2.task", ()),
            (
                BottleSceneState.NOT_ON_BALANCE,
                "add_powder_A.task",
                ("left1.task", "add_powder_A.task"),
            ),
            (
                BottleSceneState.NOT_ON_BALANCE,
                "add_powder_B.task",
                ("left1.task", "add_powder_B.task"),
            ),
        )

        for state, selected_task, expected_tasks in cases:
            with self.subTest(state=state, selected_task=selected_task):
                plan = MainRobotAgent.compose_task_plan(
                    selected_task,
                    {"target_mg": 20},
                    {"bottle": {"scene_state": state.value}},
                )
                self.assertEqual(
                    tuple(task.task_name for task in plan.tasks),
                    expected_tasks,
                )
                if expected_tasks and expected_tasks[-1].startswith("add_powder"):
                    self.assertEqual(plan.tasks[-1].parameters["target_mg"], 20)

    def test_unknown_state_rejects_task_composition(self):
        with self.assertRaisesRegex(ValueError, "无法确认瓶子位置"):
            MainRobotAgent.compose_task_plan(
                "add_powder_A.task",
                {"target_mg": 20},
                {"bottle": {"scene_state": "UNKNOWN"}},
            )



class TimeoutClassifierClient(FakeVisionClient):
    async def chat(self, messages, **options):
        raise TimeoutError("Request timed out.")


class ClassifierFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_is_marked_as_failure_instead_of_chat(self):
        classifier = InstructionClassifier(
            llm=TimeoutClassifierClient(""),
        )

        result = await classifier.classify("jia A")

        self.assertEqual(result["intent"], "chat")
        self.assertTrue(result["classification_failed"])
        self.assertEqual(result["classification_source"], "error")
        self.assertIn("Request timed out", result["classification_error"])


class FakeClassifier:
    def __init__(self, intent="command"):
        self.intent = intent

    async def classify(self, text):
        return {
            "intent": self.intent,
            "is_addressed_to_robot": True,
            "should_end_session": False,
            "session_action": "none",
        }


class FakeControllerRegistry:
    def __init__(self, intent="command"):
        self.instruction_classifier = FakeClassifier(intent)


class FailedControllerRegistry:
    class FailedClassifier:
        async def classify(self, text):
            return {
                "intent": "chat",
                "is_addressed_to_robot": True,
                "should_end_session": False,
                "session_action": "none",
                "classification_source": "error",
                "classification_failed": True,
                "classification_error": "Request timed out.",
            }

    def __init__(self):
        self.instruction_classifier = self.FailedClassifier()


class RouteRecorder:
    def __init__(self):
        self.intent = None
        self.calls = 0

    async def route(self, text, intent):
        self.calls += 1
        self.intent = intent
        yield VoiceEvent(type="done", text="ok")


class ControllerAgentCoordinationTests(unittest.IsolatedAsyncioTestCase):
    async def test_classifier_failure_stops_before_chat_or_perception(self):
        child = StubPerceptionAgent(BottlePerceptionResult(
            scene_state=BottleSceneState.NOT_ON_BALANCE,
            confidence=0.96,
        ))
        controller = VoiceInteractionController(
            llm_registry=FailedControllerRegistry(),
            main_agent=MainRobotAgent(child),
        )
        recorder = RouteRecorder()
        controller.router = recorder

        events = [
            event
            async for event in controller.handle_text(
                "jia A",
                require_awake=False,
            )
        ]

        self.assertEqual([event.type for event in events], ["error"])
        self.assertIn("意图识别模型请求失败", events[0].text)
        self.assertEqual(
            events[0].data["stage"],
            "instruction_classifier",
        )
        self.assertEqual(recorder.calls, 0)
        self.assertEqual(child.calls, 0)

    async def test_controller_keeps_llm_classification_without_keyword_override(self):
        child = StubPerceptionAgent(BottlePerceptionResult(
            scene_state=BottleSceneState.NOT_ON_BALANCE,
            confidence=0.96,
        ))
        controller = VoiceInteractionController(
            llm_registry=FakeControllerRegistry(intent="chat"),
            main_agent=MainRobotAgent(child),
        )
        recorder = RouteRecorder()
        controller.router = recorder

        events = [
            event
            async for event in controller.handle_text(
                "jia A",
                require_awake=False,
            )
        ]

        classified_intent = next(
            event for event in events if event.type == "intent"
        ).intent
        self.assertEqual(classified_intent["intent"], "chat")
        self.assertNotIn("classification_source", classified_intent)
        self.assertEqual(child.calls, 0)
        self.assertEqual(recorder.calls, 1)


class FixedSkillPlanner:
    async def plan(self, text, skill_summaries, world_state=None):
        return LLMPlanResult(
            skill_id="task-add-a",
            skill_name="add_powder_A.task",
            parameters={"target_mg": 20, "tolerance_mg": 1},
            reasoning="用户要求加A粉",
            confidence=0.99,
        )


class RouterTestRegistry:
    def __init__(self):
        self.skill_planner = FixedSkillPlanner()


class FourTaskTestEngine:
    def __init__(self, required_context=("bottle_location",)):
        self.required_context = list(required_context)

    SKILL_NAMES = {
        "task-left1": "left1.task",
        "task-left2": "left2.task",
        "task-add-a": "add_powder_A.task",
        "task-add-b": "add_powder_B.task",
    }
    TASK_IDS = {name: skill_id for skill_id, name in SKILL_NAMES.items()}

    def list_all_skills(self):
        return [
            {"id": skill_id, "name": name}
            for skill_id, name in self.SKILL_NAMES.items()
        ]

    def get_skill_info(self, skill_id):
        name = self.SKILL_NAMES.get(skill_id)
        if name is None:
            return None
        return {
            "id": skill_id,
            "name": name,
            "examples": [name],
            "required_context": list(self.required_context),
        }

    def get_task_skill_id(self, task_name):
        return self.TASK_IDS.get(task_name)

    def parse_and_expand(self, match):
        task_name = self.SKILL_NAMES[match.skill_id]
        if task_name.startswith("add_powder"):
            parameters = {
                "执行器": "智能加粉",
                "目标重量mg": match.extracted_params.get("target_mg", 10),
                "容差mg": match.extracted_params.get("tolerance_mg", 2),
            }
            action_type = ActionType.MANIPULATE
        else:
            parameters = {"等待时间": 0}
            action_type = ActionType.WAIT
        item = SequenceItem.from_definition(ActionDefinition(
            id=match.skill_id,
            name=task_name,
            type=action_type,
            parameters=parameters,
        ))
        item.source_task_name = task_name
        return [item], ValidationResult(is_valid=True, message="")


class StateDrivenRouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_not_on_balance_prepends_left1_before_powder_task(self):
        router = VoiceIntentRouter(
            llm_registry=RouterTestRegistry(),
            session=VoiceSession(),
            skill_engine=FourTaskTestEngine(),
            main_agent=MainRobotAgent(StubPerceptionAgent(BottlePerceptionResult(
                scene_state=BottleSceneState.NOT_ON_BALANCE,
                confidence=0.96,
            ))),
        )
        events = [
            event
            async for event in router.route(
                "执行刚才商定的配方步骤",
                {
                    "intent": "command",
                    "is_addressed_to_robot": True,
                },
            )
        ]

        preview = next(event for event in events if event.type == "command_preview")
        self.assertEqual(
            preview.data["execution_summary"]["planned_tasks"],
            ["left1.task", "add_powder_A.task"],
        )
        self.assertEqual(
            [item["source_task_name"] for item in preview.data["sequence"]],
            ["left1.task", "add_powder_A.task"],
        )
        powder_parameters = preview.data["sequence"][1]["definition"]["parameters"]
        self.assertEqual(powder_parameters["目标重量mg"], 20)
        self.assertEqual(powder_parameters["容差mg"], 1)
        self.assertIn("当前瓶子位置：瓶子不在天平上", preview.text)
        self.assertIn(
            "计划任务顺序：left1.task → add_powder_A.task",
            preview.text,
        )


        self.assertEqual(events[-1].type, "done")
        self.assertTrue(events[-1].data["suppress_message"])

    async def test_execution_state_skips_perception_for_followup_powder_task(self):
        child = StubPerceptionAgent(BottlePerceptionResult(
            scene_state=BottleSceneState.NOT_ON_BALANCE,
            confidence=0.96,
        ))
        main_agent = MainRobotAgent(child)
        main_agent.record_successful_tasks(["left1.task"])
        router = VoiceIntentRouter(
            llm_registry=RouterTestRegistry(),
            session=VoiceSession(),
            skill_engine=FourTaskTestEngine(),
            main_agent=main_agent,
        )

        events = [
            event
            async for event in router.route(
                "加B粉20mg",
                {
                    "intent": "command",
                    "is_addressed_to_robot": True,
                },
            )
        ]

        self.assertEqual(child.calls, 0)
        self.assertNotIn("perception_started", [event.type for event in events])
        state_event = next(event for event in events if event.type == "perception_result")
        self.assertEqual(state_event.data["agent"], "task_execution_state")
        self.assertIn("left1.task", state_event.text)
        preview = next(event for event in events if event.type == "command_preview")
        self.assertEqual(
            preview.data["execution_summary"]["planned_tasks"],
            ["add_powder_A.task"],
        )

    async def test_task_without_context_dependency_does_not_call_child_agent(self):
        child = StubPerceptionAgent(BottlePerceptionResult(
            scene_state=BottleSceneState.NOT_ON_BALANCE,
            confidence=0.96,
        ))
        router = VoiceIntentRouter(
            llm_registry=RouterTestRegistry(),
            session=VoiceSession(),
            skill_engine=FourTaskTestEngine(required_context=()),
            main_agent=MainRobotAgent(child),
        )

        events = [
            event
            async for event in router.route(
                "加A粉20mg",
                {
                    "intent": "command",
                    "is_addressed_to_robot": True,
                },
            )
        ]

        self.assertEqual(child.calls, 0)
        self.assertNotIn("perception_started", [event.type for event in events])
        preview = next(event for event in events if event.type == "command_preview")
        self.assertEqual(
            preview.data["execution_summary"]["planned_tasks"],
            ["add_powder_A.task"],
        )



class SequencePlannerClient(BaseLLMClient):
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def is_available(self):
        return True

    def get_model_name(self):
        return "fake-planner"

    def get_provider_name(self):
        return "fake"

    def capabilities(self):
        return {LLMCapability.CHAT, LLMCapability.PLANNING}

    async def chat(self, messages, **options):
        self.calls.append({"messages": messages, "options": options})
        text = self.responses.pop(0)
        return LLMChatResult(
            text=text,
            model=self.get_model_name(),
            provider=self.get_provider_name(),
            raw={"choices": [{"finish_reason": "stop"}]},
        )


class SkillPlannerResilienceTests(unittest.IsolatedAsyncioTestCase):
    VALID_RESPONSE = (
        '{"skill_id":"task-add-a","skill_name":"add_powder_A.task",'
        '"parameters":{},"reasoning":"match","confidence":0.99}'
    )

    async def test_empty_response_retries_once_at_zero_temperature(self):
        client = SequencePlannerClient(["", self.VALID_RESPONSE])
        planner = SkillPlanner(llm=client)

        result = await planner.plan("jia A", [])

        self.assertTrue(result.is_valid())
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[1]["options"]["temperature"], 0.0)
        correction = client.calls[1]["messages"][-1].content
        self.assertIn("JSON", correction)

    async def test_extracts_json_object_from_surrounding_text(self):
        client = SequencePlannerClient([
            f"result follows\n{self.VALID_RESPONSE}\nend",
        ])
        planner = SkillPlanner(llm=client)

        result = await planner.plan("jia A", [])

        self.assertTrue(result.is_valid())
        self.assertEqual(len(client.calls), 1)

    async def test_two_empty_responses_return_stable_error(self):
        client = SequencePlannerClient(["", ""])
        planner = SkillPlanner(llm=client)

        result = await planner.plan("jia A", [])

        self.assertFalse(result.is_valid())
        self.assertEqual(len(client.calls), 2)
        self.assertIn("连续2次返回空内容或非JSON", result.error)


class PlannerEnvironmentTests(unittest.TestCase):
    def test_world_state_is_in_planner_prompt(self):
        prompt = SkillPlanner()._build_user_prompt(
            "加A粉20mg",
            world_state={
                "bottle": {
                    "scene_state": "NOT_ON_BALANCE",
                    "bottle_location": "NOT_ON_BALANCE",
                }
            },
        )

        self.assertIn('"scene_state": "NOT_ON_BALANCE"', prompt)
        self.assertIn('"bottle_location": "NOT_ON_BALANCE"', prompt)


if __name__ == "__main__":
    unittest.main()
