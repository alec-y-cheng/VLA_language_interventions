import json
from pathlib import Path

from .catalog import GOALS, MODEL, MODEL_REVISION, TASKS
from .manifest import file_hash


LESSON_ARMS = tuple(
    f"{style}_{kind}"
    for style in ("unrestricted", "short", "short_image")
    for kind in ("lesson", "neutral")
)
WORKFLOW_ARMS = ("instruction_only_workflow", "failure_informed_workflow")
SPLITS = {"smoke": range(10, 11), "development": range(10, 20), "final": range(20, 50)}
NEUTRAL_PROSE = (
    "This note accompanies the current trial. The trial is part of a scheduled evaluation. "
    "The evaluation is documented for reference. A record accompanies this entry."
)


def load_cases(path):
    document = json.loads(Path(path).read_text())
    states = SPLITS[document["split"]]
    suite = document["suite"]
    if suite not in ("goal", "para"):
        raise ValueError("Feedback cases must use the Goal or Para suite")
    if document["seed"] != 7:
        raise ValueError("Feedback cases must use the shared seed 7")
    cases = document["cases"]
    expected = {(task, state) for task in (0, 3, 6) for state in states}
    pairs = {(case["task_id"], case["state_id"]) for case in cases}
    if pairs != expected or len(cases) != len(expected):
        raise ValueError("Feedback cases must cover tasks 0, 3 and 6 at every declared state")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Duplicate feedback case IDs")
    records = []
    for case in cases:
        task = case["task_id"]
        instruction = case["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Feedback instructions must be nonempty text")
        if suite == "goal" and instruction.casefold() != TASKS[task].replace("_", " "):
            raise ValueError(f"Goal instruction differs from LIBERO: {case['id']}")
        records.append({
            "id": case["id"],
            "instruction": instruction,
            "category": "clean" if suite == "goal" else "paraphrase",
            "split": "test" if document["split"] == "final" else "dev",
            "canonical_task": TASKS[task],
            "task_index": task,
            "state_indices": [case["state_id"]],
            "control_id": case["id"] if suite == "goal" else None,
            "goal_predicate": GOALS[task],
            "forbidden_predicate": None,
        })
    return document, records


def prepare_feedback(records, config, path, cases_path=None):
    document = json.loads(Path(path).read_text())
    if document["checkpoint"] != MODEL:
        raise ValueError("Feedback artifact uses a different base checkpoint")
    if config.condition != "training-data" and config.checkpoint != document["checkpoint"]:
        raise ValueError("Feedback artifact does not match the policy checkpoint")
    if config.condition != "training-data" and config.revision != MODEL_REVISION:
        raise ValueError("Feedback artifacts require the pinned base checkpoint revision")
    recipes = {}
    if config.arm in LESSON_ARMS:
        style, kind = config.arm.rsplit("_", 1)
        for record in records:
            task = str(record["task_index"])
            if task not in document["lessons"]:
                raise ValueError(f"No frozen lesson for task {task}; select covered tasks")
            lesson = document["lessons"][task][style]["lesson"]
            if lesson is not None and (not isinstance(lesson, str) or not lesson.strip()):
                raise ValueError(f"Invalid frozen lesson for task {task}")
            recipes[record["id"]] = {"lesson": lesson, "neutral": kind == "neutral"}
    elif config.arm in WORKFLOW_ARMS:
        if cases_path is None or document["cases_sha256"] != file_hash(cases_path):
            raise ValueError("Workflow plans require their original frozen --cases file")
        for record in records:
            steps = document["plans"][record["id"]][config.arm]["steps"]
            if not isinstance(steps, list) or not 1 <= len(steps) <= 3 or any(
                not isinstance(step, str) or not step.strip() or "\n" in step
                or len(step.split()) > 32 for step in steps
            ):
                raise ValueError(f"Invalid workflow for {record['id']}")
            recipes[record["id"]] = {"commands": [step.strip() for step in steps]}
    else:
        raise ValueError("Select a lesson, neutral-control or workflow arm")
    return {
        "frozen": True,
        "fit_split": "dev",
        "rewrite_settings": {"recipes": recipes, "max_steps": config.max_steps},
        "feedback_memory": [],
        "artifact_sha256": file_hash(path),
        "artifact": document,
    }


def policy_prompt(command, context=None):
    question = f"In: What action should the robot take to {command.lower()}?"
    if context:
        question += f"\ncontext: {context.lower()}"
    return question + "\nOut:"


def neutral_context(tokenizer, command, lesson):
    target = len(tokenizer(policy_prompt(command, lesson)).input_ids)
    words = NEUTRAL_PROSE.split()
    text = ""
    closest = None
    distance = float("inf")
    for index in range(target * 3 + len(words)):
        text = f"{text} {words[index % len(words)]}".strip()
        count = len(tokenizer(policy_prompt(command, text)).input_ids)
        if abs(count - target) < distance:
            closest, distance = text, abs(count - target)
        if count == target or count > target + 2:
            break
    return closest


class FeedbackPolicy:
    def __init__(self, policy, freeze):
        self.policy = policy
        self.settings = freeze["rewrite_settings"]
        self.metadata = {
            **policy.metadata,
            "feedback_artifact_sha256": freeze["artifact_sha256"],
            "generator_model": freeze["artifact"].get("model"),
            "generator_revision": freeze["artifact"].get("revision"),
        }
        self.prompt_schedule = []

    def reset_case(self, case_id, instruction, *, seed):
        recipe = self.settings["recipes"][case_id]
        self.commands = recipe.get("commands", [instruction])
        context = recipe.get("lesson")
        if context and recipe.get("neutral"):
            context = neutral_context(self.policy.processor.tokenizer, instruction, context)
        self.prompts = [policy_prompt(command, context) for command in self.commands]
        self.step = 0
        self.stage = None
        self.prompt_schedule = []
        self.policy.reset(self.commands[0], seed=seed)
        text = self.commands[0]
        if context:
            text += "\nContext: " + context
        return text.lower()

    def predict_action(self, observation):
        stage = min(len(self.commands) - 1, self.step * len(self.commands) // self.settings["max_steps"])
        if stage != self.stage:
            self.policy.instruction = self.commands[stage]
            self.policy.prompt = self.prompts[stage]
            self.prompt_schedule.append({
                "start_step": self.step,
                "command": self.commands[stage],
                "policy_prompt": self.prompts[stage],
                "prompt_tokens": len(self.policy.processor.tokenizer(self.prompts[stage]).input_ids),
            })
            self.stage = stage
        action = self.policy.predict_action(observation)
        self.step += 1
        return action


def make_policy(options, freeze):
    from .openvla import OpenVLAPolicy

    policy = OpenVLAPolicy(options, {"rewrite_settings": {}, "feedback_memory": []})
    return FeedbackPolicy(policy, freeze)
