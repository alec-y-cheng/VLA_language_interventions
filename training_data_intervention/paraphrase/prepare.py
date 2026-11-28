"""Draft an auditable, training-only paraphrase bank for human review."""

import argparse
import json
import re
from pathlib import Path

from feedback_intervention.common import ARTIFACTS, GEMMA_REVISION, MODEL, ROOT, freeze, read_json
from feedback_intervention.gemma import chat


SYSTEM = (
    "Generate variants of a robot task instruction. Preserve the exact object, destination, action "
    "requirements, constraints, and step order of the canonical instruction. Use the simulator "
    "goal only as supporting information. Produce four action phrasings that work after "
    "'What action should the robot take to'. Supply up to two goal-state variants using a phrase "
    "such as 'ensure that' when the outcome alone preserves all requirements. Leave goal_state "
    "empty if the motion or step order matters. Do not add new tasks. Return only JSON."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "array", "items": {"type": "string"}, "minItems": 4, "maxItems": 4},
        "goal_state": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
    },
    "required": ["action", "goal_state"],
    "additionalProperties": False,
}


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    excluded = {
        normalize(case["instruction"])
        for name in ("development_para", "final_para")
        for case in read_json(ARTIFACTS / "cases" / f"{name}.json")["cases"]
    }
    task_files = sorted((ROOT / "external/LIBERO/libero/libero/bddl_files/libero_goal").glob("*.bddl"))
    if len(task_files) != 10:
        raise ValueError("Expected ten LIBERO-Goal task definitions.")
    bank = {}
    for path in task_files:
        # LIBERO's benchmark derives the evaluation instruction from the filename.
        canonical = path.stem.replace("_", " ")
        simulator_goal = path.read_text().split("(:goal", 1)[1].strip()
        task = {"canonical_instruction": canonical, "simulator_goal": simulator_goal}
        draft, audit = chat(args.api_base, SYSTEM, json.dumps(task), schema=SCHEMA)
        seen = excluded | {normalize(canonical)}
        variants = {}
        for category in ("action", "goal_state"):
            variants[category] = []
            for response in draft[category]:
                value = " ".join(response.split()).strip().rstrip(".")
                key = normalize(value)
                if not key or key in seen or "?" in value or len(value.split()) > 32:
                    continue
                seen.add(key)
                variants[category].append(value)
        bank[canonical] = {"variants": variants, "audit": audit}
        print(f"Prepared {canonical!r}: {sum(map(len, variants.values()))} candidates", flush=True)
    freeze(args.output, {"status": "needs_review", "model": MODEL, "revision": GEMMA_REVISION, "bank": bank})


if __name__ == "__main__":
    main()
