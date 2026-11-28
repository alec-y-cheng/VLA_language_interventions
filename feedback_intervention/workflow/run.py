"""Generate matched workflow plans and execute them in continuous rollouts."""

import argparse
import json
from pathlib import Path

from feedback_intervention.common import (
    GEMMA_REVISION, MODEL, digest, freeze, read_json, validate_cases, validate_evidence,
)
from feedback_intervention.evaluate import add_evaluation_args, evaluate
from feedback_intervention.gemma import chat, warmup_packet


CONDITIONS = ("instruction_only_workflow", "failure_informed_workflow")
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
    },
    "required": ["steps"],
    "additionalProperties": False,
}
SYSTEM = (
    "Turn the current robot instruction into one to three short executable commands. "
    "OpenVLA receives one command at a time, in order, within one continuous episode. "
    "Give each step a concrete result and order prerequisites before dependent actions. "
    "Preserve the requested objects, destinations, spatial relations, and constraints. "
    "Resolve vague references only when supported and avoid adding unnecessary steps. "
    "If supplied failure evidence identifies a mistake, use it to adjust the relevant step. "
    'Return only a JSON object of the form {"steps":["first command","second command"]}.'
)


def parse_steps(reply):
    steps = reply.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= 3 or any(
        not isinstance(step, str) or not step.strip() or "\n" in step or len(step.split()) > 32
        for step in steps
    ):
        raise ValueError("Workflow must contain one to three nonempty commands of at most 32 words each.")
    return [step.strip() for step in steps]


def generate(args):
    cases = read_json(args.cases)
    evidence = read_json(args.evidence)
    records = validate_evidence(evidence)
    plans = {}
    cache = {}
    for case in validate_cases(cases):
        task_id = case["task_id"]
        _, failures, packet = warmup_packet(records, task_id)
        # The packet omits the full original Goal command, including for Para.
        history = json.dumps(packet) if failures else "None provided."
        variants = {}
        for condition, context in zip(CONDITIONS, ("None provided.", history)):
            # The planning input is the instruction and past evidence only. The same Goal command
            # uses the same plan across all states.
            user = f"Current task instruction:\n{case['instruction']}\n\nPast warm-up failure evidence:\n{context}"
            if user not in cache:
                reply, audit = chat(args.api_base, SYSTEM, user, schema=PLAN_SCHEMA)
                cache[user] = {"steps": parse_steps(reply), "audit": audit}
            variants[condition] = cache[user]
        plans[case["id"]] = variants
        print(f"Prepared {case['id']}", flush=True)
    freeze(args.output, {
        "plans": plans, "cases_sha256": digest(args.cases), "evidence_sha256": digest(args.evidence),
        "model": MODEL, "revision": GEMMA_REVISION, "checkpoint": evidence["checkpoint"],
    })


def run(args):
    document = read_json(args.plans)
    if document["cases_sha256"] != digest(args.cases):
        raise ValueError("Frozen plan file belongs to a different set of evaluation cases.")
    controls = [CONDITIONS, *(("baseline", arm) for arm in CONDITIONS)]
    evaluate(args, "workflow", lambda case, tokenizer: {
        arm: parse_steps(document["plans"][case["id"]][arm]) for arm in CONDITIONS
    }, controls, generated={"sha256": digest(args.plans), "checkpoint": document["checkpoint"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Generate and freeze workflow commands.")
    for name in ("cases", "evidence", "output"):
        prepare.add_argument(f"--{name}", type=Path, required=True)
    prepare.add_argument("--api-base", required=True)
    rollout = sub.add_parser("evaluate", help="Run the two workflow conditions.")
    add_evaluation_args(rollout, with_baseline=True)
    rollout.add_argument("--plans", type=Path, required=True)
    args = parser.parse_args()
    (generate if args.command == "prepare" else run)(args)


if __name__ == "__main__":
    main()
