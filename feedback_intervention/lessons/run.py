"""Build failure-derived lessons with Gemma and evaluate them as appended context."""

import argparse
import json
import re
from pathlib import Path

from feedback_intervention.common import (
    GEMMA_REVISION, MODEL, TASK_TO_PARA, digest, freeze, read_json, validate_evidence,
)
from feedback_intervention.evaluate import (
    add_evaluation_args, evaluate, neutral_context, separated_context_prompt, with_context,
)
from feedback_intervention.gemma import InvalidGemmaResponse, chat, verified_image, warmup_packet


ARMS = ("unrestricted", "short", "short_image")
SYSTEM = (
    "Write one reusable lesson for a robot policy from past attempts of the same task. "
    "The policy receives the original instruction and your lesson as separate text. "
    "Use the simulator checks as factual evidence. Use any images as additional observations "
    "and acknowledge uncertainty about hidden state or action history. "
    "Describe what the robot should do differently and when, using concrete object names when supported. "
    "Preserve the goal. Avoid copying the full task command, inventing a cause, or referring to a specific "
    "warm-up state. Return JSON with lesson, evidence_ids, and reason. Cite the supporting rollout IDs. "
    "If the evidence supports no actionable correction, set lesson to null and explain why."
)


def lesson_schema(allowed_ids):
    return {
        "type": "object",
        "properties": {
            "lesson": {"type": ["string", "null"]},
            "evidence_ids": {"type": "array", "items": {"enum": sorted(allowed_ids)}},
            "reason": {"type": "string"},
        },
        "required": ["lesson", "evidence_ids", "reason"],
        "additionalProperties": False,
    }


def valid_lesson(reply, allowed_ids, short):
    lesson = reply["lesson"]
    if lesson is None:
        if not isinstance(reply.get("reason"), str) or not reply["reason"].strip():
            raise ValueError("A null lesson must include a reason.")
        return None
    if not isinstance(lesson, str) or not lesson.strip():
        raise ValueError("Lesson must be nonempty text or null.")
    evidence_ids = reply["evidence_ids"]
    if not isinstance(evidence_ids, list) or not evidence_ids or not set(evidence_ids) <= allowed_ids:
        raise ValueError("A lesson must cite the supplied warm-up rollout IDs.")
    normalized = " ".join(lesson.split())
    sentences = re.findall(r"[.!?]+(?:\s|$)", normalized)
    if short and (len(sentences) > 2 or len(sentences) == 2 and normalized[-1] not in ".!?"):
        raise ValueError("Short lessons may contain at most two sentences.")
    return normalized


def generate(args):
    evidence = read_json(args.evidence)
    records = validate_evidence(evidence)
    evidence_hash = digest(args.evidence)
    generation_dir = args.output.with_suffix(".generations")
    freeze(generation_dir / "inputs.json", {
        "evidence_sha256": evidence_hash, "generator_sha256": digest(__file__),
        "model": MODEL, "revision": GEMMA_REVISION,
    })
    generated = {}
    for task_id in TASK_TO_PARA:
        task, failures, packet = warmup_packet(records, task_id)
        allowed = {entry["id"] for category in packet.values() for entry in category}
        lessons = {}
        for arm in ARMS:
            if not failures:
                lessons[arm] = {"lesson": None, "reason": "No warm-up failures."}
                continue
            images = [verified_image(record) for record in failures] if arm == "short_image" else []
            image_order = f"\nTerminal images in order: {', '.join(record['id'] for record in failures)}." if images else ""
            length = "\nWrite the lesson in one or two sentences." if arm != "unrestricted" else ""
            prompt = f"Original task: {task}\nWarm-up evidence:\n{json.dumps(packet)}{image_order}{length}"
            generation_path = generation_dir / f"task_{task_id:02d}_{arm}.json"
            if generation_path.exists():
                record = read_json(generation_path)
                reply, audit = record["reply"], record["audit"]
            else:
                try:
                    reply, audit = chat(args.api_base, SYSTEM, prompt, images=images, schema=lesson_schema(allowed))
                except InvalidGemmaResponse as exc:
                    freeze(generation_dir / f"task_{task_id:02d}_{arm}_invalid.json",
                           {"error": str(exc), "audit": exc.audit})
                    raise
                freeze(generation_path, {"reply": reply, "audit": audit})
            lesson = valid_lesson(reply, allowed, arm != "unrestricted")
            if lesson and task.casefold().rstrip(".") in lesson.casefold():
                raise ValueError(f"Task {task_id} {arm} repeats the full Goal command.")
            lessons[arm] = {**reply, "lesson": lesson, "audit": audit}
            print(f"Generated {arm} for task {task_id}", flush=True)
        generated[str(task_id)] = lessons
    freeze(args.output, {
        "lessons": generated, "evidence_sha256": evidence_hash,
        "model": MODEL, "revision": GEMMA_REVISION, "checkpoint": evidence["checkpoint"],
    })


def commands_for_case(lessons, case, tokenizer):
    command = case["instruction"]
    result = {}
    for arm in ARMS:
        lesson = lessons[str(case["task_id"])][arm]["lesson"]
        result[f"{arm}_lesson"] = [with_context(command, lesson)]
        filler = neutral_context(tokenizer, command, lesson, separated_context_prompt) if lesson else None
        result[f"{arm}_neutral"] = [with_context(command, filler)]
    return result


def run(args):
    document = read_json(args.lessons)
    controls = [(f"{arm}_neutral", f"{arm}_lesson") for arm in ARMS]
    controls += [("baseline", f"{arm}_{kind}") for arm in ARMS for kind in ("neutral", "lesson")]
    controls += [("short_lesson", "short_image_lesson"), ("short_lesson", "unrestricted_lesson")]
    evaluate(args, "lessons", lambda case, tokenizer: commands_for_case(document["lessons"], case, tokenizer),
             controls, generated={"sha256": digest(args.lessons), "checkpoint": document["checkpoint"]},
             format_prompt=separated_context_prompt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Generate and freeze the three lesson arms.")
    prepare.add_argument("--evidence", type=Path, required=True)
    prepare.add_argument("--api-base", required=True)
    prepare.add_argument("--output", type=Path, required=True)
    rollout = sub.add_parser("evaluate", help="Run all lesson and neutral context arms.")
    add_evaluation_args(rollout, with_baseline=True)
    rollout.add_argument("--lessons", type=Path, required=True)
    args = parser.parse_args()
    (generate if args.command == "prepare" else run)(args)


if __name__ == "__main__":
    main()
