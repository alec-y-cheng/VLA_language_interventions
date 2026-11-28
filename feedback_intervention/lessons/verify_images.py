"""Check image ingestion and score Gemma's visual observations against replay."""

import argparse
from pathlib import Path

from feedback_intervention.common import (
    ARTIFACTS, GEMMA_REVISION, TASK_TO_PARA, digest, freeze, read_json, validate_evidence,
)
from feedback_intervention.gemma import InvalidGemmaResponse, chat, verified_image


QUESTIONS = {
    0: {"drawer_open": ("Is the middle drawer open?", "official:open wooden_cabinet_1_middle_region")},
    3: {
        "drawer_open": ("Is the top drawer open?", "top_drawer_open"),
        "bowl_inside": ("Is the dark bowl inside the top drawer?",
                        "official:in akita_black_bowl_1 wooden_cabinet_1_top_region"),
    },
    6: {"cheese_placed": ("Is the cream cheese package resting in the bowl?",
                          "official:on cream_cheese_1 akita_black_bowl_1")},
}
SYSTEM = (
    "Assess only the visible state of this simulator scene. If an image is unavailable, "
    "the object is unclear, or the relation is occluded, answer null. "
    "Return a JSON object with the requested keys and values true, false, or null."
)


def answer_schema(questions):
    return {
        "type": "object",
        "properties": {name: {"type": ["boolean", "null"]} for name in questions},
        "required": list(questions),
        "additionalProperties": False,
    }


def probe_answer(api_base, answer_path, episode_id, condition, prompt, truth, images):
    if answer_path.exists():
        return read_json(answer_path)
    try:
        prediction, audit = chat(
            api_base, SYSTEM, prompt, images=images, max_tokens=128, schema=answer_schema(truth)
        )
        if prediction.keys() != truth.keys() or any(
            value is not None and type(value) is not bool for value in prediction.values()
        ):
            raise InvalidGemmaResponse("Unexpected probe response keys or values.", audit)
        row = dict(prediction=prediction, audit=audit, error=None)
    except InvalidGemmaResponse as exc:
        row = dict(prediction=None, audit=exc.audit, error=str(exc))
    row.update(id=episode_id, condition=condition, truth=truth)
    freeze(answer_path, row)
    print(f"{episode_id} {condition}: {'invalid response' if row['error'] else 'scored'}", flush=True)
    return row


def score(rows):
    metrics = {}
    for condition in ("text", "image"):
        selected = [row for row in rows if row["condition"] == condition]
        results = [(guess, row["truth"][key]) for row in selected
                   for key, guess in (row["prediction"] or {}).items()]
        metrics[condition] = {
            "questions": sum(len(row["truth"]) for row in selected),
            "invalid_responses": sum(row["error"] is not None for row in selected),
            "answered": sum(guess is not None for guess, _ in results),
            "correct": sum(guess is truth for guess, truth in results),
        }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--evidence", type=Path, default=ARTIFACTS / "warmup_evidence.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = validate_evidence(read_json(args.evidence))
    answers_dir = args.output.with_suffix(".answers")
    freeze(answers_dir / "inputs.json", {
        "evidence_sha256": digest(args.evidence), "probe_sha256": digest(__file__),
        "gemma_revision": GEMMA_REVISION,
    })
    rows = []
    for task in TASK_TO_PARA:
        cohort = [record for record in records if record["task_id"] == task]
        selected = [row for row in cohort if row["outcome"] == "policy_failure"]
        selected += [row for row in cohort if row["outcome"] == "success"][:1]
        questions = QUESTIONS[task]
        prompt = "\n".join(f"{name}: {question}" for name, (question, _) in questions.items())
        for record in selected:
            truth = {name: record["checks"][key]["at_end"] for name, (_, key) in questions.items()}
            for condition, images in (("text", []), ("image", [verified_image(record)])):
                answer_path = answers_dir / f"{record['id']}_{condition}.json"
                rows.append(probe_answer(
                    args.api_base, answer_path, record["id"], condition, prompt, truth, images
                ))
    metrics = score(rows)
    freeze(args.output, {"metrics": metrics, "records": rows})
    print(metrics)
    return 2 if any(row["error"] for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
