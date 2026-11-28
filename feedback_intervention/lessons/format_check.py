"""Re-run the saved short lesson and its neutral control with corrected prompt punctuation."""

import argparse
from pathlib import Path

from feedback_intervention.common import digest, freeze, read_json, validate_cases
from feedback_intervention.evaluate import (
    CONTEXT, add_evaluation_args, comparisons, evaluate, policy_prompt, separated_context_prompt,
)


ARMS = ("short_neutral", "short_lesson")


def select_cases(cases, baseline):
    """Use the first baseline success per task as a development-only format check."""
    chosen = {}
    for case in sorted(cases, key=lambda item: (item["task_id"], item["state_id"])):
        task = case["task_id"]
        if task in chosen:
            continue
        record = read_json(baseline / "episodes" / f"{case['id']}_baseline.json")
        if record["success"]:
            chosen[task] = case["id"]
    if set(chosen) != {case["task_id"] for case in cases}:
        raise ValueError("This diagnostic needs a baseline success for each task.")
    return set(chosen.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_args(parser, with_baseline=True)
    parser.add_argument("--prior", type=Path, required=True, help="Completed original lesson evaluation.")
    args = parser.parse_args()
    if args.baseline is None:
        parser.error("--baseline is required for this diagnostic.")

    document = read_json(args.cases)
    if document["split"] != "development":
        raise ValueError("Use development states for this prompt-format diagnostic.")
    cases = validate_cases(document)
    baseline_signature = read_json(args.baseline / "inputs.json")
    previous = read_json(args.prior / "inputs.json")
    for key in ("cases_sha256", "config", "source_revisions", "simulator_sha256", "runner_sha256"):
        if baseline_signature[key] != previous[key]:
            raise ValueError(f"Previous lesson evaluation and its baseline differ in {key}.")
    if previous["cases_sha256"] != digest(args.cases):
        raise ValueError("The prior rollout file uses a different case manifest.")

    ids = select_cases(cases, args.baseline)
    print(f"Format diagnostic cases: {', '.join(sorted(ids))}", flush=True)
    commands_by_case, references, hashes = {}, [], {}
    for case_id in sorted(ids):
        commands_by_case[case_id] = {}
        for arm in ARMS:
            path = args.prior / "episodes" / f"{case_id}_{arm}.json"
            episode = read_json(path)
            commands = episode["commands"]
            if (len(commands) != 1 or CONTEXT not in commands[0]
                    or episode["policy_prompts"] != [policy_prompt(commands[0])]):
                raise ValueError(f"{path} does not contain the expected legacy prompt.")
            hashes[path.name] = digest(path)
            commands_by_case[case_id][arm] = commands
            references.append({**episode, "condition": f"previous_{arm}"})
        references.append(read_json(args.baseline / "episodes" / f"{case_id}_baseline.json"))

    evaluate(
        args, "context_format_check", lambda case, tokenizer: commands_by_case[case["id"]],
        [("baseline", arm) for arm in ARMS] + [("short_neutral", "short_lesson")],
        generated={"checkpoint": previous["config"]["pretrained_checkpoint"],
                   "previous_rollout_sha256": hashes, "diagnostic_sha256": digest(__file__)},
        case_ids=ids, format_prompt=separated_context_prompt,
    )
    updated = [read_json(args.output / "episodes" / f"{case_id}_{arm}.json")
               for case_id in sorted(ids) for arm in ARMS]
    alternatives = [("baseline", arm) for arm in ARMS]
    alternatives += [(f"previous_{arm}", arm) for arm in ARMS]
    alternatives.append(("short_neutral", "short_lesson"))
    freeze(args.output / "format_comparison.json", comparisons(references + updated, alternatives))


if __name__ == "__main__":
    main()
