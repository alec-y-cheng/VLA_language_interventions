"""Freeze the paired Goal or Para evaluation cases without reading outcomes."""

import argparse
import csv
import random
from collections import defaultdict, deque
from pathlib import Path

from .common import ARTIFACTS, ROOT, SEED, TASK_TO_PARA, digest, freeze, read_json, validate_cases


PRIOR_PARA_PAIRS = ARTIFACTS / "cases" / "prior_para_pairs.json"


def build_cases(split, suite, metadata, prior_pairs, development_cases=None):
    if split == "final" and suite == "para" and development_cases is None:
        raise ValueError("Supply the frozen Para development cases with --development-cases.")
    states = {"development": range(10, 20), "final": range(20, 50), "smoke": [10]}[split]
    archived = read_json(prior_pairs)
    excluded = defaultdict(set)
    goal = {}
    for row in archived["pairs"]:
        task_id = int(row["task_id"])
        if task_id in TASK_TO_PARA:
            goal[task_id] = row["canonical_instruction"]
            excluded[task_id].add(row["raw_instruction"].strip().casefold())
    if development_cases:
        dev = read_json(development_cases)
        if dev["suite"] != "para" or dev["split"] != "development":
            raise ValueError("Exclusion file must be the Para development manifest.")
        for row in validate_cases(dev):
            excluded[row["task_id"]].add(row["instruction"].casefold())

    with metadata.open(newline="", encoding="utf-8") as handle:
        catalog = list(csv.DictReader(handle))
    cases = []
    for task_id, para_id in TASK_TO_PARA.items():
        pools = defaultdict(list)
        seen = excluded[task_id] | {goal[task_id].casefold()}
        for row in catalog:
            text = row["new_instruction"].strip()
            if int(row["eval"]) != para_id or not text or text.casefold() in seen:
                continue
            if row["original_instruction"].strip().casefold() != goal[task_id].casefold():
                raise ValueError(f"Para catalog task {para_id} disagrees with Goal task {task_id}.")
            seen.add(text.casefold())
            pools[row["high"]].append(row)
        prng = random.Random(SEED + task_id)
        for pool in pools.values():
            prng.shuffle(pool)
        groups = deque((label, iter(pools[label])) for label in sorted(pools))
        for state_id in states:
            record = {"id": f"{suite}_t{task_id:02}_s{state_id:02}", "task_id": task_id, "state_id": state_id}
            if suite == "goal":
                record["instruction"] = goal[task_id]
            else:
                while groups:
                    label, pool = groups.popleft()
                    variant = next(pool, None)
                    if variant:
                        groups.append((label, pool))
                        break
                else:
                    raise ValueError(f"Not enough fresh Para variants for task {task_id}.")
                record.update(instruction=variant["new_instruction"].strip(),
                              paraphrase_type=label, category=variant["mid"],
                              subcategory=variant["low"], variant=variant["batch_idx"])
            cases.append(record)
    document = {"split": split, "suite": suite, "cases": cases, "seed": SEED,
                "catalog_sha256": digest(metadata), "prior_pairs_sha256": digest(prior_pairs),
                "development_cases_sha256": digest(development_cases) if development_cases else None}
    validate_cases(document)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["smoke", "development", "final"], required=True)
    parser.add_argument("--suite", choices=["goal", "para"], required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--development-cases", type=Path)
    parser.add_argument("--metadata", type=Path,
                        default=ROOT / "external/LIBERO-Para/metrics/libero_para_metadata.csv")
    parser.add_argument("--prior-pairs", type=Path, default=PRIOR_PARA_PAIRS)
    args = parser.parse_args()
    output = args.output or ARTIFACTS / "cases" / f"{args.split}_{args.suite}.json"
    document = build_cases(args.split, args.suite, args.metadata, args.prior_pairs, args.development_cases)
    freeze(output, document)
    print(f"{len(document['cases'])} cases in {output}")


if __name__ == "__main__":
    main()
