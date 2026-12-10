"""Build verified, paired LIBERO-Goal intervention cases from LIBERO-Para paraphrases.

LIBERO-Para (Kim et al., 2026; https://huggingface.co/datasets/HAI-Lab/LIBERO-Para) rewrites the ten LIBERO-Goal
instructions while keeping each task's scene and goal. This module turns those paraphrases into case files for
``run_interventions`` and both optimizers, without changing the environment or success condition:

* ``import`` reads every ``.bddl`` file under a LIBERO-Para directory, extracts its ``(:language ...)`` text, and maps
  it to a LIBERO-Goal task **only if every scene and goal section is identical** to that task's canonical BDDL. Only
  then is ``goal_relation: "same"`` justified, because the case runs in the canonical environment with the
  canonical success predicate. Files that differ anywhere else are written to a rejection log, not guessed.
* ``split`` samples disjoint train / selection / held-out cases. Paraphrases never repeat across splits and initial
  states come from disjoint ranges. ``--mode state`` keeps all ten tasks in every split; ``--mode task`` also holds
  out whole tasks, so test tasks' instructions and paraphrases are never seen during optimization.
* ``summarize`` joins result files with their case file and reports success by category and paraphrase group.
* ``audit`` lists the distinct input -> rewrite pairs a frozen prompt produced, for manual meaning checks.

The paraphrase text is read from the BDDL ``(:language ...)`` block. LIBERO's benchmark registry derives
``task.language`` from the *file name*, so registering paraphrase BDDLs as a benchmark can silently feed the
original instruction to the policy; this module never relies on file names for the instruction.
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from experiments.robot.libero.intervention_utils import load_cases, load_results, write_jsonl


SUITE = "libero_goal"
# Order of LIBERO's libero_goal suite (LIBERO/libero/libero/benchmark/libero_suite_task_map.py). Used only when the
# libero package cannot be imported; the import path below checks this order against the installed benchmark.
LIBERO_GOAL_TASKS = (
    "open_the_middle_drawer_of_the_cabinet",
    "put_the_bowl_on_the_stove",
    "put_the_wine_bottle_on_top_of_the_cabinet",
    "open_the_top_drawer_and_put_the_bowl_inside",
    "put_the_bowl_on_top_of_the_cabinet",
    "push_the_plate_to_the_front_of_the_stove",
    "put_the_cream_cheese_in_the_bowl",
    "turn_on_the_stove",
    "put_the_bowl_on_the_plate",
    "put_the_wine_bottle_on_the_rack",
)
# Every top-level section except the problem name and :language must match for a case to keep the canonical goal.
COMPARED_SECTIONS = (":domain", ":regions", ":fixtures", ":objects", ":obj_of_interest", ":init", ":goal")
DEFAULT_REPO_ID = "HAI-Lab/LIBERO-Para"


# ---------------------------------------------------------------------------------------------------------------------
# BDDL parsing
# ---------------------------------------------------------------------------------------------------------------------


def tokenize(text):
    """Tokenize BDDL into '(' / ')' / atoms, dropping ';' comments as LIBERO's parser does."""
    text = re.sub(r";[^\n]*", "", text)
    return re.findall(r"\(|\)|[^\s()]+", text)


def parse_sexpr(tokens):
    stack = [[]]
    for token in tokens:
        if token == "(":
            stack.append([])
        elif token == ")":
            if len(stack) == 1:
                raise ValueError("unbalanced ')' in BDDL")
            group = stack.pop()
            stack[-1].append(group)
        else:
            stack[-1].append(token)
    if len(stack) != 1:
        raise ValueError("unbalanced '(' in BDDL")
    return stack[0]


def render(node):
    if isinstance(node, list):
        return "(" + " ".join(render(child) for child in node) + ")"
    return node


def parse_bddl(text):
    """Return (language, {section: normalized text}) for a BDDL problem definition."""
    forms = parse_sexpr(tokenize(text))
    define = next((form for form in forms if isinstance(form, list) and form and form[0] == "define"), None)
    if define is None:
        raise ValueError("no (define ...) form")
    language = None
    sections = {}
    for child in define[1:]:
        if not isinstance(child, list) or not child or isinstance(child[0], list):
            continue
        head = child[0]
        if head == ":language":
            language = " ".join(render(part) for part in child[1:]).strip()
        elif head.startswith(":"):
            if head in sections:
                raise ValueError(f"duplicate section {head}")
            sections[head] = render(child)
    if not language:
        raise ValueError("missing or empty (:language ...)")
    return language, sections


def normalize_instruction(text):
    """Comparison key only: lowercase, single spaces, no trailing punctuation."""
    text = re.sub(r"\s+", " ", text.strip().lower())
    return re.sub(r"[\s.!?;:,]+$", "", text)


def language_from_filename(path):
    stem = Path(path).stem
    match = re.search(r"SCENE\d+_", stem)
    if match:
        stem = stem[match.end():]
    return stem.replace("_", " ")


def para_id(task_id, instruction):
    digest = hashlib.sha1(f"{task_id}\n{normalize_instruction(instruction)}".encode("utf-8")).hexdigest()
    return digest[:12]


# ---------------------------------------------------------------------------------------------------------------------
# import
# ---------------------------------------------------------------------------------------------------------------------


def canonical_task_order():
    """LIBERO-Goal task names in benchmark order, from the installed package when available."""
    try:
        from libero.libero import benchmark
    except Exception:
        return list(LIBERO_GOAL_TASKS), "built-in list (libero not importable)"
    suite = benchmark.get_benchmark_dict()[SUITE]()
    names = [Path(suite.get_task(i).bddl_file).stem for i in range(suite.n_tasks)]
    if tuple(names) != LIBERO_GOAL_TASKS:
        print(f"WARNING: installed {SUITE} order differs from the built-in list; using the installed order",
              file=sys.stderr)
    return names, "installed libero benchmark"


def default_canonical_dir():
    try:
        from libero.libero import get_libero_path
    except Exception:
        return None
    return os.path.join(get_libero_path("bddl_files"), SUITE)


def load_canonical(canonical_dir, task_names):
    canonical = []
    for task_id, name in enumerate(task_names):
        path = Path(canonical_dir) / f"{name}.bddl"
        if not path.is_file():
            raise FileNotFoundError(f"canonical BDDL not found: {path}")
        language, sections = parse_bddl(path.read_text(encoding="utf-8"))
        missing = [section for section in COMPARED_SECTIONS if section not in sections]
        if missing:
            raise ValueError(f"{path}: missing sections {missing}")
        canonical.append({
            "task_id": task_id,
            "task_name": name,
            "instruction": name.replace("_", " "),
            "bddl_language": language,
            "sections": sections,
            "path": str(path),
        })
    keys = [tuple(task["sections"][s] for s in COMPARED_SECTIONS) for task in canonical]
    if len(set(keys)) != len(keys):
        raise ValueError("two canonical tasks have identical compared sections; cannot map paraphrases uniquely")
    return canonical


def match_task(sections, canonical, compared):
    exact = [task for task in canonical if all(sections.get(s) == task["sections"][s] for s in compared)]
    if len(exact) == 1:
        return exact[0], None
    if len(exact) > 1:
        return None, "matches more than one canonical task"
    same_goal = [task for task in canonical if sections.get(":goal") == task["sections"][":goal"]]
    if same_goal:
        differing = [s for s in compared if sections.get(s) != same_goal[0]["sections"][s]]
        return None, f"goal of task {same_goal[0]['task_id']} but sections differ: {differing}"
    return None, "goal matches no canonical LIBERO-Goal task"


def download(repo_id, revision, target):
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=repo_id, repo_type="dataset", revision=revision, local_dir=target,
                             allow_patterns=["*.bddl", "README.md", "LICENSE*"])
    return path


def import_pool(args):
    task_names, order_source = canonical_task_order()
    canonical_dir = args.canonical_dir or default_canonical_dir()
    if not canonical_dir:
        raise ValueError("--canonical-dir is required when the libero package cannot be imported")
    canonical = load_canonical(canonical_dir, task_names)
    compared = [s for s in COMPARED_SECTIONS if s not in set(args.ignore_sections)]
    para_dir = Path(args.para_dir)
    if args.download:
        para_dir.mkdir(parents=True, exist_ok=True)
        download(args.repo_id, args.revision, str(para_dir))
    files = sorted(p for p in para_dir.rglob("*.bddl") if p.is_file())
    if not files:
        raise ValueError(f"no .bddl files under {para_dir}")
    canonical_paths = {Path(task["path"]).resolve() for task in canonical}
    canonical_keys = {(task["task_id"], normalize_instruction(task["instruction"])) for task in canonical}
    canonical_keys |= {(task["task_id"], normalize_instruction(task["bddl_language"])) for task in canonical}

    pool, rejected, seen = [], [], {}
    reasons = Counter()
    for path in files:
        rel = path.relative_to(para_dir).as_posix()
        if path.resolve() in canonical_paths:
            continue
        try:
            language, sections = parse_bddl(path.read_text(encoding="utf-8"))
        except Exception as error:
            rejected.append({"source_file": rel, "reason": f"parse error: {error}"})
            reasons["parse error"] += 1
            continue
        task, reason = match_task(sections, canonical, compared)
        if task is None:
            rejected.append({"source_file": rel, "language": language, "reason": reason})
            reasons[reason.split(":")[0]] += 1
            continue
        key = (task["task_id"], normalize_instruction(language))
        if key in canonical_keys:
            reasons["canonical instruction (skipped)"] += 1
            continue
        if key in seen:
            seen[key]["duplicate_files"].append(rel)
            reasons["duplicate paraphrase (merged)"] += 1
            continue
        record = {
            "para_id": para_id(task["task_id"], language),
            "task_id": task["task_id"],
            "task_name": task["task_name"],
            "instruction": language,
            "para_group": Path(rel).parent.as_posix() if Path(rel).parent.as_posix() != "." else "",
            "source_file": rel,
            "filename_language": language_from_filename(path),
            "duplicate_files": [],
            "verified": "bddl sections identical: " + ",".join(compared),
        }
        record["language_matches_filename"] = (
            normalize_instruction(record["filename_language"]) == normalize_instruction(language)
        )
        seen[key] = record
        pool.append(record)

    write_jsonl(args.output, pool)
    if args.rejected:
        write_jsonl(args.rejected, rejected)
    per_task = Counter(record["task_id"] for record in pool)
    summary = {
        "bddl_files": len(files),
        "accepted_paraphrases": len(pool),
        "rejected": len(rejected),
        "reasons": dict(reasons),
        "per_task": {str(task_id): per_task.get(task_id, 0) for task_id in range(len(canonical))},
        "groups": len({record["para_group"] for record in pool}),
        "filename_language_mismatches": sum(not record["language_matches_filename"] for record in pool),
        "task_order_source": order_source,
        "compared_sections": compared,
        "output": args.output,
    }
    print(json.dumps(summary, indent=2))
    if not pool:
        raise RuntimeError("no paraphrase passed verification; inspect the rejection log")


# ---------------------------------------------------------------------------------------------------------------------
# split
# ---------------------------------------------------------------------------------------------------------------------


def stratified_order(records, rng):
    """Shuffle within paraphrase groups, then interleave groups so every slice spans groups."""
    groups = defaultdict(list)
    for record in records:
        groups[record["para_group"]].append(record)
    names = sorted(groups)
    rng.shuffle(names)
    for name in names:
        rng.shuffle(groups[name])
    ordered = []
    while any(groups[name] for name in names):
        for name in names:
            if groups[name]:
                ordered.append(groups[name].pop())
    return ordered


def parse_range(values, name):
    start, stop = values
    if start < 0 or stop <= start:
        raise ValueError(f"{name} must be a nonempty range START STOP (stop exclusive)")
    return list(range(start, stop))


def state_cycle(states, rng):
    order = list(states)
    rng.shuffle(order)
    index = 0
    while True:
        yield order[index % len(order)]
        index += 1
        if index % len(order) == 0:
            rng.shuffle(order)


def make_case(suite, task_id, state, category, instruction, env_seed, extra):
    suffix = extra.get("para_id", "clean")
    case = {
        "case_id": f"libero_para:task{task_id}:state{state}:{suffix}",
        "task_id": task_id,
        "state_index": state,
        "category": category,
        "goal_relation": "same",
        "instruction": instruction,
        "env_seed": env_seed,
    }
    case.update(extra)
    return case


def split_pool(args):
    pool = load_results(args.pool)
    if not pool:
        raise ValueError(f"empty pool {args.pool}")
    rng = random.Random(args.seed)
    task_ids = sorted({record["task_id"] for record in pool})
    if len(task_ids) != len(LIBERO_GOAL_TASKS):
        print(f"WARNING: pool covers tasks {task_ids}, not all {len(LIBERO_GOAL_TASKS)} LIBERO-Goal tasks",
              file=sys.stderr)
    names = {record["task_id"]: record["task_name"] for record in pool}
    for task_id, name in enumerate(LIBERO_GOAL_TASKS):
        names.setdefault(task_id, name)
    ranges = {
        "train": parse_range(args.train_states, "--train-states"),
        "val": parse_range(args.val_states, "--val-states"),
        "test": parse_range(args.test_states, "--test-states"),
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(ranges[a]) & set(ranges[b]):
            raise ValueError(f"{a} and {b} initial-state ranges overlap")
    if args.mode == "task":
        split_tasks = {"train": args.train_tasks, "val": args.val_tasks, "test": args.test_tasks}
        flat = [t for tasks in split_tasks.values() for t in tasks]
        if len(flat) != len(set(flat)):
            raise ValueError("--train-tasks, --val-tasks and --test-tasks must be disjoint")
        unknown = set(flat) - set(names)
        if unknown:
            raise ValueError(f"unknown task IDs {sorted(unknown)}")
    else:
        split_tasks = {split: task_ids for split in ("train", "val", "test")}
    per_task = {"train": args.train_per_task, "val": args.val_per_task, "test": args.test_per_task}
    clean_per_task = {"train": args.clean_train_per_task, "val": args.clean_val_per_task,
                      "test": args.clean_test_per_task}

    by_task = defaultdict(list)
    for record in pool:
        by_task[record["task_id"]].append(record)
    outputs = {"train": [], "val": [], "test": []}
    used = defaultdict(set)
    for task_id in sorted(set().union(*split_tasks.values())):
        ordered = stratified_order(by_task.get(task_id, []), random.Random(rng.random()))
        splits_here = [s for s in ("train", "val", "test") if task_id in split_tasks[s]]
        needed = sum(per_task[s] for s in splits_here)
        if len(ordered) < needed:
            raise ValueError(f"task {task_id} has {len(ordered)} paraphrases; {needed} needed")
        cursor = 0
        for split in splits_here:
            states = state_cycle(ranges[split], random.Random(rng.random()))
            for record in ordered[cursor:cursor + per_task[split]]:
                outputs[split].append(make_case(SUITE, task_id, next(states), "paraphrase", record["instruction"],
                                                args.env_seed, {"para_id": record["para_id"],
                                                                "para_group": record["para_group"]}))
                used[split].add(record["para_id"])
            cursor += per_task[split]
            for index in range(clean_per_task[split]):
                outputs[split].append(make_case(SUITE, task_id, next(states), "clean",
                                                names[task_id].replace("_", " "), args.env_seed,
                                                {"para_id": f"clean{index}", "para_group": "clean"}))
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if used[a] & used[b]:
            raise AssertionError(f"paraphrase reused across {a} and {b}")
    os.makedirs(args.output_dir, exist_ok=True)
    report = {"mode": args.mode, "seed": args.seed, "pool": args.pool, "splits": {}}
    for split, cases in outputs.items():
        ids = [case["case_id"] for case in cases]
        if len(ids) != len(set(ids)):
            raise AssertionError(f"duplicate case IDs in {split}")
        path = os.path.join(args.output_dir, f"{split}.jsonl")
        if os.path.exists(path) and not args.overwrite:
            raise FileExistsError(f"{path} exists; pass --overwrite or choose another --output-dir")
        write_jsonl(path, cases)
        report["splits"][split] = {
            "path": path,
            "cases": len(cases),
            "tasks": sorted({case["task_id"] for case in cases}),
            "categories": dict(Counter(case["category"] for case in cases)),
            "state_range": [ranges[split][0], ranges[split][-1] + 1],
            "paraphrase_groups": len({case["para_group"] for case in cases if case["category"] == "paraphrase"}),
        }
    with open(os.path.join(args.output_dir, "split_report.json"), "w", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    print(json.dumps(report, indent=2))


# ---------------------------------------------------------------------------------------------------------------------
# summarize / audit
# ---------------------------------------------------------------------------------------------------------------------


def wilson(successes, n, z=1.96):
    if n == 0:
        return [None, None]
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return [round(centre - half, 4), round(centre + half, 4)]


def summarize(args):
    cases = {case["case_id"]: case for case in load_cases(args.cases)}
    table = {}
    for spec in args.result:
        if "=" not in spec:
            raise ValueError(f"--result must be NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        records = load_results(path)
        errors = [r["case_id"] for r in records if r.get("status") != "ok"]
        missing = sorted(set(cases) - {r["case_id"] for r in records})
        groups = defaultdict(lambda: [0, 0])
        for record in records:
            if record.get("status") != "ok" or record["case_id"] not in cases:
                continue
            case = cases[record["case_id"]]
            keys = ["overall", f"category={case['category']}"]
            if case["category"] != "clean" and case.get("para_group"):
                keys.append(f"group={case['para_group']}")
            keys.append(f"task={case['task_id']}")
            for key in keys:
                groups[key][0] += int(bool(record["success"]))
                groups[key][1] += 1
        table[name] = {
            "file": path,
            "errors": len(errors),
            "missing_cases": len(missing),
            "groups": {key: {"success": s, "n": n, "rate": round(s / n, 4), "wilson95": wilson(s, n)}
                       for key, (s, n) in sorted(groups.items())},
        }
    text = json.dumps(table, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    keys = ["overall", "category=clean", "category=paraphrase"]
    width = max(len(name) for name in table) + 2
    print("condition".ljust(width) + "".join(key.ljust(26) for key in keys))
    for name, entry in table.items():
        row = name.ljust(width)
        for key in keys:
            group = entry["groups"].get(key)
            row += (f"{group['success']}/{group['n']} ({group['rate']:.1%})" if group else "-").ljust(26)
        if entry["errors"] or entry["missing_cases"]:
            row += f"  [errors={entry['errors']} missing={entry['missing_cases']}]"
        print(row)


def audit(args):
    prompt = Path(args.prompt).read_text(encoding="utf-8").strip() if args.prompt else None
    rows = {}
    for path in args.logs:
        for record in load_results(path):
            result = record.get("result", record)
            candidate = record.get("candidate")
            if prompt is not None and candidate is not None and candidate.strip() != prompt:
                continue
            if result.get("status") != "ok":
                continue
            key = (result["input_instruction"], result["rewritten_instruction"])
            entry = rows.setdefault(key, {"original_instruction": result["original_instruction"],
                                          "input_instruction": key[0], "rewritten_instruction": key[1],
                                          "raw_rewrite": result.get("rewriter_raw_instruction"),
                                          "successes": 0, "episodes": 0, "meaning_preserved": ""})
            entry["successes"] += int(bool(result["success"]))
            entry["episodes"] += 1
    fields = ["original_instruction", "input_instruction", "rewritten_instruction", "raw_rewrite", "successes",
              "episodes", "meaning_preserved"]
    with open(args.output, "w", encoding="utf-8") as output:
        output.write("\t".join(fields) + "\n")
        for entry in sorted(rows.values(), key=lambda e: (e["original_instruction"], e["input_instruction"])):
            output.write("\t".join(str(entry[f] if entry[f] is not None else "").replace("\t", " ")
                                   for f in fields) + "\n")
    print(f"Wrote {len(rows)} distinct rewrites to {args.output}; fill in 'meaning_preserved' (yes/no) by hand.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)

    imp = sub.add_parser("import", help="Verify LIBERO-Para BDDLs against LIBERO-Goal and write a paraphrase pool")
    imp.add_argument("--para-dir", required=True, help="Directory containing LIBERO-Para .bddl files")
    imp.add_argument("--download", action="store_true", help="Download the dataset into --para-dir first")
    imp.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    imp.add_argument("--revision", default="main", help="Dataset revision; pin a commit hash for reproducibility")
    imp.add_argument("--canonical-dir", help="LIBERO-Goal BDDL directory (default: from the installed libero)")
    imp.add_argument("--ignore-sections", nargs="*", default=[], choices=COMPARED_SECTIONS,
                     help="Sections to exclude from the identity check (weakens the 'same goal' guarantee)")
    imp.add_argument("--output", required=True)
    imp.add_argument("--rejected")

    spl = sub.add_parser("split", help="Write disjoint train/val/test case files from a paraphrase pool")
    spl.add_argument("--pool", required=True)
    spl.add_argument("--output-dir", required=True)
    spl.add_argument("--mode", choices=["state", "task"], default="state")
    spl.add_argument("--train-tasks", type=int, nargs="+", default=[0, 1, 2, 5])
    spl.add_argument("--val-tasks", type=int, nargs="+", default=[6, 8])
    spl.add_argument("--test-tasks", type=int, nargs="+", default=[3, 4, 7, 9])
    spl.add_argument("--train-per-task", type=int, default=3)
    spl.add_argument("--val-per-task", type=int, default=4)
    spl.add_argument("--test-per-task", type=int, default=10)
    spl.add_argument("--clean-train-per-task", type=int, default=0)
    spl.add_argument("--clean-val-per-task", type=int, default=0)
    spl.add_argument("--clean-test-per-task", type=int, default=2)
    spl.add_argument("--train-states", type=int, nargs=2, default=[0, 10], metavar=("START", "STOP"))
    spl.add_argument("--val-states", type=int, nargs=2, default=[10, 25], metavar=("START", "STOP"))
    spl.add_argument("--test-states", type=int, nargs=2, default=[25, 50], metavar=("START", "STOP"))
    spl.add_argument("--env-seed", type=int, default=0)
    spl.add_argument("--seed", type=int, default=0)
    spl.add_argument("--overwrite", action="store_true")

    summ = sub.add_parser("summarize", help="Success rates by category, paraphrase group and task")
    summ.add_argument("--cases", required=True)
    summ.add_argument("--result", action="append", required=True, help="NAME=PATH, repeatable")
    summ.add_argument("--output")

    aud = sub.add_parser("audit", help="List distinct rewrites for manual meaning checks")
    aud.add_argument("--logs", nargs="+", required=True, help="Optimizer eval logs or evaluate result files")
    aud.add_argument("--prompt", help="Only rows produced by this frozen prompt (optimizer logs only)")
    aud.add_argument("--output", required=True)

    args = parser.parse_args()
    {"import": import_pool, "split": split_pool, "summarize": summarize, "audit": audit}[args.action](args)


if __name__ == "__main__":
    main()
