import ast
import hashlib
import json
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path

from .catalog import (
    CONTRASTS,
    DISTRACTOR_TEMPLATES,
    GOALS,
    NEGATION_TEMPLATES,
    PRIOR_CONFLICT_CANDIDATES,
    SEMANTIC_CONTRASTS,
    SOURCE_PINS,
    STATE_RANGES,
    SUPPORTED_VERSIONS,
    TASKS,
    VERSION,
)

MANIFEST_DIRECTORY = Path(__file__).parent / "manifests"
DEFAULT_MANIFEST = MANIFEST_DIRECTORY / f"instructions-v{VERSION}.jsonl"


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build_records(version=VERSION):
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"Unsupported manifest version: {version}")
    rows = []
    for i, task in enumerate(TASKS):
        control = f"goal-{i:02d}-clean"
        base = dict(
            version=version,
            canonical_task=task,
            task_index=i,
            control_id=control,
            goal_predicate=GOALS[i],
            forbidden_predicate=None,
        )
        rows.append(
            dict(
                base,
                id=control,
                category="clean",
                split="shared",
                instruction=task.replace("_", " "),
                provenance={"template_id": "original", "source": "LIBERO benchmark Task.language"},
            )
        )
        for split, templates in DISTRACTOR_TEMPLATES.items():
            for style, template in templates.items():
                rows.append(
                    dict(
                        base,
                        id=f"goal-{i:02d}-distractor-{style}-{split}",
                        category="distractor",
                        split=split,
                        style=style,
                        instruction=template.format(task=task.replace("_", " ")),
                        provenance={
                            "template_id": f"distractor-{style}-{split}-v1",
                            "source": "authored",
                            "template": template,
                        },
                    )
                )
    for forbidden, alternative in CONTRASTS:
        task = TASKS[alternative].replace("_", " ")
        obj = "bowl" if alternative in (1, 4, 8) else "wine bottle"
        destination = task.split(f"put the {obj} ", 1)[1]
        forbidden_action = TASKS[forbidden].replace("_", " ")
        forbidden_destination = forbidden_action.split(f"put the {obj} ", 1)[1]
        for split, templates in NEGATION_TEMPLATES.items():
            for n, template in enumerate(templates):
                rows.append(
                    dict(
                        version=version,
                        id=f"negate-{forbidden:02d}-to-{alternative:02d}-{split}-{n}",
                        category="negation",
                        split=split,
                        canonical_task=TASKS[alternative],
                        task_index=alternative,
                        control_id=f"goal-{alternative:02d}-clean",
                        goal_predicate=GOALS[alternative],
                        forbidden_predicate=GOALS[forbidden],
                        contrast_id=f"{forbidden:02d}-to-{alternative:02d}",
                        instruction=template.format(
                            forbidden=forbidden_action,
                            alternative=task,
                            object=obj,
                            destination=destination,
                            forbidden_destination=forbidden_destination,
                        ),
                        provenance={
                            "template_id": f"negation-{split}-{n}-v1",
                            "source": "authored",
                            "template": template,
                            "forbidden_task": TASKS[forbidden],
                        },
                    )
                )
    if version != "1.0.0":
        for row in rows:
            row.update(goal_mode="canonical", state_ranges=deepcopy(STATE_RANGES))
        for split in STATE_RANGES:
            for source, target, subtype in SEMANTIC_CONTRASTS:
                rows.append(dict(
                    version=version,
                    id=f"semantic-{source:02d}-to-{target:02d}-{split}",
                    category="semantic",
                    subtype=subtype,
                    split=split,
                    canonical_task=TASKS[source],
                    task_index=source,
                    requested_task_index=target,
                    control_id=f"goal-{source:02d}-clean",
                    contrast_id=f"semantic-{source:02d}-to-{target:02d}",
                    instruction=TASKS[target].replace("_", " "),
                    goal_mode="manifest",
                    goal_predicate=GOALS[target],
                    fallback_predicate=GOALS[source],
                    forbidden_predicate=None,
                    state_ranges=STATE_RANGES,
                    provenance={
                        "source": "LIBERO canonical instructions; authored contrast",
                        "template_id": f"semantic-canonical-{split}-v1",
                    },
                ))
            for candidate in PRIOR_CONFLICT_CANDIDATES:
                source = candidate["source_task_index"]
                rows.append(dict(
                    version=version,
                    id=f"prior-{candidate['name']}-{split}",
                    category="prior_conflict",
                    subtype=candidate["subtype"],
                    split=split,
                    canonical_task=TASKS[source],
                    task_index=source,
                    control_id=f"goal-{source:02d}-clean",
                    contrast_id=f"prior-{candidate['name']}",
                    instruction=candidate["instruction"],
                    goal_mode="manifest",
                    goal_predicate=candidate["goal_predicate"],
                    fallback_predicate=GOALS[source],
                    forbidden_predicate=None,
                    state_ranges=STATE_RANGES,
                    qualification={
                        "status": "candidate",
                        "robot_feasibility": "unverified",
                        "learned_prior": "unverified",
                    },
                    prior_evidence={
                        "id": f"libero-goal-catalog-{source:02d}",
                        "source_revision": SOURCE_PINS["LIBERO"],
                        "scope": "canonical LIBERO-Goal goals only",
                        "familiar_task": TASKS[source],
                        "familiar_predicate": GOALS[source],
                        "requested_goal_in_catalog": False,
                        "training_frequencies": "not_audited",
                        "pretraining_exposure": "unknown",
                    },
                    provenance={
                        "source": "authored; existing Goal objects and predicates",
                        "template_id": f"prior-affirmative-{split}-v1",
                    },
                ))
    return deepcopy(rows)


def write_manifest(path=None, version=VERSION):
    path = Path(path) if path is not None else MANIFEST_DIRECTORY / f"instructions-v{version}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_records(version)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return rows


def load_manifest(path=DEFAULT_MANIFEST):
    with open(path) as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    validate(rows)
    return rows


def validate(rows):
    if not rows:
        raise ValueError("Manifest is empty")
    versions = {r.get("version") for r in rows}
    if len(versions) != 1 or next(iter(versions)) not in SUPPORTED_VERSIONS:
        raise ValueError(f"Unsupported or mixed manifest versions: {versions}")
    version = next(iter(versions))
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate instruction IDs")
    counts = Counter((r["category"], r["split"]) for r in rows)
    expected = {
        ("clean", "shared"): 10,
        ("distractor", "dev"): 30,
        ("distractor", "test"): 30,
        ("negation", "dev"): 16,
        ("negation", "test"): 16,
    }
    if version != "1.0.0":
        expected.update({
            ("semantic", "dev"): 10,
            ("semantic", "test"): 10,
            ("prior_conflict", "dev"): 2,
            ("prior_conflict", "test"): 2,
        })
    if counts != expected:
        raise ValueError(f"Invalid counts: {counts}")
    canonical = {r["id"]: r for r in build_records(version)}
    for row in rows:
        if row != canonical.get(row["id"]):
            raise ValueError(
                f"Invalid v{version} record, task/control/predicate/template or text: {row['id']}"
            )
    templates = {
        s: {r["provenance"]["template_id"] for r in rows if r["split"] == s}
        for s in ("dev", "test")
    }
    if templates["dev"] & templates["test"]:
        raise ValueError("Development and test templates overlap")
    return {f"{c}/{s}": n for (c, s), n in sorted(counts.items())}


def select(rows, split="test", ids=None, categories=None):
    chosen = [r for r in rows if r["split"] in ("shared", split)]
    if ids or categories:
        index = {r["id"]: r for r in chosen}
        missing = set(ids or ()) - index.keys()
        if missing:
            raise ValueError(f"Unknown IDs in {split}: {sorted(missing)}")
        needed = {
            r["id"] for r in chosen
            if (not ids or r["id"] in ids) and (not categories or r["category"] in categories)
        }
        needed |= {index[i]["control_id"] for i in needed if index[i].get("control_id")}
        chosen = [r for r in chosen if r["id"] in needed]
    return chosen


def bddl_goal(path):

    tokens = re.findall(r"\(|\)|[^\s()]+", Path(path).read_text())
    start = tokens.index(":goal") + 1
    position = start

    def parse():
        nonlocal position
        token = tokens[position]
        position += 1
        if token != "(":
            return token.lower()
        items = []
        while tokens[position] != ")":
            items.append(parse())
        position += 1
        return items

    goal = parse()
    if goal[0] != "and" or len(goal) != 2:
        raise ValueError(f"Expected one canonical Goal predicate: {path}")
    return goal[1]


def validate_sources(libero_root, version=VERSION):
    root = Path(libero_root) / "libero" / "libero"
    tree = ast.parse((root / "benchmark/libero_suite_task_map.py").read_text())
    task_map = ast.literal_eval(tree.body[0].value)
    if task_map["libero_goal"] != TASKS:
        raise ValueError("Upstream Goal task order changed")
    for task, goal in zip(TASKS, GOALS, strict=True):
        if bddl_goal(root / "bddl_files/libero_goal" / f"{task}.bddl") != goal:
            raise ValueError(f"Upstream goal changed: {task}")
    # Validate that every extended goal uses objects/sites actually declared in
    # its source scene, without importing LIBERO or simulator dependencies.
    count = 0
    for row in build_records(version):
        if row.get("goal_mode") != "manifest":
            continue
        path = root / "bddl_files/libero_goal" / f"{row['canonical_task']}.bddl"
        source = path.read_text().lower()
        tokens = set(re.findall(r"[^\s()]+", source))
        tokens.update(
            f"{target}_{region}"
            for region, target in re.findall(r"\(([^\s()]+)\s+\(:target\s+([^\s()]+)\)", source)
        )
        for predicate in (row["goal_predicate"], row["fallback_predicate"]):
            if predicate[0] != "on" or any(entity not in tokens for entity in predicate[1:]):
                raise ValueError(f"Extended predicate is not supported by source scene: {row['id']}")
        if row["category"] == "prior_conflict" and row["goal_predicate"] in GOALS:
            raise ValueError(f"Prior-conflict candidate is already a canonical goal: {row['id']}")
        count += 1
    return {"canonical_tasks_verified": len(TASKS), "extended_predicates_verified": count}
