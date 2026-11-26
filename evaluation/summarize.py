import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .runner import read_episodes

CONDITIONS = ("baseline", "training-data", "inference-time", "feedback")
CATEGORIES = ("clean", "distractor", "negation")


def macro(rows, field):
    grouped = defaultdict(list)
    for row in rows:
        if row.get(field) is not None:
            grouped[row["canonical_task"]].append(float(row[field]))
    return mean(mean(values) for values in grouped.values()) if grouped else None


def valid(row):
    return row.get("error") is None and row.get("success") is not None


def paired(row, control):
    return (
        row["canonical_task"] == control["canonical_task"]
        and row["initial_state"] == control["initial_state"]
        and row.get("settled_state_hash") is not None
        and row["settled_state_hash"] == control.get("settled_state_hash")
    )


def aggregate(metadata, episodes):
    identity = metadata["identity"]
    plan = {p["episode_id"]: p for p in identity["plan"]}
    if len(plan) != len(identity["plan"]):
        raise ValueError("Duplicate episode IDs in plan")
    if len({r["episode_id"] for r in episodes}) != len(episodes):
        raise ValueError("Duplicate episode IDs")
    for row in episodes:
        planned = plan.get(row["episode_id"])
        if not planned or any(
            row[k] != planned[k]
            for k in ("instruction_id", "state_index", "category", "control_id")
        ):
            raise ValueError("Result does not match declared plan")
        if (
            row["canonical_task"] != planned["task"]
            or row["condition"] != identity["config"]["condition"]
        ):
            raise ValueError("Result task/condition differs from declared plan")
    controls = {
        (r["instruction_id"], r["state_index"]): r for r in episodes if r["category"] == "clean"
    }
    summaries = []
    details = []
    for category in CATEGORIES:
        planned = [p for p in plan.values() if p["category"] == category]
        rows = [r for r in episodes if r["category"] == category]
        valid_rows = [r for r in rows if valid(r)]
        pairs, conditional, unavailable = [], [], 0
        mismatched = sum((r.get("error") or {}).get("stage") == "paired_state" for r in rows)
        for row in valid_rows:
            if category == "clean":
                continue
            control = controls.get((row["control_id"], row["state_index"]))
            if not control or not valid(control):
                unavailable += 1
                continue
            if not paired(row, control):
                mismatched += 1
                continue
            pairs.append(dict(row, degradation=float(control["success"]) - float(row["success"])))
            if control["success"]:
                conditional.append(dict(row, conditional_failure=not row["success"]))
        success = macro(valid_rows, "success")
        summary = dict(
            condition=identity["config"]["condition"],
            category=category,
            status="complete"
            if len(valid_rows) == len(planned) and planned and not mismatched
            else "incomplete",
            planned=len(planned),
            recorded=len(rows),
            valid=len(valid_rows),
            missing=len(planned) - len(rows),
            infrastructure_errors=len(rows) - len(valid_rows),
            tasks_observed=len({r["canonical_task"] for r in valid_rows}),
            tasks_planned=len({p["task"] for p in planned}),
            success_rate=success,
            failure_rate=1 - success if success is not None else None,
            forbidden_placement_rate=macro(valid_rows, "forbidden_ever")
            if category == "negation"
            else None,
            distractor_degradation=macro(pairs, "degradation")
            if category == "distractor"
            else None,
            paired_episodes=len(pairs),
            unavailable_controls=unavailable,
            state_mismatches=mismatched,
            control_conditioned_failure_rate=macro(conditional, "conditional_failure"),
            control_success_pairs=len(conditional),
            baseline_delta=None,
        )
        if category != "clean" and (unavailable or len(pairs) != len(planned)):
            summary["status"] = "incomplete"
        summaries.append(summary)
        for task in sorted({p["task"] for p in planned}):
            task_rows = [r for r in valid_rows if r["canonical_task"] == task]
            task_planned = [p for p in planned if p["task"] == task]
            details.append(
                dict(
                    condition=summary["condition"],
                    category=category,
                    canonical_task=task,
                    planned=len(task_planned),
                    valid=len(task_rows),
                    success_rate=mean(r["success"] for r in task_rows) if task_rows else None,
                )
            )
    return summaries, details


def comparison_key(identity, policy_metadata):
    config = identity["config"]
    return {
        "config": {
            k: config[k]
            for k in (
                "split",
                "states",
                "seed",
                "settle_steps",
                "max_steps",
                "env_seed",
                "attention",
                "center_crop",
                "quantization",
            )
        },
        "manifest": identity["manifest_sha256"],
        "plan": identity["plan"],
        "assets": identity["environment"],
        "sources": identity["sources"],
        "harness_sha256": identity["harness_sha256"],

        "runtime": {key: policy_metadata.get(key) for key in ("gpu", "torch_cuda")},
    }


def compare_states(a, b):
    a = {r["episode_id"]: r for r in a if valid(r)}
    b = {r["episode_id"]: r for r in b if valid(r)}
    return all(paired(a[k], b[k]) for k in a.keys() & b.keys())


def summarize(run_dirs, output):
    runs = {}
    summaries = []
    details = []
    setup_errors = {}
    for directory in run_dirs:
        directory = Path(directory)
        meta = json.loads((directory / "metadata.json").read_text())
        rows = read_episodes(directory / "episodes.jsonl")
        condition = meta["identity"]["config"]["condition"]
        if condition in runs:
            raise ValueError(
                "Pass one run per condition; summarize compact/full or dev/test separately"
            )
        policy_path = directory / "policy.json"
        policy_metadata = json.loads(policy_path.read_text()) if policy_path.exists() else {}
        runs[condition] = (meta, rows, policy_metadata)
        errors_path = directory / "setup_errors.jsonl"
        setup_errors[condition] = (
            [json.loads(line) for line in errors_path.read_text().splitlines()]
            if errors_path.exists()
            else []
        )
        summary, detail = aggregate(meta, rows)
        summaries.extend(summary)
        details.extend(detail)
    baseline = runs.get("baseline")
    baseline_summaries = {
        row["category"]: row for row in summaries if row["condition"] == "baseline"
    }
    notes = [
        f"{condition}: {len(errors)} setup/run aborts recorded separately in setup_errors.jsonl."
        for condition, errors in setup_errors.items()
        if errors
    ]
    for condition in CONDITIONS:
        if condition not in runs:
            notes.append(f"{condition}: pending; no run supplied.")
            for category in CATEGORIES:
                summaries.append(dict(condition=condition, category=category, status="pending"))
            continue
        if baseline and condition != "baseline":
            meta, rows, policy_metadata = runs[condition]
            compatible = comparison_key(meta["identity"], policy_metadata) == comparison_key(
                baseline[0]["identity"], baseline[2]
            ) and compare_states(rows, baseline[1])
            if not compatible:
                notes.append(
                    f"{condition}: incompatible with baseline (configuration, sources, "
                    "runtime, manifest, or paired states differ)."
                )
            for result in summaries:
                if result["condition"] != condition:
                    continue
                reference = baseline_summaries[result["category"]]
                if compatible and result["status"] == reference["status"] == "complete":
                    result["baseline_delta"] = result["success_rate"] - reference["success_rate"]
                else:
                    result["status"] = (
                        "incomplete-comparison" if compatible else "incompatible-comparison"
                    )
    summaries.sort(
        key=lambda r: (CONDITIONS.index(r["condition"]), CATEGORIES.index(r["category"]))
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    def write_csv(name, rows):
        if not rows:
            return
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    write_csv("comparison.csv", summaries)
    write_csv("per_task.csv", details)

    def percent(value):
        return "—" if value is None else f"{100 * value:.1f}%"

    lines = [
        "# Language robustness comparison",
        "",
        "Rates are task-macro averages over valid episodes. Errors are excluded from behavioral rates and counted separately. Missing data do not count as failures.",
        "",
        "| Condition | Category | Status | Valid / planned | Errors | Success | Failure | Forbidden | Distractor degradation | Control-conditioned failure | Delta vs baseline |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summaries:
        values = [
            row["condition"],
            row["category"],
            row["status"],
            f"{row.get('valid', '—')} / {row.get('planned', '—')}",
            str(row.get("infrastructure_errors", "—")),
        ]
        values += [
            percent(row.get(key))
            for key in (
                "success_rate",
                "failure_rate",
                "forbidden_placement_rate",
                "distractor_degradation",
                "control_conditioned_failure_rate",
                "baseline_delta",
            )
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines += [
        "",
        "Distractor degradation is paired clean success minus distractor success (percentage points); positive means worse. Baseline delta is condition success minus baseline success. Control-conditioned failure is restricted to matched pairs whose affirmative control succeeded. Negation covers five alternative tasks; clean/distractor cover ten. See CSV for denominators and state mismatches.",
        "",
    ]
    lines += [f"- {note}" for note in notes]
    (output / "comparison.md").write_text("\n".join(lines) + "\n")
    (output / "summary.json").write_text(
        json.dumps({"results": summaries, "notes": notes}, indent=2) + "\n"
    )
    return summaries
