import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .runner import read_episodes

CONDITIONS = ("baseline", "training-data", "inference-time", "feedback")
CATEGORIES = ("clean", "distractor", "negation", "paraphrase")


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
            or row.get("arm", "default") != identity["config"].get("arm", "default")
        ):
            raise ValueError("Result task/condition differs from declared plan")
    controls = {
        (r["instruction_id"], r["state_index"]): r for r in episodes if r["category"] == "clean"
    }
    summaries = []
    details = []
    categories = CATEGORIES if any(p["category"] == "paraphrase" for p in plan.values()) else CATEGORIES[:3]
    for category in categories:
        planned = [p for p in plan.values() if p["category"] == category]
        rows = [r for r in episodes if r["category"] == category]
        valid_rows = [r for r in rows if valid(r)]
        pairs, conditional, unavailable = [], [], 0
        mismatched = sum((r.get("error") or {}).get("stage") == "paired_state" for r in rows)
        for row in valid_rows:
            if category in ("clean", "paraphrase"):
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
            arm=identity["config"].get("arm", "default"),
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
            neutral_delta=None,
        )
        if category in ("distractor", "negation") and (unavailable or len(pairs) != len(planned)):
            summary["status"] = "incomplete"
        summaries.append(summary)
        for task in sorted({p["task"] for p in planned}):
            task_rows = [r for r in valid_rows if r["canonical_task"] == task]
            task_planned = [p for p in planned if p["task"] == task]
            details.append(
                dict(
                    condition=summary["condition"],
                    arm=summary["arm"],
                    category=category,
                    canonical_task=task,
                    planned=len(task_planned),
                    valid=len(task_rows),
                    success_rate=mean(r["success"] for r in task_rows) if task_rows else None,
                )
            )
    return summaries, details


def comparison_key(identity, policy_metadata):
    config = {"state_start": 0, "seed_mode": "per-state", **identity["config"]}
    return {
        "config": {
            k: config[k]
            for k in (
                "split",
                "states",
                "state_start",
                "seed_mode",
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
        "records": identity.get("records_sha256"),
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


def paired_changes(rows, controls, category, prefix):
    reference = {r["episode_id"]: r for r in controls if valid(r)}
    pairs = [
        (reference[r["episode_id"]], r) for r in rows
        if r["category"] == category and valid(r) and r["episode_id"] in reference
        and paired(r, reference[r["episode_id"]])
    ]
    return {
        f"{prefix}_pairs": len(pairs),
        f"{prefix}_recoveries": sum(not a["success"] and b["success"] for a, b in pairs),
        f"{prefix}_regressions": sum(a["success"] and not b["success"] for a, b in pairs),
    }


def summarize(run_dirs, output):
    runs = {}
    summaries = []
    details = []
    setup_errors = {}
    for directory in run_dirs:
        directory = Path(directory)
        meta = json.loads((directory / "metadata.json").read_text())
        rows = read_episodes(directory / "episodes.jsonl")
        config = meta["identity"]["config"]
        condition = config["condition"]
        arm = config.get("arm", "default")
        name = condition if arm == "default" else f"{condition}/{arm}"
        if name in runs:
            raise ValueError(
                "Pass one run per condition and arm; summarize dev/test separately"
            )
        policy_path = directory / "policy.json"
        policy_metadata = json.loads(policy_path.read_text()) if policy_path.exists() else {}
        runs[name] = (meta, rows, policy_metadata)
        errors_path = directory / "setup_errors.jsonl"
        setup_errors[name] = (
            [json.loads(line) for line in errors_path.read_text().splitlines()]
            if errors_path.exists()
            else []
        )
        summary, detail = aggregate(meta, rows)
        summaries.extend(summary)
        details.extend(detail)
    baseline = runs.get("baseline")
    baseline_summaries = {
        row["category"]: row for row in summaries
        if row["condition"] == "baseline" and row["arm"] == "default"
    }
    notes = [
        f"{condition}: {len(errors)} setup/run aborts recorded separately in setup_errors.jsonl."
        for condition, errors in setup_errors.items()
        if errors
    ]
    categories = CATEGORIES if any(row["category"] == "paraphrase" for row in summaries) else CATEGORIES[:3]
    for name in dict.fromkeys((*CONDITIONS, *runs)):
        condition, _, arm = name.partition("/")
        arm = arm or "default"
        if name not in runs:
            if any(key.startswith(condition + "/") for key in runs):
                continue
            notes.append(f"{condition}: pending; no run supplied.")
            for category in categories:
                summaries.append(dict(condition=condition, arm=arm, category=category, status="pending"))
            continue
        if baseline and name != "baseline":
            meta, rows, policy_metadata = runs[name]
            compatible = comparison_key(meta["identity"], policy_metadata) == comparison_key(
                baseline[0]["identity"], baseline[2]
            ) and compare_states(rows, baseline[1])
            if not compatible:
                notes.append(
                    f"{name}: incompatible with baseline (configuration, sources, "
                    "runtime, manifest, or paired states differ)."
                )
            for result in summaries:
                if result["condition"] != condition or result["arm"] != arm:
                    continue
                reference = baseline_summaries.get(result["category"])
                if compatible and reference and result["status"] == reference["status"] == "complete":
                    result["baseline_delta"] = result["success_rate"] - reference["success_rate"]
                    result.update(paired_changes(rows, baseline[1], result["category"], "baseline"))
                else:
                    result["status"] = (
                        "incomplete-comparison" if compatible else "incompatible-comparison"
                    )
    for name, (meta, rows, policy_metadata) in runs.items():
        if not name.endswith("_lesson"):
            continue
        control_name = name.removesuffix("_lesson") + "_neutral"
        if control_name not in runs:
            continue
        control_meta, control_rows, control_policy = runs[control_name]
        compatible = comparison_key(meta["identity"], policy_metadata) == comparison_key(
            control_meta["identity"], control_policy
        ) and compare_states(rows, control_rows)
        for result in summaries:
            if result["condition"] + "/" + result["arm"] != name:
                continue
            control = next(row for row in summaries if row["category"] == result["category"]
                           and row["condition"] + "/" + row["arm"] == control_name)
            if compatible and result["status"] == control["status"] == "complete":
                result["neutral_delta"] = result["success_rate"] - control["success_rate"]
                result.update(paired_changes(rows, control_rows, result["category"], "neutral"))
    summaries.sort(
        key=lambda r: (CONDITIONS.index(r["condition"]), r["arm"], CATEGORIES.index(r["category"]))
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
        "| Condition | Arm | Category | Status | Valid / planned | Errors | Success | Failure | Forbidden | Distractor degradation | Control-conditioned failure | Delta vs baseline | Delta vs neutral |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summaries:
        values = [
            row["condition"],
            row["arm"],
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
                "neutral_delta",
            )
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines += [
        "",
        "Distractor degradation is paired clean success minus distractor success (percentage points); positive means worse. Baseline delta is condition success minus baseline success. Control-conditioned failure requires a successful affirmative control. Para cases report completion without assuming an available clean control. See CSV for task counts, denominators and state mismatches.",
        "",
    ]
    lines += [f"- {note}" for note in notes]
    (output / "comparison.md").write_text("\n".join(lines) + "\n")
    (output / "summary.json").write_text(
        json.dumps({"results": summaries, "notes": notes}, indent=2) + "\n"
    )
    return summaries
