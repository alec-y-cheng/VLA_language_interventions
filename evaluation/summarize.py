import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .runner import read_episodes

CONDITIONS = ("baseline", "training-data", "inference-time", "feedback")
CATEGORIES = ("clean", "distractor", "negation", "paraphrase", "semantic", "prior_conflict")
CONTRAST_CATEGORIES = ("semantic", "prior_conflict")


def macro(rows, field):
    grouped = defaultdict(list)
    for row in rows:
        if row.get(field) is not None:
            key = (
                row["contrast_id"] if row.get("category") in CONTRAST_CATEGORIES
                else row["canonical_task"]
            )
            grouped[key].append(float(row[field]))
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
        if any(
            row.get(key) != planned.get(key)
            for key in ("subtype", "contrast_id", "requested_task_index")
        ):
            raise ValueError("Result contrast metadata differs from declared plan")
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
    categories = [c for c in CATEGORIES if any(p["category"] == c for p in plan.values())]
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
            pairs.append(dict(
                row, degradation=float(control["success"]) - float(row["success"]),
                both_success=bool(control["success"] and row["success"]),
            ))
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
            fallback_ever_rate=macro(valid_rows, "fallback_ever")
            if category in CONTRAST_CATEGORIES else None,
            fallback_only_rate=macro(valid_rows, "fallback_only")
            if category in CONTRAST_CATEGORIES else None,
            neither_rate=macro(valid_rows, "neither_completed")
            if category in CONTRAST_CATEGORIES else None,
            paired_both_success_rate=macro(pairs, "both_success")
            if category in CONTRAST_CATEGORIES else None,
            prior_status="candidate; feasibility and learned prior unverified"
            if category == "prior_conflict" else None,
            paired_episodes=len(pairs),
            unavailable_controls=unavailable,
            state_mismatches=mismatched,
            control_conditioned_failure_rate=macro(conditional, "conditional_failure"),
            control_success_pairs=len(conditional),
            baseline_delta=None,
            neutral_delta=None,
        )
        if category not in ("clean", "paraphrase") and (unavailable or len(pairs) != len(planned)):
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


def contrast_reports(metadata, episodes, group_field):
    """Report every planned contrast/subtype, including missing/error cases."""
    plan = metadata["identity"]["plan"]
    config = metadata["identity"]["config"]
    controls = {
        (r["instruction_id"], r["state_index"]): r for r in episodes
        if r["category"] == "clean" and valid(r)
    }
    results = []
    groups = sorted({
        (p["category"], p[group_field]) for p in plan if p["category"] in CONTRAST_CATEGORIES
    })
    for category, group in groups:
        planned = [p for p in plan if p["category"] == category and p[group_field] == group]
        ids = {p["episode_id"] for p in planned}
        recorded = [r for r in episodes if r["episode_id"] in ids]
        rows = [r for r in recorded if valid(r)]
        pairs = []
        conditional = []
        for row in rows:
            control = controls.get((row["control_id"], row["state_index"]))
            if control and paired(row, control):
                pairs.append(dict(row, both_success=bool(control["success"] and row["success"])))
                if control["success"]:
                    conditional.append(dict(row, conditional_failure=not row["success"]))
        results.append(dict(
            condition=config["condition"], arm=config.get("arm", "default"),
            category=category, **{group_field: group},
            status="complete" if len(rows) == len(planned) == len(pairs) else "incomplete",
            planned=len(planned), valid=len(rows),
            missing=len(planned) - len(recorded), infrastructure_errors=len(recorded) - len(rows),
            paired_episodes=len(pairs), control_success_pairs=len(conditional),
            success_rate=macro(rows, "success"),
            fallback_ever_rate=macro(rows, "fallback_ever"),
            fallback_only_rate=macro(rows, "fallback_only"),
            neither_rate=macro(rows, "neither_completed"),
            paired_both_success_rate=macro(pairs, "both_success"),
            control_conditioned_failure_rate=macro(conditional, "conditional_failure"),
            prior_status="candidate; feasibility and learned prior unverified"
            if category == "prior_conflict" else None,
        ))
    return results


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
    contrasts = []
    subtypes = []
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
        contrasts.extend(contrast_reports(meta, rows, "contrast_id"))
        subtypes.extend(contrast_reports(meta, rows, "subtype"))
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
    categories = [c for c in CATEGORIES if any(row["category"] == c for row in summaries)]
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
    write_csv("per_contrast.csv", contrasts)
    write_csv("per_subtype.csv", subtypes)

    def percent(value):
        return "—" if value is None else f"{100 * value:.1f}%"

    lines = [
        "# Language robustness comparison",
        "",
        "Rates are task-macro averages, except semantic/prior-conflict rates which average directed contrasts equally. Errors are excluded from behavioral rates and counted separately. Missing data do not count as failures.",
        "",
        "| Condition | Arm | Category | Status | Valid / planned | Errors | Success | Failure | Forbidden | Distractor degradation | Control-conditioned failure | Delta vs baseline | Delta vs neutral | Fallback ever | Fallback only | Neither | Both instructions correct |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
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
                "fallback_ever_rate",
                "fallback_only_rate",
                "neither_rate",
                "paired_both_success_rate",
            )
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines += [
        "",
        "Distractor degradation is paired clean success minus distractor success (percentage points); positive means worse. Baseline delta is condition success minus baseline success. Control-conditioned failure requires a successful affirmative control. Para cases report completion without assuming an available clean control. See CSV for task counts, denominators and state mismatches.",
        "Fallback ever records familiar-goal visits; fallback only means that goal holds at termination without requested-goal completion. Neither means neither requested completion nor terminal fallback. A fallback visit does not invalidate later requested-goal success. Both-instructions-correct rates require successful control and changed-instruction episodes on the same start.",
        "Prior-conflict rows are candidates: physical feasibility, training frequencies and learned-prior conflict remain unverified. Canonical-catalog absence is not proof of absence from pretraining. See per_contrast.csv and per_subtype.csv for scoped results.",
        "",
    ]
    lines += [f"- {note}" for note in notes]
    (output / "comparison.md").write_text("\n".join(lines) + "\n")
    (output / "summary.json").write_text(
        json.dumps({"results": summaries, "notes": notes}, indent=2) + "\n"
    )
    return summaries
