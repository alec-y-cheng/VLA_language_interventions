"""Freeze, run, and summarize the held-out OpenVLA comparison grid."""
import argparse
from itertools import groupby
from pathlib import Path

from feedback_intervention.common import ARTIFACTS, ROOT, SEED, digest, freeze, read_json, validate_cases
from feedback_intervention.evaluate import (
    comparisons, policy_prompt, processor_for_prompt, separated_context_prompt, stage_index, with_context,
)
from feedback_intervention.lessons.run import ARMS as LESSON_ARMS
from feedback_intervention.simulator import image_hash, reset, runtime
from feedback_intervention.workflow.run import CONDITIONS as WORKFLOWS
from training_data_intervention.cross_evaluation.run import (
    ADAPTERS, ALTERNATES, CONFIG, FROZEN, NOTES, TRAINING,
    alternate_paths, policy_action, reset_alternate, verified_adapter,
)
from training_data_intervention.variable_context.noise_only.prepare import prefix_prompt


MODELS = {FROZEN: None, **ADAPTERS, "paraphrase": TRAINING / "paraphrase/matched_v1"}
STATE_GROUPS = tuple(range(state, state + 5) for state in range(20, 50, 5))
NOTE_CONDITIONS = ("noise_prefix", "noise_suffix")
ARCHIVED_CONDITIONS = {
    "baseline": ("baseline",),
    "lessons": tuple(f"{arm}_{kind}" for arm in LESSON_ARMS for kind in ("lesson", "neutral")),
    "workflow": WORKFLOWS,
}


def resolution_inputs():
    from scripts.run_stage_a import git_revision

    return {
        "config": read_json(CONFIG),
        "source_revisions": {name: git_revision(ROOT / "external" / name) for name in ("openvla", "LIBERO")},
        "simulator_sha256": digest(ROOT / "feedback_intervention/simulator.py"),
    }


def archive_for_suite(suite, expected):
    manifest = ARTIFACTS / "cases" / f"final_{suite}.json"
    doc = read_json(manifest)
    if (doc["suite"], doc["split"]) != (suite, "final"):
        raise ValueError(f"Wrong held-out manifest in {manifest}.")
    cases = sorted(validate_cases(doc), key=lambda case: (case["task_id"], case["state_id"]))
    folder = ARTIFACTS / f"final_{suite}"
    signatures = {}
    for mode, conditions in ARCHIVED_CONDITIONS.items():
        source = folder / mode
        inputs = read_json(source / "inputs.json")
        expected_keys = {**expected, "cases_sha256": digest(manifest),
                         "prompt_formatter": "separated_context_prompt" if mode == "lessons" else "policy_prompt"}
        if any(inputs[key] != value for key, value in expected_keys.items()):
            raise ValueError(f"Archived evaluation settings differ in {source}.")
        if set(inputs["selected_case_ids"]) != {case["id"] for case in cases}:
            raise ValueError(f"Archived case IDs differ in {source}.")
        summary = read_json(source / "summary.json")["metrics"]
        if any(summary[condition]["episodes"] != len(cases) for condition in conditions):
            raise ValueError(f"Incomplete archived rollouts in {source}.")
        if mode != "baseline":
            generated = ARTIFACTS / "lessons.json" if mode == "lessons" else folder / "plans.json"
            if inputs["generated"]["sha256"] != digest(generated):
                raise ValueError(f"Archived generation inputs differ in {source}.")
        signatures[mode] = summary
    cases_with_variants = []
    for index, case in enumerate(cases):
        starter = None
        variants = []
        for mode, conditions in ARCHIVED_CONDITIONS.items():
            formatter = separated_context_prompt if mode == "lessons" else policy_prompt
            for condition in conditions:
                path = folder / mode / "episodes" / f"{case['id']}_{condition}.json"
                row = read_json(path)
                if any(row[key] != case[key] for key in ("id", "task_id", "state_id", "instruction")):
                    raise ValueError(f"Archived rollout case differs in {path}.")
                if row["condition"] != condition or row["policy_prompts"] != list(map(formatter, row["commands"])):
                    raise ValueError(f"Archived condition or policy prompt differs in {path}.")
                if mode == "baseline":
                    starter = row["initial_image_sha256"]
                    if row["commands"] != [case["instruction"]]:
                        raise ValueError(f"Archived plain instruction differs in {path}.")
                if starter != row["initial_image_sha256"]:
                    raise ValueError(f"Archived initial frame differs in {path}.")
                variants.append({
                    "condition": condition, "commands": row["commands"], "policy_prompts": row["policy_prompts"],
                    "archive": {"success": row["success"], "executed_steps": row["executed_steps"],
                                "source": str(path.relative_to(ROOT))},
                })

        command = case["instruction"]
        note = NOTES[index % len(NOTES)]
        variants.extend((
            {"condition": "noise_prefix", "commands": [command], "policy_prompts": [prefix_prompt(command, note)]},
            {"condition": "noise_suffix", "commands": [command],
             "policy_prompts": [separated_context_prompt(with_context(command, note))]},
        ))
        cases_with_variants.append({"id": case["id"], "task_id": case["task_id"], "state_id": case["state_id"],
                                    "suite": suite, "initial_image_sha256": starter, "variants": variants})
    for mode, conditions in ARCHIVED_CONDITIONS.items():
        for condition in conditions:
            successes = sum(variant["archive"]["success"] for case in cases_with_variants
                            for variant in case["variants"] if variant["condition"] == condition)
            if successes != signatures[mode][condition]["successes"]:
                raise ValueError(f"Archived {suite} {condition} records disagree with their summary.")
    return cases_with_variants


def prepare(output):
    expected = resolution_inputs()
    model_inputs = {FROZEN: {"adapter": None}}
    for name, root in MODELS.items():
        if root is not None:
            directory, _ = verified_adapter(name, root)
            model_inputs[name] = {"adapter": str(directory),
                                  "weights_sha256": digest(directory / "adapter_model.safetensors"),
                                  "config_sha256": digest(directory / "adapter_config.json"), "optimizer_step": 4200}
    goal, para = (archive_for_suite(suite, expected) for suite in ("goal", "para"))
    for a, b in zip(goal, para):
        keys = ("task_id", "state_id", "initial_image_sha256")
        if any(a[key] != b[key] for key in keys):
            raise ValueError("Goal and Para initial states or images differ.")
    alternate = [
        {**case, "suite": "alternate",
         "variants": [{"condition": name, "commands": [instruction], "policy_prompts": [policy_prompt(instruction)]}
                      for name, (instruction, *_) in ALTERNATES.items()]}
        for case in goal if case["task_id"] == 6
    ]
    cases = goal + para + alternate
    jobs = [{"model": model, "states": list(states)} for model in MODELS for states in STATE_GROUPS]
    total = sum(len(case["variants"]) for case in cases)
    archived = sum("archive" in variant for case in cases for variant in case["variants"])
    if (len(goal), len(para), len(alternate), total, archived) != (90, 90, 30, 2040, 1620):
        raise ValueError(f"Unexpected held-out coverage {(len(goal), len(para), len(alternate), total, archived)}.")
    protocol = {
        **expected, "runner_sha256": digest(__file__),
        "feedback_evaluator_sha256": digest(ROOT / "feedback_intervention/evaluate.py"),
        "alternate_goals": read_json(TRAINING / "validation/matched_v1/canonical_only/inputs.json")["shared"]["alternate_goals"],
        "models": model_inputs, "cases": cases, "jobs": jobs,
        "rollouts_per_model": total, "archived_frozen_rollouts": archived,
    }
    freeze(output / "protocol.json", protocol)
    print(f"Prepared {len(jobs)} shards, {total} rows per model and {len(MODELS) * total - archived} new rollouts.")


def episode_path(output, model, case, condition):
    return output / model / "episodes" / f"{case['id']}_{condition}.json"


def run_episode(cfg, suite, libero, robot, model, processor, alternates, case, variant):
    condition = variant["condition"]
    if case["suite"] == "alternate":
        env, obs = reset_alternate(cfg, suite, robot, alternates[condition], case["state_id"])
    else:
        env, _, obs = reset(cfg, suite, libero, robot, case["task_id"], case["state_id"], SEED)
    try:
        size = robot.get_image_resize_size(cfg)
        frame = libero.get_libero_image(obs, size)
        initial_hash = image_hash(frame)
        if initial_hash != case["initial_image_sha256"]:
            raise ValueError(f"Start image differs for {case['id']} {condition}.")
        commands, prompts = variant["commands"], variant["policy_prompts"]
        processors = [processor_for_prompt(processor, command, prompt) for command, prompt in zip(commands, prompts)]
        for step in range(cfg.max_steps):
            stage = stage_index(step, len(commands), cfg.max_steps)
            action = policy_action(cfg, model, robot, frame, commands[stage], processors[stage])
            action = robot.invert_gripper_action(robot.normalize_gripper_action(action, binarize=True))
            obs, _, done, _ = env.step(action.tolist())
            if done:
                break
            if step + 1 < cfg.max_steps:
                frame = libero.get_libero_image(obs, size)
        row = {"id": case["id"], "suite": case["suite"], "task_id": case["task_id"], "condition": condition,
               "initial_image_sha256": initial_hash, "success": bool(done), "executed_steps": step + 1}
        if case["suite"] == "alternate":
            from training_data_intervention.counterfactual.preflight import PLATE

            _, obj, fallback, distractor = ALTERNATES[condition]
            row["wrong_destination"] = bool(env.env._eval_predicate(["on", obj, fallback]))
            row["wrong_object_on_plate"] = bool(env.env._eval_predicate(["on", distractor, PLATE]))
        return row
    finally:
        env.close()


def run_shard(output, shard):
    import torch

    from scripts.run_stage_a import load_openvla

    protocol_path = output / "protocol.json"
    protocol = read_json(protocol_path)
    fingerprint = digest(protocol_path)
    current = {**resolution_inputs(), "runner_sha256": digest(__file__),
               "feedback_evaluator_sha256": digest(ROOT / "feedback_intervention/evaluate.py")}
    if any(protocol[key] != value for key, value in current.items()):
        raise ValueError("Held-out evaluation code or simulator settings have changed.")
    job = protocol["jobs"][shard]
    name = job["model"]
    pending = [(case, variant) for case in protocol["cases"] if case["state_id"] in job["states"]
               for variant in case["variants"] if name != FROZEN or "archive" not in variant]
    paths = [episode_path(output, name, case, variant["condition"]) for case, variant in pending]
    missing = []
    for (case, variant), path in zip(pending, paths):
        if path.exists():
            row = read_json(path)
            if row["protocol_sha256"] != fingerprint or row["model"] != name:
                raise ValueError(f"Resume output belongs to a different protocol or model at {path}.")
        else:
            missing.append((case, variant, path))
    if missing:
        cfg, suite, libero, robot = runtime()
        alternates = alternate_paths(suite)
        if {key: digest(path) for key, path in alternates.items()} != protocol["alternate_goals"]:
            raise ValueError("Alternate goal definitions have changed.")
        base, processor = load_openvla(cfg)
        model = base.eval()
        if name != FROZEN:
            from peft import PeftModel

            info = protocol["models"][name]
            directory = Path(info["adapter"])
            if (digest(directory / "adapter_model.safetensors"), digest(directory / "adapter_config.json")) != (
                info["weights_sha256"], info["config_sha256"],
            ):
                raise ValueError(f"Adapter changed after freezing the protocol for {name}.")
            model = PeftModel.from_pretrained(base, directory).eval()
            if "default" not in model.active_adapters:
                raise ValueError(f"The adapter for {name} is inactive.")
        cfg.unnorm_key = cfg.task_suite_name
        if cfg.unnorm_key not in model.norm_stats:
            cfg.unnorm_key += "_no_noops"
        if cfg.unnorm_key not in model.norm_stats:
            raise ValueError("Missing action normalization for LIBERO-Goal.")
        print(f"{name} states {job['states']}: {len(missing)} pending rollout records", flush=True)
        with torch.inference_mode():
            for case, variant, path in missing:
                row = run_episode(cfg, suite, libero, robot, model, processor, alternates, case, variant)
                freeze(path, {**row, "model": name, "protocol_sha256": fingerprint})
                print(f"{name} {case['id']} {variant['condition']}: {row['success']} ({row['executed_steps']} steps)",
                      flush=True)
    freeze(output / "shards" / f"{shard:02d}.json",
           {**job, "protocol_sha256": fingerprint, "completed_new_rollouts": len(paths)})


def summarize(output):
    protocol_path = output / "protocol.json"
    protocol = read_json(protocol_path)
    fingerprint = digest(protocol_path)
    for shard, job in enumerate(protocol["jobs"]):
        marker = read_json(output / "shards" / f"{shard:02d}.json")
        if marker["protocol_sha256"] != fingerprint or any(marker[key] != job[key] for key in job):
            raise ValueError(f"Shard {shard} belongs to a different protocol.")
    rows = []
    for name in protocol["models"]:
        for case in protocol["cases"]:
            for variant in case["variants"]:
                condition = variant["condition"]
                if name == FROZEN and "archive" in variant:
                    row = {**variant["archive"], "id": case["id"], "task_id": case["task_id"],
                           "initial_image_sha256": case["initial_image_sha256"]}
                else:
                    row = read_json(episode_path(output, name, case, condition))
                    if (row["model"], row["protocol_sha256"], row["id"], row["condition"], row["initial_image_sha256"]) != (
                        name, fingerprint, case["id"], condition, case["initial_image_sha256"],
                    ):
                        raise ValueError(f"Rollout metadata differs for {name} {case['id']} {condition}.")
                rows.append({**row, "condition": f"{name}.{case['suite']}.{condition}"})
    if len(rows) != len(protocol["models"]) * protocol["rollouts_per_model"]:
        raise ValueError("The completed grid has an unexpected number of records.")
    pairs = []
    suite_conditions = {
        **{suite: [c for conditions in ARCHIVED_CONDITIONS.values() for c in conditions] + list(NOTE_CONDITIONS)
           for suite in ("goal", "para")},
        "alternate": list(ALTERNATES),
    }
    for name in protocol["models"]:
        for suite, conditions in suite_conditions.items():
            prefix = f"{name}.{suite}"
            for condition in conditions:
                for control in (FROZEN, "canonical_only"):
                    if name != control and (name != FROZEN or control != "canonical_only"):
                        pairs.append((f"{control}.{suite}.{condition}", f"{prefix}.{condition}"))
                if suite != "alternate" and condition != "baseline":
                    pairs.append((f"{prefix}.baseline", f"{prefix}.{condition}"))
            if suite != "alternate":
                pairs.extend((f"{prefix}.{arm}_neutral", f"{prefix}.{arm}_lesson") for arm in LESSON_ARMS)
                pairs.append((f"{prefix}.{WORKFLOWS[0]}", f"{prefix}.{WORKFLOWS[1]}"))
    combined = comparisons(rows, pairs)
    sorted_rows = sorted(rows, key=lambda row: row["task_id"])
    combined["by_task"] = {str(task): comparisons(list(task_rows), pairs)
                           for task, task_rows in groupby(sorted_rows, key=lambda row: row["task_id"])}
    combined["alternate_fallbacks"] = {
        condition: {field: sum(row[field] for row in rows if row["condition"] == condition)
                    for field in ("wrong_destination", "wrong_object_on_plate")}
        for condition in combined["metrics"] if ".alternate." in condition
    }
    combined["protocol_sha256"] = fingerprint
    freeze(output / "summary.json", combined)
    print(f"Wrote {len(combined['metrics'])} held-out condition scores from {len(rows)} rollouts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--shard", type=int, choices=range(len(MODELS) * len(STATE_GROUPS)))
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.output)
    elif args.summarize:
        summarize(args.output)
    else:
        run_shard(args.output, args.shard)


if __name__ == "__main__":
    main()
