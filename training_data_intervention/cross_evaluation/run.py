"""Validate frozen OpenVLA and completed LoRA adapters on matched development starts."""

import argparse
from pathlib import Path

from feedback_intervention.common import ARTIFACTS, ROOT, SEED, digest, freeze, read_json, validate_cases
from feedback_intervention.evaluate import comparisons, policy_prompt, processor_for_prompt, separated_context_prompt, with_context
from feedback_intervention.simulator import image_hash, reset, runtime
from training_data_intervention.counterfactual.preflight import BOWL, CHEESE, NOOP, PLATE, STOVE
from training_data_intervention.variable_context.noise_only.prepare import prefix_prompt


TRAINING = ROOT / "artifacts/training_data_intervention"
CONFIG = ROOT / "configs/stage_b_full_warmup.json"
ADAPTERS = {
    "canonical_only": TRAINING / "canonical_only/matched_v1",
    "noise_only": TRAINING / "variable_context/noise_only/matched_v1",
    "counterfactual": TRAINING / "counterfactual/matched_v1",
}
FROZEN = "frozen"
PAIRINGS = (("goal", "para"), ("goal", "noise_prefix"), ("goal", "noise_suffix"))
EXPECTED_COUNTS = {"goal": 30, "para": 30, "noise_prefix": 30, "noise_suffix": 30,
                   "cream_cheese_on_plate": 10, "bowl_on_plate": 10}
NOTES = (
    "The reference material has a page header.",
    "A publication date appears in the margin. The document is split into several short sections.",
    "The printed report uses consecutive page numbers. A table of contents appears near the beginning. "
    "Each section starts with a heading, and the index is ordered alphabetically. "
    "The closing page identifies the edition and lists the sources used to assemble the document.",
)
ALTERNATES = {
    "cream_cheese_on_plate": ("put the cream cheese on the plate", CHEESE, BOWL, BOWL),
    "bowl_on_plate": ("put the bowl on the plate", BOWL, STOVE, CHEESE),
}


def verified_adapter(arm, root=None):
    if root is None:
        root = ADAPTERS[arm]
    directory = (root / "adapter").resolve(strict=True)
    config = read_json(CONFIG)
    inputs = read_json(root / "inputs.json")
    summary = read_json(root / "summary.json")
    adapter = read_json(directory / "adapter_config.json")
    step = read_json(directory / "optimizer_step.json")["step"]
    if (inputs["arm"], summary["arm"], inputs["steps"], summary["steps"], step) != (arm, arm, 4200, 4200, 4200):
        raise ValueError(f"Expected the completed 4,200-update {arm} adapter.")
    if (adapter["base_model_name_or_path"], adapter["revision"], adapter["r"]) != (
        config["pretrained_checkpoint"], config["checkpoint_revision"], inputs["lora_rank"],
    ):
        raise ValueError(f"Adapter {arm} was trained for a different model or rank.")
    if not (directory / "adapter_model.safetensors").stat().st_size:
        raise ValueError(f"Adapter {arm} has empty weights.")
    return directory, summary["rollout"]


def development_cases():
    manifests = {suite: ARTIFACTS / "cases" / f"development_{suite}.json" for suite in ("goal", "para")}
    rows = {}
    for suite, path in manifests.items():
        doc = read_json(path)
        if (doc["suite"], doc["split"]) != (suite, "development"):
            raise ValueError(f"Wrong development manifest at {path}.")
        rows[suite] = {(row["task_id"], row["state_id"]): row for row in validate_cases(doc)}
    if rows["goal"].keys() != rows["para"].keys():
        raise ValueError("Goal and Para states differ.")
    return manifests, rows


def prompts_for_case(goal, para, task_id, index):
    note = NOTES[index % len(NOTES)]
    prompts = {
        "goal": (goal, policy_prompt(goal)),
        "para": (para, policy_prompt(para)),
        "noise_prefix": (goal, prefix_prompt(goal, note)),
        "noise_suffix": (goal, separated_context_prompt(with_context(goal, note))),
    }
    if task_id == 6:
        prompts.update((condition, (task[0], policy_prompt(task[0]))) for condition, task in ALTERNATES.items())
    return prompts


def alternate_paths(suite):
    preflight = TRAINING / "counterfactual/preflight"
    cheese = preflight / "tasks/put_the_cream_cheese_on_the_plate.bddl"
    bowl = Path(suite.get_task_bddl_file_path(8))
    expected = read_json(preflight / "summary.json")["checks"]
    paths = {"cream_cheese_on_plate": cheese, "bowl_on_plate": bowl}
    for path in paths.values():
        if digest(path) != expected[path.stem]["task_sha256"]:
            raise ValueError(f"Alternate task differs from its simulator preflight at {path}.")
    return paths


def reset_alternate(cfg, suite, robot, path, state_id):
    from libero.libero.envs.env_wrapper import OffScreenRenderEnv

    robot.set_seed_everywhere(SEED)
    env = OffScreenRenderEnv(bddl_file_name=str(path), camera_heights=cfg.environment_resolution,
                             camera_widths=cfg.environment_resolution)
    try:
        env.seed(0)
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(6)[state_id])
        for _ in range(cfg.num_steps_wait):
            obs, _, _, _ = env.step(NOOP)
        return env, obs
    except Exception:
        env.close()
        raise


def policy_action(cfg, model, robot, observation, instruction, processor):
    import numpy as np

    action = robot.get_action(cfg, model, {"full_image": observation}, instruction, processor=processor)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("OpenVLA did not return seven finite actions.")
    return action


def test_loaded_model(cfg, model, processor, suite, libero, robot, reference, alternates):
    env, instruction, obs = reset(cfg, suite, libero, robot, reference["task_id"], reference["state_id"], SEED)
    resize = robot.get_image_resize_size(cfg)
    try:
        frame = libero.get_libero_image(obs, resize)
        actual_hash = image_hash(frame)
        if actual_hash != reference["initial_image_sha256"]:
            raise ValueError("Adapter load probe did not reproduce its development start image.")
        action = policy_action(cfg, model, robot, frame, instruction, processor)
    finally:
        env.close()
    for path in alternates.values():
        env, obs = reset_alternate(cfg, suite, robot, path, reference["state_id"])
        try:
            if image_hash(libero.get_libero_image(obs, resize)) != actual_hash:
                raise ValueError(f"Alternate scene does not reproduce the load probe's start image at {path}.")
        finally:
            env.close()
    return {"task_id": reference["task_id"], "state_id": reference["state_id"],
            "initial_image_sha256": actual_hash, "finite_action": action.tolist(), "alternate_starts_match": True}


def frozen_goal_rows(shared):
    directory = ARTIFACTS / "development_goal/baseline"
    manifest = read_json(directory / "inputs.json")
    if (manifest["cases_sha256"] != shared["cases"]["goal"]
            or any(manifest[key] != shared[key] for key in ("config", "source_revisions"))
            or manifest["simulator_sha256"] != digest(ROOT / "feedback_intervention/simulator.py")):
        raise ValueError("The saved frozen Goal baseline does not match validation settings.")
    rows = {}
    for path in sorted((directory / "episodes").glob("*_baseline.json")):
        row = read_json(path)
        case_id = f"t{row['task_id']:02d}_s{row['state_id']:02d}"
        prompt = policy_prompt(row["instruction"])
        if case_id in rows or row["policy_prompts"] != [prompt]:
            raise ValueError(f"Unexpected saved Goal prompt or duplicate case at {path}.")
        rows[case_id] = {**row, "id": case_id, "condition": "goal",
                         "policy_prompt": prompt, "prompt_tokens": row["prompt_tokens"][0]}
    if len(rows) != EXPECTED_COUNTS["goal"]:
        raise ValueError("The saved frozen Goal baseline is incomplete.")
    return rows


def evaluate(arm, output):
    import torch
    from scripts.run_stage_a import git_revision, load_openvla

    manifests, cases = development_cases()
    cfg, suite, libero, robot = runtime()
    alternates = alternate_paths(suite)
    shared = {"cases": {suite_name: digest(path) for suite_name, path in manifests.items()},
              "alternate_goals": {key: digest(path) for key, path in alternates.items()},
              "config": vars(cfg).copy(), "runner_sha256": digest(__file__),
              "source_revisions": {name: git_revision(ROOT / "external" / name) for name in ("openvla", "LIBERO")}}
    saved_goals = {}
    if arm == FROZEN:
        saved_goals = frozen_goal_rows(shared)
        reference = saved_goals["t06_s10"]
        inputs = {"arm": arm, "shared": shared}
    else:
        from peft import PeftModel

        directory, reference = verified_adapter(arm)
        inputs = {"arm": arm, "adapter": str(directory), "optimizer_step": 4200,
                  "adapter_sha256": digest(directory / "adapter_model.safetensors"), "shared": shared}
    freeze(output / "inputs.json", inputs)
    base, processor = load_openvla(cfg)
    model = base.eval()
    active_adapters = []
    if arm != FROZEN:
        model = PeftModel.from_pretrained(base, directory).eval()
        active_adapters = model.active_adapters
        if "default" not in active_adapters:
            raise ValueError("Expected the active LoRA adapter after loading.")
    cfg.unnorm_key = cfg.task_suite_name
    if cfg.unnorm_key not in model.norm_stats:
        cfg.unnorm_key += "_no_noops"
    if cfg.unnorm_key not in model.norm_stats:
        raise ValueError("Missing canonical Goal action normalization.")
    resize = robot.get_image_resize_size(cfg)
    with torch.inference_mode():
        probe = test_loaded_model(cfg, model, processor, suite, libero, robot, reference, alternates)
        freeze(output / "load.json", {"arm": arm, "step": inputs.get("optimizer_step"), "active_adapters": active_adapters,
                                       "normalization_key": cfg.unnorm_key, **probe})
        if arm == FROZEN:
            print("Verified frozen OpenVLA loading", flush=True)
        else:
            print(f"Verified adapter loading for {arm} at update 4200", flush=True)
        rows = []
        for index, ((task, state), goal) in enumerate(sorted(cases["goal"].items())):
            para = cases["para"][task, state]["instruction"]
            case_id = f"t{task:02d}_s{state:02d}"
            prompts = list(prompts_for_case(goal["instruction"], para, task, index).items())
            offset = index % len(prompts)
            start_hash = None
            for condition, (instruction, prompt) in prompts[offset:] + prompts[:offset]:
                path = output / "episodes" / f"{case_id}_{condition}.json"
                if path.exists():
                    row = read_json(path)
                    if row["policy_prompt"] != prompt:
                        raise ValueError(f"Frozen prompt changed for {path}.")
                elif saved_goals and condition == "goal":
                    row = saved_goals[case_id]
                    if (row["instruction"], row["policy_prompt"]) != (instruction, prompt):
                        raise ValueError(f"Saved frozen Goal prompt differs for {case_id}.")
                    freeze(path, row)
                    print(f"{case_id} goal: reused verified frozen rollout", flush=True)
                else:
                    if condition in alternates:
                        env, obs = reset_alternate(cfg, suite, robot, alternates[condition], state)
                    else:
                        env, description, obs = reset(cfg, suite, libero, robot, task, state, SEED)
                        if description.casefold() != goal["instruction"].casefold():
                            env.close()
                            raise ValueError(f"Goal description changed for {case_id}.")
                    try:
                        frame = libero.get_libero_image(obs, resize)
                        image_sha = image_hash(frame)
                        active_processor = processor_for_prompt(processor, instruction, prompt)
                        for step in range(1, cfg.max_steps + 1):
                            action = policy_action(cfg, model, robot, frame, instruction, active_processor)
                            action = robot.invert_gripper_action(robot.normalize_gripper_action(action, binarize=True))
                            obs, _, done, _ = env.step(action.tolist())
                            if done:
                                break
                            frame = libero.get_libero_image(obs, resize)
                        row = {"id": case_id, "task_id": task, "state_id": state, "condition": condition,
                               "instruction": instruction, "policy_prompt": prompt,
                               "prompt_tokens": len(processor.tokenizer(prompt).input_ids),
                               "initial_image_sha256": image_sha, "success": bool(done), "executed_steps": step}
                        if condition in alternates:
                            _, obj, fallback, distractor = ALTERNATES[condition]
                            row["wrong_destination"] = bool(env.env._eval_predicate(["on", obj, fallback]))
                            row["wrong_object_on_plate"] = bool(env.env._eval_predicate(["on", distractor, PLATE]))
                        freeze(path, row)
                        print(f"{case_id} {condition}: {'success' if done else 'failure'}", flush=True)
                    finally:
                        env.close()
                observed = row["initial_image_sha256"]
                if start_hash is not None and start_hash != observed:
                    raise ValueError(f"Initial images differ across conditions for {case_id}.")
                start_hash = observed
                rows.append(row)
    summary = comparisons(rows, PAIRINGS)
    summary["fallbacks"] = {
        condition: {field: sum(row[field] for row in rows if row["condition"] == condition)
                    for field in ("wrong_destination", "wrong_object_on_plate")}
        for condition in ALTERNATES
    }
    summary["by_task"] = {str(task): comparisons([row for row in rows if row["task_id"] == task], PAIRINGS)
                          for task in sorted({row["task_id"] for row in rows})}
    if {name: metric["episodes"] for name, metric in summary["metrics"].items()} != EXPECTED_COUNTS:
        raise ValueError("Incomplete adapter validation.")
    freeze(output / "summary.json", summary)


def summarize(output, include_frozen=False):
    rows = []
    shared = None
    contracts = {}
    arms = [*ADAPTERS, FROZEN] if include_frozen else list(ADAPTERS)
    for arm in arms:
        directory = output / arm
        inputs = read_json(directory / "inputs.json")
        reference = read_json(directory / "summary.json")
        settings = inputs["shared"]
        if arm == FROZEN:
            # The original adapter runs predate the frozen-model entry point.
            settings = {**settings, "runner_sha256": shared["runner_sha256"]}
        if shared is not None and settings != shared:
            raise ValueError("Model validation settings differ.")
        shared = settings
        episodes = sorted((directory / "episodes").glob("*.json"))
        if {name: metric["episodes"] for name, metric in reference["metrics"].items()} != EXPECTED_COUNTS:
            raise ValueError(f"Incomplete validation for {arm}.")
        if len(episodes) != sum(EXPECTED_COUNTS.values()):
            raise ValueError(f"Unexpected episode count for {arm}.")
        for file in episodes:
            row = read_json(file)
            key = row["condition"], row["id"]
            contract = row["policy_prompt"], row["initial_image_sha256"]
            if contracts.setdefault(key, contract) != contract:
                raise ValueError(f"Model validation prompt or initial image differs for {key}.")
            row["condition"] = f"{arm}.{row['condition']}"
            rows.append(row)
    pairs = [(f"canonical_only.{condition}", f"{arm}.{condition}")
             for arm in ADAPTERS if arm != "canonical_only" for condition in EXPECTED_COUNTS]
    if not include_frozen:
        rows.extend({**row, "condition": "frozen.goal"} for row in frozen_goal_rows(shared).values())
    frozen_conditions = EXPECTED_COUNTS if include_frozen else ("goal",)
    pairs.extend((f"frozen.{condition}", f"{arm}.{condition}")
                 for arm in ADAPTERS for condition in frozen_conditions)
    combined = comparisons(rows, pairs)
    combined["by_adapter"] = {arm: read_json(output / arm / "summary.json") for arm in ADAPTERS}
    if include_frozen:
        combined["frozen"] = read_json(output / FROZEN / "summary.json")
    report = "summary_with_frozen.json" if include_frozen else "summary.json"
    freeze(output / report, combined)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm", choices=sorted([*ADAPTERS, FROZEN]))
    mode.add_argument("--summarize", action="store_true")
    mode.add_argument("--summarize-with-frozen", action="store_true")
    mode.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.check_inputs:
        _, rows = development_cases()
        for arm in ADAPTERS:
            directory, _ = verified_adapter(arm)
            print(arm, directory)
        print(f"Verified {len(rows['goal'])} paired development states and three final adapters.")
    elif args.summarize or args.summarize_with_frozen:
        summarize(args.output, include_frozen=args.summarize_with_frozen)
    else:
        evaluate(args.arm, args.output / args.arm)


if __name__ == "__main__":
    main()
