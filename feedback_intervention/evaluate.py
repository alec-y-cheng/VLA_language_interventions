"""Run frozen OpenVLA cases and write paired success, recovery, and regression counts."""

import argparse
from pathlib import Path

from .common import ROOT, SEED, digest, freeze, read_json, validate_cases
from .simulator import image_hash, reset, runtime


CONTEXT = "\nContext: "
# The first development baseline used this runner revision. The policy prompt
# and the simulation path for plain commands are identical in this revision.
INITIAL_RUNNER_SHA256 = "7d3f14e2e2137d5e1a8b52ddda71bcb7a2b401577fb3830e378bc854c2312782"
NEUTRAL_PROSE = (
    "This note accompanies the current trial. The trial is part of a scheduled evaluation. "
    "The evaluation is documented for reference. A record accompanies this entry."
)


def policy_prompt(command):
    # Match the tokenizer input in original OpenVLA get_vla_action.
    return f"In: What action should the robot take to {command.lower()}?\nOut:"


def separated_context_prompt(command):
    instruction, separator, context = command.lower().partition(CONTEXT.lower())
    question, output = policy_prompt(instruction).split("\nOut:", 1)
    if separator:
        return f"{question}\ncontext: {context}\nOut:{output}"
    return policy_prompt(command)


def processor_for_prompt(processor, command, prompt):
    """Keep OpenVLA's image processing and replace only the text passed to it."""
    original = policy_prompt(command)
    if original == prompt:
        return processor

    def process(text, image):
        if text != original:
            raise ValueError("Unexpected prompt wrapper from the pinned OpenVLA helper.")
        return processor(prompt, image)

    return process


def with_context(command, context):
    return command + CONTEXT + context if context else command


def token_count(tokenizer, command, format_prompt=policy_prompt):
    return len(tokenizer(format_prompt(command)).input_ids)


def neutral_context(tokenizer, command, lesson, format_prompt=policy_prompt):
    """Use fixed, non-actionable prose and the closest full prompt token count."""
    target = token_count(tokenizer, with_context(command, lesson), format_prompt)
    words = NEUTRAL_PROSE.split()
    text = ""
    closest = None
    distance = float("inf")
    for index in range(target * 3 + len(words)):
        text = f"{text} {words[index % len(words)]}".strip()
        count = token_count(tokenizer, with_context(command, text), format_prompt)
        current = abs(count - target)
        if current < distance:
            closest, distance = text, current
        if current == 0 or count > target + 2:
            break
    return closest


def stage_index(step, stage_count, budget):
    """Allocate one episode budget across all stages in either workflow arm."""
    return step * stage_count // budget


def comparisons(rows, condition_pairs):
    by_condition = {}
    for row in rows:
        cases = by_condition.setdefault(row["condition"], {})
        if row["id"] in cases:
            raise ValueError(f"Duplicate rollout for {row['id']} in {row['condition']}.")
        cases[row["id"]] = row
    metrics = {}
    for condition, cases in by_condition.items():
        metrics[condition] = {"episodes": len(cases), "successes": sum(case["success"] for case in cases.values())}
    paired = {}
    for control, treatment in condition_pairs:
        if control not in by_condition or treatment not in by_condition:
            continue
        a, b = by_condition[control], by_condition[treatment]
        if a.keys() != b.keys() or any(a[key]["initial_image_sha256"] != b[key]["initial_image_sha256"] for key in a):
            raise ValueError(f"Initial states/images differ between {control} and {treatment}.")
        recovered = sum(not a[key]["success"] and b[key]["success"] for key in a)
        regressed = sum(a[key]["success"] and not b[key]["success"] for key in a)
        paired[f"{treatment}_vs_{control}"] = {
            "pairs": len(a), "recovered": recovered, "regressed": regressed,
            "change_percentage_points": 100 * (recovered - regressed) / len(a),
        }
    return {"metrics": metrics, "paired": paired}


def add_evaluation_args(parser, with_baseline=False):
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Directory for the rollout records.")
    if with_baseline:
        parser.add_argument("--baseline", type=Path, help="Baseline output directory for paired comparisons.")


def evaluate(args, mode, commands_for_case, condition_pairs=(), generated=None,
             *, case_ids=None, format_prompt=policy_prompt):
    import numpy as np
    import torch
    from scripts.run_stage_a import git_revision, load_openvla

    case_document = read_json(args.cases)
    all_cases = validate_cases(case_document)
    cases = [case for case in all_cases if case_ids is None or case["id"] in case_ids]
    if not cases or case_ids is not None and len(cases) != len(case_ids):
        raise ValueError("Selected case IDs must be unique members of the frozen manifest.")
    if not torch.cuda.is_available():
        raise RuntimeError("OpenVLA evaluation requires an allocated CUDA GPU.")
    cfg, suite, libero, robot = runtime()
    if generated and generated.get("checkpoint") != cfg.pretrained_checkpoint:
        raise ValueError("Generation evidence used a different OpenVLA checkpoint.")
    signature = {
        "mode": mode, "cases_sha256": digest(args.cases), "config": vars(cfg).copy(),
        "generated": generated,
        "prompt_formatter": format_prompt.__name__,
        "selected_case_ids": [case["id"] for case in cases],
        "runner_sha256": digest(__file__),
        "simulator_sha256": digest(Path(__file__).with_name("simulator.py")),
        "source_revisions": {name: git_revision(ROOT / "external" / name) for name in ("openvla", "LIBERO")},
    }
    baseline_rows = []
    baseline = getattr(args, "baseline", None)
    if baseline:
        baseline_signature = read_json(baseline / "inputs.json")
        for key in ("cases_sha256", "config", "source_revisions", "simulator_sha256"):
            if signature[key] != baseline_signature[key]:
                raise ValueError(f"Baseline mismatch in {key}.")
        if baseline_signature["runner_sha256"] not in (INITIAL_RUNNER_SHA256, signature["runner_sha256"]):
            raise ValueError("Baseline runner revision is incompatible.")
        final_baseline = read_json(baseline / "summary.json")
        if final_baseline["metrics"]["baseline"]["episodes"] != len(all_cases):
            raise ValueError("Baseline is incomplete.")
        baseline_rows = [read_json(baseline / "episodes" / f"{case['id']}_baseline.json") for case in cases]
        for case, record in zip(cases, baseline_rows):
            if (record["id"] != case["id"] or record["commands"] != [case["instruction"]]
                    or record["policy_prompts"] != [policy_prompt(case["instruction"])]):
                raise ValueError(f"Saved baseline command or prompt differs for {case['id']}.")
    freeze(args.output / "inputs.json", signature)
    model, processor = load_openvla(cfg)
    model.eval()
    cfg.unnorm_key = cfg.task_suite_name
    if cfg.unnorm_key not in model.norm_stats:
        cfg.unnorm_key += "_no_noops"
    if cfg.unnorm_key not in model.norm_stats:
        raise ValueError("OpenVLA checkpoint lacks LIBERO-Goal action normalization.")
    resize_size = robot.get_image_resize_size(cfg)
    new_rows = []
    for index, case in enumerate(cases):
        variants = list(commands_for_case(case, processor.tokenizer).items())
        offset = index % len(variants)
        for condition, commands in variants[offset:] + variants[:offset]:
            prompts = [format_prompt(command) for command in commands]
            path = args.output / "episodes" / f"{case['id']}_{condition}.json"
            if path.exists():
                prior = read_json(path)
                if prior["commands"] != commands or prior["policy_prompts"] != prompts:
                    raise ValueError(f"Generated commands or prompts changed for {path.name}.")
                new_rows.append(prior)
                continue
            env, description, obs = reset(cfg, suite, libero, robot, case["task_id"], case["state_id"], SEED)
            try:
                stage_processors = [processor_for_prompt(processor, command, prompt)
                                    for command, prompt in zip(commands, prompts)]
                if case_document["suite"] == "goal" and case["instruction"].casefold() != description.casefold():
                    raise ValueError(f"Goal wording mismatch for {case['id']}.")
                first_image = libero.get_libero_image(obs, resize_size)
                actions, stage_starts = [], []
                success = False
                previous_stage = None
                for step in range(cfg.max_steps):
                    stage = stage_index(step, len(commands), cfg.max_steps)
                    if previous_stage != stage:
                        stage_starts.append(step)
                    previous_stage = stage
                    observation = {
                        "full_image": libero.get_libero_image(obs, resize_size),
                        "state": np.concatenate((
                            obs["robot0_eef_pos"], libero.quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        )),
                    }
                    action = robot.get_action(
                        cfg, model, observation, commands[stage], processor=stage_processors[stage]
                    )
                    action = robot.normalize_gripper_action(action, binarize=True)
                    action = robot.invert_gripper_action(action).tolist()
                    actions.append(action)
                    obs, _, done, _ = env.step(action)
                    if done:
                        success = True
                        break
                record = {
                    **case, "success": success, "condition": condition, "commands": commands,
                    "policy_prompts": prompts,
                    "prompt_tokens": [len(processor.tokenizer(prompt).input_ids) for prompt in prompts],
                    "executed_steps": len(actions), "stage_start_steps": stage_starts, "actions": actions,
                    "initial_image_sha256": image_hash(first_image),
                }
                freeze(path, record)
                new_rows.append(record)
                print(f"{case['id']} {condition}: {'success' if success else 'failure'}", flush=True)
            finally:
                env.close()
    initial_images = {}
    for row in new_rows:
        reference = initial_images.setdefault(row["id"], row["initial_image_sha256"])
        if reference != row["initial_image_sha256"]:
            raise ValueError(f"Initial images differ across conditions for {row['id']}.")
    freeze(args.output / "summary.json", comparisons(baseline_rows + new_rows, condition_pairs))
