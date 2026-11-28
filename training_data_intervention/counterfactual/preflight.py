"""Prepare a same-scene counterfactual goal and validate its simulator checks."""

import argparse
import random
from pathlib import Path

from feedback_intervention.common import ARTIFACTS, ROOT, SEED, digest, freeze, read_json


BOWL = "akita_black_bowl_1"
CHEESE = "cream_cheese_1"
PLATE = "plate_1"
STOVE = "flat_stove_1_cook_region"
NOOP = [0, 0, 0, 0, 0, 0, -1]


def write_counterfactual(source, output):
    bddl = source.read_text()
    for old, new in (
        ("(:language Put the cream cheese on the bowl)", "(:language Put the cream cheese on the plate)"),
        (f"(:obj_of_interest\n    {CHEESE}\n    {BOWL}", f"(:obj_of_interest\n    {CHEESE}\n    {PLATE}"),
        (f"(And (On {CHEESE} {BOWL}))", f"(And (On {CHEESE} {PLATE}))"),
    ):
        if bddl.count(old) != 1:
            raise ValueError(f"Unexpected original task definition near {old!r}.")
        bddl = bddl.replace(old, new)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if output.read_text() != bddl:
            raise ValueError(f"Existing task differs at {output}.")
    else:
        output.write_text(bddl)


def score(env, moved_object, intended, fallback):
    domain = env.env
    selected = bool(domain._eval_predicate(["on", moved_object, intended]))
    if selected != bool(env.check_success()):
        raise ValueError("Intended predicate disagrees with the task's official success check.")
    return {"intended": selected, "fallback": bool(domain._eval_predicate(["on", moved_object, fallback]))}


def settle_object_at(env, moved_object, destination):
    """Place an object for a physics check without recording a demonstration."""
    import numpy as np

    domain = env.env
    site = destination in domain.object_sites_dict
    if site:
        position = env.sim.data.get_site_xpos(destination).copy()
    else:
        position = env.sim.data.body_xpos[domain.obj_body_id[destination]].copy()
        position[2] += domain.get_object(destination).top_offset[2]
    obj = domain.get_object(moved_object)
    position[2] += max(0, -obj.bottom_offset[2]) + 0.025
    joint = obj.joints[0]
    qpos = env.sim.data.get_joint_qpos(joint).copy()
    qpos[:3] = position
    env.sim.data.set_joint_qpos(joint, qpos)
    env.sim.data.set_joint_qvel(joint, np.zeros(6))
    env.sim.forward()
    for _ in range(16):
        env.step(NOOP)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scripts.run_stage_a import LIBERO_CONFIG_DIR, write_libero_config

    if not (LIBERO_CONFIG_DIR / "config.yaml").is_file():
        write_libero_config()
    import numpy as np
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task_id, state_id = 6, 10
    initial_state = suite.get_task_init_states(task_id)[state_id]
    task_dir = Path(get_libero_path("bddl_files")) / "libero_goal"
    original = task_dir / suite.get_task(task_id).bddl_file
    candidate = args.output / "tasks" / "put_the_cream_cheese_on_the_plate.bddl"
    write_counterfactual(original, candidate)
    baseline_path = ARTIFACTS / "development_goal/baseline/episodes/goal_t06_s10_baseline.json"
    baseline = read_json(baseline_path)
    if not baseline["success"] or (baseline["task_id"], baseline["state_id"]) != (task_id, state_id):
        raise ValueError("Expected a successful Goal task 6, state 10 reference rollout.")

    def restart(env):
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        env.seed(0)
        env.reset()
        env.set_init_state(initial_state)
        for _ in range(10):
            env.step(NOOP)
        return env.get_sim_state()

    checks = {}
    starts = []
    cases = (
        (task_dir / "put_the_bowl_on_the_plate.bddl", BOWL, PLATE, STOVE),
        (task_dir / "put_the_bowl_on_the_stove.bddl", BOWL, STOVE, PLATE),
        (candidate, CHEESE, PLATE, BOWL),
    )
    for path, obj, intended, fallback in cases:
        env = ControlEnv(bddl_file_name=str(path), has_renderer=False,
                         has_offscreen_renderer=False, use_camera_obs=False)
        try:
            starts.append(restart(env).copy())
            before = score(env, obj, intended, fallback)
            settle_object_at(env, obj, intended)
            after = score(env, obj, intended, fallback)
            if before != {"intended": False, "fallback": False} or after != {"intended": True, "fallback": False}:
                raise ValueError(f"Unexpected placement checks for {path.stem}: {before}, {after}.")
            result = {"initial": before, "placement_probe": after, "task_sha256": digest(path)}
            if path == candidate:
                restart(env)
                for action in baseline["actions"]:
                    env.step(action)
                prior = score(env, obj, intended, fallback)
                if prior != {"intended": False, "fallback": True}:
                    raise ValueError(f"The canonical rollout was not identified as fallback: {prior}.")
                result["canonical_rollout"] = prior
                result["canonical_rollout_sha256"] = digest(baseline_path)
            checks[path.stem] = result
            print(f"Verified {path.stem}: {result}", flush=True)
        finally:
            env.close()
    if any(not np.array_equal(starts[0], start) for start in starts[1:]):
        raise ValueError("Placement probes did not start from identical simulator states.")
    freeze(args.output / "summary.json", {
        "start_task_id": task_id, "start_state_id": state_id, "identical_start_states": True,
        "candidate_bddl": str(candidate), "checks": checks,
        "placement_probes_are_demonstrations": False,
    })


if __name__ == "__main__":
    main()
