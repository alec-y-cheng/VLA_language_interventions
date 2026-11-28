"""Use the original policy and LIBERO environment for replay and evaluation."""

import hashlib
import json
from types import SimpleNamespace

from .common import ROOT, SEED


def runtime():
    # Register the original OpenVLA and LIBERO checkouts before importing them.
    from scripts.run_stage_a import write_libero_config

    write_libero_config()
    from experiments.robot.libero import libero_utils
    from experiments.robot import robot_utils
    from libero.libero import benchmark

    cfg = SimpleNamespace(**json.loads((ROOT / "configs/stage_b_full_warmup.json").read_text()))
    suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    return cfg, suite, libero_utils, robot_utils


def reset(cfg, suite, libero, robot, task_id, state_id, seed=SEED, camera=True):
    robot.set_seed_everywhere(seed)
    task = suite.get_task(task_id)
    initial = suite.get_task_init_states(task_id)[state_id]
    if camera:
        env, description = libero.get_libero_env(
            task, cfg.model_family, resolution=cfg.environment_resolution
        )
    else:
        from pathlib import Path
        from libero.libero import get_libero_path
        from libero.libero.envs.env_wrapper import ControlEnv

        env = ControlEnv(
            bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
            has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
        )
        env.seed(0)
        description = task.language
    try:
        env.reset()
        obs = env.set_init_state(initial)
        for _ in range(cfg.num_steps_wait):
            obs, _, _, _ = env.step(libero.get_libero_dummy_action(cfg.model_family))
    except Exception:
        env.close()
        raise
    return env, description, obs


def image_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def diagnostic_checks(domain, task_id):
    checks = {
        "official:" + " ".join(goal): bool(domain._eval_predicate(goal))
        for goal in domain.parsed_problem["goal_state"]
    }
    if task_id == 3:
        checks["top_drawer_open"] = bool(
            domain._eval_predicate(["open", "wooden_cabinet_1_top_region"])
        )
    source = {3: "akita_black_bowl_1", 6: "cream_cheese_1"}.get(task_id)
    if source:
        checks["target_grasp_contact"] = bool(
            domain._check_grasp(domain.robots[0].gripper, domain.get_object(source).contact_geoms)
        )
    return checks


def summarize_checks(timeline):
    return {
        name: {
            "at_start": timeline[0][name],
            "at_end": timeline[-1][name],
            "first_true_step": next((i for i, sample in enumerate(timeline) if sample[name]), None),
        }
        for name in timeline[0]
    }
