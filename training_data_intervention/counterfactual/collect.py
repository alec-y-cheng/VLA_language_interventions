"""Collect shared-scene demonstrations and verify them by camera replay."""

import argparse
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

from feedback_intervention.common import ARTIFACTS, ROOT, digest, freeze, read_json
from training_data_intervention.counterfactual.preflight import BOWL, CHEESE, NOOP, PLATE, STOVE, score


@dataclass(frozen=True)
class Placement:
    label: str
    instruction: str
    bddl: Path
    object_name: str
    destination: str
    fallback: str


class FailedGrasp(RuntimeError):
    """The scripted teacher could not complete a goal from this start."""


def reset_to(env, initial_state, body_pos=None, body_quat=None):
    env.reset()
    # LIBERO samples fixture transforms in the model, outside the saved qpos/qvel state.
    if body_pos is not None:
        env.sim.model.body_pos[:] = body_pos
        env.sim.model.body_quat[:] = body_quat
    obs = env.set_init_state(initial_state)
    for _ in range(10):
        obs, _, _, _ = env.step(NOOP)
    return obs


def body_pose(env, name):
    index = env.env.obj_body_id[name]
    return env.sim.data.body_xpos[index].copy(), env.sim.data.body_xmat[index].reshape(3, 3).copy()


def gripper_pose(env):
    robot = env.robots[0]
    return (env.sim.data.site_xpos[robot.eef_site_id].copy(),
            env.sim.data.site_xmat[robot.eef_site_id].reshape(3, 3).copy())


def has_grasp(env, object_name=CHEESE):
    return bool(env.env._check_grasp(env.robots[0].gripper, env.env.get_object(object_name).contact_geoms))


def grasp_reference(env, state, actions):
    reset_to(env, state)
    for step, action in enumerate(actions, 1):
        env.step(action)
        if has_grasp(env):
            pos, rot = body_pose(env, CHEESE)
            ee_pos, ee_rot = gripper_pose(env)
            return rot.T @ (ee_pos - pos), rot.T @ ee_rot, step
    raise ValueError("The reference rollout did not reproduce a grasp.")


def scripted_actions(env, initial_scene, placement, reference, motion_bounds):
    import numpy as np
    from scipy.spatial.transform import Rotation

    reset_to(env, **initial_scene)
    actions = []
    obj, destination = placement.object_name, placement.destination
    object_pos, object_rot = body_pose(env, obj)
    if destination in env.env.object_sites_dict:
        destination_pos = env.sim.data.get_site_xpos(destination).copy()
        destination_top = 0.0
    else:
        destination_pos, _ = body_pose(env, destination)
        destination_top = env.env.get_object(destination).top_offset[2]
    grasp_offset, grasp_orientation = reference
    grasp = object_pos + object_rot @ grasp_offset
    orientation = object_rot @ grasp_orientation

    def drive(stage, target, grip, limit=75, minimum=1, tolerance=0.005):
        for index in range(limit):
            pos, rot = gripper_pose(env)
            error = target - pos
            rotation_error = Rotation.from_matrix(orientation @ rot.T).as_rotvec()
            if index >= minimum and np.linalg.norm(error) <= tolerance and np.linalg.norm(rotation_error) <= 0.09:
                return
            position_action = np.clip(0.55 * error / 0.05, -0.6, 0.6)
            orientation_action = np.clip(0.55 * rotation_error / 0.5, -0.6, 0.6)
            action = np.asarray([*position_action, *orientation_action, grip], dtype=np.float32)
            if motion_bounds is not None:
                action[:6] = np.clip(action[:6], *motion_bounds)
            actions.append(action)
            env.step(action.tolist())
        raise FailedGrasp(f"{stage} did not converge (position error {np.linalg.norm(error):.3f} m)")

    approach = grasp + [0, 0, 0.14]
    drive("approach", approach, -1)
    drive("descend", grasp, -1, tolerance=0.0025)
    drive("grasp", grasp, 1, minimum=12, tolerance=0.008)
    if not has_grasp(env, obj):
        raise FailedGrasp("no gripper contact after closing")
    drive("lift", approach, 1)
    if not has_grasp(env, obj):
        raise FailedGrasp(f"lost {obj} while lifting")

    lifted_object, _ = body_pose(env, obj)
    measured_gripper, _ = gripper_pose(env)
    object_offset = lifted_object - measured_gripper
    object_bottom = env.env.get_object(obj).bottom_offset[2]
    release = destination_pos - object_offset
    release[2] += destination_top - object_bottom + 0.025
    transport = release.copy()
    transport[2] = max(approach[2], release[2] + 0.06)
    drive("transport", transport, 1)
    drive("lower", release, 1)
    if not has_grasp(env, obj):
        raise FailedGrasp(f"lost {obj} before releasing")
    drive("release", release, -1, minimum=12, tolerance=0.008)
    drive("retreat", transport, -1)
    outcome = score(env, obj, destination, placement.fallback)
    if outcome != {"intended": True, "fallback": False}:
        raise FailedGrasp(f"incorrect terminal placement: {outcome}")
    return np.stack(actions)


def capture(env, initial_scene, actions, placement):
    import numpy as np
    from robosuite.utils.transform_utils import quat2axisangle

    obs = reset_to(env, **initial_scene)
    start = env.get_sim_state().copy()
    goal = (placement.object_name, placement.destination, placement.fallback)
    if score(env, *goal) != {"intended": False, "fallback": False}:
        raise ValueError("A goal was already satisfied at the replay start.")
    observations = {"image": [], "wrist_image": [], "state": [], "joint_state": []}
    for action in actions:
        observations["image"].append(obs["agentview_image"].copy())
        observations["wrist_image"].append(obs["robot0_eye_in_hand_image"].copy())
        observations["state"].append(np.concatenate((obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])).astype(np.float32))
        observations["joint_state"].append(obs["robot0_joint_pos"].astype(np.float32))
        obs, _, _, _ = env.step(action.tolist())
    outcome = score(env, *goal)
    if outcome != {"intended": True, "fallback": False}:
        raise ValueError(f"Camera replay did not reproduce successful placement: {outcome}.")
    return start, {key: np.stack(values) for key, values in observations.items()}, outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--attempts", type=int, default=15)
    parser.add_argument("--first-seed", type=int, default=26000)
    parser.add_argument("--bowl-references", type=Path, help="Add bowl-on-plate and bowl-on-stove to each start.")
    parser.add_argument("--goal-statistics", type=Path, help="Bound scripted motion with the canonical Goal quantiles.")
    parser.add_argument("--headless-only", action="store_true", help="Debug scripted control without exporting frames.")
    args = parser.parse_args()
    if not 1 <= args.pairs <= args.attempts:
        parser.error("require 1 <= pairs <= attempts")

    import numpy as np
    import torch
    from scripts.run_stage_a import LIBERO_CONFIG_DIR, write_libero_config

    if not (LIBERO_CONFIG_DIR / "config.yaml").is_file():
        write_libero_config()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task = suite.get_task(6)
    original = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    preflight = read_json(args.preflight / "summary.json")
    alternate = args.preflight / "tasks/put_the_cream_cheese_on_the_plate.bddl"
    if digest(alternate) != preflight["checks"][alternate.stem]["task_sha256"]:
        raise ValueError("Alternate goal differs from the verified preflight task.")

    def environment(path, camera=False):
        return ControlEnv(bddl_file_name=str(path), has_renderer=False, has_offscreen_renderer=camera,
                          use_camera_obs=camera, camera_heights=256, camera_widths=256, hard_reset=False)

    baseline_path = ARTIFACTS / "development_goal/baseline/episodes/goal_t06_s10_baseline.json"
    reference = read_json(baseline_path)
    definitions = [Placement("bowl", task.language, original, CHEESE, BOWL, PLATE),
                   Placement("plate", "put the cream cheese on the plate", alternate, CHEESE, PLATE, BOWL)]
    if args.bowl_references:
        for index, label, destination, fallback in ((8, "bowl_on_plate", PLATE, STOVE), (1, "bowl_on_stove", STOVE, PLATE)):
            bowl_task = suite.get_task(index)
            path = original.parent / bowl_task.bddl_file
            if digest(path) != preflight["checks"][path.stem]["task_sha256"]:
                raise ValueError(f"Bowl task differs from the verified preflight task at {path}.")
            definitions.append(Placement(label, bowl_task.language, path, BOWL, destination, fallback))
    motion_bounds = None
    if args.goal_statistics:
        statistics = read_json(args.goal_statistics)["action"]
        motion_bounds = tuple(np.asarray(statistics[quantile][:6], dtype=np.float32) for quantile in ("q01", "q99"))
    headless_envs = [environment(placement.bddl) for placement in definitions]
    original_env = headless_envs[0]
    accepted = []
    rejected = []
    supplied_starts = {hashlib.sha256(np.asarray(state).tobytes()).hexdigest()
                       for state in suite.get_task_init_states(6)}
    seen = set(supplied_starts)
    try:
        original_env.seed(0)
        offset, orientation, grasp_step = grasp_reference(original_env, suite.get_task_init_states(6)[10], reference["actions"])
        print(f"Calibrated grasp at development action {grasp_step}: offset={offset}", flush=True)
        grasp_poses = {CHEESE: [(offset, orientation)]}
        if args.bowl_references:
            grasp_poses[BOWL] = [(np.asarray(entry["offset"]), np.asarray(entry["orientation"]))
                                 for entry in read_json(args.bowl_references)["references"]]
            if not grasp_poses[BOWL]:
                raise ValueError("No calibrated bowl grasps were supplied.")
        for seed in range(args.first_seed, args.first_seed + args.attempts):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            original_env.seed(seed)
            original_env.reset()
            start = original_env.get_sim_state().copy()
            initial_scene = {"initial_state": start, "body_pos": original_env.sim.model.body_pos.copy(),
                             "body_quat": original_env.sim.model.body_quat.copy()}
            start_hash = hashlib.sha256(start.tobytes()).hexdigest()
            if start_hash in seen:
                raise ValueError(f"Non-unique or benchmark initial state for collection seed {seed}.")
            seen.add(start_hash)
            candidates = {}
            for env, placement in zip(headless_envs, definitions):
                failures = []
                for pose in grasp_poses[placement.object_name]:
                    try:
                        candidates[placement.label] = scripted_actions(env, initial_scene, placement, pose, motion_bounds)
                        break
                    except FailedGrasp as exc:
                        failures.append(str(exc))
                else:
                    rejected.append({"seed": seed, "target": placement.label, "reasons": failures})
                    print(f"Rejected {seed} / {placement.label}: {failures}", flush=True)
                    break
            if len(candidates) == len(definitions):
                accepted.append((seed, initial_scene, start_hash, candidates))
                print(f"Collected pair {seed}: { {key: len(value) for key, value in candidates.items()} }", flush=True)
            if len(accepted) == args.pairs:
                break
    finally:
        for env in headless_envs:
            env.close()

    freeze(args.output / "collection.json", {
        "requested_pairs": args.pairs, "collected_seeds": [row[0] for row in accepted],
        "rejected": rejected, "grasp_reference_sha256": digest(baseline_path),
        "bddl_sha256": {placement.label: digest(placement.bddl) for placement in definitions},
        "bowl_reference_sha256": digest(args.bowl_references) if args.bowl_references else None,
        "motion_bounds_sha256": digest(args.goal_statistics) if args.goal_statistics else None,
    })
    if len(accepted) < args.pairs:
        raise ValueError(f"Collected {len(accepted)} of {args.pairs} required paired demonstrations.")
    if args.headless_only:
        return

    pair_records = []
    frame_envs = [environment(placement.bddl, camera=True) for placement in definitions]
    try:
        for seed, initial_scene, start_hash, planned in accepted:
            pair_dir = args.output / "pairs" / str(seed)
            pair_dir.mkdir(parents=True, exist_ok=True)
            starts = []
            records = {}
            for env, placement in zip(frame_envs, definitions):
                actions = planned[placement.label]
                start, observations, outcome = capture(env, initial_scene, actions, placement)
                data_path = pair_dir / f"{placement.label}.npz"
                np.savez_compressed(data_path, **initial_scene, actions=actions, **observations)
                start_frames = (start, observations["image"][0], observations["wrist_image"][0])
                if not starts:
                    starts = [value.copy() for value in start_frames]
                elif any(not np.array_equal(a, b) for a, b in zip(starts, start_frames)):
                    raise ValueError(f"Replays for seed {seed} did not share a start and both camera frames.")
                records[placement.label] = {"instruction": placement.instruction, "steps": len(actions), "outcome": outcome,
                                            "data": str(data_path.relative_to(args.output)), "sha256": digest(data_path)}
                print(f"Verified replay {seed} / {placement.label}: {len(actions)} observed actions", flush=True)
            pair_records.append({"seed": seed, "start_sha256": start_hash, "demonstrations": records})
    finally:
        for env in frame_envs:
            env.close()
    freeze(args.output / "summary.json", {"pairs": pair_records, "replay_verified": True,
                                          "pair_count": len(pair_records), "demonstrations": len(definitions) * len(pair_records)})


if __name__ == "__main__":
    main()
