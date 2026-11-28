#!/usr/bin/env python3
"""Collect Stage B baseline warm-up rollouts and structured failure telemetry."""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import platform
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_stage_a import (  # noqa: E402
    LIBERO_ROOT,
    OPENVLA_ROOT,
    atomic_json,
    file_sha256,
    git_is_dirty,
    git_revision,
    load_openvla,
    package_versions,
    write_libero_config,
)


@dataclass(frozen=True)
class StageBCollectConfig:
    model_family: str
    pretrained_checkpoint: str
    checkpoint_revision: str
    torch_dtype: str
    attention_implementation: str
    task_suite_name: str
    task_ids: list[int]
    warmup_state_ids: list[int]
    seed: int
    center_crop: bool
    load_in_8bit: bool
    load_in_4bit: bool
    num_steps_wait: int
    max_steps: int
    environment_resolution: int
    save_failure_videos: bool
    reflector: dict[str, Any]
    memory: dict[str, Any]
    unnorm_key: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "stage_b.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "stage_b")
    return parser.parse_args()


def load_config(path: Path) -> StageBCollectConfig:
    with path.open(encoding="utf-8") as handle:
        cfg = StageBCollectConfig(**json.load(handle))
    if cfg.model_family != "openvla" or cfg.task_suite_name != "libero_goal":
        raise ValueError("Stage B supports only OpenVLA on libero_goal")
    if len(cfg.task_ids) != 3 or len(set(cfg.task_ids)) != 3:
        raise ValueError("Stage B requires exactly three distinct task IDs")
    if not cfg.warmup_state_ids or len(set(cfg.warmup_state_ids)) != len(
        cfg.warmup_state_ids
    ):
        raise ValueError("Stage B requires one or more distinct warm-up states")
    if cfg.load_in_8bit and cfg.load_in_4bit:
        raise ValueError("load_in_8bit and load_in_4bit are mutually exclusive")
    if min(cfg.task_ids + cfg.warmup_state_ids) < 0:
        raise ValueError("task and state IDs cannot be negative")
    expected_mapping = {str(task): cfg.task_ids[(index + 1) % len(cfg.task_ids)] for index, task in enumerate(cfg.task_ids)}
    if cfg.memory.get("shuffled_task_mapping") != expected_mapping:
        raise ValueError(f"shuffled_task_mapping must be the fixed derangement {expected_mapping}")
    return cfg


def vector(value: Any) -> list[float]:
    return np.asarray(value, dtype=np.float64).round(8).tolist()


def observation_metrics(obs: dict[str, Any]) -> dict[str, Any]:
    return {
        "eef_pos": np.asarray(obs["robot0_eef_pos"], dtype=np.float64),
        "gripper_qpos": np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64),
        "object_positions": {
            key.removesuffix("_pos"): np.asarray(value, dtype=np.float64)
            for key, value in obs.items()
            if key.endswith("_pos")
            and not key.startswith("robot0_")
            and "to_robot0_eef" not in key
        },
        "object_eef_distances": {
            key.removesuffix("_to_robot0_eef_pos"): float(np.linalg.norm(value))
            for key, value in obs.items()
            if key.endswith("_to_robot0_eef_pos")
        },
    }


def summarize_telemetry(
    initial: dict[str, Any],
    samples: list[dict[str, Any]],
    actions: list[list[float]],
    success: bool,
) -> dict[str, Any]:
    final = samples[-1] if samples else initial
    eef_points = [initial["eef_pos"], *[sample["eef_pos"] for sample in samples]]
    eef_path_length = float(
        sum(np.linalg.norm(right - left) for left, right in zip(eef_points, eef_points[1:]))
    )
    object_names = sorted(initial["object_positions"])
    object_displacements = {
        name: float(
            np.linalg.norm(final["object_positions"].get(name, initial["object_positions"][name]) - initial["object_positions"][name])
        )
        for name in object_names
    }
    distance_names = sorted(initial["object_eef_distances"])
    minimum_eef_distances = {
        name: min(
            [initial["object_eef_distances"][name]]
            + [sample["object_eef_distances"].get(name, float("inf")) for sample in samples]
        )
        for name in distance_names
    }
    action_array = np.asarray(actions, dtype=np.float64) if actions else np.zeros((0, 7))
    sign_changes = 0
    if len(action_array) > 1:
        sign_changes = int(np.count_nonzero(np.diff(np.sign(action_array[:, -1]))))
    summary = {
        "success": success,
        "executed_steps": len(actions),
        "eef_path_length": round(eef_path_length, 6),
        "initial_eef_pos": vector(initial["eef_pos"]),
        "final_eef_pos": vector(final["eef_pos"]),
        "object_displacements": {key: round(value, 6) for key, value in object_displacements.items()},
        "minimum_object_eef_distances": {
            key: round(value, 6) for key, value in minimum_eef_distances.items()
        },
        "mean_translation_action_norm": round(
            float(np.linalg.norm(action_array[:, :3], axis=1).mean()) if len(action_array) else 0.0,
            6,
        ),
        "mean_rotation_action_norm": round(
            float(np.linalg.norm(action_array[:, 3:6], axis=1).mean()) if len(action_array) else 0.0,
            6,
        ),
        "gripper_close_command_fraction": round(
            float((action_array[:, -1] > 0).mean()) if len(action_array) else 0.0,
            6,
        ),
        "gripper_command_sign_changes": sign_changes,
    }
    largest_object = max(object_displacements, key=object_displacements.get) if object_displacements else None
    closest_object = min(minimum_eef_distances, key=minimum_eef_distances.get) if minimum_eef_distances else None
    summary["reflection_evidence"] = [
        f"The rollout did not satisfy the task after {len(actions)} executed steps.",
        f"The end effector traveled {eef_path_length:.4f} simulator units.",
        (
            f"The closest observed object-to-gripper distance was {minimum_eef_distances[closest_object]:.4f} for {closest_object}."
            if closest_object
            else "No object-to-gripper distance telemetry was available."
        ),
        (
            f"The largest object displacement was {object_displacements[largest_object]:.4f} for {largest_object}."
            if largest_object
            else "No object displacement telemetry was available."
        ),
        f"Close commands occupied {summary['gripper_close_command_fraction']:.3f} of actions with {sign_changes} command sign changes.",
        f"Mean translation and rotation action norms were {summary['mean_translation_action_norm']:.4f} and {summary['mean_rotation_action_norm']:.4f}.",
    ]
    return summary


def episode_path(output_dir: Path, task_id: int, state_id: int) -> Path:
    return output_dir / "episodes" / f"task_{task_id:02d}_state_{state_id:02d}.json"


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    output_dir = args.output_dir.resolve()
    cfg = load_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "episodes").mkdir(exist_ok=True)
    (output_dir / "first_images").mkdir(exist_ok=True)
    (output_dir / "videos").mkdir(exist_ok=True)
    write_libero_config()

    started_at = dt.datetime.now(dt.timezone.utc)
    manifest_path = output_dir / "collection_manifest.json"
    manifest: dict[str, Any] = {
        "stage": "B",
        "phase": "collect",
        "execution_status": "running",
        "started_at_utc": started_at.isoformat(),
        "config": dataclasses.asdict(cfg),
        "config_path": str(config_path),
        "source_revisions": {
            "project": git_revision(ROOT),
            "openvla": git_revision(OPENVLA_ROOT),
            "libero": git_revision(LIBERO_ROOT),
            "libero_para": git_revision(ROOT / "external" / "LIBERO-Para"),
        },
        "source_dirty": {
            "project": git_is_dirty(ROOT),
            "openvla": git_is_dirty(OPENVLA_ROOT),
            "libero": git_is_dirty(LIBERO_ROOT),
            "libero_para": git_is_dirty(ROOT / "external" / "LIBERO-Para"),
        },
        "implementation_sha256": {
            "config": file_sha256(config_path),
            "runner": file_sha256(Path(__file__).resolve()),
        },
        "software": package_versions(),
        "host": {
            "hostname": platform.node(),
            "python": platform.python_version(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        },
        "planned_rollouts": len(cfg.task_ids) * len(cfg.warmup_state_ids),
        "completed_rollouts": 0,
    }
    atomic_json(manifest_path, manifest)

    import imageio.v2 as imageio
    import torch
    from libero.libero import benchmark

    from experiments.robot.libero.libero_utils import (
        get_libero_dummy_action,
        get_libero_env,
        get_libero_image,
        quat2axisangle,
    )
    from experiments.robot.robot_utils import (
        get_action,
        get_image_resize_size,
        invert_gripper_action,
        normalize_gripper_action,
        set_seed_everywhere,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Stage B collection requires an allocated CUDA GPU")
    manifest["host"].update(
        {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            "gpu_compute_capability": list(torch.cuda.get_device_capability(0)),
        }
    )
    atomic_json(manifest_path, manifest)

    set_seed_everywhere(cfg.seed)
    suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    if max(cfg.task_ids) >= suite.n_tasks:
        raise IndexError("A configured task ID is outside the suite")
    model, processor = load_openvla(cfg)
    unnorm_key = cfg.task_suite_name
    if unnorm_key not in model.norm_stats and f"{unnorm_key}_no_noops" in model.norm_stats:
        unnorm_key = f"{unnorm_key}_no_noops"
    if unnorm_key not in model.norm_stats:
        raise KeyError(f"Checkpoint has no action statistics for {unnorm_key}")
    object.__setattr__(cfg, "unnorm_key", unnorm_key)
    resize_size = get_image_resize_size(cfg)

    episode_records: list[dict[str, Any]] = []
    runtime_errors: list[str] = []
    started = time.perf_counter()
    for task_id in cfg.task_ids:
        task = suite.get_task(task_id)
        initial_states = suite.get_task_init_states(task_id)
        for state_id in cfg.warmup_state_ids:
            record_path = episode_path(output_dir, task_id, state_id)
            if record_path.exists():
                with record_path.open(encoding="utf-8") as handle:
                    existing = json.load(handle)
                if existing.get("execution_status") == "completed":
                    episode_records.append(existing)
                    continue
            record: dict[str, Any] = {
                "execution_status": "running",
                "condition": "baseline",
                "task_id": task_id,
                "initial_state_id": state_id,
                "seed": cfg.seed,
                "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
            atomic_json(record_path, record)
            env = None
            try:
                if state_id >= len(initial_states):
                    raise IndexError(f"state {state_id} outside available count {len(initial_states)}")
                env, task_description = get_libero_env(
                    task, cfg.model_family, resolution=cfg.environment_resolution
                )
                env.reset()
                obs = env.set_init_state(initial_states[state_id])
                for _ in range(cfg.num_steps_wait):
                    obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))

                first_image = get_libero_image(obs, resize_size)
                first_image_path = output_dir / "first_images" / f"task_{task_id:02d}_state_{state_id:02d}.png"
                imageio.imwrite(first_image_path, first_image)
                initial_metrics = observation_metrics(obs)
                telemetry_samples: list[dict[str, Any]] = []
                actions: list[list[float]] = []
                replay_images: list[np.ndarray] = []
                success = False

                for _step in range(cfg.max_steps):
                    image = get_libero_image(obs, resize_size)
                    replay_images.append(image)
                    observation = {
                        "full_image": image,
                        "state": np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        ),
                    }
                    action = get_action(
                        cfg, model, observation, task_description, processor=processor
                    )
                    action = normalize_gripper_action(action, binarize=True)
                    action = invert_gripper_action(action)
                    action_list = action.tolist()
                    actions.append(action_list)
                    obs, _, done, _ = env.step(action_list)
                    telemetry_samples.append(observation_metrics(obs))
                    if done:
                        success = True
                        break

                video_path = None
                if cfg.save_failure_videos and not success and replay_images:
                    video_path = output_dir / "videos" / f"task_{task_id:02d}_state_{state_id:02d}.mp4"
                    imageio.mimsave(video_path, replay_images, fps=30)
                record.update(
                    {
                        "execution_status": "completed",
                        "outcome": "success" if success else "policy_failure",
                        "task_description": task_description,
                        "available_initial_states": len(initial_states),
                        "first_image_path": str(first_image_path),
                        "video_path": str(video_path) if video_path else None,
                        "actions": actions,
                        "telemetry": summarize_telemetry(
                            initial_metrics, telemetry_samples, actions, success
                        ),
                    }
                )
            except Exception as exc:
                record.update(
                    {
                        "execution_status": "runtime_error",
                        "outcome": "runtime_error",
                        "error": {
                            "type": type(exc).__name__,
                            "message": str(exc),
                            "traceback": traceback.format_exc(),
                        },
                    }
                )
                runtime_errors.append(str(record_path))
            finally:
                if env is not None:
                    env.close()
                record["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
                atomic_json(record_path, record)
            episode_records.append(record)
            manifest["completed_rollouts"] = sum(
                item.get("execution_status") == "completed" for item in episode_records
            )
            manifest["runtime_error_count"] = len(runtime_errors)
            atomic_json(manifest_path, manifest)

    successes = sum(item.get("outcome") == "success" for item in episode_records)
    failures = sum(item.get("outcome") == "policy_failure" for item in episode_records)
    manifest.update(
        {
            "execution_status": "failed" if runtime_errors else "completed",
            "finished_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "completed_rollouts": successes + failures,
            "successes": successes,
            "policy_failures": failures,
            "runtime_errors": runtime_errors,
            "episode_files": [
                str(episode_path(output_dir, task_id, state_id))
                for task_id in cfg.task_ids
                for state_id in cfg.warmup_state_ids
            ],
        }
    )
    atomic_json(manifest_path, manifest)
    print(json.dumps({key: manifest[key] for key in ("execution_status", "successes", "policy_failures", "runtime_errors")}, indent=2))
    return 1 if runtime_errors else 0


def entrypoint() -> int:
    try:
        return main()
    except Exception as exc:
        args = parse_args()
        manifest_path = args.output_dir.resolve() / "collection_manifest.json"
        manifest: dict[str, Any] = {}
        if manifest_path.exists():
            with manifest_path.open(encoding="utf-8") as handle:
                manifest = json.load(handle)
        manifest.update(
            {
                "stage": "B",
                "phase": "collect",
                "execution_status": "failed",
                "finished_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            }
        )
        atomic_json(manifest_path, manifest)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(entrypoint())
