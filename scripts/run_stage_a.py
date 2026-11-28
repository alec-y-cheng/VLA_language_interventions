#!/usr/bin/env python3
"""Run one complete OpenVLA episode on one fixed LIBERO-Goal state."""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
OPENVLA_ROOT = ROOT / "external" / "openvla"
LIBERO_ROOT = ROOT / "external" / "LIBERO"

# LIBERO creates its config during import. Point it at project-local scratch
# state and create the config non-interactively before importing the package.
LIBERO_CONFIG_DIR = ROOT / ".libero"
os.environ.setdefault("LIBERO_CONFIG_PATH", str(LIBERO_CONFIG_DIR))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

sys.path.insert(0, str(OPENVLA_ROOT))
sys.path.insert(0, str(LIBERO_ROOT))


@dataclass(frozen=True)
class StageAConfig:
    model_family: str
    pretrained_checkpoint: str
    checkpoint_revision: str
    torch_dtype: str
    attention_implementation: str
    task_suite_name: str
    task_id: int
    initial_state_id: int
    seed: int
    center_crop: bool
    load_in_8bit: bool
    load_in_4bit: bool
    num_steps_wait: int
    max_steps: int
    environment_resolution: int
    save_video: bool
    unnorm_key: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "stage_a.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "stage_a")
    return parser.parse_args()


def load_config(path: Path) -> StageAConfig:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    cfg = StageAConfig(**value)
    if cfg.model_family != "openvla":
        raise ValueError("Stage A supports only model_family=openvla")
    if cfg.task_suite_name != "libero_goal":
        raise ValueError("Stage A is fixed to the libero_goal suite")
    if cfg.load_in_8bit and cfg.load_in_4bit:
        raise ValueError("load_in_8bit and load_in_4bit are mutually exclusive")
    if min(cfg.task_id, cfg.initial_state_id, cfg.num_steps_wait, cfg.max_steps) < 0:
        raise ValueError("task/state/step values cannot be negative")
    return cfg


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def git_revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def git_is_dirty(path: Path) -> bool:
    return bool(
        subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain"], text=True
        ).strip()
    )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_versions() -> dict[str, str]:
    names = [
        "flash-attn",
        "huggingface-hub",
        "mujoco",
        "numpy",
        "robosuite",
        "tensorflow",
        "torch",
        "transformers",
    ]
    return {name: importlib.metadata.version(name) for name in names}


def write_libero_config() -> None:
    package_root = LIBERO_ROOT / "libero" / "libero"
    LIBERO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_path = LIBERO_CONFIG_DIR / "config.yaml"
    paths = {
        "benchmark_root": package_root,
        "bddl_files": package_root / "bddl_files",
        "init_states": package_root / "init_files",
        "datasets": LIBERO_ROOT / "libero" / "datasets",
        "assets": package_root / "assets",
    }
    # Concurrent rollouts share this file. Publish complete YAML in one rename.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=LIBERO_CONFIG_DIR, delete=False) as handle:
        handle.write("".join(f"{key}: {value}\n" for key, value in paths.items()))
        temporary = Path(handle.name)
    try:
        os.replace(temporary, config_path)
    finally:
        temporary.unlink(missing_ok=True)


def load_openvla(cfg: StageAConfig):
    import torch
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

    dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    if cfg.torch_dtype not in dtypes:
        raise ValueError(f"Unsupported torch_dtype: {cfg.torch_dtype}")

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    model = AutoModelForVision2Seq.from_pretrained(
        cfg.pretrained_checkpoint,
        revision=cfg.checkpoint_revision,
        attn_implementation=cfg.attention_implementation,
        torch_dtype=dtypes[cfg.torch_dtype],
        load_in_8bit=cfg.load_in_8bit,
        load_in_4bit=cfg.load_in_4bit,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if not cfg.load_in_8bit and not cfg.load_in_4bit:
        model = model.to(torch.device("cuda:0"))
    processor = AutoProcessor.from_pretrained(
        cfg.pretrained_checkpoint,
        revision=cfg.checkpoint_revision,
        trust_remote_code=True,
    )
    return model, processor


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config.resolve())
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "result.json"
    write_libero_config()

    started_at = dt.datetime.now(dt.timezone.utc)
    started = time.perf_counter()
    result: dict[str, Any] = {
        "stage": "A",
        "execution_status": "running",
        "task_success": None,
        "started_at_utc": started_at.isoformat(),
        "config_path": str(args.config.resolve()),
        "config": dataclasses.asdict(cfg),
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
            "config": file_sha256(args.config.resolve()),
            "runner": file_sha256(Path(__file__).resolve()),
            "requirements": file_sha256(ROOT / "requirements" / "stage_a.txt"),
            "slurm_script": file_sha256(ROOT / "scripts" / "slurm" / "stage_a.sbatch"),
        },
        "software": package_versions(),
        "host": {
            "hostname": platform.node(),
            "python": platform.python_version(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        },
    }
    atomic_json(result_path, result)

    env = None
    try:
        import imageio.v2 as imageio
        import numpy as np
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
            raise RuntimeError("Stage A requires an allocated CUDA GPU")
        result["host"].update(
            {
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                "gpu_compute_capability": list(torch.cuda.get_device_capability(0)),
            }
        )

        set_seed_everywhere(cfg.seed)
        task_suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
        if cfg.task_id >= task_suite.n_tasks:
            raise IndexError(f"task_id {cfg.task_id} is outside suite size {task_suite.n_tasks}")
        task = task_suite.get_task(cfg.task_id)
        initial_states = task_suite.get_task_init_states(cfg.task_id)
        if cfg.initial_state_id >= len(initial_states):
            raise IndexError(
                f"initial_state_id {cfg.initial_state_id} is outside state count {len(initial_states)}"
            )

        model, processor = load_openvla(cfg)
        unnorm_key = cfg.task_suite_name
        if unnorm_key not in model.norm_stats and f"{unnorm_key}_no_noops" in model.norm_stats:
            unnorm_key = f"{unnorm_key}_no_noops"
        if unnorm_key not in model.norm_stats:
            raise KeyError(f"OpenVLA checkpoint has no action statistics for {unnorm_key}")
        object.__setattr__(cfg, "unnorm_key", unnorm_key)

        resize_size = get_image_resize_size(cfg)
        env, task_description = get_libero_env(
            task, cfg.model_family, resolution=cfg.environment_resolution
        )
        env.reset()
        obs = env.set_init_state(initial_states[cfg.initial_state_id])
        replay_images: list[np.ndarray] = []
        actions: list[list[float]] = []
        first_action: list[float] | None = None
        image_shape: list[int] | None = None

        for _ in range(cfg.num_steps_wait):
            obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))

        task_success = False
        for _step in range(cfg.max_steps):
            image = get_libero_image(obs, resize_size)
            if image_shape is None:
                image_shape = list(image.shape)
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
            action = get_action(cfg, model, observation, task_description, processor=processor)
            action = normalize_gripper_action(action, binarize=True)
            action = invert_gripper_action(action)
            action_list = action.tolist()
            if first_action is None:
                first_action = action_list
            actions.append(action_list)
            obs, _, done, _ = env.step(action_list)
            if done:
                task_success = True
                break

        video_path = None
        if cfg.save_video and replay_images:
            video_path = output_dir / "rollout.mp4"
            imageio.mimsave(video_path, replay_images, fps=30)

        result.update(
            {
                "execution_status": "completed",
                "task_success": task_success,
                "task": {
                    "task_id": cfg.task_id,
                    "description": task_description,
                    "initial_state_id": cfg.initial_state_id,
                    "available_initial_states": len(initial_states),
                },
                "model": {
                    "checkpoint": cfg.pretrained_checkpoint,
                    "checkpoint_revision": cfg.checkpoint_revision,
                    "torch_dtype": cfg.torch_dtype,
                    "attention_implementation": cfg.attention_implementation,
                    "unnorm_key": unnorm_key,
                },
                "rollout": {
                    "executed_steps": len(actions),
                    "first_action": first_action,
                    "preprocessed_image_shape": image_shape,
                    "actions": actions,
                    "video_path": str(video_path) if video_path else None,
                },
            }
        )
    except Exception as exc:
        result.update(
            {
                "execution_status": "failed",
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            }
        )
        raise
    finally:
        if env is not None:
            env.close()
        result["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        atomic_json(result_path, result)

    print(json.dumps({key: result[key] for key in ("execution_status", "task_success", "elapsed_seconds")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
