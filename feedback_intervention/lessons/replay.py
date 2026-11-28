"""Replay saved original-OpenVLA warm-up actions and capture terminal evidence."""

import argparse
from pathlib import Path

from feedback_intervention.common import (
    ARTIFACTS, ROOT, WARMUP, digest, freeze, read_json, validate_evidence,
)
from feedback_intervention.simulator import diagnostic_checks, image_hash, reset, runtime, summarize_checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "warmup_evidence.json")
    parser.add_argument("--warmup", type=Path, default=WARMUP)
    parser.add_argument("--text-only", action="store_true", help="Replay without loading cameras.")
    args = parser.parse_args()

    import imageio.v2 as imageio
    import numpy as np
    from scripts.run_stage_a import git_revision
    from scripts.run_stage_b_collect import observation_metrics, summarize_telemetry

    cfg, suite, libero, robot = runtime()
    source = read_json(args.warmup / "collection_manifest.json")
    for name, checkout in (("openvla", "openvla"), ("libero", "LIBERO")):
        if source["source_revisions"][name] != git_revision(ROOT / "external" / checkout):
            raise ValueError(f"Replay source revision differs from collection for {name}.")
    for name in ("pretrained_checkpoint", "checkpoint_revision", "seed", "num_steps_wait",
                 "max_steps", "environment_resolution"):
        if source["config"][name] != getattr(cfg, name):
            raise ValueError(f"Replay config differs from collection for {name}.")
    paths = sorted((args.warmup / "episodes").glob("task_*_state_*.json"))
    episodes = [read_json(path) for path in paths]
    validate_evidence({"records": [
        {**episode, "state_id": episode["initial_state_id"]} for episode in episodes
    ]})
    records = []
    for path, episode in zip(paths, episodes):
        task_id, state_id = episode["task_id"], episode["initial_state_id"]
        env, description, obs = reset(cfg, suite, libero, robot, task_id, state_id,
                                      episode["seed"], camera=not args.text_only)
        try:
            original = episode["telemetry"]
            actions = episode["actions"]
            if len(actions) != original["executed_steps"]:
                raise ValueError(f"Saved action count disagrees with telemetry in {path}.")
            initial = observation_metrics(obs)
            checks = [diagnostic_checks(env.env, task_id)]
            samples = []
            initial_hash = None
            if not args.text_only:
                initial_frame = libero.get_libero_image(obs, robot.get_image_resize_size(cfg))
                initial_hash = image_hash(initial_frame)
                reference = imageio.imread(episode["first_image_path"])
                if reference.shape != initial_frame.shape:
                    raise ValueError(f"Replay initial image shape differs for {path.stem}.")
                mean_error = np.abs(initial_frame.astype(float) - reference.astype(float)).mean()
                if mean_error > 3:
                    raise ValueError(f"Replay initial image mean absolute pixel error {mean_error:.2f} for {path.stem}.")
            for index, action in enumerate(actions, start=1):
                obs, _, done, _ = env.step(action)
                samples.append(observation_metrics(obs))
                checks.append(diagnostic_checks(env.env, task_id))
                if done and index != len(actions):
                    raise ValueError(f"Replay reached official success early for {path.stem}.")
            success = bool(env.check_success())
            telemetry = summarize_telemetry(initial, samples, actions, success)
            if success != original["success"] or any(
                not np.allclose(telemetry[key], original[key], atol=1e-3)
                for key in ("final_eef_pos", "eef_path_length")
            ):
                raise ValueError(f"Replay outcome or motion does not match the original for {path.stem}.")
            terminal_image = None
            terminal_hash = None
            if not args.text_only:
                frame = libero.get_libero_image(obs, robot.get_image_resize_size(cfg))
                terminal_image = args.output.parent / "terminal_images" / f"{path.stem}.png"
                terminal_image.parent.mkdir(parents=True, exist_ok=True)
                if terminal_image.exists() and image_hash(imageio.imread(terminal_image)) != image_hash(frame):
                    raise ValueError(f"Archived terminal image differs for {path.stem}.")
                if not terminal_image.exists():
                    imageio.imwrite(terminal_image, frame)
                terminal_hash = digest(terminal_image)
            records.append({
                "id": path.stem, "task_id": task_id, "state_id": state_id, "task_instruction": description,
                "outcome": episode["outcome"], "source_sha256": digest(path),
                "checks": summarize_checks(checks), "trajectory_summary": telemetry["reflection_evidence"] if not success else [],
                "initial_image_sha256": initial_hash,
                "terminal_image": str(terminal_image.resolve()) if terminal_image else None,
                "terminal_image_sha256": terminal_hash,
            })
            print(f"Verified {path.stem} ({episode['outcome']})", flush=True)
        finally:
            env.close()
    freeze(args.output, {
        "records": records, "collection_manifest_sha256": digest(args.warmup / "collection_manifest.json"),
        "checkpoint": cfg.pretrained_checkpoint, "checkpoint_revision": cfg.checkpoint_revision,
    })


if __name__ == "__main__":
    main()
