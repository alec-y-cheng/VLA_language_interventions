"""Read the verified scripted data and pair the two arms' training draws."""

import argparse
from collections import Counter
from pathlib import Path

from feedback_intervention.common import SEED, digest, freeze, read_json


CHEESE_BOWL = "put the cream cheese in the bowl"
CHEESE_PLATE = "put the cream cheese on the plate"
GOALS = (CHEESE_BOWL, CHEESE_PLATE, "put the bowl on the plate", "put the bowl on the stove")


def sample_draws(seed, starts):
    import numpy as np

    rng = np.random.default_rng(seed)
    while True:
        for slot in rng.permutation(len(GOALS)):
            yield starts[int(rng.integers(len(starts)))], GOALS[slot], float(rng.random())


def instruction_for(arm, requested):
    return CHEESE_BOWL if arm == "canonical_only" and requested == CHEESE_PLATE else requested


def goal_statistics(data_root):
    directory = data_root / "libero_goal_no_noops" / read_json(data_root / "dataset.json")["version"]
    paths = sorted(directory.glob("dataset_statistics_*.json"))
    if len(paths) != 1:
        raise ValueError("Expected the canonical Goal normalization statistics.")
    return paths[0]


def read_pool(scripted_root, statistics_path):
    import dlimp as dl
    import numpy as np
    import tensorflow_datasets as tfds
    from prismatic.vla.datasets.rlds.oxe.transforms import libero_dataset_transform
    from prismatic.vla.datasets.rlds.utils.data_utils import NormalizationType, normalize_action_and_proprio, tree_map

    report = read_json(scripted_root / "summary.json")
    provenance = read_json(scripted_root / "inputs.json")
    if not report["openvla_loader_verified"] or provenance["normalization_sha256"] != digest(statistics_path):
        raise ValueError("Scripted data or its Goal normalization has not been verified.")
    stats = tree_map(np.array, read_json(statistics_path))
    builder = tfds.builder_from_directory(report["dataset_dir"])
    source = dl.DLataset.from_rlds(builder, split="train", shuffle=False, num_parallel_reads=1)
    source = source.traj_map(libero_dataset_transform, num_parallel_calls=1)
    source = source.traj_map(lambda trajectory: normalize_action_and_proprio(
        trajectory, stats, NormalizationType.BOUNDS_Q99), num_parallel_calls=1)
    pool = {}
    count = 0
    for trajectory in source.iterator(prefetch=1):
        path = Path(trajectory["traj_metadata"]["episode_metadata"]["file_path"][0].decode())
        start = int(path.parent.name)
        instruction = trajectory["language_instruction"][0].decode().strip().lower()
        actions = trajectory["action"]
        images = trajectory["observation"]["image"]
        cohort = pool.setdefault(start, {})
        if instruction in cohort or not len(images) or actions.shape != (len(images), 7) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid physical trajectory {path}.")
        cohort[instruction] = (images, actions)
        count += len(actions)
    if (len(pool) != report["paired_starts"] or count != report["transitions"] or
            any(set(cohort) != set(GOALS) for cohort in pool.values())):
        raise ValueError("Scripted cohort is incomplete or its labels differ from the four-goal training plan.")
    return pool


def scripted_sample(pool, draw, arm, resize_size):
    import dlimp as dl
    import tensorflow as tf

    start, requested, phase = draw
    instruction = instruction_for(arm, requested)
    images, actions = pool[start][instruction]
    index = int(phase * len(actions))
    image = tf.io.decode_jpeg(images[index], channels=3)
    image = dl.transforms.resize_image(image, size=resize_size).numpy()
    return {"dataset_name": b"libero_goal_counterfactual", "observation": {"image_primary": image[None]},
            "task": {"language_instruction": instruction.encode()}, "action": actions[index:index + 1]}, instruction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--scripted-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scripts import run_stage_a  # Registers the pinned OpenVLA checkout.

    stats = goal_statistics(args.data_root)
    pool = read_pool(args.scripted_root, stats)
    arms = ("canonical_only", "counterfactual")
    counts = {arm: Counter() for arm in arms}
    draws = sample_draws(SEED, sorted(pool))
    for _ in range(16):
        draw = next(draws)
        for arm in arms:
            sample, instruction = scripted_sample(pool, draw, arm, (224, 224))
            if sample["observation"]["image_primary"].shape != (1, 224, 224, 3) or sample["action"].shape != (1, 7):
                raise ValueError("Scripted example does not match the OpenVLA batch shape.")
            counts[arm][instruction] += 1
    if counts["canonical_only"].get(CHEESE_PLATE) or counts["counterfactual"].get(CHEESE_PLATE) != 4:
        raise ValueError("Alternate goal sampling differs from the paired schedule.")
    report = {"starts": len(pool), "script_sha256": digest(__file__), "scripted_summary_sha256":
              digest(args.scripted_root / "summary.json"), "normalization_sha256": digest(stats),
              "sample_counts": {arm: dict(counter) for arm, counter in counts.items()}}
    freeze(args.output, report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
