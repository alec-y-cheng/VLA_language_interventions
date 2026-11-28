"""Export verified counterfactual episodes using the official Goal RLDS schema."""

import argparse
import hashlib
from pathlib import Path

from feedback_intervention.common import digest, freeze, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, action="append", required=True,
                        help="Verified collection directory. Repeat to combine shards.")
    parser.add_argument("--reference-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import numpy as np
    import tensorflow_datasets as tfds
    from scripts import run_stage_a  # Registers the pinned OpenVLA and LIBERO checkouts.
    from libero.libero import benchmark
    from prismatic.vla.datasets.rlds.dataset import make_dataset_from_rlds
    from prismatic.vla.datasets.rlds.oxe.transforms import libero_dataset_transform
    from prismatic.vla.datasets.rlds.utils.data_utils import NormalizationType

    reference = tfds.builder_from_directory(str(args.reference_dataset))
    statistics_paths = sorted(args.reference_dataset.glob("dataset_statistics_*.json"))
    if len(statistics_paths) != 1:
        raise ValueError("Expected one official Goal statistics file from the canonical smoke run.")
    statistics_path = statistics_paths[0]
    stats = read_json(statistics_path)["action"]
    low, high = np.asarray(stats["q01"][:6]), np.asarray(stats["q99"][:6])
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    benchmark_starts = [state for task_id in range(suite.get_num_tasks())
                        for state in suite.get_task_init_states(task_id)]
    benchmark_hashes = {hashlib.sha256(np.asarray(state, dtype=np.float64).tobytes()).hexdigest()
                        for state in benchmark_starts}
    episodes = {}
    source_digests = {}
    seen_starts = set()
    expected_instructions = None
    for root in args.pilot:
        summary_path = root / "summary.json"
        summary = read_json(summary_path)
        if not summary["replay_verified"] or len(summary["pairs"]) != summary["pair_count"]:
            raise ValueError(f"Expected a complete camera-replay verification at {root}.")
        source_digests[str(summary_path)] = digest(summary_path)
        before = len(episodes)
        for pair in summary["pairs"]:
            if pair["start_sha256"] in seen_starts:
                raise ValueError(f"Duplicate start at {root} / {pair['seed']}.")
            seen_starts.add(pair["start_sha256"])
            records = pair["demonstrations"].values()
            instructions = {record["instruction"] for record in records}
            if expected_instructions is None:
                expected_instructions = instructions
            if instructions != expected_instructions or len(instructions) != len(records):
                raise ValueError(f"The goal cohort differs at {root} / {pair['seed']}.")
            for record in records:
                path = root / record["data"]
                if record["outcome"] != {"intended": True, "fallback": False} or digest(path) != record["sha256"]:
                    raise ValueError(f"Demo failed integrity or outcome checks at {path}.")
                if record["data"] in episodes:
                    raise ValueError(f"Duplicate demonstration path at {path}.")
                with np.load(path, allow_pickle=False) as data:
                    start = data["initial_state"]
                    if hashlib.sha256(start.tobytes()).hexdigest() != pair["start_sha256"]:
                        raise ValueError(f"Demo start differs from paired start at {path}.")
                    if hashlib.sha256(np.asarray(start, dtype=np.float64).tobytes()).hexdigest() in benchmark_hashes:
                        raise ValueError(f"Demo start overlaps a benchmark state at {path}.")
                episodes[record["data"]] = (path, record)
        if len(episodes) - before != summary["demonstrations"]:
            raise ValueError(f"Unexpected demonstration count at {root}.")

    class LiberoGoalCounterfactual(tfds.core.GeneratorBasedBuilder):
        VERSION = tfds.core.Version("1.0.0")

        def _info(self):
            return tfds.core.DatasetInfo(builder=self, features=reference.info.features)

        def _split_generators(self, dl_manager):
            return {"train": self._generate_examples()}

        def _generate_examples(self):
            for name, (path, record) in episodes.items():
                with np.load(path, allow_pickle=False) as data:
                    observations = {key: data[key] for key in ("image", "wrist_image", "state", "joint_state")}
                    # Match OpenVLA's official LIBERO HDF5-to-RLDS conversion.
                    for key in ("image", "wrist_image"):
                        observations[key] = observations[key][:, ::-1, ::-1].copy()
                    actions = data["actions"]
                    count = record["steps"]
                    if actions.shape != (count, 7) or any(len(value) != count for value in observations.values()):
                        raise ValueError(f"Observation and action lengths disagree for {name}.")
                    yield name, {
                        "episode_metadata": {"file_path": name},
                        "steps": [
                            {"observation": {key: value[index] for key, value in observations.items()},
                             "language_instruction": record["instruction"], "action": actions[index],
                             "is_first": index == 0, "is_last": index == count - 1,
                             "is_terminal": index == count - 1, "discount": float(index < count - 1),
                             "reward": float(index == count - 1)}
                            for index in range(count)
                        ],
                    }

    source_signature = next(iter(source_digests.values())) if len(source_digests) == 1 else source_digests
    manifest = {"source_summary_sha256": source_signature,
                "schema_sha256": digest(args.reference_dataset / "features.json"),
                "normalization_sha256": digest(statistics_path)}
    freeze(args.output / "inputs.json", manifest)
    builder = LiberoGoalCounterfactual(data_dir=str(args.output))
    builder.download_and_prepare()
    exported = tfds.builder_from_directory(str(builder.data_path))
    seen = set()
    transition_count = 0
    clipped_steps = 0
    for episode in exported.as_dataset(split="train"):
        name = episode["episode_metadata"]["file_path"].numpy().decode()
        if name in seen or name not in episodes:
            raise ValueError(f"RLDS readback found an unexpected or duplicate episode: {name}")
        seen.add(name)
        path, record = episodes[name]
        steps = list(episode["steps"].as_numpy_iterator())
        if len(steps) != record["steps"] or not steps[0]["is_first"] or not steps[-1]["is_terminal"]:
            raise ValueError(f"RLDS steps or terminal flags differ for {name}.")
        if any(step["observation"]["image"].shape != (256, 256, 3)
               or step["observation"]["wrist_image"].shape != (256, 256, 3)
               or step["language_instruction"].decode() != record["instruction"] for step in steps):
            raise ValueError(f"RLDS observations or instruction differ for {name}.")
        with np.load(path, allow_pickle=False) as original:
            actions = np.stack([step["action"] for step in steps])
            np.testing.assert_array_equal(actions, original["actions"])
            for key in ("image", "wrist_image"):
                expected = original[key][0, ::-1, ::-1].astype(np.int16)
                decoded = steps[0]["observation"][key].astype(np.int16)
                if np.abs(expected - decoded).mean() > 6:
                    raise ValueError(f"Exported camera orientation or encoding differs for {name} / {key}.")
            clipped_steps += int(np.count_nonzero(((actions[:, :6] < low) | (actions[:, :6] > high)).any(axis=1)))
        transition_count += len(steps)
    if seen != episodes.keys():
        raise ValueError("RLDS readback missed demonstrations.")

    dataset, _ = make_dataset_from_rlds(
        builder.name, str(args.output), train=True, shuffle=False,
        standardize_fn=libero_dataset_transform, image_obs_keys={"primary": "image"},
        language_key="language_instruction", dataset_statistics=str(statistics_path),
        action_proprio_normalization_type=NormalizationType.BOUNDS_Q99,
        num_parallel_reads=1, num_parallel_calls=1,
    )
    instructions = set()
    for trajectory in dataset.iterator():
        actions = trajectory["action"]
        if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
            raise ValueError("OpenVLA's RLDS loader returned invalid actions.")
        instructions.add(trajectory["task"]["language_instruction"][0].decode())
    if instructions != expected_instructions:
        raise ValueError("OpenVLA's RLDS loader did not see every instruction label.")
    result = {"dataset_dir": str(builder.data_path), "episodes": len(seen), "transitions": transition_count,
              "paired_starts": len(seen_starts), "rlds_readback_verified": True,
              "openvla_loader_verified": True, "steps_outside_goal_action_bounds": clipped_steps,
              "benchmark_starts_checked": len(benchmark_starts)}
    freeze(args.output / "summary.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
