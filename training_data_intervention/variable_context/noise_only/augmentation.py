"""Apply neutral context per trajectory with the original action targets."""

import argparse
from collections import Counter
from itertools import islice
from pathlib import Path

from feedback_intervention.common import ROOT, SEED, digest, freeze, read_json
from feedback_intervention.evaluate import policy_prompt, separated_context_prompt, with_context
from training_data_intervention.counterfactual import mix
from training_data_intervention.variable_context.noise_only.prepare import prefix_prompt


SEPARATOR = "\x1f"


def signature(bank_path, statistics_path):
    return {"noise_bank_sha256": digest(bank_path), "normalization_sha256": digest(statistics_path),
            "augmentation_sha256": digest(__file__), "clean_probability": 0.5,
            "prefix_probability": 0.25, "suffix_probability": 0.25}


class NoiseBank:
    def __init__(self, path, checkpoint, revision):
        import tensorflow as tf

        self.tf = tf
        bank = read_json(path)
        if (bank["checkpoint"], bank["revision"]) != (checkpoint, revision):
            raise ValueError("Noise notes were calibrated with a different OpenVLA tokenizer.")
        notes = [entry["text"].strip().lower() for entry in bank["notes"]]
        if not notes or any(not note or SEPARATOR in note or "\n" in note or "<" in note for note in notes):
            raise ValueError("Expected nonempty, single-line neutral notes.")
        self.variants = tf.constant([""] * (2 * len(notes)) + [
            f"{SEPARATOR}{position}{SEPARATOR}{note}" for position in ("prefix", "suffix") for note in notes
        ])
        self.scripted_choices = {}

    def annotation(self, episode_id, seed):
        tf = self.tf
        index = tf.random.stateless_uniform(
            (), seed=tf.stack([seed, tf.cast(episode_id, tf.int32)]),
            maxval=tf.size(self.variants), dtype=tf.int32,
        )
        return self.variants[index]

    def wrap_standardizer(self, standardize):
        def annotate(trajectory):
            trajectory = standardize(trajectory)
            note = self.annotation(trajectory["_traj_index"][0], SEED)
            trajectory["language_instruction"] = self.tf.strings.join([trajectory["language_instruction"], note])
            return trajectory

        return annotate

    def add_to_scripted(self, sample, start, instruction):
        episode_id = start * len(mix.GOALS) + mix.GOALS.index(instruction)
        if episode_id not in self.scripted_choices:
            self.scripted_choices[episode_id] = self.annotation(episode_id, SEED + 1).numpy()
        sample["task"]["language_instruction"] += self.scripted_choices[episode_id]


def prompt_builder():
    from prismatic.models.backbones.llm.prompting import PurePromptBuilder

    class ContextPromptBuilder(PurePromptBuilder):
        def add_turn(self, role, message):
            if role == "human" and SEPARATOR in message:
                question, position, note = message.removesuffix("?").split(SEPARATOR)
                question += "?"
                context = f"context: {note}"
                message = f"{context}\n{question}" if position == "prefix" else f"{question}\n{context}"
            return super().add_turn(role, message)

    return ContextPromptBuilder


def build_dataset(annotations, statistics, *args, **kwargs):
    import dlimp as dl
    from prismatic.vla.datasets import RLDSDataset
    from prismatic.vla.datasets.rlds.dataset import (
        apply_frame_transforms, apply_per_dataset_frame_transforms, apply_trajectory_transforms, make_dataset_from_rlds,
    )

    class ContextDataset(RLDSDataset):
        def make_dataset(self, rlds_config):
            (settings,) = rlds_config["dataset_kwargs_list"]
            settings = dict(settings)
            per_dataset = settings.pop("dataset_frame_transform_kwargs", {})
            settings["standardize_fn"] = annotations.wrap_standardizer(settings["standardize_fn"])
            train = rlds_config["train"]
            dataset, stats = make_dataset_from_rlds(
                **settings, train=train, dataset_statistics=str(statistics), num_parallel_calls=1, num_parallel_reads=1,
            )
            dataset = apply_trajectory_transforms(
                dataset.repeat(), **rlds_config["traj_transform_kwargs"], num_parallel_calls=1, train=train,
            ).flatten(num_parallel_calls=1)
            dataset = apply_per_dataset_frame_transforms(dataset, **per_dataset)
            dataset = dl.DLataset.sample_from_datasets([dataset], [1.0])
            buffer = rlds_config["shuffle_buffer_size"]
            if not train:
                dataset = dataset.take(buffer).cache()
            dataset = apply_frame_transforms(dataset.shuffle(buffer), **rlds_config["frame_transform_kwargs"], train=train)
            return dataset.with_ram_budget(1), int(stats["num_transitions"]), {settings["name"]: stats}

    return ContextDataset(*args, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--noise-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scripts import run_stage_a  # Registers the pinned OpenVLA checkout.
    import numpy as np
    from transformers import AutoTokenizer
    from prismatic.vla.action_tokenizer import ActionTokenizer
    from prismatic.vla.datasets import RLDSBatchTransform

    cfg = read_json(ROOT / "configs/stage_b_full_warmup.json")
    checkpoint, revision = cfg["pretrained_checkpoint"], cfg["checkpoint_revision"]
    annotations = NoiseBank(args.noise_bank, checkpoint, revision)
    statistics = mix.goal_statistics(args.data_root)
    builder_type = prompt_builder()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    transform = RLDSBatchTransform(ActionTokenizer(tokenizer), tokenizer, np.asarray, builder_type)
    instruction = "put the cream cheese in the bowl"
    note = read_json(args.noise_bank)["notes"][0]["text"].lower()
    expected_prompts = {
        "clean": policy_prompt(instruction),
        "prefix": prefix_prompt(instruction, note),
        "suffix": separated_context_prompt(with_context(instruction, note)),
    }
    targets = {}
    for position, expected in expected_prompts.items():
        label = instruction if position == "clean" else f"{instruction}{SEPARATOR}{position}{SEPARATOR}{note}"
        builder = builder_type("openvla")
        builder.add_turn("human", f"What action should the robot take to {label}?")
        if builder.get_prompt() != expected:
            raise ValueError(f"Training and evaluation prompt wrappers differ for {position}.")
        sample = {"dataset_name": b"libero_goal_no_noops", "task": {"language_instruction": label.encode()},
                  "observation": {"image_primary": np.zeros((1, 224, 224, 3), dtype=np.uint8)},
                  "action": np.zeros((1, 7), dtype=np.float32)}
        labels = transform(sample)["labels"]
        targets[position] = labels[labels != -100].tolist()
    if not targets["clean"] or any(tokens != targets["clean"] for tokens in targets.values()):
        raise ValueError("Noise changed the supervised action tokens.")

    dataset = build_dataset(annotations, statistics, args.data_root, "libero_goal_no_noops",
                            lambda sample: sample, resize_resolution=(224, 224), shuffle_buffer_size=16, image_aug=False)
    positions = Counter()
    for sample in islice(dataset, 4096):
        pieces = sample["task"]["language_instruction"].decode().split(SEPARATOR)
        positions[pieces[1] if len(pieces) == 3 else "clean"] += 1
        if set(positions) == set(expected_prompts):
            break
    if set(positions) != set(expected_prompts):
        raise ValueError(f"The official loader did not produce all three prompt formats: {positions}.")
    scripted = {"task": {"language_instruction": instruction.encode()}}
    annotations.add_to_scripted(scripted, 27000, instruction)
    replay = {"task": {"language_instruction": instruction.encode()}}
    annotations.add_to_scripted(replay, 27000, instruction)
    if scripted != replay:
        raise ValueError("The same scripted episode received inconsistent context.")
    result = {**signature(args.noise_bank, statistics), "official_sample_counts": dict(positions),
              "action_targets_equal": True, "prompt_wrappers_equal": True, "scripted_context_stable": True}
    freeze(args.output, result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
