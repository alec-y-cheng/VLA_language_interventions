"""Choose reviewed goal paraphrases without changing the demonstration targets."""

import argparse
from collections import Counter
from pathlib import Path

from feedback_intervention.common import ROOT, SEED, digest, freeze, read_json
from training_data_intervention.counterfactual import mix
from training_data_intervention.paraphrase.prepare import normalize


def signature(bank_path, statistics_path):
    return {"bank_sha256": digest(bank_path), "normalization_sha256": digest(statistics_path),
            "augmentation_sha256": digest(__file__), "paraphrase_probability": 0.5}


class ParaphraseBank:
    def __init__(self, path):
        import tensorflow as tf

        reviewed = read_json(path)
        if reviewed["status"] != "reviewed":
            raise ValueError("Use the reviewed paraphrase bank.")
        self.variants = {task: [text for group in row["variants"].values() for text in group]
                         for task, row in reviewed["bank"].items()}
        names = sorted(self.variants)
        keys = [normalize(task) for task in names]
        if len(names) != 10 or len(set(keys)) != len(keys) or any(not texts for texts in self.variants.values()):
            raise ValueError("Expected nonempty paraphrases for all ten Goal tasks.")
        self.tf = tf
        self.keys = tf.lookup.StaticHashTable(
            tf.lookup.KeyValueTensorInitializer(tf.constant(keys), tf.range(len(names))), default_value=-1,
        )
        self.options = tf.ragged.constant([self.variants[name] for name in names], dtype=tf.string)
        self.scripted_choices = {}

    def choose(self, original, episode_id, seed):
        tf = self.tf
        key = tf.strings.strip(tf.strings.regex_replace(tf.strings.lower(original), "[^a-z0-9]+", " "))
        index = self.keys.lookup(key)
        tf.debugging.assert_greater_equal(index, 0, message="Unmapped LIBERO-Goal training instruction")
        choices = self.options[index]
        draws = tf.random.stateless_uniform((2,), seed=tf.stack([seed, tf.cast(episode_id, tf.int32)]))
        option = tf.cast(draws[1] * tf.cast(tf.size(choices), tf.float32), tf.int32)
        return tf.where(draws[0] < 0.5, choices[option], original)

    def wrap_standardizer(self, standardize):
        def annotate(trajectory):
            trajectory = standardize(trajectory)
            instructions = trajectory["language_instruction"]
            selected = self.choose(instructions[0], trajectory["_traj_index"][0], SEED + 8)
            trajectory["language_instruction"] = self.tf.fill(self.tf.shape(instructions), selected)
            return trajectory

        return annotate

    def add_to_scripted(self, sample, start, instruction):
        episode_id = start * len(mix.GOALS) + mix.GOALS.index(instruction)
        if episode_id not in self.scripted_choices:
            self.scripted_choices[episode_id] = self.choose(instruction, episode_id, SEED + 9).numpy()
        sample["task"]["language_instruction"] = self.scripted_choices[episode_id]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--paraphrase-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scripts import run_stage_a  # Registers the pinned OpenVLA checkout.
    import dlimp as dl
    import numpy as np
    import tensorflow as tf
    import tensorflow_datasets as tfds
    from prismatic.models.backbones.llm.prompting import PurePromptBuilder
    from prismatic.vla.action_tokenizer import ActionTokenizer
    from prismatic.vla.datasets import RLDSBatchTransform
    from transformers import AutoTokenizer

    tf.config.set_visible_devices([], "GPU")
    annotations = ParaphraseBank(args.paraphrase_bank)
    statistics = mix.goal_statistics(args.data_root)
    builder = tfds.builder_from_directory(str(statistics.parent))
    episodes = dl.DLataset.from_rlds(builder, split="train", shuffle=False, num_parallel_reads=1)

    def verify_episode(trajectory):
        original = trajectory["language_instruction"]
        tf.debugging.assert_equal(original, tf.fill(tf.shape(original), original[0]))
        mapped = annotations.wrap_standardizer(lambda episode: episode)(trajectory.copy())
        tf.debugging.assert_equal(trajectory["action"], mapped["action"])
        selected = mapped["language_instruction"]
        tf.debugging.assert_equal(selected, tf.fill(tf.shape(selected), selected[0]))
        return {"original": original[0], "selected": selected[0]}

    counts = Counter()
    augmented = Counter()
    for episode in episodes.traj_map(verify_episode, num_parallel_calls=1).iterator(prefetch=1):
        original, selected = (episode[key].decode().strip().lower() for key in ("original", "selected"))
        counts[original] += 1
        if original != selected:
            augmented[original] += 1
    if ({normalize(task) for task in counts} != {normalize(task) for task in annotations.variants}
            or set(counts) != set(augmented)):
        raise ValueError(f"Not all ten official tasks have paraphrase coverage: {dict(counts)}, {dict(augmented)}.")

    cfg = read_json(ROOT / "configs/stage_b_full_warmup.json")
    tokenizer = AutoTokenizer.from_pretrained(cfg["pretrained_checkpoint"], revision=cfg["checkpoint_revision"])
    transform = RLDSBatchTransform(ActionTokenizer(tokenizer), tokenizer, np.asarray, PurePromptBuilder)

    def action_tokens(text):
        sample = {"dataset_name": b"libero_goal_no_noops", "task": {"language_instruction": text.encode()},
                  "observation": {"image_primary": np.zeros((1, 224, 224, 3), dtype=np.uint8)},
                  "action": np.zeros((1, 7), dtype=np.float32)}
        labels = transform(sample)["labels"]
        return labels[labels != -100].tolist()

    for task, variants in annotations.variants.items():
        targets = action_tokens(task)
        if not targets or any(action_tokens(text) != targets for text in variants):
            raise ValueError(f"Paraphrasing changed the supervised action tokens for {task}.")
    result = {**signature(args.paraphrase_bank, statistics), "task_counts": dict(counts),
              "augmented_episode_counts": dict(augmented), "action_targets_equal": True,
              "all_trained_tasks_covered": True}
    freeze(args.output, result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
