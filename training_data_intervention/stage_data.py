"""Materialize the official LIBERO-Goal training split on shared storage."""

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


REPOSITORY = "openvla/modified_libero_rlds"
DATASET = "libero_goal_no_noops"
VERSION = "1.0.0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    revision = HfApi().dataset_info(REPOSITORY, revision="a7c9ae1").sha
    subtree = f"{DATASET}/{VERSION}/"
    snapshot_download(
        REPOSITORY, repo_type="dataset", revision=revision, local_dir=args.output,
        allow_patterns=f"{subtree}*", max_workers=4,
    )
    dataset_dir = args.output / subtree
    info = json.loads((dataset_dir / "dataset_info.json").read_text())
    train = next(split for split in info["splits"] if split["name"] == "train")
    shards = sorted(dataset_dir.glob("*train.tfrecord-*-of-*"))
    if len(shards) != len(train["shardLengths"]) or any(not path.stat().st_size for path in shards):
        raise ValueError(f"Incomplete training split in {dataset_dir}.")
    if not (dataset_dir / "features.json").is_file():
        raise ValueError(f"Missing TFDS feature metadata in {dataset_dir}.")
    manifest = {
        "repository": REPOSITORY, "revision": revision, "dataset": DATASET,
        "version": VERSION, "training_episodes": sum(map(int, train["shardLengths"])),
        "training_shards": len(shards),
    }
    temporary = args.output / f".dataset.{os.getpid()}.json"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(args.output / "dataset.json")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
