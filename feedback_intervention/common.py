"""Shared paths and immutable JSON artifacts for the feedback experiments."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/feedback_intervention"
WARMUP = ROOT / "artifacts/stage_b"
WARMUP_STATES = tuple(range(10))
TASK_TO_PARA = {0: 0, 3: 1, 6: 6}
MODEL = "google/gemma-4-26B-A4B-it"
GEMMA_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
SEED = 7


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(path, data):
    """Permit identical reruns and reject a different payload at the same path."""
    path = Path(path)
    body = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as handle:
        handle.write(body)
        handle.flush()
        try:
            os.link(handle.name, path)
        except FileExistsError:
            if path.read_text() != body:
                raise ValueError(f"{path} already has different contents. Choose a new output path.")


def validate_evidence(evidence):
    expected = {(task, state) for task in TASK_TO_PARA for state in WARMUP_STATES}
    records = evidence["records"]
    actual = {(record["task_id"], record["state_id"]) for record in records}
    if len(records) != len(expected) or actual != expected:
        raise ValueError("Evidence must contain every task and state in the 0–9 warm-up exactly once.")
    if any(record["outcome"] not in {"success", "policy_failure"} for record in records):
        raise ValueError("Evidence contains an invalid rollout outcome.")
    return records


def validate_cases(document):
    states = {"development": range(10, 20), "final": range(20, 50), "smoke": [10]}
    allowed = states[document["split"]]
    valid_pairs = {(task, state) for task in TASK_TO_PARA for state in allowed}
    rows = document["cases"]
    pairs = {(row["task_id"], row["state_id"]) for row in rows}
    if pairs != valid_pairs or len(rows) != len(valid_pairs):
        raise ValueError("The frozen cases must cover each declared task and state exactly once.")
    if len({row["id"] for row in rows}) != len(rows) or not all(row["instruction"].strip() for row in rows):
        raise ValueError("Case IDs must be unique and instructions must be nonempty.")
    return rows
