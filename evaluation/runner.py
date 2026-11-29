import importlib
import importlib.util
import json
import math
import os
import subprocess
import traceback
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .catalog import MODEL, MODEL_REVISION, SOURCE_PINS
from .manifest import digest, file_hash
from .scoring import TrajectoryScore


@dataclass(frozen=True)
class RunConfig:
    condition: str = "baseline"
    split: str = "test"
    states: int = 10
    state_start: int = 0
    seed_mode: str = "per-state"
    arm: str = "default"
    seed: int = 7
    settle_steps: int = 10
    max_steps: int = 300
    env_seed: int = 0
    checkpoint: str = MODEL
    revision: str = MODEL_REVISION
    policy: str = "evaluation.openvla:make_policy"
    attention: str = "flash_attention_2"
    center_crop: bool = True
    quantization: str = "none"

    def validate(self):
        if self.condition not in ("baseline", "training-data", "inference-time", "feedback"):
            raise ValueError("Unknown experimental condition")
        if (
            self.split not in ("dev", "test")
            or self.states < 1
            or self.max_steps < 1
            or self.settle_steps < 0
            or self.state_start < 0
            or self.seed_mode not in ("fixed", "per-state")
            or not self.arm.strip()
        ):
            raise ValueError("Invalid split, states, or step budget")
        if self.quantization != "none":
            raise ValueError("This benchmark uses unquantized checkpoints")
        if not self.revision:
            raise ValueError(
                "Record an immutable checkpoint revision (or local checkpoint identifier)"
            )

    def episode_seed(self, state_index):
        return self.seed if self.seed_mode == "fixed" else self.seed + state_index


def load_freeze(path, config):
    if path is None:
        if config.split == "test" and config.condition in ("inference-time", "feedback"):
            raise ValueError(
                "Held-out intervention runs require --freeze with development-only settings/memory"
            )
        return {"frozen": True, "fit_split": "none", "rewrite_settings": {}, "feedback_memory": []}
    value = json.loads(Path(path).read_text())
    if value.get("frozen") is not True or value.get("fit_split") not in ("dev", "none"):
        raise ValueError("Freeze artifact must declare frozen=true and fit_split=dev or none")
    if not isinstance(value.get("rewrite_settings"), dict) or not isinstance(
        value.get("feedback_memory"), list
    ):
        raise ValueError("Freeze artifact needs rewrite_settings object and feedback_memory list")
    return value


def git_info(path):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(path), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        return {"revision": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"revision": None, "dirty": None}


def source_info(external):
    info = {name: git_info(Path(external) / name) for name in SOURCE_PINS}
    for name in ("openvla", "LIBERO"):
        if info[name]["revision"] != SOURCE_PINS[name] or info[name]["dirty"]:
            raise ValueError(
                f"{name} checkout must be clean at preserved pin {SOURCE_PINS[name]}: {info[name]}"
            )
    return info


def atomic_json(path, value):

    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        stream.write(json.dumps(value, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def record_run_error(output, stage, exc):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    row = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "type": type(exc).__name__,
        "message": str(exc),
    }
    with (output / "setup_errors.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")


def adapter_source(policy):
    module = policy.split(":", 1)[0]
    spec = importlib.util.find_spec(module)
    if not spec or not spec.origin or not Path(spec.origin).is_file():
        raise ValueError(f"Policy factory must resolve to a versioned Python source file: {module}")
    return {"module": module, "sha256": file_hash(spec.origin)}


def make_policy(config, freeze):
    module, name = config.policy.split(":", 1)

    options = {
        key: getattr(config, key)
        for key in ("checkpoint", "revision", "seed", "attention", "center_crop", "quantization")
    }
    return getattr(importlib.import_module(module), name)(options, json.loads(json.dumps(freeze)))


@contextmanager
def run_lock(directory):

    import fcntl

    with (Path(directory) / ".lock").open("w") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process is writing this run") from exc
        yield


def read_episodes(path, *, repair_tail=False):
    path = Path(path)
    if not path.exists():
        return []
    content = path.read_bytes()
    if content and not content.endswith(b"\n"):
        if not repair_tail:
            raise ValueError(f"Interrupted JSONL tail in {path}; resume the run to repair")
        content = content[: content.rfind(b"\n") + 1]
        path.write_bytes(content)
    rows = [json.loads(line) for line in content.splitlines()]
    ids = [r["episode_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate episode IDs in existing output")
    return rows


def episode_plan(records, states, state_start=0):
    return [
        {
            "episode_id": f"{r['id']}--state-{i:03d}",
            "instruction_id": r["id"],
            "task": r["canonical_task"],
            "state_index": i,
            "category": r["category"],
            "control_id": r["control_id"],
            "split": r["split"],
            **{key: r[key] for key in ("subtype", "contrast_id", "requested_task_index") if key in r},
        }
        for r in records
        for i in r.get("state_indices", range(state_start, state_start + states))
    ]


def validate_state_ranges(records, config):
    """Enforce v1.1 split boundaries also for callers outside the CLI."""
    for record in records:
        ranges = record.get("state_ranges")
        if not ranges:
            continue
        if record["split"] not in ("shared", config.split):
            raise ValueError(f"{record['id']}: instruction split differs from run split {config.split}")
        lower, upper = ranges[config.split]
        indices = record.get(
            "state_indices", range(config.state_start, config.state_start + config.states)
        )
        if not indices or any(i < lower or i >= upper for i in indices):
            raise ValueError(
                f"{record['id']}: {config.split} requires state indices {lower}–{upper - 1}"
            )


def evaluate_episode(backend, policy, record, state_index, config):
    score = TrajectoryScore()
    result = {
        "supplied_instruction": record["instruction"],
        "transformed_instruction": None,
        "initial_state": backend.state_identity(record["canonical_task"], state_index),
        "settled_state_hash": None,
        "error": None,
    }
    session = None
    stage = "environment_reset"
    try:
        session = backend.open(record["canonical_task"], state_index, config.env_seed)
        obs = session.observation()
        stage = "initial_predicates"
        goal, forbidden, fallback = session.predicates(record)
        if goal or forbidden or fallback:
            raise ValueError("Goal, forbidden or fallback predicate is true at reset")
        score.observe(goal, forbidden, fallback, step=-config.settle_steps)
        stage = "settling"
        for _step in range(config.settle_steps):
            obs = session.step([0, 0, 0, 0, 0, 0, -1])
            goal, forbidden, fallback = session.predicates(record)
            if goal or forbidden or fallback:
                raise ValueError("Goal, forbidden or fallback predicate became true during settling")
        result["settled_state_hash"] = session.state_hash()
        stage = "policy_reset"
        seed = config.episode_seed(state_index)
        if hasattr(policy, "reset_case"):
            transformed = policy.reset_case(record["id"], record["instruction"], seed=seed)
        else:
            transformed = policy.reset(record["instruction"], seed=seed)
        if not isinstance(transformed, str) or not transformed.strip():
            raise ValueError("Policy reset must return the actual nonempty episode instruction")
        result["transformed_instruction"] = transformed
        for step in range(config.max_steps):
            stage = "prediction"
            action = [float(x) for x in policy.predict_action(obs)]
            if len(action) != 7 or not all(math.isfinite(x) for x in action):
                raise ValueError("Policy action must contain seven finite values")
            stage = "simulation_step"
            obs = session.step(action)
            score.policy_steps += 1
            goal, forbidden, fallback = session.predicates(record)
            score.observe(goal, forbidden, fallback, step=step)
            if goal:
                break
    except Exception as exc:
        result["error"] = {
            "stage": stage,
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    finally:
        if session is not None:
            try:
                session.close()
            except Exception as exc:
                result["error"] = result["error"] or {
                    "stage": "close",
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
    result.update(score.result())
    if result["transformed_instruction"] is not None and hasattr(policy, "prompt_schedule"):
        result["prompt_schedule"] = list(policy.prompt_schedule)
    if result["error"]:
        result.update(success=None, outcome="infrastructure_error")
    return result


def run(
    records,
    manifest_path,
    output,
    config,
    backend,
    policy_factory=None,
    *,
    freeze=None,
    sources=None,
    max_episodes=None,
    resume=False,
):
    config.validate()
    validate_state_ranges(records, config)
    if max_episodes is not None and max_episodes < 1:
        raise ValueError("max_episodes must be positive")
    freeze = freeze or load_freeze(None, config)
    frozen_hash = digest(freeze)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        plan = episode_plan(records, config.states, config.state_start)
        if not plan or len({p["episode_id"] for p in plan}) != len(plan):
            raise ValueError("Episode plan must be nonempty and contain unique IDs")

        environment = backend.preflight(records, config.states, config)
        identity = {
            "schema_version": 1,
            "config": asdict(config),
            "manifest_sha256": file_hash(manifest_path),
            "records_sha256": digest(records),
            "freeze": freeze,
            "adapter_source": adapter_source(config.policy),
            "freeze_sha256": frozen_hash,
            "sources": sources or {},
            "environment": environment,
            "plan": plan,
            "harness": git_info(Path(__file__).resolve().parent.parent),
            "harness_sha256": digest(
                {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
            ),
        }
        meta_path = output / "metadata.json"
        result_path = output / "episodes.jsonl"
        if meta_path.exists():
            if not resume:
                raise ValueError("Run exists; use --resume or a new output directory")
            old = json.loads(meta_path.read_text())
            if old["identity"] != identity:
                raise ValueError(
                    "Resume rejected: model/config/manifest/freeze/source/state identity changed"
                )
        else:
            if result_path.exists():
                raise ValueError("Episode output exists without metadata")
            atomic_json(
                meta_path,
                {"identity": identity, "created_utc": datetime.now(timezone.utc).isoformat()},
            )
        existing = read_episodes(result_path, repair_tail=resume)
        done = {r["episode_id"] for r in existing}
        if done - {p["episode_id"] for p in plan}:
            raise ValueError("Existing results are outside the declared plan")

        settled = {}
        for row in existing:
            if row.get("settled_state_hash") and row.get("error") is None:
                key = (row["canonical_task"], row["state_index"])
                if key in settled and settled[key] != row["settled_state_hash"]:
                    raise ValueError("Existing paired states differ")
                settled[key] = row["settled_state_hash"]
        pending = [p for p in plan if p["episode_id"] not in done]
        if not pending:
            return {"planned": len(plan), "recorded": len(done), "new": 0}
        policy = (policy_factory or make_policy)(config, freeze)
        policy_meta = getattr(policy, "metadata", {"adapter": config.policy})
        policy_path = output / "policy.json"
        if policy_path.exists() and json.loads(policy_path.read_text()) != policy_meta:
            raise ValueError("Resume rejected: resolved model/policy metadata changed")
        atomic_json(policy_path, policy_meta)
        by_id = {r["id"]: r for r in records}
        new = 0
        with result_path.open("a") as stream:
            for item in pending:
                record = by_id[item["instruction_id"]]
                result = evaluate_episode(backend, policy, record, item["state_index"], config)
                key = (item["task"], item["state_index"])
                fingerprint = result["settled_state_hash"]
                if fingerprint:
                    if key in settled and settled[key] != fingerprint:
                        result.update(
                            success=None,
                            outcome="infrastructure_error",
                            error={
                                "stage": "paired_state",
                                "type": "ValueError",
                                "message": "Paired simulator states differ",
                            },
                        )
                    else:
                        settled[key] = fingerprint
                if digest(freeze) != frozen_hash:
                    raise ValueError("Frozen settings/memory mutated during evaluation")
                row = dict(
                    result,
                    **{k: record[k] for k in ("category", "split", "canonical_task", "control_id")},
                    **{k: record[k] for k in (
                        "subtype", "contrast_id", "requested_task_index", "goal_mode",
                        "goal_predicate", "fallback_predicate", "qualification", "prior_evidence",
                    ) if k in record},
                    episode_id=item["episode_id"],
                    instruction_id=record["id"],
                    state_index=item["state_index"],
                    condition=config.condition,
                    arm=config.arm,
                    episode_seed=config.episode_seed(item["state_index"]),
                )
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                new += 1
                print(
                    f"{len(done) + new}/{len(plan)} {row['episode_id']}: {row['outcome']}",
                    flush=True,
                )
                if max_episodes and new >= max_episodes:
                    break
        return {"planned": len(plan), "recorded": len(done) + new, "new": new}
