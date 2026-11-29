import argparse
import json
from dataclasses import replace
from pathlib import Path

from .catalog import MODEL, MODEL_REVISION, SUPPORTED_VERSIONS, VERSION
from .manifest import (
    DEFAULT_MANIFEST,
    load_manifest,
    select,
    validate,
    validate_sources,
    write_manifest,
)
from .runner import RunConfig, load_freeze, record_run_error, run, source_info, validate_state_ranges


def main(argv=None):
    parser = argparse.ArgumentParser(description=f"Manifest-driven language evaluation, v{VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Rebuild versioned JSONL instructions")
    build.add_argument("--output", type=Path, help="Default: instructions-v<VERSION>.jsonl")
    build.add_argument("--version", choices=SUPPORTED_VERSIONS, default=VERSION)
    check = sub.add_parser(
        "validate", help="Dependency-free dataset and optional pinned BDDL check"
    )
    check.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    check.add_argument("--libero-root", type=Path)
    for command in ("smoke", "run"):
        p = sub.add_parser(
            command,
            help="Simulator predicate checks" if command == "smoke" else "GPU policy rollouts",
        )
        p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        p.add_argument("--cases", type=Path)
        p.add_argument("--external", type=Path, default=Path("external"))
        p.add_argument("--split", choices=("dev", "test"))
        p.add_argument("--mode", choices=("compact", "full"), default="compact")
        p.add_argument(
            "--states", type=int,
            help="Override state count: compact uses 10; full uses the remaining split (legacy: 50)",
        )
        p.add_argument("--state-start", type=int)
        p.add_argument("--task-ids", type=int, nargs="+", choices=range(10))
        p.add_argument(
            "--categories", nargs="+",
            choices=("clean", "distractor", "negation", "semantic", "prior_conflict", "paraphrase"),
            help="Select categories; paired clean controls are included automatically",
        )
        p.add_argument("--seed-mode", choices=("fixed", "per-state"))
        p.add_argument(
            "--ids",
            nargs="+",
            help="Instruction IDs; affirmative controls are included automatically",
        )
        p.add_argument("--seed", type=int, default=7)
        if command == "run":
            p.add_argument(
                "--condition",
                choices=("baseline", "training-data", "inference-time", "feedback"),
                default="baseline",
            )
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--checkpoint", default=MODEL)
            p.add_argument(
                "--revision", help="Full HF commit SHA or a recorded local checkpoint identifier"
            )
            p.add_argument("--policy", default="evaluation.openvla:make_policy")
            p.add_argument("--freeze", type=Path)
            p.add_argument("--feedback-artifact", type=Path)
            p.add_argument("--arm", default="default")
            p.add_argument(
                "--attention",
                choices=("flash_attention_2", "sdpa", "eager"),
                default="flash_attention_2",
            )
            p.add_argument("--max-steps", type=int, default=300)
            p.add_argument(
                "--max-episodes", type=int, help="Cap new episodes for a rollout smoke check"
            )
            p.add_argument("--resume", action="store_true")
    summary = sub.add_parser("summarize", help="Write CSV/Markdown comparison and per-task CSV")
    summary.add_argument("runs", type=Path, nargs="+")
    summary.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            rows = write_manifest(args.output, args.version)
            print(json.dumps(validate(rows), indent=2))
        elif args.command == "validate":
            rows = load_manifest(args.manifest)
            result = validate(rows)
            if args.libero_root:
                result.update(validate_sources(args.libero_root, rows[0]["version"]))
            print(json.dumps(result, indent=2))
        elif args.command == "summarize":
            from .summarize import summarize

            summarize(args.runs, args.output)
            print(f"Comparison written to {args.output}")
        else:
            split = args.split or "test"
            state_start = args.state_start if args.state_start is not None else 0
            states = args.states if args.states is not None else (50 if args.mode == "full" else 10)
            manifest_path = args.manifest
            if args.cases:
                from .feedback import SPLITS, load_cases

                document, rows = load_cases(args.cases)
                split = "test" if document["split"] == "final" else "dev"
                if args.split and args.split != split:
                    raise ValueError("--split conflicts with the frozen cases")
                if args.states is not None or args.state_start is not None:
                    raise ValueError("Frozen cases already specify the state indices")
                indices = SPLITS[document["split"]]
                states, state_start = len(indices), indices.start
                manifest_path = args.cases
            else:
                rows = load_manifest(args.manifest)
                ranges = rows[0].get("state_ranges")
                if ranges:
                    lower, upper = ranges[split]
                    state_start = args.state_start if args.state_start is not None else lower
                    states = args.states if args.states is not None else (
                        min(10, upper - state_start) if args.mode == "compact" else upper - state_start
                    )
            rows = select(rows, split, args.ids, args.categories)
            if args.task_ids:
                rows = [row for row in rows if row["task_index"] in args.task_ids]
            if not rows:
                raise ValueError("No instructions match the selected tasks and split")
            if args.command == "run" and args.checkpoint != MODEL and not args.revision:
                raise ValueError("Checkpoint overrides require an explicit --revision")
            config = RunConfig(
                split=split,
                states=states,
                state_start=state_start,
                seed_mode=args.seed_mode or ("fixed" if args.cases else "per-state"),
                seed=args.seed,
            )
            if args.command == "run":
                config = replace(
                    config,
                    condition=args.condition,
                    checkpoint=args.checkpoint,
                    revision=args.revision or MODEL_REVISION,
                    policy=args.policy,
                    attention=args.attention,
                    max_steps=args.max_steps,
                    arm=args.arm,
                )
            config.validate()
            validate_state_ranges(rows, config)
            freeze = None
            if args.command == "run":
                if args.feedback_artifact:
                    from .feedback import prepare_feedback

                    if args.freeze or args.policy != "evaluation.openvla:make_policy":
                        raise ValueError("--feedback-artifact supplies its own freeze and policy")
                    condition = config.condition
                    if condition == "baseline":
                        condition = "inference-time" if args.arm == "instruction_only_workflow" else "feedback"
                    config = replace(config, condition=condition, policy="evaluation.feedback:make_policy")
                    freeze = prepare_feedback(rows, config, args.feedback_artifact, args.cases)
                else:
                    freeze = load_freeze(args.freeze, config)
            sources = source_info(args.external)
            from .libero_backend import LiberoBackend

            backend = LiberoBackend(args.external)
            if args.command == "smoke":
                result = backend.preflight(rows, states, config)
                print(json.dumps(result, indent=2))
            else:
                result = run(
                    rows,
                    manifest_path,
                    args.output,
                    config,
                    backend,
                    freeze=freeze,
                    sources=sources,
                    max_episodes=args.max_episodes,
                    resume=args.resume,
                )
                print(json.dumps(result, indent=2))
    except Exception as exc:
        if args.command == "run":
            record_run_error(args.output, "setup_or_run_abort", exc)
        parser.exit(2, f"evaluation: {exc}\n")


if __name__ == "__main__":
    main()
