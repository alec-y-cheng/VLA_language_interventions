import argparse
import json
from dataclasses import replace
from pathlib import Path

from .catalog import MODEL, MODEL_REVISION
from .manifest import (
    DEFAULT_MANIFEST,
    load_manifest,
    select,
    validate,
    validate_sources,
    write_manifest,
)
from .runner import RunConfig, load_freeze, record_run_error, run, source_info


def main(argv=None):
    parser = argparse.ArgumentParser(description="Negation and distractor evaluation, v1.0.0")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Rebuild versioned JSONL instructions")
    build.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)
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
        p.add_argument("--external", type=Path, default=Path("external"))
        p.add_argument("--split", choices=("dev", "test"), default="test")
        p.add_argument("--mode", choices=("compact", "full"), default="compact")
        p.add_argument("--states", type=int, help="Override 10 compact / 50 full initial states")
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
            rows = write_manifest(args.output)
            print(json.dumps(validate(rows), indent=2))
        elif args.command == "validate":
            rows = load_manifest(args.manifest)
            result = validate(rows)
            if args.libero_root:
                result.update(validate_sources(args.libero_root))
            print(json.dumps(result, indent=2))
        elif args.command == "summarize":
            from .summarize import summarize

            summarize(args.runs, args.output)
            print(f"Comparison written to {args.output}")
        else:
            rows = select(load_manifest(args.manifest), args.split, args.ids)
            states = args.states if args.states is not None else (50 if args.mode == "full" else 10)
            if args.command == "run" and args.checkpoint != MODEL and not args.revision:
                raise ValueError("Checkpoint overrides require an explicit --revision")
            config = RunConfig(
                split=args.split,
                states=states,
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
                )
            config.validate()
            freeze = load_freeze(args.freeze, config) if args.command == "run" else None
            sources = source_info(args.external)
            from .libero_backend import LiberoBackend

            backend = LiberoBackend(args.external)
            if args.command == "smoke":
                result = backend.preflight(rows, states, config)
                print(json.dumps(result, indent=2))
            else:
                result = run(
                    rows,
                    args.manifest,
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
