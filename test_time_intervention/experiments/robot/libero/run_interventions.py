"""Generate and evaluate paired, meaning-preserving LIBERO language cases."""

import argparse
import json
import sys
import time
from contextlib import redirect_stdout

from experiments.robot.libero.intervention_utils import (
    POSTPROCESSORS,
    Rewriter,
    compare_results,
    load_cases,
    load_results,
    prompt_hash,
    read_prompt,
    validate_case,
    write_jsonl,
)


DEFAULT_CHECKPOINT = "moojink/openvla-7b-oft-finetuned-libero-goal"
RESULT_PREFIX = "INTERVENTION_RESULT "


def add_policy_args(parser):
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--env-seed", type=int, default=0)
    parser.add_argument("--policy-seed", type=int, default=7)
    parser.add_argument("--num-open-loop-steps", type=int, default=8)


def add_rewriter_args(parser):
    parser.add_argument("--rewriter", choices=["identity", "openai", "command"], default="identity")
    parser.add_argument("--rewriter-prompt-file")
    parser.add_argument("--rewriter-model")
    parser.add_argument("--rewriter-base-url", default="http://localhost:8000/v1")
    parser.add_argument("--rewriter-command")
    parser.add_argument("--rewriter-postprocess", choices=POSTPROCESSORS, default="none",
                        help="Normalize the rewriter's output before the policy sees it (see intervention_utils)")


def make_rewriter(args):
    return Rewriter(
        args.rewriter,
        prompt=read_prompt(args.rewriter_prompt_file),
        model=args.rewriter_model,
        base_url=args.rewriter_base_url,
        command=args.rewriter_command,
        postprocess=args.rewriter_postprocess,
    )


def make_suite(suite_name):
    from libero.libero import benchmark

    suites = benchmark.get_benchmark_dict()
    if suite_name not in suites:
        raise ValueError(f"Unknown LIBERO suite {suite_name!r}; available: {sorted(suites)}")
    return suites[suite_name]()


def generate_cases(args):
    if args.start_state < 0 or args.stop_state <= args.start_state or args.env_seed < 0:
        raise ValueError("State range must be nonempty, and state indices and environment seed must be nonnegative")
    suite = make_suite(args.suite)
    task_ids = list(range(suite.n_tasks)) if args.task_ids is None else args.task_ids
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Task IDs must be unique")
    cases = []
    for task_id in task_ids:
        if task_id < 0 or task_id >= suite.n_tasks:
            raise ValueError(f"Task ID {task_id} is outside suite {args.suite}")
        task = suite.get_task(task_id)
        states = suite.get_task_init_states(task_id)
        if args.stop_state > len(states):
            raise ValueError(f"Task {task_id} has {len(states)} initial states, fewer than {args.stop_state}")
        for state_index in range(args.start_state, args.stop_state):
            cases.append(
                {
                    "case_id": f"{args.suite}:task{task_id}:state{state_index}:clean",
                    "task_id": task_id,
                    "state_index": state_index,
                    "category": "clean",
                    "goal_relation": "same",
                    "instruction": task.language,
                    "env_seed": args.env_seed,
                }
            )
    write_jsonl(args.output, cases)
    print(f"Wrote {len(cases)} cases to {args.output}")


class RolloutEvaluator:
    def __init__(self, args):
        from experiments.robot.libero.run_libero_eval import GenerateConfig, initialize_model, validate_config
        from experiments.robot.robot_utils import get_image_resize_size, set_seed_everywhere

        if args.env_seed < 0 or args.policy_seed < 0 or args.num_open_loop_steps < 1:
            raise ValueError("Seeds must be nonnegative and open-loop steps must be positive")
        self.args = args
        self.cfg = GenerateConfig(
            pretrained_checkpoint=args.checkpoint,
            task_suite_name=args.suite,
            num_open_loop_steps=args.num_open_loop_steps,
            seed=args.policy_seed,
        )
        validate_config(self.cfg)
        set_seed_everywhere(args.policy_seed)
        self.model, self.action_head, self.proprio_projector, self.noisy_action_projector, self.processor = (
            initialize_model(self.cfg)
        )
        self.resize_size = get_image_resize_size(self.cfg)
        self.suite = make_suite(args.suite)
        self.environments = {}
        self.states = {}

    def evaluate(self, case, rewriter, prompt=None):
        from experiments.robot.libero.libero_utils import get_libero_env
        from experiments.robot.libero.run_libero_eval import run_episode
        from experiments.robot.robot_utils import set_seed_everywhere

        validate_case(case)
        task_id = case["task_id"]
        if task_id >= self.suite.n_tasks:
            raise ValueError(f"Task ID {task_id} is outside suite {self.args.suite}")
        task = self.suite.get_task(task_id)
        if task_id not in self.states:
            self.states[task_id] = self.suite.get_task_init_states(task_id)
        state_index = case["state_index"]
        if state_index >= len(self.states[task_id]):
            raise ValueError(f"Task {task_id} has no initial state {state_index}")
        if task_id not in self.environments:
            self.environments[task_id], _ = get_libero_env(task, self.cfg.model_family, resolution=self.cfg.env_img_res)
        env = self.environments[task_id]
        env_seed = case.get("env_seed", self.args.env_seed)
        original_instruction = task.language
        input_instruction = case.get("instruction", original_instruction)
        start = time.monotonic()
        rewrite = rewriter.rewrite(input_instruction, prompt=prompt)
        set_seed_everywhere(self.args.policy_seed)
        env.seed(env_seed)
        success, _, steps = run_episode(
            self.cfg,
            env,
            rewrite["instruction"],
            self.model,
            self.resize_size,
            processor=self.processor,
            action_head=self.action_head,
            proprio_projector=self.proprio_projector,
            noisy_action_projector=self.noisy_action_projector,
            initial_state=self.states[task_id][state_index],
            raise_episode_errors=True,
            return_steps=True,
        )
        prompt_used = rewriter.prompt if prompt is None else prompt
        return {
            "case_id": case["case_id"],
            "task_suite": self.args.suite,
            "checkpoint": self.args.checkpoint,
            "task_id": task_id,
            "state_index": state_index,
            "env_seed": env_seed,
            "category": case["category"],
            "goal_relation": case["goal_relation"],
            "original_instruction": original_instruction,
            "input_instruction": input_instruction,
            "rewritten_instruction": rewrite["instruction"],
            "rewriter_raw_instruction": rewrite.get("raw_instruction"),
            "rewriter_postprocess": rewriter.postprocess,
            "rewrite_semantics_verified": False,
            "rewriter": rewriter.mode,
            "rewriter_model": rewriter.model,
            "rewriter_prompt_sha256": prompt_hash(prompt_used),
            "rewriter_usage": rewrite["usage"],
            "rewriter_cache_hit": rewrite["cache_hit"],
            "rewriter_seconds": rewrite["elapsed_seconds"],
            "policy_config": {
                "policy_seed": self.args.policy_seed,
                "num_open_loop_steps": self.cfg.num_open_loop_steps,
                "num_images_in_input": self.cfg.num_images_in_input,
                "use_proprio": self.cfg.use_proprio,
                "use_l1_regression": self.cfg.use_l1_regression,
                "use_diffusion": self.cfg.use_diffusion,
                "use_film": self.cfg.use_film,
                "center_crop": self.cfg.center_crop,
                "unnorm_key": self.cfg.unnorm_key,
                "env_img_res": self.cfg.env_img_res,
                "num_steps_wait": self.cfg.num_steps_wait,
            },
            "status": "ok",
            "success": bool(success),
            "steps": steps,
            "elapsed_seconds": time.monotonic() - start,
        }

    def close(self):
        for env in self.environments.values():
            env.close()


def evaluate_cases(args):
    cases = load_cases(args.cases)
    rewriter = make_rewriter(args)
    evaluator = RolloutEvaluator(args)
    errors = 0
    try:
        with open(args.output, "w", encoding="utf-8") as output:
            for case in cases:
                try:
                    result = evaluator.evaluate(case, rewriter)
                except Exception as error:
                    result = {"case_id": case["case_id"], "status": "error", "success": None, "error": str(error)}
                    errors += 1
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                print(f"{case['case_id']}: {result['status']} {result.get('success')}", file=sys.stderr)
    finally:
        evaluator.close()
    if errors:
        raise RuntimeError(f"{errors} cases failed; see {args.output}")


def run_worker(args):
    protocol_output = sys.stdout
    sys.stdout = sys.stderr
    rewriter = make_rewriter(args)
    evaluator = RolloutEvaluator(args)
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                candidate = request["candidate"]
                if not isinstance(candidate, str) or not candidate.strip():
                    raise ValueError("candidate must be a nonempty prompt string")
                result = evaluator.evaluate(request["case"], rewriter, prompt=candidate)
                response = {"result": result}
            except Exception as error:
                response = {"error": f"{type(error).__name__}: {error}"}
            print(RESULT_PREFIX + json.dumps(response, ensure_ascii=False), file=protocol_output, flush=True)
    finally:
        evaluator.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)

    generate = subparsers.add_parser("generate", help="Generate canonical cases for an explicit state range")
    generate.add_argument("--suite", default="libero_goal")
    generate.add_argument("--task-ids", type=int, nargs="+")
    generate.add_argument("--start-state", type=int, required=True)
    generate.add_argument("--stop-state", type=int, required=True, help="Exclusive end index")
    generate.add_argument("--env-seed", type=int, default=0)
    generate.add_argument("--output", required=True)

    evaluate = subparsers.add_parser("evaluate", help="Run cases once with a frozen rewriter")
    add_policy_args(evaluate)
    add_rewriter_args(evaluate)
    evaluate.add_argument("--cases", required=True)
    evaluate.add_argument("--output", required=True)

    worker = subparsers.add_parser("worker", help="Serve candidate/case JSON requests on stdin")
    add_policy_args(worker)
    add_rewriter_args(worker)

    compare = subparsers.add_parser("compare", help="Compare paired result files")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--intervention", required=True)
    compare.add_argument("--output")

    args = parser.parse_args()
    if args.action == "generate":
        generate_cases(args)
    elif args.action == "evaluate":
        evaluate_cases(args)
    elif args.action == "worker":
        run_worker(args)
    elif args.action == "compare":
        summary = compare_results(load_results(args.baseline), load_results(args.intervention))
        text = json.dumps(summary, indent=2)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as output:
                output.write(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
