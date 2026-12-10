"""Optimize a frozen instruction rewriter with GEPA and a persistent LIBERO worker."""

import argparse
import dataclasses
import inspect
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from experiments.robot.libero.intervention_utils import POSTPROCESSORS, load_cases, prompt_hash, read_prompt


RESULT_PREFIX = "INTERVENTION_RESULT "


def worker_command(args):
    """Command for the persistent rollout worker; shared by the GEPA and PromptBreeder adapters."""
    command = [
        args.worker_python, "-m", "experiments.robot.libero.run_interventions", "worker",
        "--suite", args.suite, "--checkpoint", args.checkpoint,
        "--env-seed", str(args.env_seed), "--policy-seed", str(args.policy_seed),
        "--num-open-loop-steps", str(args.num_open_loop_steps),
        "--rewriter", args.rewriter, "--rewriter-base-url", args.rewriter_base_url,
        "--rewriter-postprocess", args.rewriter_postprocess,
    ]
    if args.rewriter_model:
        command.extend(["--rewriter-model", args.rewriter_model])
    if args.rewriter_command:
        command.extend(["--rewriter-command", args.rewriter_command])
    return command


def example_id(case):
    return case.get("case_id", "?") if isinstance(case, dict) else "?"


def supported_kwargs(cls, wanted):
    """Keep only keyword arguments the installed GEPA dataclass accepts; report the rest."""
    names = {field.name for field in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else set(
        inspect.signature(cls).parameters)
    kept = {key: value for key, value in wanted.items() if key in names}
    for key in sorted(set(wanted) - set(kept)):
        print(f"WARNING: installed GEPA {cls.__name__} has no {key!r}; ignoring it", file=sys.stderr)
    return kept


class ReflectionLM:
    """GEPA reflection model that calls an OpenAI-compatible server directly and logs every exchange.

    GEPA accepts any callable taking a prompt (a string or a list of chat messages) and returning the reply text.
    Calling the local vLLM server directly, with an explicit output limit, avoids LiteLLM's provider and cost
    lookups for a model name it doesn't know, and the log shows exactly what the reflection model was asked and
    what it answered. An empty reply is retried and then reported as an error instead of becoming an empty prompt.
    """

    def __init__(self, model, base_url, log_path, max_tokens=1024, temperature=0.7, attempts=3, timeout=600,
                 backoff_seconds=2.0):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.log = open(log_path, "a", encoding="utf-8")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.attempts = attempts
        self.timeout = timeout
        self.backoff_seconds = backoff_seconds
        self.calls = 0

    def _post(self, messages):
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature,
                   "max_tokens": self.max_tokens}
        headers = {"Content-Type": "application/json"}
        if os.environ.get("OPENAI_API_KEY"):
            headers["Authorization"] = f"Bearer {os.environ['OPENAI_API_KEY']}"
        request = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"), headers=headers,
                                         method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def __call__(self, prompt, **kwargs):
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
        self.calls += 1
        last = None
        for attempt in range(1, self.attempts + 1):
            entry = {"call": self.calls, "attempt": attempt, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "prompt_chars": sum(len(str(m.get("content", ""))) for m in messages)}
            try:
                data = self._post(messages)
                choice = data["choices"][0]
                text = choice["message"].get("content") or ""
                entry.update(finish_reason=choice.get("finish_reason"), usage=data.get("usage"), reply=text)
                last = f"empty reply (finish_reason={choice.get('finish_reason')}, usage={data.get('usage')})"
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")[:2000]
                entry.update(http_status=error.code, error=detail)
                last = f"HTTP {error.code}: {detail}"
                text = ""
                if 400 <= error.code < 500 and error.code != 429:
                    entry["messages"] = messages
                    self._write(entry)
                    raise RuntimeError(f"Reflection request rejected by {self.url}: {last}") from error
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                entry.update(error=repr(error))
                last = repr(error)
                text = ""
            if attempt == 1 or not text.strip():
                entry["messages"] = messages
            self._write(entry)
            if text.strip():
                return text
            time.sleep(self.backoff_seconds * attempt)
        raise RuntimeError(f"Reflection model gave no usable reply after {self.attempts} attempts: {last}")

    def _write(self, entry):
        self.log.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.log.flush()

    def close(self):
        self.log.close()


class WorkerClient:
    def __init__(self, command, log_path, max_evals=None, hide_canonical=False):
        self.log = open(log_path, "w", encoding="utf-8")
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        except Exception:
            self.log.close()
            raise
        self.lock = threading.Lock()
        self.failure = None
        self.max_evals = max_evals
        self.hide_canonical = hide_canonical
        self.calls = 0

    def evaluate(self, candidate, example):
        # GEPA 0.1.4 passes the case by keyword and only forwards keywords that match this signature, so the
        # parameter must be named "example". PromptBreeder passes it positionally.
        with self.lock:
            try:
                return self._evaluate(candidate, example)
            except Exception as error:
                self.failure = error
                raise

    def _evaluate(self, candidate, case):
        if not isinstance(candidate, str) or not candidate.strip():
            # A proposal that parsed to nothing scores 0 without spending a rollout, so the run continues.
            print(f"WARNING: empty candidate prompt for {example_id(case)}; scored 0 without a rollout",
                  file=sys.stderr)
            return 0.0, {"case_id": example_id(case), "success": False,
                         "error": "The proposed prompt was empty, so no rollout was run."}
        candidate = candidate.strip()
        if self.max_evals is not None and self.calls >= self.max_evals:
            raise RuntimeError("Rollout budget exhausted before GEPA finished")
        if self.process.poll() is not None:
            raise RuntimeError(f"LIBERO worker exited with code {self.process.returncode}")
        self.calls += 1
        request = {"candidate": candidate, "case": case}
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("LIBERO worker exited without returning a result")
            if line.startswith(RESULT_PREFIX):
                response = json.loads(line[len(RESULT_PREFIX):])
                break
            print(line, end="", file=sys.stderr)
        if "error" in response:
            raise RuntimeError(f"LIBERO worker failed for {case['case_id']}: {response['error']}")
        result = response["result"]
        if result.get("status") != "ok" or not isinstance(result.get("success"), bool):
            raise RuntimeError(f"LIBERO worker returned an invalid result for {case['case_id']}")
        self.log.write(json.dumps({"candidate": candidate, "result": result}, ensure_ascii=False) + "\n")
        self.log.flush()
        feedback = {
            "case_id": result["case_id"],
            "category": result["category"],
            "original_instruction": result["original_instruction"],
            "input_instruction": result["input_instruction"],
            "rewritten_instruction": result["rewritten_instruction"],
            "success": result["success"],
            "steps": result["steps"],
            "warning": "Rewrite semantic equivalence is not automatically verified.",
        }
        if self.hide_canonical:
            # The canonical benchmark instruction is the answer key for paraphrase cases. Hiding it keeps the
            # reflection model from copying target strings into the prompt when splits share tasks.
            del feedback["original_instruction"]
        return float(result["success"]), feedback

    def close(self):
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=30)
        finally:
            self.process.stdout.close()
            self.log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-python", required=True, help="Python executable in the OpenVLA environment")
    parser.add_argument("--train-cases", required=True)
    parser.add_argument("--val-cases", required=True)
    parser.add_argument("--seed-prompt-file")
    parser.add_argument("--output", required=True, help="Path for the frozen optimized rewriter prompt")
    parser.add_argument("--eval-log", required=True, help="JSONL log of candidate evaluations")
    parser.add_argument("--gepa-output-dir", required=True)
    parser.add_argument("--reflection-model", required=True, help="GEPA/LiteLLM model name for reflection")
    parser.add_argument("--reflection-base-url",
                        help="Call an OpenAI-compatible server (e.g. the local vLLM) directly for reflection, "
                             "logging every exchange; a leading 'openai/' in --reflection-model is dropped. "
                             "Without it, GEPA calls --reflection-model through LiteLLM.")
    parser.add_argument("--reflection-log", help="JSONL log of reflection prompts and replies (direct mode)")
    parser.add_argument("--reflection-max-tokens", type=int, default=1024)
    parser.add_argument("--reflection-temperature", type=float, default=0.7)
    parser.add_argument("--max-evals", type=int, required=True, help="Maximum individual rollout evaluations")
    parser.add_argument("--optimizer-seed", type=int, default=7)
    parser.add_argument("--rewriter", choices=["openai", "command"], required=True)
    parser.add_argument("--rewriter-model")
    parser.add_argument("--rewriter-base-url", default="http://localhost:8000/v1")
    parser.add_argument("--rewriter-command")
    parser.add_argument("--rewriter-postprocess", choices=POSTPROCESSORS, default="none")
    parser.add_argument("--hide-canonical", action="store_true",
                        help="Omit the canonical benchmark instruction from reflection feedback")
    parser.add_argument("--reflection-minibatch-size", type=int,
                        help="Training cases per reflection step (GEPA default if omitted)")
    parser.add_argument("--budget-margin", type=int,
                        help="Rollouts held back from GEPA's own budget so an iteration that starts near the limit "
                             "finishes instead of hitting the worker's hard limit (default: selection-set size + "
                             "2 x minibatch)")
    parser.add_argument("--no-eval-cache", action="store_true",
                        help="Do not ask GEPA to cache (candidate, case) results")
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--checkpoint", default="moojink/openvla-7b-oft-finetuned-libero-goal")
    parser.add_argument("--env-seed", type=int, default=0)
    parser.add_argument("--policy-seed", type=int, default=7)
    parser.add_argument("--num-open-loop-steps", type=int, default=8)
    args = parser.parse_args()

    if args.max_evals < 1:
        parser.error("--max-evals must be positive")
    if args.reflection_minibatch_size is not None and args.reflection_minibatch_size < 1:
        parser.error("--reflection-minibatch-size must be positive")
    if args.rewriter == "openai" and not args.rewriter_model:
        parser.error("--rewriter-model is required for the openai rewriter")
    if args.rewriter == "command" and not args.rewriter_command:
        parser.error("--rewriter-command is required for the command rewriter")
    train_cases = load_cases(args.train_cases)
    val_cases = load_cases(args.val_cases)
    minibatch = args.reflection_minibatch_size or 3
    margin = args.budget_margin if args.budget_margin is not None else len(val_cases) + 2 * minibatch
    if margin < 0:
        parser.error("--budget-margin must be nonnegative")
    gepa_budget = args.max_evals - margin
    if gepa_budget < len(val_cases) + minibatch:
        parser.error(f"--max-evals {args.max_evals} leaves {gepa_budget} rollouts for GEPA after a margin of "
                     f"{margin}; it needs at least one selection-set pass plus one minibatch")
    train_states = {(case["task_id"], case["state_index"]) for case in train_cases}
    val_states = {(case["task_id"], case["state_index"]) for case in val_cases}
    overlap = train_states & val_states
    if overlap:
        raise ValueError(f"Optimization and selection sets share task/state pairs: {sorted(overlap)}")
    prompt = read_prompt(args.seed_prompt_file)

    try:
        from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything
    except ImportError as error:
        raise RuntimeError(
            "GEPA 0.1.4's optimize_anything API is required in the optimizer environment. "
            "Install GEPA in Python 3.10+ and use --worker-python for the VLA environment."
        ) from error

    reflection_lm = args.reflection_model
    direct = None
    if args.reflection_base_url:
        model = args.reflection_model[len("openai/"):] if args.reflection_model.startswith("openai/") else (
            args.reflection_model)
        log_path = args.reflection_log or str(Path(args.eval_log).with_suffix("")) + "-reflection.jsonl"
        direct = reflection_lm = ReflectionLM(model, args.reflection_base_url, log_path,
                                              max_tokens=args.reflection_max_tokens,
                                              temperature=args.reflection_temperature)
        print(f"Reflection: {model} at {args.reflection_base_url} (direct), log {log_path}", file=sys.stderr)

    engine_extra = {} if args.no_eval_cache else {"cache_evaluation": True}
    reflection_extra = ({} if args.reflection_minibatch_size is None
                        else {"reflection_minibatch_size": args.reflection_minibatch_size})
    config = GEPAConfig(
        engine=EngineConfig(run_dir=args.gepa_output_dir, max_metric_calls=gepa_budget,
                            parallel=False, seed=args.optimizer_seed, raise_on_exception=True,
                            **supported_kwargs(EngineConfig, engine_extra)),
        reflection=ReflectionConfig(reflection_lm=reflection_lm,
                                    **supported_kwargs(ReflectionConfig, reflection_extra)),
    )
    print(json.dumps({"gepa_max_metric_calls": gepa_budget, "hard_rollout_limit": args.max_evals,
                      "budget_margin": margin, "hide_canonical": args.hide_canonical,
                      "rewriter_postprocess": args.rewriter_postprocess}), file=sys.stderr)

    worker = WorkerClient(worker_command(args), args.eval_log, max_evals=args.max_evals,
                          hide_canonical=args.hide_canonical)
    try:
        result = optimize_anything(
            seed_candidate=prompt,
            evaluator=worker.evaluate,
            dataset=train_cases,
            valset=val_cases,
            objective=(
                "Maximize LIBERO rollout success by rewriting instructions. Preserve the exact requested task, "
                "object identities, spatial relations, and constraints; never add or change a goal."
            ),
            config=config,
        )
        if worker.failure is not None:
            raise RuntimeError("An evaluation failed; refusing to save a GEPA prompt") from worker.failure
        best = result.best_candidate
        if not isinstance(best, str) or not best.strip():
            raise RuntimeError("GEPA returned an invalid rewriter prompt")
        Path(args.output).write_text(best.strip() + "\n", encoding="utf-8")
        print(json.dumps({
            "output": args.output,
            "prompt_sha256": prompt_hash(best.strip()),
            "selection_score": result.val_aggregate_scores[result.best_idx],
            "total_evals": worker.calls,
        }, indent=2))
    finally:
        worker.close()
        if direct is not None:
            direct.close()


if __name__ == "__main__":
    main()
