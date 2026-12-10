"""Optimize the LIBERO rewriter using an external PromptBreeder implementation."""

import argparse
import copy
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

from experiments.robot.libero.intervention_utils import POSTPROCESSORS, Rewriter, load_cases, prompt_hash, read_prompt
from experiments.robot.libero.optimize_interventions import WorkerClient, worker_command


MUTATION_SYSTEM = (
    "You are evolving a system prompt for rewriting robot task instructions. "
    "Return only the requested prompt, without quotes or commentary. "
    "The rewriter must preserve actions, objects, spatial relations, destinations, and all constraints."
)
MUTATION_PROMPTS = (
    "Improve this rewriter system prompt while retaining its meaning-preservation requirements:",
    "Make this rewriter system prompt clearer and more precise without changing its objective:",
    "Revise this rewriter system prompt to avoid ambiguities while preserving every task constraint:",
    "Simplify this rewriter system prompt without removing any semantic safeguards:",
)


def load_promptbreeder(path):
    root = Path(path).resolve()
    if not (root / "pb" / "mutation_operators.py").is_file():
        raise ValueError(f"Not a PromptBreeder checkout: {root}")
    previous_dir = os.getcwd()
    previous_bytecode = sys.dont_write_bytecode
    sys.path.insert(0, str(root))
    try:
        os.chdir(root)
        sys.dont_write_bytecode = True
        from pb import create_population
        from pb import mutation_operators
    finally:
        os.chdir(previous_dir)
        sys.dont_write_bytecode = previous_bytecode
        sys.path.remove(str(root))
    return create_population, mutation_operators


class MutationModel:
    def __init__(self, model, base_url, log_path):
        self.rewriter = Rewriter("openai", model=model, base_url=base_url)
        self.log = open(log_path, "w", encoding="utf-8")

    def generate(self, prompt):
        text, usage = self.rewriter._openai(prompt, MUTATION_SYSTEM)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Mutation model returned an empty or non-string prompt")
        self.log.write(json.dumps({"input": prompt, "output": text, "usage": usage}, ensure_ascii=False) + "\n")
        self.log.flush()
        return [SimpleNamespace(text=text.strip())]

    def close(self):
        self.log.close()


class Fitness:
    def __init__(self, worker, max_evals):
        self.worker = worker
        self.max_evals = max_evals
        self.used = 0
        self.cache = {}

    def score(self, candidate, cases):
        if not isinstance(candidate, str) or not candidate.strip():
            raise ValueError("PromptBreeder produced an empty candidate")
        scores = []
        for case in cases:
            key = (candidate, case["task_id"], case["state_index"], case["case_id"])
            if key not in self.cache:
                if self.used >= self.max_evals:
                    raise RuntimeError("Rollout budget exhausted before a complete evaluation")
                score, _ = self.worker.evaluate(candidate, case)
                self.used += 1
                self.cache[key] = score
            scores.append(self.cache[key])
        return sum(scores) / len(scores)


def evolve(create_population, operators, model, fitness, prompt, train, val, population_size, generations):
    population = create_population(
        tp_set=["Rewrite robot task instructions without changing the task."],
        mutator_set=[MUTATION_PROMPTS[index % len(MUTATION_PROMPTS)] for index in range(population_size)],
        problem_description=prompt,
    )
    initial_fitness = fitness.score(prompt, train)
    best_prompt = prompt
    best_score = fitness.score(prompt, val)
    for unit in population.units:
        unit.P = prompt
        unit.fitness = initial_fitness
    population.elites.append(copy.deepcopy(population.units[0]))
    operators.MUTATORS = [
        operators.first_order_prompt_gen,
        operators.first_order_hypermutation,
        operators.zero_order_hypermutation,
        operators.lineage_based_mutation,
    ]
    completed = 0
    for generation in range(generations):
        worst_case = (population_size // 2) * len(train) + len(val)
        if fitness.max_evals - fitness.used < worst_case:
            break
        operators.mutate(population, model)
        for unit in population.units:
            unit.fitness = fitness.score(unit.P, train)
        champion = max(population.units, key=lambda unit: unit.fitness)
        population.elites.append(copy.deepcopy(champion))
        validation_score = fitness.score(champion.P, val)
        if validation_score > best_score:
            best_prompt, best_score = champion.P, validation_score
        completed = generation + 1
        print(json.dumps({"generation": completed, "train_score": champion.fitness,
                          "selection_score": validation_score, "rollouts": fitness.used}), file=sys.stderr)
    return best_prompt, best_score, completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--promptbreeder-dir", required=True)
    parser.add_argument("--worker-python", required=True)
    parser.add_argument("--train-cases", required=True)
    parser.add_argument("--val-cases", required=True)
    parser.add_argument("--seed-prompt-file")
    parser.add_argument("--output", required=True)
    parser.add_argument("--eval-log", required=True)
    parser.add_argument("--mutation-log", required=True)
    parser.add_argument("--max-evals", type=int, required=True)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--population-size", type=int, default=4)
    parser.add_argument("--optimizer-seed", type=int, default=7)
    parser.add_argument("--mutation-model", required=True)
    parser.add_argument("--mutation-base-url", default="http://localhost:8000/v1")
    parser.add_argument("--rewriter", choices=["openai", "command"], required=True)
    parser.add_argument("--rewriter-model")
    parser.add_argument("--rewriter-base-url", default="http://localhost:8000/v1")
    parser.add_argument("--rewriter-command")
    parser.add_argument("--rewriter-postprocess", choices=POSTPROCESSORS, default="none")
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--checkpoint", default="moojink/openvla-7b-oft-finetuned-libero-goal")
    parser.add_argument("--env-seed", type=int, default=0)
    parser.add_argument("--policy-seed", type=int, default=7)
    parser.add_argument("--num-open-loop-steps", type=int, default=8)
    args = parser.parse_args()
    if args.population_size < 2 or args.population_size % 2 or args.generations < 1:
        parser.error("--population-size must be even and at least 2; --generations must be positive")
    if args.rewriter == "openai" and not args.rewriter_model:
        parser.error("--rewriter-model is required for the openai rewriter")
    if args.rewriter == "command" and not args.rewriter_command:
        parser.error("--rewriter-command is required for the command rewriter")
    train, val = load_cases(args.train_cases), load_cases(args.val_cases)
    overlap = {(case["task_id"], case["state_index"]) for case in train} & {
        (case["task_id"], case["state_index"]) for case in val
    }
    if overlap:
        raise ValueError(f"Optimization and selection sets share task/state pairs: {sorted(overlap)}")
    if args.max_evals < len(train) + len(val):
        parser.error("--max-evals must cover the seed prompt on both train and selection sets")
    prompt = read_prompt(args.seed_prompt_file)
    create_population, operators = load_promptbreeder(args.promptbreeder_dir)
    random.seed(args.optimizer_seed)
    command = worker_command(args)
    model = MutationModel(args.mutation_model, args.mutation_base_url, args.mutation_log)
    try:
        worker = WorkerClient(command, args.eval_log)
        try:
            fitness = Fitness(worker, args.max_evals)
            best, score, completed = evolve(create_population, operators, model, fitness, prompt, train, val,
                                             args.population_size, args.generations)
            Path(args.output).write_text(best.strip() + "\n", encoding="utf-8")
            print(json.dumps({"output": args.output, "prompt_sha256": prompt_hash(best.strip()),
                              "selection_score": score, "total_evals": fitness.used,
                              "completed_generations": completed}, indent=2))
        finally:
            worker.close()
    finally:
        model.close()


if __name__ == "__main__":
    main()
