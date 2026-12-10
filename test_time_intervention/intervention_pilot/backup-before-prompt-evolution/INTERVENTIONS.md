# Inference-time language interventions

This pipeline evaluates a frozen OpenVLA-OFT policy with an interchangeable instruction rewriter. It defaults to
`moojink/openvla-7b-oft-finetuned-libero-goal` and the OFT Goal configuration, **not** the standard OpenVLA checkpoint
named in the progress report. Confirm the shared checkpoint with the team before comparing results. Run commands from
the repository root in an environment configured according to [SETUP.md](SETUP.md) and [LIBERO.md](LIBERO.md).

## Scope and safeguards

- The built-in evaluator uses the original LIBERO environment and its original success condition. It only accepts
  cases explicitly marked `"goal_relation": "same"`. This is a dataset annotation, not an automatic semantic check.
  Paraphrases and irrelevant distractors must preserve the goal and constraints. For changed goals, object swaps,
  negation that adds constraints, or other counterfactuals, build a task-specific environment and goal/violation
  checker before running them; do not mark those cases `same` just to run them.
- Rewrites are **not** automatically checked for semantic fidelity. Audit input and output instructions, especially
  objects, destinations, spatial relations, and negations. A high success rate is not evidence that a changed rewrite
  preserves meaning.
- Original, input, and rewritten instructions are logged separately. Episodes that raise errors are recorded as
  `status: error`, not as policy failures; comparison and optimization reject such results.
- Use disjoint initial-state IDs for optimization, selection, and held-out testing. The optimizer enforces disjoint
  optimization/selection task-state pairs. Keep the held-out test file out of the optimizer entirely. The `generate`
  command checks actual state availability; end indices are exclusive.

## 1. Prepare cases

Generate a one-task pilot for state indices 0–9, 10–39, and 40–49:

```bash
python -m experiments.robot.libero.run_interventions generate \
  --task-ids 0 --start-state 0 --stop-state 10 --output train.jsonl
python -m experiments.robot.libero.run_interventions generate \
  --task-ids 0 --start-state 10 --stop-state 40 --output val.jsonl
python -m experiments.robot.libero.run_interventions generate \
  --task-ids 0 --start-state 40 --stop-state 50 --output test.jsonl
```

Omit `--task-ids` to include all tasks, or use `--suite` for another LIBERO suite. Each JSONL row is one episode:

```json
{"case_id":"goal:task0:state0:paraphrase1","task_id":0,"state_index":0,"category":"paraphrase","goal_relation":"same","instruction":"a meaning-preserving paraphrase of this task","env_seed":0}
```

Create paraphrase or distractor rows from the generated clean cases, retaining each task ID, state index, and seed;
assign every row a unique `case_id` and manually validate its instruction. The example text above is a placeholder,
not an actual task instruction. An omitted `instruction` uses the benchmark's canonical instruction. Keep the same
case files for every intervention. `env_seed` is optional and otherwise comes from `--env-seed`.

## 2. Run a baseline and a frozen rewriter

```bash
python -m experiments.robot.libero.run_interventions evaluate \
  --cases test.jsonl --rewriter identity --output baseline.jsonl

python -m experiments.robot.libero.run_interventions evaluate \
  --cases test.jsonl --rewriter openai \
  --rewriter-base-url http://localhost:8000/v1 --rewriter-model YOUR_MODEL \
  --rewriter-prompt-file frozen_prompt.txt --output rewritten.jsonl

python -m experiments.robot.libero.run_interventions compare \
  --baseline baseline.jsonl --intervention rewritten.jsonl --output comparison.json
```

The OpenAI-compatible endpoint must expose `POST /chat/completions`. `OPENAI_API_KEY` is sent as a bearer token when
set; configure the endpoint and model deliberately. `--rewriter-prompt-file` is optional and otherwise uses the
default rewriter instruction. Rewrites are cached per `(rewriter prompt, input instruction)` within a run. Their
usage and cache hits are logged where available.

The alternative `--rewriter command --rewriter-command 'YOUR_COMMAND'` invokes a command once per distinct input. It
receives JSON on stdin with `prompt` and `instruction` fields and must emit a JSON object with an `instruction`
field and optional `usage`. The command is executed without a shell. This interface can wrap a local Llama rewriter
or another prompt-evolution framework; it is not a built-in PromptEvolve integration.

Comparison requires identical case IDs, inputs, checkpoint, policy settings, and seeds. It reports paired success
changes, improvements, regressions, and 95% paired bootstrap intervals clustered by task, initial state, and seed.
These intervals describe the sampled cases and are unreliable when there are very few clusters.

## 3. Optimize with GEPA

The adapter targets `gepa==0.1.4` and requires Python 3.10 or later; the OpenVLA environment may use a
different Python version. Install GEPA and its reflection-model provider dependencies in a separate environment.
Supply the OpenVLA environment's interpreter to `--worker-python`. GEPA stays in the optimizer process while a
persistent worker loads the VLA once. For example, with an OpenAI-compatible rewriter and a GEPA reflection model:

```bash
/path/to/gepa-env/bin/python -m experiments.robot.libero.optimize_interventions \
  --worker-python /path/to/openvla-env/bin/python \
  --train-cases train.jsonl --val-cases val.jsonl \
  --rewriter openai --rewriter-base-url http://localhost:8000/v1 --rewriter-model YOUR_REWRITER_MODEL \
  --reflection-model YOUR_LITELLM_MODEL \
  --max-evals 100 --gepa-output-dir gepa-run \
  --eval-log optimization.jsonl --output frozen_prompt.txt
```

Configure the reflection model's provider credentials separately. `--max-evals` limits individual rollout
evaluations, not LLM calls or tokens; the evaluation log records each candidate and its rollout. GEPA checks its
budget at iteration boundaries; the worker enforces a hard limit and aborts without writing a prompt if an iteration
would exceed it. In that case retry with a larger budget and a fresh output directory. Allow enough budget
to evaluate the selection set and candidate revisions; 100 rollouts is only a small one-task pilot. The optimizer uses
success as its score and supplies the actual instructions, outcome, and steps as feedback. It does not infer a failure
cause or verify that the rewriter preserved meaning. Record external model calls, token costs, and any manual audits
as part of the experiment. After selecting the prompt, run the held-out cases using the commands in section 2; never
use held-out scores to update the prompt.

The worker also exposes newline-delimited JSON requests of the form `{"candidate": "...", "case": {...}}` on stdin,
returning a line prefixed `INTERVENTION_RESULT ` with either `result` or `error`. This provides a common rollout
fitness interface for another optimizer, subject to that optimizer's own adapter requirements.

## 4. Optimize with PromptBreeder

The adapter in `experiments/robot/libero/optimize_promptbreeder.py` uses the independently developed
[vaughanlove/PromptBreeder](https://github.com/vaughanlove/PromptBreeder), not an official DeepMind release. The
runbook pins a specific checkout and its dependencies. It calls that implementation's population and tournament
mutation code, replacing GSM8K fitness with LIBERO rollouts and its Cohere generation calls with an OpenAI-compatible
endpoint. It uses first-order, hypermutation, and lineage operators; GSM8K-dependent and unfinished operators are
excluded. This is a task-specific adaptation, not a reproduction of every operator or setting in the paper. The
upstream implementation mutates the losing unit in each pair, rather than copying the winner. All units start from
the same seed with different mutation instructions.

The generation champion is selected on training success and then scored on the selection set; the best selection
score across those champions and the seed determines the frozen prompt. Ties keep the earlier prompt. Fitness is
cached by candidate and case, so identical candidates do not incur duplicate rollouts. `--max-evals` covers both
training and selection rollouts. A generation only starts if its worst-case rollout cost fits; it may stop with
unused budget. The generation count, rollout count, scores, candidate results, and mutation calls are logged. LLM
call costs are separate from the rollout budget. Optimizer seeds do not guarantee deterministic model responses.
Use the same train, selection and held-out cases, checkpoint, policy settings, seed prompt and rewriter for GEPA and
PromptBreeder; report optimizer budgets and reflection/mutation models alongside the results. Different search
strategies can spend the same budget differently, so compare actual rollout counts too.

Inspect the logged input/output rewrites for meaning preservation before interpreting any scores. Both optimizers
can exploit the original success metric by producing invalid rewrites; neither verifies semantic fidelity. After
freezing and auditing the prompts, evaluate each once on the same untouched test file and compare both against the
same identity and unoptimized rewriter baselines, and against each other. Do not select or revise prompts based on
held-out results. See the runbook for commands.
