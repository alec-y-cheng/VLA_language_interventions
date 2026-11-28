# OpenVLA training-data intervention plan

Start every LoRA run from the same `openvla/openvla-7b-finetuned-libero-goal`
checkpoint at revision `fa5ae1e7509348889295bba8e08621d8b55e9baf`. Compare each
adapter against canonical-only LoRA to measure what the augmentation adds.
Evaluate the frozen checkpoint too, so we can relate the results to the
project's inference-time and feedback experiments.

[Project progress report](../CS7650_Progress_Report.pdf#page=2) · [Checkpoint configuration](../configs/stage_b_full_warmup.json)

## Folder layout

| Folder | Planned contents |
| --- | --- |
| [`canonical_only/`](canonical_only/) | Training configuration and adapter for additional fine-tuning on original commands. |
| [`paraphrase/`](paraphrase/) | Paraphrase generator, reviewed instruction bank, and adapter. |
| [`counterfactual/`](counterfactual/) | Alternate goal definitions, demonstration collection and replay checks, and adapter. |
| [`variable_context/noise_only/`](variable_context/noise_only/) | Neutral text bank, context placement and length configuration, and adapter. |
| [`variable_context/mixed_guidance/`](variable_context/mixed_guidance/) | Verified example guidance, matched neutral context, and adapter. |
| [`cross_evaluation/`](cross_evaluation/) | Frozen case manifests, rollout runner, and cross-robustness report. |

## Shared training and splits

- Start with the official `libero_goal_no_noops` RLDS demonstrations. Use the
  pinned OpenVLA training recipe and the existing LIBERO simulator. Match LoRA
  rank and targets, image processing, action normalization, optimizer steps,
  effective batch size, and training seed across arms. Keep the frame and
  action sampling identical for arms that only change text. Record the data
  revision, train split, config, and checkpoint for each run.
- Develop on the existing states 10–19 for tasks 0, 3, and 6. Reuse the frozen
  90-case Goal and 90-case Para manifests on states 20–49 for final comparison
  with the other interventions. Exclude their rollout data and Para text from
  augmentation. For custom counterfactual scenes, freeze separate development
  and test starts before collecting demonstrations. Review training-demo
  provenance before claiming that any simulator starts are unseen.
- Keep image and action labels aligned in every example. Supervise the action
  tokens with the standard OpenVLA loss. Verify that saved adapters reload with
  the same action normalization before running evaluation.

[Official Goal training data](https://huggingface.co/datasets/openvla/modified_libero_rlds/tree/main/libero_goal_no_noops) · [OpenVLA LoRA training guide](https://github.com/openvla/openvla#fine-tuning-openvla-via-lora) · [Shared evaluation protocol](../feedback_intervention/README.md#data-and-evaluation)

## 1. Extra LIBERO-only training LoRA

Train on the original Goal command attached to each demonstration. This arm
controls for extra optimizer updates and additional exposure to the original
demonstrations. Save its training manifest and adapter for use across the
entire evaluation grid.

## 2. Paraphrase LoRA

Use the LIBERO demonstrations and sample a mix of the original instructions
and reviewed paraphrases. Every wording variant uses the same camera frames and
action targets as its canonical source. Start with a balanced mix of originals
and paraphrases so the policy continues to see the standard Goal phrasing.

| Canonical instruction | Action phrasing | Goal-state phrasing for the stock wrapper |
| --- | --- | --- |
| `open the middle drawer of the cabinet` | `pull open the cabinet's middle drawer` | `make sure the cabinet's middle drawer is open` |
| `open the top drawer and put the bowl inside` | `after opening the top drawer, place the bowl inside` | Use action phrasing to keep both steps and their order explicit. |
| `put the cream cheese in the bowl` | `place the cream cheese inside the bowl` | `ensure that the cream cheese ends up in the bowl` |

Use Gemma to generate variants offline. Give it the canonical command and a
task record specifying the required action, object, destination, constraints,
and ordering. Ask for a JSON list with the phrasing type for each variant.
Use scripted checks for format, deduplication, and obvious entity changes,
then review the candidates for semantic equivalence. Add goal-state variants
when the desired outcome preserves the task's requirements. For example,
`the plate should be in front of the stove` omits the requirement to push it.
Deduplicate against the frozen evaluation text and save the reviewed bank
with its generation prompt and provenance. Report results by phrasing type.

The stock OpenVLA wrapper inserts the instruction after `What action should
the robot take to`. Use forms such as `ensure that the cream cheese ends up in
the bowl` in the first training run so that question remains grammatical.
Test raw declaratives like `The cream cheese should be in the bowl.` as a
separate diagnostic. Put the task text on its own line and follow it with
`What action should the robot take?` in both the command and declarative
conditions. Apply the same layout to any matched training control if this
diagnostic becomes a training comparison.

[OpenVLA training prompt builder](../external/openvla/prismatic/vla/datasets/datasets.py#L34)

## 3. Counterfactual LoRA

Use the built-in bowl-on-plate and bowl-on-stove tasks to smoke-test the
collection and evaluation path. Both goals were part of Goal fine-tuning,
so that pair is a check of the pipeline. For the augmentation comparison,
introduce verified training demonstrations of alternate object–destination or
object–action combinations and reserve some combinations for evaluation.

Prefer alternate goals that use existing objects from the same scene. For
example, the cream cheese can target the bowl or plate from the same starting
scene. Give each command its own success predicate. Collect new demos by
teleoperation or scripted control where a matching demonstration is missing.
Replay each demo, verify the requested outcome, and export time-aligned frames
and actions to RLDS. If a new object is needed, define its spawn region and
generate matching starts in the existing simulator.

Keep the total training exposure matched by replacing a fixed share of the
canonical draws with counterfactual draws. Balance the alternate goals and
match starting scenes across the paired demonstrations where feasible. Track
the exact combinations seen during the new LoRA run and those known to be in
the original Goal checkpoint's fine-tuning data.

For the counterfactual comparison, match the newly collected data source as
well as the update budget. Give the matched canonical control the same share
of scripted demonstration draws from the same starts, all with canonical
goals. The counterfactual arm can draw from both destinations at that share.

## 4. Variable-context LoRA

Train the **noise-only** adapter on a mix of clean commands and commands with
neutral notes. Sample across short, medium, and long token ranges that cover
our actual lesson lengths. Sample note content, length, and position
independently of task and scene, and keep each sampled prompt fixed across
the corresponding demonstration. Use varied notes plus clean examples so
the model sees multiple lengths and both context positions for each task.

Move the same labeled context block around the whole instruction. Use a
**prefix** and a **suffix** in training, with prefix and suffix notes drawn
from the same pool. The suffix matches the appended-lesson evaluator.

```text
In: context: This trial is part of a scheduled evaluation.
What action should the robot take to put the cream cheese in the bowl?
Out:
```

```text
In: What action should the robot take to put the cream cheese in the bowl?
context: This trial is part of a scheduled evaluation.
Out:
```

Train the **mixed-guidance** adapter with the same clean fraction, position
mix, and token-length distribution. Replace some neutral notes with guidance
verified against the demonstrated behavior. Where possible, pair the same
starting scene and task with two valid approaches and a note that identifies
the approach each demonstration actually takes. That supplies an action
training signal for using relevant context. Moving only neutral text tests
whether the policy can tolerate it across positions. Keep note style and
placement comparable between guidance and noise so location gives no cue
about whether to follow a note.

Evaluate both adapters with the plain instruction, unseen neutral notes,
and the existing frozen Gemma lessons, including the lessons generated with
failure images as evidence. Compare each lesson with filler matched in token
count and position. Include a diagnostic set with verified guidance to test
whether a policy can act on it when the advice is applicable.

## 5. Final cross-robustness evaluation

Run the frozen checkpoint and every adapter on the same test grid. Freeze
the cases and success checks before choosing final adapters. Pair comparisons
on identical starts, with the same action budget and evaluation settings.

| Test | Cases and score |
| --- | --- |
| Clean Goal | Original commands and official goal success. Measures whether clean performance is preserved. |
| Held-out Para | Same scenes with unseen equivalent phrasing. Report success and the drop from clean Goal. |
| Distractor robustness | Add unseen neutral notes or irrelevant references to visible objects. Keep the goal unchanged. Measure success and drop from the paired clean prompt by distractor type, token length, and position. |
| Lesson usefulness | Compare original instruction plus a lesson against the paired clean prompt and matched filler. Report both the gain over filler and the change from clean performance. |
| Semantic sensitivity | Change the object, destination, or action and score the requested and original goals. Report alternate-goal success, original-goal fallback, and failures to reach either. |
| Prior conflict | Keep familiar and alternate choices visible. Request feasible, held-out combinations that conflict with a frequent training association. Measure how often the model follows the new goal. |
| Negation | Pair a clear positive goal with a prohibition, such as `put the bowl on the plate and do not put it on the stove`. Score the requested goal and violations of the prohibited action or outcome. |

Report per-task and aggregate success counts, percentage-point changes
against canonical-only LoRA, and paired recoveries and regressions. The grid
shows which gains transfer across perturbations. Compare plain versus noise
to measure context tolerance, and lesson versus matched noise to measure
whether the lesson content helps.

## Implementation order after review

1. Stage the Goal demonstrations and verify a training batch, one optimizer
   update, a saved adapter, and a simulator rollout from the reloaded model.
2. Run canonical-only and paraphrase LoRA first. Use the same checkpoint
   loading and case manifests for their development comparisons.
3. Add variable context and verify both positions and token-length ranges
   in a batch and a development rollout. Run the noise-only arm while
   preparing verified guidance for the mixed arm.
4. Validate the counterfactual collection pipeline on built-in Goal tasks.
   Freeze alternate goals and splits, then collect and verify missing demos.
5. Freeze all models and run the cross-robustness grid. The evaluation entry
   point needs an explicit checkpoint or adapter input so every model can
   reuse the existing LIBERO rollout and scoring logic.

## Pilot entry points

The [dataset staging script](stage_data.py) downloads the pinned Goal RLDS
split and writes a manifest after checking its shards. The
[canonical smoke runner](canonical_only/train.py) performs eight updates by
default, saves the LoRA weights, and reloads them for one development rollout.
Use the smoke result to check data loading, loss, and adapter reload. The
eight-update budget is for pipeline verification.

The [Gemma paraphrase generator](paraphrase/prepare.py) and the
[neutral-context preparation script](variable_context/noise_only/prepare.py)
can run while the smoke test is queued or running. The paraphrase generator
produces candidates for review. Neutral notes use the pinned tokenizer to
measure added tokens in both prompt positions. Both stages reuse existing
demonstrations. Counterfactual collection and mixed guidance need verified
demonstrations or annotations that support the additional supervision.

The [counterfactual preflight](counterfactual/preflight.py) generates a
cream-cheese-on-plate BDDL task alongside the existing bowl-on-plate and
bowl-on-stove probes. It reuses Goal task 6, state 10 for all three checks and
verifies the intended and fallback predicates. For the cream cheese task it
also replays the recorded canonical rollout to check that placing the cream
cheese in the bowl is scored as fallback. The state-placement probes test
the scoring and scene compatibility. Demonstration collection supplies
robot actions in a later job.

The [paired collector](counterfactual/collect.py) runs a scripted
pick-and-place controller for both cream cheese destinations from each
sampled start. The training recordings come from fresh seeds. A successful
development rollout calibrates the relative grasp pose only. The collector
saves fixed fixture transforms alongside the simulator state. Camera replay
checks both goal outcomes and verifies identical initial simulator states and
frames from both cameras within each pair. The collector reports rejected starts.
Its headless mode checks controller coverage without saving training data.

The [RLDS export](counterfactual/export_rlds.py) checks generated starts
against the saved Goal benchmark states, writes episodes in the official
Goal schema, verifies all recorded actions on readback, and loads both
instruction labels through OpenVLA's RLDS reader. It also reports how many
raw steps fall outside the canonical action normalization bounds. Keep the
counterfactual data as a companion dataset and match the training budget when
sampling it into the canonical corpus.

For the four-goal collection, recover bowl grasp poses using the
[calibration script](counterfactual/calibrate_bowl.py). The same collector then
records cream cheese in bowl, cream cheese on plate, bowl on plate, and bowl on
stove from each shared start. Include the first verified four-demo group in
the corpus, then collect the remaining starts in parallel shards with disjoint
seed ranges. Export all 30 complete groups together for 120 demonstrations.
Keep cream cheese on the stove available as an evaluation-only goal.

### First matched LoRA comparison

Run the canonical-only control and the counterfactual arm from the pinned
Goal checkpoint for 4,200 optimizer updates. Use rank 32, alpha 16, linear
targets, AdamW at `5e-5`, bfloat16, and seed 7. Each update accumulates four
microbatches of four examples. Three microbatches come from the official
Goal training stream and one comes from the scripted demonstrations. This
gives each arm 50,400 official draws and 16,800 scripted draws. That is about
one pass worth of official training draws. Both arms use the same image
preprocessing and canonical action normalization.

The [paired sampler](counterfactual/mix.py) chooses the same scripted start,
goal slot, and relative trajectory time for both arms. Every scripted
microbatch covers all four goal slots in random order. In the control, the
cream-cheese-on-plate slot uses the cream-cheese-in-bowl trajectory from the
same start. The counterfactual arm uses the alternate trajectory. Each arm
publishes its latest adapter every 700 steps and runs a development rollout
after reloading the final adapter. Evaluate the two trained adapters at the
same optimizer step.

The [noise-only training augmentation](variable_context/noise_only/augmentation.py)
uses the matched canonical data stream, including its scripted substitution.
Assign each trajectory a clean prompt, prefix note, or suffix note with
probabilities 50%, 25%, and 25%. The annotation stays fixed within each
trajectory. The preflight checks the actual training wrapper against the
evaluation formatter and verifies that the supervised action tokens are
identical across the three formats. Use the same 4,200 updates and adapter
hyperparameters as the canonical control.

The [paraphrase augmentation](paraphrase/augmentation.py) uses that same
matched canonical stream. For each trajectory, it keeps the original
instruction with probability 50% and otherwise selects one of the reviewed
variants for its task. The language stays consistent within the trajectory.
The preflight checks coverage against the actual Goal training split and
verifies that every reviewed wording leaves the supervised action tokens
unchanged. Use the same 4,200 optimizer updates and adapter hyperparameters.

### Development validation of the completed adapters

The [validation runner](cross_evaluation/run.py) checks the saved adapter
metadata against the pinned Goal checkpoint and executes a finite-action
probe on the adapter's saved development start before collecting results.
For each adapter, it uses 30 paired Goal and Para starts, adds neutral prefix
and suffix conditions on all 30 Goal starts, and tests cream cheese on plate
and bowl on plate across the same ten cream-cheese starts. It records both
types of alternate-goal fallback. File hashes check that the initial images
match across conditions and models. The combined report uses canonical-only
LoRA as the trained control and includes the saved frozen Goal baseline.
