# Failure Feedback Evaluation Plan

Use the original LIBERO-Goal OpenVLA checkpoint as a frozen policy. The first
experiment tests whether appending a lesson from past mistakes improves
success. The second tests whether the same failure evidence improves a
sequential plan. The existing warm-up archive covers tasks 0, 3, and 6.

## Data and evaluation

- **Warm-up, states 0–9:** Replay saved actions and verify the recorded outcome
  and gripper-motion summary. Record official goal checks, diagnostic subgoals,
  and a true terminal image taken after the last action. Use failed attempts
  as evidence and up to two same-task successes for comparison.
- **Development, states 10–19:** Check the prompts, lesson format, workflow
  transitions, and image ingestion. The `smoke` split runs one state per task.
- **Final, states 20–49:** Use frozen evidence, prompts, and harness settings.
  Evaluate all 90 scheduled cases per condition on Goal and 90 on a
  reproducible Para subset. The Para sampler excludes old pilot variants and
  the new development variants. It cycles across action, object, and compound
  paraphrase types. Use the same LIBERO-Goal scenes and vary instruction text.
  The three-task subset supports a scoped evaluation.

Report successes, paired recoveries and regressions against baseline, changes
against the relevant control, and prompt lengths. Use LIBERO's official success
check on one continuous rollout with a 300-action budget. The matched case
manifest and initial image checks verify pairing across runs.

## Baseline

Run the task instruction verbatim under the standard original OpenVLA prompt
wrapper. Reuse the same frozen cases when running the other folders.

## Appended lessons

Gemma writes three lessons per task with failures. It receives the same
verified text evidence in every generation. The short image arm also receives
one terminal image per failed rollout. OpenVLA receives only the current
instruction and the resulting text lesson.

| Arm | Evidence for Gemma | Appended text |
| --- | --- | --- |
| Unrestricted lesson | Text | Lesson without a brevity instruction |
| Short lesson | Text | One or two sentences |
| Short image lesson | Text and terminal failure images | One or two sentences |
| Neutral controls | Fixed neutral prose | One filler per lesson, matched as closely as possible by OpenVLA prompt tokens |

Compare each lesson to its neutral control and to the baseline. Compare short
image with short text to estimate the value of adding images to the lesson
writer. Cases from tasks without an evidence-supported lesson receive the
instruction alone. Record these cases through the saved generation artifacts.

The vision probe tests whether Gemma can infer visible task-relevant facts
from the true terminal frames. It gives Gemma the same questions with and
without an image, keeps simulator labels out of both prompts, and scores
answers and abstentions against the replayed predicates. Include failure
frames and one successful frame per task. The held-out lesson comparison
measures whether the added images improve rollout outcomes.

The replay distinguishes two failure patterns on the top-drawer task. In
state 4 the drawer stayed closed. In state 8 it opened at step 55 and the
bowl never went inside. Both differences are visible in the terminal frames.
The predicate history supplies timing and transient contact evidence that a
single frame cannot establish.

## Sequential workflow

Gemma produces one to three commands from the current instruction. The
failure-informed arm also gets the same-task warm-up text packet, with the
original Goal command removed from the packet. Both arms receive the same
current input, including the raw paraphrase for Para. Plans are frozen before
rollouts. A 300-action budget is divided evenly across commands. The harness
advances on the same fixed schedule in both arms and ends early when LIBERO
reports overall success. A fixed schedule keeps simulator diagnostics out of
the transition decision.

## Run order

From the repository root, use the existing original OpenVLA and Gemma cluster
environments. Create case files first, then replay warm-up before preparing
lessons or workflows. Wait for each dependency to finish before using its
output. Separate output paths preserve development and final runs.
If a rollout job reaches its Slurm time limit, submit the same command again
with the same output directory. It will reuse completed episodes that match
the frozen inputs.

```bash
export FEEDBACK_OUT=artifacts/feedback_intervention
python -m feedback_intervention.cases --split development --suite goal
python -m feedback_intervention.cases --split development --suite para
python -m feedback_intervention.cases --split final --suite goal
python -m feedback_intervention.cases --split final --suite para \
  --development-cases "$FEEDBACK_OUT/cases/development_para.json"
```

The runnable entry points are [baseline](baseline/README.md),
[lessons](lessons/README.md), and [workflow](workflow/README.md).
