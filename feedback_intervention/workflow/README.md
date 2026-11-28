# Sequential Workflows

Run from the repository root after freezing cases and replaying warm-up.
Prepare both workflow arms, wait for the job to finish, then evaluate the
frozen plans. Use a separate plan file for each case manifest.

```bash
FEEDBACK_OUT=artifacts/feedback_intervention
bash feedback_intervention/workflow/run.sh prepare \
  --cases "$FEEDBACK_OUT/cases/development_goal.json" \
  --evidence "$FEEDBACK_OUT/validation/warmup_evidence.json" \
  --output "$FEEDBACK_OUT/development_goal/plans.json"
bash feedback_intervention/workflow/run.sh evaluate \
  --cases "$FEEDBACK_OUT/cases/development_goal.json" \
  --plans "$FEEDBACK_OUT/development_goal/plans.json" \
  --baseline "$FEEDBACK_OUT/development_goal/baseline" \
  --output "$FEEDBACK_OUT/development_goal/workflow"
```

The summary pairs failure-informed and instruction-only workflows. Passing
`--baseline` also reports comparisons against the original instruction.
