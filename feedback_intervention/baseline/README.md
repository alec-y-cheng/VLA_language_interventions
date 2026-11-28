# Original OpenVLA Baseline

Run from the repository root after freezing the matching cases. The launcher
prints the Slurm job ID. Use `final_goal` or `final_para` in the paths for
the frozen final runs.

```bash
FEEDBACK_OUT=artifacts/feedback_intervention
bash feedback_intervention/baseline/run.sh \
  --cases "$FEEDBACK_OUT/cases/development_goal.json" \
  --output "$FEEDBACK_OUT/development_goal/baseline"
```

The result includes `inputs.json`, one record per case under `episodes/`,
and `summary.json`. The other runners accept this result directory via
`--baseline`.
