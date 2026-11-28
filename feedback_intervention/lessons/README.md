# Appended Lessons

Run from the repository root. Run replay first and wait for it to finish.
Run the image probe to check visible evidence before generating the final
lesson set. The generation command uses the same cached Gemma checkpoint as
the earlier Para pilot. Set `VLA_GEMMA_ROOT` if the Gemma serving checkout
lives elsewhere.

```bash
FEEDBACK_OUT=artifacts/feedback_intervention
bash feedback_intervention/lessons/run.sh replay \
  --output "$FEEDBACK_OUT/validation/warmup_evidence.json"
bash feedback_intervention/lessons/run.sh verify-images \
  --evidence "$FEEDBACK_OUT/validation/warmup_evidence.json" \
  --output "$FEEDBACK_OUT/validation/image_probe.json"
bash feedback_intervention/lessons/run.sh prepare \
  --evidence "$FEEDBACK_OUT/validation/warmup_evidence.json" \
  --output "$FEEDBACK_OUT/lessons.json"
```

After generating lessons and completing the corresponding baseline, run the
six-rollout format check below. It uses the first development baseline success
per task and reuses the exact short lesson and neutral filler recorded in the
prior run. The question ends before the context line in the corrected layout.

```bash
bash feedback_intervention/lessons/run.sh format-check \
  --cases "$FEEDBACK_OUT/cases/development_goal.json" \
  --baseline "$FEEDBACK_OUT/development_goal/baseline" \
  --prior "$FEEDBACK_OUT/development_goal/lessons" \
  --output "$FEEDBACK_OUT/development_goal/lesson_format_check"
```

For a full lesson evaluation, the runner places the context after the
question mark and token-matches the neutral filler against that layout.
Reuse the same frozen lessons across Goal and Para. Use a separate output
directory for each case manifest and prompt layout.

```bash
bash feedback_intervention/lessons/run.sh evaluate \
  --cases "$FEEDBACK_OUT/cases/development_goal.json" \
  --lessons "$FEEDBACK_OUT/lessons.json" \
  --baseline "$FEEDBACK_OUT/development_goal/baseline" \
  --output "$FEEDBACK_OUT/development_goal/lessons_separate_context"
```
