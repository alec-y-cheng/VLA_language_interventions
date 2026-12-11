# Appended feedback evaluation

Evaluate the original LIBERO-Goal OpenVLA checkpoint on tasks 0, 3, and 6. Goal and Para use the same starting scenes. States 0–9 supply warm-up evidence, 10–19 are for development, and 20–49 are held out for evaluation. Each held-out condition has 90 rollouts per suite.

Gemma writes an unrestricted lesson, a one- or two-sentence text lesson, and a short lesson informed by terminal images. Its evidence includes simulator goal checks, diagnostic subgoals, and trajectory summaries. OpenVLA receives the original action question followed by a separate context line. Each lesson is compared with length-matched neutral filler and the plain instruction.

Run `./scripts/bootstrap.sh` and `./scripts/setup_stage_a_env.sh` from the repository root to set up the simulator and OpenVLA. Create the Goal and Para case manifests before evaluation. To build Para's final manifest, pass the development manifest to `--development-cases`.

```bash
python -m feedback_intervention.cases --help
```

- [Run the plain baseline](baseline/README.md)
- [Generate and evaluate lessons](lessons/README.md)
- [Saved lesson text and prompts](../artifacts/feedback_intervention/lessons.json)
- [Report](../docs/experiment_results.md)
