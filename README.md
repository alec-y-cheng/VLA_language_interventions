# Robust Language Interventions for VLA Models

CS 7650 group project comparing language interventions for vision-language-action models.

## Shared components

| Component | Use |
| --- | --- |
| [OpenVLA](https://github.com/openvla/openvla) | Base VLA model and LIBERO-Goal checkpoint. |
| [LIBERO-Goal](https://github.com/Lifelong-Robot-Learning/LIBERO) | Original demonstrations for fine-tuning and clean evaluation. |
| [LIBERO-Para](https://github.com/cau-hai-lab/LIBERO-Para) | Held-out paraphrase-robustness evaluation. |

Run `./scripts/bootstrap.sh` to download the shared source repositories into
`external/`. The [project progress report](CS7650_Progress_Report.pdf) records
the original project proposal and scope.

## Active experiments

| Experiment | Entry points | Results |
| --- | --- | --- |
| Original OpenVLA baseline | [Baseline runner](feedback_intervention/baseline/README.md) | [Goal](artifacts/feedback_intervention/final_goal/baseline/summary.json) and [Para](artifacts/feedback_intervention/final_para/baseline/summary.json) |
| Gemma feedback | [Lesson and workflow protocol](feedback_intervention/README.md) | [Goal](artifacts/feedback_intervention/final_goal/) and [Para](artifacts/feedback_intervention/final_para/), including prompt and simulator checks in [the failure audit](artifacts/feedback_intervention/prompt_failure_audit/) |
| Training-data LoRA | [Training and validation plan](training_data_intervention/README.md) | [Development results](artifacts/training_data_intervention/validation/matched_v1/summary.json) and [final held-out evaluation](artifacts/training_data_intervention/validation/heldout_v1/) |

The current feedback and LoRA comparisons use task IDs 0, 3, and 6. States
0–9 supply the original OpenVLA warm-up evidence, states 10–19 are the
development split, and states 20–49 are held out. The final grid includes
frozen OpenVLA and four adapters trained with canonical-only, noise-only,
counterfactual, and paraphrase data. The [frozen protocol](artifacts/training_data_intervention/validation/heldout_v1/protocol.json)
records the exact prompts, initial frames, and adapter versions.

## Original OpenVLA setup check

```bash
./scripts/setup_stage_a_env.sh
mkdir -p logs
sbatch scripts/slurm/stage_a.sbatch
```

This runs one baseline episode on LIBERO-Goal task 0, initial state 0. The
checkpoint revision and rollout settings are in [the baseline config](configs/stage_a.json).
The job uses disposable model caches on the compute node and writes its result
and video to `artifacts/stage_a/`.

## Earlier Gemma rewrites

The original OpenVLA results and saved Gemma instructions are available for
[Goal](artifacts/stage_c_gemma_rewrite_ablation/) and
[Para](artifacts/archive/stage_c_para_pilot_openvla_discrete_20261116/).
The older Stage C runners, OFT checkout and environment, and Llama experiments
are stored in the [retired archive](artifacts/archive/retired_20261127/README.md).
