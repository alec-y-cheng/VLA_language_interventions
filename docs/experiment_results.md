# OpenVLA feedback results

## Appended lessons on held-out Goal and Para

These two tables cover three tasks on states 20–49. Each cell reports **Goal / Para successes, out of 90 per suite**. The same Gemma lessons and matched controls were used for frozen OpenVLA and both LoRAs.

### Frozen OpenVLA

| Input condition | Frozen OpenVLA |
| --- | ---: |
| Plain instruction | 50 / 25 |
| Neutral prefix | 31 / 10 |
| Neutral suffix | 6 / 2 |
| Unrestricted appended lesson | 0 / 0 |
| Matched unrestricted filler | 0 / 0 |
| Short text-only lesson | 1 / 0 |
| Matched short text filler | 1 / 0 |
| Short image-informed lesson | 1 / 0 |
| Matched image-informed filler | 0 / 0 |

### Canonical-only and noise-only LoRA

| Input condition | Canonical-only LoRA | Noise-only LoRA |
| --- | ---: | ---: |
| Plain instruction | 52 / 33 | 57 / 36 |
| Neutral prefix | 31 / 6 | 56 / 34 |
| Neutral suffix | 13 / 2 | 49 / 21 |
| Unrestricted appended lesson | 0 / 0 | 22 / 14 |
| Matched unrestricted filler | 0 / 0 | 57 / 31 |
| Short text-only lesson | 0 / 0 | 26 / 12 |
| Matched short text filler | 0 / 0 | 60 / 29 |
| Short image-informed lesson | 0 / 0 | 34 / 15 |
| Matched image-informed filler | 0 / 0 | 41 / 26 |

With the short image-informed lesson, noise-only LoRA increased success from **1 to 34 on Goal** and **0 to 15 on Para** relative to frozen OpenVLA. Its matched filler still scored **41 on Goal** and **26 on Para**. This supports improved tolerance to appended context. Whether the advice itself helps remains open. [Saved results](../artifacts/training_data_intervention/validation/heldout_v1/summary.json) · [Case and checkpoint protocol](../artifacts/training_data_intervention/validation/heldout_v1/protocol.json)

## Shared compact grid

These success rates cover ten tasks on states 20–29. The checkpoints received the team’s benchmark prompts without appended lessons. Noise-only improved distractor success by **43.0 percentage points** compared with canonical-only.

| Evaluation category | Frozen OpenVLA | Canonical-only LoRA | Noise-only LoRA |
| --- | ---: | ---: | ---: |
| Clean | 67.0% | 64.0% | 77.0% |
| Distractor | 17.7% | 17.3% | 60.3% |
| Negation | 24.0% | 24.5% | 29.0% |
| Semantic | 78.0% | 83.0% | 82.0% |
| Prior conflict | 0.0% | 0.0% | 0.0% |

[Shared evaluation CSV](../artifacts/training_data_intervention/validation/shared_compact_first/compact/report/comparison.csv) · [Team evaluation protocol](../artifacts/training_data_intervention/validation/shared_v1/harness/README.md)
