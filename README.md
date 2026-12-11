# Robust Language Interventions for VLA Models

CS 7650 group project comparing language interventions for vision-language-action models.

## Repository branches

| Branch | Use |
| --- | --- |
| `main` | Shared project setup and bootstrap script for downloading external repositories. |
| `alec-feedback-intervention` | OpenVLA baseline, Gemma feedback experiments, and training-data LoRA interventions on LIBERO-Goal and LIBERO-Para. |
| `evaluation-branch-extension` | The evaluation framework for running our extended tests. |
| `test_time_intervention` | Inference-time instruction rewriting and prompt optimization with GEPA and PromptBreeder, evaluated using a frozen OpenVLA-OFT policy. |

## Shared components

| Component | Use |
| --- | --- |
| [OpenVLA](https://github.com/openvla/openvla) | Base VLA model and LIBERO-Goal checkpoint. |
| [LIBERO-Goal](https://github.com/Lifelong-Robot-Learning/LIBERO) | Original demonstrations for fine-tuning and clean evaluation. |
| [LIBERO-Para](https://github.com/cau-hai-lab/LIBERO-Para) | Held-out paraphrase-robustness evaluation. |

## Setup

Run `./scripts/bootstrap.sh` to download the shared source repositories into `external/`.

Model weights and LIBERO-Goal demonstrations should be downloaded or cached on the machine used for training or evaluation.
