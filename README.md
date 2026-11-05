# Robust Language Interventions for VLA Models

CS 7650 group project comparing language interventions for vision-language-action models.

## Shared components

| Component | Use |
| --- | --- |
| [OpenVLA](https://github.com/openvla/openvla) | Base VLA model and LIBERO-Goal checkpoint. |
| [LIBERO-Goal](https://github.com/Lifelong-Robot-Learning/LIBERO) | Original demonstrations for fine-tuning and clean evaluation. |
| [LIBERO-Para](https://github.com/cau-hai-lab/LIBERO-Para) | Held-out paraphrase-robustness evaluation. |

## Setup

Run `./scripts/bootstrap.sh` to download the shared source repositories into `external/`.

Model weights and LIBERO-Goal demonstrations should be downloaded or cached on the machine used for training or evaluation.
