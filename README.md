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

## Generate and validate the instruction manifests

Manifest generation and static validation use Python 3.10+ and the standard
library only. They do not import the simulator, load a model, or need CUDA.
Run these commands from the repository root:

```bash
python3 -m evaluation build --version 1.1.0
python3 -m evaluation validate
```

The build command writes
`evaluation/manifests/instructions-v1.1.0.jsonl`, now the default manifest.
Use `--output PATH` to choose another destination. Both versions remain
supported; the original v1.0.0 file is preserved:

```bash
python3 -m evaluation build --version 1.0.0 --output /tmp/instructions-v1.0.0.jsonl
python3 -m evaluation validate --manifest /tmp/instructions-v1.0.0.jsonl
```

If the pinned LIBERO source has been downloaded, also check canonical goals
and extended goal/fallback object references against its BDDL definitions:

```bash
python3 -m evaluation validate --libero-root external/LIBERO
```

This is a source-level check, not a test of reachability, stable placement,
or robot execution. No simulator dependencies are required for it.

| Category | v1.1.0 records | Coverage |
| --- | --- | --- |
| Clean | 10 shared | Original Goal instructions. |
| Distractor | 30 dev + 30 test | Prefix, suffix, and verbose irrelevant text. |
| Negation | 16 dev + 16 test | Requested placement plus a forbidden placement. |
| Semantic | 10 dev + 10 test | Eight directed destination contrasts and two object contrasts. |
| Prior conflict | 2 dev + 2 test | Candidate cream-cheese-on-plate and wine-bottle-on-plate goals. |
| Total | 126 | Controls are shared across applicable contrasts. |

## Semantic and prior-conflict protocol

Each new instruction is paired with a clean source instruction. The two
episodes use the same `canonical_task`, initial-state archive, state index,
environment seed, and policy seed. A state index from another task archive
does not establish pairing. `task_index` still identifies the source task;
`requested_task_index`, when present, identifies a known requested goal.

Semantic contrasts change bowl destinations among plate, stove, and cabinet
top; wine-bottle destinations between rack and cabinet top; or the target
object between bowl and wine bottle on the cabinet top. Existing canonical
wording is used to isolate semantic selection. Action reversals, spatial
relation reversals, and sequence-order tests are outside this version.

Prior-conflict rows are explicitly marked **candidates**. Their goals are
absent from the canonical Goal catalog, and their familiar comparisons are
cream-cheese-in-bowl and wine-bottle-on-rack. Catalog absence does not prove
absence from all training data, association frequency, or a learned prior.
Robot feasibility and learned-prior evidence remain unverified. Validate
execution on development states and audit training provenance before making
stronger claims. Do not select final cases using test failures.

The new records include:

| Field | Meaning |
| --- | --- |
| `canonical_task`, `task_index` | Source environment and original state archive. |
| `goal_mode` | `canonical` for original scoring; `manifest` for an explicit alternate goal. |
| `goal_predicate` | Requested outcome, evaluated with LIBERO's predicate functions. |
| `fallback_predicate` | Familiar/source outcome, recorded as a diagnostic. |
| `forbidden_predicate` | Negation constraint; null for semantic/prior-conflict cases. |
| `control_id`, `contrast_id`, `subtype` | Matched source control and contrast grouping. |
| `state_ranges` | Half-open dev `[10,20)` and test `[20,50)` ranges. |
| `prior_evidence`, `qualification` | Scoped catalog evidence and unverified candidate status. |

Manifest goals do not modify upstream BDDL files or physics. The backend
keeps validating each environment's original goal against LIBERO, while
scoring explicitly marked alternate goals independently. The rollout ends
on the requested evaluation goal or the step budget, not source-goal success.

Success means requested-goal completion. Visiting a fallback and later
completing the requested goal still succeeds. Reports separately distinguish
fallback visits, terminal fallback without requested completion, and neither
outcome. Negation retains its stricter rule: any forbidden visit invalidates
success. All predicates must be false before policy execution, including
after settling.
