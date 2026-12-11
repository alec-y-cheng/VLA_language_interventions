# Canonical-only and noise-only LoRA

Both adapters start from `openvla/openvla-7b-finetuned-libero-goal`. Train with rank 32, alpha 16, dropout 0, all linear layers, AdamW at `5e-5`, BF16, and seed 7. Each run uses 4,200 optimizer updates with four microbatches of four examples.

Three microbatches per update draw from the official `libero_goal_no_noops` training split. One draws from successful scripted simulator demonstrations. Both arms use the same three canonical goals from the scripted pool and share the official Goal action normalization. The collection and mix scripts under [counterfactual/](counterfactual/) are used to reproduce that common source dataset.

- **Canonical-only** uses the original task command for every example.
- **Noise-only** samples 50% clean commands, 25% neutral prefixes, and 25% neutral suffixes per trajectory. It draws from 48 neutral notes of 1, 2, 4, or 7 sentences. The images and supervised action tokens stay the same.

Stage the official data with [stage_data.py](stage_data.py), verify the scripted mix with [mix.py](counterfactual/mix.py), and build and check neutral notes with the [noise preparation and verification modules](variable_context/noise_only/). Train either arm with [canonical_only/train.py](canonical_only/train.py).

```bash
python -m training_data_intervention.canonical_only.train --help
```

[Canonical-only run inputs](../artifacts/training_data_intervention/canonical_only/matched_v1/inputs.json) · [Noise-only run inputs](../artifacts/training_data_intervention/variable_context/noise_only/matched_v1/inputs.json) · [Results](../docs/experiment_results.md)
