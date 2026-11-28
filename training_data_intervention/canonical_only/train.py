"""Train matched OpenVLA LoRA adapters and verify reload in LIBERO."""

import argparse
import math
import random
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from feedback_intervention.common import ROOT, SEED, digest, freeze, read_json
from training_data_intervention.counterfactual import mix


DATASET = "libero_goal_no_noops"
CONFIG = ROOT / "configs/stage_b_full_warmup.json"


def verify_rollout(model, processor):
    import numpy as np
    import torch

    from feedback_intervention.simulator import image_hash, reset, runtime

    cfg, suite, libero, robot = runtime()
    cfg.unnorm_key = DATASET if DATASET in model.norm_stats else cfg.task_suite_name
    env, instruction, obs = reset(cfg, suite, libero, robot, task_id=6, state_id=10, seed=SEED)
    resize = robot.get_image_resize_size(cfg)
    try:
        initial_image_sha256 = image_hash(libero.get_libero_image(obs, resize))
        with torch.inference_mode():
            for step in range(1, cfg.max_steps + 1):
                observation = {"full_image": libero.get_libero_image(obs, resize)}
                action = robot.get_action(cfg, model, observation, instruction, processor)
                if not np.isfinite(action).all():
                    raise ValueError("Reloaded adapter produced a non-finite action.")
                action = robot.invert_gripper_action(robot.normalize_gripper_action(action, binarize=True))
                obs, _, done, _ = env.step(action.tolist())
                if done:
                    break
        return {"task_id": 6, "state_id": 10, "instruction": instruction,
                "initial_image_sha256": initial_image_sha256, "success": bool(done), "steps": step}
    finally:
        env.close()


def save_latest(output, model, processor, step):
    """Publish each complete adapter and retain one checkpoint per run."""
    checkpoint = output / f"adapter_step_{step:06d}"
    checkpoint.mkdir()
    model.save_pretrained(checkpoint)
    processor.save_pretrained(checkpoint)
    freeze(checkpoint / "optimizer_step.json", {"step": step})
    link = output / "adapter"
    previous = link.resolve() if link.is_symlink() else None
    with tempfile.TemporaryDirectory(dir=output) as directory:
        candidate = Path(directory) / "adapter"
        candidate.symlink_to(checkpoint.resolve(), target_is_directory=True)
        candidate.replace(link)
    if previous and previous.parent == output.resolve() and previous.name.startswith("adapter_step_"):
        shutil.rmtree(previous)
    print(f"Saved adapter after optimizer step {step}", flush=True)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accumulation", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--scripted-root", type=Path)
    parser.add_argument("--mix-check", type=Path)
    parser.add_argument("--noise-bank", type=Path)
    parser.add_argument("--noise-check", type=Path)
    parser.add_argument("--paraphrase-bank", type=Path)
    parser.add_argument("--paraphrase-check", type=Path)
    parser.add_argument("--arm", choices=("canonical_only", "counterfactual", "noise_only", "paraphrase"),
                        default="canonical_only")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.grad_accumulation) < 1 or args.save_every < 0:
        parser.error("Training steps and batch settings must be positive and --save-every nonnegative.")
    if args.scripted_root and (not args.mix_check or args.grad_accumulation != 4):
        parser.error("Matched training needs the mix check and four microbatches per optimizer update.")
    if not args.scripted_root and args.arm != "canonical_only":
        parser.error("Matched intervention training requires --scripted-root.")
    if args.arm == "noise_only" and (not args.noise_bank or not args.noise_check):
        parser.error("Noise training needs the bank and its prompt check.")
    if args.arm != "noise_only" and (args.noise_bank or args.noise_check):
        parser.error("Noise inputs require --arm noise_only.")
    if args.arm == "paraphrase" and (not args.paraphrase_bank or not args.paraphrase_check):
        parser.error("Paraphrase training needs the reviewed bank and its verification.")
    if args.arm != "paraphrase" and (args.paraphrase_bank or args.paraphrase_check):
        parser.error("Paraphrase inputs require --arm paraphrase.")

    from scripts.run_stage_a import load_openvla

    import numpy as np
    import tensorflow as tf
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from prismatic.models.backbones.llm.prompting import PurePromptBuilder
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction
    from prismatic.vla.action_tokenizer import ActionTokenizer
    from prismatic.vla.datasets import RLDSBatchTransform, RLDSDataset

    tf.config.set_visible_devices([], "GPU")
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    torch.manual_seed(SEED)
    cfg = SimpleNamespace(**read_json(CONFIG))
    data = read_json(args.data_root / "dataset.json")
    if data["dataset"] != DATASET:
        raise ValueError("Wrong dataset for the canonical-only run.")
    if (args.output / "adapter").exists():
        raise FileExistsError("Choose a fresh output path for a new training run.")

    lora = LoraConfig(r=32, lora_alpha=16, target_modules="all-linear", init_lora_weights="gaussian")
    learning_rate = 5e-5
    scripted = args.scripted_root is not None
    mix_signature = None
    annotations = None
    prompt_builder = PurePromptBuilder
    extra_inputs = {}
    if scripted:
        checks = read_json(args.mix_check)
        statistics = mix.goal_statistics(args.data_root)
        mix_signature = {"script_sha256": digest(mix.__file__), "normalization_sha256": digest(statistics),
                         "scripted_summary_sha256": digest(args.scripted_root / "summary.json")}
        if any(checks[key] != value for key, value in mix_signature.items()):
            raise ValueError("The data or data mixer changed since the paired preflight.")
    if args.arm == "noise_only":
        from training_data_intervention.variable_context.noise_only import augmentation

        noise_inputs = augmentation.signature(args.noise_bank, statistics)
        checks = read_json(args.noise_check)
        if any(checks[key] != value for key, value in noise_inputs.items()):
            raise ValueError("Noise annotations changed since the prompt and action verification.")
        annotations = augmentation.NoiseBank(args.noise_bank, cfg.pretrained_checkpoint, cfg.checkpoint_revision)
        prompt_builder = augmentation.prompt_builder()
        extra_inputs["noise_inputs"] = noise_inputs
    if args.arm == "paraphrase":
        from training_data_intervention.paraphrase import augmentation

        paraphrase_inputs = augmentation.signature(args.paraphrase_bank, statistics)
        checks = read_json(args.paraphrase_check)
        if any(checks[key] != value for key, value in paraphrase_inputs.items()):
            raise ValueError("The paraphrase bank or annotations changed since verification.")
        annotations = augmentation.ParaphraseBank(args.paraphrase_bank)
        extra_inputs["paraphrase_inputs"] = paraphrase_inputs
    freeze(args.output / "inputs.json", {
        "arm": args.arm, "checkpoint": cfg.pretrained_checkpoint, "checkpoint_revision": cfg.checkpoint_revision,
        "dataset": data, "config_sha256": digest(CONFIG), "runner_sha256": digest(__file__),
        "seed": SEED, "steps": args.steps, "batch_size": args.batch_size,
        "grad_accumulation": args.grad_accumulation, "save_every": args.save_every, "shuffle_buffer_size": 256,
        "learning_rate": learning_rate, "lora_rank": lora.r, "lora_alpha": lora.lora_alpha,
        "lora_targets": lora.target_modules, "image_augmentation": not scripted,
        "scripted_examples_per_update": args.batch_size if scripted else 0, "scripted_inputs": mix_signature,
        **extra_inputs,
    })
    if scripted:
        scripted_pool = mix.read_pool(args.scripted_root, statistics)
        draws = mix.sample_draws(SEED, sorted(scripted_pool))
        print(f"Loaded all four scripted goals from {len(scripted_pool)} shared starts", flush=True)
    base, processor = load_openvla(cfg)
    tokenizer = processor.tokenizer
    data_transform = RLDSBatchTransform(
        ActionTokenizer(tokenizer), tokenizer, processor.image_processor.apply_transform, prompt_builder,
    )
    resize_size = tuple(base.config.image_sizes)
    dataset_args = (args.data_root, DATASET, data_transform)
    dataset_options = {"resize_resolution": resize_size, "shuffle_buffer_size": 256, "image_aug": not scripted}
    if annotations:
        from training_data_intervention.variable_context.noise_only.augmentation import build_dataset

        dataset = build_dataset(annotations, statistics, *dataset_args, **dataset_options)
    else:
        dataset = RLDSDataset(*dataset_args, **dataset_options)
    collator = PaddedCollatorForActionPrediction(tokenizer.model_max_length, tokenizer.pad_token_id, padding_side="right")
    batches = iter(torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, collate_fn=collator))
    model = get_peft_model(base, lora)
    model.peft_config["default"].revision = cfg.checkpoint_revision
    model.print_trainable_parameters()
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate)
    losses = []
    scripted_counts = Counter()
    scripted_arm = "canonical_only" if annotations else args.arm
    official_draws = 0
    training_started = time.monotonic()
    model.train()
    for step in range(1, args.steps + 1):
        total_loss = 0.0
        for micro in range(args.grad_accumulation):
            if scripted and micro == 3:
                samples = []
                for _ in range(args.batch_size):
                    draw = next(draws)
                    sample, label = mix.scripted_sample(scripted_pool, draw, scripted_arm, resize_size)
                    if annotations:
                        annotations.add_to_scripted(sample, draw[0], label)
                    samples.append(data_transform(sample))
                    scripted_counts[label] += 1
                data_batch = collator(samples)
            else:
                data_batch = next(batches)
                official_draws += args.batch_size
            batch = {key: data_batch[key].to("cuda:0") for key in ("input_ids", "attention_mask", "pixel_values", "labels")}
            batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError(f"Non-finite training loss at optimizer step {step}, microbatch {micro}.")
            (loss / args.grad_accumulation).backward()
            total_loss += value
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(total_loss / args.grad_accumulation)
        if step <= 5 or step % 25 == 0 or step == args.steps:
            elapsed = time.monotonic() - training_started
            print(f"Optimizer step {step}/{args.steps}: loss={losses[-1]:.6f}; elapsed={elapsed:.1f}s", flush=True)
        if args.save_every and step % args.save_every == 0 and step != args.steps:
            save_latest(args.output, model, processor, step)

    adapter = save_latest(args.output, model, processor, args.steps)
    del optimizer, batches, dataset, params, loss, batch
    base = model.unload()
    del model
    reloaded = PeftModel.from_pretrained(base, adapter).eval()
    print(f"Reloaded adapter from {adapter}", flush=True)
    result = {"arm": args.arm, "steps": args.steps, "losses": losses,
              "official_training_draws": official_draws, "scripted_training_draws": dict(scripted_counts),
              "rollout": verify_rollout(reloaded, processor)}
    freeze(args.output / "summary.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
