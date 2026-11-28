import json
from pathlib import Path

from .manifest import digest, file_hash


class OpenVLAPolicy:
    def __init__(self, options, freeze):
        if freeze["rewrite_settings"] or freeze["feedback_memory"]:
            raise ValueError(
                "Default OpenVLA adapter is identity-only; supply an intervention policy factory"
            )
        import tensorflow as tf
        import torch

        tf.config.set_visible_devices([], "GPU")
        from experiments.robot.robot_utils import set_seed_everywhere
        from huggingface_hub import snapshot_download
        from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
        from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
        from prismatic.extern.hf.processing_prismatic import (
            PrismaticImageProcessor,
            PrismaticProcessor,
        )
        from transformers import (
            AutoConfig,
            AutoImageProcessor,
            AutoModelForVision2Seq,
            AutoProcessor,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("OpenVLA rollout requires a Linux CUDA GPU")
        set_seed_everywhere(options["seed"])
        AutoConfig.register("openvla", OpenVLAConfig)
        AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
        AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
        AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
        checkpoint = options["checkpoint"]
        if Path(checkpoint).is_dir():
            location = Path(checkpoint).resolve()
            checkpoint_hashes = {
                str(p.relative_to(location)): file_hash(p)
                for p in sorted(location.rglob("*"))
                if p.is_file() and ".git" not in p.parts
            }
            resolved = {"local_tree_sha256": digest(checkpoint_hashes), "files": checkpoint_hashes}
        else:
            location = Path(snapshot_download(checkpoint, revision=options["revision"]))
            resolved = {"huggingface_commit": location.name}
            if location.name != options["revision"]:
                raise ValueError(
                    "Checkpoint revision must be a full immutable Hugging Face commit SHA"
                )


        self.model = (
            AutoModelForVision2Seq.from_pretrained(
                str(location),
                attn_implementation=options["attention"],
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=False,
            )
            .to("cuda:0")
            .eval()
        )
        stats = location / "dataset_statistics.json"
        if stats.exists():
            self.model.norm_stats = json.loads(stats.read_text())
        self.unnorm_key = "libero_goal"
        if (
            self.unnorm_key not in self.model.norm_stats
            and "libero_goal_no_noops" in self.model.norm_stats
        ):
            self.unnorm_key = "libero_goal_no_noops"
        if self.unnorm_key not in self.model.norm_stats:
            raise ValueError("Checkpoint has no LIBERO-Goal action normalization statistics")
        self.processor = AutoProcessor.from_pretrained(str(location), trust_remote_code=False)
        self.options = options
        self.instruction = None
        self.prompt = None
        self.metadata = {
            "checkpoint": checkpoint,
            "revision": options["revision"],
            "resolved": resolved,
            "unnorm_key": self.unnorm_key,
            "gpu": torch.cuda.get_device_name(0),
            "torch_cuda": torch.version.cuda,
            "normalization_sha256": digest(self.model.norm_stats),
            "preprocessing": "upstream get_libero_image(224), get_vla_action(center_crop=0.9)",
            "quantization": "none",
            "trust_remote_code": False,
            "model_code": "pinned local external/openvla/prismatic",
        }

    def reset(self, instruction, *, seed):
        from experiments.robot.robot_utils import set_seed_everywhere

        set_seed_everywhere(seed)
        self.instruction = instruction
        self.prompt = None

        return instruction.lower()

    def predict_action(self, observation):
        import torch
        from experiments.robot.libero.libero_utils import get_libero_image
        from experiments.robot.openvla_utils import get_vla_action
        from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action

        image = get_libero_image(observation, 224)
        processor = self.processor
        if self.prompt is not None:
            expected = f"In: What action should the robot take to {self.instruction.lower()}?\nOut:"

            def processor(text, image):
                if text != expected:
                    raise ValueError("OpenVLA prompt differs from the frozen prompt layout")
                return self.processor(self.prompt, image)

        with torch.inference_mode():
            action = get_vla_action(
                self.model,
                processor,
                self.options["checkpoint"],
                {"full_image": image},
                self.instruction,
                self.unnorm_key,
                center_crop=self.options["center_crop"],
            )
        action = normalize_gripper_action(action.copy(), binarize=True)
        return invert_gripper_action(action)


def make_policy(options, freeze):
    return OpenVLAPolicy(options, freeze)
