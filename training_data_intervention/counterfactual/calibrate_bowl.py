"""Recover candidate bowl grasp poses from published LIBERO demonstrations."""

import argparse
from pathlib import Path

from feedback_intervention.common import freeze
from training_data_intervention.counterfactual.collect import body_pose, gripper_pose, has_grasp, reset_to
from training_data_intervention.counterfactual.preflight import BOWL, PLATE


REPOSITORY = "yifengzhu-hf/LIBERO-datasets"
SOURCE = "libero_goal/put_the_bowl_on_the_plate_demo.hdf5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import h5py
    from huggingface_hub import HfApi, hf_hub_download

    revision = HfApi().dataset_info(REPOSITORY, revision="9777310").sha
    path = hf_hub_download(REPOSITORY, SOURCE, repo_type="dataset", revision=revision)
    from scripts.run_stage_a import LIBERO_CONFIG_DIR, write_libero_config

    if not (LIBERO_CONFIG_DIR / "config.yaml").is_file():
        write_libero_config()
    from libero.libero import get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    bddl = Path(get_libero_path("bddl_files")) / "libero_goal/put_the_bowl_on_the_plate.bddl"
    env = ControlEnv(bddl_file_name=str(bddl), has_renderer=False, has_offscreen_renderer=False,
                     use_camera_obs=False, hard_reset=False)
    references = []
    try:
        with h5py.File(path, "r") as source:
            for demo_name in sorted(source["data"], key=lambda name: int(name.rsplit("_", 1)[1]))[:20]:
                demo = source["data"][demo_name]
                env.seed(0)
                reset_to(env, demo["states"][0])
                candidates = []
                origin, _ = body_pose(env, BOWL)
                for index, action in enumerate(demo["actions"], 1):
                    env.step(action.tolist())
                    if has_grasp(env, BOWL):
                        obj_pos, obj_rot = body_pose(env, BOWL)
                        ee_pos, wrist = gripper_pose(env)
                        if obj_pos[2] - origin[2] < 0.04:
                            candidates.append({"offset": (obj_rot.T @ (ee_pos - obj_pos)).tolist(),
                                               "orientation": (obj_rot.T @ wrist).tolist(), "action": index})
                if candidates and env.env._eval_predicate(["on", BOWL, PLATE]):
                    references.append({"demo": demo_name, **candidates[min(3, len(candidates) - 1)]})
                    print(f"Verified bowl reference {demo_name}: {references[-1]['offset']}", flush=True)
                if len(references) == 8:
                    break
    finally:
        env.close()
    if not references:
        raise ValueError("Could not replay a successful human bowl demonstration with verified grasp contact.")
    freeze(args.output, {"repository": REPOSITORY, "revision": revision, "source": SOURCE, "references": references})


if __name__ == "__main__":
    main()
