import hashlib
import importlib.metadata
import random
import sys
from pathlib import Path

from .catalog import GOALS, TASKS
from .manifest import bddl_goal, digest, file_hash


def array_hash(value):
    import numpy as np

    array = np.ascontiguousarray(value)
    return hashlib.sha256(
        str(array.dtype).encode() + str(array.shape).encode() + array.tobytes()
    ).hexdigest()


class LiberoSession:
    def __init__(self, env):
        self.env = env
        self.obs = None

    def observation(self):
        import numpy as np

        o = self.obs

        return {
            "agentview_image": o["agentview_image"].copy(),
            "robot_state": np.concatenate(
                (o["robot0_eef_pos"], o["robot0_eef_quat"], o["robot0_gripper_qpos"])
            ).copy(),
        }

    def step(self, action):
        self.obs, _reward, _done, _info = self.env.step(action)

        return self.observation()

    def predicates(self, record):
        goal = bool(self.env.env._eval_predicate(record["goal_predicate"]))
        source_goal = GOALS[TASKS.index(record["canonical_task"])]
        source_success = bool(self.env.env._eval_predicate(source_goal))
        if source_success != bool(self.env.check_success()):
            raise ValueError("Canonical predicate disagrees with LIBERO check_success")
        mode = record.get("goal_mode", "canonical")
        if mode not in ("canonical", "manifest"):
            raise ValueError(f"Unknown goal mode: {mode}")
        if mode == "canonical" and record["goal_predicate"] != source_goal:
            raise ValueError("Canonical evaluation goal differs from source task")
        forbidden = record.get("forbidden_predicate")
        fallback = record.get("fallback_predicate")
        return (
            goal,
            bool(self.env.env._eval_predicate(forbidden)) if forbidden else False,
            bool(self.env.env._eval_predicate(fallback)) if fallback else False,
        )

    def state_hash(self):
        return array_hash(self.env.get_sim_state())

    def close(self):
        self.env.close()


class LiberoBackend:
    def __init__(self, external="external"):
        import libero.libero as installed_libero
        import numpy as np
        import torch
        from libero.libero import get_libero_path
        from libero.libero.benchmark import get_benchmark

        self.np = np
        self.external = Path(external).resolve()
        if (
            Path(installed_libero.__file__).resolve().parent
            != self.external / "LIBERO/libero/libero"
        ):
            raise ValueError("Installed LIBERO must resolve to the pinned external/LIBERO checkout")
        sys.path.insert(0, str(self.external / "openvla"))
        self.suite = get_benchmark("libero_goal")(task_order_index=0)
        self.tasks = {self.suite.get_task(i).name: self.suite.get_task(i) for i in range(10)}
        if list(self.tasks) != TASKS:
            raise ValueError("Installed LIBERO has unexpected task order")
        self.bddl_files = {
            name: Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            for name, task in self.tasks.items()
        }
        self.init_files = {
            name: Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
            for name, task in self.tasks.items()
        }
        self.states = {}
        for name, task in self.tasks.items():
            if task.language != name.replace("_", " "):
                raise ValueError(f"Canonical clean language changed: {name}")
            if bddl_goal(self.bddl_files[name]) != GOALS[TASKS.index(name)]:
                raise ValueError(f"Canonical goal changed: {name}")

            self.states[name] = torch.load(self.init_files[name], map_location="cpu")

    def state_identity(self, task, index):
        return {
            "id": f"libero_goal/{task}/{index:03d}",
            "sha256": array_hash(self.states[task][index]),
        }

    def open(self, task, index, env_seed):
        from libero.libero.envs import OffScreenRenderEnv

        random.seed(env_seed)
        self.np.random.seed(env_seed)
        env = OffScreenRenderEnv(
            bddl_file_name=str(self.bddl_files[task]),
            camera_heights=256,
            camera_widths=256,
            ignore_done=True,
        )
        try:
            env.seed(env_seed)
            env.reset()
            session = LiberoSession(env)
            session.obs = env.set_init_state(self.np.asarray(self.states[task][index]).copy())
            if env.env.parsed_problem["goal_state"] != [GOALS[TASKS.index(task)]]:
                raise ValueError("Runtime BDDL goal differs from canonical task")
            return session
        except Exception:
            env.close()
            raise

    def preflight(self, records, count, config):
        tasks = sorted({r["canonical_task"] for r in records})
        indices = {
            task: sorted({
                index
                for row in records if row["canonical_task"] == task
                for index in row.get("state_indices", range(config.state_start, config.state_start + count))
            })
            for task in tasks
        }
        for task in tasks:
            if not indices[task] or min(indices[task]) < 0 or max(indices[task]) >= len(self.states[task]):
                raise ValueError(
                    f"{task} has {len(self.states[task])} initial states; requested {indices[task]}"
                )
        assets = {}
        for task in tasks:
            task_rows = [r for r in records if r["canonical_task"] == task]
            for index in indices[task]:
                session = self.open(task, index, config.env_seed)
                try:
                    for step in range(config.settle_steps + 1):
                        for row in task_rows:
                            if index not in row.get("state_indices", indices[task]):
                                continue
                            goal, forbidden, fallback = session.predicates(row)
                            if goal or forbidden or fallback:
                                raise ValueError(
                                    f"Initially satisfied goal/forbidden/fallback: {row['id']} state={index} settle={step}"
                                )
                        if step < config.settle_steps:
                            session.step([0, 0, 0, 0, 0, 0, -1])
                finally:
                    session.close()
            assets[task] = {
                "available_states": len(self.states[task]),
                "bddl_sha256": file_hash(self.bddl_files[task]),
                "init_file_sha256": file_hash(self.init_files[task]),
                "states": [self.state_identity(task, i) for i in indices[task]],
            }
        versions = {}
        for package in (
            "numpy",
            "torch",
            "mujoco",
            "robosuite",
            "transformers",
            "tensorflow",
            "timm",
        ):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        return {
            "backend": "LIBERO",
            "assets": assets,
            "packages": versions,
            "python": sys.version,
            "predicate_validation": "goals, forbidden and fallback predicates before/during settling",
            "asset_identity_sha256": digest(assets),
        }
