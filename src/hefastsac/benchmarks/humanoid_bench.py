# Adapted from FastTD3 (https://github.com/younggyoseo/FastTD3), fast_td3/environments/humanoid_bench_env.py.
# Modified for HE-FastSAC.
"""HumanoidBench (MuJoCo, CPU): 11 tasks of the H1 humanoid with hands."""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
import tyro

from holosoma.config_values.logger import disabled

from hefastsac.benchmarks.common import (
    EVAL_SEED_OFFSET,
    BaseEnvConfig,
    BenchmarkEnv,
    LoggerField,
    SerializableConfig,
    StepResult,
    algo_field,
    clamp_action,
    make_eval_env,
    require_env_setup,
)

NAME = "humanoid_bench"

# the paper's training budget in iterations of the 128 envs; 100000 for the tasks not listed
ITERATIONS = {
    "h1hand-push-v0": 500_000,
    "h1hand-balance_hard-v0": 250_000,
    "h1hand-basketball-v0": 250_000,
    "h1hand-window-v0": 250_000,
    "h1hand-hurdle-v0": 155_000,
    "h1hand-sit_hard-v0": 150_000,
    "h1hand-stair-v0": 150_000,
    "h1hand-bookshelf_simple-v0": 100_000,
    "h1hand-room-v0": 100_000,
    "h1hand-run-v0": 100_000,
    "h1hand-walk-v0": 100_000,
}


def protocol(task: str) -> dict[str, int]:
    """The paper's run length and eval/save intervals for a task."""
    return {"num_learning_iterations": ITERATIONS.get(task, 100_000), "eval_interval": 5000, "save_interval": 0}


class HumanoidBenchEnv(BenchmarkEnv):
    """HumanoidBench in a gymnasium AsyncVectorEnv (one process per env) with same-step autoreset."""

    def __init__(self, cfg: HumanoidBenchEnvConfig, device: torch.device):
        import gymnasium as gym
        import humanoid_bench  # noqa: F401  (registers the tasks)
        from gymnasium.vector import AsyncVectorEnv

        self.task = cfg.task
        self.num_envs = cfg.num_envs
        self.device = device
        # HumanoidBench registers every task with its time limit, which gym.make applies
        self.max_episode_length = gym.spec(cfg.task).max_episode_steps
        # plain locals, so that the worker closures do not pickle self
        task, seed = cfg.task, cfg.seed

        def make_env_fn(rank: int):
            def _init():
                import humanoid_bench  # noqa: F401, F811  (registers the tasks in the worker)

                env = gym.make(task)
                env.reset(seed=seed + rank)
                return env

            return _init

        self.envs = AsyncVectorEnv([make_env_fn(i) for i in range(cfg.num_envs)], autoreset_mode="SameStep")
        obs_dims = {"state": int(self.envs.single_observation_space.shape[-1])}
        self._init_interface(obs_dims, int(self.envs.single_action_space.shape[-1]), prefix=f"{NAME}/{self.task}/")
        self.eval_env = make_eval_env(self, cfg, device, seed=cfg.seed + EVAL_SEED_OFFSET)

    def _to_torch(self, array: np.ndarray, dtype: type = np.float32) -> torch.Tensor:
        return torch.as_tensor(np.asarray(array, dtype=dtype), device=self.device)

    def reset_all(self, random_start_init: bool = True) -> dict[str, torch.Tensor]:
        obs, _ = self.envs.reset()
        self.episode_stats.reset()
        return {"state": self._to_torch(obs)}

    def step(self, actions: dict[str, torch.Tensor]) -> StepResult:
        self.step_async(actions)
        return self.step_wait()

    # the CPU simulation of the next step can run during the updates (async_env_step)
    def step_async(self, actions: dict[str, torch.Tensor]) -> None:
        self.envs.step_async(clamp_action(actions).cpu().numpy())

    def step_wait(self) -> StepResult:
        obs, rewards, terminations, truncations, infos = self.envs.step_wait()
        # same-step autoreset: obs holds the reset observation of the finished envs, infos["final_obs"] the last one
        final_obs = np.array(obs, dtype=np.float32)
        if "final_obs" in infos and infos["_final_obs"].any():
            done_envs = np.nonzero(infos["_final_obs"])[0]
            final_obs[done_envs] = np.stack(infos["final_obs"][done_envs])

        rewards = self._to_torch(rewards)
        dones = self._to_torch(np.logical_or(terminations, truncations), bool)
        to_log = self.episode_stats.update(rewards, dones)
        infos = self.step_infos(self._to_torch(truncations, bool), {"state": self._to_torch(final_obs)}, to_log)
        return {"state": self._to_torch(obs)}, rewards, dones, infos


@dataclasses.dataclass(frozen=True)
class HumanoidBenchEnvConfig(BaseEnvConfig):
    num_envs: int = 128
    task: str = tyro.MISSING
    num_eval_envs: int = 32
    """envs of the separate eval env (0: evaluate on the training envs)."""


# 2 updates per step with the 128 envs of the CPU simulator, which steps during the updates
AlgoField, ALGO_DEFAULT = algo_field(num_updates=2, async_env_step=True, logging_interval=1000)


@dataclasses.dataclass(frozen=True)
class Config(SerializableConfig):
    env: HumanoidBenchEnvConfig = dataclasses.field(default_factory=HumanoidBenchEnvConfig)
    algo: AlgoField = ALGO_DEFAULT
    logger: LoggerField = disabled


def prepare(cfg: Config) -> None:
    require_env_setup("scripts/source_humanoid_bench_setup.sh", "MUJOCO_GL")


def make_env(cfg: Config, device: torch.device) -> HumanoidBenchEnv:
    return HumanoidBenchEnv(cfg.env, device)
