"""ManiSkill 3 (GPU): 4 tabletop manipulation tasks."""

from __future__ import annotations

import dataclasses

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

NAME = "maniskill"


def protocol(task: str) -> dict[str, int]:
    """The paper's run length and eval/save intervals for a task."""
    return {"num_learning_iterations": 10000, "eval_interval": 1000, "save_interval": 0}


class ManiSkillEnv(BenchmarkEnv):
    """ManiSkill on the GPU. Episodes end only at the time limit (terminations are ignored), so every done is a
    time-out that bootstraps from ManiSkill's final observation."""

    def __init__(self, cfg: ManiSkillEnvConfig, device: torch.device):
        import gymnasium as gym
        import mani_skill.envs  # noqa: F401  (registers the tasks)
        from mani_skill.utils import gym_utils
        from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

        self.task = cfg.task
        self.num_envs = cfg.num_envs
        self.seed = cfg.seed
        base_env = gym.make(
            cfg.task,
            num_envs=cfg.num_envs,
            obs_mode="state",
            reward_mode=cfg.reward_mode,
            control_mode=cfg.control_mode,
            sim_backend="physx_cuda",
            render_backend=cfg.render_backend,
            reconfiguration_freq=cfg.reconfiguration_freq,
        )
        self.max_episode_length = int(gym_utils.find_max_episode_steps_value(base_env))
        self.envs = ManiSkillVectorEnv(base_env, cfg.num_envs, ignore_terminations=True, record_metrics=True)
        self.device = base_env.unwrapped.device  # the agent runs on the simulation's GPU
        self._seeded = False

        obs_dims = {"state": int(self.envs.single_observation_space.shape[-1])}
        self._init_interface(obs_dims, int(self.envs.single_action_space.shape[-1]), prefix=f"{NAME}/{self.task}/")
        # the eval env rebuilds its scenes at every reset, to sample the task's full object distribution
        self.eval_env = make_eval_env(self, cfg, device, seed=cfg.seed + EVAL_SEED_OFFSET, reconfiguration_freq=1)

    def reset_all(self, random_start_init: bool = True) -> dict[str, torch.Tensor]:
        obs, _ = self.envs.reset(seed=None if self._seeded else self.seed)
        self._seeded = True
        self.episode_stats.reset()
        return {"state": obs.float()}

    def step(self, actions: dict[str, torch.Tensor]) -> StepResult:
        obs, rewards, _, truncations, info = self.envs.step(clamp_action(actions))
        dones = truncations.bool()
        rewards = rewards.float()
        final_obs = info["final_observation"] if "final_observation" in info else obs
        success = info["success"].bool()
        if "final_info" in info:
            success = torch.where(dones, info["final_info"]["success"].bool(), success)

        to_log = self.episode_stats.update(rewards, dones, success)
        infos = self.step_infos(dones, {"state": final_obs.float()}, to_log, success=success)
        return {"state": obs.float()}, rewards, dones, infos


@dataclasses.dataclass(frozen=True)
class ManiSkillEnvConfig(BaseEnvConfig):
    task: str = tyro.MISSING
    reward_mode: str = "normalized_dense"
    control_mode: str | None = None
    """None: the task's default controller."""
    reconfiguration_freq: int | None = None
    """resets between scene rebuilds (None: build the scenes once)."""
    render_backend: str = "gpu"
    """"cpu" on hosts without GPU Vulkan."""
    num_eval_envs: int = 512
    """envs of the separate eval env (0: evaluate on the training envs)."""


AlgoField, ALGO_DEFAULT = algo_field()


@dataclasses.dataclass(frozen=True)
class Config(SerializableConfig):
    env: ManiSkillEnvConfig = dataclasses.field(default_factory=ManiSkillEnvConfig)
    algo: AlgoField = ALGO_DEFAULT
    logger: LoggerField = disabled


def prepare(cfg: Config) -> None:
    require_env_setup("scripts/source_maniskill_setup.sh", "MS_SKIP_ASSET_DOWNLOAD_PROMPT")


def make_env(cfg: Config, device: torch.device) -> ManiSkillEnv:
    return ManiSkillEnv(cfg.env, device)
