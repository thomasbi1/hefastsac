# Adapted from FastTD3 (https://github.com/younggyoseo/FastTD3), fast_td3/environments/isaaclab_env.py.
# Modified for HE-FastSAC.
"""IsaacLab (GPU): 12 manipulation and locomotion tasks. The eval rounds run on the training envs."""

from __future__ import annotations

import dataclasses
from typing import Any

import torch
import tyro

from holosoma.config_values.logger import disabled

from hefastsac.benchmarks.common import (
    BaseEnvConfig,
    BenchmarkEnv,
    LoggerField,
    SerializableConfig,
    StepResult,
    algo_field,
    clamp_action,
    require_env_setup,
)

NAME = "isaaclab"

# the env's action range is [-bound, bound]; 1 for the tasks not listed (FastTD3's values)
ACTION_BOUNDS = {"Isaac-Lift-Cube-Franka-v0": 3.0, "Isaac-Open-Drawer-Franka-v0": 3.0}


def protocol(task: str) -> dict[str, int]:
    """The paper's run length and eval/save intervals for a task."""
    if "-Rough-" in task:
        # the terrain curriculum biases evaluation on the training envs, so the checkpoints are evaluated
        # afterwards on uniform terrain (eval_checkpoints --play-eval)
        return {"num_learning_iterations": 20000, "eval_interval": 0, "save_interval": 1000}
    return {"num_learning_iterations": 20000, "eval_interval": 1000, "save_interval": 0}


def _use_play_settings(env_cfg: Any) -> None:
    """IsaacLab's -Play settings: robots spawn uniformly over all terrain levels, no curriculum, no observation
    noise and no pushes."""
    terrain = getattr(env_cfg.scene, "terrain", None)
    if terrain is not None:
        terrain.max_init_terrain_level = None
        if terrain.terrain_generator is not None:
            terrain.terrain_generator.curriculum = False
    if getattr(getattr(env_cfg, "curriculum", None), "terrain_levels", None) is not None:
        env_cfg.curriculum.terrain_levels = None
    if hasattr(env_cfg, "observations"):
        env_cfg.observations.policy.enable_corruption = False
    for event in ("base_external_force_torque", "push_robot"):
        if hasattr(getattr(env_cfg, "events", None), event):
            setattr(env_cfg.events, event, None)


class IsaacLabEnv(BenchmarkEnv):
    """IsaacLab on the GPU. IsaacLab resets finished envs inside step(), so the final observations are the
    observations after the reset."""

    def __init__(self, cfg: IsaacLabEnvConfig, device: torch.device):
        import gymnasium as gym
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        self.task = cfg.task
        self.num_envs = cfg.num_envs
        self.device = device
        env_cfg = parse_env_cfg(cfg.task, device=str(device), num_envs=cfg.num_envs)
        env_cfg.seed = cfg.seed
        if cfg.play_eval:
            _use_play_settings(env_cfg)
        self.envs = gym.make(cfg.task, cfg=env_cfg, render_mode=None)
        self.max_episode_length = self.envs.unwrapped.max_episode_length

        obs_space = self.envs.unwrapped.single_observation_space
        # not `"critic" in obs_space`: Space.__contains__ checks whether a sample is in the space
        self.asymmetric_obs = "critic" in obs_space.keys()
        # IsaacLab's "critic" group contains the policy observations
        obs_dims = {"state": obs_space["policy"].shape[0]}
        if self.asymmetric_obs:
            obs_dims["privileged_state"] = obs_space["critic"].shape[0]
        self._init_interface(obs_dims, self.envs.unwrapped.single_action_space.shape[0], prefix=f"{NAME}/{self.task}/")
        self._action_bound = ACTION_BOUNDS.get(cfg.task, 1.0)

    def _obs_as_dict(self, isaaclab_obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        obs = {"state": isaaclab_obs["policy"].float().contiguous()}
        if self.asymmetric_obs:
            obs["privileged_state"] = isaaclab_obs["critic"].float().contiguous()
        return obs

    def reset_all(self, random_start_init: bool = True) -> dict[str, torch.Tensor]:
        obs, _ = self.envs.reset()
        if random_start_init:
            # random episode clocks, so that the episodes do not all end together (as in RSL-RL)
            buf = self.envs.unwrapped.episode_length_buf
            self.envs.unwrapped.episode_length_buf = torch.randint_like(buf, high=int(self.max_episode_length))
        self.episode_stats.reset()
        return self._obs_as_dict(obs)

    def step(self, actions: dict[str, torch.Tensor]) -> StepResult:
        obs, rewards, terminations, truncations, extras = self.envs.step(clamp_action(actions) * self._action_bound)
        obs = self._obs_as_dict(obs)
        rewards = rewards.float()
        dones = terminations | truncations

        to_log = self.episode_stats.update(rewards, dones)
        # the env's scalar metrics: reward terms, curriculum levels, command errors
        for key, value in [*extras.items(), *extras.get("log", {}).items()]:
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                to_log[f"{self.episode_stats.prefix}env/{key}"] = value.detach().reshape(()).float()
            elif isinstance(value, (int, float)):
                to_log[f"{self.episode_stats.prefix}env/{key}"] = torch.tensor(float(value), device=self.device)
        return obs, rewards, dones, self.step_infos(truncations, obs, to_log)


@dataclasses.dataclass(frozen=True)
class IsaacLabEnvConfig(BaseEnvConfig):
    task: str = tyro.MISSING
    play_eval: bool = False
    """IsaacLab's -Play settings (eval_checkpoints --play-eval): uniform terrain, no curriculum, noise or pushes."""


AlgoField, ALGO_DEFAULT = algo_field()


@dataclasses.dataclass(frozen=True)
class Config(SerializableConfig):
    env: IsaacLabEnvConfig = dataclasses.field(default_factory=IsaacLabEnvConfig)
    algo: AlgoField = ALGO_DEFAULT
    logger: LoggerField = disabled


def prepare(cfg: Config) -> None:
    require_env_setup("scripts/source_isaacsim_setup.sh", "OMNI_KIT_ACCEPT_EULA")
    # the simulation app must run before isaaclab_tasks is imported (in make_env)
    from isaaclab.app import AppLauncher

    AppLauncher(headless=True, device=f"cuda:{cfg.env.device_rank}", enable_cameras=False)


def make_env(cfg: Config, device: torch.device) -> IsaacLabEnv:
    return IsaacLabEnv(cfg.env, device)
