# Adapted from MuJoCo Playground (https://github.com/google-deepmind/mujoco_playground), _src/wrapper.py and
# _src/wrapper_torch.py, and FastTD3 (https://github.com/younggyoseo/FastTD3),
# fast_td3/environments/mujoco_playground_env.py. Modified for HE-FastSAC.
"""MuJoCo Playground (MJX, GPU): the 25 dm_control suite tasks and the 4 humanoid joystick tasks."""

from __future__ import annotations

import dataclasses

import torch
import torch.utils.dlpack as tpack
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
    make_eval_env,
    require_env_setup,
)

NAME = "playground"

# the humanoid joystick tasks train without pushes, as in FastTD3
HUMANOID_JOYSTICK_TASKS = (
    "G1JoystickFlatTerrain",
    "G1JoystickRoughTerrain",
    "T1JoystickFlatTerrain",
    "T1JoystickRoughTerrain",
)


def protocol(task: str) -> dict[str, int]:
    """The paper's run length and eval/save intervals for a task."""
    return {"num_learning_iterations": 20000, "eval_interval": 1000, "save_interval": 0}


def _jax_to_torch(tensor):
    return tpack.from_dlpack(tensor)


def _torch_to_jax(tensor):
    from jax.dlpack import from_dlpack

    return from_dlpack(tensor)


def _flat_size(size) -> int:
    return size[0] if isinstance(size, tuple) else size


# built on first use, as the base class lives in mujoco_playground (which imports jax)
def _auto_reset_preserving_final_obs_cls():
    import jax
    import jax.numpy as jp
    from mujoco_playground._src.wrapper import BraxAutoResetWrapper

    class AutoResetPreservingFinalObs(BraxAutoResetWrapper):
        """BraxAutoResetWrapper (without full_reset) that keeps the terminal observation in info["final_obs"]."""

        def step(self, state, action):
            reset_rng = jax.vmap(jax.random.split)(state.info[f"{self._info_key}_rng"])[..., 0]
            reset_data = state.info[f"{self._info_key}_first_data"]
            reset_obs = state.info[f"{self._info_key}_first_obs"]

            if "steps" in state.info:
                steps = state.info["steps"]
                steps = jp.where(state.done, jp.zeros_like(steps), steps)
                state.info.update(steps=steps)

            state = state.replace(done=jp.zeros_like(state.done))
            state = self.env.step(state, action)
            # a diverged simulation (done on NaN qpos/qvel) emits NaN reward and observation; zero them
            scrub = lambda x: jp.nan_to_num(x, posinf=0.0, neginf=0.0)  # noqa: E731
            state = state.replace(reward=scrub(state.reward))
            final_obs = jax.tree.map(scrub, state.obs)

            def where_done(x, y):
                done = state.done
                if done.shape and done.shape[0] != x.shape[0]:
                    return y
                if done.shape:
                    done = jp.reshape(done, [x.shape[0]] + [1] * (len(x.shape) - 1))
                return jp.where(done, x, y)

            data = jax.tree.map(where_done, reset_data, state.data)
            obs = jax.tree.map(where_done, reset_obs, state.obs)

            info = state.info
            info["final_obs"] = final_obs
            info[f"{self._info_key}_done_count"] += state.done.astype(int)
            info[f"{self._info_key}_rng"] = reset_rng
            return state.replace(data=data, obs=obs, info=info)

        def reset(self, rng):
            state = super().reset(rng)
            state.info["final_obs"] = state.obs
            return state

    return AutoResetPreservingFinalObs


class PlaygroundEnv(BenchmarkEnv):
    """MuJoCo Playground on the GPU, with JAX <-> torch through dlpack."""

    def __init__(self, cfg: PlaygroundEnvConfig, device: torch.device):
        import jax
        from brax.envs.wrappers import training as brax_training
        from mujoco_playground import registry

        task_cfg = registry.get_default_config(cfg.task)
        if cfg.task in HUMANOID_JOYSTICK_TASKS:
            task_cfg.push_config.enable = False
            task_cfg.push_config.magnitude_range = [0.0, 0.0]
        raw_env = registry.load(cfg.task, config=task_cfg)

        self.task = cfg.task
        self.num_envs = cfg.num_envs
        self.device = device
        self.max_episode_length = task_cfg.episode_length // max(task_cfg.action_repeat, 1)

        key = jax.device_put(jax.random.PRNGKey(cfg.seed), jax.devices("gpu")[cfg.device_rank])
        self.key_reset = jax.random.split(key, self.num_envs)
        env = brax_training.VmapWrapper(raw_env)
        env = brax_training.EpisodeWrapper(
            env, episode_length=task_cfg.episode_length, action_repeat=task_cfg.action_repeat
        )
        env = _auto_reset_preserving_final_obs_cls()(env)
        self.jit_reset = jax.jit(env.reset)
        self.jit_step = jax.jit(env.step)
        self.state = None

        obs_size = raw_env.unwrapped.observation_size
        self.asymmetric_obs = isinstance(obs_size, dict)
        if self.asymmetric_obs:
            obs_dims = {k: _flat_size(obs_size[k]) for k in ("state", "privileged_state")}
        else:
            obs_dims = {"state": _flat_size(obs_size)}
        num_actions = raw_env.unwrapped.action_size
        self._init_interface(obs_dims, num_actions, prefix=f"{NAME}/{self.task}/")
        # the actions go through one fixed buffer, as a new input address makes the simulator re-record its step
        self._action_staging = torch.zeros(self.num_envs, num_actions, device=device)
        # the per-step means of state.metrics, as one fused reduction; built at the first step
        self._metric_tags: list[str] | None = None
        self._jit_metric_means = None
        # unlike the other suites, without a seed offset (the paper's protocol)
        self.eval_env = make_eval_env(self, cfg, device)

    def _obs_as_dict(self, jax_obs) -> dict[str, torch.Tensor]:
        if self.asymmetric_obs:
            return {k: _jax_to_torch(jax_obs[k]).float().contiguous() for k in ("state", "privileged_state")}
        return {"state": _jax_to_torch(jax_obs).float().contiguous()}

    def reset_all(self, random_start_init: bool = True) -> dict[str, torch.Tensor]:
        self.state = self.jit_reset(self.key_reset)
        self.episode_stats.reset()
        return self._obs_as_dict(self.state.obs)

    def _init_metric_logging(self) -> None:
        import jax
        import jax.numpy as jp

        keys = tuple(self.state.metrics.keys())
        self._metric_tags = [f"{self.episode_stats.prefix}metric/{k}" for k in keys]
        if keys:
            self._jit_metric_means = jax.jit(lambda m: jp.stack([jp.mean(m[k].astype(jp.float32)) for k in keys]))

    def step(self, actions: dict[str, torch.Tensor]) -> StepResult:
        self._action_staging.copy_(clamp_action(actions))
        self.state = self.jit_step(self.state, _torch_to_jax(self._action_staging))

        obs = self._obs_as_dict(self.state.obs)
        final_obs = self._obs_as_dict(self.state.info["final_obs"])
        rewards = _jax_to_torch(self.state.reward).float()
        dones = _jax_to_torch(self.state.done).bool()
        time_outs = _jax_to_torch(self.state.info["truncation"]).bool()

        to_log = self.episode_stats.update(rewards, dones)
        if self._metric_tags is None:
            self._init_metric_logging()
        if self._jit_metric_means is not None:
            # a copy: the logging meter keeps the values for a whole logging window
            metric_means = _jax_to_torch(self._jit_metric_means(self.state.metrics)).clone()
            for i, tag in enumerate(self._metric_tags):
                to_log[tag] = metric_means[i : i + 1]
        return obs, rewards, dones, self.step_infos(time_outs, final_obs, to_log)


@dataclasses.dataclass(frozen=True)
class PlaygroundEnvConfig(BaseEnvConfig):
    task: str = tyro.MISSING
    num_eval_envs: int = 512
    """envs of the separate eval env (0: evaluate on the training envs)."""


AlgoField, ALGO_DEFAULT = algo_field()


@dataclasses.dataclass(frozen=True)
class Config(SerializableConfig):
    env: PlaygroundEnvConfig = dataclasses.field(default_factory=PlaygroundEnvConfig)
    algo: AlgoField = ALGO_DEFAULT
    logger: LoggerField = disabled


def prepare(cfg: Config) -> None:
    require_env_setup(
        "scripts/source_playground_setup.sh", "XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE"
    )


def make_env(cfg: Config, device: torch.device) -> PlaygroundEnv:
    return PlaygroundEnv(cfg.env, device)
