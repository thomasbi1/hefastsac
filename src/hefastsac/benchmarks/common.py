"""Pieces shared by the benchmark-suite wrappers, and the training run of train_benchmark."""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pydantic.dataclasses
import torch
import tyro
from loguru import logger
from typing_extensions import Annotated

from holosoma.config_types.algo import AlgoConfig
from holosoma.config_types.logger import LoggerConfig, WandbLoggerConfig
from holosoma.config_values.logger import LOGGER_REGISTRY
from holosoma.utils.config_registry import UseRegistry
from holosoma.utils.helpers import get_class

from hefastsac.config_types.algo import HEFastSACConfig
from hefastsac.config_values.algo import fast_sac_opt, he_fast_sac

LoggerField = Annotated[LoggerConfig, UseRegistry(LOGGER_REGISTRY)]
StepResult = tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, Any]]

PROTOCOL_FIELDS = ("num_learning_iterations", "eval_interval", "save_interval")
EVAL_SEED_OFFSET = 10_000


@pydantic.dataclasses.dataclass(frozen=True)
class BenchmarkAlgoConfig(HEFastSACConfig):
    """HEFastSACConfig as parsed by train_benchmark: the run length and the eval/save intervals default to
    the paper's values for the task."""

    num_learning_iterations: int | None = None  # type: ignore[assignment]
    """training iterations; None: the paper's value for the task."""
    eval_interval: int | None = None  # type: ignore[assignment]
    """iterations between evaluations (0: none); None: the paper's value for the task."""
    save_interval: int | None = None  # type: ignore[assignment]
    """iterations between checkpoints (0: the final one only); None: the paper's value for the task."""


def algo_field(**suite_settings: Any) -> tuple[Any, Any]:
    """The algo: menu of a suite, where every preset carries the suite's settings, and its default."""
    presets = {}
    for name, preset in (("he_fast_sac", he_fast_sac), ("fast_sac_opt", fast_sac_opt)):
        values = {
            f.name: getattr(preset.config, f.name)
            for f in dataclasses.fields(HEFastSACConfig)
            if f.name not in PROTOCOL_FIELDS
        }
        presets[name] = dataclasses.replace(preset, config=BenchmarkAlgoConfig(**{**values, **suite_settings}))
    menu = Annotated[AlgoConfig, tyro.conf.arg(constructor=tyro.extras.subcommand_type_from_defaults(presets))]
    return menu, presets["he_fast_sac"]


def resolve_protocol(cfg: Any, protocol: dict[str, int]) -> Any:
    """cfg with the protocol fields the user left unset (None) taken from `protocol`, as an HEFastSACConfig."""
    values = {f.name: getattr(cfg.algo.config, f.name) for f in dataclasses.fields(HEFastSACConfig)}
    values.update({k: v for k, v in protocol.items() if values[k] is None})
    return dataclasses.replace(cfg, algo=dataclasses.replace(cfg.algo, config=HEFastSACConfig(**values)))


@dataclasses.dataclass(frozen=True)
class BaseEnvConfig:
    """Environment settings shared by the suites."""

    num_envs: int = 4096
    seed: int = 1
    device_rank: int = 0


class SerializableConfig:
    """Suite Config mixin for the checkpoint metadata and the wandb config."""

    def to_serializable_dict(self) -> dict[str, Any]:
        # the JSON round trip turns enums and typing objects into plain values
        return json.loads(json.dumps(dataclasses.asdict(self)))


def require_env_setup(setup_script: str, *env_vars: str) -> None:
    """Exit with a pointer to the suite's setup script unless one of env_vars is set."""
    if not any(v in os.environ for v in env_vars):
        sys.exit(f"{env_vars[0]} is unset. Source {setup_script} first.")


@dataclasses.dataclass
class _GroupCfg:
    terms: list[str]
    history_length: int = 1


@dataclasses.dataclass
class _ObsCfg:
    groups: dict[str, _GroupCfg]


class ObservationManagerStub:
    """The observation_manager the agent reads: the actor takes "state", the critic the env's critic_obs_keys."""

    def __init__(self, obs_dims: dict[str, int], critic_obs_keys: tuple[str, ...]):
        self._obs_dims = dict(obs_dims)
        self.cfg = _ObsCfg(
            groups={
                "actor_obs": _GroupCfg(terms=["state"]),
                "critic_obs": _GroupCfg(terms=list(critic_obs_keys)),
            }
        )

    def get_obs_dims(self) -> dict[str, int]:
        return dict(self._obs_dims)


def _value_or_nan(value: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    return torch.where(count > 0, value, torch.full_like(value, float("nan"))).unsqueeze(0)


def _mean_or_nan(total: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    return _value_or_nan(total / count.clamp_min(1.0), count)


class EpisodeStats:
    """Return (and success) of each env's running episode, logged for the episodes that end at each step."""

    def __init__(self, prefix: str, num_envs: int, device: torch.device | str):
        self.prefix = prefix
        self.returns = torch.zeros(num_envs, device=device)
        self.success_once = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def reset(self) -> None:
        self.returns.zero_()
        self.success_once.zero_()

    def update(
        self, rewards: torch.Tensor, dones: torch.Tensor, success: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        self.returns += rewards
        # NaN at the steps where no episode ends (the agent's meter skips it), so that nothing waits for the GPU
        count = dones.sum().to(self.returns.dtype)
        to_log = {
            f"{self.prefix}episode/return": _mean_or_nan(torch.where(dones, self.returns, 0.0).sum(), count),
            f"{self.prefix}episode/count": _value_or_nan(count, count),
        }
        if success is not None:
            self.success_once |= success
            to_log[f"{self.prefix}episode/success_once"] = _mean_or_nan((self.success_once & dones).sum(), count)
            to_log[f"{self.prefix}episode/success_at_end"] = _mean_or_nan((success & dones).sum(), count)
            self.success_once &= ~dones
        self.returns.masked_fill_(dones, 0.0)
        return to_log


class BenchmarkEnv:
    """Base of the suite wrappers: the env interface the agent reads, for flat "state" observations (and
    "privileged_state" for an asymmetric critic) and actions in [-1, 1]."""

    num_envs: int
    device: torch.device
    max_episode_length: int

    def _init_interface(self, obs_dims: dict[str, int], num_actions: int, prefix: str) -> None:
        # a privileged state contains the state, so the critic takes it alone
        self.critic_obs_keys = ("privileged_state",) if "privileged_state" in obs_dims else ("state",)
        self.observation_manager = ObservationManagerStub(obs_dims, self.critic_obs_keys)
        self.robot_config = SimpleNamespace(
            actions_dim=num_actions,
            dof_names=[f"j{i}" for i in range(num_actions)],
            dof_pos_lower_limit_list=[-1.0] * num_actions,
            dof_pos_upper_limit_list=[1.0] * num_actions,
            init_state=SimpleNamespace(default_joint_angles={}),
            control=SimpleNamespace(action_scale=1.0),
        )
        self.episode_stats = EpisodeStats(prefix, self.num_envs, self.device)

    def get_checkpoint_state(self) -> dict:
        return {}  # the simulators hold no state to resume

    @staticmethod
    def step_infos(time_outs: torch.Tensor, final_observations: dict, to_log: dict, **extra: Any) -> dict:
        """The step infos the agent reads; episode stats go through to_log."""
        return {
            "time_outs": time_outs,
            "final_observations": final_observations,
            "episode": {},
            "episode_all": {},
            "to_log": to_log,
            **extra,
        }


def clamp_action(actions: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.clamp(actions["actions"], -1.0, 1.0)


def make_eval_env(env: BenchmarkEnv, cfg: Any, device: torch.device, **overrides: Any) -> BenchmarkEnv:
    """A separate env of cfg.num_eval_envs envs for the eval rounds, or the training env itself if 0."""
    if cfg.num_eval_envs == 0:
        return env
    eval_cfg = dataclasses.replace(cfg, num_envs=cfg.num_eval_envs, num_eval_envs=0, **overrides)
    return type(env)(eval_cfg, device)  # type: ignore[call-arg]


def with_env_obs_keys(cfg: Any, env: BenchmarkEnv) -> Any:
    """cfg with the env's observation keys."""
    if cfg.algo.config.use_symmetry:
        raise ValueError("use_symmetry needs a symmetry spec, which the benchmark envs do not have.")
    algo_cfg = dataclasses.replace(cfg.algo.config, actor_obs_keys=["state"], critic_obs_keys=list(env.critic_obs_keys))
    return dataclasses.replace(cfg, algo=dataclasses.replace(cfg.algo, config=algo_cfg))


def make_agent(cfg: Any, env: BenchmarkEnv, log_dir: Path) -> Any:
    agent = get_class(cfg.algo._target_)(
        device=env.device, env=env, config=cfg.algo.config, log_dir=str(log_dir), multi_gpu_cfg=None
    )
    agent.setup()
    agent.export = lambda *args, **kwargs: None  # no robot model to export a policy for
    return agent


def _init_wandb(cfg: Any, log_dir: Path, project: str) -> str | None:
    # as in holosoma's train_agent
    import wandb

    wandb_dir = Path(cfg.logger.dir) if cfg.logger.dir else log_dir / ".wandb"
    wandb_dir.mkdir(exist_ok=True, parents=True)
    kwargs: dict[str, Any] = {
        "project": cfg.logger.project or project,
        "name": cfg.logger.name or f"{cfg.env.task}_{log_dir.name}",
        "config": cfg.to_serializable_dict(),
        "dir": str(wandb_dir),
        "mode": cfg.logger.mode,
    }
    for key in ("entity", "group", "id"):
        if getattr(cfg.logger, key):
            kwargs[key] = getattr(cfg.logger, key)
    if cfg.logger.tags:
        kwargs["tags"] = list(cfg.logger.tags)
    if cfg.logger.resume is not None:
        kwargs["resume"] = cfg.logger.resume
    wandb.init(**kwargs)
    return f"{wandb.run.entity}/{wandb.run.project}/{wandb.run.id}" if wandb.run is not None else None


def run(cfg: Any, suite: Any) -> None:
    """Train on one task. `suite` is a module with NAME, prepare(cfg) and make_env(cfg, device)."""
    torch.manual_seed(cfg.env.seed)
    device = torch.device(f"cuda:{cfg.env.device_rank}")
    suite.prepare(cfg)
    env = suite.make_env(cfg, device)
    cfg = with_env_obs_keys(cfg, env)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(cfg.logger.base_dir) / suite.NAME / cfg.env.task / f"{timestamp}_seed_{cfg.env.seed}"
    log_dir.mkdir(parents=True, exist_ok=True)
    use_wandb = isinstance(cfg.logger, WandbLoggerConfig)
    wandb_run_path = _init_wandb(cfg, log_dir, suite.NAME) if use_wandb else None

    agent = make_agent(cfg, env, log_dir)
    agent.attach_checkpoint_metadata(cfg, wandb_run_path)
    logger.info(f"Training on {suite.NAME}/{cfg.env.task} for {cfg.algo.config.num_learning_iterations} iterations")
    try:
        agent.learn()
    finally:
        if use_wandb:
            import wandb

            wandb.teardown()
