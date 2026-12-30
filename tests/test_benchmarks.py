"""CPU checks of the benchmark CLI: the defaults are the paper's protocol and every explicit flag wins."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hefastsac.benchmarks.common import with_env_obs_keys
from hefastsac.benchmarks.train_benchmark import parse
from hefastsac.config_types.algo import HEFastSACConfig, group_grid


def _parse(command_line: str):
    cfg, _ = parse(command_line.split())
    return cfg, cfg.algo.config


def _protocol(algo_cfg: HEFastSACConfig) -> tuple[int, int, int]:
    return algo_cfg.num_learning_iterations, algo_cfg.eval_interval, algo_cfg.save_interval


def test_defaults_are_the_paper_protocol():
    cfg, c = _parse("suite:playground --env.task CheetahRun")
    assert type(c) is HEFastSACConfig
    groups, deploy = group_grid(c)
    assert len(groups) == 9 and groups[deploy] == (0.0, 0.99)
    assert (c.v_min, c.v_max, c.use_reward_normalization, c.num_updates) == (-5.0, 5.0, True, 8)
    assert not c.eval_all_groups
    assert _protocol(c) == (20000, 1000, 0)
    assert (cfg.env.num_envs, cfg.env.num_eval_envs, cfg.env.seed) == (4096, 512, 1)

    _, c = _parse("suite:isaaclab --env.task Isaac-Velocity-Flat-Anymal-C-v0")
    assert _protocol(c) == (20000, 1000, 0)
    _, c = _parse("suite:isaaclab --env.task Isaac-Velocity-Rough-Anymal-C-v0")
    assert _protocol(c) == (20000, 0, 1000)

    cfg, c = _parse("suite:humanoid-bench --env.task h1hand-push-v0")
    assert _protocol(c) == (500_000, 5000, 0)
    assert (c.num_updates, c.async_env_step, c.logging_interval) == (2, True, 1000)
    assert (cfg.env.num_envs, cfg.env.num_eval_envs) == (128, 32)
    _, c = _parse("suite:humanoid-bench --env.task h1hand-hurdle-v0")
    assert c.num_learning_iterations == 155_000

    cfg, c = _parse("suite:maniskill --env.task PullCube-v1")
    assert _protocol(c) == (10000, 1000, 0)
    assert (cfg.env.num_envs, cfg.env.num_eval_envs) == (4096, 512)


def test_explicit_flags_win():
    # the explicit values equal other tasks' defaults, so only an unset check keeps them
    cfg, c = _parse(
        "suite:humanoid-bench --env.task h1hand-push-v0 --env.num-envs 64"
        " --algo.config.num-learning-iterations 100000 --algo.config.tau 0.05"
    )
    assert (c.num_learning_iterations, c.tau, cfg.env.num_envs) == (100_000, 0.05, 64)
    _, c = _parse(
        "suite:isaaclab --env.task Isaac-Velocity-Rough-G1-v0 --algo.config.eval-interval 1000"
        " --algo.config.save-interval 0"
    )
    assert _protocol(c) == (20000, 1000, 0)
    _, c = _parse("suite:isaaclab --env.task Isaac-Velocity-Flat-G1-v0 --algo.config.save-interval 1000")
    assert _protocol(c) == (20000, 1000, 1000)


def test_baseline_preset_keeps_the_suite_settings():
    cfg, c = _parse("suite:humanoid-bench --env.task h1hand-walk-v0 algo:fast-sac-opt")
    assert group_grid(c) == ([(0.0, 0.99)], 0)
    assert (c.use_reward_normalization, c.actor_noise_zeta_max) == (False, 1)
    assert (c.num_updates, c.async_env_step, c.logging_interval) == (2, True, 1000)
    assert _protocol(c) == (100_000, 5000, 0)
    assert cfg.env.num_eval_envs == 32


def test_holosoma_cli_syntax():
    # algo config flags work without naming the algo: subcommand, and after it
    _, c = _parse("suite:playground --env.task CheetahRun --algo.config.tau 0.05")
    assert c.tau == 0.05 and len(group_grid(c)[0]) == 9
    _, c = _parse(
        "suite:playground --env.task CheetahRun algo:fast-sac-opt --algo.config.v-min -100 --algo.config.v-max 100"
    )
    assert (c.v_min, c.v_max) == (-100.0, 100.0)
    _, c = _parse("suite:playground --env.task CheetahRun --algo.config.gammas [0.97,0.99] --algo.config.compile False")
    assert c.gammas == [0.97, 0.99] and c.compile is False


def test_symmetry_is_rejected():
    cfg, _ = _parse("suite:playground --env.task CheetahRun --algo.config.use-symmetry True")
    with pytest.raises(ValueError, match="symmetry"):
        with_env_obs_keys(cfg, SimpleNamespace(critic_obs_keys=["state"]))
