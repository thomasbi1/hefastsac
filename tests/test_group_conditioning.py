"""CPU checks of the group grid, the group conditioning rows and the conditioned networks."""

from __future__ import annotations

import torch

from hefastsac.agents.he_fast_sac.he_fast_sac import Actor, Critic
from hefastsac.agents.he_fast_sac.he_fast_sac_utils import group_conditioning
from hefastsac.config_types.algo import HEFastSACConfig, group_grid

GROUPS, DEPLOY = group_grid(HEFastSACConfig())  # the paper's 3 x 3 grid
N_OBS, N_ACT = 12, 3
OBS_INDICES = {"actor_obs": {"start": 0, "end": N_OBS, "size": N_OBS}}


def _actor(cond_dim: int) -> Actor:
    return Actor(
        obs_indices=OBS_INDICES,
        obs_keys=["actor_obs"],
        n_act=N_ACT,
        num_envs=8,
        hidden_dim=32,
        log_std_max=0.0,
        log_std_min=-5.0,
        device="cpu",
        cond_dim=cond_dim,
    )


def _critic(cond_dim: int) -> Critic:
    return Critic(
        obs_indices=OBS_INDICES,
        obs_keys=["actor_obs"],
        n_act=N_ACT,
        num_atoms=11,
        v_min=-1.0,
        v_max=1.0,
        hidden_dim=32,
        num_q_networks=2,
        device="cpu",
        cond_dim=cond_dim,
    )


def test_grid_is_ratio_major_with_deploy_group():
    assert len(GROUPS) == 9 and DEPLOY == 4 and GROUPS[DEPLOY] == (0.0, 0.99)
    assert GROUPS[:3] == [(-0.25, 0.97), (-0.25, 0.99), (-0.25, 0.995)]


def test_columns_are_standardized_hyperparameters():
    table = group_conditioning(GROUPS)
    assert table.shape == (9, 2)
    assert torch.allclose(table.mean(0), torch.zeros(2), atol=1e-6)
    assert torch.allclose(table.pow(2).mean(0), torch.ones(2), atol=1e-6)
    # column 0 follows the ratio, column 1 the log horizon -log(1 - gamma)
    ratios = torch.tensor([-0.25, 0.0, 1.0])
    assert torch.allclose(table[::3, 0], (ratios - ratios.mean()) / ratios.std(unbiased=False), atol=1e-6)
    log_h = -torch.log1p(-torch.tensor([0.97, 0.99, 0.995]))
    assert torch.allclose(table[:3, 1], (log_h - log_h.mean()) / log_h.std(unbiased=False), atol=1e-6)
    assert torch.equal(table[:3, 1], table[3:6, 1]) and torch.equal(table[::3, 0], table[1::3, 0])


def test_constant_column_is_zero():
    table = group_conditioning([(r, 0.99) for r in (-0.25, 0.0, 1.0)])
    assert table.shape == (3, 2) and torch.equal(table[:, 1], torch.zeros(3)) and torch.isfinite(table).all()


def test_conditioned_nets_take_cond_dim():
    table = group_conditioning(GROUPS)
    actor, critic = _actor(cond_dim=2), _critic(cond_dim=2)
    assert actor.net[0].in_features == N_OBS + 2 and critic.qnets.w0.shape[1] == N_OBS + 2 + N_ACT
    obs = torch.randn(8, N_OBS)
    group_ids = torch.arange(8) % len(GROUPS)
    act, _, _ = actor(obs, table[group_ids])
    assert act.shape == (8, N_ACT) and critic(obs, act, table[group_ids]).shape == (2, 8, 11)
    # a deploy row expanded over the batch (export, inference) equals per-sample rows of that group
    deploy = table[DEPLOY : DEPLOY + 1].expand(8, -1)
    assert torch.equal(actor(obs, deploy)[1], actor(obs, table[torch.full((8,), DEPLOY)])[1])
