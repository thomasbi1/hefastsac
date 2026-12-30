"""CPU checks of per-group discounts: the replay buffer's reward window, the per-group n-step sums and the
per-gamma reward normalizer."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from hefastsac.agents.he_fast_sac.he_fast_sac_utils import RewardNormalizer, SimpleReplayBuffer


def _fill(rb, steps, n_env, done_every=0):
    for t in range(steps):
        obs, nxt = torch.full((n_env, 1), float(t)), torch.full((n_env, 1), float(t + 1))
        done = int(done_every and (t + 1) % done_every == 0)
        td = TensorDict(
            {
                "observations": obs,
                "actions": torch.zeros(n_env, 1),
                "next": {
                    "observations": nxt,
                    "rewards": torch.full((n_env,), float(t)),
                    "dones": torch.full((n_env,), done, dtype=torch.long),
                    "truncations": torch.zeros(n_env, dtype=torch.long),
                },
            },
            batch_size=(n_env,),
        )
        td["critic_observations"] = obs
        td["next"]["critic_observations"] = nxt
        rb.extend(td)


def _buffer(n_env, gamma):
    return SimpleReplayBuffer(n_env, 64, 1, 1, 1, n_steps=3, gamma=gamma, device="cpu", store_reward_window=True)


def test_reward_window_matches_manual():
    torch.manual_seed(0)
    n_env, gamma = 2, 0.98
    rb = _buffer(n_env, gamma)
    _fill(rb, 20, n_env)
    out = rb.sample(8)
    window = out["next"]["masked_rewards"].view(n_env, 8, 3)
    t0 = out["observations"].view(n_env, 8, 1)[..., 0]
    for k in range(3):  # no dones: the window rewards are t, t+1, t+2, undiscounted
        assert torch.allclose(window[..., k], t0 + k)
    discounts = torch.pow(torch.tensor(gamma), torch.arange(3.0))
    assert torch.allclose((out["next"]["masked_rewards"] * discounts).sum(-1), out["next"]["rewards"], atol=1e-5)


def test_window_consistent_across_dones():
    # the masked window with a uniform discount reproduces the buffer's own n-step sum, dones included
    torch.manual_seed(0)
    n_env, gamma = 3, 0.9
    rb = _buffer(n_env, gamma)
    _fill(rb, 20, n_env, done_every=5)
    out = rb.sample(16)
    discounts = torch.pow(torch.tensor(gamma), torch.arange(3.0))
    assert torch.allclose((out["next"]["masked_rewards"] * discounts).sum(-1), out["next"]["rewards"], atol=1e-5)
    assert out["next"]["effective_n_steps"].min() >= 1


def test_per_group_nstep_sums():
    torch.manual_seed(0)
    n_env = 2
    rb = _buffer(n_env, 0.98)
    _fill(rb, 20, n_env)
    out = rb.sample(8)
    gammas = torch.tensor([0.9, 0.99])
    gamma_pows = gammas[:, None] ** torch.arange(3.0)[None, :]
    g_eff = torch.randint(0, 2, (n_env * 8,))
    rewards_g = (out["next"]["masked_rewards"] * gamma_pows[g_eff]).sum(-1)
    t0 = out["observations"][:, 0]
    assert torch.allclose(rewards_g, sum(gammas[g_eff] ** k * (t0 + k) for k in range(3)), atol=1e-5)


def test_normalizer_tracks_each_gamma_independently():
    torch.manual_seed(0)
    n_env, gammas = 8, [0.97, 0.995]
    multi = RewardNormalizer(n_env, gammas, g_max=5.0, device="cpu")
    singles = [RewardNormalizer(n_env, [g], g_max=5.0, device="cpu") for g in gammas]
    for _ in range(300):
        r = torch.randn(n_env) + 0.5
        term, trunc = torch.rand(n_env) < 0.05, torch.rand(n_env) < 0.02
        multi.update(r, term, trunc)
        for s in singles:
            s.update(r, term, trunc)
    denom = multi.denom()
    assert denom.shape == (2,)
    for i, s in enumerate(singles):
        assert torch.allclose(multi.G_r[:, i], s.G_r)
        assert torch.allclose(multi.G_r_max[i], s.G_r_max.squeeze())
        assert torch.allclose(denom[i], s.denom(), rtol=1e-5)


def test_truncation_does_not_reset_the_return():
    norm = RewardNormalizer(1, [0.9], g_max=5.0, device="cpu")
    yes, no = torch.ones(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool)
    norm.update(torch.ones(1), no, no)
    norm.update(torch.ones(1), yes, yes)  # truncated: keeps accumulating
    assert torch.allclose(norm.G_r, torch.tensor([1.9]))
    norm.update(torch.ones(1), yes, no)  # terminated: restarts from this reward
    assert torch.allclose(norm.G_r, torch.ones(1))


def test_dense_rewards_scale_with_horizon_spikes_do_not():
    gammas, no = [0.97, 0.995], torch.zeros(1, dtype=torch.bool)
    # a constant reward peaks at r / (1 - gamma), so the denominators differ by the horizon ratio
    dense = RewardNormalizer(1, gammas, g_max=5.0, device="cpu")
    for _ in range(6000):
        dense.update(torch.ones(1), no, no)
    assert abs((dense.G_r_max[1] / dense.G_r_max[0]).item() - (1 - 0.97) / (1 - 0.995)) < 1e-3
    # one spike: its peak return is the same for every gamma
    spike = RewardNormalizer(1, gammas, g_max=5.0, device="cpu")
    spike.update(torch.full((1,), 100.0), no, no)
    for _ in range(200):
        spike.update(torch.zeros(1), no, no)
    assert torch.allclose(spike.G_r_max, torch.full((2,), 100.0))
