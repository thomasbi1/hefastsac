# Adapted from holosoma (https://github.com/amazon-far/holosoma), agents/fast_sac/fast_sac_utils.py, and FlashSAC
# (https://github.com/Holiday-Robot/FlashSAC): the reward normalizer and noise repeat. Modified for HE-FastSAC.
from __future__ import annotations

import statistics
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Generator, Sequence

import torch
import torch.distributed as dist
import wandb
from loguru import logger
from tensordict import TensorDict
from torch import nn

from holosoma.agents.modules.augmentation_utils import SymmetryUtils
from holosoma.agents.modules.logging_utils import LoggingHelper
from holosoma.utils.average_meters import TensorAverageMeterDict


class _NanIgnoringAverageMeterDict(TensorAverageMeterDict):
    """Window means that skip NaN entries (the benchmark wrappers log NaN on steps where no episode ended)."""

    def mean(self):
        out = {}
        for key, meter in self.data.items():
            if not meter.tensors:
                continue
            value = torch.nanmean(torch.cat(meter.tensors, dim=0))
            if not torch.isnan(value):
                out[key] = value
        return out


class HEFastSACLoggingHelper(LoggingHelper):
    """LoggingHelper with per-group episode stats, read from the GPU once per logging window instead of every step.

    Finished episodes are kept as masked snapshots and extracted at the logging flush, in the parent's order.
    Per-group metrics go to a Groups section of TensorBoard and wandb, not to the console.
    """

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.episode_env_tensors = _NanIgnoringAverageMeterDict()
        self.ep_returns: deque[float] = deque(maxlen=100)
        self.ep_lengths: deque[float] = deque(maxlen=100)
        self.group_ids: torch.Tensor | None = None
        self.deploy_group = 0
        self.group_returns: list[deque[float]] | None = None
        self.group_lengths: list[deque[float]] | None = None
        self._win_dones: list[torch.Tensor] = []
        self._win_returns: list[torch.Tensor] = []
        self._win_lengths: list[torch.Tensor] = []

    @contextmanager
    def record_collection_time(self) -> Generator[None, None, None]:
        # one device sync per iteration, so that collection time is comparable across suites
        start = time.perf_counter()
        yield
        torch.cuda.synchronize()
        self.collection_time += time.perf_counter() - start

    def _write_section(self, section: str, metrics: dict[str, float], it: int) -> None:
        scalars = {f"{self.prefix}{section}/{key}": value for key, value in metrics.items()}
        for key, value in scalars.items():
            self.writer.add_scalar(key, value, global_step=it)
        if wandb.run is not None:
            wandb.log(dict(scalars, global_step=it), step=it)

    def log_eval(self, metrics: dict[str, float], it: int) -> None:
        """Write evaluation metrics at the iteration they were measured."""
        if not self.is_main_process:
            return
        self._write_section("Eval", metrics, it)
        logger.info(f"Eval at iteration {it}: return_mean {metrics.get('return_mean', float('nan')):.3f}")

    def set_group_ids(self, group_ids: torch.Tensor, deploy_group: int) -> None:
        self.group_ids = group_ids
        self.deploy_group = deploy_group
        num_groups = int(group_ids.max().item()) + 1
        self.group_returns = [deque(maxlen=100) for _ in range(num_groups)]
        self.group_lengths = [deque(maxlen=100) for _ in range(num_groups)]

    def reset_in_flight_episodes(self) -> None:
        self.cur_reward_sum.zero_()
        self.cur_episode_length.zero_()

    @staticmethod
    def _has_episode_data(episode: dict[str, Any]) -> bool:
        return any(v.numel() > 0 if torch.is_tensor(v) else True for v in episode.values())

    def update_episode_stats(self, rewards: torch.Tensor, dones: torch.Tensor, infos: dict[str, Any]) -> None:
        if not self.is_main_process:
            return
        if self._has_episode_data(infos["episode"]):
            self.ep_infos.append(infos["episode"])
        if "raw_episode" in infos and self._has_episode_data(infos["raw_episode"]):
            self.raw_ep_infos.append(infos["raw_episode"])
        self.cur_reward_sum += rewards
        self.cur_episode_length += 1
        done = dones > 0
        done_f = done.to(self.cur_reward_sum.dtype)
        self._win_dones.append(done)
        self._win_returns.append(self.cur_reward_sum * done_f)
        self._win_lengths.append(self.cur_episode_length * done_f)
        not_done = (~done).to(self.cur_reward_sum.dtype)
        self.cur_reward_sum *= not_done
        self.cur_episode_length *= not_done
        self.episode_env_tensors.add(infos["to_log"])

    def _flush_episode_window(self) -> None:
        if not self._win_dones:
            return
        # [steps, envs] flattened row-major: chronological, then by env, like the parent
        idx = torch.stack(self._win_dones).flatten().nonzero(as_tuple=False).squeeze(1)
        if idx.numel() > 0:
            returns = torch.stack(self._win_returns).flatten()[idx].cpu().tolist()
            lengths = torch.stack(self._win_lengths).flatten()[idx].cpu().tolist()
            self.ep_returns.extend(returns)
            self.ep_lengths.extend(lengths)
            if self.group_ids is not None and self.group_returns is not None and self.group_lengths is not None:
                groups = self.group_ids[idx % self.num_envs].cpu().tolist()
                for g, ret, length in zip(groups, returns, lengths):
                    self.group_returns[g].append(ret)
                    self.group_lengths[g].append(length)
        self._win_dones.clear()
        self._win_returns.clear()
        self._win_lengths.clear()

    def post_epoch_logging(
        self,
        it: int,
        loss_dict: dict[str, float],
        extra_log_dicts: dict[str, dict[str, float]],
        width: int = 80,
        pad: int = 35,
        group_dict: dict[str, float] | None = None,
    ) -> None:
        self._flush_episode_window()
        train_dict: dict[str, float] = {}
        group_dict = dict(group_dict or {})
        if self.ep_returns:
            train_dict["mean_reward"] = statistics.mean(self.ep_returns)
        if self.ep_lengths:
            train_dict["mean_episode_length"] = statistics.mean(self.ep_lengths)
        deploy_returns, deploy_lengths = self.ep_returns, self.ep_lengths
        if self.group_returns is not None and self.group_lengths is not None:
            deploy_returns = self.group_returns[self.deploy_group]
            deploy_lengths = self.group_lengths[self.deploy_group]
            for g, (returns_g, lengths_g) in enumerate(zip(self.group_returns, self.group_lengths)):
                if returns_g:
                    group_dict[f"mean_reward/group_{g}"] = statistics.mean(returns_g)
                    group_dict[f"mean_episode_length/group_{g}"] = statistics.mean(lengths_g)
        if deploy_returns:
            train_dict["mean_reward_deploy_group"] = statistics.mean(deploy_returns)
            train_dict["mean_episode_length_deploy_group"] = statistics.mean(deploy_lengths)
        if group_dict and self.is_main_process:
            self._write_section("Groups", group_dict, it)
        # Train metrics go through extra_log_dicts, as the parent's rewbuffer/lenbuffer stay empty
        if train_dict:
            extra_log_dicts = {**extra_log_dicts, "Train": {**train_dict, **extra_log_dicts.get("Train", {})}}
        super().post_epoch_logging(it, loss_dict, extra_log_dicts, width, pad)


class GaitPhaseSymmetryUtils(SymmetryUtils):
    """holosoma's mirrors, with the gait phase mirrored by exchanging the legs' channels (upstream #184)."""

    def mirror_obs_sin_phase(self, sin_phase: torch.Tensor) -> torch.Tensor:
        return sin_phase.flip(-1)

    def mirror_obs_cos_phase(self, cos_phase: torch.Tensor) -> torch.Tensor:
        return cos_phase.flip(-1)


def group_conditioning(groups: Sequence[tuple[float, float]]) -> torch.Tensor:
    """[K, 2] conditioning rows: the groups' target-entropy ratio and log horizon -log(1 - gamma), standardized."""
    ratios = torch.tensor([r for r, _ in groups], dtype=torch.float32)
    gammas = torch.tensor([g for _, g in groups], dtype=torch.float32)
    raw = torch.stack([ratios, -torch.log1p(-gammas)], 1)
    std = raw.std(0, unbiased=False)
    return (raw - raw.mean(0)) / torch.where(std > 0, std, torch.ones_like(std))  # a constant column becomes 0


def build_truncated_zeta_cdf(mu: float, max_n: int, device: torch.device | str) -> torch.Tensor:
    """CDF of the repeat length n in 1..max_n with P(n) proportional to n**-mu."""
    ns = torch.arange(1, max_n + 1, dtype=torch.float32, device=device)
    pmf = ns ** (-mu)
    pmf = pmf / pmf.sum()
    return torch.cumsum(pmf, dim=0)


def noise_repeat_explore(
    actor: nn.Module,
    obs: torch.Tensor,
    noise: torch.Tensor,
    count: torch.Tensor,
    n: torch.Tensor,
    zeta_cdf: torch.Tensor,
    group_cond: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exploration action whose Gaussian noise is held for a Zeta-distributed number of steps (FlashSAC).

    Returns (action, noise, count, n) for the next step instead of updating them in place.
    """
    _, mean, log_std = actor(obs, group_cond)
    std = log_std.exp()
    reinit = (count == 0) | (count >= n)
    new_noise = torch.randn_like(mean)
    u = torch.rand((), device=zeta_cdf.device)
    new_n = (torch.argmax((u < zeta_cdf).to(torch.int32)) + 1).to(n.dtype)
    noise = torch.where(reinit, new_noise, noise)
    n = torch.where(reinit, new_n, n)
    count = torch.where(reinit, torch.zeros_like(count), count)
    raw_action = mean + std * noise
    action = actor.to_env_action(raw_action)
    return action, noise, count + 1, n


class SimpleReplayBuffer(nn.Module):
    def __init__(
        self,
        n_env: int,
        buffer_size: int,
        n_obs: int,
        n_act: int,
        n_critic_obs: int,
        n_steps: int = 1,
        gamma: float = 0.99,
        device: torch.device | str | None = None,
        share_critic_storage: bool = False,
        store_reward_window: bool = False,
    ):
        """Circular replay buffer with n-step returns and asymmetric observations.

        share_critic_storage: the critic obs are the actor obs, so store them once.
        store_reward_window: also return the masked, undiscounted n-step rewards ("masked_rewards") so that the
        returns can be recomputed with each sample's own discount.
        """
        super().__init__()
        self.n_env = n_env
        self.buffer_size = buffer_size
        self.n_obs = n_obs
        self.n_act = n_act
        self.n_critic_obs = n_critic_obs
        self.gamma = gamma
        self.n_steps = n_steps
        self.store_reward_window = store_reward_window
        self.device = device

        self.observations = torch.zeros((n_env, buffer_size, n_obs), device=device, dtype=torch.float)
        self.actions = torch.zeros((n_env, buffer_size, n_act), device=device, dtype=torch.float)
        self.rewards = torch.zeros((n_env, buffer_size), device=device, dtype=torch.float)
        self.dones = torch.zeros((n_env, buffer_size), device=device, dtype=torch.long)
        self.truncations = torch.zeros((n_env, buffer_size), device=device, dtype=torch.long)
        self.next_observations = torch.zeros((n_env, buffer_size, n_obs), device=device, dtype=torch.float)
        if share_critic_storage:
            assert n_critic_obs == n_obs
            self.critic_observations = self.observations
            self.next_critic_observations = self.next_observations
        else:
            self.critic_observations = torch.zeros((n_env, buffer_size, n_critic_obs), device=device, dtype=torch.float)
            self.next_critic_observations = torch.zeros(
                (n_env, buffer_size, n_critic_obs), device=device, dtype=torch.float
            )
        self.ptr = 0

    def extend(self, tensor_dict: TensorDict) -> None:
        ptr = self.ptr % self.buffer_size
        self.observations[:, ptr] = tensor_dict["observations"]
        self.actions[:, ptr] = tensor_dict["actions"]
        self.rewards[:, ptr] = tensor_dict["next"]["rewards"]
        self.dones[:, ptr] = tensor_dict["next"]["dones"]
        self.truncations[:, ptr] = tensor_dict["next"]["truncations"]
        self.next_observations[:, ptr] = tensor_dict["next"]["observations"]
        self.critic_observations[:, ptr] = tensor_dict["critic_observations"]
        self.next_critic_observations[:, ptr] = tensor_dict["next"]["critic_observations"]
        self.ptr += 1

    @torch.no_grad()
    def sample(self, batch_size: int) -> TensorDict:
        if self.n_steps == 1:
            indices = torch.randint(
                0,
                min(self.buffer_size, self.ptr),
                (self.n_env, batch_size),
                device=self.device,
            )
            obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
            act_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_act)
            observations = torch.gather(self.observations, 1, obs_indices).reshape(self.n_env * batch_size, self.n_obs)
            next_observations = torch.gather(self.next_observations, 1, obs_indices).reshape(
                self.n_env * batch_size, self.n_obs
            )
            actions = torch.gather(self.actions, 1, act_indices).reshape(self.n_env * batch_size, self.n_act)

            rewards = torch.gather(self.rewards, 1, indices).reshape(self.n_env * batch_size)
            dones = torch.gather(self.dones, 1, indices).reshape(self.n_env * batch_size)
            truncations = torch.gather(self.truncations, 1, indices).reshape(self.n_env * batch_size)
            effective_n_steps = torch.ones_like(dones)
            critic_obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_critic_obs)
            critic_observations = torch.gather(self.critic_observations, 1, critic_obs_indices).reshape(
                self.n_env * batch_size, self.n_critic_obs
            )
            next_critic_observations = torch.gather(self.next_critic_observations, 1, critic_obs_indices).reshape(
                self.n_env * batch_size, self.n_critic_obs
            )
        else:
            if self.ptr >= self.buffer_size:
                # buffer full: mark pos - 1 truncated so that no window spans the write head
                current_pos = self.ptr % self.buffer_size
                curr_truncations = self.truncations[:, current_pos - 1].clone()
                self.truncations[:, current_pos - 1] = torch.logical_not(self.dones[:, current_pos - 1])
                indices = torch.randint(
                    0,
                    self.buffer_size,
                    (self.n_env, batch_size),
                    device=self.device,
                )
            else:
                max_start_idx = max(1, self.ptr - self.n_steps + 1)
                indices = torch.randint(
                    0,
                    max_start_idx,
                    (self.n_env, batch_size),
                    device=self.device,
                )
            obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
            act_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_act)

            observations = torch.gather(self.observations, 1, obs_indices).reshape(self.n_env * batch_size, self.n_obs)
            actions = torch.gather(self.actions, 1, act_indices).reshape(self.n_env * batch_size, self.n_act)
            critic_obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_critic_obs)
            critic_observations = torch.gather(self.critic_observations, 1, critic_obs_indices).reshape(
                self.n_env * batch_size, self.n_critic_obs
            )

            seq_offsets = torch.arange(self.n_steps, device=self.device).view(1, 1, -1)
            all_indices = (indices.unsqueeze(-1) + seq_offsets) % self.buffer_size

            all_rewards = torch.gather(self.rewards.unsqueeze(-1).expand(-1, -1, self.n_steps), 1, all_indices)
            all_dones = torch.gather(self.dones.unsqueeze(-1).expand(-1, -1, self.n_steps), 1, all_indices)
            all_truncations = torch.gather(
                self.truncations.unsqueeze(-1).expand(-1, -1, self.n_steps),
                1,
                all_indices,
            )

            all_dones_shifted = torch.cat([torch.zeros_like(all_dones[:, :, :1]), all_dones[:, :, :-1]], dim=2)
            done_masks = torch.cumprod(1.0 - all_dones_shifted, dim=2)
            effective_n_steps = done_masks.sum(2)

            discounts = torch.pow(self.gamma, torch.arange(self.n_steps, device=self.device))

            masked_rewards = all_rewards * done_masks
            discounted_rewards = masked_rewards * discounts.view(1, 1, -1)
            n_step_rewards = discounted_rewards.sum(dim=2)

            first_done = torch.argmax((all_dones > 0).float(), dim=2)
            first_trunc = torch.argmax((all_truncations > 0).float(), dim=2)

            no_dones = all_dones.sum(dim=2) == 0
            no_truncs = all_truncations.sum(dim=2) == 0

            first_done = torch.where(no_dones, self.n_steps - 1, first_done)
            first_trunc = torch.where(no_truncs, self.n_steps - 1, first_trunc)

            final_indices = torch.minimum(first_done, first_trunc)

            final_next_obs_indices = torch.gather(all_indices, 2, final_indices.unsqueeze(-1)).squeeze(-1)

            final_next_observations = self.next_observations.gather(
                1, final_next_obs_indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
            )
            final_dones = self.dones.gather(1, final_next_obs_indices)
            final_truncations = self.truncations.gather(1, final_next_obs_indices)

            final_next_critic_observations = self.next_critic_observations.gather(
                1,
                final_next_obs_indices.unsqueeze(-1).expand(-1, -1, self.n_critic_obs),
            )
            next_critic_observations = final_next_critic_observations.reshape(
                self.n_env * batch_size, self.n_critic_obs
            )

            rewards = n_step_rewards.reshape(self.n_env * batch_size)
            dones = final_dones.reshape(self.n_env * batch_size)
            truncations = final_truncations.reshape(self.n_env * batch_size)
            effective_n_steps = effective_n_steps.reshape(self.n_env * batch_size)
            next_observations = final_next_observations.reshape(self.n_env * batch_size, self.n_obs)

        out = TensorDict(
            {
                "observations": observations,
                "actions": actions,
                "next": {
                    "rewards": rewards,
                    "dones": dones,
                    "truncations": truncations,
                    "observations": next_observations,
                    "effective_n_steps": effective_n_steps,
                },
            },
            batch_size=self.n_env * batch_size,
        )
        out["critic_observations"] = critic_observations
        out["next"]["critic_observations"] = next_critic_observations
        if self.store_reward_window and self.n_steps > 1:
            out["next"]["masked_rewards"] = masked_rewards.reshape(self.n_env * batch_size, self.n_steps)

        if self.n_steps > 1 and self.ptr >= self.buffer_size:
            # roll back the truncation flags set for safe sampling
            self.truncations[:, current_pos - 1] = curr_truncations
        return out


class RewardNormalizer(nn.Module):
    """Running scale of the discounted return, one tracker per gamma.

    Dividing rewards by denom() = max(std(G), max(G) / g_max) keeps the returns G inside [-g_max, g_max].
    G is reset only on termination, matching the critic's bootstrap through truncations.
    """

    def __init__(
        self,
        num_envs: int,
        gammas: Sequence[float],
        g_max: float,
        device: torch.device | str,
        welford_epsilon: float = 1e-4,
        denom_epsilon: float = 1e-8,
    ):
        super().__init__()
        self.g_max = float(g_max)
        self.welford_epsilon = float(welford_epsilon)
        self.denom_epsilon = float(denom_epsilon)
        num_gammas = len(gammas)
        if num_gammas == 1:
            # a single gamma keeps a flat [num_envs] return tracker
            self.gamma = float(gammas[0])
            tracker_shape: tuple[int, ...] = (num_envs,)
        else:
            self.register_buffer("gammas", torch.tensor([float(g) for g in gammas], device=device))
            tracker_shape = (num_envs, num_gammas)
        self.register_buffer("G_r", torch.zeros(tracker_shape, device=device, dtype=torch.float32))
        self.register_buffer("G_r_max", torch.zeros(num_gammas, device=device, dtype=torch.float32))
        self.register_buffer("mean", torch.zeros(num_gammas, device=device, dtype=torch.float32))
        self.register_buffer("var", torch.ones(num_gammas, device=device, dtype=torch.float32))
        self.register_buffer("count", torch.zeros((), device=device, dtype=torch.float32))

    @torch.no_grad()
    def _update_running_stats(self, samples: torch.Tensor) -> None:
        if dist.is_available() and dist.is_initialized():
            m = self.mean.numel()
            stats = torch.cat(
                [
                    samples.sum(0).reshape(-1),
                    (samples * samples).sum(0).reshape(-1),
                    samples.new_tensor([float(samples.shape[0])]),
                ]
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            n = stats[-1]
            sample_mean = stats[:m] / n
            sample_var = stats[m : 2 * m] / n - sample_mean.pow(2)
        else:
            n = float(samples.shape[0])
            sample_mean = samples.mean(dim=0)
            sample_var = samples.var(dim=0, unbiased=False)
        new_count = self.count + n
        ratio = n / new_count
        delta = sample_mean - self.mean
        self.mean.copy_(self.mean + delta * ratio)
        m_a = self.var * (self.count + self.welford_epsilon)
        m_b = sample_var * n
        M2 = m_a + m_b + delta.pow(2) * self.count * ratio
        self.var.copy_(M2 / new_count)
        self.count.copy_(new_count)

    @torch.no_grad()
    def update(self, rewards: torch.Tensor, terminated: torch.Tensor, truncated: torch.Tensor) -> None:
        done = (terminated.bool() & ~truncated.bool()).to(self.G_r.dtype)
        if self.G_r.dim() == 1:
            self.G_r.copy_(self.gamma * (1.0 - done) * self.G_r + rewards.to(self.G_r.dtype))
        else:
            self.G_r.copy_(self.gammas * (1.0 - done)[:, None] * self.G_r + rewards.to(self.G_r.dtype)[:, None])
        g_max_batch = self.G_r.max(dim=0).values
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(g_max_batch, op=dist.ReduceOp.MAX)
        self.G_r_max.copy_(torch.maximum(self.G_r_max, g_max_batch))
        self._update_running_stats(self.G_r)

    def denom(self) -> torch.Tensor:
        """[num_gammas] reward divisors."""
        var_term = torch.sqrt(self.var + self.denom_epsilon)
        floor = self.G_r_max / self.g_max
        return torch.maximum(var_term, floor).to(torch.float32)
