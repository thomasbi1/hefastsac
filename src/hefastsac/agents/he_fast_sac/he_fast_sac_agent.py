# Adapted from holosoma (https://github.com/amazon-far/holosoma), agents/fast_sac/fast_sac_agent.py.
# Modified for HE-FastSAC.
from __future__ import annotations

import copy
import inspect
import itertools
import math
import os
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator

import tqdm
from loguru import logger

from holosoma.agents.base_algo.base_algo import BaseAlgo
from holosoma.agents.callbacks.base_callback import RLEvalCallback
from holosoma.agents.fast_sac.fast_sac_agent import FastSACEnv
from holosoma.agents.fast_sac.fast_sac_utils import EmpiricalNormalization, cpu_state, save_params
from holosoma.envs.base_task.base_task import BaseTask
from holosoma.utils.average_meters import TensorAverageMeterDict
from holosoma.utils.helpers import instantiate
from holosoma.utils.inference_helpers import (
    _OnnxMotionPolicyExporter,
    attach_onnx_metadata,
    export_policy_as_onnx,
    get_command_ranges_from_env,
    get_control_gains_from_config,
    get_urdf_text_from_robot_config,
)
from holosoma.utils.safe_torch_import import (
    F,
    GradScaler,
    TensorboardSummaryWriter,
    TensorDict,
    autocast,
    nn,
    optim,
    torch,
)

from hefastsac.agents.he_fast_sac.he_fast_sac import Actor, Critic
from hefastsac.agents.he_fast_sac.he_fast_sac_utils import (
    GaitPhaseSymmetryUtils,
    HEFastSACLoggingHelper,
    RewardNormalizer,
    SimpleReplayBuffer,
    build_truncated_zeta_cdf,
    group_conditioning,
    noise_repeat_explore,
)
from hefastsac.config_types.algo import HEFastSACConfig, group_grid

torch.set_float32_matmul_precision("high")


class HEFastSACEnv(FastSACEnv):
    """FastSACEnv with async stepping, the env's success flag and resets without randomized episode clocks."""

    def _reset_all(self, random_start_init: bool) -> dict[str, torch.Tensor]:
        # eval rounds reset with random_start_init=False (full-length episodes); holosoma tasks lack the option
        if "random_start_init" in inspect.signature(self._env.reset_all).parameters:
            return self._env.reset_all(random_start_init=random_start_init)
        return self._env.reset_all()

    def reset(self, random_start_init: bool = True) -> torch.Tensor:
        obs_dict = self._reset_all(random_start_init)
        return torch.cat([obs_dict[k] for k in self._actor_obs_keys], dim=1)

    def reset_with_critic_obs(self, random_start_init: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        obs_dict = self._reset_all(random_start_init)
        actor_obs = torch.cat([obs_dict[k] for k in self._actor_obs_keys], dim=1)
        critic_obs = torch.cat([obs_dict[k] for k in self._critic_obs_keys], dim=1)
        return actor_obs, critic_obs

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        return self._postprocess_step(*self._env.step({"actions": actions}))

    def step_async(self, actions: torch.Tensor) -> None:
        self._env.step_async({"actions": actions})

    def step_wait(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        return self._postprocess_step(*self._env.step_wait())

    def _postprocess_step(
        self, obs_dict, rew_buf, reset_buf, info_dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        actor_obs = torch.cat([obs_dict[k] for k in self._actor_obs_keys], dim=1)
        critic_obs = torch.cat([obs_dict[k] for k in self._critic_obs_keys], dim=1)
        if "final_observations" in info_dict:
            final_actor_obs = torch.cat([info_dict["final_observations"][k] for k in self._actor_obs_keys], dim=1)
            final_critic_obs = torch.cat([info_dict["final_observations"][k] for k in self._critic_obs_keys], dim=1)
        else:
            final_actor_obs = actor_obs
            final_critic_obs = critic_obs
        extras = {
            "time_outs": info_dict["time_outs"],
            "observations": {
                "critic": critic_obs,
                "final": {"actor_obs": final_actor_obs, "critic_obs": final_critic_obs},
            },
            "episode": info_dict["episode"],
            "episode_all": info_dict["episode_all"],
            "raw_episode": info_dict.get("raw_episode", {}),
            "raw_episode_all": info_dict.get("raw_episode_all", {}),
            "to_log": info_dict["to_log"],
        }
        if "success" in info_dict:
            extras["success"] = info_dict["success"]
        return actor_obs, rew_buf, reset_buf, extras


class ActorWrapper(nn.Module):
    """Deployment policy: obs normalization and the actor, with one group's conditioning row baked in."""

    def __init__(self, actor: Actor, obs_normalizer: nn.Module | None, group_cond: torch.Tensor | None) -> None:
        super().__init__()
        self.actor = actor
        self.obs_normalizer = obs_normalizer
        self.register_buffer("group_cond", group_cond)

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        normalized_obs = self.obs_normalizer(actor_obs, update=False) if self.obs_normalizer is not None else actor_obs
        group_cond = None if self.group_cond is None else self.group_cond.expand(actor_obs.shape[0], -1)
        return self.actor(normalized_obs, group_cond)[0]


class HEFastSACAgent(BaseAlgo):
    """FastSAC on a grid of groups with their own target entropy and discount (HE-FastSAC).

    Environment i collects data as group i mod K. One actor and one critic are shared by all groups and
    conditioned on the group, and every sampled transition is relabeled to a uniformly random group.
    K == 1 is FastSAC (unconditioned networks, no relabeling).
    """

    config: HEFastSACConfig
    env: HEFastSACEnv  # type: ignore[assignment]

    def __init__(
        self,
        env: BaseTask,
        config: HEFastSACConfig,
        device: str,
        log_dir: str,
        multi_gpu_cfg: dict[str, Any] | None = None,
    ):
        wrapped_env = HEFastSACEnv(env, config.actor_obs_keys, config.critic_obs_keys)
        eval_env = getattr(env, "eval_env", env)
        self._eval_env = (
            wrapped_env if eval_env is env else HEFastSACEnv(eval_env, config.actor_obs_keys, config.critic_obs_keys)
        )

        super().__init__(wrapped_env, config, device, multi_gpu_cfg)  # type: ignore[arg-type]
        self.unwrapped_env = env
        self.log_dir = log_dir
        self.global_step = 0
        self.writer = TensorboardSummaryWriter(log_dir=self.log_dir, flush_secs=10)
        self.logging_helper = HEFastSACLoggingHelper(
            self.writer,
            self.log_dir,
            device=self.device,
            num_envs=self.env.num_envs,
            num_steps_per_env=config.logging_interval,
            num_learning_iterations=config.num_learning_iterations,
            is_main_process=self.is_main_process,
            num_gpus=self.gpu_world_size,
        )
        self.training_metrics = TensorAverageMeterDict()
        self.eval_callbacks: list[RLEvalCallback] = []

    def setup(self) -> None:
        logger.info("Setting up HE-FastSAC")
        if self.is_multi_gpu and self.has_curricula_enabled():
            logger.info(f"Multi-GPU curriculum synchronization enabled across {self.gpu_world_size} GPUs")

        args = self.config
        device = self.device
        env = self.env

        self.groups, self._deploy_group = group_grid(args)
        K = self.num_groups = len(self.groups)
        self.grouped = K > 1
        ratios = [r for r, _ in self.groups]
        gammas = [g for _, g in self.groups]
        self._gamma = gammas[self._deploy_group]
        self._gammas = torch.tensor(gammas, device=device, dtype=torch.float32)
        self._gamma_pows = self._gammas[:, None] ** torch.arange(args.num_steps, device=device, dtype=torch.float32)
        self._gamma_values = sorted(set(gammas))
        self.het_gamma = len(self._gamma_values) > 1
        self._group_gamma_idx = torch.tensor([self._gamma_values.index(g) for g in gammas], device=device)
        # with several gammas, n-step returns are summed per relabeled group from the stored reward window
        self._recompute_nstep_rewards = self.het_gamma and args.num_steps > 1

        self._group_cond: torch.Tensor | None = None
        self._deploy_cond: torch.Tensor | None = None
        if self.grouped:
            if env.num_envs % K != 0:
                logger.info(f"num_envs ({env.num_envs}) is not divisible by the {K} groups: group sizes differ by 1.")
            self._group_ids = torch.arange(env.num_envs, device=device) % K
            self.logging_helper.set_group_ids(self._group_ids, self._deploy_group)
            self._cond_table = group_conditioning(self.groups).to(device)
            self._group_cond = self._cond_table[self._group_ids]
            self._deploy_cond = self._cond_table[self._deploy_group : self._deploy_group + 1]

        algo_obs_dim_dict = self.env.observation_manager.get_obs_dims()
        algo_history_length_dict: Dict[str, int] = {}
        for group_cfg in self.env.observation_manager.cfg.groups.values():
            history_len = getattr(group_cfg, "history_length", 1)
            for term_name in group_cfg.terms:
                algo_history_length_dict[term_name] = history_len

        actor_obs_keys = list(args.actor_obs_keys)
        critic_obs_keys = list(args.critic_obs_keys)
        n_act = self.env.robot_config.actions_dim

        actor_obs_dim = 0
        self.actor_obs_indices: dict[str, dict[str, int]] = {}
        for obs_key in actor_obs_keys:
            obs_size = algo_obs_dim_dict[obs_key] * algo_history_length_dict.get(obs_key, 1)
            self.actor_obs_indices[obs_key] = {
                "start": actor_obs_dim,
                "end": actor_obs_dim + obs_size,
                "size": obs_size,
            }
            actor_obs_dim += obs_size
        self.actor_obs_dim = actor_obs_dim

        critic_obs_dim = 0
        self.critic_obs_indices: dict[str, dict[str, int]] = {}
        for obs_key in critic_obs_keys:
            obs_size = algo_obs_dim_dict[obs_key] * algo_history_length_dict.get(obs_key, 1)
            self.critic_obs_indices[obs_key] = {
                "start": critic_obs_dim,
                "end": critic_obs_dim + obs_size,
                "size": obs_size,
            }
            critic_obs_dim += obs_size

        # bf16 needs no loss scaling, and GradScaler calls graph-break under torch.compile
        self._use_scaler = bool(args.amp and args.amp_dtype == "fp16")
        self.scaler = GradScaler(enabled=self._use_scaler)

        self.obs_normalization = args.obs_normalization
        if args.obs_normalization:
            self.obs_normalizer: nn.Module = EmpiricalNormalization(shape=actor_obs_dim, device=device)
            self.critic_obs_normalizer: nn.Module = EmpiricalNormalization(shape=critic_obs_dim, device=device)
        else:
            self.obs_normalizer = nn.Identity()
            self.critic_obs_normalizer = nn.Identity()

        action_scale = env._action_boundaries if args.use_tanh else torch.ones(n_act, device=device)
        action_bias = torch.zeros(n_act, device=device)

        self.reward_normalizer: RewardNormalizer | None = None
        if args.use_reward_normalization:
            self.reward_normalizer = RewardNormalizer(
                num_envs=env.num_envs, gammas=self._gamma_values, g_max=args.v_max, device=device
            )

        cond_dim = self._cond_table.shape[1] if self.grouped else 0
        self.actor = Actor(
            obs_indices=self.actor_obs_indices,
            obs_keys=actor_obs_keys,
            n_act=n_act,
            num_envs=env.num_envs,
            device=device,
            hidden_dim=args.actor_hidden_dim,
            log_std_max=args.log_std_max,
            log_std_min=args.log_std_min,
            use_tanh=args.use_tanh,
            use_layer_norm=args.use_layer_norm,
            action_scale=action_scale,
            action_bias=action_bias,
            cond_dim=cond_dim,
        )
        qnet_kwargs = dict(
            obs_indices=self.critic_obs_indices,
            obs_keys=critic_obs_keys,
            n_act=n_act,
            num_atoms=args.num_atoms,
            v_min=args.v_min,
            v_max=args.v_max,
            hidden_dim=args.critic_hidden_dim,
            device=device,
            use_layer_norm=args.use_layer_norm,
            num_q_networks=args.num_q_networks,
            cond_dim=cond_dim,
        )
        self.qnet = Critic(**qnet_kwargs)
        self.qnet_target = Critic(**qnet_kwargs)
        self.qnet_target.load_state_dict(self.qnet.state_dict())
        # parameter lists for the in-graph gradient clip (module.parameters() graph-breaks under compile)
        self._qnet_params = list(self.qnet.parameters())
        self._actor_params = list(self.actor.parameters())

        print(self.actor)
        print(self.qnet)

        self.log_alpha = nn.Parameter(torch.full((K,), math.log(args.alpha_init), device=device))
        self.target_entropy = -n_act * torch.tensor(ratios, device=device)

        self.q_optimizer = optim.AdamW(
            list(self.qnet.parameters()),
            lr=args.critic_learning_rate,
            weight_decay=args.weight_decay,
            fused=True,
            betas=(0.9, 0.95),
        )
        self.actor_optimizer = optim.AdamW(
            list(self.actor.parameters()),
            lr=args.actor_learning_rate,
            weight_decay=args.weight_decay,
            fused=True,
            betas=(0.9, 0.95),
        )
        self.alpha_optimizer = optim.AdamW([self.log_alpha], lr=args.alpha_learning_rate, fused=True, betas=(0.9, 0.95))

        logger.info(f"actor_obs_dim: {actor_obs_dim}, critic_obs_dim: {critic_obs_dim}, num_groups: {K}")

        self.rb = SimpleReplayBuffer(
            n_env=env.num_envs,
            buffer_size=max(1, args.buffer_size // env.num_envs),  # buffer_size is the total over all envs
            n_obs=actor_obs_dim,
            n_act=n_act,
            n_critic_obs=critic_obs_dim,
            n_steps=args.num_steps,
            gamma=self._gamma,
            device=device,
            share_critic_storage=actor_obs_keys == critic_obs_keys,
            store_reward_window=self._recompute_nstep_rewards,
        )

        self.noise_repeat = args.actor_noise_zeta_max > 1
        if self.noise_repeat:
            self._zeta_cdf = build_truncated_zeta_cdf(args.actor_noise_zeta_mu, args.actor_noise_zeta_max, device)
            # count == 0 draws fresh noise at the first step
            self._nr_noise = torch.zeros(env.num_envs, n_act, device=device)
            self._nr_count = torch.zeros((), dtype=torch.int32, device=device)
            self._nr_n = torch.ones((), dtype=torch.int32, device=device)

        if args.use_symmetry:
            self.symmetry_utils = GaitPhaseSymmetryUtils(env._env)

        if self.is_multi_gpu:
            self._synchronize_model_parameters()

    def _synchronize_model_parameters(self) -> None:
        """Broadcast the initial actor, critic and alpha parameters from rank 0."""
        for param in itertools.chain(self.actor.parameters(), self.qnet.parameters()):
            torch.distributed.broadcast(param.data, src=0)
        torch.distributed.broadcast(self.log_alpha.data, src=0)
        self.qnet_target.load_state_dict(self.qnet.state_dict())
        logger.info(f"Synchronized model parameters across {self.gpu_world_size} GPUs")

    def _all_reduce_model_grads(self, model: nn.Module) -> None:
        """Average the gradients across GPUs with a single all_reduce on the flattened gradients."""
        if not self.is_multi_gpu:
            return
        grads = [p.grad.view(-1) for p in model.parameters() if p.grad is not None]
        if not grads:
            return
        flat = torch.cat(grads)
        torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM)
        flat /= self.gpu_world_size
        offset = 0
        for p in model.parameters():
            if p.grad is not None:
                n = p.numel()
                p.grad.copy_(flat[offset : offset + n].view_as(p.grad))
                offset += n

    @contextmanager
    def _maybe_amp(self) -> Iterator[None]:
        amp_dtype = torch.bfloat16 if self.config.amp_dtype == "bf16" else torch.float16
        with autocast(device_type="cuda", dtype=amp_dtype, enabled=self.config.amp):
            yield

    def _act(self, obs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Rollout actions; the noise-repeat state is returned rather than updated in place (cudagraph-safe)."""
        with self._maybe_amp():
            norm_obs = self.obs_normalizer(obs, update=False)
            if self.noise_repeat:
                return noise_repeat_explore(
                    self.actor, norm_obs, self._nr_noise, self._nr_count, self._nr_n, self._zeta_cdf, self._group_cond
                )
            return (self.actor.explore(norm_obs, self._group_cond),)

    @staticmethod
    def _clip_grads_foreach(params: list[nn.Parameter], max_norm: float) -> torch.Tensor:
        """clip_grad_norm_ with foreach ops and no graph break, so it is captured with the update."""
        grads = [p.grad for p in params]
        total_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        coef = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
        torch._foreach_mul_(grads, coef)
        return total_norm

    def _update_main(self, data: TensorDict, reward_denom: torch.Tensor) -> torch.Tensor:
        """Critic and alpha update; reward_denom[g] is group g's reward divisor."""
        args = self.config
        device = self.device
        scaler = self.scaler
        actor = self.actor
        qnet = self.qnet
        qnet_target = self.qnet_target
        q_optimizer = self.q_optimizer
        alpha_optimizer = self.alpha_optimizer

        with self._maybe_amp():
            next_observations = data["next"]["observations"]
            critic_observations = data["critic_observations"]
            next_critic_observations = data["next"]["critic_observations"]
            actions = data["actions"]
            dones = data["next"]["dones"].bool()
            truncations = data["next"]["truncations"].bool()
            bootstrap = (truncations | ~dones).float()

            group_cond = None
            if self.grouped:
                g_eff = data["group_ids_eff"]
                group_cond = self._cond_table[g_eff]
                alpha = self.log_alpha.exp()[g_eff]
                rewards = data["next"]["rewards"] / reward_denom[g_eff]
            else:
                alpha = self.log_alpha.exp()
                rewards = data["next"]["rewards"] / reward_denom

            with torch.no_grad():
                next_state_actions, next_state_log_probs = actor.get_actions_and_log_probs(
                    next_observations, group_cond
                )
                if self.het_gamma:
                    discount = self._gammas[g_eff] ** data["next"]["effective_n_steps"]
                else:
                    discount = self._gamma ** data["next"]["effective_n_steps"]
                target_distributions = qnet_target.projection(
                    next_critic_observations,
                    next_state_actions,
                    rewards - discount * bootstrap * alpha * next_state_log_probs,
                    bootstrap,
                    discount,
                    group_cond,
                )
                target_values = qnet_target.get_value(target_distributions)
                target_value_max = target_values.max()
                target_value_min = target_values.min()

            q_outputs = qnet(critic_observations, actions, group_cond)
            critic_log_probs = F.log_softmax(q_outputs, dim=-1)
            critic_losses = -torch.sum(target_distributions * critic_log_probs, dim=-1)
            qf_loss = critic_losses.mean(dim=1).sum(dim=0)

        q_optimizer.zero_grad(set_to_none=True)
        if self._use_scaler:
            scaler.scale(qf_loss).backward()
        else:
            qf_loss.backward()
        if self.is_multi_gpu:
            self._all_reduce_model_grads(qnet)
        if self._use_scaler:
            scaler.unscale_(q_optimizer)
        if args.max_grad_norm > 0:
            critic_grad_norm = self._clip_grads_foreach(self._qnet_params, args.max_grad_norm)
        else:
            critic_grad_norm = torch.tensor(0.0, device=device)
        if self._use_scaler:
            scaler.step(q_optimizer)
            scaler.update()
        else:
            q_optimizer.step()

        alpha_loss = torch.tensor(0.0, device=device)
        if args.use_autotune:
            alpha_optimizer.zero_grad(set_to_none=True)
            with self._maybe_amp():
                log_probs = next_state_log_probs.detach().to(torch.float32)
                if self.grouped:
                    # each group's alpha tracks its own target entropy, from that group's samples in the batch
                    sum_pg = torch.zeros(self.num_groups, device=device).scatter_add_(0, g_eff, log_probs)
                    cnt_pg = torch.zeros(self.num_groups, device=device).scatter_add_(
                        0, g_eff, torch.ones_like(log_probs)
                    )
                    present = cnt_pg > 0
                    mean_log_p_pg = sum_pg / cnt_pg.clamp_min(1.0)
                    alpha_loss = (
                        -self.log_alpha.exp() * (mean_log_p_pg + self.target_entropy) * present.to(self.log_alpha.dtype)
                    ).sum()
                else:
                    alpha_loss = (-self.log_alpha.exp() * (log_probs + self.target_entropy)).mean()
            if self._use_scaler:
                scaler.scale(alpha_loss).backward()
            else:
                alpha_loss.backward()
            if self.is_multi_gpu and self.log_alpha.grad is not None:
                torch.distributed.all_reduce(self.log_alpha.grad.data, op=torch.distributed.ReduceOp.SUM)
                self.log_alpha.grad.data.copy_(self.log_alpha.grad.data / self.gpu_world_size)
            if self._use_scaler:
                scaler.unscale_(alpha_optimizer)
                scaler.step(alpha_optimizer)
                scaler.update()
            else:
                alpha_optimizer.step()

        return torch.stack(
            [
                rewards.mean(),
                critic_grad_norm.detach(),
                qf_loss.detach(),
                target_value_max.detach(),
                target_value_min.detach(),
                alpha_loss.detach(),
            ]
        )

    def _update_pol(self, data: TensorDict) -> torch.Tensor:
        actor = self.actor
        qnet = self.qnet
        actor_optimizer = self.actor_optimizer
        scaler = self.scaler
        args = self.config
        device = self.device

        with self._maybe_amp():
            observations = data["observations"]
            critic_observations = data["critic_observations"]
            group_cond = None
            if self.grouped:
                g_eff = data["group_ids_eff"]
                group_cond = self._cond_table[g_eff]
            actions, log_probs = actor.get_actions_and_log_probs(observations, group_cond)
            with torch.no_grad():  # a second forward pass, for logging action_std only
                _, _, log_std = actor(observations, group_cond)
            q_outputs = qnet(critic_observations, actions, group_cond)
            alpha = (self.log_alpha.exp()[g_eff] if self.grouped else self.log_alpha.exp()).detach()
            action_std = log_std.exp().mean()
            policy_entropy = -log_probs.mean()
            q_probs = F.softmax(q_outputs, dim=-1)
            q_values = qnet.get_value(q_probs)
            qf_value = q_values.amin(dim=0)  # clipped double-Q
            actor_loss = (alpha * log_probs - qf_value).mean()

        # update_main's critic grads are outputs of an earlier cudagraph step: drop them, don't accumulate into them
        self.q_optimizer.zero_grad(set_to_none=True)
        actor_optimizer.zero_grad(set_to_none=True)
        if self._use_scaler:
            scaler.scale(actor_loss).backward()
        else:
            actor_loss.backward()
        if self.is_multi_gpu:
            self._all_reduce_model_grads(actor)
        if self._use_scaler:
            scaler.unscale_(actor_optimizer)
        if args.max_grad_norm > 0:
            actor_grad_norm = self._clip_grads_foreach(self._actor_params, args.max_grad_norm)
        else:
            actor_grad_norm = torch.tensor(0.0, device=device)
        if self._use_scaler:
            scaler.step(actor_optimizer)
            scaler.update()
        else:
            actor_optimizer.step()

        return torch.stack(
            [
                actor_grad_norm.detach(),
                actor_loss.detach(),
                policy_entropy.detach(),
                action_std.detach(),
            ]
        )

    def _sample_and_prepare_batches(
        self,
        batch_size: int,
        num_updates: int,
        normalize_obs: Callable[..., torch.Tensor],
        normalize_critic_obs: Callable[..., torch.Tensor],
    ) -> list[TensorDict]:
        """Sample and normalize the data of all num_updates updates at once, then split it."""
        large_data = self.rb.sample(batch_size * num_updates)
        samples_per_update = batch_size * self.env.num_envs

        if self.config.use_symmetry:
            samples_per_update *= 2
            aug: Dict[str, Any] = {"next": {}}
            aug["observations"] = self.symmetry_utils.augment_observations(
                obs=large_data["observations"], env=self.env, obs_list=self.config.actor_obs_keys
            )
            aug["actions"] = self.symmetry_utils.augment_actions(actions=large_data["actions"])
            aug["next"]["observations"] = self.symmetry_utils.augment_observations(
                obs=large_data["next"]["observations"], env=self.env, obs_list=self.config.actor_obs_keys
            )
            aug["critic_observations"] = self.symmetry_utils.augment_observations(
                obs=large_data["critic_observations"], env=self.env, obs_list=self.config.critic_obs_keys
            )
            aug["next"]["critic_observations"] = self.symmetry_utils.augment_observations(
                obs=large_data["next"]["critic_observations"], env=self.env, obs_list=self.config.critic_obs_keys
            )
            num_aug = int(aug["observations"].shape[0] / large_data["next"]["rewards"].shape[0])
            aug["next"]["rewards"] = large_data["next"]["rewards"].repeat(num_aug)
            aug["next"]["dones"] = large_data["next"]["dones"].repeat(num_aug)
            aug["next"]["truncations"] = large_data["next"]["truncations"].repeat(num_aug)
            aug["next"]["effective_n_steps"] = large_data["next"]["effective_n_steps"].repeat(num_aug)
            if self._recompute_nstep_rewards:
                aug["next"]["masked_rewards"] = large_data["next"]["masked_rewards"].repeat(num_aug, 1)
            large_data = aug

        large_data["observations"] = normalize_obs(large_data["observations"])
        large_data["next"]["observations"] = normalize_obs(large_data["next"]["observations"])
        large_data["critic_observations"] = normalize_critic_obs(large_data["critic_observations"])
        large_data["next"]["critic_observations"] = normalize_critic_obs(large_data["next"]["critic_observations"])

        if self.grouped:
            # the sampled layout is env-major (and so group-major): shuffle so every update mixes all envs
            perm = torch.randperm(samples_per_update * num_updates, device=self.device)
            for k in ("observations", "actions", "critic_observations"):
                large_data[k] = large_data[k][perm]
            for k in list(large_data["next"].keys()):
                large_data["next"][k] = large_data["next"][k][perm]

        prepared_batches = []
        for i in range(num_updates):
            sl = slice(i * samples_per_update, (i + 1) * samples_per_update)
            batch_data = TensorDict(
                {
                    "observations": large_data["observations"][sl],
                    "actions": large_data["actions"][sl],
                    "next": {
                        "rewards": large_data["next"]["rewards"][sl],
                        "dones": large_data["next"]["dones"][sl],
                        "truncations": large_data["next"]["truncations"][sl],
                        "observations": large_data["next"]["observations"][sl],
                        "effective_n_steps": large_data["next"]["effective_n_steps"][sl],
                    },
                    "critic_observations": large_data["critic_observations"][sl],
                },
                batch_size=samples_per_update,
            )
            batch_data["next"]["critic_observations"] = large_data["next"]["critic_observations"][sl]
            if self.grouped:
                g_eff = torch.randint(0, self.num_groups, (samples_per_update,), device=self.device)
                batch_data["group_ids_eff"] = g_eff
                if self._recompute_nstep_rewards:
                    window = large_data["next"]["masked_rewards"][sl]
                    batch_data["next"]["rewards"] = (window * self._gamma_pows[g_eff]).sum(-1)
            prepared_batches.append(batch_data)
        return prepared_batches

    def _ingest_transition(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        step_result: tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Add one env step to the statistics and the replay buffer; returns (next_obs, next_critic_obs, rewards)."""
        device = self.device
        next_obs, rewards, dones, infos = step_result
        truncations = infos["time_outs"]

        if self.reward_normalizer is not None:
            self.reward_normalizer.update(
                torch.as_tensor(rewards, device=device, dtype=torch.float32),
                torch.as_tensor(dones, device=device).bool(),
                torch.as_tensor(truncations, device=device).bool(),
            )
        self.logging_helper.update_episode_stats(rewards, dones, infos)

        next_critic_obs = infos["observations"]["critic"]
        true_next_obs = torch.where(truncations[:, None] > 0, infos["observations"]["final"]["actor_obs"], next_obs)
        true_next_critic_obs = torch.where(
            truncations[:, None] > 0, infos["observations"]["final"]["critic_obs"], next_critic_obs
        )
        transition = TensorDict(
            {
                "observations": obs,
                "actions": torch.as_tensor(actions, device=device, dtype=torch.float),
                "next": {
                    "observations": true_next_obs,
                    "rewards": torch.as_tensor(rewards, device=device, dtype=torch.float),
                    "truncations": truncations.long(),
                    "dones": dones.long(),
                },
            },
            batch_size=(self.env.num_envs,),
            device=device,
        )
        transition["critic_observations"] = critic_obs
        transition["next"]["critic_observations"] = true_next_critic_obs
        self.rb.extend(transition)
        return next_obs, next_critic_obs, rewards

    def learn(self) -> None:
        args = self.config
        device = self.device
        if args.compile:
            update_main = torch.compile(self._update_main, mode=args.compile_mode)
            update_pol = torch.compile(self._update_pol, mode=args.compile_mode)
            normalize_obs = torch.compile(self.obs_normalizer.forward)
            normalize_critic_obs = torch.compile(self.critic_obs_normalizer.forward)
            act = torch.compile(self._act, mode=args.compile_mode)
        else:
            update_main = self._update_main
            update_pol = self._update_pol
            normalize_obs = self.obs_normalizer.forward
            normalize_critic_obs = self.critic_obs_normalizer.forward
            act = self._act
        qnet = self.qnet
        qnet_target = self.qnet_target
        env = self.env

        use_async_step = args.async_env_step
        if use_async_step and not hasattr(self.unwrapped_env, "step_async"):
            logger.warning("async_env_step=True but the env has no step_async/step_wait; stepping serially.")
            use_async_step = False

        obs, critic_obs = env.reset_with_critic_obs()
        critic_obs = torch.as_tensor(critic_obs, device=device, dtype=torch.float)

        policy_entropy = torch.tensor(0.0, device=device)
        action_std = torch.tensor(0.0, device=device)
        actor_loss = torch.tensor(0.0, device=device)
        actor_grad_norm = torch.tensor(0.0, device=device)
        pbar = tqdm.tqdm(total=args.num_learning_iterations, initial=self.global_step)

        while self.global_step <= args.num_learning_iterations:
            if self.is_multi_gpu:
                self._synchronize_curriculum_metrics()

            if args.compile:
                torch.compiler.cudagraph_mark_step_begin()

            with self.logging_helper.record_collection_time():
                if args.eval_interval > 0 and self.global_step % args.eval_interval == 0:
                    if self._eval_env is self.env:
                        self._clear_eval_in_flight()
                    self.logging_helper.log_eval(self._run_eval_round(self._eval_env, normalize_obs), self.global_step)
                    if self._eval_env is self.env:
                        obs, critic_obs = self.env.reset_with_critic_obs()
                        critic_obs = torch.as_tensor(critic_obs, device=device, dtype=torch.float)

                with torch.no_grad():
                    # compiled outputs live in cudagraph buffers that the next call overwrites
                    actions, *noise_repeat_state = (t.clone() for t in act(obs))
                if self.noise_repeat:
                    self._nr_noise, self._nr_count, self._nr_n = noise_repeat_state

                if use_async_step:
                    # the envs step while the updates below run; the result is ingested after them
                    env.step_async(actions.float())
                else:
                    obs, critic_obs, rewards = self._ingest_transition(
                        obs, critic_obs, actions, env.step(actions.float())
                    )

            # args.batch_size is the global batch size
            batch_size = max(args.batch_size // env.num_envs // self.gpu_world_size, 1)
            if self.global_step > args.learning_starts:
                with self.logging_helper.record_learn_time():
                    prepared_batches = self._sample_and_prepare_batches(
                        batch_size, args.num_updates, normalize_obs, normalize_critic_obs
                    )
                    if self.reward_normalizer is not None:
                        gamma_denom = self.reward_normalizer.denom()
                        reward_denom = gamma_denom[self._group_gamma_idx]
                    else:
                        reward_denom = torch.ones(self.num_groups, device=device)
                    if self.grouped:
                        partition_order = torch.randperm(len(prepared_batches), device=device).tolist()
                    else:
                        partition_order = list(range(len(prepared_batches)))
                    for i, partition_idx in enumerate(partition_order):
                        data = prepared_batches[partition_idx]
                        # a new cudagraph step per update call, so each update function replays a single graph
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        main_stats = update_main(data, reward_denom).clone()
                        (
                            buffer_rewards,
                            critic_grad_norm,
                            qf_loss,
                            qf_max,
                            qf_min,
                            alpha_loss,
                        ) = main_stats.unbind(0)
                        if args.num_updates > 1:
                            do_pol = i % args.policy_frequency == 1
                        else:
                            do_pol = self.global_step % args.policy_frequency == 0
                        if do_pol:
                            if args.compile:
                                torch.compiler.cudagraph_mark_step_begin()
                            pol_stats = update_pol(data).clone()
                            actor_grad_norm, actor_loss, policy_entropy, action_std = pol_stats.unbind(0)

                        current_metrics = {
                            "actor_loss": actor_loss,
                            "qf_loss": qf_loss,
                            "qf_max": qf_max,
                            "qf_min": qf_min,
                            "actor_grad_norm": actor_grad_norm,
                            "critic_grad_norm": critic_grad_norm,
                            "buffer_rewards": buffer_rewards,
                            "alpha_loss": alpha_loss,
                            "alpha_value": self.log_alpha.exp().detach().mean(),
                            "policy_entropy": policy_entropy,
                            "action_std": action_std,
                        }
                        self.training_metrics.add(current_metrics)

                        with torch.no_grad():
                            src_ps = [p.data for p in qnet.parameters()]
                            tgt_ps = [p.data for p in qnet_target.parameters()]
                            torch._foreach_mul_(tgt_ps, 1.0 - args.tau)
                            torch._foreach_add_(tgt_ps, src_ps, alpha=args.tau)

            if use_async_step:
                with self.logging_helper.record_collection_time():
                    obs, critic_obs, rewards = self._ingest_transition(obs, critic_obs, actions, env.step_wait())

            if self.global_step > args.learning_starts and self.global_step % args.logging_interval == 0:
                with torch.no_grad():
                    accumulated_metrics = self.training_metrics.mean_and_clear()
                    loss_dict: dict[str, float] = {}
                    for key, value in accumulated_metrics.items():
                        loss_dict[key] = value.item() if isinstance(value, torch.Tensor) else float(value)
                    loss_dict["env_rewards"] = rewards.mean().item()
                    group_dict: dict[str, float] = {}
                    if self.grouped:
                        for g, alpha in enumerate(self.log_alpha.exp().tolist()):
                            group_dict[f"alpha_value/group_{g}"] = alpha
                    if self.reward_normalizer is not None:
                        loss_dict["reward_denom"] = reward_denom[self._deploy_group].item()
                        if self.het_gamma:
                            for gamma, denom in zip(self._gamma_values, gamma_denom.tolist()):
                                group_dict[f"reward_denom/gamma_{gamma:g}"] = denom

                self.logging_helper.post_epoch_logging(
                    it=self.global_step, loss_dict=loss_dict, extra_log_dicts={}, group_dict=group_dict
                )

            # also at iteration 0, to keep the initial policy
            if args.save_interval > 0 and self.global_step % args.save_interval == 0 and self.is_main_process:
                logger.info(f"Saving model at global step {self.global_step}")
                self.save(os.path.join(self.log_dir, f"model_{self.global_step:07d}.pt"))
                self.export(onnx_file_path=os.path.join(self.log_dir, f"model_{self.global_step:07d}.onnx"))

            # stop before the increment, so that the final checkpoint is at exactly num_learning_iterations
            if self.global_step >= args.num_learning_iterations:
                break
            self.global_step += 1
            pbar.update(1)

        if self.is_main_process:
            self.save(os.path.join(self.log_dir, f"model_{self.global_step:07d}.pt"))
            self.export(onnx_file_path=os.path.join(self.log_dir, f"model_{self.global_step:07d}.onnx"))

    def load(self, ckpt_path: str | None) -> None:
        if not ckpt_path:
            return
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor_state_dict"])
        self.qnet.load_state_dict(ckpt["qnet_state_dict"])
        self.obs_normalizer.load_state_dict(ckpt["obs_normalizer_state"])
        self.critic_obs_normalizer.load_state_dict(ckpt["critic_obs_normalizer_state"])
        reward_normalizer_state = ckpt.get("reward_normalizer_state")
        if reward_normalizer_state is not None and self.reward_normalizer is not None:
            # the running returns G_r are per env: keep fresh ones when the env count differs (e.g. evaluation)
            if reward_normalizer_state["G_r"].shape != self.reward_normalizer.G_r.shape:
                reward_normalizer_state = {**reward_normalizer_state, "G_r": self.reward_normalizer.G_r}
            self.reward_normalizer.load_state_dict(reward_normalizer_state)
        self.qnet_target.load_state_dict(ckpt["qnet_target_state_dict"])
        self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer_state_dict"])
        self.q_optimizer.load_state_dict(ckpt["q_optimizer_state_dict"])
        self.alpha_optimizer.load_state_dict(ckpt["alpha_optimizer_state_dict"])
        self.scaler.load_state_dict(ckpt["grad_scaler_state_dict"])
        self.global_step = ckpt["global_step"]
        self._restore_env_state(ckpt.get("env_state"))

    def save(self, path: str) -> None:  # type: ignore[override]
        def save_fn(save_dict: dict[str, Any], save_path: str) -> None:
            normalizer = self.reward_normalizer
            save_dict["reward_normalizer_state"] = (
                cpu_state(normalizer.state_dict()) if normalizer is not None else None
            )
            self.logging_helper.save_checkpoint_artifact(save_dict, save_path)

        env_state = self._collect_env_state()
        save_params(
            self.global_step,
            self.actor,
            self.qnet,
            self.qnet_target,
            self.log_alpha,
            self.obs_normalizer,
            self.critic_obs_normalizer,
            self.actor_optimizer,
            self.q_optimizer,
            self.alpha_optimizer,
            self.scaler,
            self.config,
            path,
            save_fn=save_fn,
            env_state=env_state or None,
            metadata=self._checkpoint_metadata(iteration=self.global_step),
        )

    def get_inference_policy(self, device: str | None = None) -> Callable[[dict[str, torch.Tensor]], torch.Tensor]:
        device = device or self.device
        policy = self.actor.to(device)
        obs_normalizer = self.obs_normalizer.to(device)
        policy.eval()
        obs_normalizer.eval()
        deploy_cond = None if self._deploy_cond is None else self._deploy_cond.to(device)

        def policy_fn(obs: dict[str, torch.Tensor]) -> torch.Tensor:
            actor_obs = obs["actor_obs"]
            normalized_obs = obs_normalizer(actor_obs, update=False) if self.obs_normalization else actor_obs
            group_cond = None if deploy_cond is None else deploy_cond.expand(actor_obs.shape[0], -1)
            return policy(normalized_obs, group_cond)[0]

        return policy_fn

    def _actor_onnx_wrapper(self, group: int) -> ActorWrapper:
        obs_normalizer = copy.deepcopy(self.obs_normalizer).to("cpu") if self.obs_normalization else None
        group_cond = self._cond_table[group : group + 1].cpu() if self.grouped else None
        return ActorWrapper(copy.deepcopy(self.actor).to("cpu"), obs_normalizer, group_cond)

    def export(self, onnx_file_path: str) -> None:
        """Export the deploy group's policy as ONNX; with export_all_groups also each group g to `*_g{g}.onnx`."""
        was_training = self.actor.training
        self.actor.eval()
        if self.obs_normalization:
            self.obs_normalizer.eval()

        kp_list, kd_list = get_control_gains_from_config(self.env.robot_config)
        cmd_ranges = get_command_ranges_from_env(self.unwrapped_env)
        action_scales = getattr(self.unwrapped_env, "action_scales", None)
        if action_scales is None:
            action_scale_metadata: float | list[float] = float(self.env.robot_config.control.action_scale)
        else:
            action_scale_metadata = action_scales.detach().cpu().tolist()
        urdf_file_path, urdf_str = get_urdf_text_from_robot_config(self.env.robot_config)
        observation_manager = self.unwrapped_env.observation_manager
        metadata = {
            "dof_names": self.env.robot_config.dof_names,
            "kp": kp_list,
            "kd": kd_list,
            "action_scale": action_scale_metadata,
            "command_ranges": cmd_ranges,
            "robot_urdf": urdf_str,
            "robot_urdf_path": urdf_file_path,
            "observation_layout": observation_manager.get_observation_layout(self.config.actor_obs_keys),
            "observation_clip": observation_manager.cfg.clip_observations,
        }
        metadata.update(self._checkpoint_metadata(iteration=self.global_step))

        exports = [(onnx_file_path, self._deploy_group)]
        if self.config.export_all_groups:
            root, ext = os.path.splitext(onnx_file_path)
            exports += [(f"{root}_g{g}{ext}", g) for g in range(self.num_groups)]
        motion_command = self.unwrapped_env.command_manager.get_state("motion_command")
        for path, group in exports:
            wrapper = self._actor_onnx_wrapper(group)
            if motion_command is not None:
                exporter = _OnnxMotionPolicyExporter(motion_command, wrapper, self.device)
                # holosoma takes the input width from the first Linear layer, which also reads the group conditioning
                exporter.input_dim = self.actor_obs_dim
                exporter.export(path)
            else:
                export_policy_as_onnx(
                    wrapper=wrapper,
                    onnx_file_path=path,
                    example_obs_dict={"actor_obs": torch.zeros(1, self.actor_obs_dim, device="cpu")},
                )
            ratio, gamma = self.groups[group]
            attach_onnx_metadata(
                onnx_path=path,
                metadata={**metadata, "policy_group": group, "target_entropy_ratio": ratio, "gamma": gamma},
            )
            self.logging_helper.save_to_wandb(path)

        if was_training:
            self.actor.train()
            if self.obs_normalization:
                self.obs_normalizer.train()

    @torch.no_grad()
    def evaluate_policy(self, max_eval_steps: int | None = None) -> None:
        """Run the deploy group's policy for the eval callbacks."""
        self._create_eval_callbacks()
        self._pre_evaluate_policy()

        obs = self.env.reset()
        group_cond = None if self._deploy_cond is None else self._deploy_cond.expand(self.env.num_envs, -1)

        for step in itertools.islice(itertools.count(), max_eval_steps):
            normalized_obs = self.obs_normalizer(obs, update=False) if self.obs_normalization else obs
            actions = self.actor(normalized_obs, group_cond)[0]

            actor_state = {"step": step, "actions": actions, "obs": obs}
            actor_state = self._pre_eval_env_step(actor_state)

            obs, _, _, _ = self.env.step(actor_state["actions"])
            actor_state["obs"] = obs
            actor_state = self._post_eval_env_step(actor_state)

        self._post_evaluate_policy()

    def _create_eval_callbacks(self) -> None:
        if self.config.eval_callbacks is not None:
            for cb_name in self.config.eval_callbacks:
                self.eval_callbacks.append(instantiate(self.config.eval_callbacks[cb_name], training_loop=self))

    def _pre_evaluate_policy(self) -> None:
        self.env.set_is_evaluating()
        for c in self.eval_callbacks:
            c.on_pre_evaluate_policy()

    def _pre_eval_env_step(self, actor_state: dict[str, Any]) -> dict[str, Any]:
        for c in self.eval_callbacks:
            actor_state = c.on_pre_eval_env_step(actor_state)
        return actor_state

    def _post_eval_env_step(self, actor_state: dict[str, Any]) -> dict[str, Any]:
        for c in self.eval_callbacks:
            actor_state = c.on_post_eval_env_step(actor_state)
        return actor_state

    def _post_evaluate_policy(self) -> None:
        for c in self.eval_callbacks:
            c.on_post_evaluate_policy()

    def _clear_eval_in_flight(self) -> None:
        """Drop the partial episodes of the training envs before an eval round resets them."""
        self.logging_helper.reset_in_flight_episodes()
        if self.reward_normalizer is not None:
            self.reward_normalizer.G_r.zero_()

    def _eval_round_body(
        self, env: HEFastSACEnv, normalize_obs: Callable[..., torch.Tensor], group_cond: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """One deterministic episode per env; returns (returns, lengths, success_once, success_at_end, has_success)."""
        device = self.device
        num_envs = env.num_envs
        obs = env.reset(random_start_init=False)
        returns = torch.zeros(num_envs, device=device)
        lengths = torch.zeros(num_envs, device=device)
        done_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        success_once = torch.zeros(num_envs, dtype=torch.bool, device=device)
        success_at_end = torch.zeros(num_envs, dtype=torch.bool, device=device)
        has_success = False
        cap = 2 * int(env.max_episode_length)
        for _ in range(cap):
            with torch.no_grad(), self._maybe_amp():
                norm_obs = normalize_obs(obs, update=False)
                actions = self.actor.explore(norm_obs, group_cond, deterministic=True)
            next_obs, rewards, dones, extras = env.step(actions.float())
            rewards = torch.as_tensor(rewards, device=device, dtype=torch.float)
            dones_b = torch.as_tensor(dones, device=device).bool()
            not_yet_done = ~done_mask
            returns = returns + rewards * not_yet_done.to(returns.dtype)
            lengths = lengths + not_yet_done.to(lengths.dtype)
            succ = extras.get("success")
            if succ is not None:
                has_success = True
                succ_b = torch.as_tensor(succ, device=device).bool().view(-1)
                newly_done = dones_b & not_yet_done
                success_once = success_once | (succ_b & not_yet_done)
                success_at_end = torch.where(newly_done, succ_b, success_at_end)
            done_mask = done_mask | dones_b
            if done_mask.all():
                break
            obs = next_obs
        else:
            raise RuntimeError(f"eval round exceeded {cap} steps without all envs done; check the env's time limit.")
        return returns, lengths, success_once, success_at_end, has_success

    @staticmethod
    def _eval_metrics(returns, lengths, success_once, success_at_end, has_success, suffix="") -> dict[str, float]:
        metrics = {
            f"return_mean{suffix}": returns.mean().item(),
            f"episode_length{suffix}": lengths.mean().item(),
        }
        if has_success:
            metrics[f"success_once{suffix}"] = success_once.float().mean().item()
            metrics[f"success_at_end{suffix}"] = success_at_end.float().mean().item()
        return metrics

    def eval_round(self) -> dict[str, float]:
        """One deterministic eval round on the eval envs."""
        return self._run_eval_round(self._eval_env, self.obs_normalizer.forward)

    def _run_eval_round(self, env: HEFastSACEnv, normalize_obs: Callable[..., torch.Tensor]) -> dict[str, float]:
        if not (self.grouped and self.config.eval_all_groups):
            group_cond = None if self._deploy_cond is None else self._deploy_cond.expand(env.num_envs, -1)
            return self._eval_metrics(*self._eval_round_body(env, normalize_obs, group_cond))

        group_ids = torch.arange(env.num_envs, device=self.device) % self.num_groups
        returns, lengths, so, se, hs = self._eval_round_body(env, normalize_obs, self._cond_table[group_ids])
        metrics: dict[str, float] = {}
        for g in range(self.num_groups):
            mask = group_ids == g
            if mask.any():
                metrics.update(
                    self._eval_metrics(returns[mask], lengths[mask], so[mask], se[mask], hs, suffix=f"/group_{g}")
                )
        # the headline metrics are the deploy group's
        mask = group_ids == self._deploy_group
        if mask.any():
            metrics.update(self._eval_metrics(returns[mask], lengths[mask], so[mask], se[mask], hs))
        return metrics
