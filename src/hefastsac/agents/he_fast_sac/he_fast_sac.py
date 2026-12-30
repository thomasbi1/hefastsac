# Adapted from holosoma (https://github.com/amazon-far/holosoma), agents/fast_sac/fast_sac.py. Modified for HE-FastSAC.
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class Actor(nn.Module):
    """FastSAC actor; with cond_dim > 0 its input also carries the sample's group-conditioning row."""

    def __init__(
        self,
        obs_indices: dict[str, dict[str, int]],
        obs_keys: list[str],
        n_act: int,
        num_envs: int,
        hidden_dim: int,
        log_std_max: float,
        log_std_min: float,
        use_tanh: bool = True,
        use_layer_norm: bool = True,
        device: torch.device | str | None = None,
        action_scale: torch.Tensor | None = None,
        action_bias: torch.Tensor | None = None,
        cond_dim: int = 0,
    ):
        super().__init__()
        self.obs_indices = obs_indices
        self.obs_keys = obs_keys
        self.n_act = n_act
        self.log_std_max = log_std_max
        self.log_std_min = log_std_min
        self.use_tanh = use_tanh
        self.n_envs = num_envs
        self.device = device
        self.hidden_dim = hidden_dim
        self.use_layer_norm = use_layer_norm
        self.cond_dim = cond_dim

        self.setup_network()

        if action_scale is not None:
            self.register_buffer("action_scale", action_scale.to(device))
        else:
            self.register_buffer("action_scale", torch.ones(n_act, device=device))
        if action_bias is not None:
            self.register_buffer("action_bias", action_bias.to(device))
        else:
            self.register_buffer("action_bias", torch.zeros(n_act, device=device))

    def setup_network(self) -> None:
        input_dim = sum(self.obs_indices[obs_key]["size"] for obs_key in self.obs_keys) + self.cond_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim, device=self.device),
            nn.LayerNorm(self.hidden_dim, device=self.device) if self.use_layer_norm else nn.Identity(),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2, device=self.device),
            nn.LayerNorm(self.hidden_dim // 2, device=self.device) if self.use_layer_norm else nn.Identity(),
            nn.SiLU(),
            nn.Linear(self.hidden_dim // 2, self.hidden_dim // 4, device=self.device),
            nn.LayerNorm(self.hidden_dim // 4, device=self.device) if self.use_layer_norm else nn.Identity(),
            nn.SiLU(),
        )
        self.fc_mu = nn.Sequential(nn.Linear(self.hidden_dim // 4, self.n_act, device=self.device))
        self.fc_logstd = nn.Linear(self.hidden_dim // 4, self.n_act, device=self.device)
        nn.init.constant_(self.fc_mu[0].weight, 0.0)
        nn.init.constant_(self.fc_mu[0].bias, 0.0)
        nn.init.constant_(self.fc_logstd.weight, 0.0)
        nn.init.constant_(self.fc_logstd.bias, 0.0)

    def forward(
        self, obs: torch.Tensor, group_cond: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.process_obs(obs)
        if group_cond is not None:
            x = torch.cat([x, group_cond], dim=-1)
        x = self.net(x)
        mean = self.fc_mu(x)
        log_std = torch.tanh(self.fc_logstd(x))
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
            log_std + 1
        )  # From SpinUp / Denis Yarats
        return self.to_env_action(mean), mean, log_std

    def to_env_action(self, raw_action: torch.Tensor) -> torch.Tensor:
        if self.use_tanh:
            return torch.tanh(raw_action) * self.action_scale + self.action_bias
        return raw_action

    def get_actions_and_log_probs(
        self, obs: torch.Tensor, group_cond: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, mean, log_std = self(obs, group_cond)
        dist = torch.distributions.Normal(mean, log_std.exp())
        raw_action = dist.rsample()
        if self.use_tanh:
            action = torch.tanh(raw_action) * self.action_scale + self.action_bias
            # tanh Jacobian in fp32 via the stable identity log(1 - tanh(x)^2) = 2 (log 2 - x - softplus(-2x))
            raw32 = raw_action.float()
            log_prob = dist.log_prob(raw_action).float()
            log_prob -= 2.0 * (math.log(2.0) - raw32 - F.softplus(-2.0 * raw32))
            log_prob -= torch.log(self.action_scale + 1e-6)
        else:
            action = raw_action
            log_prob = dist.log_prob(raw_action)
        return action, log_prob.sum(1)

    @torch.no_grad()
    def explore(
        self, obs: torch.Tensor, group_cond: torch.Tensor | None = None, deterministic: bool = False
    ) -> torch.Tensor:
        _, mean, log_std = self(obs, group_cond)
        if deterministic:
            return self.to_env_action(mean)
        return self.to_env_action(torch.distributions.Normal(mean, log_std.exp()).rsample())

    def process_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                obs[..., self.obs_indices[obs_key]["start"] : self.obs_indices[obs_key]["end"]]
                for obs_key in self.obs_keys
            ],
            -1,
        )


class DistributionalQNetworkEnsemble(nn.Module):
    """num_networks distributional Q-networks run as one batched baddbmm chain instead of a module loop.

    Same init and math as upstream's ModuleList of DistributionalQNetwork.
    """

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_atoms: int,
        v_min: float,
        v_max: float,
        hidden_dim: int,
        num_networks: int,
        use_layer_norm: bool = True,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.v_min = v_min
        self.v_max = v_max
        self.num_atoms = num_atoms
        self.num_networks = num_networks
        self.use_layer_norm = use_layer_norm
        dims = (n_obs + n_act, hidden_dim, hidden_dim // 2, hidden_dim // 4, num_atoms)
        weights: list[list[torch.Tensor]] = [[] for _ in dims[1:]]
        biases: list[list[torch.Tensor]] = [[] for _ in dims[1:]]
        # nn.Linear's default init, drawn network by network in upstream's construction order
        for _ in range(num_networks):
            for li, (fan_in, fan_out) in enumerate(zip(dims[:-1], dims[1:])):
                w = torch.empty(fan_out, fan_in, device=device)
                nn.init.kaiming_uniform_(w, a=math.sqrt(5))
                b = torch.empty(fan_out, device=device)
                bound = 1.0 / math.sqrt(fan_in)
                nn.init.uniform_(b, -bound, bound)
                weights[li].append(w.t())
                biases[li].append(b)
        for li in range(len(dims) - 1):
            self.register_parameter(f"w{li}", nn.Parameter(torch.stack(weights[li]).contiguous()))
            self.register_parameter(f"b{li}", nn.Parameter(torch.stack(biases[li]).unsqueeze(1).contiguous()))
        if use_layer_norm:
            for ni, dim in enumerate(dims[1:-1]):
                self.register_parameter(f"ln_w{ni}", nn.Parameter(torch.ones(num_networks, 1, dim, device=device)))
                self.register_parameter(f"ln_b{ni}", nn.Parameter(torch.zeros(num_networks, 1, dim, device=device)))

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, actions], 1)
        h = x.unsqueeze(0).expand(self.num_networks, -1, -1)
        for li in range(3):
            h = torch.baddbmm(getattr(self, f"b{li}"), h, getattr(self, f"w{li}"))
            if self.use_layer_norm:
                h = F.layer_norm(h, h.shape[-1:]) * getattr(self, f"ln_w{li}") + getattr(self, f"ln_b{li}")
            h = F.silu(h)
        return torch.baddbmm(self.b3, h, self.w3)

    def projection(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        bootstrap: torch.Tensor,
        discount: torch.Tensor,
        q_support: torch.Tensor,
    ) -> torch.Tensor:
        delta_z = (self.v_max - self.v_min) / (self.num_atoms - 1)
        batch_size = rewards.shape[0]

        # the bin math depends only on the targets, so it is shared by all networks
        target_z = rewards.unsqueeze(1) + bootstrap.unsqueeze(1) * discount.unsqueeze(1) * q_support
        target_z = target_z.clamp(self.v_min, self.v_max)
        b = (target_z - self.v_min) / delta_z
        lower = torch.floor(b).long()
        upper = torch.ceil(b).long()

        is_integer = upper == lower
        lower_mask = torch.logical_and((lower > 0), is_integer)
        upper_mask = torch.logical_and((lower == 0), is_integer)

        lower = torch.where(lower_mask, lower - 1, lower)
        upper = torch.where(upper_mask, upper + 1, upper)

        next_dist = F.softmax(self(obs, actions), dim=-1)
        proj_dist = torch.zeros_like(next_dist)
        offset = (
            torch.arange(self.num_networks * batch_size, device=q_support.device).view(self.num_networks, batch_size, 1)
            * self.num_atoms
        )

        lower_indices = (lower + offset).view(-1)
        upper_indices = (upper + offset).view(-1)
        max_index = proj_dist.numel() - 1
        lower_indices = torch.clamp(lower_indices, 0, max_index)
        upper_indices = torch.clamp(upper_indices, 0, max_index)

        # torch > 2.7 can miscompile these bf16 index_adds when bins collide (wrap them in torch.compiler.disable there)
        proj_dist.view(-1).index_add_(0, lower_indices, (next_dist * (upper.float() - b)).view(-1))
        proj_dist.view(-1).index_add_(0, upper_indices, (next_dist * (b - lower.float())).view(-1))
        return proj_dist


class Critic(nn.Module):
    """Distributional Q-ensemble; with cond_dim > 0 its input also carries the sample's group-conditioning row."""

    def __init__(
        self,
        obs_indices: dict[str, dict[str, int]],
        obs_keys: list[str],
        n_act: int,
        num_atoms: int,
        v_min: float,
        v_max: float,
        hidden_dim: int,
        use_layer_norm: bool = True,
        num_q_networks: int = 2,
        device: torch.device | None = None,
        cond_dim: int = 0,
    ):
        super().__init__()
        self.obs_indices = obs_indices
        self.obs_keys = obs_keys
        self.n_act = n_act
        self.num_atoms = num_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.hidden_dim = hidden_dim
        self.use_layer_norm = use_layer_norm
        if num_q_networks < 1:
            raise ValueError("num_q_networks must be at least 1")
        self.num_q_networks = num_q_networks
        self.device = device
        self.cond_dim = cond_dim

        self.qnets = DistributionalQNetworkEnsemble(
            n_obs=sum(self.obs_indices[obs_key]["size"] for obs_key in self.obs_keys) + cond_dim,
            n_act=n_act,
            num_atoms=num_atoms,
            v_min=v_min,
            v_max=v_max,
            hidden_dim=hidden_dim,
            num_networks=num_q_networks,
            use_layer_norm=use_layer_norm,
            device=device,
        )
        self.register_buffer("q_support", torch.linspace(v_min, v_max, num_atoms, device=device))

    def _input(self, obs: torch.Tensor, group_cond: torch.Tensor | None) -> torch.Tensor:
        x = self.process_obs(obs)
        return x if group_cond is None else torch.cat([x, group_cond], dim=-1)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor, group_cond: torch.Tensor | None = None) -> torch.Tensor:
        return self.qnets(self._input(obs, group_cond), actions)

    def projection(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        bootstrap: torch.Tensor,
        discount: torch.Tensor,
        group_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.qnets.projection(
            self._input(obs, group_cond), actions, rewards, bootstrap, discount, self.q_support
        )

    def get_value(self, probs: torch.Tensor) -> torch.Tensor:
        return torch.sum(probs * self.q_support, dim=-1)

    def process_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                obs[..., self.obs_indices[obs_key]["start"] : self.obs_indices[obs_key]["end"]]
                for obs_key in self.obs_keys
            ],
            -1,
        )
