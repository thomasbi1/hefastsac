from __future__ import annotations

import math
from dataclasses import field
from typing import List, Literal

from pydantic import model_validator
from pydantic.dataclasses import dataclass

from holosoma.config_types.algo import FastSACConfig


@dataclass(frozen=True)
class HEFastSACConfig(FastSACConfig):
    """HE-FastSAC: FastSAC trained on a grid of groups with their own target entropy and discount.

    The groups are the product of ``target_entropy_ratios`` and ``gammas``, and environment i
    belongs to group i mod K. ``target_entropy_ratio`` and ``gamma`` select the deploy group, the
    policy that is exported and evaluated by default. Empty lists give a single group, which is
    FastSAC (with reward normalization and noise repeat unless disabled).
    """

    num_learning_iterations: int = 50000

    critic_learning_rate: float = 3e-4
    actor_learning_rate: float = 3e-4
    alpha_learning_rate: float = 3e-4

    buffer_size: int = 4_194_304
    """replay capacity summed over all environments."""
    num_steps: int = 3
    tau: float = 0.01
    """target smoothing coefficient."""
    batch_size: int = 8192
    learning_starts: int = 10
    policy_frequency: int = 2
    num_updates: int = 8

    target_entropy_ratios: List[float] = field(default_factory=lambda: [-0.25, 0.0, 1.0])
    """target entropies of the groups, in units of -|A|; empty = [target_entropy_ratio]."""
    gammas: List[float] = field(default_factory=lambda: [0.97, 0.99, 0.995])
    """discount factors of the groups; empty = [gamma]."""
    target_entropy_ratio: float = 0.0
    """target entropy of the deploy group, in units of -|A|."""
    gamma: float = 0.99
    """discount factor of the deploy group."""
    export_all_groups: bool = False
    """also export one ONNX policy per group (``*_g{group}.onnx``)."""
    eval_all_groups: bool = False
    """split the eval envs across the groups like the training envs and log every group (``*/group_{g}``)."""

    num_atoms: int = 101
    v_min: float = -5.0
    v_max: float = 5.0
    """critic support [v_min, v_max]; symmetric when use_reward_normalization."""
    use_reward_normalization: bool = True
    """scale rewards so that returns fall inside the critic support (one normalizer per gamma)."""

    critic_hidden_dim: int = 1024
    actor_hidden_dim: int = 512
    num_q_networks: int = 2
    use_layer_norm: bool = True

    actor_noise_zeta_mu: float = 2.0
    """noise repeat: exponent of the Zeta distribution of repeat lengths."""
    actor_noise_zeta_max: int = 16
    """noise repeat: maximum repeat length; 1 disables noise repeat."""

    alpha_init: float = 0.01
    use_autotune: bool = True
    use_tanh: bool = True
    log_std_max: float = 0.0
    log_std_min: float = -5.0

    obs_normalization: bool = True
    max_grad_norm: float = 1.0
    amp: bool = True
    amp_dtype: Literal["bf16", "fp16"] = "bf16"
    weight_decay: float = 0.001

    compile: bool = True
    compile_mode: Literal["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"] = (
        "reduce-overhead"
    )
    """torch.compile mode of the update and action steps."""

    save_interval: int = 1000
    logging_interval: int = 100
    eval_interval: int = 0
    """iterations between evaluations on the benchmark suites (also at iteration 0); 0 disables."""
    async_env_step: bool = False
    """step the environments while the updates run; replay lags one step behind."""

    @model_validator(mode="after")
    def _validate_groups(self) -> HEFastSACConfig:
        group_grid(self)
        if self.use_reward_normalization and self.v_min != -self.v_max:
            raise ValueError("use_reward_normalization needs a symmetric support (v_min == -v_max).")
        if self.use_cnn_encoder:
            raise ValueError("HE-FastSAC does not support use_cnn_encoder.")
        return self


def group_grid(cfg: HEFastSACConfig) -> tuple[list[tuple[float, float]], int]:
    """The (target-entropy ratio, gamma) of every group, and the index of the deploy group."""
    ratios = list(cfg.target_entropy_ratios) or [cfg.target_entropy_ratio]
    gammas = list(cfg.gammas) or [cfg.gamma]
    for name, values in (("target_entropy_ratios", ratios), ("gammas", gammas)):
        if len(set(values)) != len(values):
            raise ValueError(f"{name} has duplicate values: {values}")
    groups = [(r, g) for r in ratios for g in gammas]
    for i, (r, g) in enumerate(groups):
        if math.isclose(r, cfg.target_entropy_ratio) and math.isclose(g, cfg.gamma):
            return groups, i
    raise ValueError(
        f"the deploy group (target_entropy_ratio={cfg.target_entropy_ratio}, gamma={cfg.gamma}) "
        f"is not on the grid {ratios} x {gammas}"
    )
