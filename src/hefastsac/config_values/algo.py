from __future__ import annotations

from holosoma.config_types.algo import FastSACAlgoConfig

from hefastsac.config_types.algo import HEFastSACConfig

_TARGET = "hefastsac.agents.he_fast_sac.he_fast_sac_agent.HEFastSACAgent"

# HE-FastSAC with the paper's 3 x 3 grid of target entropies and discounts.
he_fast_sac = FastSACAlgoConfig(_target_=_TARGET, _recursive_=False, config=HEFastSACConfig())

# FastSAC: a single group, no reward normalization, no noise repeat. Set the critic support per
# task with --algo.config.v-min / --algo.config.v-max.
fast_sac_opt = FastSACAlgoConfig(
    _target_=_TARGET,
    _recursive_=False,
    config=HEFastSACConfig(
        target_entropy_ratios=[],
        gammas=[],
        use_reward_normalization=False,
        actor_noise_zeta_max=1,
        v_min=-20.0,
        v_max=20.0,
    ),
)
