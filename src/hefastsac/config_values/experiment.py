"""G1 29-DoF locomotion and whole-body-tracking presets trained with HE-FastSAC."""

from __future__ import annotations

from dataclasses import replace

from holosoma.config_values.loco.g1.experiment import g1_29dof_fast_sac
from holosoma.config_values.simulator import isaacsim
from holosoma.config_values.wbt.g1.experiment import g1_29dof_wbt, g1_29dof_wbt_fast_sac

from hefastsac.config_values.algo import he_fast_sac

_penalty = g1_29dof_fast_sac.curriculum.setup_terms["penalty_curriculum"]
g1_29dof_he_fast_sac = replace(
    g1_29dof_fast_sac,
    training=replace(g1_29dof_fast_sac.training, name="g1_29dof_he_fast_sac_manager"),
    algo=replace(
        he_fast_sac,
        config=replace(
            he_fast_sac.config,
            num_learning_iterations=10000,
            use_symmetry=True,
            target_entropy_ratio=1.0,
            gamma=0.97,
        ),
    ),
    simulator=isaacsim,
    robot=replace(
        g1_29dof_fast_sac.robot,
        terminate_after_contacts_on=["pelvis", "shoulder", "hip", "knee", "ankle_pitch", "torso", "elbow", "wrist"],
    ),
    # full penalty weights from the start (no penalty curriculum)
    curriculum=replace(
        g1_29dof_fast_sac.curriculum,
        setup_terms={
            **g1_29dof_fast_sac.curriculum.setup_terms,
            "penalty_curriculum": replace(_penalty, params={**_penalty.params, "initial_scale": 1.0, "min_scale": 1.0}),
        },
    ),
)

_wbt = g1_29dof_wbt_fast_sac
_ppo_rewards = g1_29dof_wbt.reward.terms
_motion = _wbt.command.setup_terms["motion_command"]
_motion_cfg = _motion.params["motion_config"]
# holosoma's PPO tracking task with 2x its orientation and angular-velocity tracking weights
g1_29dof_wbt_he_fast_sac = replace(
    _wbt,
    training=replace(_wbt.training, name="g1_29dof_wbt_he_fast_sac_manager"),
    algo=replace(
        he_fast_sac,
        config=replace(
            he_fast_sac.config,
            num_learning_iterations=400000,
            save_interval=10000,
            target_entropy_ratio=-0.25,
            gamma=0.97,
        ),
    ),
    reward=replace(
        g1_29dof_wbt.reward,
        terms={
            **_ppo_rewards,
            **{
                name: replace(_ppo_rewards[name], weight=weight)
                for name, weight in {
                    "motion_global_ref_orientation_error_exp": 1.0,
                    "motion_relative_body_orientation_error_exp": 2.0,
                    "motion_global_body_ang_vel": 2.0,
                }.items()
            },
        },
    ),
    # initial root-velocity noise of holosoma's released PPO dancing policy
    command=replace(
        _wbt.command,
        setup_terms={
            **_wbt.command.setup_terms,
            "motion_command": replace(
                _motion,
                params={
                    **_motion.params,
                    "motion_config": replace(
                        _motion_cfg,
                        noise_to_initial_pose=replace(
                            _motion_cfg.noise_to_initial_pose,
                            root_lin_vel=[0.1, 0.1, 0.05],
                            root_ang_vel=[0.1, 0.1, 0.1],
                        ),
                    ),
                },
            ),
        },
    ),
)
