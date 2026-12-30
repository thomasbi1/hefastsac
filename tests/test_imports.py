"""CPU checks of the G1 presets, their holosoma registration and the eval config reload."""

from __future__ import annotations

import dataclasses
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest
import torch

from hefastsac.agents.he_fast_sac.he_fast_sac_utils import GaitPhaseSymmetryUtils
from hefastsac.config_types.algo import HEFastSACConfig
from hefastsac.config_values import algo, experiment

try:
    import tomllib
except ImportError:  # Python 3.10
    tomllib = pytest.importorskip("tomli")

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _declared_entry_points() -> dict[str, dict[str, str]]:
    return tomllib.loads(PYPROJECT.read_text())["project"]["entry-points"]


@pytest.fixture
def registered(monkeypatch):
    """holosoma's registries as if the package were installed, with the entry points of pyproject.toml."""
    from holosoma.utils import config_registry

    declared = _declared_entry_points()
    monkeypatch.setattr(config_registry, "_loaded_groups", set())
    monkeypatch.setattr(
        config_registry,
        "entry_points",
        lambda *, group: [EntryPoint(name, value, group) for name, value in declared.get(group, {}).items()],
    )
    config_registry.load_plugins()


def test_experiment_presets():
    loco = experiment.g1_29dof_he_fast_sac
    assert loco.algo.config == dataclasses.replace(
        algo.he_fast_sac.config, num_learning_iterations=10000, use_symmetry=True, target_entropy_ratio=1.0, gamma=0.97
    )
    assert loco.simulator.config.name == "isaacsim" and loco.simulator.config.sim.max_episode_length_s == 20.0
    penalty = loco.curriculum.setup_terms["penalty_curriculum"].params
    assert penalty["initial_scale"] == penalty["min_scale"] == penalty["max_scale"] == 1.0

    wbt = experiment.g1_29dof_wbt_he_fast_sac
    assert wbt.algo.config == dataclasses.replace(
        algo.he_fast_sac.config,
        num_learning_iterations=400000,
        save_interval=10000,
        target_entropy_ratio=-0.25,
        gamma=0.97,
    )
    assert "termination" not in wbt.reward.terms and wbt.reward.terms["motion_global_body_ang_vel"].weight == 2.0


def test_gait_phase_mirror_exchanges_the_legs():
    phase = torch.tensor([[0.25, -0.75]])
    for mirror in (GaitPhaseSymmetryUtils.mirror_obs_sin_phase, GaitPhaseSymmetryUtils.mirror_obs_cos_phase):
        assert mirror(None, phase).tolist() == [[-0.75, 0.25]]


def test_registry_parses_presets(registered):
    from holosoma.config_values.algo import ALGO_REGISTRY
    from holosoma.config_values.experiment import EXPERIMENT_REGISTRY, get_annotated_experiment_config
    from holosoma.utils.config_registry import parse_config

    for registry in (ALGO_REGISTRY, EXPERIMENT_REGISTRY):
        assert len({name.replace("_", "-") for name in registry}) == len(registry)  # no CLI name collides

    loco = parse_config(get_annotated_experiment_config, args=["exp:g1-29dof-he-fast-sac"])
    assert loco == experiment.g1_29dof_he_fast_sac

    wbt = parse_config(
        get_annotated_experiment_config,
        args=["exp:g1-29dof-wbt-he-fast-sac", "algo:fast-sac-opt", "--algo.config.v-max", "50"],
    )
    assert wbt.env_class == experiment.g1_29dof_wbt_he_fast_sac.env_class
    assert wbt.algo.config == dataclasses.replace(algo.fast_sac_opt.config, v_max=50.0)


def test_eval_restores_he_config(tmp_path):
    from holosoma.utils.eval_utils import CheckpointConfig, load_saved_experiment_config

    from hefastsac.eval_agent import restore_algo_config

    loco = experiment.g1_29dof_he_fast_sac
    he_config = dataclasses.replace(loco.algo.config, gammas=[0.97], export_all_groups=True)
    saved = dataclasses.replace(loco, algo=dataclasses.replace(loco.algo, config=he_config))
    checkpoint = str(tmp_path / "model_0000000.pt")
    torch.save({"experiment_config": saved.to_serializable_dict()}, checkpoint)

    reloaded, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=checkpoint))
    assert not isinstance(reloaded.algo.config, HEFastSACConfig)  # holosoma drops the HE-FastSAC fields
    assert restore_algo_config(reloaded, checkpoint).algo.config == he_config
