# Adapted from holosoma (https://github.com/amazon-far/holosoma), eval_agent.py. Modified for HE-FastSAC.
"""holosoma's eval_agent for HE-FastSAC checkpoints (evaluation and ONNX export)."""

from __future__ import annotations

import dataclasses
from typing import Any

import tyro
import yaml

from holosoma.config_types.eval_callback import EvalCallbacksConfig
from holosoma.config_types.experiment import ExperimentConfig
from holosoma.eval_agent import run_eval_with_tyro
from holosoma.utils.config_registry import parse_config
from holosoma.utils.config_utils import CONFIG_NAME
from holosoma.utils.eval_utils import (
    CheckpointConfig,
    _parse_wandb_reference,
    init_eval_logging,
    load_saved_experiment_config,
)
from holosoma.utils.file_cache import get_cached_file_path
from holosoma.utils.path import resolve_path
from holosoma.utils.safe_torch_import import torch

from hefastsac.config_types.algo import HEFastSACConfig
from hefastsac.config_values.algo import he_fast_sac


def _saved_algo_config(checkpoint: str) -> dict[str, Any]:
    """The algo config saved with the run, as a plain dict."""
    if checkpoint.startswith("wandb://"):
        run_path, _ = _parse_wandb_reference(checkpoint)
        with open(get_cached_file_path(f"wandb://{run_path}/{CONFIG_NAME}")) as f:
            return yaml.safe_load(f)["algo"]["config"]
    return torch.load(resolve_path(checkpoint), map_location="cpu")["experiment_config"]["algo"]["config"]


def restore_algo_config(saved_cfg: ExperimentConfig, checkpoint: str) -> ExperimentConfig:
    """Rebuild algo.config as HEFastSACConfig: holosoma reloads it as FastSACConfig, dropping the HE-FastSAC fields."""
    if saved_cfg.algo._target_ != he_fast_sac._target_:
        return saved_cfg
    algo_config = HEFastSACConfig(**_saved_algo_config(checkpoint))
    return dataclasses.replace(saved_cfg, algo=dataclasses.replace(saved_cfg.algo, config=algo_config))


def main() -> None:
    init_eval_logging()
    checkpoint_cfg, remaining_args = tyro.cli(CheckpointConfig, return_unknown_args=True, add_help=False)
    eval_cbs_cfg, remaining_args = tyro.cli(
        EvalCallbacksConfig, return_unknown_args=True, add_help=False, args=remaining_args
    )
    saved_cfg, saved_wandb_path = load_saved_experiment_config(checkpoint_cfg)
    saved_cfg = restore_algo_config(saved_cfg, str(checkpoint_cfg.checkpoint))
    eval_cfg = saved_cfg.get_eval_config()
    if isinstance(eval_cfg.algo.config, HEFastSACConfig):
        # evaluation never fills the replay buffer: one slot per env instead of the training capacity
        algo_config = dataclasses.replace(eval_cfg.algo.config, buffer_size=1)
        eval_cfg = dataclasses.replace(eval_cfg, algo=dataclasses.replace(eval_cfg.algo, config=algo_config))
    overwritten_tyro_config = parse_config(
        ExperimentConfig,
        default=eval_cfg,
        args=remaining_args,
        description="Overriding config on top of what's loaded.",
    )

    run_eval_with_tyro(overwritten_tyro_config, checkpoint_cfg, saved_cfg, saved_wandb_path, eval_cbs_cfg=eval_cbs_cfg)


if __name__ == "__main__":
    main()
