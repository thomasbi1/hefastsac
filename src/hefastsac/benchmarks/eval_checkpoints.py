"""Evaluate every checkpoint of a run, e.g. for the rough IsaacLab tasks (trained without evaluation):

    python -m hefastsac.benchmarks.eval_checkpoints logs/isaaclab/Isaac-Velocity-Rough-G1-v0/<run> --play-eval True

On HumanoidBench, which runs one process per env, pass --num-envs 32.

The run directory <logger.base-dir>/<suite>/<task>/<timestamp>_seed_<seed> holds the model_*.pt checkpoints. The
metrics are written to its TensorBoard log at each checkpoint's iteration, as EvalPlay/* with --play-eval True (else
EvalCheckpoint/*), and with --wandb-resume True also to the run's wandb run.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
import tyro
from loguru import logger

from holosoma.utils.tyro_utils import TYRO_CONIFG

from hefastsac.benchmarks.common import make_agent, with_env_obs_keys
from hefastsac.benchmarks.train_benchmark import SUITES
from hefastsac.config_types.algo import HEFastSACConfig


def main(
    run_dir: Path,
    /,
    play_eval: bool = False,
    num_envs: int = 512,
    eval_all_groups: bool = False,
    wandb_resume: bool = False,
) -> None:
    """Evaluate each model_*.pt in run_dir on a new env of num_envs envs (with IsaacLab's -Play settings if
    play_eval) and log the metrics of one deterministic episode per env (the deploy group's, or with
    eval_all_groups each group's on its share of the envs)."""
    checkpoints = sorted(run_dir.glob("model_*.pt"))
    if not checkpoints:
        raise SystemExit(f"no model_*.pt in {run_dir}")
    suite = {s.NAME: s for s in SUITES}[run_dir.parents[1].name]
    task = run_dir.parent.name
    tag = "EvalPlay" if play_eval else "EvalCheckpoint"

    first = torch.load(checkpoints[0], map_location="cpu", weights_only=False)
    fields = {f.name for f in dataclasses.fields(HEFastSACConfig)}
    algo_cfg = HEFastSACConfig(
        **{
            **{k: v for k, v in first["args"].items() if k in fields},
            "compile": False,
            "eval_all_groups": eval_all_groups,
            "buffer_size": num_envs,
            "eval_interval": 0,
            "save_interval": 0,
            # the reward normalizer is training state of num_envs envs; the support [v_min, v_max] is kept
            "use_reward_normalization": False,
        }
    )
    default = suite.Config()
    env_overrides: dict = {"task": task, "num_envs": num_envs}
    if play_eval:
        if not hasattr(default.env, "play_eval"):
            raise SystemExit(f"--play-eval is not supported by the {suite.NAME} suite")
        env_overrides["play_eval"] = True
    if hasattr(default.env, "num_eval_envs"):
        env_overrides["num_eval_envs"] = 0  # evaluate on the env built here
    cfg = dataclasses.replace(
        default,
        env=dataclasses.replace(default.env, **env_overrides),
        algo=dataclasses.replace(default.algo, config=algo_cfg),
    )

    suite.prepare(cfg)
    env = suite.make_env(cfg, torch.device(f"cuda:{cfg.env.device_rank}"))
    agent = make_agent(with_env_obs_keys(cfg, env), env, run_dir)

    wandb_run = None
    if wandb_resume and first.get("wandb_run_path"):
        import wandb

        entity, project, run_id = first["wandb_run_path"].split("/")
        wandb_run = wandb.init(entity=entity, project=project, id=run_id, resume="must")
        wandb_run.define_metric(f"{tag}/*", step_metric="global_step")

    for checkpoint in checkpoints:
        agent.load(str(checkpoint))
        metrics = agent.eval_round()
        for key, value in metrics.items():
            agent.writer.add_scalar(f"{tag}/{key}", value, agent.global_step)
        if wandb_run is not None:
            wandb_run.log({f"{tag}/{k}": v for k, v in metrics.items()} | {"global_step": agent.global_step})
        logger.info(f"{checkpoint.name}: " + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items() if "/" not in k))
    agent.writer.flush()
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    tyro.cli(main, config=TYRO_CONIFG)
