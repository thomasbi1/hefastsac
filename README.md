# HE-FastSAC

[**Project page**](https://thomasbi.me/hefastsac/) · [**Paper**](https://thomasbi.me/hefastsac/hefastsac.pdf) · ICLR 2027

<img src="docs/tasks.webp" alt="A grid of 24 simulated robots at their tasks: humanoids, quadrupeds, arms, hands and classic control">

*24 of the 56 tasks, all trained with the same hyperparameters.*

Instead of tuning the target entropy and the discount factor per task, HE-FastSAC trains nine combinations of them in one run.
With one hyperparameter set across 56 tasks, it outperforms FastSAC, FlashSAC and FastTD3.

This is the code for *HE-FastSAC: Heterogeneous Training Objectives for Massively Parallel Off-Policy Reinforcement Learning*. The
agent is an extension of [holosoma](https://github.com/amazon-far/holosoma). The repository trains it on four benchmark suites
(MuJoCo Playground, IsaacLab, HumanoidBench, ManiSkill) and on holosoma's locomotion and whole-body tracking with the Unitree
G1. [QMimic](https://thomasbi.me/qmimic/) scales HE-FastSAC up to track 129,514 human motions with one policy.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results_dark.svg">
  <img src="docs/results_light.svg" alt="Mean normalized score over 56 tasks. Area under the learning curve: FastTD3 0.54, FastSAC 0.64, FlashSAC 0.64, HE-FastSAC 0.76. Final score: 0.70, 0.78, 0.81, 0.89.">
</picture>

*Mean normalized score over 56 tasks with 5 seeds each, and 95 % bootstrap confidence intervals.*

`results/` contains the learning curves of all these runs and of a fifth method, FastSAC with reward normalization and noise
repeat, as well as those of each of HE-FastSAC's groups. [`results/README.md`](results/README.md) describes the files and how the
paper aggregates them.

## Method

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/method_dark.svg">
  <img src="docs/method_light.svg" alt="The parallel environments are split into nine groups, one per combination of target entropy and discount factor. All write to one replay buffer. Sampled transitions are relabeled to a random group and train one actor and one critic, which are conditioned on the group.">
</picture>

*The framed group (target entropy 0, discount factor 0.99) is the one that is deployed.*

HE-FastSAC builds on FastSAC, with reward normalization and noise repeat from FlashSAC. It splits the parallel environments into
nine groups, one per combination of target entropy {0.25, 0, −1} × |A| and discount factor {0.97, 0.99, 0.995}. One actor and one
critic, conditioned on each group's values, serve all groups. Every sampled transition is relabeled to a random group, so each
group learns from the experience of all groups.

## Install

You need Linux and an NVIDIA GPU, with 24 GB of memory for the joystick tasks. The environments of all four suites take about 55 GB
of disk space, plus pip's cache. HumanoidBench simulates every robot in its own CPU process, which takes about 36 GB of host memory.

```bash
git clone --recursive https://github.com/thomasbi1/hefastsac.git
cd hefastsac
```

Each suite has its own conda environment, and one script builds it:

| script | environment | used for |
|---|---|---|
| `bash scripts/setup_isaacsim.sh` | `hssim` | IsaacLab, G1 locomotion and whole-body tracking (IsaacSim 5.1, IsaacLab 2.3) |
| `bash scripts/setup_playground.sh` | `hsplayground` | MuJoCo Playground (DMC and joystick tasks) |
| `bash scripts/setup_humanoid_bench.sh` | `hshumanoidbench` | HumanoidBench |
| `bash scripts/setup_maniskill.sh` | `hsmaniskill` | ManiSkill3 |

The scripts install Miniconda if it is missing, holosoma and this package, and check the result. Everything goes to
`$HOLOSOMA_DEPS_DIR` (default `~/.holosoma_deps`). Afterwards, activate an environment with
`source scripts/source_<suite>_setup.sh`. To test an installation, run `python -m pytest tests` in it.

- **IsaacSim** has a license agreement (EULA), which `setup_isaacsim.sh` accepts for you (`OMNI_KIT_ACCEPT_EULA=1`).
- **ManiSkill** renders with Vulkan and needs NVIDIA's GL libraries (`libnvidia-gl-<branch>`). Without them, the setup stops and
  tells you what to install. You can also render on the CPU: set it up with `MANISKILL_RENDER_BACKEND=cpu` and train with
  `--env.render-backend cpu`.

## Train

```bash
source scripts/source_playground_setup.sh
python -m hefastsac.benchmarks.train_benchmark suite:playground --env.task CheetahRun --env.seed 1
```

This is one run of the paper: one task, one seed, one GPU. The other suites are `suite:isaaclab`, `suite:humanoid-bench` and
`suite:maniskill`, each in its own environment. Without further flags, a run follows the paper's protocol for its task:

| suite | environments | updates per step | iterations | evaluation |
|---|---|---|---|---|
| Playground | 4096 | 8 | 20000 | every 1000 iterations, 512 separate envs |
| IsaacLab | 4096 | 8 | 20000 | every 1000 iterations, on the training envs; rough terrain: see below |
| HumanoidBench | 128 | 2 | 100000 to 500000 per task (`ITERATIONS` in `humanoid_bench.py`) | every 5000 iterations, 32 separate envs |
| ManiSkill | 4096 | 8 | 10000 | every 1000 iterations, 512 separate envs |

On an RTX 4090, a run takes 10 to 25 minutes on Playground, IsaacLab and ManiSkill, and from 50 minutes (h1hand-run) to about 4
hours (h1hand-push) on HumanoidBench.

<details>
<summary><b>All 56 tasks</b></summary>

- Playground DMC: AcrobotSwingup, AcrobotSwingupSparse, BallInCup, CartpoleBalance, CartpoleBalanceSparse,
  CartpoleSwingup, CartpoleSwingupSparse, CheetahRun, FingerSpin, FingerTurnEasy, FingerTurnHard, FishSwim, HopperHop,
  HopperStand, HumanoidRun, HumanoidStand, HumanoidWalk, PendulumSwingup, PointMass, ReacherEasy, ReacherHard,
  SwimmerSwimmer6, WalkerRun, WalkerStand, WalkerWalk
- Playground joystick: G1JoystickFlatTerrain, G1JoystickRoughTerrain, T1JoystickFlatTerrain, T1JoystickRoughTerrain
- IsaacLab: Isaac-Velocity-{Flat,Rough}-{Anymal-C,Anymal-D,G1,H1}-v0, Isaac-Lift-Cube-Franka-v0,
  Isaac-Open-Drawer-Franka-v0, Isaac-Repose-Cube-{Allegro,Shadow}-Direct-v0
- HumanoidBench: h1hand-{balance_hard, basketball, bookshelf_simple, hurdle, push, room, run, sit_hard, stair, walk,
  window}-v0
- ManiSkill: LiftPegUpright-v1, PegInsertionSide-v1, PickSingleYCB-v1, PullCube-v1

</details>

**Logs** go to `logs/<suite>/<task>/<timestamp>_seed_<seed>/`: TensorBoard and the final checkpoint. For wandb, add
`logger:wandb --logger.project <project>`.

- `Eval/return_mean` is the return of the deployed group with the mean action. ManiSkill also has `success_once` and
  `success_at_end`. With `--algo.config.eval-all-groups True`, the evaluation covers all groups (`Eval/return_mean/group_<g>`).
- `Train/mean_reward` and `Train/mean_episode_length` average over all groups. Their `_deploy_group` variants cover the deployed
  one, and the section `Groups/` has every group with its entropy coefficient.

**Rough terrain.** The four rough-terrain tasks of IsaacLab train with the terrain curriculum and without evaluation, and save a
checkpoint every 1000 iterations. Evaluate these afterwards, on uniform terrain and without curriculum, observation noise and
pushes:

```bash
python -m hefastsac.benchmarks.train_benchmark suite:isaaclab --env.task Isaac-Velocity-Rough-G1-v0
python -m hefastsac.benchmarks.eval_checkpoints logs/isaaclab/Isaac-Velocity-Rough-G1-v0/<timestamp>_seed_1 --play-eval True
```

## Settings

| preset | |
|---|---|
| `algo:he-fast-sac` (default) | HE-FastSAC with its nine groups |
| `algo:fast-sac-opt` | FastSAC: one group, no reward normalization, no noise repeat; set the critic's support per task with `--algo.config.v-min` and `--algo.config.v-max` |

Every value can be overridden on the command line, and explicit flags take precedence over the per-task protocol.
The syntax is holosoma's: lists in brackets (quoted for the shell), booleans written out (`True`/`False`).

```bash
# fewer iterations and a different target smoothing coefficient
python -m hefastsac.benchmarks.train_benchmark suite:humanoid-bench --env.task h1hand-walk-v0 \
    --algo.config.num-learning-iterations 50000 --algo.config.tau 0.05
# a single group at target entropy 0 and discount 0.99: FastSAC with reward normalization and noise repeat
python -m hefastsac.benchmarks.train_benchmark suite:playground --env.task CheetahRun \
    --algo.config.target-entropy-ratios '[0]' --algo.config.gammas '[0.99]'
```

The groups are the product of `target_entropy_ratios` (target entropy in units of -|A|) and `gammas`; environment i
belongs to group i mod K. `target_entropy_ratio` and `gamma` select the deploy group, which must be on the grid.
All hyperparameters and their defaults are in `src/hefastsac/config_types/algo.py`.

## Unitree G1: locomotion and whole-body tracking

These two presets are registered with holosoma, so they train with its own entry point, in the environment `hssim`
(`source scripts/source_isaacsim_setup.sh`):

```bash
python -m holosoma.train_agent exp:g1-29dof-he-fast-sac logger:wandb       # velocity tracking, IsaacSim
python -m holosoma.train_agent exp:g1-29dof-wbt-he-fast-sac logger:wandb   # whole-body motion tracking
```

Whole-body tracking follows holosoma's default motion clip. We trained our own policies with these commands, the second on
LAFAN1's `dance1_subject2` retargeted to the G1 with holosoma's retargeting (see its
`demo_scripts/demo_lafan_wb_tracking.sh`):

```bash
python -m holosoma.train_agent exp:g1-29dof-he-fast-sac logger:wandb \
    --training.seed 4 --algo.config.num-learning-iterations 30000
python -m holosoma.train_agent exp:g1-29dof-wbt-he-fast-sac logger:wandb --training.seed 3 \
    --command.setup_terms.motion_command.params.motion_config.motion_file <path>/dance1_subject2.npz
```

<details>
<summary><b>What the two presets change</b></summary>

The locomotion preset is holosoma's `g1-29dof-fast-sac` with the HE-FastSAC recipe, symmetry augmentation (the gait
phase mirrored by exchanging the legs), terminations on contacts of the pelvis, torso, shoulders, elbows, wrists,
hips, knees and ankle-pitch links, the penalty curriculum fixed at full scale and 10000 iterations. The
whole-body-tracking preset is holosoma's `g1-29dof-wbt-fast-sac` with the HE-FastSAC recipe, the rewards of holosoma's
PPO tracking preset with twice its orientation and angular-velocity tracking weights, the initial root-velocity noise
of holosoma's released PPO dancing policy, 400000 iterations and a checkpoint every 10000. Both deploy a group with
discount 0.97: locomotion the one with target entropy ratio 1.0, whole-body tracking the one with -0.25.

</details>

**Evaluation and export.** Every saved checkpoint is also exported as a self-contained ONNX policy of the deploy group (observation
normalization included, I/O identical to holosoma's FastSAC policies). Evaluate a checkpoint and export it to
`<run>/exported/` (add `--training.headless True` to run without the viewer):

```bash
python -m hefastsac.eval_agent --checkpoint logs/<project>/<run>/model_0010000.pt
# another group: its target entropy ratio and discount
python -m hefastsac.eval_agent --checkpoint logs/<project>/<run>/model_0010000.pt \
    --algo.config.target-entropy-ratio 0.0 --algo.config.gamma 0.99
```

Add `--algo.config.export-all-groups True` to training to export every group as `model_<it>_g<g>.onnx` as well, or to
`eval_agent` to do so for an existing checkpoint.

**Sim-to-sim and deployment** use holosoma directly with the exported ONNX; see holosoma's documentation for its MuJoCo
(`setup_mujoco.sh`) and inference (`setup_inference.sh`) environments. For example, in two terminals:

```bash
python -m holosoma.run_sim robot:g1-29dof                                # MuJoCo env
python -m holosoma_inference.run_policy inference:g1-29dof-loco \
    --task.model-path <run>/model_0010000.onnx --task.interface lo   # inference env
```

## Files

```
src/hefastsac/
  agents/he_fast_sac/   the agent (he_fast_sac_agent.py), networks (he_fast_sac.py), replay buffer and
                        reward normalizer (he_fast_sac_utils.py)
  config_types/algo.py  HEFastSACConfig: every hyperparameter, with the paper's values as defaults
  config_values/        holosoma presets: algo (he-fast-sac, fast-sac-opt), experiment (G1 locomotion, WBT)
  eval_agent.py         holosoma evaluation and ONNX export for HE-FastSAC checkpoints
  benchmarks/           train_benchmark.py (single-GPU entry), eval_checkpoints.py, one wrapper per suite
scripts/                setup_<suite>.sh (conda env), source_<suite>_setup.sh (activate)
tests/                  CPU tests and GPU smoke tests on a fake environment
results/                learning curves of the paper's main comparison (see results/README.md)
thirdparty/holosoma     holosoma, pinned as a git submodule
```

## Citation

```bibtex
@inproceedings{bi2027hefastsac,
  title     = {{HE-FastSAC}: Heterogeneous Training Objectives for Massively
               Parallel Off-Policy Reinforcement Learning},
  author    = {Bi, Thomas and Sferrazza, Carmelo and D'Andrea, Raffaello},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

Apache License 2.0 (`LICENSE`). Parts of the code are adapted from holosoma, FastTD3, FlashSAC and MuJoCo Playground; `NOTICE` and
`THIRD_PARTY_LICENSES` list them with their licenses.
