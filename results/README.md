# Results

Learning curves behind the paper's main comparison: five methods on 56 tasks from four suites, five seeds each
(1400 runs). Every row is one evaluation of one training run; nothing is aggregated or re-normalized.

| file | contents |
|---|---|
| `<suite>_<method>.csv` | `suite, algo, env, seed, env_step, return` |
| `groups/<suite>_hefastsac_groups.csv` | HE-FastSAC, every group of every run: the above plus `group, ratio, gamma` |
| `normalizers.csv` | `suite, env, normalizer, reference`: the score each task's returns are divided by |

| suite | tasks | rows per method | HE-FastSAC group rows |
|---|---|---|---|
| `playground_dmc` (MuJoCo Playground DMC) | 25 | 2625 | 23625 |
| `playground_locomotion` (MuJoCo Playground joystick) | 4 | 420 | 3780 |
| `isaaclab` | 12 | 1260 | 11340 |
| `humanoid_bench` (`h1hand` tasks) | 11 | 2160 | 19440 |
| `maniskill` | 4 | 220 | 1980 |

Columns: `env` is the task's registry name; `seed` is the seed passed to the training program (seeds are not paired
across methods); `env_step` counts environment steps over all parallel environments, `0` being the policy before
training; `return` is the mean episode return of the evaluation, except on ManiSkill, where it is the fraction of
evaluation episodes in which the task succeeded at some step. In the group files, group `g` has target entropy
`-ratio * |A|` and discount `gamma`; groups are ratio-major over ratios {-0.25, 0, 1} and discounts
{0.97, 0.99, 0.995}.

## Methods

| `algo` | method |
|---|---|
| `hefastsac` | HE-FastSAC (`algo:he-fast-sac`), nine groups, at the default group (ratio 0, discount 0.99): group 4 |
| `fastsac` | FastSAC (`algo:fast-sac-opt`): one group, no reward normalization, no noise repeat, per-task support |
| `fastsac_rnnr` | FastSAC with reward normalization and noise repeat (one group, discount 0.99, support ±5) |
| `flashsac` | FlashSAC, trained with its authors' code |
| `fasttd3` | FastTD3, trained with its authors' code |

## Protocol

| suite | envs | updates per iteration | budget (env steps) | evaluation |
|---|---|---|---|---|
| DMC, joystick | 4096 | 8 | 81.92M (20000 iterations) | every 1000 iterations, separate evaluation envs |
| IsaacLab, 8 flat and manipulation tasks | 4096 | 8 | 81.92M | every 1000 iterations, on the training envs |
| IsaacLab, 4 rough-terrain tasks | 4096 | 8 | 81.92M | checkpoints every 1000 iterations, evaluated afterwards |
| HumanoidBench | 128 | 2 | 12.8M to 64M, per task | every 5000 iterations (640k steps), separate evaluation envs |
| ManiSkill | 4096 | 8 | 40.96M (10000 iterations) | every 1000 iterations, separate evaluation envs |

Evaluations use the mean action. HE-FastSAC split its evaluation envs over the nine groups (4096 on Playground,
256 on HumanoidBench, 64 per group on ManiSkill; `--algo.config.eval-all-groups True`); its scores are the deploy
group's and `groups/` has the others. Hyperparameters and per-task budgets and critic supports are in
the paper's appendix.

## Scores

The paper divides each return by the task's normalizer (`normalizers.csv`: 1000 on DMC, FlashSAC's reference
returns on joystick and IsaacLab, HumanoidBench's success thresholds, 1 on ManiSkill) and floors the result at 0.
Per run, the final score is the mean of the last three normalized evaluations and the AUC is the trapezoidal
integral of the normalized curve over `env_step` divided by the step span. Aggregates are the mean and the IQM
over all runs of all tasks, with 95% stratified bootstrap confidence intervals (tasks as strata, runs resampled
within a task). The pooled means over the 56 tasks, as reproduced by the snippet below:

| | `hefastsac` | `fastsac_rnnr` | `flashsac` | `fastsac` | `fasttd3` |
|---|---|---|---|---|---|
| final | 0.887 | 0.837 | 0.811 | 0.778 | 0.700 |
| AUC | 0.758 | 0.711 | 0.638 | 0.642 | 0.541 |

```python
import glob
import numpy as np
import pandas as pd

norm = pd.read_csv("results/normalizers.csv").set_index("env")["normalizer"]
df = pd.concat(pd.read_csv(f) for f in glob.glob("results/*.csv") if not f.endswith("normalizers.csv"))
df["score"] = (df["return"] / df["env"].map(norm)).clip(lower=0)

def per_run(run):
    run = run.sort_values("env_step")
    x, s = run["env_step"].to_numpy(float), run["score"].to_numpy()
    auc = np.sum((s[1:] + s[:-1]) / 2 * np.diff(x)) / (x[-1] - x[0])
    return pd.Series({"final": s[-3:].mean(), "auc": auc})

runs = df.groupby(["algo", "env", "seed"])[["env_step", "score"]].apply(per_run)
print(runs.groupby("algo").mean().round(3))
```

## Provenance

- The four rough-terrain IsaacLab tasks (`Isaac-Velocity-Rough-{Anymal-C,Anymal-D,G1,H1}-v0`) train with
  IsaacLab's terrain curriculum and without online evaluation. Their curves are evaluations of the checkpoints,
  run afterwards on IsaacLab's play variant of the task (robots spawned over all terrain levels, no curriculum,
  no observation noise, no pushes, 4096 envs), identically for every method.
- `flashsac` and `fasttd3` come from their authors' code with the published configurations, set to each suite's
  environment and update counts; their evaluations follow the protocol above but run in those code bases. FastTD3
  on DMC uses a critic support of ±150 instead of its default ±500. FlashSAC's seeds are 0, 1000, 2000, 3000 and 4000.
- FlashSAC diverges on `Isaac-Open-Drawer-Franka-v0` in some seeds; the floor at 0 caps those evaluations.
