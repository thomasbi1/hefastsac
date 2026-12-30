"""Training on the benchmark suites. Without further flags, a run is the paper's HE-FastSAC run of the task:

    python -m hefastsac.benchmarks.train_benchmark suite:playground --env.task CheetahRun --env.seed 1
    python -m hefastsac.benchmarks.train_benchmark suite:playground --env.task CheetahRun algo:fast-sac-opt

Every flag (e.g. --algo.config.num-learning-iterations) overrides the suite's value.
"""

from __future__ import annotations

from typing import Any, Sequence, Union

import tyro
from typing_extensions import Annotated

from holosoma.utils.tyro_utils import TYRO_CONIFG

from hefastsac.benchmarks import humanoid_bench, isaaclab, maniskill, playground
from hefastsac.benchmarks.common import resolve_protocol, run

SUITES = (playground, isaaclab, humanoid_bench, maniskill)
_SUITE_OF_CONFIG = {suite.Config: suite for suite in SUITES}

SuiteConfig = Annotated[
    Union[playground.Config, isaaclab.Config, humanoid_bench.Config, maniskill.Config],
    tyro.conf.arg(
        constructor=tyro.extras.subcommand_type_from_defaults(
            {f"suite:{suite.NAME.replace('_', '-')}": suite.Config() for suite in SUITES}
        )
    ),
]


def parse(args: Sequence[str] | None = None) -> tuple[Any, Any]:
    """The config of a run, with the suite's paper values for the fields left unset, and its suite."""
    cfg = tyro.cli(SuiteConfig, args=args, config=TYRO_CONIFG)
    suite = _SUITE_OF_CONFIG[type(cfg)]
    return resolve_protocol(cfg, suite.protocol(cfg.env.task)), suite


def main() -> None:
    run(*parse())


if __name__ == "__main__":
    main()
