"""CLI for v2-s3-m1: one run of the pre-ranker's search (a v2 job; one side per process).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s3m1-search \
        --milestone v2-s3-m1 --name s3m1-<run> --part <run> -- \
        python scripts/v2_prerank_search.py --run <run>

    (a COLD-MLP or linear run, its final scoring and the time-only time-cold_mlp: the GPU
    digest and --machine n1-standard-8)

A group job "C1-<week>" trains C1's three seeds for one target week on one copy of the inputs
(hmrec.preranking.cold_search.run_neural_group). Any other run must be one the search names as
runnable now (hmrec.preranking.search_plan.resolve over
the state's tables, configs/v2/preranking_search.yaml): a LightGBM run (hmrec.preranking.
lgb_search), a COLD-MLP or linear run (hmrec.preranking.cold_search), a new draw of a week's
samples (hmrec.preranking.draw), a final scoring; or one of phase 1's time-only runs,
time-lightgbm and time-read-lightgbm (hmrec.preranking.lgb_check), time-cold_mlp
(hmrec.preranking.cold_check) and time-read-cold_mlp (hmrec.preranking.search_job).
The run's side (LightGBM or torch) is imported inside the job only: a process never loads both.
Runs once per job (hmrec.job_once), from committed code; a run that stopped is resumed by its
job again (a committed target is not computed again).
"""

# Thread setup. This MUST run before polars (or any hmrec module that imports
# polars) is imported: polars reads POLARS_MAX_THREADS only once, at import time.
from hmrec.threads import configure_polars_threads

configure_polars_threads()

import argparse  # noqa: E402  (after the thread setup above, see comment)
import logging  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from hmrec.job_once import run_once  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import get_paths  # noqa: E402
from hmrec.preranking.search_context import (  # noqa: E402
    SearchRun,
    search_status,
    start_search_job,
)
from hmrec.preranking.search_job import require_machine, time_reading  # noqa: E402
from hmrec.preranking.search_plan import (  # noqa: E402
    GROUP_STAGE,
    LIGHTGBM,
    DrawConfig,
    FinalConfig,
    LgbConfig,
    NeuralConfig,
    RunSpec,
)
from hmrec.preranking.search_settings import (  # noqa: E402
    TIME_COLD_MLP,
    TIME_LIGHTGBM,
    TIME_MODE_LIGHTGBM,
    TIME_READ_LIGHTGBM,
    TIME_RUNS,
)
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_prerank_search")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One run of the pre-ranker's search (v2-s3-m1).")
    parser.add_argument("--run", required=True, help="the run's name (the job's part)")
    return parser.parse_args()


def run_time_only(run: SearchRun, name: str) -> None:
    """One of phase 1's time-only runs (its side imported here)."""
    if name == TIME_LIGHTGBM:
        from hmrec.preranking.lgb_check import run_lgb_timing

        LOGGER.info("time-only LightGBM run: %s", run_lgb_timing(run)["check"])
    elif name == TIME_COLD_MLP:
        from hmrec.preranking.cold_check import run_cold_check

        LOGGER.info("time-only COLD-MLP run: %s", run_cold_check(run)["phases"])
    elif name == TIME_READ_LIGHTGBM:
        from hmrec.preranking.lgb_check import run_lgb_read_timing

        LOGGER.info("time-only reading and LightGBM run: %s", run_lgb_read_timing(run))
    elif name == TIME_MODE_LIGHTGBM:
        from hmrec.preranking.lgb_check import run_lgb_mode_timing

        LOGGER.info("time-only histogram modes and blocks: %s", run_lgb_mode_timing(run))
    else:
        require_machine(run, run.settings.cold_mlp.machine, "cuda")
        LOGGER.info("time-only reading run: %s", time_reading(run))


def run_search(run: SearchRun, spec: RunSpec, named: dict[str, RunSpec]) -> None:
    """The run on its side (the side's module imported here)."""
    config = spec.config
    if isinstance(config, LgbConfig):
        from hmrec.preranking.lgb_search import run_lgb

        run_lgb(run, spec)
    elif isinstance(config, NeuralConfig):
        from hmrec.preranking.cold_search import run_neural

        run_neural(run, spec)
    elif isinstance(config, DrawConfig):
        from hmrec.preranking.draw import run_draw

        run_draw(run, spec)
    elif config.arm == LIGHTGBM:
        from hmrec.preranking.lgb_search import run_final_lgb

        run_final_lgb(run, spec, named[config.source])
    else:
        assert isinstance(config, FinalConfig)
        from hmrec.preranking.cold_search import run_final_neural

        run_final_neural(run, spec, named[config.source])


def run_job(name: str) -> int:
    """Start the run the search names runnable now; return 0."""
    run = start_search_job(get_paths(), os.environ, name, Path(__file__).name)
    if name in TIME_RUNS:
        run_time_only(run, name)
        return 0
    status = search_status(run)
    if name.startswith(f"{GROUP_STAGE}-"):
        specs, target = status.group_runs(name, list(run.settings.targets))
        from hmrec.preranking.cold_search import run_neural_group

        LOGGER.info("group %s: %s on %s", name, [spec.name for spec in specs], target)
        run_neural_group(run, specs, (name, target))
        return 0
    spec = status.runnable_run(name)
    LOGGER.info("run %s (%s): %s", spec.name, spec.stage, spec.config)
    run_search(run, spec, status.named)
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(
        process.paths.job_records_dir, os.environ, Path(__file__).name, lambda: run_job(args.run)
    )


if __name__ == "__main__":
    sys.exit(main())
