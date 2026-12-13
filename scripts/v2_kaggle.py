"""CLI for v2-s5-m2: one part of the full-customer run of the Kaggle week (a v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine <machine> \
        --threads all --timeout-minutes <limit> --state states/s5m2-kaggle \
        --milestone v2-s5-m2 --name s5m2-<part> --part <part> -- \
        python scripts/v2_kaggle.py --run <part>

A part is one of configs/v2/kaggle.yaml (the rehearsal's r-* first, then K's training, the shards,
the submission). The job runs it only if the walk (hmrec.kaggle.plan) names it as runnable now.
A shard part runs each step in its own process (--one SHARD STEP --kind KIND): the torch side
and the LightGBM side are never in one process. Runs once per job (hmrec.job_once), from
committed code. No metric of the Kaggle week exists: it has no labels.

Exit code 0: the part's tables are written.
"""

# Thread setup. This MUST run before polars (or any hmrec module that imports
# polars) is imported: polars reads POLARS_MAX_THREADS only once, at import time.
from hmrec.threads import configure_polars_threads

configure_polars_threads()

import argparse  # noqa: E402  (after the thread setup above, see comment)
import logging  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402

from hmrec.csv_records import append_row  # noqa: E402
from hmrec.job_once import run_once, without_job_key  # noqa: E402
from hmrec.kaggle.context import KaggleRun, kaggle_step_run, start_kaggle_job  # noqa: E402
from hmrec.kaggle.plan import finish_part, shard_of, shard_plan, start_part  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.memory import read_process_peak_memory  # noqa: E402
from hmrec.paths import PIPELINE_INPUTS_ROOT_VARIABLE, get_paths  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process, run_steps_in_processes  # noqa: E402

LOGGER = get_logger("scripts.v2_kaggle")
KINDS = ("candidates", "r5check", "week", "panel", "wide", "lgb")
TIMING_COLUMNS = (
    "shard",
    "kind",
    "step",
    "seconds",
    "process_max_rss_gb",
    "machine_type",
    "num_threads",
    "git_commit",
    "finished_at_utc",
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One part of v2-s5-m2.")
    parser.add_argument("--run", help="the part's name (the job's part)")
    parser.add_argument(
        "--one", nargs=2, metavar=("SHARD", "STEP"), help="run ONE step in this process"
    )
    parser.add_argument("--kind", choices=KINDS, help="the --one step's kind")
    parser.add_argument("--run-id", help="the run a --one step belongs to")
    return parser.parse_args()


def run_step(run: KaggleRun, kind: str, shard: str, step: str) -> None:
    """One step; its side is imported here only."""
    if kind == "candidates":
        from hmrec.kaggle.shard_torch import run_candidate_step  # noqa: PLC0415

        run_candidate_step(run, shard, step)
    elif kind == "week":
        from hmrec.kaggle.shard_torch import run_table_step  # noqa: PLC0415

        run_table_step(run, shard, step)
    elif kind == "wide":
        from hmrec.kaggle.shard_torch import run_wide_step  # noqa: PLC0415

        run_wide_step(run, shard)
    elif kind == "panel":
        from hmrec.kaggle.shard_lgb import run_panel_step  # noqa: PLC0415

        run_panel_step(run, shard)
    elif kind == "lgb":
        from hmrec.kaggle.shard_lgb import run_lgb_step  # noqa: PLC0415

        run_lgb_step(run, shard)
    else:
        from hmrec.kaggle.r5_check import run_r5_check  # noqa: PLC0415

        run_r5_check(run, f"shard-{shard}", shard)


def run_one(kind: str, shard: str, step: str, run_id: str) -> None:
    """One step in this process, then its timing row (seconds and the process's true peak)."""
    run = kaggle_step_run(get_paths(), os.environ, run_id, Path(__file__).name)
    started = time.perf_counter()
    run_step(run, kind, shard, step)
    runtime = run.base.runtime
    append_row(
        run.results / f"kaggle_timing_{shard}.csv",
        TIMING_COLUMNS,
        {
            "shard": shard,
            "kind": kind,
            "step": step,
            "seconds": repr(time.perf_counter() - started),
            "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
            "machine_type": runtime.machine_type,
            "num_threads": str(run.base.base.num_threads),
            "git_commit": run.base.stamp.git_commit,
            "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        },
    )


def shard_part(run: KaggleRun, shard: str) -> bool:
    """Every step of the shard in its own process, kind by kind; False if one stopped."""
    environment = {
        **without_job_key(os.environ),
        PIPELINE_INPUTS_ROOT_VARIABLE: str(run.paths.inputs_root),
    }
    script = Path(__file__).resolve()
    for kind, steps in shard_plan(run, shard):
        if not run_steps_in_processes(
            script, run.run_id, [shard], steps, environment, ["--kind", kind]
        ):
            return False
    return True


def run_part(run: KaggleRun, name: str) -> bool:
    """The part's work, its side imported here; False if a step process stopped."""
    if name.startswith(("r-shard-", "shard-")):
        return shard_part(run, shard_of(name))
    if name.startswith(("r-dcn-", "dcn-")) and name != "dcn-K":
        from hmrec.kaggle.dcn import run_dcn_shard  # noqa: PLC0415

        run_dcn_shard(run, name, shard_of(name))
    elif name in ("r-base", "k-base"):
        from hmrec.kaggle import base  # noqa: PLC0415

        (base.run_rehearsal_base if name == "r-base" else base.run_k_base)(run, name)
    elif name == "r-compare":
        from hmrec.kaggle.compare import run_rehearsal_compare  # noqa: PLC0415

        run_rehearsal_compare(run, name)
    else:
        run_training_part(run, name)
    return True


def run_training_part(run: KaggleRun, name: str) -> None:
    """K's chains, T4's samples, K's three models, and the submission."""
    if name in ("chain-r6", "chain-r12"):
        from hmrec.final_test.chains import run_t_chain  # noqa: PLC0415

        run_t_chain(run.k_view(), name, name.removeprefix("chain-"))
    elif name == "samples-T4":
        from hmrec.kaggle.samples import run_samples_t4  # noqa: PLC0415

        run_samples_t4(run, name)
    elif name in ("prerank-K", "lgb-K"):
        from hmrec.kaggle import train_lgb  # noqa: PLC0415

        (train_lgb.run_prerank_k if name == "prerank-K" else train_lgb.run_lgb_k)(run, name)
    elif name == "dcn-K":
        from hmrec.kaggle.dcn import run_dcn_k  # noqa: PLC0415

        run_dcn_k(run, name)
    elif name == "submission":
        from hmrec.kaggle.finish import run_submission  # noqa: PLC0415

        run_submission(run, name)
    else:
        raise ValueError(f"configs/v2/kaggle.yaml names no part {name!r}")


def run_job(name: str) -> int:
    """The part; return 0 when its row is written, 1 if a step process stopped."""
    run = start_kaggle_job(get_paths(), os.environ, name, Path(__file__).name)
    start_part(run, name)
    LOGGER.info("run %s: part %s; runtime %s", run.run_id, name, run.base.runtime.columns())
    if not run_part(run, name):
        return 1
    shards = (
        (shard_of(name),)
        if name.startswith(("r-shard-", "shard-", "r-dcn-"))
        or (name.startswith("dcn-") and name != "dcn-K")
        else ()
    )
    finish_part(run, name, shards)
    LOGGER.info("part %s finished", name)
    return 0


def main() -> int:
    """Run one step (--one), or one part once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    if args.one is not None:
        if not args.run_id or not args.kind:
            raise ValueError("--one needs --run-id and --kind")
        run_one(args.kind, args.one[0], args.one[1], args.run_id)
        return 0
    if not args.run:
        raise ValueError("give --run <part> or --one SHARD STEP")
    process = load_v2_process(get_paths(), os.environ)
    return run_once(
        process.paths.job_records_dir, os.environ, Path(__file__).name, lambda: run_job(args.run)
    )


if __name__ == "__main__":
    sys.exit(main())
