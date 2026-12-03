"""CLI for v2-s2-m1: train one option of part B and write its vectors (a GPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine n1-standard-8 \
        --threads all --timeout-minutes <limit> --state scratch/s2m1-r6 \
        --milestone v2-s2-m1 --name s2m1-train-baseline --part baseline -- \
        python scripts/v2_r6_train.py --option baseline

Trains the option on the job's device (the T4) with a checkpoint after every epoch, then
writes R6's vectors of every D week for every epoch (hmrec.r6_search.train). --option
v1_base trains nothing: it writes the vectors of v1's locked base model (the reference of
the ablation). --option combination reads its changes from round 1's table. Reads no label.
Each option's job writes only its own folders and tables (--part), so two run side by side.
Runs once per job (hmrec.job_once).

Exit code 0: the model and every epoch's vectors exist.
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
from hmrec.logging_utils import setup_logging  # noqa: E402
from hmrec.paths import get_paths  # noqa: E402
from hmrec.r6_search.job import start_search_run  # noqa: E402
from hmrec.r6_search.settings import V1_BASE, find_training  # noqa: E402
from hmrec.r6_search.stages import all_trainings  # noqa: E402
from hmrec.r6_search.train import (  # noqa: E402
    epochs_of,
    option_vectors,
    reference_vectors,
    train_option,
)
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train one option of the search of R6.")
    parser.add_argument("--option", required=True, help="a training of part B, or v1_base")
    return parser.parse_args()


def run_job(option_name: str) -> int:
    """Train (or only encode, for v1_base) and write the vectors; return 0."""
    run = start_search_run(get_paths(), os.environ, f"train-{option_name}", Path(__file__).name)
    if option_name == V1_BASE:
        reference_vectors(run)
        return 0
    option = find_training(all_trainings(run), option_name)
    train_option(run, option)
    option_vectors(run, option, epochs_of(run.lock_config))
    return 0


def main() -> int:
    """Run the option once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(
        process.paths.job_records_dir, os.environ, Path(__file__).name, lambda: run_job(args.option)
    )


if __name__ == "__main__":
    sys.exit(main())
