"""CLI for v2-s2-m2: train one option of part B and write its vectors (a GPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine n1-standard-8 \
        --threads all --timeout-minutes <limit> --state scratch/s2m2-r12 \
        --milestone v2-s2-m2 --name s2m2-train-sasrec-id-h20 --part sasrec_id_h20 -- \
        python scripts/v2_r12_train.py --option sasrec_id_h20

Builds the base's examples, trains the option on the job's device (the T4) with a checkpoint
after every epoch, then writes R12's vectors of every D week for every epoch
(hmrec.r12_search.train). Reads no label. Each option's job writes only its own folders and
tables (--part), so two run side by side. Runs once per job (hmrec.job_once).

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
from hmrec.r12_search.job import start_r12_run  # noqa: E402
from hmrec.r12_search.settings import find_training  # noqa: E402
from hmrec.r12_search.train import option_vectors, train_option  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train one option of the search of R12.")
    parser.add_argument("--option", required=True, help="a training of part B")
    return parser.parse_args()


def run_job(option_name: str) -> int:
    """Train and write the vectors; return 0."""
    run = start_r12_run(get_paths(), os.environ, f"train-{option_name}", Path(__file__).name)
    training = find_training(run.settings, option_name)
    train_option(run, training)
    option_vectors(run, training)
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
