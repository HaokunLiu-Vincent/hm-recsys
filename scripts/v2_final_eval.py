"""CLI for v2-s5-m1: the ONE evaluation of T1-T4 (a v2 job on the CPU). NOT RUN IN v2-s5-m0.

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s5m1-eval \
        --milestone v2-s5-m1 --name s5m1-t --part t -- \
        python scripts/v2_final_eval.py --run t

Written and tested in v2-s5-m0 and run in v2-s5-m1 at m0's commit with no new code, after v1's
ticks T1-T4. The gate (hmrec.final_test.gate) opens the T weeks only in a job of v2-s5-m1, after a
passed rehearsal with this process's fingerprint of the code and the configs, with the frozen
predictions' sha256 checked and the access row written first; the result table is written once.
Runs once per job (hmrec.job_once), from committed code.

Exit code 0: the result table and the verdicts are written.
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

from hmrec.final_test.context import final_test_run  # noqa: E402
from hmrec.final_test.eval_settings import load_eval_settings  # noqa: E402
from hmrec.final_test.evaluate import evaluate_t, fingerprint  # noqa: E402
from hmrec.final_test.gate import open_t_evaluation  # noqa: E402
from hmrec.frozen_candidates.job import committed_stamp  # noqa: E402
from hmrec.gpu_compute.settings import load_gpu_compute_settings  # noqa: E402
from hmrec.job_once import run_once  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import get_paths  # noqa: E402
from hmrec.preranking.context import other_paths  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process, new_run_id, use_local_inputs  # noqa: E402

LOGGER = get_logger("scripts.v2_final_eval")
T_PART = "t"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The one evaluation of T1-T4 (v2-s5-m1).")
    parser.add_argument("--run", required=True, choices=(T_PART,), help="the part: t")
    return parser.parse_args()


def run_job() -> int:
    """The gate, then the evaluation; return 0."""
    project = get_paths()
    process = load_v2_process(project, os.environ)
    evaluation = load_eval_settings(project.final_eval_config_file)
    if process.paths.state_root != process.paths.other_state_root(evaluation.t.state):
        raise ValueError(f"the T evaluation runs on {evaluation.t.state}")
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    local, _ = use_local_inputs(process.paths, folder,
                                [process.paths.article_departments_manifest_file])  # fmt: skip
    m0_paths = other_paths(local, evaluation.predictions_state)
    run = final_test_run(process, m0_paths, stamp, (new_run_id(T_PART), Path(__file__).name))
    identity = (fingerprint(project.project_root, evaluation), stamp.git_commit,
                process.runtime.image_digest)  # fmt: skip
    permit = open_t_evaluation(evaluation, (m0_paths.state_root, local.state_root), identity)
    summary = evaluate_t(run, local, permit)
    LOGGER.info("the T evaluation is written: %s", summary["verdicts"])
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name, run_job)


if __name__ == "__main__":
    sys.exit(main())
