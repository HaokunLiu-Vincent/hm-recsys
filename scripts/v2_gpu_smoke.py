"""CLI for v2-s1-m2: the smoke test of a GPU job (a v2 job on the GPU profile).

    bash infra/operate.sh v2-submit --digest sha256:<digest of the GPU image> \
        --machine n1-standard-8 --threads all --timeout-minutes 20 \
        --state scratch/s1m2-gpu-smoke --milestone v2-s1-m2 --name s1m2-gpu-smoke \
        -- python scripts/v2_gpu_smoke.py

Runs the checks of hmrec.gpu_compute.smoke (CUDA, the build's kernels, a product on the
GPU, nvidia-smi, implicit's GPU module, the mount, the runtime record) and appends one
row per check to {state}/results/gpu_smoke.csv. Runs only as a v2 job, from committed
code.

Exit code 0: every required check passed. 1: the GPU image does not work here.
"""

from hmrec.threads import configure_polars_threads

configure_polars_threads()

import logging  # noqa: E402  (after the thread setup above)
import os  # noqa: E402
import sys  # noqa: E402

import torch  # noqa: E402

from hmrec.csv_records import append_row  # noqa: E402
from hmrec.git_state import git_state  # noqa: E402
from hmrec.gpu_compute.records import SMOKE_COLUMNS, SMOKE_TABLE  # noqa: E402
from hmrec.gpu_compute.smoke import required_passed, smoke_checks  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import get_paths  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process, new_run_id, require_committed  # noqa: E402
from hmrec.run_records import RunStamp  # noqa: E402

LOGGER = get_logger("scripts.v2_gpu_smoke")


def main() -> None:
    """Run the checks, write their rows, and exit 1 if a required check failed."""
    setup_logging(logging.INFO)
    project = get_paths()
    process = load_v2_process(project, os.environ)
    commit, dirty = git_state(project.project_root, project.results_root)
    require_committed(RunStamp(commit, dirty))
    torch.set_num_threads(process.base.num_threads)
    run_id = new_run_id("gpu-smoke")
    table = process.paths.diagnosis_table_file(SMOKE_TABLE)
    checks = smoke_checks(process.paths, process.runtime)
    for check in checks:
        LOGGER.info("%-12s %-5s %s", check.name, check.ok, check.value)
        row = {
            "run_id": run_id,
            "check": check.name,
            "value": check.value,
            "ok": str(check.ok),
            "machine_type": process.runtime.machine_type,
            "image_digest": process.runtime.image_digest,
            "git_commit": commit,
        }
        append_row(table, SMOKE_COLUMNS, row)
    if not required_passed(checks):
        LOGGER.error("a required check failed: the GPU image does not work here")
        sys.exit(1)
    LOGGER.info("every required check passed; table %s", table)


if __name__ == "__main__":
    main()
