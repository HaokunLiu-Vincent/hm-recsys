"""CLI for stage 6 (v2-s6-m1): one task of the weekly tick, one of its steps, or the bootstrap.

A pipeline task (run by the pipeline, docs/mlops_v2.md §4.2):

    python scripts/v2_tick.py --task <task> --plan <guard's plan> --run <run> \
        --task-id <task id> --pipeline-digest <digest> --gpu-digest <digest> \
        [--shard <shard>] [--fail-task <task:step>] [--output <file>] [--served <order>]

One step of o5-shard, in its own process (started by the task):

    python scripts/v2_tick.py --one <shard> <step> --kind <kind> --plan <plan> --state <name> \
        --run-id <run id>

The bootstrap of a pipeline state, once, before its first tick (a v2 job):

    bash infra/operate.sh v2-submit ... --state states/<pipeline state> -- \
        python scripts/v2_tick.py --bootstrap

One part of m1's acceptance (docs/mlops_v2.md §14.1), once, after the ticks it compares (a v2
job; t4 after the T4 tick, close and chains after the close-only tick):

    bash infra/operate.sh v2-submit ... --state states/s6m1-rehearsal -- \
        python scripts/v2_tick.py --compare t4|close|chains

Retention of a closed full-customer week (docs/mlops_v2.md §13.1): it LISTS by default; with
--delete it deletes exactly what it lists, only after the user's word (AGENTS.md §13):
    bash infra/operate.sh v2-submit ... --state states/<pipeline state> -- \
        python scripts/v2_tick.py --retention <closed week's anchor> [--delete]

c3-samples' move of the buyers' rows timed at full size, and m2's two published releases read with
this code (v2-s6-m3; each on a state of its own):

    bash infra/operate.sh v2-submit ... --state states/s6m3-move -- \
        python scripts/v2_tick.py --time-move
    bash infra/operate.sh v2-submit ... --state states/s6m3-releases -- \
        python scripts/v2_tick.py --read-releases

Supersede an open attempt that new code replaces (a person's decision; docs/mlops_v2.md §6.3):

    bash infra/operate.sh v2-submit ... --state states/<pipeline state> -- \
        python scripts/v2_tick.py --supersede <anchor> --attempt <n> --reason "<why>"

A task runs once per job (hmrec.job_once, keyed by the task's id), from committed code. Exit
code 0: the task finished (or was finished before).
"""

# Thread setup. This MUST run before polars (or any hmrec module that imports
# polars) is imported: polars reads POLARS_MAX_THREADS only once, at import time.
from hmrec.threads import configure_polars_threads

configure_polars_threads()

import argparse  # noqa: E402  (after the thread setup above, see comment)
import logging  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from collections.abc import Callable  # noqa: E402
from pathlib import Path  # noqa: E402

from hmrec.job_once import JOB_KEY_VARIABLE, run_once  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import PIPELINE_STATE_ROOT_VARIABLE, ProjectPaths, get_paths  # noqa: E402
from hmrec.tick_v2.compare import PARTS as COMPARE_PARTS  # noqa: E402
from hmrec.tick_v2.guard import decode_plan  # noqa: E402
from hmrec.tick_v2.job import (  # noqa: E402
    SHARD_KINDS,
    TaskArgs,
    run_bootstrap,
    run_compare,
    run_probe,
    run_retention,
    run_shard_step,
    run_supersede,
    run_task,
    step_view,
    unit_name,
)
from hmrec.tick_v2.move_timing import run_move_timing  # noqa: E402
from hmrec.tick_v2.read_releases import run_release_reading  # noqa: E402
from hmrec.tick_v2.task import try_key  # noqa: E402

LOGGER = get_logger("scripts.v2_tick")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One task of the tick (v2-s6-m1).")
    parser.add_argument("--task", help="the task's name (configs/v2/tick.yaml)")
    parser.add_argument("--plan", default="", help="guard's plan (JSON)")
    parser.add_argument("--run", default="", help="the pipeline run's number")
    parser.add_argument("--task-id", default="", help="the pipeline task's id")
    parser.add_argument("--shard", default="", help="the shard of a loop task")
    parser.add_argument("--fail-task", default="", help="a failure injected on purpose")
    parser.add_argument("--pipeline-digest", default="", help="the pipeline image's digest")
    parser.add_argument("--gpu-digest", default="", help="the GPU image's digest")
    parser.add_argument("--output", default="", help="where guard, o4-ready and o7-decide write")
    parser.add_argument("--served", default="", help="o8-publish: o7-decide's answer")
    parser.add_argument("--shards-output", default="", help="guard: the shards' list")
    parser.add_argument("--opens-output", default="", help="guard: does the tick open a week")
    parser.add_argument("--ticks-output", default="", help="guard: is there a tick at all")
    parser.add_argument("--probe", action="store_true", help="one item of the quota probe")
    parser.add_argument("--item", default="", help="the probe's item")
    parser.add_argument("--one", nargs=2, metavar=("SHARD", "STEP"), help="run ONE step")
    parser.add_argument("--kind", choices=SHARD_KINDS, help="the --one step's kind")
    parser.add_argument("--state", default="", help="the --one step's pipeline state")
    parser.add_argument("--run-id", default="", help="the --one step's run")
    parser.add_argument("--bootstrap", action="store_true", help="build the bootstrap state")
    parser.add_argument("--compare", choices=COMPARE_PARTS, help="one part of m1's acceptance")
    parser.add_argument("--supersede", metavar="ANCHOR", help="supersede an open attempt")
    parser.add_argument("--attempt", type=int, default=0, help="the attempt to supersede")
    parser.add_argument("--reason", default="", help="why the attempt is superseded")
    parser.add_argument("--retention", metavar="ANCHOR", help="list a closed week's intermediates")
    parser.add_argument("--delete", action="store_true", help="retention: delete what it lists")
    parser.add_argument("--time-move", action="store_true", help="time c3-samples' move (part F)")
    parser.add_argument("--read-releases", action="store_true", help="read m2's two releases")
    return parser.parse_args()


def task_args(args: argparse.Namespace) -> TaskArgs:
    """The task's arguments."""
    return TaskArgs(
        args.task,
        args.plan,
        args.run,
        args.task_id,
        args.shard,
        args.fail_task,
        (args.pipeline_digest, args.gpu_digest),
        args.output,
        args.served,
        (args.shards_output, args.opens_output, args.ticks_output),
    )


def hand_job(
    args: argparse.Namespace, project: ProjectPaths, script: Path
) -> Callable[[], int] | None:
    """The job a person starts with infra/operate.sh v2-submit; None for a pipeline's task."""
    if args.supersede:
        return lambda: run_supersede(project, os.environ, args.supersede, args.attempt, args.reason)
    if args.retention:
        return lambda: run_retention(project, os.environ, args.retention, args.delete)
    if args.time_move:
        return lambda: run_move_timing(project, os.environ)
    if args.read_releases:
        return lambda: run_release_reading(project, os.environ)
    if args.compare:
        return lambda: run_compare(project, os.environ, args.compare, str(script))
    if args.bootstrap:
        return lambda: report(run_bootstrap(project, os.environ, script.name))
    return None


def main() -> int:
    """Run one step (--one), one job a person started, or one pipeline task, once per job."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    script = Path(__file__)
    if args.one:
        shard, step = args.one
        view = step_view(
            project,
            os.environ,
            decode_plan(args.plan),
            (args.state, shard),
            (args.run_id, script.name),
        )
        run_shard_step(view, args.kind, shard, step)
        return 0
    state_root = Path(os.environ[PIPELINE_STATE_ROOT_VARIABLE])
    if args.probe:
        environment = {**os.environ, JOB_KEY_VARIABLE: try_key(f"probe-{args.item}", args.task_id)}
        return run_once(
            state_root / "jobs",
            environment,
            script.name,
            lambda: run_probe(project, os.environ, args.item, args.run),
        )
    job = hand_job(args, project, script)
    if job is not None:
        return run_once(state_root / "jobs", os.environ, script.name, job)
    environment = {
        **os.environ,
        JOB_KEY_VARIABLE: try_key(unit_name(args.task, args.shard), args.task_id),
    }
    return run_once(
        state_root / "jobs",
        environment,
        script.name,
        lambda: run_task(project, os.environ, task_args(args), script),
    )


def report(record: dict[str, object]) -> int:
    """Log what the bootstrap copied; 0."""
    files = record["files"]
    count = len(files) if isinstance(files, list) else 0
    LOGGER.info("bootstrap: %d files, %s bytes", count, record["bytes"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
