"""The LightGBM parts of v2-s4-m3 (docs/proposal.md §5.13; LightGBM side).

configs/v2/ranking_final.yaml. A job runs one part that the walk (hmrec.ranking.final_plan) names
as runnable, on c4-highcpu-16.

    diag-f012, diag-f013, seed43, seed44
        m1's code unchanged (hmrec.ranking.lgb_search.run_part), through m1's context on m3's state
        (hmrec.ranking.final_context.FinalRun.lgb_view): each run is S2-f1's recorded configuration
        (m1's records) with the run's groups, seed, trees and reading step. m1's tables and folders
        are written into m3's state (search_*_{part}, ranking_search/{run}/{target}/)
    lock-lgb
        the lock's check of the LightGBM arm: for each target, S2-f1's model (m1's state, its
        folder checked against its record and its sha256 against the lock) scored again at the
        lock's 600 trees (hmrec.ranking.lgb_rescore.rescore_target), measured, and its sums
        compared with m1's record at 600 trees EXACTLY in every slice; the scores kept in m3's
        state (ranking_final/lock-lgb/{target}/), the record last; then final_*_lock-lgb

LightGBM side: this module never imports torch (AGENTS.md §5).
"""

from dataclasses import replace

import lightgbm as lgb

from hmrec.r6_search.records import commit_folder, output_is_done, output_record, verified_folder
from hmrec.ranking.final_context import (
    FinalRun,
    final_status,
    require_machine,
    write_models_and_part,
)
from hmrec.ranking.final_lock import lock_model, read_lock
from hmrec.ranking.final_plan import require_runnable
from hmrec.ranking.final_records import (
    CHECK_COLUMNS,
    CHECKS,
    SUM_COLUMNS,
    SUMS,
    sum_rows,
    table_file,
)
from hmrec.ranking.final_settings import LOCK_LGB
from hmrec.ranking.lgb_rescore import (
    LGB_TIMING_COLUMNS,
    arm_config,
    rescore_target,
    same_as_m1,
    timing_row,
)
from hmrec.ranking.lgb_search import MODEL_FILE, run_part
from hmrec.ranking.records import write_once
from hmrec.ranking.search_inputs import Features
from hmrec.ranking.search_measure import PRERANK, point_sums, prerank_check
from hmrec.ranking.search_plan import JobPart, RunSpec
from hmrec.ranking.search_records import load_book
from hmrec.ranking.search_settings import RunConfig

LGB_TIMING = "final_lgb_timing"
LOCK_RUN = "lock-lightgbm"
STAGE = "v2-s4-m3"


def s2f1_config(run: FinalRun, trees: int) -> RunConfig:
    """S2-f1's recorded configuration (m1's records) with `trees` trees."""
    book = load_book(run.m1_paths.state_root / "results")
    return arm_config(book.configs[run.settings.sources["lightgbm"].run], trees)


def run_specs(run: FinalRun, names: tuple[str, ...]) -> tuple[RunSpec, ...]:
    """The part's runs: S2-f1's configuration with each run's groups, seed, trees and step."""
    specs = []
    for name in names:
        spec = run.settings.lightgbm_runs[name]
        config = replace(s2f1_config(run, spec.max_trees), groups=spec.groups, seed=spec.seed,
                         read_every=spec.read_every)  # fmt: skip
        specs.append(RunSpec(name, STAGE, config))
    return tuple(specs)


def run_lightgbm_part(run: FinalRun, name: str) -> None:
    """A LightGBM run part through m1's code (see the module docstring).

    Raises:
        ValueError: If the part is not a LightGBM run part, is not runnable now, or the job runs
            on another machine.
    """
    if name not in run.settings.parts_of("lightgbm"):
        raise ValueError(f"{name} is not a LightGBM run part")
    part = run.settings.part(name)
    require_runnable(final_status(run), name)
    require_machine(run, part)
    run_part(run.lgb_view(), JobPart(name, run_specs(run, part.runs), part.targets))


def lock_lgb_target(run: FinalRun, target: str, lock: dict) -> None:
    """Score one target with the locked LightGBM arm, check it against m1's record, commit it.

    Raises:
        ValueError: If the model's sha256 is not the lock's, or a sum differs from the record.
    """
    view = run.dcn_view().dcn
    trees = int(lock["lightgbm"]["trees"])
    config = s2f1_config(run, trees)
    features = Features(tuple(lock["lightgbm"]["columns"]), (), "")
    folder = verified_folder(run.m1_paths.ranking_search_dir(run.settings.lock.lightgbm_run,
                                                             target))  # fmt: skip
    key, sha256 = lock_model(lock, "lightgbm", target)
    if output_record(folder)["files"][MODEL_FILE] != sha256:
        raise ValueError(f"{target}: the model's sha256 is not the lock's ({key})")
    booster = lgb.Booster(model_file=str(folder / MODEL_FILE))
    memory: list[dict[str, str]] = []
    sums, prerank, seconds, rows = rescore_target(view, target, (booster, config, features),
                                                  memory, part=LOCK_LGB)  # fmt: skip
    book = load_book(run.m1_paths.state_root / "results")
    tolerance = run.search.measure.prerank_check_tolerance
    checks = {
        "m1_record": same_as_m1(sums, book.sums, (run.settings.lock.lightgbm_run, target, trees)),
        PRERANK: prerank_check(prerank, table_file(run.m0_results, "baselines", "labels"), target,
                               tolerance),
        "model": f"sha256 {sha256} of {key}, the lock's",
    }  # fmt: skip
    record = {
        "sums": sum_rows(LOCK_RUN, target, point_sums(sums)), "memory": memory,
        "timing": [timing_row(view, LOCK_RUN, target, (trees, seconds, rows))],
        "checks": [{"run": LOCK_RUN, "target": target, "check": name, "passed": "True",
                    "detail": detail} for name, detail in checks.items()],
        "model": key,
    }  # fmt: skip
    staging = view.paths.ranking_dcn_staging_dir(run.m0.run_id) / target
    fields = {**record, "run": LOCK_RUN, "target": target, "run_id": run.m0.run_id}
    commit_folder(staging, run.paths.ranking_final_dir(LOCK_LGB, target), fields)


def run_lock_lgb(run: FinalRun) -> None:
    """lock-lgb (see the module docstring); its tables, each once, the parts row last.

    Raises:
        ValueError: If the part is not runnable now, the job runs elsewhere, or a check fails.
    """
    part = run.settings.part(LOCK_LGB)
    require_runnable(final_status(run), LOCK_LGB)
    require_machine(run, part)
    lock = read_lock(run.paths.project_root, run.lock_file)
    for target in part.targets:
        if not output_is_done(run.paths.ranking_final_dir(LOCK_LGB, target)):
            lock_lgb_target(run, target, lock)
    records = [output_record(run.paths.ranking_final_dir(LOCK_LGB, target))
               for target in part.targets]  # fmt: skip
    write_once(table_file(run.results, SUMS, LOCK_LGB), SUM_COLUMNS,
               [row for record in records for row in record["sums"]])  # fmt: skip
    write_once(table_file(run.results, CHECKS, LOCK_LGB), CHECK_COLUMNS,
               [row for record in records for row in record["checks"]])  # fmt: skip
    write_once(table_file(run.results, LGB_TIMING, LOCK_LGB), LGB_TIMING_COLUMNS,
               [row for record in records for row in record["timing"]])  # fmt: skip
    write_models_and_part(run, LOCK_LGB, LOCK_RUN)
