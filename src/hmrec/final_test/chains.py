"""R6's and R12's chains of stage 5 (v2-s5-m0; docs/proposal.md §5.14; torch side, on the T4).

The chains of T1-T4 (parts chain-r6, chain-r12): from the kept model that predicts V4 (R6: part
C's chains/r6/V3/V3.pt; R12: stage 4's chains/r12/V3/V3.pt), each start checked by the sha256 of
its record and by the week its record says it predicts, the lock's update on V4, T1, T2 and T3 in
order, with part C's code (hmrec.frozen_candidates.chains.continue_r6 / continue_r12 with a
start). The model after the update on week w predicts the week after w, so the model of each T
week was trained only on purchases before its anchor. Each update reads only its week's
purchases, recorded first (label_access_chain_{chain}.csv); a job started again continues from
the last committed week.

The rehearsal of the update (parts r-chain-r6, r-chain-r12; the user's addition 2 of
2026-12-09): from the kept model that predicts V3, the update on V3 by the same path, into m0's
chains/{chain}/V3/. Then, exactly, the start must be the record's parent of the kept model that
predicts V4, and the update's new and replay rows must be the kept update's (the right model,
the right week). On V4, the two models are compared within the tolerances of the config by
hmrec.final_test.rehearsal (R6: the recall of each one's list at the lock's quota; R12: seq_dot
on V4's panel), which reads V4's labels; this module computes no metric.

Torch side; no lightgbm.
"""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from hmrec.csv_records import read_rows
from hmrec.final_test import rehearsal
from hmrec.final_test.context import FinalTestRun, frozen_view, week_view
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    CHECKS,
    FILE_COLUMNS,
    FILES,
    check_row,
    folder_rows,
    write_rows,
)
from hmrec.frozen_candidates.chains import (
    CHAIN_COLUMNS,
    CHAIN_TABLE,
    ChainStart,
    continue_r6,
    continue_r12,
)
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.lock import ChainModel
from hmrec.frozen_candidates.models import (
    load_r6_model,
    load_r12_model,
    r6_setup,
    r12_config,
    r12_tables,
)
from hmrec.frozen_candidates.steps import model_name
from hmrec.frozen_candidates.week import v1_inputs, vector_batches
from hmrec.gpu_compute.device import torch_device
from hmrec.locks import check_file_sha256
from hmrec.logging_utils import get_logger
from hmrec.preranking.context import r12_chain
from hmrec.preranking.sources import R12_VECTORS
from hmrec.r6_search.models import week_vectors as r6_week_vectors
from hmrec.r6_search.records import output_is_done, output_record, part_table_file, verified_folder
from hmrec.recall.build import twotower_chunks
from hmrec.recall.twotower.data import items_to_device
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_v2.sequential.infer import load_sequence_vectors
from hmrec.recall_v2.sequential.infer import week_vectors as r12_week_vectors
from hmrec.union_search.parts import part_files
from hmrec.vectors import UserItemVectors, dot_pairs

LOGGER = get_logger("final_test.chains")
R6, R12 = "r6", "r12"
R6_CHANNEL = "r6_twotower"
CPU = "cpu"
PANELS = "m0-panels"


def located(run: FinalTestRun, location: str) -> tuple[Path, str, Mapping[str, Any]]:
    """A kept model "<read state>/<path>": its file, its record's sha256 (checked), its record.

    Raises:
        ValueError: If the file differs from its record.
    """
    state, _, relative = location.partition("/")
    file = run.state(state).state_root / relative
    record = output_record(verified_folder(file.parent))
    sha256 = str(record["files"][file.name])
    check_file_sha256(file, sha256)
    return file, sha256, record


def lock_chain(run: FinalTestRun, chain: str) -> ChainModel:
    """The lock's chain: R6 in the union, R12 outside it (configs/v2/recall.lock.yaml)."""
    return run.m0.lock.chains[R6] if chain == R6 else r12_chain(run.m0.lock)


def continue_named(
    run: FinalTestRun,
    view: FrozenRun,
    chain: str,
    start: ChainStart,
    r12_deterministic: bool = False,
) -> None:
    """Part C's update code for one chain from `start`, on the job's device.

    r12_deterministic: R12's update runs with torch's deterministic algorithms (stage 6's setting,
    v2-s6-m3; R6's fine-tune does on Linux in any case).
    """
    torch_device(run.runtime)
    torch.set_num_threads(run.base.num_threads)
    if chain == R6:
        continue_r6(view, lock_chain(run, R6), start)
    else:
        continue_r12(view, lock_chain(run, R12), start, r12_deterministic)


def committed_prefix(view: FrozenRun, chain: str, weeks: tuple[str, ...]) -> list[str]:
    """The weeks whose model is committed in m0's state; they must be a prefix of `weeks`.

    Raises:
        ValueError: Otherwise.
    """
    done = [week for week in weeks if output_is_done(view.paths.chain_model_dir(chain, week))]
    if done != list(weeks[: len(done)]):
        raise ValueError(f"{chain}: the committed weeks {done} are not a prefix of {weeks}")
    return done


def chain_start(run: FinalTestRun, view: FrozenRun, chain: str) -> ChainStart:
    """Where a chain of T1-T4 resumes: its last model in m0's state, or the configured start.

    Raises:
        ValueError: If the update weeks are not the config's, or the start's record does not
            predict the configured week.
    """
    plan = run.settings.chains[chain]
    weeks = view.settings.update_weeks(view.manifest)
    if weeks != plan.update_weeks:
        raise ValueError(f"{chain} updates on {weeks}, the config says {plan.update_weeks}")
    done = committed_prefix(view, chain, weeks)
    if done:
        folder = view.paths.chain_model_dir(chain, done[-1])
        sha256 = str(output_record(folder)["files"][model_name(done[-1])])
        check_file_sha256(folder / model_name(done[-1]), sha256)
        return ChainStart(folder / model_name(done[-1]), sha256, weeks[len(done) :], False)
    file, sha256, record = located(run, plan.start)
    if record.get("predicts") != plan.start_predicts:
        raise ValueError(f"{plan.start} predicts {record.get('predicts')}, not "
                         f"{plan.start_predicts}")  # fmt: skip
    LOGGER.info("%s: starting from %s (sha256 %s)", chain, plan.start, sha256)
    return ChainStart(file, sha256, weeks, False)


def run_t_chain(run: FinalTestRun, part: str, chain: str, r12_deterministic: bool = False) -> None:
    """The chain of T1-T4, then its files and checks (each model predicts its target)."""
    plan = run.settings.chains[chain]
    view = frozen_view(run, run.settings.targets, plan.update_weeks[0])
    start = chain_start(run, view, chain)
    if start.weeks:
        continue_named(run, view, chain, start, r12_deterministic)
    files, checks = [], []
    parent = located(run, plan.start)[1]
    for week, target in zip(plan.update_weeks, run.settings.targets, strict=True):
        folder = verified_folder(view.paths.chain_model_dir(chain, week))
        record = output_record(folder)
        if record["predicts"] != target or record["parent_sha256"] != parent:
            raise ValueError(
                f"{chain}/{week}: predicts {record['predicts']} from "
                f"{record['parent_sha256']}, expected {target} from {parent}"
            )
        parent = str(record["files"][model_name(week)])
        files += folder_rows(part, f"chain_{chain}", target, folder, run.paths.state_root)
        checks.append(check_row(part, target, "chain", f"updated on {week} from the parent"))
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)


# ---------------------------------------------------------------- the rehearsal of the update


def update_row(results: Path, chain: str, week: str) -> Mapping[str, str]:
    """The last row of a state's chain_{chain}.csv for the update on `week`.

    Raises:
        ValueError: If the table holds no such row.
    """
    rows = [row for row in read_rows(results / f"{CHAIN_TABLE}_{chain}.csv", CHAIN_COLUMNS)
            if row["trained_week"] == week]  # fmt: skip
    if not rows:
        raise ValueError(f"{results}: no update of {chain} on {week}")
    return rows[-1]


def rehearsed_update(run: FinalTestRun, chain: str) -> tuple[Path, str]:
    """The update on V3 by the stage-5 path (committed once): the model file and its sha256."""
    spec = run.settings.chain_rehearsals[chain]
    view = frozen_view(run, (run.settings.rehearsal_week,), spec.update_week)
    folder = view.paths.chain_model_dir(chain, spec.update_week)
    if not output_is_done(folder):
        file, sha256, record = located(run, spec.start)
        if record.get("predicts") != spec.update_week:
            raise ValueError(f"{spec.start} predicts {record.get('predicts')}, not "
                             f"{spec.update_week}")  # fmt: skip
        continue_named(run, view, chain, ChainStart(file, sha256, (spec.update_week,), False))
    record = output_record(verified_folder(folder))
    return folder / model_name(spec.update_week), str(record["files"][model_name(spec.update_week)])


def exact_update_checks(run: FinalTestRun, part: str, chain: str) -> list[dict[str, str]]:
    """The right start model and the right week: the parent and the update's rows, exactly.

    Raises:
        ValueError: If one differs.
    """
    spec = run.settings.chain_rehearsals[chain]
    _, start_sha, _ = located(run, spec.start)
    _, _, kept = located(run, spec.compare_with)
    if kept["parent_sha256"] != start_sha or kept["predicts"] != run.settings.rehearsal_week:
        raise ValueError(f"{chain}: the kept model's parent {kept['parent_sha256']} is not the "
                         f"start {start_sha}")  # fmt: skip
    mine = update_row(run.results, chain, spec.update_week)
    kept_state = run.state(spec.compare_with.partition("/")[0])
    theirs = update_row(kept_state.state_root / "results", chain, spec.update_week)
    for field in ("parent_sha256", "n_new", "n_replay"):
        if mine[field] != theirs[field]:
            raise ValueError(f"{chain}: the rehearsed update's {field} {mine[field]} is not the "
                             f"kept update's {theirs[field]}")  # fmt: skip
    detail = f"parent {start_sha}; new rows {mine['n_new']}, replay rows {mine['n_replay']}"
    return [check_row(part, run.settings.rehearsal_week, "update_exact", detail)]


def r6_vectors_of(run: FinalTestRun, view: FrozenRun, model: tuple[Path, str]) -> UserItemVectors:
    """R6's vectors of V4's queries and every article, from a model file, on the CPU.

    On the CPU, as part C's week jobs computed the kept vectors: the two models are compared,
    not two devices.
    """
    week = run.settings.rehearsal_week
    view = replace(view, device=CPU)
    setup = r6_setup(view, lock_chain(run, R6))
    resources = load_r6_model(view, setup, *model)
    queries = read_week_queries(run.state("candidates"), week)
    chunk = twotower_chunks(run.base).encode_queries
    inputs = v1_inputs(view, run.manifest.get(week))
    return r6_week_vectors(resources, setup.config, queries, inputs, chunk)


def r6_list(run: FinalTestRun, view: FrozenRun, vectors: UserItemVectors) -> pl.DataFrame:
    """R6's list of V4 at the lock's quota from vectors, by part C's own scoring path."""
    week = run.settings.rehearsal_week
    queries = read_week_queries(run.state("candidates"), week).sort("query_id")
    pool = v1_inputs(view, run.manifest.get(week)).active_pool
    return pl.concat(list(vector_batches(view, queries, (vectors, pool), R6_CHANNEL)))


def rehearse_r6(run: FinalTestRun, part: str) -> None:
    """r-chain-r6: the update on V3, its exact checks, and the two lists of V4 compared."""
    rehearsed = rehearsed_update(run, R6)
    checks = exact_update_checks(run, part, R6)
    spec = run.settings.chain_rehearsals[R6]
    view = frozen_view(run, (run.settings.rehearsal_week,), spec.update_week)
    kept_file, kept_sha, _ = located(run, spec.compare_with)
    lists = {"kept": r6_list(run, view, r6_vectors_of(run, view, (kept_file, kept_sha))),
             "rehearsed": r6_list(run, view, r6_vectors_of(run, view, rehearsed))}  # fmt: skip
    frozen_folder = run.state("candidates").search_week_dir(run.settings.rehearsal_week)
    frozen = pl.concat(
        [pl.read_parquet(path) for path in part_files(verified_folder(frozen_folder / R6_CHANNEL))]
    )
    ranking, _ = week_view(run, run.settings.rehearsal_week)
    checks += rehearsal.compare_r6_lists(run, ranking, part, (lists, frozen))
    folder = verified_folder(run.paths.chain_model_dir(R6, spec.update_week))
    files = folder_rows(part, "chain_r6", run.settings.rehearsal_week, folder,
                        run.paths.state_root)  # fmt: skip
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)


def r12_vectors_of(run: FinalTestRun, view: FrozenRun, model: tuple[Path, str]) -> UserItemVectors:
    """R12's vectors of V4's queries and every article, from a model file, on the CPU.

    On the CPU, as stage 4's week jobs computed the kept vectors.
    """
    week = run.settings.rehearsal_week
    view = replace(view, device=CPU)
    chain = lock_chain(run, R12)
    config, tables = r12_config(view, chain), r12_tables(view)
    loaded = load_r12_model(view, config, tables, *model)
    features = items_to_device(tables.items, torch.device(view.device))
    queries = read_week_queries(run.state("candidates"), week)
    with torch.no_grad():
        return r12_week_vectors(loaded, features, queries,
                                v1_inputs(view, run.manifest.get(week)),
                                twotower_chunks(run.base).encode_queries)  # fmt: skip


def panel_dots(run: FinalTestRun, vectors: UserItemVectors) -> np.ndarray:
    """float32 [pairs]: seq_dot over V4's panel (stage 4's m0-panels), in the panel's order."""
    week = run.settings.rehearsal_week
    folder = run.state("ranking").prerank_search_dir(PANELS, week)
    pairs = pl.concat([pl.read_parquet(path, columns=["query_id", "article_idx"])
                       for path in part_files(verified_folder(folder))])  # fmt: skip
    queries = read_week_queries(run.state("candidates"), week).select("query_id", "customer_idx")
    joined = pairs.join(queries, on="query_id", how="left", maintain_order="left")
    return dot_pairs(vectors, joined["customer_idx"].to_numpy(), joined["article_idx"].to_numpy(),
                     run.m0.settings.pair_chunk_size)  # fmt: skip


def rehearse_r12(run: FinalTestRun, part: str) -> None:
    """r-chain-r12: the update on V3, its exact checks, and seq_dot on V4's panel compared."""
    rehearsed = rehearsed_update(run, R12)
    checks = exact_update_checks(run, part, R12)
    spec = run.settings.chain_rehearsals[R12]
    view = frozen_view(run, (run.settings.rehearsal_week,), spec.update_week)
    kept_vectors = load_sequence_vectors(verified_folder(
        run.state("ranking").prerank_output_dir(run.settings.rehearsal_week, R12_VECTORS)
    ), run.settings.rehearsal_week)  # fmt: skip
    previous = located(run, spec.start)
    dots = {"kept": panel_dots(run, kept_vectors),
            "rehearsed": panel_dots(run, r12_vectors_of(run, view, rehearsed)),
            "week_before": panel_dots(run, r12_vectors_of(run, view, previous[:2]))}  # fmt: skip
    checks += rehearsal.compare_seq_dots(run, part, dots)
    folder = verified_folder(run.paths.chain_model_dir(R12, spec.update_week))
    files = folder_rows(part, "chain_r12", run.settings.rehearsal_week, folder,
                        run.paths.state_root)  # fmt: skip
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)


def chain_table_file(run: FinalTestRun, chain: str) -> Path:
    """m0's chain_{chain}.csv (part C's table, written by its update code)."""
    return part_table_file(run.paths, CHAIN_TABLE, chain)
