"""A feature is traced to its checkpoint, and a release holds only its own (v2-s6-m3, part D).

A K tick of a made-up full-customer state with two shards, after a T4 tick:

    T4's work state   chains/<c>/T3 (it predicted T4), search/T4/r5_factors (T4's fit)
    K's work state    chains/<c>/T4 (it predicts K), search/K/r5_factors (K's fit); per shard S01,
                      S02: the vectors, the factors' rows, R4's lists, the table, the wide table;
                      T4's two samples folders, made from the moved buyers' table and wide table

Every folder is committed with stage 2-5's commit_folder, and every trace is written by the
functions the steps call (table_sources, carried, merged).
"""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from tick_v2_example import K, commit, state_paths

from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import output_record
from hmrec.ranking.trace import (
    FROZEN,
    MADE_FROM,
    SOURCES,
    carried,
    merged,
    models_of,
    record_sha256,
    source_folders,
    table_sources,
)
from hmrec.tick_v2.release_trace import check_trace
from hmrec.tick_v2.settings import file_sha256
from hmrec.tick_v2.view import PREV, TickView, TickWeek, chain_plans

T4_WORK, K_WORK = "s6m3-smoke-20200916-a1", "s6m3-smoke-20200923-a1"
WINDOW = ("T1", "T2", "T3", "T4")
SHARDS = ("S01", "S02")


def chain_file(paths: RecallDiagnosisPaths, chain: str, week: str) -> Path:
    """A chain's checkpoint of a work state (its content names the state, the chain, the week)."""
    file = paths.chain_model_dir(chain, week) / f"{week}.pt"
    if not file.exists():
        content = f"{paths.state_root.name} {chain} {week}".encode()
        commit(file.parent, {file.name: content}, {"predicts": "?"})
    return file


def fit(paths: RecallDiagnosisPaths, week: str) -> Path:
    """The week's one R5 fit."""
    folder = paths.search_week_dir(week) / "r5_factors"
    if not folder.exists():
        commit(folder, {"item_vectors.npy": f"{paths.state_root.name} {week}".encode()}, {})
    return folder


def write_shard(paths: RecallDiagnosisPaths, shard: str, week: str, trained: str) -> None:
    """A shard's four sources, its table and its wide table, traced as the steps trace them."""
    folders = source_folders(paths, paths, shard)
    for chain in ("r6", "r12"):
        model = {"model_sha256": file_sha256(chain_file(paths, chain, trained))}
        commit(folders[chain], {"user_vectors.npy": f"{shard} {chain}".encode()}, model)
    commit(folders["r5"], {"user_vectors.npy": shard.encode()},
           {"fit_record_sha256": record_sha256(fit(paths, week))})  # fmt: skip
    commit(folders["r4"], {"neighbors.parquet": shard.encode()}, {})
    table = paths.prerank_output_dir(shard, "table")
    commit(table, {"part-00000.parquet": shard.encode()}, {SOURCES: table_sources(folders)})
    commit(paths.ranking_output_dir(shard, "wide"), {"part-00000.parquet": shard.encode()},
           carried(table))  # fmt: skip


def write_samples(closed: RecallDiagnosisPaths, own: RecallDiagnosisPaths) -> None:
    """T4's moved table and wide table in K's work state, and the two samples made from them."""
    for folder, target_of in (("table", RecallDiagnosisPaths.prerank_output_dir),
                              ("wide", RecallDiagnosisPaths.ranking_output_dir)):  # fmt: skip
        records = [output_record(target_of(closed, shard, folder)) for shard in SHARDS]
        moved = commit(target_of(own, "T4", folder), {"part-00000.parquet": folder.encode()},
                       {SOURCES: merged(records)})  # fmt: skip
        commit(target_of(own, "T4", "samples"), {"part-00000.parquet": b"s"}, carried(moved))


def k_view(tmp_path: Path) -> TickView:
    """The parts of the K tick's view the check reads, over the two work states."""
    closed, own = state_paths(tmp_path, T4_WORK), state_paths(tmp_path, K_WORK)
    for shard in SHARDS:
        write_shard(closed, shard, "T4", "T3")
        write_shard(own, shard, "K", "T4")
    write_samples(closed, own)
    tick = TickWeek("K", K, "v2-s6-m3", f"states/{K_WORK}", "states/s6m3-smoke-boot",
                    f"states/{T4_WORK}", {"T4": "own"})  # fmt: skip
    settings = SimpleNamespace(windows={"K": WINDOW}, chains=chain_plans(tick, WINDOW))
    view = SimpleNamespace(tick=tick, paths=own, settings=settings,
                           state=lambda name: {PREV: closed}[name])  # fmt: skip
    return cast(TickView, view)


def checkpoints(view: TickView) -> dict[str, Path]:
    """The K tick's two checkpoints."""
    return {chain: chain_file(view.paths, chain, "T4") for chain in ("r6", "r12")}


def test_a_release_made_from_its_own_checkpoints_passes(tmp_path: Path) -> None:
    view = k_view(tmp_path)
    check = check_trace(view, SHARDS, checkpoints(view))
    assert check.passed and check.name == "trace", check.detail
    own = file_sha256(chain_file(view.paths, "r12", "T4"))
    assert f"r12 {own[:12]}" in check.detail and "the closed week: T4" in check.detail


def rewrite(folder: Path, change: Callable[[dict[str, Any]], None]) -> None:
    """Commit the folder again with a changed record (a made-up wrong output)."""
    record = output_record(folder)
    change(record)
    files = {path.name: path.read_bytes() for path in folder.iterdir()}
    for path in folder.iterdir():
        path.unlink()
    folder.rmdir()
    RecallDiagnosisPaths.r6_record_file(folder).unlink()
    commit(folder, files, {key: value for key, value in record.items() if key != "files"})


def another_model(record: dict[str, Any]) -> None:
    """R12's vectors came from another checkpoint."""
    record[SOURCES]["r12"]["model_sha256"] = "f" * 64


@pytest.mark.parametrize(
    ("folder_of", "problem"),
    [
        (lambda paths: paths.prerank_output_dir("S02", "table"), "S02's table"),
        (lambda paths: paths.ranking_output_dir("S01", "wide"), "S01's wide table"),
        (lambda paths: paths.prerank_output_dir("T4", "samples"), "T4's prerank samples"),
        (lambda paths: paths.ranking_output_dir("T4", "samples"), "T4's ranking samples"),
    ],
)
def test_an_output_of_another_checkpoint_is_refused(
    tmp_path: Path, folder_of: Callable[[RecallDiagnosisPaths], Path], problem: str
) -> None:
    view = k_view(tmp_path)
    rewrite(folder_of(view.paths), another_model)
    check = check_trace(view, SHARDS, checkpoints(view))
    assert not check.passed and problem in check.detail


def test_a_wide_table_made_from_another_table_is_refused(tmp_path: Path) -> None:
    view = k_view(tmp_path)
    # The table was made again after the wide table: the same models, another record.
    rewrite(view.paths.prerank_output_dir("S01", "table"), lambda record: record.update(rows=5))
    check = check_trace(view, SHARDS, checkpoints(view))
    assert not check.passed and 'problems: ["S01\'s wide table"]' in check.detail


def test_a_first_tick_checks_its_own_week_only(tmp_path: Path) -> None:
    view = k_view(tmp_path)
    closed = state_paths(tmp_path, T4_WORK)
    tick = TickWeek("T4", K, "v2-s6-m3", f"states/{T4_WORK}", "states/s6m3-smoke-boot", "", {})
    first = SimpleNamespace(tick=tick, paths=closed, settings=view.settings)
    files = {chain: chain_file(closed, chain, "T3") for chain in ("r6", "r12")}
    check = check_trace(cast(TickView, first), SHARDS, files)
    assert check.passed and "the closed week: none" in check.detail


def test_the_trace_of_a_week_put_together_from_shards(tmp_path: Path) -> None:
    view = k_view(tmp_path)
    records = [output_record(view.paths.prerank_output_dir(shard, "table")) for shard in SHARDS]
    # The shards' vector folders differ; their models do not, and only these are kept.
    assert records[0][SOURCES]["r6"]["record_sha256"] != records[1][SOURCES]["r6"]["record_sha256"]
    together = merged(records)
    assert models_of(together) == models_of(records[0][SOURCES])
    assert set(together) == {"r6", "r12", "r5"}  # R4's lists have no model
    another_model(records[1])
    with pytest.raises(ValueError, match="different models"):
        merged(records)
    # A state of before v2-s6-m3: no shard's table has a trace, and some with one is an error.
    assert merged([{}, {}]) == FROZEN and models_of(FROZEN) == {}
    with pytest.raises(ValueError, match="different models"):
        merged([records[0], {}])


def test_an_output_made_from_a_table_without_a_trace_says_so(tmp_path: Path) -> None:
    paths = state_paths(tmp_path, "s5m0-test")
    table = commit(paths.prerank_output_dir("T4", "table"), {"part-00000.parquet": b"t"}, {})
    assert carried(table) == {MADE_FROM: record_sha256(table), SOURCES: FROZEN}
    folders = source_folders(paths, paths, "T4")
    for name, folder in folders.items():
        commit(folder, {"a.npy": name.encode()}, {})
    with pytest.raises(ValueError, match="names no checkpoint"):
        table_sources(folders)
