"""A tiny bucket of stage 6 for the tests of hmrec.tick_v2, built by the real writers (not a test).

The user's rule: a fixture is built by the writer the pipeline uses, wherever one exists and can
run without a cloud run. Here:

    attempt.json              guard.decide
    task.json and its row     task.run_unit
    refused.json              publish.refuse (o8-publish's refusal)
    a committed folder        hmrec.r6_search.records.commit_folder (the record <folder>.json last)
    a chain's checkpoint      the chain's own saver (R6: twotower.train.save_checkpoint; R12:
                              sequential.train.save_sequence_checkpoint) on a model of one layer
    a query list              hmrec.tick_v2.shards_torch.write_query_list, o1-base's own writer
                              (shards.query_list, part C's write_queries, generation_row and
                              record_step); only its runtime and commit are stand-ins
    the shards' table         hmrec.ranking.records.write_once with shards.shard_row (o1-base's)
    a serving form            serving_form.served_predictions and serving_arrays (o8-publish's),
                              written by hmrec.serving_set.write_serving_set
    a manifest                publish.manifest_of, written with records.write_new_json as
                              o8-publish writes it. Its fields that read stage 2-5's models and
                              chains from a full view (training_windows, the R5 fit's files,
                              chain_fields, model_fields, model_records, shard_entries) are
                              stand-ins; every key and the rest of the values are manifest_of's
    the pointer               publish.move_pointer (o8-publish's, the rollback's, the withdrawal's)
    release checks            publish.record_checks
    the processed inputs      hmrec.data.metadata's writers for metadata.json; the three tiny
                              tables are input data, written as parquet

The bucket is <tmp>/bucket/; every state lies in bucket/states/, so state_root_of and
other_state_root find one another.
"""

import itertools
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import numpy as np
import polars as pl

from hmrec.config import load_preprocess_config
from hmrec.data.folds import Fold, FoldManifest, load_fold_manifest
from hmrec.data.metadata import build_processed_metadata, write_processed_metadata
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.paths import RecallDiagnosisPaths, get_paths
from hmrec.r6_search.records import commit_folder
from hmrec.ranking.records import write_once
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.run_records import RunStamp
from hmrec.serving_set import SERVING_RECORD_FILE, Fallback, ServingDescription, write_serving_set
from hmrec.tick_v2 import publish
from hmrec.tick_v2.guard import RunIdentity, TickPlan, decide
from hmrec.tick_v2.layout import PipelineState, release_id
from hmrec.tick_v2.publish import (
    PublishInputs,
    manifest_of,
    move_pointer,
    refuse,
    release_state,
)
from hmrec.tick_v2.records import bucket_key, folder_entries, write_new_json
from hmrec.tick_v2.serving_form import prediction_sha256, served_predictions, serving_arrays
from hmrec.tick_v2.settings import (
    FULL_CUSTOMER,
    TickSettings,
    file_sha256,
    load_tick_settings,
    parse_tick_settings,
)
from hmrec.tick_v2.shards import SHARD_COLUMNS, shard_row, shards_table_file
from hmrec.tick_v2.task import UnitContext, run_unit
from hmrec.tick_v2.view import TickView, tick_manifest, window_of
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS

PROJECT = get_paths()
SETTINGS = load_tick_settings(PROJECT.tick_config_file)
PREPROCESS = load_preprocess_config(PROJECT.preprocess_config_file)
MANIFEST = load_fold_manifest(PROJECT.fold_manifest_file)
PIPELINE, SMOKE, REHEARSAL = "s6m2-pipeline", "s6m2-smoke", "s6m1-rehearsal"
T3, T4, K = date(2020, 9, 9), date(2020, 9, 16), date(2020, 9, 23)
IDENTITY = RunIdentity("run-1", "a" * 40, "sha256:" + "1" * 64, "sha256:" + "2" * 64)
RUNTIME = {"machine_type": "c4-highcpu-16", "threads": "all"}
# The releases of a made-up state serve TOP_K articles to the customers 0, 1, 2 of one shard,
# whose query ids start at RELEASE_BASE.
TOP_K, RELEASE_BASE = 2, 1000
RELEASE_CUSTOMERS = ("customer-0", "customer-1", "customer-2")
ARTICLE_IDS = tuple(f"{100 + position:010d}" for position in range(6))
_TRIES = itertools.count(1)


# ---------------------------------------------------------------- the bucket and its states


def bucket_root(tmp_path: Path) -> Path:
    """<tmp>/bucket: the made-up bucket's mount."""
    return tmp_path / "bucket"


def state_paths(tmp_path: Path, state: str) -> RecallDiagnosisPaths:
    """The paths of a state of the made-up bucket ("s6m2-pipeline", or "states/<name>")."""
    inputs = tmp_path / "inputs"
    name = state.split("/")[-1]
    return RecallDiagnosisPaths(
        project_root=PROJECT.project_root,
        data_root=inputs / "data",
        artifacts_root=inputs / "data" / "bootstrap",
        results_root=PROJECT.results_root,
        inputs_root=inputs,
        state_root=bucket_root(tmp_path) / "states" / name,
    )


def pipeline_state(tmp_path: Path, name: str) -> PipelineState:
    """A pipeline state of the made-up bucket."""
    return PipelineState(bucket_root(tmp_path) / "states" / name)


def settings_with_anchors(anchors: Sequence[date]) -> TickSettings:
    """configs/v2/tick.yaml as committed, with other replay anchors (T3 added as a week).

    Only the replay's anchors and the weeks the config knows change; every other value is the
    committed one. Used where a test needs a full-customer state with more ticks than two.
    """
    raw = dict(SETTINGS.raw)
    raw["replay"] = {**raw["replay"], "anchors": list(anchors)}
    raw["weeks"] = {"T3": {"anchor": T3}, **raw["weeks"]}
    return parse_tick_settings(raw)


# ---------------------------------------------------------------- committed outputs


def commit(
    target: Path, parts: Mapping[str, pl.DataFrame | bytes], fields: Mapping[str, Any]
) -> Path:
    """A committed output folder (stage 2-5's commit_folder: the files, then the record last).

    The files are staged beside the target and the empty staging folder is removed, so that a
    listing of the target's parent finds only committed outputs.
    """
    staged = target.with_name(f".{target.name}.staging")
    staged.mkdir(parents=True)
    for name, content in parts.items():
        if isinstance(content, pl.DataFrame):
            content.write_parquet(staged / name)
        else:
            (staged / name).write_bytes(content)
    commit_folder(staged, target, fields)
    staged.rmdir()
    return target


def checkpoint_bytes(chain: str, week: str, weight: float = 0.0) -> bytes:
    """A chain's checkpoint that names `week` itself, by the chain's own saver (torch side only).

    Args:
        chain: "r6" or "r12".
        week: The week of the update that wrote it; "" for a base model, which names none.
        weight: The value of every weight of its one layer.
    """
    import torch  # noqa: PLC0415 (the torch side)

    from hmrec.recall.twotower.train import save_checkpoint  # noqa: PLC0415
    from hmrec.recall_v2.sequential.train import save_sequence_checkpoint  # noqa: PLC0415

    model = torch.nn.Linear(2, 2)
    torch.nn.init.constant_(model.weight, weight)
    torch.nn.init.constant_(model.bias, weight)
    field = {"r6": "fold", "r12": "trained_week"}[chain]
    metadata = {"chain": chain, "model_identity": {}, **({field: week} if week else {})}
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / f"{week or 'base'}.pt"
        if chain == "r6":
            save_checkpoint(cast(Any, model), file, metadata)
        else:
            save_sequence_checkpoint(cast(Any, model), file, metadata)
        return file.read_bytes()


def write_queries(
    paths: RecallDiagnosisPaths, week: str, customers: Sequence[int], base: int, anchor: date = T4
) -> pl.DataFrame:
    """A week's (or a shard's) query list, written by o1-base's own writer; the list read back.

    The query ids are base + customer_idx (hmrec.tick_v2.shards.query_list). The week's phase is
    "S" for a shard name ("S01") and "T" otherwise; its label week is [anchor, anchor + 6].
    """
    from hmrec.tick_v2.shards_torch import write_query_list  # noqa: PLC0415 (the torch side)

    phase = "S" if week.startswith("S") else "T"
    fold = Fold(week, phase, anchor, anchor + timedelta(days=6))
    runtime = SimpleNamespace(
        columns=lambda: {name: "test" for name in RUNTIME_COLUMNS},
        device_columns=lambda: {name: "test" for name in DEVICE_COLUMNS},
    )
    run = SimpleNamespace(
        paths=paths, manifest=FoldManifest(folds=(fold,)), run_id="test-run", runtime=runtime,
        stamp=RunStamp(git_commit="c" * 40, git_dirty=False),
    )  # fmt: skip
    write_query_list(cast(FrozenRun, run), week, np.asarray(customers, dtype=np.int32), base)
    return read_week_queries(paths, week)


def write_shards_table(
    work: RecallDiagnosisPaths, shards: Mapping[str, Sequence[int]], base: int
) -> Path:
    """The work state's results/shards.csv, as o1-base writes it (every customer has factors)."""
    rows = [
        shard_row(shard, np.asarray(customers, dtype=np.int32), len(customers), base)
        for shard, customers in shards.items()
    ]
    table = shards_table_file(work.state_root)
    write_once(table, SHARD_COLUMNS, rows)
    return table


def write_processed(paths: RecallDiagnosisPaths, customers: Mapping[int, tuple[str, str]]) -> None:
    """The processed inputs the serving form reads: metadata.json, the two id maps, the customers.

    Args:
        paths: The process's paths (their data_root holds processed/).
        customers: customer_idx -> (customer_id, age_bucket).
    """
    write_processed_metadata(
        paths.processed_metadata_file, build_processed_metadata(PREPROCESS, {})
    )
    indexes = sorted(customers)
    pl.DataFrame({
        "customer_idx": pl.Series(indexes, dtype=pl.Int32),
        "customer_id": [customers[index][0] for index in indexes],
    }).write_parquet(paths.customer_id_map_file)  # fmt: skip
    pl.DataFrame({
        "customer_idx": pl.Series(indexes, dtype=pl.Int32),
        "age_bucket": [customers[index][1] for index in indexes],
    }).write_parquet(paths.customers_file)  # fmt: skip
    pl.DataFrame({
        "article_idx": pl.Series(range(len(ARTICLE_IDS)), dtype=pl.Int32),
        "article_id": list(ARTICLE_IDS),
    }).write_parquet(paths.article_id_map_file)  # fmt: skip


def top_frame(lists: Mapping[int, Sequence[int]], base: int) -> pl.DataFrame:
    """A Top-K part: query_id = base + customer_idx, its articles at ranks 1, 2, ..."""
    query_ids, articles, ranks = [], [], []
    for customer, listed in sorted(lists.items()):
        for rank, article in enumerate(listed, start=1):
            query_ids.append(base + customer)
            articles.append(article)
            ranks.append(rank)
    return pl.DataFrame({
        "query_id": pl.Series(query_ids, dtype=pl.Int32),
        "article_idx": pl.Series(articles, dtype=pl.Int32),
        "rank": pl.Series(ranks, dtype=pl.Int32),
    })  # fmt: skip


# ---------------------------------------------------------------- units and releases


def finish_unit(
    state: PipelineState, plan: TickPlan, unit: str, identity: RunIdentity = IDENTITY
) -> str:
    """Run one unit of the tick with the real runner (its record task.json written last)."""
    # Zero-padded, so the tries' row files sort in the order they were written.
    context = UnitContext(state, plan, identity, unit, f"{unit}-n{next(_TRIES):06d}", RUNTIME, "")
    return run_unit(context, lambda: ([], {}), lambda: 0.0)


@dataclass(frozen=True)
class MadeRelease:
    """A release a test made.

    Attributes:
        release: Its id.
        plan: The plan of the tick that made it.
        top12: The served Top-K folder in the attempt's work state (the file the manifest names).
        manifest: The manifest written.
    """

    release: str
    plan: TickPlan
    top12: Path
    manifest: dict[str, Any]


def release_lists(anchor: date) -> dict[int, tuple[int, int]]:
    """The served Top-2 of a release, by customer_idx: different for every week."""
    shift = (anchor - T3).days // 7
    return {customer: ((customer + shift) % 6, (customer + shift + 3) % 6) for customer in range(3)}


def write_release_serving(
    state: PipelineState, release: str, plan: TickPlan, top12: Path, state_name: str
) -> dict[str, str]:
    """The release's serving form, built from its Top-K by o8-publish's code; the manifest's field.

    The fallback list is two of the articles; its source names the Top-K part (a stand-in for
    the R1 part fallback_articles reads, which needs a full view).
    """
    customer_map = pl.DataFrame({"customer_idx": pl.Series([0, 1, 2], dtype=pl.Int32),
                                 "customer_id": list(RELEASE_CUSTOMERS)})  # fmt: skip
    article_map = pl.DataFrame({"article_idx": pl.Series(range(6), dtype=pl.Int32),
                                "article_id": list(ARTICLE_IDS)})  # fmt: skip
    predictions = served_predictions([top12], RELEASE_BASE)
    arrays = serving_arrays(predictions, (customer_map, article_map), TOP_K)
    part = top12 / "part-00000.parquet"
    # The bucket's mount holds states/<work>/final_test/top12-<order>/S01: five folders up.
    fallback = Fallback(PREPROCESS.unknown_age_bucket, (ARTICLE_IDS[5], ARTICLE_IDS[4]),
                        bucket_key(part, top12.parents[4]), file_sha256(part))  # fmt: skip
    anchor = plan.anchor.isoformat() if plan.anchor else ""
    predicted = prediction_sha256([top12])
    description = ServingDescription(
        anchor,
        plan.week,
        state_name,
        predicted,
        "e" * 64,
        fallback,
        IDENTITY.run,
        IDENTITY.git_commit,
    )
    folder = state.release_dir(release) / "serving"
    write_serving_set(folder, description, *arrays)
    return {"folder": folder.relative_to(state.root).as_posix(),
            "record_sha256": file_sha256(folder / SERVING_RECORD_FILE)}  # fmt: skip


def stand_ins() -> Any:
    """The patch of publish's helpers that read stage 2-5's models and chains from a full view.

    chain_fields keeps what manifest_of gives it: the previous release (guard's previous_release),
    so a test reads the chains' parent release from the manifest.
    """
    return mock.patch.multiple(
        publish,
        training_windows=lambda view: {"pre-ranker, S2-f1 and C": []},
        output_record=lambda folder: {"files": {"part-00000.parquet": "0" * 64}},
        chain_fields=lambda view, root, previous: {
            chain: {"parent_release": previous or "bootstrap"} for chain in publish.CHAINS
        },
        model_fields=lambda view, served: {"lightgbm": {"files": {"model.txt": "1" * 64}}},
        model_records=lambda view: {"lightgbm": "2" * 64},
        shard_entries=lambda view, served, shards: [{"shard": shard} for shard in shards],
    )


def week_view(week: str, work: RecallDiagnosisPaths) -> TickView:
    """The parts of a tick's view manifest_of reads itself: the week, its window, the work state."""
    window = window_of(tick_manifest(SETTINGS, MANIFEST, week), week)
    view = SimpleNamespace(tick=SimpleNamespace(week=week), paths=work,
                           settings=SimpleNamespace(windows={week: window}))  # fmt: skip
    return cast(TickView, view)


def publish_release(
    tmp_path: Path,
    settings: TickSettings,
    name: str,
    plan: TickPlan,
    served: str = "blend",
    forced_state: str = "",
) -> MadeRelease:
    """Publish the plan's attempt as o8-publish does after its checks passed.

    The served Top-K of shard S01 is committed in the attempt's work state; in a full-customer
    state the serving form is built from it; the manifest is manifest_of's (with stand_ins),
    written once; the pointer moves to it. forced_state replaces the release's state (a
    rehearsal release in a served state, which o8-publish never makes: for the rollback's
    refusals).
    """
    if plan.anchor is None:
        raise ValueError("a release needs a tick")
    state = pipeline_state(tmp_path, name)
    release = release_id(plan.anchor, plan.attempt)
    work = state_paths(tmp_path, plan.work_state)
    frame = top_frame(release_lists(plan.anchor), RELEASE_BASE)
    top12 = commit(work.final_test_dir(f"top12-{served}", "S01"),
                   {"part-00000.parquet": frame}, {"week": "S01", "order": served})  # fmt: skip
    state_name = forced_state or release_state(settings.serves(name), served)
    # Only a full-customer release has a serving form (a buyers-mode one is never served).
    serving = None
    if settings.state(name).mode == FULL_CUSTOMER:
        serving = write_release_serving(state, release, plan, top12, state_name)
    inputs = PublishInputs(settings, name, state, plan, IDENTITY, served, bucket_root(tmp_path),
                           PROJECT.project_root)  # fmt: skip
    files = folder_entries(top12, bucket_root(tmp_path))
    extra = {"state": state_name, "serving": serving, "monitoring": {"flags": 0, "alerts": 0}}
    with stand_ins():
        manifest = manifest_of(inputs, week_view(plan.week, work), files, extra)
    write_new_json(state.manifest_file(release), manifest)
    move_pointer(state, release, manifest["state"], IDENTITY.run)
    return MadeRelease(release, plan, top12, manifest)


def tick_and_publish(
    tmp_path: Path, settings: TickSettings, name: str, served: str = "blend", forced_state: str = ""
) -> MadeRelease:
    """Open the next tick of the state with guard, and publish it at once."""
    plan = decide(settings, name, pipeline_state(tmp_path, name), IDENTITY)
    return publish_release(tmp_path, settings, name, plan, served, forced_state)


def refuse_release(tmp_path: Path, settings: TickSettings, name: str, plan: TickPlan) -> None:
    """o8-publish refuses the plan's release (publish.refuse: refused.json closes the attempt)."""
    if plan.anchor is None:
        raise ValueError("a release needs a tick")
    inputs = PublishInputs(settings, name, pipeline_state(tmp_path, name), plan, IDENTITY, "blend",
                           bucket_root(tmp_path), PROJECT.project_root)  # fmt: skip
    refuse(inputs, release_id(plan.anchor, plan.attempt), ["one_tick"])
