"""o8-publish's checks and manifest fields of a full-customer release (docs/mlops_v2.md §8; m2).

What a full-customer release adds to the buyers-mode one of v2-s6-m1 (hmrec.tick_v2.publish):

    r5           consistency check 4: the fit's anchor is the release's (its record's fold is the
                 tick's week), and every shard's R5 rows name the sha256 of the fit's record
    partition    consistency check 6: the shards' query lists, in shard order, are exactly the
                 tick's week's query list (the state's customer list), without gap or overlap
    serving      consistency check 8 and a publish check: the serving form is built from the
                 served Top-12 files (its record names their sha256) and loads with every check of
                 the service's own loader (hmrec.serving_release.load_checked_serving); its
                 fallback holds 12 distinct valid ids (hmrec.serving_set)
    manifest     the shards (customer ranges, the sha256 of each shard's Top-12 records), the
                 training windows' sample files (by key and sha256 of their records), each chain's
                 update record and its parent release, the serving form, the monitoring counts

This module imports neither torch nor lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hmrec.csv_records import read_rows
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import output_record, verified_folder
from hmrec.ranking.steps import MODELS_RUN
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.serving_release import (
    ReleaseError,
    ReleaseInfo,
    check_served_order,
    load_checked_serving,
)
from hmrec.serving_set import SERVING_RECORD_FILE
from hmrec.tick_v2.layout import DCN_MODEL_DIR, LGB_MODEL_DIR, PipelineState
from hmrec.tick_v2.records import bucket_key
from hmrec.tick_v2.release import Check, model_sha256, served_folder
from hmrec.tick_v2.serving_form import FormInputs, blend_sha256, write_form
from hmrec.tick_v2.settings import file_sha256
from hmrec.tick_v2.shards import SHARD_COLUMNS, shards_table_file
from hmrec.tick_v2.steps_plain import BLEND, LGB_ALONE
from hmrec.tick_v2.view import TickView

R5_FOLDER = "r5_factors"
SERVING_DIR = "serving"
SAMPLES = "samples"


def record_sha256(folder: Path) -> str:
    """The sha256 of a committed folder's record (<folder>.json)."""
    return file_sha256(RecallDiagnosisPaths.r6_record_file(folder))


def check_r5_full(view: TickView, shards: Sequence[str]) -> Check:
    """Consistency check 4 of a full-customer release (see the module docstring)."""
    week = view.tick.week
    fit = verified_folder(view.paths.search_week_dir(week) / R5_FOLDER)
    fit_sha = record_sha256(fit)
    problems = []
    if str(output_record(fit).get("fold")) != week:
        problems.append(f"the fit's fold is {output_record(fit).get('fold')}")
    for shard in shards:
        rows = output_record(view.paths.search_week_dir(shard) / R5_FOLDER)
        if rows.get("fit_record_sha256") != fit_sha:
            problems.append(f"{shard}'s R5 rows")
    return Check("r5", not problems, f"the fit of {week} ({fit_sha[:12]}); problems: {problems}")


def check_partition(view: TickView, shards: Sequence[str]) -> Check:
    """Consistency check 6: the shards' query lists partition the week's, in order."""
    week = read_week_queries(view.paths, view.tick.week)["customer_idx"].to_numpy()
    parts = [read_week_queries(view.paths, shard)["customer_idx"].to_numpy() for shard in shards]
    joined = np.concatenate(parts) if parts else np.empty(0, dtype=week.dtype)
    same = bool(np.array_equal(joined, week))
    detail = f"{len(shards)} shards hold {joined.size} customers; the week's list {week.size}"
    return Check("partition", same, detail)


def shard_entries(view: TickView, served: str, shards: Sequence[str]) -> list[dict[str, Any]]:
    """The manifest's shards: each one's customer range and its Top-12 records' sha256."""
    rows = {row["shard"]: row for row in read_rows(shards_table_file(view.paths.state_root),
                                                   SHARD_COLUMNS)}  # fmt: skip
    entries = []
    for shard in shards:
        row = rows[shard]
        entry: dict[str, Any] = {
            "shard": shard,
            "first_customer_idx": int(row["first_customer_idx"]),
            "last_customer_idx": int(row["last_customer_idx"]),
            "customers": int(row["customers"]),
            "served_top12_record_sha256": record_sha256(served_folder(view, served, shard)),
            "lightgbm_alone_record_sha256": record_sha256(
                view.paths.final_test_dir(LGB_ALONE, shard)
            ),
        }
        entries.append(entry)
    return entries


def training_windows(view: TickView) -> dict[str, list[dict[str, str]]]:
    """For each training week, the pre-ranker's and the ranker's samples by key and record sha256.

    The same four weeks train the pre-ranker, S2-f1 and C (the locks' rule); their records name
    the window, which the models check holds (hmrec.tick_v2.release.check_models).
    """
    bucket_root = view.paths.state_root.parent.parent
    weeks = []
    for week in view.settings.windows[view.tick.week]:
        holder = view.week_state(week)
        for kind, folder in (
            ("prerank", holder.prerank_output_dir(week, SAMPLES)),
            ("ranking", holder.ranking_output_dir(week, SAMPLES)),
        ):
            weeks.append(
                {
                    "week": week,
                    "kind": kind,
                    "samples": bucket_key(folder, bucket_root),
                    "record_sha256": record_sha256(verified_folder(folder)),
                }
            )
    return {"pre-ranker, S2-f1 and C": weeks}


def ranker_sha256(view: TickView, served: str) -> str:
    """S2-f1's model sha256, or the blend's (S2-f1's and C's) for the blend."""
    week = view.tick.week
    lightgbm = model_sha256(view.paths.final_test_dir(LGB_MODEL_DIR, week), "model.txt")
    if served != BLEND:
        return lightgbm
    return blend_sha256(lightgbm, model_sha256(view.paths.final_test_dir(DCN_MODEL_DIR, week),
                                               "model.pt"))  # fmt: skip


@dataclass(frozen=True)
class ReleaseRef:
    """The release o8-publish is making.

    Attributes:
        state: The pipeline state.
        release: Its id ("<anchor>-a<n>").
        release_state: "published", "degraded" or "rehearsal".
        served: The served order ("blend" or "lightgbm").
        query_base: The query_id of customer_idx 0 in the tick's shards.
    """

    state: PipelineState
    release: str
    release_state: str
    served: str
    query_base: int


def serving_form(
    view: TickView, ref: ReleaseRef, shards: Sequence[str], built: tuple[str, str]
) -> tuple[Check, dict[str, str] | None]:
    """Build the release's serving form once and load it with the service's loader.

    Args:
        view: The tick's view.
        ref: The release.
        shards: Every shard of the release.
        built: (the run, the commit).

    Returns:
        The check, and the manifest's serving field (None if the check failed).
    """
    folder = ref.state.release_dir(ref.release) / SERVING_DIR
    inputs = FormInputs(
        shards,
        [verified_folder(served_folder(view, ref.served, shard)) for shard in shards],
        ref.query_base,
        ranker_sha256(view, ref.served),
        *built,
    )
    try:
        # The served order first, so that a refused order writes no form.
        check_served_order(ref.release, ref.release_state, ref.served)
    except ReleaseError as error:
        return Check("serving", False, str(error)), None
    if not (folder / SERVING_RECORD_FILE).exists():
        write_form(view, inputs, (ref.release_state, ref.release), folder)
    anchor = view.tick.anchor.isoformat()
    info = ReleaseInfo(ref.release, anchor, ref.release_state, ref.served, "")
    sha = file_sha256(folder / SERVING_RECORD_FILE)
    try:
        loaded = load_checked_serving(info, folder, sha)
    except ReleaseError as error:
        return Check("serving", False, str(error)), None
    detail = f"{loaded.record.n_customers} customers; fallback {loaded.record.description.fallback}"
    relative = folder.relative_to(ref.state.root).as_posix()
    return Check("serving", True, detail[:400]), {"folder": relative, "record_sha256": sha}


def model_records(view: TickView) -> dict[str, str]:
    """The record sha256 of the three models' folders (the manifest names them so)."""
    week = view.tick.week
    folders = {
        "prerank": view.paths.prerank_search_dir(MODELS_RUN, week),
        "lightgbm": view.paths.final_test_dir(LGB_MODEL_DIR, week),
        "dcnv2": view.paths.final_test_dir(DCN_MODEL_DIR, week),
    }
    return {
        name: record_sha256(folder)
        for name, folder in folders.items()
        if RecallDiagnosisPaths.r6_record_file(folder).exists()
    }
