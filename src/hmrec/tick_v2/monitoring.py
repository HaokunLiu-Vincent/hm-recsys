"""The tick's monitoring rows (docs/mlops_v2.md §12.1, configs/v2/tick_monitoring.yaml).

A signal is a row of {pipeline state}/results/monitoring.csv: its value, the history it is judged
against, and what it raised. "The mean" is the mean over the 4 previous weeks of the SAME
population; a rule with fewer such weeks records its value and raises nothing (v1's rule). No
row changes a configuration.

    same week (o8-publish)   queries; candidates per query at depth 800; distinct articles of the
                             served Top-12; the two arms' agreement (articles a query's blend and
                             LightGBM Top-12 share); the mean of the LightGBM and DCNv2 scores.
                             In m1 they have no history of the same population (buyers-mode
                             weeks of the pipeline): recorded, nothing raised (§12.3).
    one week late (c2)       the union's recall at depth 800 and the panel's at 300; MAP@12 of
                             every order. Their history is the result tables of earlier weeks
                             with the same definition (history_sources); fewer than 4 weeks:
                             recorded, nothing raised. Two flags need no history: the served
                             order's MAP@12 above the RRF order's, and (published releases only)
                             the blend's above the LightGBM arm's.

Written in v2-s6-m1, as configs/v2/tick_monitoring.yaml lists them; the signals it lists that
need a full-customer week (the popularity share, the new articles', the customers without
history) and the channels' recall, the hit value and the cost flags are v2-s6-m2's.
This module imports neither torch nor lightgbm.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.csv_records import append_row, read_rows
from hmrec.r6_search.records import output_record, verified_folder
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.search_measure import SCORE
from hmrec.tick_v2.layout import DCN_SCORES_DIR as DCN_SCORES
from hmrec.tick_v2.layout import LGB_SCORES_DIR as LGB_SCORES
from hmrec.tick_v2.view import TickView
from hmrec.union_search.parts import part_files

MONITORING_TABLE = "monitoring.csv"
MONITORING_COLUMNS = (
    "recorded_at_utc",
    "anchor",
    "week",
    "mode",
    "layer",
    "signal",
    "value",
    "history_weeks",
    "mean",
    "raised",
    "source",
)
HISTORY_WEEKS = 4
NOTHING = "nothing"


@dataclass(frozen=True)
class Signal:
    """One monitored value.

    Attributes:
        layer: "same week" or "one week late".
        name: The signal's name.
        value: Its value.
        history: The values of earlier weeks of the same population (newest last).
        raised: What it raised ("nothing", "flag", "flag: <why>").
    """

    layer: str
    name: str
    value: float
    history: tuple[float, ...]
    raised: str


def mean_of(values: Sequence[float]) -> float:
    """The mean of the last HISTORY_WEEKS values (NaN without them)."""
    if len(values) < HISTORY_WEEKS:
        return float("nan")
    window = values[-HISTORY_WEEKS:]
    return sum(window) / len(window)


def write_signals(
    results: Path, tick: Mapping[str, str], signals: Sequence[Signal], recorded_at: str
) -> None:
    """The signals' rows (tick: anchor, week, mode)."""
    for signal in signals:
        append_row(
            results / MONITORING_TABLE,
            MONITORING_COLUMNS,
            {
                "recorded_at_utc": recorded_at,
                **tick,
                "layer": signal.layer,
                "signal": signal.name,
                "value": repr(signal.value),
                "history_weeks": str(len(signal.history)),
                "mean": repr(mean_of(signal.history)),
                "raised": signal.raised,
                "source": "configs/v2/tick_monitoring.yaml",
            },
        )


def read_all(folder: Path, columns: list[str]) -> pl.DataFrame:
    """Every part of a committed folder (checked against its record)."""
    return pl.concat(
        [pl.read_parquet(path, columns=columns) for path in part_files(verified_folder(folder))]
    )


def score_mean(folders: Sequence[Path]) -> float:
    """The mean of the kept scores of committed score folders (float64).

    From their records when every record holds the scores' sum and rows (the tick's scorers write
    them from v2-s6-m2 on, so o8-publish reads no shard's scores again); else from the scores.
    """
    records = [output_record(folder) for folder in folders]
    if records and all("score_sum" in record and "score_rows" in record for record in records):
        rows = sum(int(record["score_rows"]) for record in records)
        total = math.fsum(float(record["score_sum"]) for record in records)
        return total / rows if rows else float("nan")
    scores = pl.concat([read_all(folder, [SCORE]) for folder in folders])[SCORE].to_numpy()
    return float(np.mean(scores.astype(np.float64))) if scores.size else float("nan")


def score_fields(folder: Path) -> dict[str, float | int]:
    """The sum (float64, math.fsum over the parts' sums) and rows of a staged score folder."""
    sums, rows = [], 0
    for path in part_files(folder):
        scores = pl.read_parquet(path, columns=[SCORE])[SCORE].to_numpy().astype(np.float64)
        sums.append(float(scores.sum()))
        rows += int(scores.size)
    return {"score_sum": math.fsum(sums), "score_rows": rows}


def agreement(blend: pl.DataFrame, lightgbm: pl.DataFrame) -> float:
    """The mean number of articles a query's two Top-12 share."""
    shared = blend.join(lightgbm, on=[QUERY_ID, ARTICLE_IDX], how="inner").group_by(QUERY_ID).len()
    queries = blend[QUERY_ID].n_unique()
    return float(shared["len"].sum()) / queries if queries else float("nan")


def same_week_signals(
    view: TickView, shards: Sequence[str], served_rows: pl.DataFrame
) -> list[Signal]:
    """o8-publish's same-week signals (no history of the same population in m1)."""
    keys = [QUERY_ID, ARTICLE_IDX]
    queries = float(served_rows[QUERY_ID].n_unique())
    # Candidates per query come from the generation tables' records (hmrec.tick_v2.signals),
    # not from the shards' tables (v2-s6-m2).
    values = {
        "queries": queries,
        "served_distinct_articles": float(served_rows[ARTICLE_IDX].n_unique()),
        "lightgbm_score_mean": score_mean(
            [view.paths.final_test_dir(LGB_SCORES, shard) for shard in shards]
        ),
    }
    dcn = [view.paths.final_test_dir(DCN_SCORES, shard) for shard in shards]
    if all(folder.with_name(f"{folder.name}.json").exists() for folder in dcn):
        values["dcnv2_score_mean"] = score_mean(dcn)
        tops = {
            order: pl.concat(
                [
                    read_all(view.paths.final_test_dir(f"top12-{order}", shard), keys)
                    for shard in shards
                ]
            )
            for order in ("blend", "lightgbm")
        }
        values["arms_agreement"] = agreement(tops["blend"], tops["lightgbm"])
    return [Signal("same week", name, value, (), NOTHING) for name, value in values.items()]


def history_of(
    rows: Sequence[Mapping[str, str]], kind: str, name: str, slice_name: str, weeks: Sequence[str]
) -> tuple[float, ...]:
    """A quantity's values over earlier weeks of a result table with stage 5's columns."""
    found = {
        row["week"]: float(row["value"])
        for row in rows
        if (row["kind"], row["name"], row["slice"]) == (kind, name, slice_name)
    }
    return tuple(found[week] for week in weeks if week in found)


def labelled_signals(
    values: Sequence[Mapping[str, str]],
    history_table: Path,
    history_weeks: Sequence[str],
    published: bool,
) -> list[Signal]:
    """c2-evaluate's signals of the closed week (see the module docstring)."""
    columns = ("week", "kind", "name", "slice", "count", "total", "value")
    history_rows = read_rows(history_table, columns) if history_table.exists() else []
    by_key = {(row["kind"], row["name"], row["slice"]): float(row["value"]) for row in values}
    signals = []
    for kind, name in (
        ("stage", "union_recall_800"),
        ("stage", "panel_recall_300"),
        ("order", "blend"),
        ("order", "lightgbm"),
        ("order", "dcnv2"),
        ("order", "prerank"),
        ("order", "rrf"),
    ):
        if (kind, name, "all") not in by_key:
            continue
        history = history_of(history_rows, kind, name, "all", history_weeks)
        signals.append(
            Signal("one week late", f"{kind}:{name}", by_key[(kind, name, "all")], history, NOTHING)
        )
    # v2-s6-m2: each channel's recall at its locked quota, and the hit value (recorded only).
    # Their history: no earlier week's table holds them with the same definition (stage 5's
    # evaluation has orders and stages only), so they record and raise nothing (§12.3).
    for (kind, name, slice_name), value in by_key.items():
        if kind in ("channel", "hit_value") and slice_name == "all":
            history = history_of(history_rows, kind, name, "all", history_weeks)
            signals.append(Signal("one week late", f"{kind}:{name}", value, history, NOTHING))
    served = by_key.get(("order", "blend", "all"), float("nan"))
    rrf = by_key.get(("order", "rrf", "all"), float("nan"))
    lightgbm = by_key.get(("order", "lightgbm", "all"), float("nan"))
    signals.append(
        Signal(
            "one week late",
            "served_beats_rrf",
            served - rrf,
            (),
            NOTHING if served > rrf else "flag: the served order is not above RRF",
        )
    )
    blend_raised = (
        NOTHING
        if served > lightgbm or not published
        else "flag: the blend is not above the LightGBM arm"
    )
    signals.append(
        Signal("one week late", "blend_beats_lightgbm", served - lightgbm, (), blend_raised)
    )
    return signals
