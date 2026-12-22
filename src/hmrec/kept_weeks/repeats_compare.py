"""The control of R12's repeats against V4's record (v2-s6-m3, part C3; control-check).

With the kept checkpoint the path must give V4's record. Judged (configs/v2/r12_repeats.yaml,
control): the Top-12 of the five orders, and each order's AP@12 sum. Reported, in the order of the
path, so that a control that fails names the first step that differs: every folder against the
record's, a float within the project's tolerance and every other value equal.

    repeats_control.csv   one row per compared item: "yes", "no" or "reported"

The part writes its table and then raises if a judged row says "no": it has no part row, so no other
part can run and v2-s6-m3 stops. V4's label sets are read here, recorded first.

One of the package's two modules that import a metric (the other: repeats_evaluate). It imports
neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.csv_records import read_rows
from hmrec.final_test.predictions import ORDERS, blend_weights, order_folder
from hmrec.kept_weeks.answers import repeats_answers
from hmrec.kept_weeks.history_context import write_once
from hmrec.kept_weeks.repeats_context import RepeatRun, RepeatView
from hmrec.kept_weeks.repeats_settings import CONTROL_CHECK
from hmrec.logging_utils import get_logger
from hmrec.ranking.baselines import ap_sum, slice_labels
from hmrec.ranking.dcn_gate import blend_scores
from hmrec.tick_v2.compare import (
    NO,
    REPORTED,
    YES,
    Outcome,
    compare_folders,
    float_gap,
    read_folder,
    relative_difference,
)
from hmrec.tick_v2.compare_check7 import read_vectors
from hmrec.tick_v2.recall_sums import VALUE_COLUMNS

LOGGER = get_logger("kept_weeks.repeats_compare")

QUERY, ARTICLE, RANK, SCORE = "query_id", "article_idx", "rank", "score"
KEYS = [QUERY, ARTICLE]
CONTROL_COLUMNS = ("compared", "rule", "measured", "passed")
VECTORS_FOLDER = "prerank/{week}/r12_vectors"
# The folders of the path in its order, after R12's vectors.
PATH_FOLDERS = ("prerank/{week}/table", "prerank_search/m0-panels/{week}", "ranking/{week}/wide",
                "final_test/lgb_scores/{week}", "final_test/dcn_scores/{week}")  # fmt: skip
WIDE_SCORES = {"prerank": "prerank_score", "rrf": "rrf_score"}


# ---------------------------------------------------------------- the lists


def ordered_scores(run: RepeatRun, view: RepeatView) -> pl.DataFrame:
    """The record's scores of V4's panel: query_id, article_idx and one float64 column per order."""
    week = run.settings.week
    wide = read_folder(
        run.record_folder(f"ranking/{week}/wide"), [*KEYS, *WIDE_SCORES.values()]
    ).rename({column: order for order, column in WIDE_SCORES.items()})
    lightgbm = read_folder(run.record_folder(f"final_test/lgb_scores/{week}"))
    dcnv2 = read_folder(run.record_folder(f"final_test/dcn_scores/{week}"))
    keys = wide.select(KEYS)
    if not (lightgbm.select(KEYS).equals(keys) and dcnv2.select(KEYS).equals(keys)):
        raise ValueError(f"{week}: the record's scores are not aligned with its wide table")
    arms = (lightgbm[SCORE].to_numpy().astype(np.float64),
            dcnv2[SCORE].to_numpy().astype(np.float64))  # fmt: skip
    blend = blend_scores(keys, arms, blend_weights(view.lock))
    return wide.with_columns(
        pl.Series("blend", blend), pl.Series("lightgbm", arms[0]), pl.Series("dcnv2", arms[1]),
        *(pl.col(order).cast(pl.Float64) for order in WIDE_SCORES),
    )  # fmt: skip


def list_outcome(
    mine: pl.DataFrame, theirs: pl.DataFrame, scores: pl.DataFrame, tolerance: float
) -> Outcome:
    """Two runs' Top-12 of the same queries, equal but for ties of the record's scores.

    Args:
        mine: query_id, article_idx, rank: the control's lists.
        theirs: The record's.
        scores: query_id, article_idx, score: the record's score of the order, for its whole panel.
        tolerance: Two articles tie if their record scores differ by at most this x
            max(1, |the score of the record's article|).

    Returns:
        Passed if every position holds the record's article or one that ties with it. An article the
        record's panel does not hold, or a position only one list has, never passes.
    """
    at = [QUERY, RANK]
    joined = theirs.select(*at, pl.col(ARTICLE).alias("theirs")).join(
        mine.select(*at, pl.col(ARTICLE).alias("mine")), on=at, how="full", coalesce=True
    )
    other = joined.filter(pl.col("mine").ne_missing(pl.col("theirs")))
    if other.is_empty():
        return Outcome(True, f"{joined.height} positions, every article equal")
    for side in ("mine", "theirs"):
        side_scores = scores.select(QUERY, pl.col(ARTICLE).alias(side),
                                    pl.col(SCORE).alias(f"score_{side}"))  # fmt: skip
        other = other.join(side_scores, on=[QUERY, side], how="left")
    unit = pl.max_horizontal(pl.lit(1.0), pl.col("score_theirs").abs())
    gap = (pl.col("score_mine") - pl.col("score_theirs")).abs() / unit
    gaps = other.select(gap.alias("gap"))["gap"]
    beyond = int(gaps.is_null().sum()) + int((gaps > tolerance).sum())
    measured = (f"{other.height} of {joined.height} positions hold another article, {beyond} of "
                f"them no tie; largest gap {gaps.max()!r}")  # fmt: skip
    return Outcome(beyond == 0, measured)


def list_rows(run: RepeatRun, view: RepeatView) -> list[dict[str, str]]:
    """The judged rows of the five orders' lists."""
    tolerance, week = run.settings.float_relative, run.settings.week
    scores = ordered_scores(run, view)
    rows = []
    for order in ORDERS:
        mine = read_folder(order_folder(view, order, week))
        theirs = read_folder(run.record_folder(f"final_test/top12-{order}/{week}"))
        of_order = scores.select(*KEYS, pl.col(order).alias(SCORE))
        outcome = list_outcome(mine, theirs, of_order, tolerance)
        rows.append(control_row(f"top12-{order}", f"every article equal, or a tie within "
                                f"{tolerance!r} x max(1, |score|)", outcome))  # fmt: skip
    return rows


# ---------------------------------------------------------------- the sums


def recorded_sums(run: RepeatRun) -> dict[str, tuple[float, int]]:
    """Order -> (its recorded AP@12 sum over V4's buyers, their number).

    Raises:
        ValueError: If the record's table does not hold every order once.
    """
    path = run.own.paths.project_root / run.settings.record.values
    rows = [row for row in read_rows(path, VALUE_COLUMNS)
            if (row["week"], row["kind"], row["slice"]) == (run.settings.week, "order", "all")
            and row["name"] in ORDERS]  # fmt: skip
    sums = {row["name"]: (float(row["total"]), int(row["count"])) for row in rows}
    if len(rows) != len(ORDERS) or set(sums) != set(ORDERS):
        raise ValueError(f"{path.name} does not hold each of {ORDERS} once")
    return sums


def order_sums(run: RepeatRun, view: RepeatView, labels: pl.DataFrame) -> (
    dict[str, tuple[float, int]]
):  # fmt: skip
    """Order -> (the AP@12 sum of a variant's lists, the number of buyers)."""
    k = view.settings.top_k
    return {order: ap_sum(read_folder(order_folder(view, order, run.settings.week)), labels, k)
            for order in ORDERS}  # fmt: skip


def sum_rows(
    mine: Mapping[str, tuple[float, int]],
    theirs: Mapping[str, tuple[float, int]],
    tolerance: float,
) -> list[dict[str, str]]:
    """The judged rows of the five AP@12 sums."""
    rows = []
    for order, (total, count) in theirs.items():
        gap = relative_difference(mine[order][0], total)
        passed = gap <= tolerance and mine[order][1] == count
        measured = (f"{mine[order][0]!r} over {mine[order][1]} against {total!r} over {count}; "
                    f"relative difference {gap!r}")  # fmt: skip
        rows.append(control_row(f"ap_sum:{order}", f"relative difference at most {tolerance!r}",
                                Outcome(passed, measured)))  # fmt: skip
    return rows


# ---------------------------------------------------------------- the path, reported


def vectors_report(mine: Path, theirs: Path, week: str) -> str:
    """R12's vectors of two folders: the same customers and articles, and the largest gap."""
    a, b = read_vectors(mine, week), read_vectors(theirs, week)
    same = np.array_equal(a.user_customer_idx, b.user_customer_idx) and np.array_equal(
        a.item_article_idx, b.item_article_idx
    )
    if not same:
        return "other customers or articles"
    found = [f"{name}: {gap[1]} values differ, largest {gap[2]!r}"
             for name, gap in (("items", float_gap(a.item_vectors, b.item_vectors)),
                               ("users", float_gap(a.user_vectors, b.user_vectors)))]  # fmt: skip
    return "; ".join(found)


def float_columns(folder: Path) -> tuple[str, ...]:
    """The float columns of a folder's parts."""
    first = sorted(folder.glob("*.parquet"))[0]
    return tuple(name for name, dtype in pl.read_parquet_schema(first).items() if dtype.is_float())


def path_rows(run: RepeatRun, view: RepeatView) -> list[dict[str, str]]:
    """The reported rows of every folder of the path, in the path's order."""
    week, tolerance = run.settings.week, run.settings.float_relative
    root = view.paths.state_root
    vectors = VECTORS_FOLDER.format(week=week)
    report = vectors_report(root / vectors, run.record_folder(vectors), week)
    rows = [control_row(vectors, "reported", report)]
    for template in PATH_FOLDERS:
        name = template.format(week=week)
        theirs = run.record_folder(name)
        outcome = compare_folders(root / name, theirs, float_columns(theirs), tolerance)
        within = "within the tolerance" if outcome.passed else "NOT within the tolerance"
        rows.append(control_row(name, "reported", f"{within}: {outcome.measured}"))
    return rows


# ---------------------------------------------------------------- the part


def control_row(compared: str, rule: str, outcome: Outcome | str) -> dict[str, str]:
    """One row of repeats_control.csv; a plain string is a reported value."""
    if isinstance(outcome, str):
        measured, passed = outcome, REPORTED
    else:
        measured, passed = outcome.measured, YES if outcome.passed else NO
    return {"compared": compared, "rule": rule, "measured": measured, "passed": passed}


def require_control(rows: Sequence[Mapping[str, str]]) -> None:
    """Stop if a judged row of the control says "no".

    Raises:
        ValueError: Then; v2-s6-m3 stops (the user's task of 2026-12-22, part C3).
    """
    failed = [row["compared"] for row in rows if row["passed"] == NO]
    if failed:
        raise ValueError(f"the control does not give V4's record: {failed}; v2-s6-m3 stops")


def run_control_check(run: RepeatRun, variant: str) -> None:
    """repeats_control.csv: the path, the lists, then the sums (V4's labels read last)."""
    view, week = run.views[variant], run.settings.week
    rows = [*path_rows(run, view), *list_rows(run, view)]
    labels = slice_labels(repeats_answers(run.own, week, CONTROL_CHECK), week, "all")
    rows += sum_rows(order_sums(run, view, labels), recorded_sums(run), run.settings.sum_relative)
    write_once(run.table_file("control"), CONTROL_COLUMNS, rows)
    for row in rows:
        LOGGER.info("control %s: %s (%s)", row["compared"], row["passed"], row["measured"])
    require_control(rows)
