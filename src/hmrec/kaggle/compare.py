"""The rehearsal's comparison: T4's buyers of R01 and R02 against m0's frozen files (v2-s5-m2).

docs/proposal.md §5.15; configs/v2/kaggle.yaml (rehearsal). The rule is the user's of 2026-12-14:
float noise from the batch composition is accepted; a structural difference is not. With
tol = 1.0e-6 x max(1, |m0's value|):

INPUTS (any failure fails the rehearsal, after the tables are written)
    vectors     R6's and R12's user vectors: the largest difference within tol; the share of
                buyers whose vector is bit-equal, and the largest difference, reported
    channels    every channel's score within tol on the pairs both have; a pair only one side
                has must lie at the cut (its score within tol of the other side's last kept
                score, whose list is full); the ranks equal, except among rows within tol of
                another row of the same list; the buyers with any such difference counted
    columns     tt_dot, seq_dot and the four float-sum columns within tol, in the pre-ranking
                table and the wide table, on the pairs both have
OUTPUTS
    panel       the share of buyers with the same 300 pairs (reported only)
    top-12      the LightGBM arm's and the blend's: the same ordered list for at least 99% of
                the buyers, each (below: m2 stops and the user decides); the mean number of
                shared articles of the differing lists reported
    bit-equal   every buyer whose panel rows are bit-equal to m0's (the same pairs, every one of
                the 69 columns S2-f1 reads) has bit-equal LightGBM scores and the same LightGBM
                Top-12; one exception fails the rehearsal
    dcnv2       within the lock's 1.0e-5 (relative) on the rows whose 69 inputs are bit-equal;
                on the others the largest difference and the share above 1.0e-5 reported

The buyers are m0's frozen query list of T4 (who bought in T4), read as a file: no label is read.
m0's files are matched to the rehearsal's by customer_idx (m0's query_id is a position among
T4's buyers; the rehearsal's is 170,000,000 + customer_idx).

Torch side (R12's vectors are read by hmrec.recall_v2.sequential.infer); no lightgbm.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.kaggle.context import KaggleRun
from hmrec.kaggle.plan import CHANNELS
from hmrec.kaggle.settings import Tolerance
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import verified_folder
from hmrec.ranking.records import write_once
from hmrec.ranking.steps import PANELS_RUN
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_v2.sequential.infer import load_sequence_vectors
from hmrec.union_search.parts import part_files
from hmrec.vectors import load_vectors

CUSTOMER, ARTICLE, QUERY, SCORE, RANK = "customer_idx", "article_idx", "query_id", "score", "rank"
TABLE_COLUMNS = ("tt_dot", "seq_dot")
R6_VECTORS, R12_FOLDER, TWOTOWER, R12 = "r6v2_vectors", "r12_vectors", "twotower", "r12"
TABLE, WIDE = "table", "wide"
INPUT_COLUMNS = (
    "check",
    "compared",
    "bit_equal_share",
    "largest_difference",
    "outside_tol",
    "buyers_with_difference",
    "passed",
    "detail",
)
OUTPUT_COLUMNS = (
    "check",
    "compared",
    "same",
    "share",
    "threshold",
    "mean_shared_if_different",
    "passed",
    "detail",
)
STATUS_COLUMNS = ("status", "buyers", "failed_checks", "run_id")


@dataclass(frozen=True)
class Buyers:
    """T4's buyers among the rehearsal's shards.

    Attributes:
        frame: customer_idx, m0's query_id, the shard, the rehearsal's query_id.
    """

    frame: pl.DataFrame

    def m0_ids(self) -> pl.Series:
        """m0's query ids of the buyers."""
        return self.frame["m0_query_id"]

    def shard_ids(self, shard: str) -> pl.Series:
        """The rehearsal shard's query ids of its buyers."""
        return self.frame.filter(pl.col("shard") == shard)["r_query_id"]


def tol_of(reference: np.ndarray, tolerance: Tolerance) -> np.ndarray:
    """The tolerance: relative x max(floor, |reference|), float64."""
    return tolerance.relative * np.maximum(tolerance.floor, np.abs(reference.astype(np.float64)))


def same_values(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise bit-equality, NaN equal to NaN (bool, the shape of a)."""
    if np.issubdtype(a.dtype, np.floating) or np.issubdtype(b.dtype, np.floating):
        a64, b64 = a.astype(np.float64), b.astype(np.float64)
        return (a64 == b64) | (np.isnan(a64) & np.isnan(b64))
    return a == b


def within_tol(new: np.ndarray, old: np.ndarray, tolerance: Tolerance) -> np.ndarray:
    """|new - old| within tol of m0's value; NaN only matches NaN (bool)."""
    new64, old64 = new.astype(np.float64), old.astype(np.float64)
    both_nan = np.isnan(new64) & np.isnan(old64)
    close = np.abs(new64 - old64) <= tol_of(np.nan_to_num(old64), tolerance)
    return both_nan | (close & ~np.isnan(new64) & ~np.isnan(old64))


def largest_gap(new: np.ndarray, old: np.ndarray) -> float:
    """The largest |new - old| over values that are not NaN on both sides (0 if none)."""
    gaps = np.abs(new.astype(np.float64) - old.astype(np.float64))
    gaps = gaps[~np.isnan(gaps)]
    return float(gaps.max()) if gaps.size else 0.0


# ---------------------------------------------------------------- reading


def read_parts(folder: Path, columns: Sequence[str] | None, ids: pl.Series) -> pl.DataFrame:
    """A committed folder's parts, only the rows of the given query ids."""
    frames = []
    for path in part_files(verified_folder(folder)):
        frame = pl.read_parquet(path, columns=list(columns) if columns else None)
        frames.append(frame.filter(pl.col(QUERY).is_in(ids.implode())))
    return pl.concat(frames)


def with_customers(frame: pl.DataFrame, mapping: pl.DataFrame) -> pl.DataFrame:
    """The frame keyed by customer_idx (mapping: query_id -> customer_idx), query_id dropped."""
    return frame.join(mapping, on=QUERY, how="inner").drop(QUERY)


def buyers_of(run: KaggleRun) -> Buyers:
    """T4's buyers in R01 and R02 (m0's frozen T4 query list, as a file).

    Raises:
        ValueError: If fewer than the config's least, or not the number the config records.
    """
    t4 = run.settings.week.window[-1]
    m0 = read_week_queries(run.test(), t4).select(QUERY, CUSTOMER)
    frames = []
    for shard in run.settings.rehearsal.shards:
        first, end = run.settings.shard_range(shard)
        inside = m0.filter(pl.col(CUSTOMER).is_between(first, end - 1))
        base = run.settings.rehearsal.query_id_base
        frames.append(
            inside.rename({QUERY: "m0_query_id"}).with_columns(
                pl.lit(shard).alias("shard"),
                (pl.col(CUSTOMER).cast(pl.Int64) + base).cast(pl.Int32).alias("r_query_id"),
            )
        )
    frame = pl.concat(frames)
    rehearsal = run.settings.rehearsal
    if frame.height < rehearsal.min_t4_buyers or frame.height != rehearsal.t4_buyers:
        raise ValueError(
            f"the rehearsal compares {frame.height} buyers; the config records "
            f"{rehearsal.t4_buyers} (at least {rehearsal.min_t4_buyers})"
        )
    return Buyers(frame)


def m0_mapping(buyers: Buyers) -> pl.DataFrame:
    """m0's query_id -> customer_idx of the buyers."""
    return buyers.frame.select(pl.col("m0_query_id").alias(QUERY), CUSTOMER)


def r_mapping(buyers: Buyers) -> pl.DataFrame:
    """The rehearsal's query_id -> customer_idx of the buyers."""
    return buyers.frame.select(pl.col("r_query_id").alias(QUERY), CUSTOMER)


def both_sides(
    run: KaggleRun,
    folders: tuple[Path, Mapping[str, Path]],
    columns: Sequence[str] | None,
    buyers: Buyers,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(m0's rows, the rehearsal's rows) of one output for the buyers, keyed by customer_idx."""
    m0_folder, shard_folders = folders
    mine = pl.concat(
        [
            read_parts(folder, columns, buyers.shard_ids(shard))
            for shard, folder in shard_folders.items()
        ]
    )
    theirs = read_parts(m0_folder, columns, buyers.m0_ids())
    return with_customers(theirs, m0_mapping(buyers)), with_customers(mine, r_mapping(buyers))


# ---------------------------------------------------------------- the inputs


def vector_rows(vectors_of: tuple[np.ndarray, np.ndarray], customers: np.ndarray) -> pl.DataFrame:
    """customer_idx and the vector's row of the given customers that have a vector."""
    index, values = vectors_of
    keep = np.isin(index, customers)
    return pl.DataFrame({CUSTOMER: index[keep], "row": np.nonzero(keep)[0]}).sort(CUSTOMER)


def vector_check(
    name: str,
    old: tuple[np.ndarray, np.ndarray],
    new: tuple[np.ndarray, np.ndarray],
    customers: np.ndarray,
    tolerance: Tolerance,
) -> dict[str, str]:
    """R6's or R12's user vectors of the buyers: the same buyers have one, within tol."""
    old_rows, new_rows = vector_rows(old, customers), vector_rows(new, customers)
    same_buyers = old_rows[CUSTOMER].equals(new_rows[CUSTOMER])
    a = old[1][old_rows["row"].to_numpy()].astype(np.float64)
    b = new[1][new_rows["row"].to_numpy()].astype(np.float64) if same_buyers else a
    inside = within_tol(b, a, tolerance)
    bit_equal = same_values(b, a).all(axis=1)
    outside = int((~inside).sum())
    passed = same_buyers and outside == 0
    return {
        "check": name,
        "compared": str(old_rows.height),
        "bit_equal_share": f"{bit_equal.mean() if bit_equal.size else 1.0:.6f}",
        "largest_difference": repr(largest_gap(b, a)),
        "outside_tol": str(outside),
        "buyers_with_difference": str(int((~bit_equal).sum())),
        "passed": str(passed),
        "detail": "" if same_buyers else "the buyers with a vector differ",
    }


def near_ties(frame: pl.DataFrame, tolerance: Tolerance) -> pl.Series:
    """Per row (in the frame's order): another row of the same customer within tol of its score."""
    ordered = frame.with_row_index("position").sort([CUSTOMER, SCORE])
    scores = ordered[SCORE].to_numpy().astype(np.float64)
    same_customer = ordered[CUSTOMER].to_numpy()
    tol = tol_of(scores, tolerance)
    gaps = np.abs(np.diff(scores))
    neighbour = same_customer[1:] == same_customer[:-1]
    close = neighbour & (gaps <= np.maximum(tol[1:], tol[:-1]))
    flags = np.zeros(scores.size, dtype=bool)
    flags[1:] |= close
    flags[:-1] |= close
    result = pl.DataFrame({"position": ordered["position"], "tie": flags}).sort("position")
    return result["tie"]


def at_the_cut(only: pl.DataFrame, other: pl.DataFrame, quota: int, tolerance: Tolerance) -> int:
    """How many pairs one side alone has are NOT at the other side's cut (unexplained).

    A pair is at the cut if the other side's list of its customer is full (quota rows) and the
    pair's score is within tol of that list's last kept (lowest) score.
    """
    if only.is_empty():
        return 0
    cut = other.group_by(CUSTOMER).agg(pl.len().alias("rows"), pl.col(SCORE).min().alias("last"))
    joined = only.join(cut, on=CUSTOMER, how="left")
    last = joined["last"].to_numpy().astype(np.float64)
    full = joined["rows"].fill_null(0).to_numpy() == quota
    gap = np.abs(joined[SCORE].to_numpy().astype(np.float64) - last)
    explained = full & (gap <= tol_of(np.nan_to_num(last), tolerance))
    return int((~explained).sum())


def channel_check(
    name: str, sides: tuple[pl.DataFrame, pl.DataFrame], quota: int, tolerance: Tolerance
) -> dict[str, str]:
    """One channel's lists of the buyers: scores, pairs and ranks (see the module docstring)."""
    old, new = (side.select(CUSTOMER, ARTICLE, SCORE, RANK) for side in sides)
    keys = [CUSTOMER, ARTICLE]
    common = old.join(new, on=keys, how="inner", suffix="_new")
    only_old = old.join(new, on=keys, how="anti")
    only_new = new.join(old, on=keys, how="anti")
    a, b = common[SCORE].to_numpy(), common[f"{SCORE}_new"].to_numpy()
    outside = int((~within_tol(b, a, tolerance)).sum())
    unexplained = at_the_cut(only_old, new, quota, tolerance) + at_the_cut(
        only_new, old, quota, tolerance
    )
    moved = common.filter(pl.col(RANK) != pl.col(f"{RANK}_new"))
    ties = near_ties(old, tolerance)
    tied = old.with_columns(ties.alias("tie")).join(moved.select(keys), on=keys, how="semi")
    unexplained += int((~tied["tie"]).sum())
    touched = pl.concat(
        [only_old.select(CUSTOMER), only_new.select(CUSTOMER), moved.select(CUSTOMER)]
    ).unique()
    bit_equal = float(same_values(b, a).mean()) if a.size else 1.0
    passed = outside == 0 and unexplained == 0
    detail = (
        f"{only_old.height} pairs only in m0's, {only_new.height} only in the rehearsal's, "
        f"{moved.height} ranks moved; {unexplained} not explained by a near-tie"
    )
    return {
        "check": name,
        "compared": str(common.height),
        "bit_equal_share": f"{bit_equal:.6f}",
        "largest_difference": repr(largest_gap(b, a)),
        "outside_tol": str(outside),
        "buyers_with_difference": str(touched.height),
        "passed": str(passed),
        "detail": detail,
    }


def column_check(
    name: str,
    sides: tuple[pl.DataFrame, pl.DataFrame],
    columns: Sequence[str],
    tolerance: Tolerance,
) -> list[dict[str, str]]:
    """Float columns of one output on the pairs both sides have, each within tol."""
    old, new = sides
    common = old.join(new, on=[CUSTOMER, ARTICLE], how="inner", suffix="_new")
    rows = []
    for column in columns:
        if column not in old.columns or column not in new.columns:
            continue
        a, b = common[column].to_numpy(), common[f"{column}_new"].to_numpy()
        outside = int((~within_tol(b, a, tolerance)).sum())
        equal = same_values(b, a)
        rows.append(
            {
                "check": f"{name}:{column}",
                "compared": str(common.height),
                "bit_equal_share": f"{equal.mean() if equal.size else 1.0:.6f}",
                "largest_difference": repr(largest_gap(b, a)),
                "outside_tol": str(outside),
                "buyers_with_difference": str(
                    common.filter(~pl.Series(equal))[CUSTOMER].n_unique()
                ),
                "passed": str(outside == 0),
                "detail": "",
            }
        )
    return rows


# ---------------------------------------------------------------- the outputs


def same_sets(old: pl.DataFrame, new: pl.DataFrame) -> pl.DataFrame:
    """Per customer: whether the two sides hold the same set of articles."""
    keys = [CUSTOMER, ARTICLE]
    differing = pl.concat(
        [
            old.select(keys).join(new.select(keys), on=keys, how="anti"),
            new.select(keys).join(old.select(keys), on=keys, how="anti"),
        ]
    )
    customers = pl.concat([old.select(CUSTOMER), new.select(CUSTOMER)]).unique()
    bad = differing.select(CUSTOMER).unique().with_columns(pl.lit(False).alias("same"))
    return customers.join(bad, on=CUSTOMER, how="left").with_columns(pl.col("same").fill_null(True))


def same_lists(old: pl.DataFrame, new: pl.DataFrame) -> pl.DataFrame:
    """Per customer: the same ordered list of articles, and how many articles both lists hold."""

    def lists(frame: pl.DataFrame) -> pl.DataFrame:
        return (
            frame.sort([CUSTOMER, RANK])
            .group_by(CUSTOMER, maintain_order=True)
            .agg(pl.col(ARTICLE).alias("items"))
        )

    joined = lists(old).join(lists(new), on=CUSTOMER, how="full", suffix="_new", coalesce=True)
    same = joined.select(
        CUSTOMER,
        (pl.col("items") == pl.col("items_new")).fill_null(False).alias("same"),
        pl.col("items")
        .list.set_intersection(pl.col("items_new"))
        .list.len()
        .fill_null(0)
        .alias("shared"),
    )
    return same


def top12_check(
    name: str, sides: tuple[pl.DataFrame, pl.DataFrame], least: float
) -> dict[str, str]:
    """An order's Top-12: the same ordered list for at least `least` of the buyers."""
    found = same_lists(*sides)
    same = int(found["same"].sum())
    share = same / found.height if found.height else 1.0
    differing = found.filter(~pl.col("same"))
    mean_shared = float(differing["shared"].to_numpy().mean()) if differing.height else 12.0
    return {
        "check": name,
        "compared": str(found.height),
        "same": str(same),
        "share": f"{share:.6f}",
        "threshold": repr(least),
        "mean_shared_if_different": f"{mean_shared:.4f}",
        "passed": str(share >= least),
        "detail": f"{found.height - same} lists differ",
    }


def bit_equal_rows(
    sides: tuple[pl.DataFrame, pl.DataFrame], columns: Sequence[str]
) -> pl.DataFrame:
    """Per pair both sides have: whether all its inputs are bit-equal; per customer below."""
    old, new = sides
    common = old.join(new, on=[CUSTOMER, ARTICLE], how="inner", suffix="_new")
    equal = np.ones(common.height, dtype=bool)
    for column in columns:
        equal &= same_values(common[f"{column}_new"].to_numpy(), common[column].to_numpy())
    return common.select(CUSTOMER, ARTICLE).with_columns(pl.Series("equal", equal))


def bit_equal_buyers(rows: pl.DataFrame, pairs_same: pl.DataFrame) -> pl.Series:
    """The buyers whose panel rows are bit-equal: the same pairs, every input of every row."""
    every = rows.group_by(CUSTOMER).agg(pl.col("equal").all())
    joined = pairs_same.join(every, on=CUSTOMER, how="left").with_columns(
        pl.col("equal").fill_null(False)
    )
    return joined.filter(pl.col("same") & pl.col("equal"))[CUSTOMER]


def bit_equal_check(
    buyers: pl.Series,
    scores: tuple[pl.DataFrame, pl.DataFrame],
    tops: tuple[pl.DataFrame, pl.DataFrame],
) -> dict[str, str]:
    """Every buyer with bit-equal panel rows has bit-equal LightGBM scores and the same Top-12."""
    old, new = (side.filter(pl.col(CUSTOMER).is_in(buyers.implode())) for side in scores)
    common = old.join(new, on=[CUSTOMER, ARTICLE], how="inner", suffix="_new")
    unequal = common.filter(
        ~pl.Series(same_values(common[f"{SCORE}_new"].to_numpy(), common[SCORE].to_numpy()))
    )
    lists = same_lists(*(side.filter(pl.col(CUSTOMER).is_in(buyers.implode())) for side in tops))
    exceptions = set(unequal[CUSTOMER].to_list()) | set(
        lists.filter(~pl.col("same"))[CUSTOMER].to_list()
    )
    return {
        "check": "bit_equal_inputs_lightgbm",
        "compared": str(buyers.len()),
        "same": str(buyers.len() - len(exceptions)),
        "share": "",
        "threshold": "every one",
        "mean_shared_if_different": "",
        "passed": str(not exceptions),
        "detail": f"{len(exceptions)} exceptions among the buyers with bit-equal panel rows",
    }


def dcn_check(
    rows: pl.DataFrame, scores: tuple[pl.DataFrame, pl.DataFrame], tolerance: float
) -> dict[str, str]:
    """DCNv2 within 1e-5 x max(1, |m0's|) on the rows whose inputs are bit-equal; else reported."""
    old, new = scores
    common = old.join(new, on=[CUSTOMER, ARTICLE], how="inner", suffix="_new").join(
        rows, on=[CUSTOMER, ARTICLE], how="inner"
    )
    a = common[SCORE].to_numpy().astype(np.float64)
    b = common[f"{SCORE}_new"].to_numpy().astype(np.float64)
    gap = np.abs(a - b)
    allowed = tolerance * np.maximum(1.0, np.abs(a))
    equal_inputs = common["equal"].to_numpy()
    outside_equal = int((gap[equal_inputs] > allowed[equal_inputs]).sum())
    other = gap[~equal_inputs]
    detail = (
        f"{int(equal_inputs.sum())} rows with bit-equal inputs, {outside_equal} outside; "
        f"on the other {other.size} rows the largest difference "
        f"{float(other.max()) if other.size else 0.0:.3g} and the share above the "
        f"tolerance {float((other > allowed[~equal_inputs]).mean()) if other.size else 0.0:.4f}"
    )
    return {
        "check": "dcnv2_scores",
        "compared": str(common.height),
        "same": str(int(equal_inputs.sum()) - outside_equal),
        "share": "",
        "threshold": repr(tolerance),
        "mean_shared_if_different": "",
        "passed": str(outside_equal == 0),
        "detail": detail,
    }


def panel_check(sides: tuple[pl.DataFrame, pl.DataFrame]) -> tuple[dict[str, str], pl.DataFrame]:
    """The share of buyers with the same 300 pairs (reported); the per-buyer flags."""
    found = same_sets(*sides)
    same = int(found["same"].sum())
    share = same / found.height if found.height else 1.0
    return (
        {
            "check": "panel_same_pairs",
            "compared": str(found.height),
            "same": str(same),
            "share": f"{share:.6f}",
            "threshold": "reported only",
            "mean_shared_if_different": "",
            "passed": "True",
            "detail": "",
        },
        found,
    )


# ---------------------------------------------------------------- the run


def shard_folders(
    run: KaggleRun, folder_of: Callable[[RecallDiagnosisPaths, str], Path]
) -> dict[str, Path]:
    """The rehearsal shards' folder of one output (folder_of: paths, shard -> folder)."""
    return {shard: folder_of(run.paths, shard) for shard in run.settings.rehearsal.shards}


def output_pair(
    run: KaggleRun, folder_of: Callable[[RecallDiagnosisPaths, str], Path]
) -> tuple[Path, dict[str, Path]]:
    """(m0's folder of T4, the rehearsal shards' folders) of one output."""
    return folder_of(run.test(), run.settings.week.window[-1]), shard_folders(run, folder_of)


def present(folder: Path, wanted: Sequence[str]) -> list[str]:
    """The wanted columns the folder's first part holds, in the wanted order."""
    names = pl.read_parquet_schema(part_files(verified_folder(folder))[0]).keys()
    return [name for name in wanted if name in names]


def user_vectors(folder: Path, fold: str, source: str) -> tuple[np.ndarray, np.ndarray]:
    """(customer_idx, user vectors) of a committed vectors folder (R6's or R12's)."""
    folder = verified_folder(folder)
    vectors = (
        load_sequence_vectors(folder, fold) if source == R12 else load_vectors(folder, source, fold)
    )
    return vectors.user_customer_idx, vectors.user_vectors


def joined_vectors(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """The shards' (customer_idx, vectors) put together."""
    return (
        np.concatenate([index for index, _ in parts]),
        np.concatenate([values for _, values in parts]),
    )


def vector_rows_of(run: KaggleRun, buyers: Buyers) -> list[dict[str, str]]:
    """R6's and R12's user vectors of the buyers."""
    t4, test, tol = run.settings.week.window[-1], run.test(), run.settings.rehearsal.tolerance
    customers = buyers.frame[CUSTOMER].to_numpy()
    shards = run.settings.rehearsal.shards
    r6_old = user_vectors(test.search_week_dir(t4) / R6_VECTORS, t4, TWOTOWER)
    r6_new = joined_vectors(
        [user_vectors(run.paths.search_week_dir(s) / R6_VECTORS, s, TWOTOWER) for s in shards]
    )
    r12_old = user_vectors(test.prerank_output_dir(t4, R12_FOLDER), t4, R12)
    r12_new = joined_vectors(
        [user_vectors(run.paths.prerank_output_dir(s, R12_FOLDER), s, R12) for s in shards]
    )
    return [
        vector_check("r6_user_vectors", r6_old, r6_new, customers, tol),
        vector_check("r12_user_vectors", r12_old, r12_new, customers, tol),
    ]


def input_rows(run: KaggleRun, buyers: Buyers) -> list[dict[str, str]]:
    """Every input check (see the module docstring)."""
    tol = run.settings.rehearsal.tolerance
    rows = vector_rows_of(run, buyers)
    quotas = run.base.m0.stage3.lock.quotas
    for channel in CHANNELS:
        folders = output_pair(run, lambda paths, week, c=channel: paths.search_week_dir(week) / c)
        sides = both_sides(run, folders, [QUERY, ARTICLE, SCORE, RANK], buyers)
        rows.append(channel_check(f"channel:{channel}", sides, int(quotas[channel]), tol))
    wanted = [*TABLE_COLUMNS, *run.settings.rehearsal.float_sum_columns]
    for name, folder_of in (
        ("table", lambda paths, week: paths.prerank_output_dir(week, TABLE)),
        ("wide", lambda paths, week: paths.ranking_output_dir(week, WIDE)),
    ):
        folders = output_pair(run, folder_of)
        columns = present(folders[0], wanted)
        sides = both_sides(run, folders, [QUERY, ARTICLE, *columns], buyers)
        rows += column_check(name, sides, columns, tol)
    return rows


def output_rows(run: KaggleRun, buyers: Buyers) -> list[dict[str, str]]:
    """Every output check (see the module docstring)."""
    rehearsal = run.settings.rehearsal
    panel_row, pairs_same = panel_check(
        both_sides(
            run,
            output_pair(run, lambda paths, week: paths.prerank_search_dir(PANELS_RUN, week)),
            [QUERY, ARTICLE],
            buyers,
        )
    )
    rows = [panel_row]
    tops = {}
    for order in ("lightgbm", "blend"):
        folders = output_pair(
            run, lambda paths, week, o=order: paths.final_test_dir(f"top12-{o}", week)
        )
        tops[order] = both_sides(run, folders, [QUERY, ARTICLE, RANK], buyers)
        rows.append(top12_check(f"top12_{order}", tops[order], rehearsal.min_same_top12_share))
    columns = list(run.base.lock["lightgbm"]["columns"])
    wide = both_sides(
        run,
        output_pair(run, lambda paths, week: paths.ranking_output_dir(week, WIDE)),
        [QUERY, ARTICLE, *columns],
        buyers,
    )
    equal_rows = bit_equal_rows(wide, columns)
    scores = {
        kind: both_sides(
            run,
            output_pair(run, lambda paths, week, k=kind: paths.final_test_dir(k, week)),
            [QUERY, ARTICLE, SCORE],
            buyers,
        )
        for kind in ("lgb_scores", "dcn_scores")
    }
    rows.append(
        bit_equal_check(
            bit_equal_buyers(equal_rows, pairs_same), scores["lgb_scores"], tops["lightgbm"]
        )
    )
    rows.append(dcn_check(equal_rows, scores["dcn_scores"], rehearsal.dcnv2_tolerance))
    return rows


def run_rehearsal_compare(run: KaggleRun, part: str) -> None:
    """r-compare: the tables, then a stop if a check failed.

    Raises:
        ValueError: If an input check fails, a Top-12 is the same for fewer than 99% of the
            buyers, or a buyer with bit-equal panel rows has another LightGBM result.
    """
    buyers = buyers_of(run)
    inputs, outputs = input_rows(run, buyers), output_rows(run, buyers)
    write_once(run.results / f"rehearsal_inputs_{part}.csv", INPUT_COLUMNS, inputs)
    write_once(run.results / f"rehearsal_outputs_{part}.csv", OUTPUT_COLUMNS, outputs)
    failed = [row["check"] for row in (*inputs, *outputs) if row["passed"] != "True"]
    status = "passed" if not failed else "failed"
    write_once(
        run.results / f"rehearsal_status_{part}.csv",
        STATUS_COLUMNS,
        [
            {
                "status": status,
                "buyers": str(buyers.frame.height),
                "failed_checks": ";".join(failed),
                "run_id": run.run_id,
            }
        ],
    )
    if failed:
        raise ValueError(f"the rehearsal failed: {failed}; m2 stops and reports")
