"""The rehearsal's comparisons on V4 (v2-s5-m0; docs/proposal.md §5.14; configs/v2/final_test.yaml).

Every function here works on the rehearsal's week (V4) only: require_rehearsal_week refuses any
other week before anything is read. It compares an output of the stage-5 path with its record
(a file of stage 2, 3 or 4, or the lock's check) and raises on a difference outside what the
config names as not comparable bit for bit (R5's refit, the four float sums, the DCNv2 arm and
the blend). The checks that need V4's labels read them through stage 4's door
(hmrec.ranking.answers.week_answers, the rehearsal's purpose, recorded first).

    frame and folder comparisons    exact, or within `float_sums` for the four float-sum columns
    pooled_recall                   the mean over the week's queries of |list & labels| / |labels|
    seq_dot_agreement               Pearson correlation and mean absolute difference over the
                                    mean absolute value, of two seq_dot arrays
    equal_input_rows                the rows of V4's wide table whose float sums are bit-equal
                                    to stage 4's (the LightGBM scores are compared there)

This module imports neither torch nor lightgbm (the LightGBM side calls check_lgb).
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.final_test.context import FinalTestRun
from hmrec.final_test.records import check_row, file_sha256
from hmrec.preranking.answers import WeekAnswers
from hmrec.preranking.samples import label_flags
from hmrec.r6_search.records import output_record, verified_folder
from hmrec.ranking.answers import week_answers
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.context import RankingRun
from hmrec.recall_search.measure import WeekLabels
from hmrec.union_search.parts import part_files

MODEL_FILE = "model.txt"
SCORE = "score"
S2F1 = "S2-f1"
LOCK_LGB, LOCK_DCN, LOCK_BLEND = "lock-lgb", "lock-dcn", "lock-blend"


def require_rehearsal_week(run: FinalTestRun, week: str) -> None:
    """Fail unless the week is the rehearsal's (V4).

    Raises:
        ValueError: For any other week.
    """
    if not run.is_rehearsal_week(week):
        raise ValueError(f"the rehearsal compares {run.settings.rehearsal_week} only, not {week}")


# ---------------------------------------------------------------- pure comparisons


def relative_difference(mine: float, theirs: float) -> float:
    """|mine - theirs| / |theirs| (0 when both are 0)."""
    if mine == theirs:
        return 0.0
    return abs(mine - theirs) / max(abs(theirs), 1e-300)


def float_differences(mine: np.ndarray, theirs: np.ndarray) -> tuple[int, float]:
    """(values not bit-equal, the largest |mine - theirs| / max(1, |theirs|)); NaN equals NaN.

    Raises:
        ValueError: If one is NaN where the other is not.
    """
    mine64, theirs64 = mine.astype(np.float64), theirs.astype(np.float64)
    nan_mine, nan_theirs = np.isnan(mine64), np.isnan(theirs64)
    if not np.array_equal(nan_mine, nan_theirs):
        raise ValueError("a value is missing in one table and present in the other")
    present = ~nan_mine
    differing = int(np.count_nonzero(mine64[present] != theirs64[present]))
    if not present.any():
        return differing, 0.0
    gaps = np.abs(mine64[present] - theirs64[present]) / np.maximum(1.0, np.abs(theirs64[present]))
    return differing, float(gaps.max())


def compare_frames(
    mine: pl.DataFrame, theirs: pl.DataFrame, float_columns: Sequence[str], tolerance: float
) -> tuple[int, float]:
    """Compare two frames: the same columns and keys, exact but for the float-sum columns.

    The float-sum columns may differ within `tolerance`. Returns (float-sum values not
    bit-equal, the largest difference).

    Raises:
        ValueError: On any other difference.
    """
    if mine.schema != theirs.schema or mine.height != theirs.height:
        raise ValueError(f"the frames differ in schema or rows ({mine.height}, {theirs.height})")
    exact = [name for name in mine.columns if name not in float_columns]
    if not mine.select(exact).equals(theirs.select(exact), null_equal=True):
        raise ValueError("the frames differ in a column that must be equal")
    differing, largest = 0, 0.0
    for name in [name for name in float_columns if name in mine.columns]:
        count, gap = float_differences(mine[name].to_numpy(), theirs[name].to_numpy())
        differing, largest = differing + count, max(largest, gap)
    if largest > tolerance:
        raise ValueError(f"a float sum differs by {largest:.3g}, above {tolerance:g}")
    return differing, largest


def compare_folders(
    mine: Path, theirs: Path, float_columns: Sequence[str], tolerance: float
) -> str:
    """Compare two committed folders of parts, part by part (see compare_frames); the detail.

    Raises:
        ValueError: If the part counts or a part differ.
    """
    mine_parts = part_files(verified_folder(mine))
    their_parts = part_files(verified_folder(theirs))
    if len(mine_parts) != len(their_parts):
        raise ValueError(f"{mine.name}: {len(mine_parts)} parts against {len(their_parts)}")
    differing, largest = 0, 0.0
    for path, other in zip(mine_parts, their_parts, strict=True):
        count, gap = compare_frames(pl.read_parquet(path), pl.read_parquet(other), float_columns,
                                    tolerance)  # fmt: skip
        differing, largest = differing + count, max(largest, gap)
    return (f"{len(mine_parts)} parts equal; float sums not bit-equal: {differing} "
            f"(largest {largest:.3g})")  # fmt: skip


def pooled_recall(query_ids: np.ndarray, articles: np.ndarray, labels: WeekLabels) -> float:
    """The mean over the week's queries of |list & labels| / |labels| (pairs unique per query).

    Args:
        query_ids: int [pairs]: each listed pair's query.
        articles: int [pairs]: each listed pair's article.
        labels: The week's labels (every query of the week has at least one).
    """
    hits = label_flags(query_ids, articles, labels)
    rows = np.searchsorted(labels.query_ids, query_ids[hits])
    weights = 1.0 / labels.labels_per_query.astype(np.float64)[rows]
    return float(weights.sum() / labels.query_ids.size)


def seq_dot_agreement(first: np.ndarray, second: np.ndarray) -> tuple[float, float, float]:
    """(Pearson correlation, mean |first - second| / mean |first|, max |first - second|).

    A pair missing (NaN) in one array must be missing in the other; missing pairs are left out.

    Raises:
        ValueError: If the arrays differ in length or in their missing pairs.
    """
    if first.shape != second.shape:
        raise ValueError("the two seq_dot arrays differ in length")
    a, b = first.astype(np.float64), second.astype(np.float64)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        raise ValueError("the two seq_dot arrays differ in their missing pairs")
    present = ~np.isnan(a)
    a, b = a[present], b[present]
    correlation = float(np.corrcoef(a, b)[0, 1])
    gaps = np.abs(a - b)
    return correlation, float(gaps.mean() / np.abs(a).mean()), float(gaps.max())


# ---------------------------------------------------------------- the checks of the parts


def rehearsal_answers(run: FinalTestRun, ranking: RankingRun, part: str) -> WeekAnswers:
    """V4's answers through stage 4's door, the read recorded first with the rehearsal's purpose."""
    week = run.settings.rehearsal_week
    return week_answers(ranking, week, (part, run.purpose("v4")))


def compare_r6_lists(
    run: FinalTestRun,
    ranking: RankingRun,
    part: str,
    lists_and_frozen: tuple[Mapping[str, pl.DataFrame], pl.DataFrame],
) -> list[dict[str, str]]:
    """R6's list of V4 from the rehearsed and from the kept model: the recall within tolerance.

    Raises:
        ValueError: If the recalls differ by more than the config's tolerance.
    """
    week = run.settings.rehearsal_week
    lists, frozen = lists_and_frozen
    spec = run.settings.chain_rehearsals["r6"]
    labels = rehearsal_answers(run, ranking, part).labels
    recalls = {name: pooled_recall(frame[QUERY_ID].to_numpy(), frame[ARTICLE_IDX].to_numpy(),
                                   labels) for name, frame in lists.items()}  # fmt: skip
    gap = relative_difference(recalls["rehearsed"], recalls["kept"])
    if gap > spec.recall_relative_tolerance:
        raise ValueError(f"r6: the rehearsed update's recall {recalls['rehearsed']} differs from "
                         f"the kept model's {recalls['kept']} by {gap:.3g}")  # fmt: skip
    same = same_lists_share(lists["rehearsed"], lists["kept"])
    as_frozen = same_lists_share(lists["kept"], frozen)
    detail = (f"Recall@{spec.recall_quota}: rehearsed {recalls['rehearsed']!r}, kept "
              f"{recalls['kept']!r}, relative difference {gap:.3g} (tolerance "
              f"{spec.recall_relative_tolerance:g}); identical lists {same:.4f}; the kept model's "
              f"list scored here equals part C's in {as_frozen:.4f} of the queries")  # fmt: skip
    return [check_row(part, week, "r6_update_recall", detail)]


def same_lists_share(first: pl.DataFrame, second: pl.DataFrame) -> float:
    """The share of queries whose two lists hold the same articles."""
    a = first.group_by(QUERY_ID).agg(pl.col(ARTICLE_IDX).sort().alias("a"))
    b = second.group_by(QUERY_ID).agg(pl.col(ARTICLE_IDX).sort().alias("b"))
    joined = a.join(b, on=QUERY_ID, how="full", coalesce=True)
    same = joined.filter(pl.col("a") == pl.col("b")).height
    return same / max(joined.height, 1)


def compare_seq_dots(
    run: FinalTestRun, part: str, dots: Mapping[str, np.ndarray]
) -> list[dict[str, str]]:
    """seq_dot on V4's panel: the rehearsed update against the kept model, within tolerance.

    Raises:
        ValueError: If the correlation is below, or the mean difference above, the config's.
    """
    week = run.settings.rehearsal_week
    spec = run.settings.chain_rehearsals["r12"]
    correlation, mean_gap, largest = seq_dot_agreement(dots["kept"], dots["rehearsed"])
    scale = seq_dot_agreement(dots["kept"], dots["week_before"])
    if correlation < spec.min_correlation or mean_gap > spec.max_mean_abs_difference:
        raise ValueError(f"r12: seq_dot of the rehearsed update has correlation {correlation} "
                         f"and mean difference {mean_gap} with the kept model's")  # fmt: skip
    detail = (f"correlation {correlation!r} (at least {spec.min_correlation:g}), mean absolute "
              f"difference {mean_gap!r} of the mean (at most {spec.max_mean_abs_difference:g}), "
              f"largest {largest!r}; for scale, the kept models one week apart: correlation "
              f"{scale[0]!r}, mean difference {scale[1]!r}")  # fmt: skip
    return [check_row(part, week, "r12_update_seq_dot", detail)]


def equal_input_rows(mine: Path, theirs: Path, float_columns: Sequence[str]) -> list[np.ndarray]:
    """Bool [rows] per part: the rows of the two wide tables whose float sums are bit-equal."""
    masks = []
    for path, other in zip(part_files(verified_folder(mine)), part_files(verified_folder(theirs)),
                           strict=True):  # fmt: skip
        a = pl.read_parquet(path, columns=list(float_columns))
        b = pl.read_parquet(other, columns=list(float_columns))
        mask = np.ones(a.height, dtype=bool)
        for name in float_columns:
            x, y = a[name].to_numpy(), b[name].to_numpy()
            mask &= (x == y) | (np.isnan(x) & np.isnan(y))
        masks.append(mask)
    return masks


def check_lgb(run: FinalTestRun, part: str, folders: tuple[Path, Path]) -> list[dict[str, str]]:
    """r-lgb: the model file is m1's, and the scores are lock-lgb's on the equal-input rows.

    Raises:
        ValueError: If the model's sha256 differs, or a score of an equal-input row differs.
    """
    week = run.settings.rehearsal_week
    model_folder, scores_folder = folders
    m1_folder = run.state("lgb").ranking_search_dir(S2F1, week)
    m1_sha = str(output_record(verified_folder(m1_folder))["files"][MODEL_FILE])
    mine_sha = file_sha256(model_folder / MODEL_FILE)
    if mine_sha != m1_sha:
        raise ValueError(f"r-lgb: the model of V4 has sha256 {mine_sha}, m1's {m1_sha}")
    float_columns = run.m0.settings.float_sums.columns
    masks = equal_input_rows(run.paths.ranking_output_dir(week, "wide"),
                             run.state("ranking").ranking_output_dir(week, "wide"),
                             float_columns)  # fmt: skip
    kept = part_files(verified_folder(run.state("final").ranking_final_dir(LOCK_LGB, week)))
    mine = part_files(verified_folder(scores_folder))
    other_rows = 0
    for path, other, mask in zip(mine, kept, masks, strict=True):
        a, b = pl.read_parquet(path), pl.read_parquet(other)
        if not a.select(QUERY_ID, ARTICLE_IDX).equals(b.select(QUERY_ID, ARTICLE_IDX)):
            raise ValueError("r-lgb: the scored keys differ from lock-lgb's")
        if not np.array_equal(a[SCORE].to_numpy()[mask], b[SCORE].to_numpy()[mask]):
            raise ValueError("r-lgb: a score of an equal-input row differs from lock-lgb's")
        other_rows += int((~mask).sum())
    detail = (f"model sha256 {mine_sha} = m1's; scores equal to lock-lgb's on every equal-input "
              f"row; rows with a float sum not bit-equal: {other_rows}")  # fmt: skip
    return [check_row(part, week, "lgb_model_and_scores", detail)]


def check_dcn(run: FinalTestRun, part: str, scores_folder: Path) -> list[dict[str, str]]:
    """r-dcn: the keys are lock-dcn's; the largest score difference is reported.

    Not exact: the arm is trained again on a GPU, and its sums are compared in r-eval within
    the lock's 1e-5.

    Raises:
        ValueError: If the scored keys differ.
    """
    week = run.settings.rehearsal_week
    kept = part_files(verified_folder(run.state("final").ranking_final_dir(LOCK_DCN, week)))
    largest = 0.0
    for path, other in zip(part_files(verified_folder(scores_folder)), kept, strict=True):
        a, b = pl.read_parquet(path), pl.read_parquet(other)
        if not a.select(QUERY_ID, ARTICLE_IDX).equals(b.select(QUERY_ID, ARTICLE_IDX)):
            raise ValueError("r-dcn: the scored keys differ from lock-dcn's")
        gap = np.abs(a[SCORE].to_numpy().astype(np.float64) - b[SCORE].to_numpy())
        largest = max(largest, float(gap.max()))
    detail = f"keys equal to lock-dcn's; the largest score difference {largest!r}"
    return [check_row(part, week, "dcn_scores", detail)]
