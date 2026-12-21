"""The comparisons of m2's acceptance (docs/mlops_v2.md §14.2; configs/v2/tick.yaml, acceptance_m2).

Each part is a job of its own on a full-customer pipeline state (scripts/v2_tick.py --compare),
writing results/acceptance_<part>.csv once (hmrec.tick_v2.compare.write_acceptance's rules):

    full-t4     after the T4 tick, before the K tick's schedule exists:
                  R5's list: the share of stage 5 m0's T4 (customer, article) pairs of R5 that the
                  tick's shards hold for T4's buyers (at least r5_pairs_kept_min)
                  the pre-ranker's and S2-f1's files against m0's models of T4 (exact)
                  T4's buyers' LightGBM and blend Top-12 against m0's frozen ones (the 99% rule)
    full-close  after the K tick:
                  MAP@12 of each order over T4's buyers (c2-evaluate's sums against the one
                  evaluation): the advisor's corrected rule (configs/v2/tick.yaml, map_relative)
                  T4's samples against v2-s5-m2's samples-T4 (the share of equal rows, reported)
                  K's pre-ranker and S2-f1 against v2-s5-m2's (exact if T4's samples and wide table
                  equal the ones v2-s5-m2 trained on; else reported)
    full-k      after the K tick: every customer's LightGBM and blend Top-12 against the shards of
                the two submitted files (states/s5m2-kaggle, K01 ... K18; the 99% rule)
    releases    after the K tick: each release's checks all passed, each loads with the service's
                loader, and the pointer names the latest
    check7      (hmrec.tick_v2.job.run_check7) the exact check of §7
    full-check7 after check7: its committed outputs by its corrected rule, and R12's vectors on the
                two paths (hmrec.tick_v2.compare_check7; no label read)

A customer's Top-12 is compared as the ordered list of its 12 articles; queries are matched by
customer_idx (query_id minus the week's base), so a shard's file and a buyers-mode file compare.
This module computes nothing of the system and reads no label (c2-evaluate's values are a table of
the K tick). It loads neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from hmrec.csv_records import read_rows
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import output_record, verified_folder
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.serving_release import ReleaseError, load_release, read_pointer
from hmrec.tick_v2.compare import (
    Attempt,
    Outcome,
    acceptance_row,
    closed_attempt,
    compare_frames,
    compare_step_files,
    relative_difference,
    values_of,
)
from hmrec.tick_v2.compare_check7 import PART as PART_CHECK7
from hmrec.tick_v2.compare_check7 import CheckRule, Roots, corrected_check_rows
from hmrec.tick_v2.compare_k import PART as PART_K2
from hmrec.tick_v2.compare_k import KRule, Runs, judged_rows, reported_rows, tally_runs
from hmrec.tick_v2.layout import PipelineState, state_root_of
from hmrec.tick_v2.release import CHECK_COLUMNS
from hmrec.tick_v2.settings import TickSettings
from hmrec.tick_v2.shards import SHARD_COLUMNS, shards_table_file
from hmrec.union_search.parts import part_files

FULL_PARTS = ("full-t4", "full-close", "full-k", "releases", "check7", "full-k2", "full-check7")
CUSTOMER, ARTICLE, RANK, QUERY = "customer_idx", "article_idx", "rank", "query_id"
# The four float-sum columns (configs/v2/tick.yaml, acceptance.float_sum_columns).
FLOAT_SUMS = ("item_price_mean_4w", "item_discount_ratio", "ui_decay_ptype", "ui_decay_section")


@dataclass(frozen=True)
class M2Acceptance:
    """configs/v2/tick.yaml, acceptance_m2 (see the config for every field)."""

    raw: Mapping[str, Any]

    def record(self, name: str) -> str:
        """A record's state key (records.<name>)."""
        return str(self.raw["records"][name])

    def number(self, name: str) -> float:
        """A threshold."""
        return float(self.raw[name])

    def names(self, name: str) -> tuple[str, ...]:
        """A list of names or folders."""
        return tuple(str(value) for value in self.raw[name])


def load_m2(config_file: Path) -> M2Acceptance:
    """The acceptance_m2 section of configs/v2/tick.yaml."""
    return M2Acceptance(yaml.safe_load(config_file.read_text(encoding="utf-8"))["acceptance_m2"])


def replay_attempt(settings: TickSettings, state: PipelineState, position: int) -> Attempt:
    """The closed attempt of the replay's first (0) or second (1) tick of a full-customer state."""
    return closed_attempt(settings, state, settings.replay_anchors[position])


# ---------------------------------------------------------------- reading lists by customer


def read_parts(folder: Path, columns: list[str]) -> pl.DataFrame:
    """Every part of a committed folder (checked against its record), concatenated.

    An empty `columns` reads every column.
    """
    return pl.concat(
        [
            pl.read_parquet(path, columns=columns or None)
            for path in part_files(verified_folder(folder))
        ]
    )


def with_customers(frame: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    """A frame keyed by query_id, with each query's customer_idx (the week's query list)."""
    return frame.join(queries.select(QUERY, CUSTOMER), on=QUERY, how="inner")


def week_rows(
    base: RecallDiagnosisPaths, root: Path, folder: str, week: str, columns: list[str]
) -> pl.DataFrame:
    """One week's folder in a state, with customer_idx (its query list)."""
    queries = read_week_queries(replace(base, state_root=root), week)
    return with_customers(read_parts(root / folder.format(week=week), columns), queries)


def shard_rows(
    base: RecallDiagnosisPaths, work_root: Path, folder: str, columns: list[str]
) -> pl.DataFrame:
    """Every shard's folder of a full-customer tick, with customer_idx (the shards' query lists)."""
    paths = replace(base, state_root=work_root)
    shards = [row["shard"] for row in read_rows(shards_table_file(work_root), SHARD_COLUMNS)]
    frames = [
        with_customers(
            read_parts(work_root / folder.format(week=shard), columns),
            read_week_queries(paths, shard),
        )
        for shard in shards
    ]
    return pl.concat(frames)


def ordered_lists(frame: pl.DataFrame) -> pl.DataFrame:
    """customer_idx and its articles in rank order (one row per customer)."""
    return (
        frame.sort(CUSTOMER, RANK)
        .group_by(CUSTOMER, maintain_order=True)
        .agg(pl.col(ARTICLE).alias("articles"))
    )


def identical_lists(mine: pl.DataFrame, theirs: pl.DataFrame) -> tuple[int, int]:
    """(customers whose ordered Top-12 are identical, customers compared: theirs')."""
    joined = ordered_lists(theirs).join(
        ordered_lists(mine), on=CUSTOMER, how="left", suffix="_mine"
    )
    same = joined.filter(pl.col("articles") == pl.col("articles_mine")).height
    return same, joined.height


def share_outcome(same: int, total: int, minimum: float) -> Outcome:
    """The share of identical lists against its minimum."""
    share = same / total if total else 0.0
    return Outcome(
        share >= minimum, f"{same} of {total} identical ({share!r}); {total - same} differ"
    )


# ---------------------------------------------------------------- full-t4


def r5_row(
    base: RecallDiagnosisPaths, work_root: Path, m0_root: Path, acceptance: M2Acceptance
) -> dict[str, str]:
    """R5's list: m0's T4 pairs of R5 the tick's shards hold for T4's buyers."""
    folder = "search/{week}/" + str(acceptance.raw["r5_channel"])
    theirs = week_rows(base, m0_root, folder, "T4", [QUERY, ARTICLE]).select(CUSTOMER, ARTICLE)
    buyers = theirs.select(CUSTOMER).unique()
    mine = shard_rows(base, work_root, folder, [QUERY, ARTICLE]).join(
        buyers, on=CUSTOMER, how="semi"
    )
    kept = theirs.join(mine.select(CUSTOMER, ARTICLE), on=[CUSTOMER, ARTICLE], how="semi").height
    share = kept / max(theirs.height, 1)
    minimum = acceptance.number("r5_pairs_kept_min")
    outcome = Outcome(share >= minimum, f"{kept} of {theirs.height} pairs kept ({share!r})")
    return acceptance_row(
        "full-t4",
        "R5",
        (folder, f"{acceptance.record('t4_week')}"),
        f"at least {minimum:g}",
        outcome,
    )


def model_rows(
    part: str, roots: tuple[Path, Path], pairs: Sequence[tuple[str, str]], rule: str
) -> list[dict[str, str]]:
    """Model folders against a record's: their files' sha256 (exact, or reported)."""
    mine_root, theirs_root = roots
    rows = []
    for mine, theirs in pairs:
        mine_files = output_record(verified_folder(mine_root / mine))["files"]
        their_files = output_record(verified_folder(theirs_root / theirs))["files"]
        outcome = Outcome(mine_files == their_files, f"files {mine_files} against {their_files}")
        result: Outcome | str = outcome if rule == "exact" else outcome.measured
        rows.append(acceptance_row(part, "models", (mine, theirs), rule, result))
    return rows


def top12_rows(
    part: str, mine: dict[str, pl.DataFrame], theirs: dict[str, pl.DataFrame], minimum: float
) -> list[dict[str, str]]:
    """The 99% rule on each order's Top-12 (by customer)."""
    rows = []
    for order in mine:
        same, total = identical_lists(mine[order], theirs[order])
        rows.append(
            acceptance_row(
                part,
                "top12",
                (order, order),
                f"at least {minimum:g} identical",
                share_outcome(same, total, minimum),
            )
        )
    return rows


def full_t4_rows(
    settings: TickSettings,
    state: PipelineState,
    acceptance: M2Acceptance,
    base: RecallDiagnosisPaths,
) -> list[dict[str, str]]:
    """The part full-t4 (see the module docstring)."""
    tick = replay_attempt(settings, state, 0)
    m0 = state_root_of(state.root, acceptance.record("t4_week"))
    columns = [QUERY, ARTICLE, RANK]
    orders = acceptance.names("served_orders")
    theirs = {
        order: week_rows(base, m0, f"final_test/top12-{order}/{{week}}", "T4", columns)
        for order in orders
    }
    buyers = theirs[orders[0]].select(CUSTOMER).unique()
    mine = {
        order: shard_rows(base, tick.work_root, f"final_test/top12-{order}/{{week}}", columns).join(
            buyers, on=CUSTOMER, how="semi"
        )
        for order in orders
    }
    models = [(name, name) for name in acceptance.names("t4_models")]
    return [
        r5_row(base, tick.work_root, m0, acceptance),
        *model_rows("full-t4", (tick.work_root, m0), models, "exact"),
        *top12_rows("full-t4", mine, theirs, acceptance.number("top12_identical_min")),
    ]


# ---------------------------------------------------------------- full-close


def map_rows(
    state: PipelineState, acceptance: M2Acceptance, close: Attempt, base: RecallDiagnosisPaths
) -> list[dict[str, str]]:
    """MAP@12 of T4's orders by the advisor's corrected rule (tick.yaml, map_relative)."""
    m0 = state_root_of(state.root, acceptance.record("t4_week"))
    evaluation = state_root_of(state.root, acceptance.record("t4_evaluation"))
    mine_values = values_of(close.work_root / "results" / "tick_values.csv", "T4")
    their_values = values_of(evaluation / "results" / "final_eval_t.csv", "T4")
    tolerance, minimum = acceptance.number("map_relative"), acceptance.number("top12_identical_min")
    rows = []
    for order in acceptance.names("orders"):
        folder = f"final_test/top12-{order}/{{week}}"
        mine = week_rows(base, close.work_root, folder, "T4", [QUERY, ARTICLE, RANK])
        theirs = week_rows(base, m0, folder, "T4", [QUERY, ARTICLE, RANK])
        same, total = identical_lists(mine, theirs)
        key = ("order", order, "all")
        gap = relative_difference(
            float(mine_values[key]["total"]), float(their_values[key]["total"])
        )
        if same == total:
            outcome = Outcome(
                gap <= tolerance, f"every buyer's Top-12 identical; sum relative difference {gap!r}"
            )
            rule = f"sum within {tolerance:g} relative"
        else:
            listed = share_outcome(same, total, minimum)
            outcome = Outcome(listed.passed, f"{listed.measured}; sum relative difference {gap!r}")
            rule = f"the 99% rule (at least {minimum:g} identical); the sum's difference reported"
        rows.append(
            acceptance_row(
                "full-close", "map", (f"order:{order}", "final_eval_t.csv"), rule, outcome
            )
        )
    return rows


def equal_rows_share(mine: pl.DataFrame, theirs: pl.DataFrame) -> tuple[int, int]:
    """(rows of theirs found equal in mine, rows of theirs), by every column."""
    if mine.schema != theirs.schema:
        return 0, theirs.height
    found = theirs.join(mine, on=theirs.columns, how="semi", nulls_equal=True).height
    return found, theirs.height


def sample_and_model_rows(
    state: PipelineState, acceptance: M2Acceptance, close: Attempt
) -> list[dict[str, str]]:
    """T4's samples against v2-s5-m2's (reported), then K's models (exact iff the inputs equal)."""
    kaggle = state_root_of(state.root, acceptance.record("kaggle"))
    m0 = state_root_of(state.root, acceptance.record("t4_week"))
    rows, all_equal = [], True
    for folder in acceptance.names("samples"):
        mine, theirs = read_parts(close.work_root / folder, []), read_parts(kaggle / folder, [])
        found, total = equal_rows_share(mine, theirs)
        all_equal = all_equal and found == total and mine.height == total
        rows.append(
            acceptance_row(
                "full-close",
                "samples",
                (folder, acceptance.record("kaggle")),
                "share of equal rows reported",
                f"{found} of {total} rows equal ({found / max(total, 1)!r})",
            )
        )
    wide = acceptance.raw["t4_wide"]
    same_wide = compare_frames(
        read_parts(close.work_root / wide, []), read_parts(m0 / wide, []), (), 0.0
    ).passed
    rule = "exact" if all_equal and same_wide else "reported"
    note = acceptance_row(
        "full-close",
        "models",
        ("the rule of K's models", "T4's samples and wide"),
        "exact iff both equal",
        f"samples equal {all_equal}; wide table equal {same_wide}: rule {rule}",
    )
    pairs = [(name, name) for name in acceptance.names("k_models")]
    return [*rows, note, *model_rows("full-close", (close.work_root, kaggle), pairs, rule)]


# ---------------------------------------------------------------- full-k, releases


def full_k_rows(
    settings: TickSettings,
    state: PipelineState,
    acceptance: M2Acceptance,
    base: RecallDiagnosisPaths,
) -> list[dict[str, str]]:
    """Every customer's Top-12 of K against the shards of the two submitted files."""
    tick = replay_attempt(settings, state, 1)
    kaggle = state_root_of(state.root, acceptance.record("kaggle"))
    columns = [QUERY, ARTICLE, RANK]
    mine, theirs = {}, {}
    for order in acceptance.names("served_orders"):
        folder = f"final_test/top12-{order}/{{week}}"
        mine[order] = shard_rows(base, tick.work_root, folder, columns)
        # The state's own customers: every customer for the pipeline, the smoke's for the smoke.
        customers = mine[order].select(CUSTOMER).unique()
        theirs[order] = kaggle_rows(base, kaggle, folder, columns).join(
            customers, on=CUSTOMER, how="semi"
        )
    return top12_rows("full-k", mine, theirs, acceptance.number("top12_identical_min"))


def kaggle_rows(
    base: RecallDiagnosisPaths, kaggle: Path, folder: str, columns: list[str]
) -> pl.DataFrame:
    """Every shard K01 ... K18 of v2-s5-m2's folder, with customer_idx (their query lists)."""
    paths = replace(base, state_root=kaggle)
    shards = sorted(
        path.name
        for path in (kaggle / "recall").iterdir()
        if path.is_dir() and path.name.startswith("K") and path.name[1:].isdigit()
    )
    return pl.concat(
        [
            with_customers(
                read_parts(kaggle / folder.format(week=shard), columns),
                read_week_queries(paths, shard),
            )
            for shard in shards
        ]
    )


def release_rows(state: PipelineState, allow_rehearsal: bool) -> list[dict[str, str]]:
    """Each release's checks passed and it loads; the pointer names the latest."""
    checks = read_rows(state.results / "release_checks.csv", CHECK_COLUMNS)
    rows = []
    for release in state.releases():
        own = [row for row in checks if row["release"] == release]
        failed = [row["check"] for row in own if row["passed"] != "True"]
        rows.append(
            acceptance_row(
                "releases",
                "checks",
                (release, "release_checks.csv"),
                "every check passed",
                Outcome(not failed and bool(own), f"{len(own)} checks; failed {failed}"),
            )
        )
        try:
            loaded = load_release(state.root, release, allow_rehearsal)
            outcome = Outcome(
                True, f"{loaded.info.state}, {loaded.serving.record.n_customers} customers"
            )
        except ReleaseError as error:
            outcome = Outcome(False, str(error))
        rows.append(
            acceptance_row(
                "releases",
                "loads",
                (release, "hmrec.serving_release"),
                "loads with every check",
                outcome,
            )
        )
    latest = state.releases()[-1] if state.releases() else ""
    pointer = read_pointer(state.root)["release"]
    rows.append(
        acceptance_row(
            "releases",
            "pointer",
            (pointer, latest),
            "names the latest",
            Outcome(pointer == latest, f"{pointer} against {latest}"),
        )
    )
    return rows


def full_part_rows(
    part: str,
    settings: TickSettings,
    state: PipelineState,
    acceptance: M2Acceptance,
    base: RecallDiagnosisPaths,
) -> list[dict[str, str]]:
    """The rows of a plain part of m2 (see the module docstring).

    Raises:
        ValueError: For another part, or a state that is not full-customer.
    """
    if settings.state(state.root.name).mode != "full-customer":
        raise ValueError(f"m2's comparisons are for a full-customer state, not {state.root.name}")
    if part == "full-t4":
        return full_t4_rows(settings, state, acceptance, base)
    if part == "full-close":
        close = replay_attempt(settings, state, 1)
        return map_rows(state, acceptance, close, base) + sample_and_model_rows(
            state, acceptance, close
        )
    if part == "full-k":
        return full_k_rows(settings, state, acceptance, base)
    if part == "releases":
        return release_rows(state, not settings.serves(state.root.name))
    if part == PART_K2:
        return full_k2_rows(settings, state, acceptance, base)
    if part == PART_CHECK7:
        return full_check7_rows(settings, state, acceptance)
    raise ValueError(f"the plain parts of m2 are {FULL_PARTS}, not {part!r}")


# ---------------------------------------------------------------- check7's comparison


def check7_rows(
    check_root: Path, close_root: Path, acceptance: M2Acceptance
) -> list[dict[str, str]]:
    """The exact check of §7: the buyers-mode build against c3-samples' view, value for value."""
    check7 = acceptance.raw["check7"]
    tolerance = acceptance.number("float_sums_relative")
    file = str(check7["file"])
    rows = [
        acceptance_row(
            "check7",
            "queries",
            (file, file),
            "exact",
            compare_step_files(close_root / file, check_root / file),
        )
    ]
    for folder in check7["folders"]:
        outcome = compare_frames(
            read_parts(close_root / folder, []),
            read_parts(check_root / folder, []),
            FLOAT_SUMS,
            tolerance,
        )
        rows.append(
            acceptance_row(
                "check7",
                "§7",
                (folder, folder),
                f"exact; the float sums within {tolerance:g}",
                outcome,
            )
        )
    return rows


def full_check7_rows(
    settings: TickSettings, state: PipelineState, acceptance: M2Acceptance
) -> list[dict[str, str]]:
    """The part full-check7: check7's committed outputs by its corrected rule (no label read)."""
    rule = CheckRule(acceptance.raw["check7"], FLOAT_SUMS, acceptance.number("float_sums_relative"))
    roots = Roots(
        t4=replay_attempt(settings, state, 0).work_root,
        close=replay_attempt(settings, state, 1).work_root,
        check=state_root_of(state.root, settings.names(state.root.name).check_key()),
    )
    return corrected_check_rows(roots, rule, week_of(settings.replay_anchors[0], settings))


def week_of(anchor: date, settings: TickSettings) -> str:
    """The week of an anchor (configs/v2/tick.yaml, weeks)."""
    return settings.week_at(anchor).name


# ---------------------------------------------------------------- full-k2: the rule of 2026-12-19


def k_rule(acceptance: M2Acceptance) -> KRule:
    """acceptance_m2.full_k with the float-sum tolerance and R5's minimum."""
    return KRule(acceptance.raw["full_k"], FLOAT_SUMS, acceptance.number("float_sums_relative"),
                 acceptance.number("r5_pairs_kept_min"))  # fmt: skip


def k_runs(base: RecallDiagnosisPaths, work_root: Path, reference: tuple[Path, str]) -> Runs:
    """The compared customers: the reference shard's that the tick's shards hold.

    Raises:
        ValueError: If the two runs' query ids of a customer differ (another base).
    """
    their_root, their_shard = reference
    theirs = read_week_queries(replace(base, state_root=their_root), their_shard)
    paths = replace(base, state_root=work_root)
    shards = [row["shard"] for row in read_rows(shards_table_file(work_root), SHARD_COLUMNS)]
    holding, frames = [], []
    for shard in shards:
        mine = read_week_queries(paths, shard).join(
            theirs.select(CUSTOMER), on=CUSTOMER, how="semi"
        )
        if mine.height:
            holding.append(shard)
            frames.append(mine)
    if not frames:
        raise ValueError(f"no shard of the tick holds a customer of {their_shard}")
    mine = pl.concat(frames).select(QUERY, CUSTOMER)
    joined = mine.join(theirs.select(QUERY, CUSTOMER), on=CUSTOMER, suffix="_theirs")
    if not joined[QUERY].equals(joined[f"{QUERY}_theirs"]):
        raise ValueError("the two runs give a customer other query ids")
    ids = np.sort(mine[QUERY].to_numpy().astype(np.int64))
    return Runs((work_root, tuple(holding)), reference, ids)


def full_k2_rows(
    settings: TickSettings,
    state: PipelineState,
    acceptance: M2Acceptance,
    base: RecallDiagnosisPaths,
) -> list[dict[str, str]]:
    """The part full-k2: the rule of full-k of 2026-12-19 (hmrec.tick_v2.compare_k)."""
    rule = k_rule(acceptance)
    tick = replay_attempt(settings, state, 1)
    reference = rule.raw["reference"]
    kaggle = state_root_of(state.root, str(reference["state"]))
    runs = k_runs(base, tick.work_root, (kaggle, str(reference["shard"])))
    tally = tally_runs(runs, rule)
    lists = {}
    for order in acceptance.names("served_orders"):
        folder = f"final_test/top12-{order}/{{week}}"
        mine = shard_rows(base, tick.work_root, folder, [QUERY, ARTICLE, RANK])
        customers = mine.select(CUSTOMER).unique()
        theirs = kaggle_rows(base, kaggle, folder, [QUERY, ARTICLE, RANK]).join(
            customers, on=CUSTOMER, how="semi"
        )
        lists[order] = (mine, theirs)
    return judged_rows(tally, rule, int(runs.ids.size)) + reported_rows(tally, lists, rule,
                                                                         runs.ids)  # fmt: skip
