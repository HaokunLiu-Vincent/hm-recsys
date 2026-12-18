"""c1-ingest's file and input check: the anchor by construction (v2-s6-m1; docs/mlops_v2.md §4.5).

A made-up transactions table: day zero 2020-01-01, the anchor 2020-03-01 (day 60), one line a
day for every customer 1-3 on days 0-59, and two more lines a day in the week before the anchor.
The POISON rows lie on the anchor and after it. The tick's file must hold every line before the
anchor, in the input order, and nothing of the poison; the input check counts the same with or
without it.
"""

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from hmrec.config import load_preprocess_config
from hmrec.data.metadata import build_processed_metadata, write_processed_metadata
from hmrec.paths import get_paths
from hmrec.tick_v2.inputs import (
    INPUTS_RECORD,
    TRANSACTIONS_KEY,
    all_before,
    input_check,
    tick_inputs_dir,
    write_tick_transactions,
)

DAY_ZERO = date(2020, 1, 1)
ANCHOR = date(2020, 3, 1)  # day 60
BAND = (0.5, 2.0)


def table(poison: bool) -> pl.LazyFrame:
    """The made-up lines (customer_idx int32, article_idx int32, t_dat_day int16)."""
    days, customers = [], []
    for day in range(60):
        for customer in (1, 2, 3):
            days.append(day)
            customers.append(customer)
        if day >= 53:  # the week before the anchor holds more lines
            days += [day, day]
            customers += [4, 5]
    if poison:
        days += [60, 60, 61, 70]
        customers += [9, 9, 9, 9]
    return pl.DataFrame({
        "customer_idx": pl.Series(customers, dtype=pl.Int32),
        "article_idx": pl.Series(list(range(len(days))), dtype=pl.Int32),
        "t_dat_day": pl.Series(days, dtype=pl.Int16),
    }).lazy()  # fmt: skip


def test_the_ticks_file_holds_every_line_before_the_anchor_and_no_poison() -> None:
    clean = all_before(table(False), ANCHOR, DAY_ZERO)
    poisoned = all_before(table(True), ANCHOR, DAY_ZERO)
    assert clean.equals(poisoned)
    assert clean.height == 60 * 3 + 7 * 2
    assert clean["t_dat_day"].to_numpy().max() == 59
    assert clean["article_idx"].to_list() == sorted(clean["article_idx"].to_list())


def test_the_input_check_is_the_same_with_the_poison() -> None:
    clean = input_check(table(False), ANCHOR, DAY_ZERO, BAND)
    poisoned = input_check(table(True), ANCHOR, DAY_ZERO, BAND)
    assert clean == poisoned
    # The new week (days 53-59): 7 x 5 lines; each of the 4 weeks before: 7 x 3.
    assert (clean.rows, clean.previous_mean) == (35, 21.0)
    assert clean.passed and clean.first_day_rows == 5 and clean.last_day_rows == 5


def test_a_week_outside_the_band_fails_the_check() -> None:
    check = input_check(table(False), ANCHOR, DAY_ZERO, (0.5, 1.5))
    assert not check.passed and "outside" in check.detail


def test_the_file_is_written_once_with_its_record_last(tmp_path: Path) -> None:
    metadata = tmp_path / "metadata.json"  # written by M0's writer, as data/processed/ holds it
    preprocess = load_preprocess_config(get_paths().preprocess_config_file)
    write_processed_metadata(metadata, build_processed_metadata(preprocess, {"transactions": 1}))
    work = tmp_path / "states" / "s6m1-rehearsal-20200301-a1"
    rows = all_before(table(True), ANCHOR, DAY_ZERO)
    record = write_tick_transactions(rows, metadata, work, {"anchor": ANCHOR.isoformat()})
    assert record["transactions"]["rows"] == rows.height
    written = pl.read_parquet(tick_inputs_dir(work) / TRANSACTIONS_KEY)
    assert written.equals(rows)
    assert (tick_inputs_dir(work) / INPUTS_RECORD).exists()
    with pytest.raises(FileExistsError, match="written once"):
        write_tick_transactions(rows, metadata, work, {})
