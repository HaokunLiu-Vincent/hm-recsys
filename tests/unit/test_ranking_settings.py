"""configs/v2/ranking.yaml and configs/v2/ranking_columns.yaml (v2-s4-m0; hmrec.ranking).

The committed files are read and checked: the weeks are F and V weeks, each target trains on
the four weeks before it, the chain's updates predict V1-V4; the columns are the two keys and
73 features (F0 64 in v1's order, F1 5, F2 2, F3 2), with the six article codes categorical.
"""

from dataclasses import replace

import polars as pl
import pytest
import yaml

from hmrec.data.folds import load_fold_manifest
from hmrec.paths import get_paths
from hmrec.ranking.columns import check_wide_frame, load_wide_columns
from hmrec.ranking.settings import load_ranking_settings

PROJECT = get_paths()
SNAPSHOT = {"fn", "active", "club_member_status", "fashion_news_frequency"}
DROPPED = {*SNAPSHOT, "icf_rank", "icf_score", "pop_is_fallback"}


def test_the_settings_hold_f_and_v_weeks_only() -> None:
    settings = load_ranking_settings(PROJECT.ranking_config_file)
    manifest = load_fold_manifest(PROJECT.fold_manifest_file)
    settings.check_weeks(manifest)
    assert settings.prerank.targets["V2"] == ("F2", "F3", "F4", "V1")
    assert settings.chain.predicts == ("V1", "V2", "V3", "V4")
    assert settings.blend.weights == (0.5, 0.5)
    assert settings.float_sums.columns == (
        "item_price_mean_4w", "item_discount_ratio", "ui_decay_ptype", "ui_decay_section",
    )  # fmt: skip
    assert settings.float_sums.relative_tolerance == 1e-6
    with pytest.raises(ValueError, match="outside F and V"):
        replace(settings, baseline_weeks=("T1",)).check_weeks(manifest)
    wrong = replace(settings.prerank, targets={"V1": ("F2", "F3", "F4", "V2")})
    with pytest.raises(ValueError, match="four weeks before"):
        replace(settings, prerank=wrong).check_weeks(manifest)


def test_the_columns_are_v1s_without_seven_then_f1_f2_f3() -> None:
    columns = load_wide_columns(PROJECT.ranking_columns_file)
    raw = yaml.safe_load(PROJECT.features_config_file.read_text(encoding="utf-8"))
    v1 = [feature["name"] for feature in raw["features"]]
    assert len(v1) == 71
    assert columns.of_groups(["f0"]) == tuple(name for name in v1 if name not in DROPPED)
    counts = {group: len(columns.of_groups([group])) for group in ("f0", "f1", "f2", "f3")}
    assert counts == {"f0": 64, "f1": 5, "f2": 2, "f3": 2}
    assert columns.names[:2] == ("query_id", "article_idx") and len(columns.names) == 75
    assert len(columns.categorical(["f0", "f1", "f2", "f3"])) == 6
    assert not SNAPSHOT & set(columns.names)
    assert "tt_score" not in columns.names and "wals_score" not in columns.names


def test_a_part_with_a_null_or_a_repeated_pair_is_refused() -> None:
    columns = load_wide_columns(PROJECT.ranking_columns_file)
    schema = columns.schema()
    row = {name: [0] for name in schema}
    frame = pl.DataFrame(row, schema=schema)
    check_wide_frame(frame, columns)
    with pytest.raises(ValueError, match="repeats"):
        check_wide_frame(pl.concat([frame, frame]), columns)
    nulls = frame.with_columns(pl.lit(None, dtype=pl.Float32).alias("tt_dot"))
    with pytest.raises(ValueError, match="null"):
        check_wide_frame(nulls, columns)
