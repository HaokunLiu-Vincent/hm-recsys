"""configs/v2/preranking.yaml and configs/v2/preranking_columns.yaml as read (v2-s3-m0)."""

from pathlib import Path

import polars as pl
import pytest
import yaml

from hmrec.data.folds import load_fold_manifest
from hmrec.preranking.columns import (
    KEY_COLUMNS,
    check_table_frame,
    load_table_columns,
)
from hmrec.preranking.settings import load_prerank_settings
from hmrec.preranking.steps import D_STEPS, F_STEPS, week_steps

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "v2" / "preranking.yaml"
COLUMNS = REPO / "configs" / "v2" / "preranking_columns.yaml"
SNAPSHOT_FIELDS = ("fn", "active", "club_member_status", "fashion_news_frequency")


def test_the_committed_settings() -> None:
    settings = load_prerank_settings(CONFIG)
    settings.check_weeks(load_fold_manifest(REPO / "configs" / "fold_manifest.yaml"))
    assert settings.weeks == ("D1", "D2", "D3", "D4", "F1", "F2", "F3", "F4")
    assert settings.sampling.negatives_per_positive == 160 and settings.sampling.nested == (40, 80)
    assert settings.measures.cut == 300 and settings.measures.gate_ratio == 0.8
    assert settings.timing.lightgbm.num_leaves == 63 and settings.timing.lightgbm.num_trees == 300
    assert settings.timing.cold_mlp.hidden_dims == (128, 64)
    assert week_steps(settings, "D2") == D_STEPS and week_steps(settings, "F3") == F_STEPS
    with pytest.raises(ValueError, match="not V1"):
        settings.is_d_week("V1")


def test_a_v_week_in_the_settings_is_refused(tmp_path: Path) -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["f_weeks"] = ["F1", "F2", "F3", "V1"]
    path = tmp_path / "preranking.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="wrong phase"):
        load_prerank_settings(path).check_weeks(
            load_fold_manifest(REPO / "configs" / "fold_manifest.yaml")
        )


def test_the_nested_counts_must_increase_below_the_maximum(tmp_path: Path) -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["sampling"]["nested"] = [80, 40]
    path = tmp_path / "preranking.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="nested"):
        load_prerank_settings(path)


def test_the_committed_columns() -> None:
    columns = load_table_columns(COLUMNS)
    assert columns.names[:3] == KEY_COLUMNS
    assert not set(SNAPSHOT_FIELDS) & set(columns.names)
    groups = {spec.group for spec in columns.specs}
    assert groups == {"key", "base", "g1", "g2", "g3", "g4"}
    assert columns.of_groups(["g1"]) == ("tt_dot", "wals_dot")
    assert len(columns.of_groups(["base"])) == 30


def test_a_frame_with_another_column_or_a_repeated_pair_is_refused() -> None:
    columns = load_table_columns(COLUMNS)
    frame = pl.DataFrame({name: [1, 2] for name in columns.names}).cast(columns.schema())
    check_table_frame(frame, columns)
    with pytest.raises(ValueError, match="columns differ"):
        check_table_frame(frame.drop("seq_dot"), columns)
    with pytest.raises(ValueError, match="repeats"):
        check_table_frame(pl.concat([frame.head(1), frame.head(1)]), columns)
