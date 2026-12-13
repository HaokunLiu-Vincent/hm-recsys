"""configs/v2/kaggle.yaml as m2 reads it (hmrec.kaggle.settings; v2-s5-m2).

The committed config: its locks' and frozen configs' sha256 hold; the 18 shards of 76,222 cover
the 1,371,980 customers once (the last holds 76,206); the rehearsal's shards hold K01's and K02's
customers; the shards' parts are written out in the order the user approved; the verdict reads
the user's thresholds and the advisor's predictions.
"""

from pathlib import Path

import pytest
import yaml

from hmrec.kaggle.settings import load_kaggle_settings, parse_settings
from hmrec.paths import get_paths

ROOT = get_paths().project_root


def test_the_shards_cover_every_customer_once() -> None:
    settings = load_kaggle_settings(ROOT / "configs" / "v2" / "kaggle.yaml", ROOT)
    names = settings.shard_names()
    assert names[0] == "K01" and names[-1] == "K18" and len(names) == 18
    assert settings.shard_range("K01") == (0, 76_222)
    assert settings.shard_range("K18") == (17 * 76_222, 1_371_980)
    assert 1_371_980 - 17 * 76_222 == 76_206
    covered = sum(end - first for first, end in map(settings.shard_range, names))
    assert covered == settings.customers == 1_371_980
    assert settings.shard_range("R01") == settings.shard_range("K01")
    assert settings.shard_range("R02") == settings.shard_range("K02")
    with pytest.raises(ValueError, match="is not a shard"):
        settings.shard_range("K19")


def test_the_parts_are_written_out_in_the_approved_order() -> None:
    settings = load_kaggle_settings(ROOT / "configs" / "v2" / "kaggle.yaml", ROOT)
    parts = settings.parts
    assert parts["k-base"].after == ("r-compare",)
    assert parts["shard-K01"].after == ("k-base", "chain-r6", "chain-r12", "prerank-K", "lgb-K")
    assert parts["shard-K02"].after == ("shard-K01", "dcn-K01")
    assert parts["dcn-K07"].after == ("shard-K07", "dcn-K")
    assert parts["dcn-K07"].machine == "gpu" and parts["shard-K07"].machine == "cpu"
    assert parts["submission"].after == tuple(f"dcn-K{index:02d}" for index in range(1, 19))
    assert len(parts) == 13 + 36 + 1


def test_the_verdict_is_the_users_rule() -> None:
    settings = load_kaggle_settings(ROOT / "configs" / "v2" / "kaggle.yaml", ROOT)
    verdict = settings.verdict
    assert (verdict.above, verdict.below) == (0.01, -0.01)
    assert verdict.v1_private == 0.036 and verdict.v1_public == 0.03548
    assert verdict.predictions == {"blend_over_v1": (0.03, 0.07),
                                   "blend_over_lightgbm": (0.0, 0.015)}  # fmt: skip
    assert verdict.pairs["blend_over_v1"] == ("blend", "v1_recorded")


def test_a_changed_lock_is_refused(tmp_path: Path) -> None:
    raw = yaml.safe_load((ROOT / "configs" / "v2" / "kaggle.yaml").read_text(encoding="utf-8"))
    raw["locks"][0]["sha256"] = "0" * 64
    (tmp_path / "kaggle.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        load_kaggle_settings(tmp_path / "kaggle.yaml", ROOT)
    assert parse_settings(raw).shard_count == 18
