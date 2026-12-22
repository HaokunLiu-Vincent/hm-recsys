"""The full-customer parts of the tick's settings (v2-s6-m2; docs/mlops_v2.md §5, §8.2).

Against configs/v2/tick.yaml as committed: the pipeline state names the list "all" (every customer
of the customer map, 1,371,980) cut into shards of 76,222, and the smoke the list "smoke" (T4's
68,984 buyers) cut into shards of 13,797. By hand:

    all     17 x 76,222 = 1,295,774, so 18 shards, the last holding 1,371,980 - 1,295,774 = 76,206
    smoke   4 x 13,797 = 55,188, so 5 shards, the last holding 68,984 - 55,188 = 13,796

A list whose cut does not give its count, a full-customer state without a list, a buyers-mode
state whose releases would be served, and a shard phase the view does not know are refused.
"""

from datetime import date
from typing import Any

import pytest

from hmrec.paths import get_paths
from hmrec.tick_v2.layout import SHARD_PHASE
from hmrec.tick_v2.settings import (
    BUYERS,
    FULL_CUSTOMER,
    REHEARSAL_RELEASES,
    SERVED,
    CustomerList,
    load_tick_settings,
    parse_tick_settings,
)

SETTINGS = load_tick_settings(get_paths().tick_config_file)
PIPELINE, SMOKE, REHEARSAL = "s6m2-pipeline", "s6m2-smoke", "s6m1-rehearsal"
T4, K = date(2020, 9, 16), date(2020, 9, 23)


def with_full(key: str, value: Any) -> dict[str, Any]:
    """The committed config with one entry of modes.full-customer replaced."""
    raw = dict(SETTINGS.raw)
    raw["modes"] = {**raw["modes"], FULL_CUSTOMER: {**raw["modes"][FULL_CUSTOMER], key: value}}
    return raw


def with_list(name: str, entry: dict[str, Any]) -> dict[str, Any]:
    """The committed config with one customer list replaced."""
    lists = SETTINGS.raw["modes"][FULL_CUSTOMER]["customer_lists"]
    return with_full("customer_lists", {**lists, name: entry})


def with_state(key: str, entry: dict[str, Any]) -> dict[str, Any]:
    """The committed config with one more pipeline state."""
    return {**SETTINGS.raw, "states": {**SETTINGS.raw["states"], key: entry}}


def test_the_states_of_m2() -> None:
    pipeline, smoke = SETTINGS.state(PIPELINE), SETTINGS.state(SMOKE)
    assert (pipeline.mode, pipeline.customers, pipeline.releases) == (FULL_CUSTOMER, "all", SERVED)
    assert (smoke.mode, smoke.customers, smoke.releases) == (
        FULL_CUSTOMER, "smoke", REHEARSAL_RELEASES)  # fmt: skip
    assert (pipeline.milestone, smoke.milestone) == ("v2-s6-m2", "v2-s6-m2")
    rehearsal = SETTINGS.state(REHEARSAL)
    assert (rehearsal.mode, rehearsal.customers) == (BUYERS, "")
    assert rehearsal.releases == REHEARSAL_RELEASES
    assert SETTINGS.serves(PIPELINE) and not SETTINGS.serves(SMOKE)
    assert not SETTINGS.serves(REHEARSAL)
    for name in (PIPELINE, SMOKE):
        assert SETTINGS.anchors_of(name) == (T4, K)
        assert not SETTINGS.is_close_only(name, K)
    with pytest.raises(ValueError, match="names no pipeline state"):
        SETTINGS.state("s5m2-kaggle")


def test_the_states_of_m3_are_m2s_smoke_again_and_its_copy() -> None:
    # The same mode, list and kind of releases as m2's smoke, on names and a milestone of their own.
    smoke = SETTINGS.state(SMOKE)
    for name in ("s6m3-smoke", "s6m3-smoke2"):
        state = SETTINGS.state(name)
        assert (state.mode, state.customers, state.releases) == (
            smoke.mode, smoke.customers, smoke.releases)  # fmt: skip
        assert state.milestone == "v2-s6-m3"
        assert SETTINGS.anchors_of(name) == (T4, K)
        assert SETTINGS.shards_of(name, "K") == SETTINGS.shards_of(SMOKE, "K")
        # The longest name next to the state is a v2 state name (at most 41 characters).
        assert SETTINGS.names(name).work_key(K, 1) == f"states/{name}-20200923-a1"
    repeat = SETTINGS.raw["repeat_k"]
    assert (repeat["first"], repeat["copy"]) == ("s6m3-smoke", "s6m3-smoke2")


def test_every_customer_in_18_shards_and_the_smoke_in_5() -> None:
    every = SETTINGS.customer_list(PIPELINE)
    assert (every.map_file, every.frozen, every.customers) == (
        "data/processed/customer_id_map.parquet", None, 1371980)  # fmt: skip
    bounds = every.shard_bounds()
    assert len(bounds) == 18
    assert bounds[0] == (0, 76222) and bounds[16] == (16 * 76222, 17 * 76222)
    assert bounds[-1] == (1295774, 1371980) and bounds[-1][1] - bounds[-1][0] == 76206
    smoke = SETTINGS.customer_list(SMOKE)
    assert smoke.frozen == ("states/s5m0-test", "recall/T4/queries.parquet")
    assert smoke.map_file == ""
    assert [end - start for start, end in smoke.shard_bounds()] == [13797] * 4 + [13796]
    # The cut is consecutive: each shard starts where the one before it ends.
    for cut in (bounds, smoke.shard_bounds()):
        assert all(cut[i][1] == cut[i + 1][0] for i in range(len(cut) - 1))


def test_the_shards_of_a_tick() -> None:
    assert SETTINGS.shards_of(PIPELINE, "T4") == tuple(f"S{number:02d}" for number in range(1, 19))
    assert SETTINGS.shards_of(SMOKE, "K") == ("S01", "S02", "S03", "S04", "S05")
    assert SETTINGS.shards_of(REHEARSAL, "T4") == ("T4",)  # buyers mode: the week is one shard
    with pytest.raises(ValueError, match="buyers-mode state"):
        SETTINGS.customer_list(REHEARSAL)
    full = SETTINGS.full
    assert (full.shard_name, full.shard_phase) == ("S{shard:02d}", SHARD_PHASE)
    assert dict(full.query_id_base) == {"T4": 170000000, "K": 160000000}


def test_a_list_whose_cut_does_not_give_its_count_is_refused() -> None:
    # 100 customers in shards of 30: 30, 30, 30, 10 is 4 shards, not 3.
    with pytest.raises(ValueError, match="give 4 shards, not the config's 3"):
        CustomerList("x", "", None, 100, 3, 30).shard_bounds()
    assert CustomerList("x", "", None, 90, 3, 30).shard_bounds() == [(0, 30), (30, 60), (60, 90)]
    smoke = SETTINGS.raw["modes"][FULL_CUSTOMER]["customer_lists"]["smoke"]
    with pytest.raises(ValueError, match="give 5 shards, not the config's 4"):
        parse_tick_settings(with_list("smoke", {**smoke, "shards": {"count": 4, "size": 13797}}))


def test_a_malformed_list_or_state_is_refused() -> None:
    every = SETTINGS.raw["modes"][FULL_CUSTOMER]["customer_lists"]["all"]
    both = {**every, "frozen": {"state": "states/s5m0-test", "file": "recall/T4/queries.parquet"}}
    with pytest.raises(ValueError, match="not both"):
        parse_tick_settings(with_list("all", both))
    with pytest.raises(ValueError, match="knows 'S'"):
        parse_tick_settings(with_full("shard_phase", "K"))
    no_list = {"name": "s6m2-other", "mode": FULL_CUSTOMER, "milestone": "v2-s6-m2"}
    with pytest.raises(ValueError, match="names one customer list"):
        parse_tick_settings(with_state("other", no_list))
    unknown_list = {**no_list, "customers": "nobody"}
    with pytest.raises(ValueError, match="names one customer list"):
        parse_tick_settings(with_state("other", unknown_list))
    served_buyers = {"name": "s6m2-other", "mode": BUYERS, "milestone": "v2-s6-m2",
                     "releases": SERVED}  # fmt: skip
    with pytest.raises(ValueError, match="never served"):
        parse_tick_settings(with_state("other", served_buyers))
    with pytest.raises(ValueError, match="releases 'live'"):
        parse_tick_settings(
            with_state("other", {**no_list, "customers": "all", "releases": "live"})
        )
