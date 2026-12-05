"""The settings of part A's second run (hmrec.union_search.ceiling_settings; v2-s2-m3).

The committed configs/v2/union_ceiling.yaml loads; the allocation's settings derived from it
and the first run's keep the first run's step, rule, slices and RRF order, read every channel
to the ceiling of 1,500 and R2 and R3 whole at their cap of 100; their bands fit one int64 key.
"""

from dataclasses import replace

import pytest

from hmrec.paths import get_paths
from hmrec.union_search.allocate import channel_bands
from hmrec.union_search.ceiling_settings import (
    MEASURE_STEP,
    allocation_settings,
    check_ceiling_settings,
    load_ceiling_settings,
    week_steps,
)
from hmrec.union_search.settings import load_union_settings

PATHS = get_paths()


def test_the_committed_settings() -> None:
    ceiling = load_ceiling_settings(PATHS.union_ceiling_config_file)
    union = load_union_settings(PATHS.union_search_config_file)
    assert ceiling.ceiling == 1500 and ceiling.k_grid[0] == 12 and ceiling.k_grid[-1] == 1500
    assert ceiling.state == "scratch/s2m3-ceiling" and ceiling.stage2_state == union.stage2_state
    assert ceiling.depth("r2_repurchase") == 100 and ceiling.depth("r6_twotower") == 1500
    assert week_steps(ceiling) == [*ceiling.channel_names, MEASURE_STEP]
    derived = allocation_settings(union, ceiling)
    assert derived.step == union.step == 50 and derived.min_relative == union.min_relative
    assert derived.inclusion_candidates == union.inclusion_candidates
    assert (derived.rrf_k, derived.rrf_top) == (60, 300) and derived.budgets == ceiling.budgets
    assert {item.channel: item.max_cutoff for item in derived.channels if item.whole} == {
        "r2_repurchase": 100, "r3_sibling": 100,
    }  # fmt: skip
    assert {item.max_cutoff for item in derived.channels if not item.whole} == {1500}
    assert int(channel_bands(derived).bits.sum()) <= 63
    assert ceiling.channel("r7_coldstart").vectors == "r6v2_vectors"
    assert ceiling.channel("r12_sequential").compare_max == 400
    # The user's gates: R5, R6 and R12 exempt from the four-decimal checks; R5 at 100 and 400.
    assert ceiling.check_exempt == ("r5_wals", "r6_twotower", "r12_sequential")
    assert (ceiling.refit_channel, ceiling.refit_depths) == ("r5_wals", (100, 400))
    assert ceiling.refit_max_relative == 0.02


def test_settings_that_contradict_each_other_are_refused() -> None:
    ceiling = load_ceiling_settings(PATHS.union_ceiling_config_file)
    for bad in (
        replace(ceiling, k_grid=(12, 20, 1400)),
        replace(ceiling, k_grid=(20, 12, 1500)),
        replace(ceiling, whole={"r2_repurchase": 150}),
        replace(ceiling, budgets=(500, 300)),
        replace(ceiling, alone=("r99",)),
        replace(ceiling, decided_budgets=(700,)),
        replace(ceiling, check_values={"r6_twotower": (999, 0.5)}),
        replace(ceiling, refit_depths=(100, 500)),
        replace(ceiling, check_exempt=("r99",)),
    ):
        with pytest.raises(ValueError):
            check_ceiling_settings(bad)
    union = load_union_settings(PATHS.union_search_config_file)
    with pytest.raises(ValueError):
        allocation_settings(replace(union, channels=union.channels[::-1]), ceiling)
