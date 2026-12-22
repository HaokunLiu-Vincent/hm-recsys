"""Which process a test file belongs to: the torch side or the LightGBM side (tests/conftest.py).

A module of its own (standard library only), because two readers need the same rule: the pytest
hooks of tests/conftest.py and the runner of `make test-fast` (tests/run_parts.py).
"""

from pathlib import Path

LIGHTGBM_SIDE_PREFIXES = (
    "test_ranker_",
    "test_v_",
    "test_speed_test",
    "test_m7_",
    "test_final_",  # M8, the final evaluation: it trains LightGBM models too
    # The diagnostics after M8 train nothing, but they read the Ranker lock and the metric
    # tables through modules that import lightgbm (hmrec.ranker.locked, hmrec.hpo.v_records).
    "test_diag_",
    # The two LightGBM arms of the M9 comparison (hmrec.hpo.lgb_arms*): they train LightGBM
    # models with the locked configuration.
    "test_lgb_arm",
)
LIGHTGBM_OPTION = "--lightgbm-side"


def is_lightgbm_side(path: Path) -> bool:
    """True if a test file belongs to the LightGBM-side process."""
    return path.name.startswith(LIGHTGBM_SIDE_PREFIXES)
