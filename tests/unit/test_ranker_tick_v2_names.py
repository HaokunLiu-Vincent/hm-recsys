"""The tick's names of stage 5's LightGBM folders are stage 5's (LightGBM side; v2-s6-m1).

hmrec.tick_v2.layout names the folders so that its plain modules load no lightgbm; this checks
them against hmrec.final_test.lgb, which loads lightgbm. It imports no torch.
"""

from hmrec.final_test.lgb import MODEL, SCORES
from hmrec.tick_v2.layout import LGB_MODEL_DIR, LGB_SCORES_DIR


def test_the_lightgbm_folders_are_stage_5s() -> None:
    assert (LGB_MODEL_DIR, LGB_SCORES_DIR) == (MODEL, SCORES)
