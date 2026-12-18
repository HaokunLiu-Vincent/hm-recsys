"""The tick's names of stage 5's DCNv2 folders are stage 5's (torch side; v2-s6-m1).

hmrec.tick_v2.layout names the folders so that its plain modules load no torch; this checks them
against hmrec.final_test.dcn, which loads torch. The LightGBM folders are checked on the
LightGBM side (tests/unit/test_ranker_tick_v2_names.py).
"""

from hmrec.final_test.dcn import MODEL, SCORES
from hmrec.tick_v2.layout import DCN_MODEL_DIR, DCN_SCORES_DIR


def test_the_dcnv2_folders_are_stage_5s() -> None:
    assert (DCN_MODEL_DIR, DCN_SCORES_DIR) == (MODEL, SCORES)
