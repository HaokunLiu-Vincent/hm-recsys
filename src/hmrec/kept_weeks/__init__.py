"""What v2-s6-m3 measures on the weeks the project has kept (docs/mlops_v2.md §12.4, §12.5).

Two measurements, each on a state of its own; the frozen states are read, never written, and
nothing of the system is changed by them:

    history   the values the score sources' new signals would have had on the kept weeks D2-T3
              (configs/v2/score_sources.yaml, history), and the limits computed from them by the
              formula fixed before any of them was read (scripts/v2_score_history.py, a v2 job;
              scripts/v2_score_limits.py, on the laptop)
    repeats   R12's weekly update on V3 made again, and V4 predicted with each new checkpoint while
              everything else is held at the record's files (configs/v2/r12_repeats.yaml;
              scripts/v2_r12_repeats.py)

Labels: only `answers` reads label sets, of F1-V4 (the strengths' history) and of V4 (the repeats),
through hmrec.ranking.answers, which refuses every D and T week and records each read first. No
label of a T week is read here (the user's decision 6 of 2026-12-22).

The package has three sides, like hmrec.tick_v2 (tests/unit/test_kept_weeks_code_rules.py).
"""
