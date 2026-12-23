"""The drills of stage 6 (v2-s6-m4, v2-s6-m5; docs/mlops_v2.md §15), and the rows of m5's smoke.

A drill runs the tick, a release command or the service of its milestone's images on a state of its
own and shows what happens when something is wrong. This package holds only what prepares a drill
and what judges it afterwards. It changes nothing of the tick and computes nothing of the system.

    settings     the milestones' configs (configs/v2/drills.yaml, drills_m5.yaml), typed
    copies       what a drill's copy takes from its source state, and the copy's check and record
    written      the objects a drill's tooling writes once, to keys its copy left out
    preview      guard's decision on a copy, before anything is paid for
    spec         what a run's compiled spec changes against its control's
    evidence     alert lines, incidents and runs, read from the cloud and written to tables
    case, judge  the acceptance rows of a drill, from the state's records and that evidence
                 (judge_publish, judge_ticks, judge_moves, judge_check, judge_smoke)
    folders      m5's smoke folder by folder against m3's, by the sha256 in the records
    watch        the series of questions to the drill service while the pointer moves
    reached      what the platform's and the service's own logs hold in the time of that series
    scan, cloud  the checkpoint scan of drill 9b and its agreement (jobs of m4's own image)

Every module is plain: none imports torch or lightgbm (tests/unit/test_drills_code_rules.py).
"""
