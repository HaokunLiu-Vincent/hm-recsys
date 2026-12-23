"""The drills of stage 6 (v2-s6-m4; docs/mlops_v2.md §15): their copies, their checks, their lists.

A drill runs the tick, a release command or the service of m3's final images on a state of its own
and shows what happens when something is wrong. This package holds only what prepares a drill and
what judges it afterwards. It changes nothing of the tick and computes nothing of the system.

    settings     configs/v2/drills.yaml, typed
    copies       what a drill's copy takes from its source state, and the copy's check and record
    written      the objects a drill's tooling writes once, to keys its copy left out
    preview      guard's decision on a copy, before anything is paid for
    evidence     alert lines, incidents and runs, read from the cloud and written to tables
    judge        the acceptance rows of a drill, from the state's records and that evidence
    watch        the series of questions to the drill service while the pointer moves
    scan         the checkpoint scan of drill 9b (a cloud job from m4's own image)
    agreement    the share of customers whose lists differ between two states (a cloud job)
    lists        every state of the bucket with its size and use, and the proposed keep set

Every module is plain: none imports torch or lightgbm (tests/unit/test_drills_code_rules.py).
"""
