"""The search of R12 on the GPU profile (v2-s2-m2; docs/proposal.md §5.5).

Base trainings of the sequential channel on the T4 (three architectures x two history
lengths from the reference repository's settings), every epoch's vectors of D1-D4, their
measurement on the CPU against the five v1 channels and v2's R6, the weekly update on
D2-D4, and the kept files of the selected chain, by rules committed in
configs/v2/r12_search.yaml before the first run. The job layout, the records and the
rules are those of the search of R6 (hmrec.r6_search), reused by import.
"""
