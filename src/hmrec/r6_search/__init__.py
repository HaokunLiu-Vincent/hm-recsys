"""The search of R6 on the GPU profile (v2-s2-m1; docs/proposal.md §5.4).

Base trainings of the two-tower model on the T4 (one change at a time from v1's locked
settings, the age bucket as the only customer field), every epoch's vectors of D1-D4, their
measurement on the CPU, the weekly update on D2-D4, and v2's R6 against v1's, by rules
committed in configs/v2/r6_search.yaml before the first run.
"""
