"""Stage 6, v2-s6-m1: the weekly tick of v2 as a pipeline of Vertex AI custom jobs.

docs/mlops_v2.md is the design; configs/v2/tick.yaml and configs/v2/tick_monitoring.yaml are its
rules. Nothing of the system changes: every value of the system comes from the functions of
stages 2-5, called by import; this package moves files, checks them, records them and decides
what to publish.
"""
