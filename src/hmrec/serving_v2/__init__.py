"""The recommendation service of v2 (docs/mlops_v2.md §11; v2-s6-m2): it looks up Top-12 lists.

    hmrec.serving_v2.store    the release in memory; follows pointer/current.json
    hmrec.serving_v2.app      the HTTP API (FastAPI) and one log line per request

The service computes nothing of the system: v2's pipeline publishes a release with its serving
form (hmrec.serving_set), and the service loads the release the pointer names with the one loader
of a release, hmrec.serving_release, from a READ-ONLY mount of the pipeline's state.

Its image (Dockerfile.serving-v2) holds only this package, hmrec.serving_release,
hmrec.serving_set and hmrec.structured_logs, with numpy, FastAPI and uvicorn. So this package
imports nothing else of the project: no torch, no LightGBM, no polars, no config file.
tests/unit/test_serving_v2_code_rules.py checks this. v1's service (hmrec.serving) is a package
of its own and is not changed.
"""
