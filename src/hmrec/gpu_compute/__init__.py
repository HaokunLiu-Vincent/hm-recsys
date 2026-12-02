"""The GPU profile and compute optimisation of v2 (v2-s1-m2, docs/proposal.md §5.2, §7.8).

Modules:
    settings        configs/v2/gpu_compute.yaml (the device rule, the benchmark weeks)
    rule            the device rule of the user's decision 4: CPU or GPU for a step
    equivalence     recall of one channel's file at its ladder cutoffs; lists that differ
    plan            which steps a benchmark job runs, their output names, the runner
    records         the tables and the outputs of the benchmarks
    compare         the equivalence table (reads the D weeks' labels)
    inputs_bench    part C: reading the inputs through the mount against the local copy
                    (the copy itself is hmrec.local_inputs, a bottom-layer module)
    device          torch side: the device of a v2 process, CUDA facts, GPU memory
    scoring         torch side: top-k scoring of vectors with torch (CPU or CUDA)
    smoke           torch side: the smoke test of a GPU job
    bench           torch side: the benchmark steps of part B

Every module is v2 code: the weekly pipeline of the v1 configuration does not use it
(the user's decision 3 of 2026-12-02). The torch-side modules load no LightGBM.
"""
