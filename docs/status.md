# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-03, during phase 2 of v2-s1-m2, after the first GPU smoke test.

## Milestone in progress

**v2-s1-m2: GPU profile and compute optimisation** (`docs/proposal.md` §5.2, §7.8), on branch `v2-s1-m2-gpu-compute`. It comes before stage 2. Cost cap 10 USD.

- **Phase 1 (code, tests and documents; no cloud action): done and accepted by the user on 2026-12-03.** The decision entries are `docs/decisions.md`, 2026-12-02, "v2-s1-m2 starts" and "v2-s1-m2 phase 1", and 2026-12-03, "rmm-cu13 in the gpu extra".
  - Part A: torch in the extras `cpu` and `gpu` of one `uv.lock`; the GPU image (`TORCH_EXTRA=gpu`) in a job of its own of the image workflow; `HMREC_V2_DEVICE` and `DEVICE_COLUMNS` in `hmrec.v2_runtime`; the profile `n1-standard-8` + one T4 in `configs/v2/runtime.yaml`; the training prices in `configs/v2/cloud.yaml`; `v2-submit` with the accelerator, the GPU image and the job limits; `scripts/v2_gpu_smoke.py`.
  - implicit's GPU model needs the package `rmm-cu13`: the user approved it for the `gpu` extra (2026-12-03); it changed no locked version, so the GPU job fits R5 with it (`r5_fit_on_gpu: true`).
  - Part B: `hmrec.gpu_compute` and `scripts/v2_gpu_bench.py` (plans `cpu`, `gpu`, `e2e`, `equivalence`).
  - Part C: `hmrec.local_inputs`; the batch path of v2-s1-m1 and the benchmarks copy their inputs to the local disk and check them.
- **Phase 2 (in the cloud)**, started on 2026-12-03 with the user's go-ahead.
  - Done: the branch was pushed and its `ci` run passed; the tag `image-v2-s1-m2` built both images.
  - **The first GPU smoke test failed** (job 7607606516920614912, `results/v2_s1_m2/jobs.csv`, `results/v2_s1_m2/gpu_smoke_s1m2-gpu-smoke.csv`): torch saw no CUDA device, `nvidia-smi` was not on the PATH, implicit's CUDA extension could not load `libcurand.so.10`, and Vertex AI started the failed container five times. Its computed cost is 0.0 USD (its start and end time are the same). The decision entry is `docs/decisions.md`, 2026-12-03, "the first GPU smoke test failed".
  - The fixes, decided by the user on 2026-12-03: the driver's folders in the GPU job's spec and the wheels' library folders in the GPU image; `nvidia-curand` in the `gpu` extra; a build-time library check of the GPU image; a run-once guard for the v2 batch entry points (`hmrec.job_once`).
  - The tag `image-v2-s1-m2-2` built the pipeline image; the GPU image's build stopped at the new library check (torch's `libgfortran.so.5` needs `libquadmath.so.0`). The user approved `libquadmath0` for the GPU image (2026-12-03).
  - The R5 prefix test of v2-s1-m1 failed in two of three `ci` runs of commit `c4725c4`; its expected property was wrong and was corrected with the user's approval (`docs/decisions.md`, 2026-12-03, "the R5 prefix test corrected").
  - Next: the branch's `ci` run, the tag `image-v2-s1-m2-3` (both images again), the smoke test again in `scratch/s1m2-gpu-smoke-2`; then the benchmarks (side by side where the quotas allow), the equivalence job and the report.

## Done

- v2-s0-m0: the v1 documents are archived under `docs/v1/`, and the v1 decision log is closed; the four documents of v2 and the index `docs/README.md` exist.
- v2-s1-m0: the cloud environment and the runtime of v2 (`docs/final_report.md` §3.1). Merged into `main` on 2026-12-02.
- v2-s1-m1: the v1 baseline on V1–V4 and the recall diagnosis of D1–D4 on the v2 runtime (`docs/final_report.md` §3.2). The state after V4 is kept as `states/s1m1-v1-after-v4` for the final test. Merged into `main` on 2026-12-02.

## Waits for the user

- Nothing while phase 2 runs; the agent stops and reports for a failed ci run, a GPU image that cannot be built or does not work on the T4, a failed job, a memory line passed, or an estimated cost above 10 USD.

## What exists in the cloud

- **The v2 bucket** (`v2-bucket-size` on 2026-12-02: `inputs/` 2,539,004,419 bytes, `states/` 38,052,995,152 bytes, `scratch/` 0 bytes):
  - `inputs/`: the copy of v2-s1-m0 and, since v2-s1-m1, `v1_r6_chain/835ef201ee4d/D1.pt`–`D3.pt` (3 × 35,172,845 bytes);
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: the finished benchmark records of v2-s1-m0;
  - `states/s1m1-v1-baseline/`: part A, 12,065,252,245 bytes; closed for T1 by the close-only tick, so it takes no later tick;
  - `states/s1m1-v1-after-v4/`: the copy of part A after V4, 11,643,283,976 bytes; the final test continues from it after `v2-verify-state`;
  - `states/s1m1-d-recall/`: parts B and C, 2,643,892,072 bytes;
  - `scratch/smoke/`: two empty objects left by the smoke test.
  - `scratch/s1m2-gpu-smoke/`: the first GPU smoke test's table (35 rows, five container runs).
- **The BigQuery dataset**: four external tables (`transactions`, `articles`, `customers`, `bench_v1_features`).
- **No job is running.**
- **At rest**: the bucket's storage, about 0.76 USD a month: 37.80 GiB (the sum of `v2-bucket-size` on 2026-12-02) × 0.020 USD per GiB-month (the price in `infra/README.md`). v2-s1-m1 added 24.64 GiB of it. The tables, the account and the custom role cost nothing.

## Open questions

- The machine type of each later stage: `c4-highcpu-16` is provisional (`docs/proposal.md` §6).
- The four other points of `docs/proposal.md` §6:
  - the cheap features of the pre-ranker;
  - the candidate budget;
  - CPU or GPU for DCNv2;
  - whether the weekly pipeline and the service move to v2.
