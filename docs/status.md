# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-03, at the end of phase 2 of v2-s1-m2.

## Milestone in progress

**v2-s1-m2: GPU profile and compute optimisation** (`docs/proposal.md` §5.2, §7.8), on branch `v2-s1-m2-gpu-compute`. It comes before stage 2. Cost cap 10 USD.

- **Phase 1** (code, tests and documents): done, and accepted by the user on 2026-12-03.
- **Phase 2** (in the cloud): done, except a GPU fit of R5. The results are in `docs/final_report.md` §3.3 and `docs/decisions.md`, 2026-12-03, "the results of phase 2".
  - **The GPU profile works**: torch sees the T4 (driver 580.178.04, sm_75 kernels). That took two rebuilds of the GPU image, recorded in `docs/decisions.md` (2026-12-03):
    - the first smoke test failed: no device, no cuRAND, five container runs;
    - the second build stopped at the library check: `libquadmath0`.
  - **The device per step** (`results/v2_s1_m2/device_rule.csv`):
    - scoring with top-k: CPU;
    - one R6 fine-tune: GPU (cost ratio 0.755);
    - end to end in one GPU job: CPU;
    - the R5 fit and the R6 vectors: not decided, so they stay on the CPU.
  - **The job layout of stage 2**: one CPU job per D week for generation and scoring, and a GPU job only for neural training. The GPU profile's container has 5 CPUs.
  - **Two R5 fits on `c4-highcpu-16`** gave the same recall at every cutoff of D1–D4.
  - **Cost**: 7 jobs, 0.6346 USD computed (`results/v2_s1_m2/jobs.csv`).
  - **Open**: implicit's GPU module does not load (`undefined symbol: _ZTIN3rmm9bad_allocE`, an rmm 26.10 library against an implicit built for the 26.02 line, as inferred). The options A–D are in the decision entry.
  - **Images**: tags `image-v2-s1-m2`, `-2` (the GPU image was not built) and `-3`. The benchmarks used `-3`.

## Done

- v2-s0-m0: the v1 documents are archived under `docs/v1/`, and the v1 decision log is closed; the four documents of v2 and the index `docs/README.md` exist.
- v2-s1-m0: the cloud environment and the runtime of v2 (`docs/final_report.md` §3.1). Merged into `main` on 2026-12-02.
- v2-s1-m1: the v1 baseline on V1–V4 and the recall diagnosis of D1–D4 on the v2 runtime (`docs/final_report.md` §3.2). The state after V4 is kept as `states/s1m1-v1-after-v4` for the final test. Merged into `main` on 2026-12-02.

## Waits for the user

- **The option for a GPU fit of R5** (`docs/decisions.md`, 2026-12-03, "the results of phase 2"):
  - A: pin `rmm-cu13==26.2.*` in the `gpu` extra. It resolves, adds `cuda-python` and `cuda-core`, and leaves the `cpu` export unchanged.
  - B: build implicit's extension in the image.
  - C: an ALS of v2's own in torch.
  - D: keep the fit on the CPU.
- **Whether the milestone closes** with the R5 fit on the CPU, or after the chosen option has run.
- **The six scratch states of v2-s1-m2** (10.53 GiB): keep them, or delete them with `v2-delete-scratch`. They hold the candidates of the benchmarks, and their small records are copied into `results/v2_s1_m2/`.
- **The review of the job layout of stage 2.**

## What exists in the cloud

- **The v2 bucket** (`v2-bucket-size` on 2026-12-03: `inputs/` 2,539,004,419 bytes, `states/` 38,052,995,152 bytes, `scratch/` 11,304,016,841 bytes):
  - `inputs/`: the copy of v2-s1-m0 and, since v2-s1-m1, `v1_r6_chain/835ef201ee4d/D1.pt`–`D3.pt` (3 × 35,172,845 bytes);
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: the finished benchmark records of v2-s1-m0;
  - `states/s1m1-v1-baseline/`: part A, 12,065,252,245 bytes; closed for T1 by the close-only tick, so it takes no later tick;
  - `states/s1m1-v1-after-v4/`: the copy of part A after V4, 11,643,283,976 bytes; the final test continues from it after `v2-verify-state`;
  - `states/s1m1-d-recall/`: parts B and C, 2,643,892,072 bytes;
  - `scratch/smoke/`: two empty objects left by the smoke test.
  - `scratch/`: the six states of v2-s1-m2 (`v2-state-size`): `s1m2-cpu` (195 objects, 7,924,622,962 bytes), `s1m2-gpu` (79, 2,316,496,375), `s1m2-e2e-cpu` (14, 531,473,035), `s1m2-e2e-gpu` (14, 531,414,464), `s1m2-gpu-smoke` (3, 7,620; the first smoke test's 35 rows) and `s1m2-gpu-smoke-2` (6, 2,385). Their sum is the size of `scratch/`.
- **The BigQuery dataset**: four external tables (`transactions`, `articles`, `customers`, `bench_v1_features`).
- **No job is running.**
- **At rest**: the bucket's storage, about 0.97 USD a month: 48.33 GiB (the sum of `v2-bucket-size` on 2026-12-03, 51,896,016,412 bytes) × 0.020 USD per GiB-month (the price in `infra/README.md`). v2-s1-m1 added 24.64 GiB of it, and v2-s1-m2 10.53 GiB (its scratch states). The tables, the account and the custom role cost nothing. The images of the tags `image-v2-s1-m2-*` are stored in the image repository (the GPU image is 3,516,482,424 bytes compressed, from the image workflow's notice).

## Open questions

- The machine type of each later stage: `c4-highcpu-16` is provisional (`docs/proposal.md` §6).
- The other points of `docs/proposal.md` §6:
  - the cheap features of the pre-ranker;
  - the candidate budget;
  - CPU or GPU for DCNv2;
  - a GPU fit of R5 (implicit's GPU module; options A–D);
  - whether the weekly pipeline and the service move to v2.
