# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-03, at the close of v2-s1-m2.

## Milestone in progress

None. The next milestone is the first of stage 2 (`docs/proposal.md` §5); it starts with the user's prompt.

## Done

- v2-s0-m0: the v1 documents are archived under `docs/v1/`, and the v1 decision log is closed; the four documents of v2 and the index `docs/README.md` exist.
- v2-s1-m0: the cloud environment and the runtime of v2 (`docs/final_report.md` §3.1). Merged into `main` on 2026-12-02.
- v2-s1-m1: the v1 baseline on V1–V4 and the recall diagnosis of D1–D4 on the v2 runtime (`docs/final_report.md` §3.2). The state after V4 is kept as `states/s1m1-v1-after-v4` for the final test. Merged into `main` on 2026-12-02.
- v2-s1-m2: the GPU profile and compute optimisation (`docs/final_report.md` §3.3; `docs/decisions.md`, 2026-12-02 and 2026-12-03). Merged into `main` on 2026-12-03 by fast-forward.
  - **The GPU profile**: `n1-standard-8` with one T4, with its own image built from the same lock. torch sees the T4 there. The container has 5 CPUs.
  - **The device per step**: scoring with top-k on the CPU; one R6 fine-tune on the GPU; the R5 fit on the CPU, because implicit 0.7.3's GPU model has no kernel for the T4.
  - **Vector scoring in v2 uses the torch path on the CPU**; the numpy path stays for the v1 configuration.
  - **The job layout of stage 2**: one CPU job per D week for generation and scoring, and a GPU job only for neural training.
  - **Cost**: 8 jobs, 0.6346 USD computed. The scratch states were deleted after their records were copied into `results/v2_s1_m2/`.

## Waits for the user

- The prompt of the next milestone (stage 2), and with it the review of the job layout of stage 2 (`docs/final_report.md` §3.3).

## What exists in the cloud

- **The v2 bucket** (`v2-bucket-size` on 2026-12-03, after the deletion of the scratch states of v2-s1-m2: `inputs/` 2,539,004,419 bytes, `states/` 38,052,995,152 bytes, `scratch/` 0 bytes):
  - `inputs/`: the copy of v2-s1-m0 and, since v2-s1-m1, `v1_r6_chain/835ef201ee4d/D1.pt`–`D3.pt` (3 × 35,172,845 bytes);
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: the finished benchmark records of v2-s1-m0;
  - `states/s1m1-v1-baseline/`: part A, 12,065,252,245 bytes; closed for T1 by the close-only tick, so it takes no later tick;
  - `states/s1m1-v1-after-v4/`: the copy of part A after V4, 11,643,283,976 bytes; the final test continues from it after `v2-verify-state`;
  - `states/s1m1-d-recall/`: parts B and C, 2,643,892,072 bytes;
  - `scratch/smoke/`: two empty objects left by the smoke test of v2-s1-m0.
- **The images**: the pipeline and GPU images of the tags `image-v2-s1-m2`, `-3` and `-4`, and the pipeline image of `-2`, in the image repository. The GPU image of `-4` is 3,523,057,771 bytes compressed (the image workflow's notice). The repository's size is not measured.
- **The BigQuery dataset**: four external tables (`transactions`, `articles`, `customers`, `bench_v1_features`).
- **No job is running.**
- **At rest**: the bucket's storage, about 0.76 USD a month: 37.80 GiB (the sum of `v2-bucket-size` on 2026-12-03, 40,591,999,571 bytes) × 0.020 USD per GiB-month (the price in `infra/README.md`). The images are stored too (Artifact Registry: about 0.10 USD per GB-month above the first 0.5 GB, `infra/README.md`); their size is not measured. The tables, the account and the custom role cost nothing.

## Open questions

- The machine type of each later stage: `c4-highcpu-16` is provisional (`docs/proposal.md` §6).
- The other points of `docs/proposal.md` §6:
  - the cheap features of the pre-ranker;
  - the candidate budget;
  - CPU or GPU for DCNv2;
  - whether the weekly pipeline and the service move to v2.
