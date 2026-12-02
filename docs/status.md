# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-02, at the end of phase 2 of v2-s1-m1.

## Milestone in progress

**v2-s1-m1: v1 baseline and recall diagnosis on the v2 runtime** (`docs/proposal.md` §5.1), on branch `v2-s1-m1-baseline-diagnosis`. Both phases are done; the results are `docs/final_report.md` §3.2, and the decision entries are the five entries of v2-s1-m1 in `docs/decisions.md` (2026-12-02).

- **Phase 2 ran** with the image of commit `d66513a` (tag `image-v2-s1-m1`): 7 jobs, 5,454 s, 1.1855 USD computed, under the cap of 10 USD (`results/v2_s1_m1/jobs.csv`). No job failed, no sanity check was outside its threshold, and no step passed its memory line.
  - Part A: ticks V1–V4 and a close-only tick at 2020-08-26 in `states/s1m1-v1-baseline`; every week inside the sanity check against the stage-1 record. The state after V4 is copied to `states/s1m1-v1-after-v4` and recorded; the final test's v1 comparison starts from that copy.
  - Part B: the six v1 channels on D1–D4 at the maximum cutoffs in `states/s1m1-d-recall`; the prefix check against v1's D-week record has 45 comparisons, 27 exact, none outside 1.0%.
  - Part C: the five diagnosis tables of D1–D4, copied to `results/v2_s1_m1/s1m1-d-recall/`.
- **Changes made during phase 2**: the copy check compares files, not folder markers, and v2 jobs have a kind `batch` (commit `fa5d7a3`); the R5 prefix test has a branch per platform, because two R5 fits on Linux are not bit-identical (commit `fa693a7`, a stated limit in `docs/proposal.md` §8).
- **Not committed yet**: `results/v2_s1_m1/` and the documents of phase 2.

## Done

- v2-s0-m0: the v1 documents are archived under `docs/v1/`, and the v1 decision log is closed; the four documents of v2 and the index `docs/README.md` exist.
- v2-s1-m0: the cloud environment and the runtime of v2 (`docs/final_report.md` §3.1). The machine type of v2 jobs is `c4-highcpu-16`, provisionally. The default thread count is the floor of the container's CPU quota. Merged into `main` on 2026-12-02.

## Waits for the user

1. The review of the results of v2-s1-m1 (`docs/final_report.md` §3.2).
2. The commit of the records and the documents of phase 2 (the agent commits only when asked), then the merge of the branch into `main` (the user's).

## What exists in the cloud

- **The v2 bucket** (`v2-bucket-size` on 2026-12-02: `inputs/` 2,539,004,419 bytes, `states/` 38,052,995,152 bytes, `scratch/` 0 bytes):
  - `inputs/`: the copy of v2-s1-m0 and, since v2-s1-m1, `v1_r6_chain/835ef201ee4d/D1.pt`–`D3.pt` (3 × 35,172,845 bytes);
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: the finished benchmark records of v2-s1-m0;
  - `states/s1m1-v1-baseline/`: part A, 12,065,252,245 bytes; closed for T1 by the close-only tick, so it takes no later tick;
  - `states/s1m1-v1-after-v4/`: the copy of part A after V4, 11,643,283,976 bytes; the final test continues from it after `v2-verify-state`;
  - `states/s1m1-d-recall/`: parts B and C, 2,643,892,072 bytes;
  - `scratch/smoke/`: two empty objects left by the smoke test.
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
