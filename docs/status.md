# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-02, after the user's review of phase 1 of v2-s1-m1.

## Milestone in progress

**v2-s1-m1: v1 baseline and recall diagnosis on the v2 runtime** (`docs/proposal.md` §5.1), on branch `v2-s1-m1-baseline-diagnosis`. It replaces m1 and m2 of stage 1. Cost cap 10 USD.

- **Phase 1 (code, tests and documents; no cloud action): done and accepted by the user with three changes, which are made.** The decision entries are `docs/decisions.md`, 2026-12-02, "v2-s1-m1 starts", "v2-s1-m1 phase 1" and "v2-s1-m1 phase 1 review".
  - Part A: the close-only tick (`scripts/weekly.py --close-only`) that closes and evaluates V4 at T1's anchor without opening T1.
  - Part B: `hmrec.recall_diagnosis.generate` and `scripts/v2_recall_generate.py`. The six v1 channels on D1–D4 at the maximum cutoffs of `configs/v2/recall_diagnosis.yaml` (R1 200, R2 100, R3 100, R4 400, R5 400, R6 500).
  - The R6 models of the D weeks: `configs/v2/r6_chain_manifest.json`, three files of 35,172,845 bytes. `infra/operate.sh v2-upload-r6-chain` uploads them to `inputs/v1_r6_chain/`.
  - Part C: `hmrec.eval.slices` (ported from the reference repository), `hmrec.eval.d_week_labels`, `hmrec.recall_diagnosis.measure`, `tables`, `evaluate`, and `scripts/v2_recall_diagnosis.py`.
  - The prefix check against v1's D-week record: `scripts/v2_recall_prefix_check.py`.
  - `AGENTS.md` §13 has the rule of the reference repository, R6, the snapshot fields, the close-only tick, and the amended rule of `inputs/`.
  - The user's three changes:
    - no absolute path of this machine in a tracked file; the reference repository is `../hm_recsys_v2` (`AGENTS.md` §13);
    - a quota is the first k rows of a channel's file at the maximum cutoff (`docs/proposal.md` §4);
    - between tick V4 and the close-only tick, the state of part A is copied into a state root of its own, for the final test to continue from (`infra/operate.sh v2-copy-state`, `hmrec.bucket_listing`, `scripts/v2_state_copy.py`; `docs/proposal.md` §5.1).
- **Next**: phase 1 is committed and the branch pushed; after its `ci` run passes, the user is asked for the image tag `image-v2-s1-m1`.
- **Phase 2 (in the cloud)**, after the image is built and the user says so:
  1. the upload of the R6 chain models;
  2. part A: ticks V1–V4 in `states/s1m1-v1-baseline`, the copy `states/s1m1-v1-after-v4`, then the close-only tick;
  3. part B and part C in a state of their own;
  4. the prefix check on the laptop, and the report.

## Done

- v2-s0-m0: the v1 documents are archived under `docs/v1/`, and the v1 decision log is closed; the four documents of v2 and the index `docs/README.md` exist.
- v2-s1-m0: the cloud environment and the runtime of v2 (`docs/final_report.md` §3.1). The machine type of v2 jobs is `c4-highcpu-16`, provisionally. The default thread count is the floor of the container's CPU quota. Merged into `main` on 2026-12-02.

## Waits for the user

1. The image tag `image-v2-s1-m1`, once the branch's `ci` run has passed (the user's).
2. `results/m10_calibration/r6_repeatability.csv`, a frozen v1 table, holds the laptop's path of torch's OpenMP library in 6 rows (column `openmp_library`); it is not changed, and what to do with it is the user's decision (`docs/decisions.md`, 2026-12-02, "v2-s1-m1 phase 1 review").

## What exists in the cloud

- **The v2 bucket**:
  - `inputs/`: 2.27 GiB;
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: 5.45 GiB each. They are finished records: their `v2_runtime.csv` has the header from before 2026-12-02, so they take no further tick;
  - `scratch/smoke/`: two empty objects left by the smoke test.
- **The BigQuery dataset**: four external tables (`transactions`, `articles`, `customers`, `bench_v1_features`).
- **No job is running.** Nothing of v2-s1-m1 has run in the cloud.
- **At rest**: the bucket's storage, about 0.26 USD a month. That is 13.16 GiB (the sum of `v2-bucket-size` on 2026-12-01) × 0.020 USD per GiB-month (the price in `infra/README.md`). The tables, the account and the custom role cost nothing.

## Open questions

- The machine type of each later stage: `c4-highcpu-16` is provisional (`docs/proposal.md` §6).
- The four other points of `docs/proposal.md` §6:
  - the cheap features of the pre-ranker;
  - the candidate budget;
  - CPU or GPU for DCNv2;
  - whether the weekly pipeline and the service move to v2.
