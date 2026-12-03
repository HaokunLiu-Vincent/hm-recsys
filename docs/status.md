# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-03, at the end of phase 1 of v2-s2-m1.

## Milestone in progress

**v2-s2-m1: the search of R6 on the GPU profile** (`docs/proposal.md` §5.4), on branch `v2-s2-m1-r6-search`. Cost cap 15 USD. The user's decisions are `docs/decisions.md`, 2026-12-03, "v2-s2-m1 starts"; the design is the entry "v2-s2-m1 phase 1".

- **Phase 1 (code, tests and documents; no cloud action): written, waiting for the user's review.**
  - `hmrec.r6_search`: the training path on the T4, built on v1's two-tower code by import; the arrays, the trainings with a checkpoint per epoch and their vectors, the week jobs, the rules, the weekly update chains, and part D.
  - `configs/v2/r6_search.yaml`: every option and rule, committed before the first run. `configs/v2/r6_v1_arrays_manifest.json`: v1's base arrays, to check the rebuild against.
  - `v2-submit --part`: jobs of different options or weeks side by side on one state (approved by the user on 2026-12-03).
- **Phase 2 (in the cloud)**, after the user's answer: push, ci, the tag `image-v2-s2-m1`, the images, then parts B, C, D and the report.
- The milestones of stage 2 are now m0 (done), m1 the search of R6, m2 R12, m3 the union, quotas, inclusion and lock (the user's decision 3).

## Done

- v2-s0-m0: the v1 documents are archived under `docs/v1/`, and the v1 decision log is closed; the four documents of v2 and the index `docs/README.md` exist.
- v2-s1-m0: the cloud environment and the runtime of v2 (`docs/final_report.md` §3.1). Merged into `main` on 2026-12-02.
- v2-s1-m1: the v1 baseline on V1–V4 and the recall diagnosis of D1–D4 on the v2 runtime (`docs/final_report.md` §3.2). The state after V4 is kept as `states/s1m1-v1-after-v4` for the final test. Merged into `main` on 2026-12-02.
- v2-s1-m2: the GPU profile and compute optimisation (`docs/final_report.md` §3.3). Merged into `main` on 2026-12-03.
  - The device per step: scoring with top-k on the CPU, by the torch path; one R6 fine-tune on the GPU; the R5 fit on the CPU.
  - The job layout of stage 2: one CPU job per D week, and a GPU job only for neural training.
- v2-s2-m0: R7–R11 ported, searched and ablated on D1–D4; deeper R1 and R6 (`docs/final_report.md` §4.1; `docs/decisions.md`, 2026-12-03, the entries of v2-s2-m0). Fast-forwarded into `main` on 2026-12-03 after ci passed on the branch.
  - **R7–R11** are ported from the reference repository (`hmrec.recall_v2`), each with a poison-row test, and searched by the rule of decision 5 (`hmrec.recall_search`).
  - **The selection** (`configs/v2/recall_selected.yaml`; not a lock):
    - R7 `r6.fresh14`, R8 `department.d365`, R9 `image_heavy.tau7` and R10 `channel_directed.d180`, by the rule;
    - R11 `momentum_3d.global`, by the user;
    - R6 keeps v1's active pool.
  - **The kept state** `states/s2m0-recall` holds R6's vectors, R1 at 300, R6 at 700 and the defaults and selected configurations of R7–R11 for D1–D4. It is what v2-s2-m2 builds the union from.
  - **Cost**: 6 jobs, 1.7725 USD computed. The scratch state was deleted after its records were copied into `results/v2_s2_m0/`.

## Waits for the user

- The review of phase 1 of v2-s2-m1: the readings of `docs/decisions.md` ("v2-s2-m1 phase 1"), the part rule of `v2-submit`, and the job plan.

## What exists in the cloud

- **The v2 bucket** (`v2-bucket-size` on 2026-12-03, after the deletion of `scratch/s2m0-search`: `inputs/` 2,539,357,104 bytes, `states/` 46,018,764,797 bytes, `scratch/` 0 bytes):
  - `inputs/`: the copy of v2-s1-m0; since v2-s1-m1, `v1_r6_chain/835ef201ee4d/D1.pt`–`D3.pt` (3 × 35,172,845 bytes); since v2-s2-m0, `v2_article_departments/` (352,685 bytes);
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: the finished benchmark records of v2-s1-m0;
  - `states/s1m1-v1-baseline/`: part A of v2-s1-m1; closed for T1 by the close-only tick, so it takes no later tick;
  - `states/s1m1-v1-after-v4/`: the copy of part A after V4; the final test continues from it after `v2-verify-state`;
  - `states/s1m1-d-recall/`: parts B and C of v2-s1-m1;
  - `states/s2m0-recall/`: the kept state of v2-s2-m0 (above);
  - `scratch/smoke/`: two empty objects left by the smoke test of v2-s1-m0.
- **The images**: the pipeline and GPU images of the tags `image-v2-s1-m2`, `-3`, `-4` and `image-v2-s2-m0`, and the pipeline image of `image-v2-s1-m2-2`, in the image repository. Their size is not measured.
- **The BigQuery dataset**: four external tables (`transactions`, `articles`, `customers`, `bench_v1_features`).
- **No job is running.**
- **At rest**: the bucket's storage, about 0.90 USD a month: 45.22 GiB (the sum of `v2-bucket-size` on 2026-12-03, 48,558,121,901 bytes) × 0.020 USD per GiB-month (the price in `infra/README.md`). The images are stored too (Artifact Registry: about 0.10 USD per GB-month above the first 0.5 GB, `infra/README.md`). The tables, the account and the custom role cost nothing.

## Open questions

- The machine type of each later stage: `c4-highcpu-16` is provisional (`docs/proposal.md` §6).
- The other points of `docs/proposal.md` §6:
  - the cheap features of the pre-ranker;
  - the candidate budget (chosen in v2-s2-m2 from the budget curve);
  - CPU or GPU for DCNv2;
  - whether the weekly pipeline and the service move to v2.
