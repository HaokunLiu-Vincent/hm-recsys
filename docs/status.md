# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-04, at the end of phase 1 of v2-s2-m2.

## Milestone in progress

**v2-s2-m2: R12, the sequential channel, on the GPU profile** (`docs/proposal.md` §5.5), on branch `v2-s2-m2-r12`. Phase 1 was approved on 2026-12-04 with a CPU timing job added; phase 2 runs.

- **The port**: `hmrec.recall_v2.sequential` (R12 from the reference repository, commit 1de8da3: three architectures, the history as an option, R6's loss and item tower by import) and `hmrec.r12_search` (the search, reusing v2-s2-m1's records, rules and measuring). The options and rules: `configs/v2/r12_search.yaml`.
- **The plan**: 8 base trainings and 6 update chains on the T4, 7 week jobs on the CPU, 3 rule stages, 4 part-D jobs and one CPU timing epoch: 29 jobs, 3.76–6.27 USD of the cap of 10 (`results/v2_s2_m2/job_plan.csv`).
- **Compute and cost** (the user's decision of 2026-12-04): `docs/final_report.md` §9 holds every milestone's jobs, hours and computed cost, the unit costs and what was learned about speed; from v2-s2-m2 on, every milestone records its job plan before its first job and reports plan against actual.

## Done

- v2-s0-m0: the v1 documents are archived under `docs/v1/`, and the v1 decision log is closed; the four documents of v2 and the index `docs/README.md` exist.
- v2-s1-m0: the cloud environment and the runtime of v2 (`docs/final_report.md` §3.1). Merged into `main` on 2026-12-02.
- v2-s1-m1: the v1 baseline on V1–V4 and the recall diagnosis of D1–D4 on the v2 runtime (`docs/final_report.md` §3.2). The state after V4 is kept as `states/s1m1-v1-after-v4` for the final test. Merged into `main` on 2026-12-02.
- v2-s1-m2: the GPU profile and compute optimisation (`docs/final_report.md` §3.3). Merged into `main` on 2026-12-03.
  - The device per step: scoring with top-k on the CPU, by the torch path; one R6 fine-tune on the GPU; the R5 fit on the CPU.
- v2-s2-m0: R7–R11 ported, searched and ablated on D1–D4; deeper R1 and R6 (`docs/final_report.md` §4.1). Merged into `main` on 2026-12-03.
  - **The selection** (`configs/v2/recall_selected.yaml`; not a lock): R7 `r6.fresh14`, R8 `department.d365`, R9 `image_heavy.tau7` and R10 `channel_directed.d180` by the rule; R11 `momentum_3d.global` by the user; R6 keeps the active pool.
- v2-s2-m1: the search of R6 on the GPU profile (`docs/final_report.md` §4.2; `docs/decisions.md`, 2026-12-03, the entries of v2-s2-m1), on branch `v2-s2-m1-r6-search`.
  - **v2's R6 replaces v1's**: 0.103747 against 0.096081 (+7.98%, higher in all four weeks). Its base is `history_50` at epoch 2: v1's settings with a history of 50 and the age bucket only. Its weekly update is `lr3e-4_e2`: learning rate 3e-4, 2 epochs, v1's replay.
  - Only one option qualified, so no combination was trained. The ablation: v1's two export-time fields add 0.000232, less than the seed margin of 0.001990.
  - **The stage-2 state** `states/s2m0-recall` now also holds v2's R6 for D1–D4: the models, the vectors, R6 at 700, and R7's selected configuration generated again with the new vectors. `configs/v2/recall_selected.yaml` names them (`r6_twotower.model`).
  - **v2-s2-m0's selections still hold** with v2's R6 in the base: R7–R10 by the rule, R11 the user's choice as before. Only the default and the selected configuration of each channel were measured.
  - **Cost**: 34 jobs, 5.9971 USD computed, of the cap of 15. The search's state `scratch/s2m1-r6` was deleted after its records were copied into `results/v2_s2_m1/`.
  - Merged into `main` on 2026-12-03 (fast-forward, no tag).

## Waits for the user

- Nothing while phase 2 of v2-s2-m2 runs; the next milestone, v2-s2-m3 (the union), waits for its task.

## What exists in the cloud

- **The v2 bucket** (`v2-bucket-size` on 2026-12-03, after the deletion of `scratch/s2m1-r6`: `inputs/` 2,539,357,104 bytes, `states/` 48,368,949,474 bytes, `scratch/` 0 bytes):
  - `inputs/`: the copy of v2-s1-m0; since v2-s1-m1, `v1_r6_chain/835ef201ee4d/D1.pt`–`D3.pt` (3 × 35,172,845 bytes); since v2-s2-m0, `v2_article_departments/` (352,685 bytes);
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: the finished benchmark records of v2-s1-m0;
  - `states/s1m1-v1-baseline/`: part A of v2-s1-m1; closed for T1 by the close-only tick, so it takes no later tick;
  - `states/s1m1-v1-after-v4/`: the copy of part A after V4; the final test continues from it after `v2-verify-state`;
  - `states/s1m1-d-recall/`: parts B and C of v2-s1-m1;
  - `states/s2m0-recall/`: the stage-2 state (354 objects, 10,315,954,322 bytes): v1's frozen files, R1 at 300, v1's R6 vectors and files at 700, the defaults and selected configurations of R7–R11, and, since v2-s2-m1, v2's R6 for D1–D4. It is what v2-s2-m3 builds the union from;
  - `scratch/smoke/`: two empty objects left by the smoke test of v2-s1-m0.
- **The images**: the pipeline and GPU images of the tags `image-v2-s1-m2`, `-3`, `-4`, `image-v2-s2-m0` and `image-v2-s2-m1`, and the pipeline image of `image-v2-s1-m2-2`, in the image repository. Their size is not measured.
- **The BigQuery dataset**: four external tables (`transactions`, `articles`, `customers`, `bench_v1_features`).
- **No job is running.** The computed cost of v2 so far: 60 jobs, 10.3860 USD of the budget of 100 USD (`docs/final_report.md` §9).
- **At rest**: the bucket's storage, about 0.95 USD a month: 47.41 GiB (the sum of `v2-bucket-size` on 2026-12-03, 50,908,306,578 bytes) × 0.020 USD per GiB-month (the price in `infra/README.md`). The images are stored too (Artifact Registry: about 0.10 USD per GB-month above the first 0.5 GB, `infra/README.md`). The tables, the account and the custom role cost nothing.

## Open questions

- The machine type of each later stage: `c4-highcpu-16` is provisional (`docs/proposal.md` §6).
- The other points of `docs/proposal.md` §6:
  - the cheap features of the pre-ranker;
  - the candidate budget (chosen in v2-s2-m3 from the budget curve);
  - CPU or GPU for DCNv2;
  - whether the weekly pipeline and the service move to v2.
