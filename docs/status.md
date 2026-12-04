# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-04, at the stop of v2-s2-m3 for the user's choice of the budget.

## Milestone in progress

**v2-s2-m3: the union of the twelve channels: budget curve, quotas, inclusion, lock; frozen candidates of the F and V weeks** (`docs/proposal.md` §5.6), on branch `v2-s2-m3-union`. Phase 1 was approved on 2026-12-04. Phase 2a is done: part A ran, and part C's code is committed. It stops here for the user's choice of the budget.

- **Part A** (`docs/final_report.md` §4.4; `docs/decisions.md`, 2026-12-04, "v2-s2-m3: part A's results"):
  - v2's R6 at 1,000 is in the stage-2 state.
  - The reference equals v2-s1-m1's record.
  - The curve read at 800, 1,000, 1,200 and 1,500 candidates per query gives union recall 0.4414, 0.4871, 0.5265 and 0.5616.
  - By the committed inclusion rule, R7 stays at every budget and R8–R12 fail at every budget. So the proposed union is the allocation of R1–R7: 0.4428, 0.4873, 0.5230 and 0.5548.
  - With R12, the RRF Recall@300 is higher at every budget; it is reported and is not part of the rule.
- **Part C's code** (`hmrec.frozen_candidates`, commit `64870fb`): the lock's writer, the chains, the week jobs and the check. It runs from a second image of the series, built after the lock is committed.
- **Cost so far**: 2 jobs, 1.0368 USD computed, against 0.7564–1.4997 planned for part A. The cap is 12 USD.
- **Next, after the choice**: part B writes `configs/v2/recall.lock.yaml` on the laptop. Then the image `image-v2-s2-m3-2` is built. Part C runs the chains on the T4 (R12's only if R12 is in the union), the eight F and V weeks on `c4-highcpu-16` (3 at a time) and the check. Part D writes the documents. After that the scratch state `scratch/s2m3-union` is deleted, and `main` is fast-forwarded.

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
- v2-s2-m2: R12, the sequential channel, on the GPU profile (`docs/final_report.md` §4.3; `docs/decisions.md`, 2026-12-04, the entries of v2-s2-m2), on branch `v2-s2-m2-r12`.
  - **R12's base is `gru4rec_mm_h50` at epoch 5** (GRU4Rec with the content projections, a history of 50): +6.10% over the reference's SASRec default, higher in all four weeks. **Its update is `lr1e-4_e1`** (+4.72%, higher in all three weeks).
  - **Without any update R12 adds 15.50% more on D2–D4** than with the default update; by the rule that selects nothing, and the kept chain holds the update. v2-s2-m3 decides whether, and in which form, R12 enters the union.
  - **The stage-2 state** `states/s2m0-recall` now also holds R12 for D1–D4 (`r12_model/`, `r12_vectors/`, `r12_sequential.parquet`); `configs/v2/recall_selected.yaml` names them (`r12_sequential`).
  - **Speed**: one epoch of the default took 237.1 s on the T4 and 1,638.9 s on `c4-highcpu-16`.
  - **Cost**: 29 jobs, 5.1118 USD computed, within the plan of 3.76–6.27 USD and the cap of 10. The search's state `scratch/s2m2-r12` was deleted after its records were copied into `results/v2_s2_m2/`.
  - Merged into `main` on 2026-12-04 (fast-forward, no tag).
- **Compute and cost** (the user's decision of 2026-12-04): `docs/final_report.md` §9 holds every milestone's jobs, hours, computed cost and plan. To the end of v2-s2-m2: 89 jobs, 15.4978 USD of the budget of 100 USD.

## Waits for the user

- The choice of the budget, from part A's tables (`docs/final_report.md` §4.4), and of the union's form: the proposed union, by the rule, or the twelve-channel curve.

## What exists in the cloud

- **The v2 bucket** (`v2-bucket-size` on 2026-12-04, after part A of v2-s2-m3: `inputs/` 2,539,357,104 bytes, `states/` 51,755,816,637 bytes, `scratch/` 127,658 bytes):
  - `inputs/`: the copy of v2-s1-m0; since v2-s1-m1, `v1_r6_chain/835ef201ee4d/D1.pt`–`D3.pt` (3 × 35,172,845 bytes); since v2-s2-m0, `v2_article_departments/` (352,685 bytes);
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: the finished benchmark records of v2-s1-m0;
  - `states/s1m1-v1-baseline/`: part A of v2-s1-m1; closed for T1 by the close-only tick, so it takes no later tick;
  - `states/s1m1-v1-after-v4/`: the copy of part A after V4; the final test continues from it after `v2-verify-state`;
  - `states/s1m1-d-recall/`: parts B and C of v2-s1-m1;
  - `states/s2m0-recall/`: the stage-2 state (442 objects, 13,702,821,485 bytes, `v2-state-size` on 2026-12-04, after part A): v1's frozen files, R1 at 300, v1's R6 vectors and files at 700, the defaults and selected configurations of R7–R11, since v2-s2-m1 v2's R6 for D1–D4, since v2-s2-m2 R12 for D1–D4, and since v2-s2-m3 v2's R6 at 1,000 (`r6_twotower.v2_1000`). It is what v2-s2-m3 builds the union from;
  - `scratch/s2m3-union/`: the state of part A's curve job (14 objects, 127,658 bytes: its tables and job records); deleted once part C has run;
  - `scratch/smoke/`: two empty objects left by the smoke test of v2-s1-m0.
- **The images**: the pipeline and GPU images of the tags `image-v2-s1-m2`, `-3`, `-4`, `image-v2-s2-m0`, `image-v2-s2-m1`, `image-v2-s2-m2` and `image-v2-s2-m3`, and the pipeline image of `image-v2-s1-m2-2`, in the image repository. Their size is not measured.
- **The BigQuery dataset**: four external tables (`transactions`, `articles`, `customers`, `bench_v1_features`).
- **No job is running.** The computed cost of v2 so far: 91 jobs, 16.5346 USD of the budget of 100 USD (the sum of the `jobs.csv` tables; to the end of v2-s2-m2, 89 jobs and 15.4978 USD, `docs/final_report.md` §9).
- **At rest**: the bucket's storage, about 1.01 USD a month: 50.57 GiB (the sum of `v2-bucket-size` on 2026-12-04, 54,295,301,399 bytes) × 0.020 USD per GiB-month (the price in `infra/README.md`). The images are stored too (Artifact Registry: about 0.10 USD per GB-month above the first 0.5 GB, `infra/README.md`). The tables, the account and the custom role cost nothing.

## Open questions

- The machine type of each later stage: `c4-highcpu-16` is provisional (`docs/proposal.md` §6).
- The other points of `docs/proposal.md` §6:
  - the cheap features of the pre-ranker;
  - the candidate budget (chosen in v2-s2-m3 from the budget curve);
  - CPU or GPU for DCNv2;
  - whether the weekly pipeline and the service move to v2.
