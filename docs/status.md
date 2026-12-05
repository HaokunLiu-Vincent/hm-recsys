# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-06, at the end of phase 1 of v2-s3-m0 (stage 3 started).

## Milestone in progress

**v2-s3-m0**: the pre-ranking table, the feature sources, the training samples, the untrained baselines on F1–F4 and the unit times of the two learned arms (`docs/proposal.md` §5.7), on branch `v2-s3-m0-prerank`.

- **Phase 1 is done** (2026-12-06):
  - the stage's plan and m0's design, recorded in `docs/decisions.md` with every reading chosen;
  - the configs (`configs/v2/preranking.yaml`, `configs/v2/preranking_columns.yaml`);
  - the package `hmrec.preranking`, the label entry `hmrec.eval.df_week_labels` and five scripts, with their tests;
  - the job plan: 12 jobs, 1.78–3.72 USD of the cap of 5 (`results/v2_s3_m0/job_plan.csv`).
- **No job has run.** Phase 2 waits for the user's approval:
  1. the image tag;
  2. R12's chain on the T4 and the four D weeks;
  3. the RRF check on the laptop;
  4. the four F weeks;
  5. the three timing jobs;
  6. the tables;
  7. the report.
- **v2-s2-m3 is finished**: its branch `v2-s2-m3-union` was merged into `main` on 2026-12-06 (fast-forward to `7b09fc6`, no tag).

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
- v2-s2-m3: the union of the twelve channels, the lock and the frozen candidates of F and V (`docs/final_report.md` §4.4; `docs/decisions.md`, the entries of 2026-12-04 to 2026-12-06), on branch `v2-s2-m3-union`.
  - **Part A ran twice**; the second run, every channel up to 1,500 rows per query, is the one for the decision. By the committed rule R7 stays and R8–R12 fail at every budget.
  - **The lock** `configs/v2/recall.lock.yaml` (the user's choice of 2026-12-06): the proposed union at 1,500, that is R1, R2, R3, R5 and R7 at 100 and v2's R6 at 1,350. It has 1,493.5 candidates per query, union recall 0.5702 and new-article recall 0.5718 on D1–D4. Its four nested depths (800, 1,000, 1,200, 1,500) are for stage 3 to choose from on the F weeks. R4 and R8–R12 are listed as not candidates, kept for stage 3's decision on feature sources. Part B's check reproduced the table at every depth.
  - **The frozen candidates** of D1–D4, F1–F4 and V1–V4 are in `states/s2m3-candidates`, with R6's chain over D4–V3 and R5's factors of every generated week; the check's 148 rows are all ok.
  - **Cost**: 22 jobs, 6.2691 USD computed of the cap of 12. Part A's second run (4.2202 USD) passed its own cap of 4 USD; parts B and C cost 1.0122 USD against 2.84–4.46 planned. The first run's state `scratch/s2m3-union` was deleted after its records were copied into `results/v2_s2_m3/`; `scratch/s2m3-ceiling` stays.
- **Stage 2 is closed** (`docs/final_report.md` §4.5): 91 jobs, 19.1505 USD.
- **Compute and cost** (the user's decision of 2026-12-04): `docs/final_report.md` §9 holds every milestone's jobs, hours, computed cost and plan. To the end of v2-s2-m3: 111 jobs, 21.7669 USD of the budget of 100 USD.

## Waits for the user

- **The approval of v2-s3-m0's phase 2**, and any correction of the readings chosen in phase 1 (`docs/decisions.md`, "v2-s3-m0 phase 1"). The main ones:
  - the D weeks keep only their sampled rows;
  - the state `states/s3m0-prerank`, planned at 37–73 GB;
  - the F weeks run only after the D weeks' RRF check holds.

## What exists in the cloud

- **The v2 bucket** (`v2-bucket-size` on 2026-12-06, after the deletion of `scratch/s2m3-union`: `inputs/` 2,539,357,104 bytes, `states/` 61,879,538,924 bytes, `scratch/` 24,991,905,744 bytes):
  - `inputs/`: the copy of v2-s1-m0; since v2-s1-m1, `v1_r6_chain/835ef201ee4d/D1.pt`–`D3.pt` (3 × 35,172,845 bytes); since v2-s2-m0, `v2_article_departments/` (352,685 bytes);
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: the finished benchmark records of v2-s1-m0;
  - `states/s1m1-v1-baseline/`: part A of v2-s1-m1; closed for T1 by the close-only tick, so it takes no later tick;
  - `states/s1m1-v1-after-v4/`: the copy of part A after V4; the final test continues from it after `v2-verify-state`;
  - `states/s1m1-d-recall/`: parts B and C of v2-s1-m1;
  - `states/s2m0-recall/`: the stage-2 state (442 objects, 13,702,821,485 bytes, `v2-state-size` on 2026-12-04, after part A): v1's frozen files, R1 at 300, v1's R6 vectors and files at 700, the defaults and selected configurations of R7–R11, since v2-s2-m1 v2's R6 for D1–D4, since v2-s2-m2 R12 for D1–D4, and since v2-s2-m3 v2's R6 at 1,000 (`r6_twotower.v2_1000`). It is what v2-s2-m3 builds the union from;
  - `states/s2m3-candidates/`: the frozen candidates of v2-s2-m3 (1,870 objects, 10,123,722,287 bytes, `v2-state-size` on 2026-12-06): the six channels of the lock at their locked quotas for D1–D4 (copied) and F1–F4, V1–V4 (generated), one part per chunk of 5,000 queries; the query lists; R6's chain models of D4–V3 and its vectors of F1–V4; R5's factors of F1–V4; the tables. It is what stage 3 reads;
  - `scratch/s2m3-ceiling/`: the state of part A's second run: every channel of D1–D4 at 1,500 rows per query, one part per chunk of 5,000 queries, the weeks' material and the tables of the second run and of part B's check (1,228 objects, 24,991,905,744 bytes, `v2-state-size` on 2026-12-06; 1,223 objects before part B's check, which added three tables and its two job records). It stays: stage 3 may use its channels as feature sources;
  - `scratch/smoke/`: two empty objects left by the smoke test of v2-s1-m0.
- **The images**: the pipeline and GPU images of the tags `image-v2-s1-m2`, `-3`, `-4`, `image-v2-s2-m0`, `image-v2-s2-m1`, `image-v2-s2-m2`, `image-v2-s2-m3`, `-2`, `-3` and `-4`, and the pipeline image of `image-v2-s1-m2-2`, in the image repository. Their size is not measured.
- **The BigQuery dataset**: four external tables (`transactions`, `articles`, `customers`, `bench_v1_features`).
- **No job is running.** Stage 3's state `states/s3m0-prerank` does not exist yet (phase 2 creates it). The computed cost of v2 so far: 111 jobs, 21.7669 USD of the budget of 100 USD (the sum of the `jobs.csv` tables, `docs/final_report.md` §9).
- **At rest**: the bucket's storage, about 1.67 USD a month: 83.27 GiB (the sum of `v2-bucket-size` on 2026-12-06, after the deletion: 89,410,801,772 bytes) × 0.020 USD per GiB-month (the price in `infra/README.md`). The images are stored too (Artifact Registry: about 0.10 USD per GB-month above the first 0.5 GB, `infra/README.md`). The tables, the account and the custom role cost nothing.

## Open questions

- The machine type of each later stage: `c4-highcpu-16` is provisional (`docs/proposal.md` §6).
- Decided on 2026-12-06 (`docs/proposal.md` §5.7): the cheap features of the pre-ranker (a base group and G1–G4), the depth rule, and the feature sources (R4 and R12 score the candidates only).
- The other points of `docs/proposal.md` §6:
  - CPU or GPU for DCNv2;
  - whether the weekly pipeline and the service move to v2.
