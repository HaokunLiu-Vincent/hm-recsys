# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-06, at the close of v2-s3-m0; the milestone in progress updated in v2-s3-m1's phase 1.

## Milestone in progress

**v2-s3-m1** (the search of the two learned arms, the feature groups, the depth and the gates; `docs/proposal.md` §5.8), on branch `v2-s3-m1-search`. Phase 2 runs (the user's three changes of 2026-12-06: the histogram mode stays row-wise after a speed run, runs after L1 are read once, C1 runs as one job per week and gates C2–C5).
  - **LightGBM is decided** (L1–L7, `docs/decisions.md`): binary, rate 0.2, 25 trees, 31 leaves, min_data_in_leaf 500, 40 negatives, the base group and G3. Recall@300 0.31243 at 1,500; its scores of every candidate of F1–F4 are kept (`final-lightgbm`). Both gates pass at every depth.
  - **C1 is done**: the seed spread is 0.00488; the seeds' values at their epochs (all epoch 1) are 0.30967, 0.31455 and 0.31419. **C2–C5 wait for the user's decision** (`cold_mlp.after_c1: wait`), and so do the COLD-MLP's final scoring, the arms and the depth.
  - The linear baseline (L7) runs; nothing is locked.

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
  - **Cost**: 22 jobs, 6.2691 USD computed of the cap of 12. Part A's second run (4.2202 USD) passed its own cap of 4 USD; parts B and C cost 1.0122 USD against 2.84–4.46 planned. The first run's state `scratch/s2m3-union` was deleted after its records were copied into `results/v2_s2_m3/`; `scratch/s2m3-ceiling` was deleted on 2026-12-06 (the user's approval in v2-s3-m1's task) after the same check.
- **Stage 2 is closed** (`docs/final_report.md` §4.5): 91 jobs, 19.1505 USD.
- v2-s3-m0: the pre-ranking table, its sources, the training samples, the untrained baselines and the unit times of the two learned arms (`docs/final_report.md` §5.1; `docs/decisions.md`, the entries of v2-s3-m0), on branch `v2-s3-m0-prerank`.
  - **The state** `states/s3m0-prerank` (536 objects, 29,743,014,055 bytes): the F1–F4 tables, 474.8 M rows; the samples of D1–D4 and F1–F4, 228.4 M rows in drawn order (160 negatives per positive, prefixes of 40 and 80); R5's new fit of D1–D4, R4's sources, the lookups, R12's chain over D4–F3 and its F weeks' vectors.
  - **The RRF check holds**: the table's RRF Recall@300 of D1–D4 equals the lock's at the four depths.
  - **The untrained baselines, F1–F4 pooled, Recall@300 at 800 / 1,000 / 1,200 / 1,500**:
    - the union recall is 0.4487 / 0.4936 / 0.5314 / 0.5784;
    - RRF: 0.2816 / 0.2773 / 0.2707 / 0.2631;
    - the R6 order: 0.2777 at every depth.

    The R6 order fails the new-article gate at 1,500.
  - **The unit times** (66.8 M training rows):
    - LightGBM: 300 trees in 230.2 s on the CPU;
    - the COLD-MLP: 161.6 s per epoch on the T4, 245.0 s on the CPU.

    At 160 negatives the reading step would pass the memory line as written; the way to fit it is in `docs/final_report.md` §5.1.
  - **Cost**: 15 jobs (3 first attempts stopped and were run again), 1.3124 USD computed of the cap of 5, against 1.78–3.72 planned.
- **Compute and cost** (the user's decision of 2026-12-04): `docs/final_report.md` §9 holds every milestone's jobs, hours, computed cost and plan. To the end of v2-s3-m0: 126 jobs, 23.0793 USD of the budget of 100 USD; stage 3 so far 1.3124 of its cap of 20.

## Waits for the user

- **The start of v2-s3-m0's successor, m1** (the search config committed first, then the learned arms, the feature groups, the depth and the gates): not started.

## What exists in the cloud

- **The v2 bucket** (`v2-bucket-size` on 2026-12-06, after `scratch/s2m3-ceiling` was deleted: `inputs/` 2,539,357,104 bytes, `states/` 91,622,552,979 bytes, `scratch/` 0 bytes):
  - `inputs/`: the copy of v2-s1-m0; since v2-s1-m1, `v1_r6_chain/835ef201ee4d/D1.pt`–`D3.pt` (3 × 35,172,845 bytes); since v2-s2-m0, `v2_article_departments/` (352,685 bytes);
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: the finished benchmark records of v2-s1-m0;
  - `states/s1m1-v1-baseline/`: part A of v2-s1-m1; closed for T1 by the close-only tick, so it takes no later tick;
  - `states/s1m1-v1-after-v4/`: the copy of part A after V4; the final test continues from it after `v2-verify-state`;
  - `states/s1m1-d-recall/`: parts B and C of v2-s1-m1;
  - `states/s2m0-recall/`: the stage-2 state (442 objects, 13,702,821,485 bytes, `v2-state-size` on 2026-12-04, after part A): v1's frozen files, R1 at 300, v1's R6 vectors and files at 700, the defaults and selected configurations of R7–R11, since v2-s2-m1 v2's R6 for D1–D4, since v2-s2-m2 R12 for D1–D4, and since v2-s2-m3 v2's R6 at 1,000 (`r6_twotower.v2_1000`). It is what v2-s2-m3 builds the union from;
  - `states/s2m3-candidates/`: the frozen candidates of v2-s2-m3 (1,870 objects, 10,123,722,287 bytes, `v2-state-size` on 2026-12-06): the six channels of the lock at their locked quotas for D1–D4 (copied) and F1–F4, V1–V4 (generated), one part per chunk of 5,000 queries; the query lists; R6's chain models of D4–V3 and its vectors of F1–V4; R5's factors of F1–V4; the tables. It is what stage 3 reads;
  - `states/s3m0-prerank/`: stage 3's state (536 objects, 29,743,014,055 bytes, `v2-state-size` on 2026-12-06): the F1–F4 tables, every sample, and the sources v2-s3-m0 added. It is what m1 reads;
  - `scratch/s2m3-ceiling/` was deleted on 2026-12-06, after its 39 tables were found byte-identical to `results/v2_s2_m3/` and its 68 records were copied there (`docs/decisions.md`, "v2-s2-m3: the ceiling's scratch state deleted");
  - `scratch/smoke/`: two empty objects left by the smoke test of v2-s1-m0.
- **The images**: the pipeline and GPU images of the tags `image-v2-s1-m2`, `-3`, `-4`, `image-v2-s2-m0`, `image-v2-s2-m1`, `image-v2-s2-m2`, `image-v2-s2-m3`, `-2`, `-3`, `-4`, `image-v2-s3-m0`, `-2`, `image-v2-s3-m1` and `-2`, and the pipeline image of `image-v2-s1-m2-2`, in the image repository. Their size is not measured.
- **The BigQuery dataset**: four external tables (`transactions`, `articles`, `customers`, `bench_v1_features`).
- **No job is running.** The computed cost of v2 so far: 130 jobs, 23.9362 USD of the budget of 100 USD (the sum of the `jobs.csv` tables: 126 jobs and 23.0793 USD up to v2-s3-m0, `docs/final_report.md` §9, and v2-s3-m1's 4 time-only jobs, 0.8569 USD).
- **The state of m1**, `states/s3m1-search/`: so far only the time-only runs' tables and job records.
- **At rest**: the bucket's storage, about 1.75 USD a month: 87.70 GiB (the sum of `v2-bucket-size` on 2026-12-06, after the deletion: 94,161,910,083 bytes) × 0.020 USD per GiB-month (the price in `infra/README.md`). The images are stored too (Artifact Registry: about 0.10 USD per GB-month above the first 0.5 GB, `infra/README.md`). The tables, the account and the custom role cost nothing.

## Open questions

- The machine type of each later stage: `c4-highcpu-16` is provisional (`docs/proposal.md` §6).
- Decided on 2026-12-06 (`docs/proposal.md` §5.7): the cheap features of the pre-ranker (a base group and G1–G4), the depth rule, and the feature sources (R4 and R12 score the candidates only).
- The other points of `docs/proposal.md` §6:
  - CPU or GPU for DCNv2;
  - whether the weekly pipeline and the service move to v2.
