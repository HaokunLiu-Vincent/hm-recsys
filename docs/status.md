# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-05, after part A's second run of v2-s2-m3.

## Milestone in progress

**v2-s2-m3: the union of the twelve channels: budget curve, quotas, inclusion, lock; frozen candidates of the F and V weeks** (`docs/proposal.md` §5.6), on branch `v2-s2-m3-union`.

- **Part A ran again at a uniform ceiling** (the user's decision of 2026-12-05, a redesign after the first run's results were seen). The first run's tables stay in `results/v2_s2_m3/` and `docs/final_report.md` §4.4, labelled, and are not used for the decision.
- **The second run is done** (2026-12-05; `docs/final_report.md` §4.4, Tables 9–20; `docs/decisions.md`, "v2-s2-m3: part A's second run, the results"): five CPU jobs, all succeeded.
  - The reference, the seven check values and R5's refit all hold; the prefix checks differ only by near-ties at the old files' cuts.
  - No channel reaches 1,500 places in the curve (R6 at most 1,200, R12 900).
  - The curve's union recall at 800, 1,000, 1,200 and 1,500 is 0.4414, 0.4895, 0.5245 and 0.5727. By the rule R7 stays and R8–R12 fail at every budget, so the proposed union is the allocation of R1–R7.
  - At the same budget the twelve channels are 1.02–2.66% above R6 alone.
  - **The run cost 4.2202 USD computed, above its cap of 4 USD** (the tables job ran 152.0 minutes against 45–80 planned).
- **Part C's code** (`hmrec.frozen_candidates`, commit `64870fb`) is unchanged and waits for the lock. No lock is written and no part C job runs before the user's choice.
- **Cost so far**: 7 jobs, 5.2570 USD computed, of the milestone's cap of 12 USD.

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

- **The choice of the budget and the union** from the second run's tables (`docs/final_report.md` §4.4). Then part B writes the lock, and parts C and D follow.
- After the user has accepted the result: the files of `scratch/s2m3-ceiling` and `scratch/s2m3-union` that the lock does not need are listed, and deleted only on the user's word.

## What exists in the cloud

- **The v2 bucket** (`v2-bucket-size` on 2026-12-05, after part A's second run of v2-s2-m3: `inputs/` 2,539,357,104 bytes, `states/` 51,755,816,637 bytes, `scratch/` 24,992,000,841 bytes):
  - `inputs/`: the copy of v2-s1-m0; since v2-s1-m1, `v1_r6_chain/835ef201ee4d/D1.pt`–`D3.pt` (3 × 35,172,845 bytes); since v2-s2-m0, `v2_article_departments/` (352,685 bytes);
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: the finished benchmark records of v2-s1-m0;
  - `states/s1m1-v1-baseline/`: part A of v2-s1-m1; closed for T1 by the close-only tick, so it takes no later tick;
  - `states/s1m1-v1-after-v4/`: the copy of part A after V4; the final test continues from it after `v2-verify-state`;
  - `states/s1m1-d-recall/`: parts B and C of v2-s1-m1;
  - `states/s2m0-recall/`: the stage-2 state (442 objects, 13,702,821,485 bytes, `v2-state-size` on 2026-12-04, after part A): v1's frozen files, R1 at 300, v1's R6 vectors and files at 700, the defaults and selected configurations of R7–R11, since v2-s2-m1 v2's R6 for D1–D4, since v2-s2-m2 R12 for D1–D4, and since v2-s2-m3 v2's R6 at 1,000 (`r6_twotower.v2_1000`). It is what v2-s2-m3 builds the union from;
  - `scratch/s2m3-union/`: the state of part A's first curve job (14 objects, 127,658 bytes: its tables and job records);
  - `scratch/s2m3-ceiling/`: the state of part A's second run (1,223 objects, 24,991,873,183 bytes, `v2-state-size` on 2026-12-05): every channel of D1–D4 at 1,500 rows per query, one part per chunk of 5,000 queries, the weeks' material and the tables. Its files are listed for deletion after the user has accepted the result;
  - `scratch/smoke/`: two empty objects left by the smoke test of v2-s1-m0.
- **The images**: the pipeline and GPU images of the tags `image-v2-s1-m2`, `-3`, `-4`, `image-v2-s2-m0`, `image-v2-s2-m1`, `image-v2-s2-m2`, `image-v2-s2-m3`, `-2` and `-3`, and the pipeline image of `image-v2-s1-m2-2`, in the image repository. Their size is not measured.
- **The BigQuery dataset**: four external tables (`transactions`, `articles`, `customers`, `bench_v1_features`).
- **No job is running.** The computed cost of v2 so far: 96 jobs, 20.7548 USD of the budget of 100 USD (the sum of the `jobs.csv` tables; to the end of v2-s2-m2, 89 jobs and 15.4978 USD, `docs/final_report.md` §9).
- **At rest**: the bucket's storage, about 1.48 USD a month: 73.84 GiB (the sum of `v2-bucket-size` on 2026-12-05, 79,287,174,582 bytes) × 0.020 USD per GiB-month (the price in `infra/README.md`). The images are stored too (Artifact Registry: about 0.10 USD per GB-month above the first 0.5 GB, `infra/README.md`). The tables, the account and the custom role cost nothing.

## Open questions

- The machine type of each later stage: `c4-highcpu-16` is provisional (`docs/proposal.md` §6).
- The other points of `docs/proposal.md` §6:
  - the cheap features of the pre-ranker;
  - the candidate budget (chosen in v2-s2-m3 from the budget curve);
  - CPU or GPU for DCNv2;
  - whether the weekly pipeline and the service move to v2.
