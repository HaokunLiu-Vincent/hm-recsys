# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-26, after phase 1 of v2-s7-m0, the clean-up of the cloud. Nothing is deleted yet.

## Milestone in progress

**v2-s7-m0, the clean-up of the cloud** (`docs/proposal.md` §5.24, `docs/mlops_v2.md` §13.6), on branch `v2-s7-m0-cleanup`. Stage 6 is closed; this is the first milestone of stage 7 and the only one that touches the cloud.

- **Phase 1 is done** (2026-12-25 and 26): the listings equal m5's; every object and every image is on one of two committed lists; the keep list carries a rollback, shown on a mirror; the commands that delete have their tests; the rows of the checks and the plan are committed. **No object, image or resource was deleted, and no job ran.**
- **Phase 2 waits for the user's word**, with the sha256 of the two delete lists (`results/v2_s7_m0/lists.csv`, `image_lists.csv`).

After it, stage 7 goes on with the documents, on tasks of their own (the reorganisation recorded on 2026-12-14).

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
- v2-s3-m1: the search of the two learned arms, the feature groups, the depth and the gates (`docs/final_report.md` §5.2; `docs/decisions.md`, the entries of v2-s3-m1), on branch `v2-s3-m1-search`.
  - **The arm by the rule: LightGBM**: binary, rate 0.2, 25 trees, 31 leaves, min_data_in_leaf 500, 40 negatives, the base group and G3. It scored 0.31243 Recall@300 at 1,500, against 0.27770 for the R6 order. The depth by the rule was 800.
  - **The COLD-MLP stayed at C1's default** (the user's decision; not tuned): 0.30967, seed spread 0.00488. The linear baseline scored 0.30313.
  - **Two LightGBM runs added after results were seen**: A scored 0.32309 (+3.41%) and B 0.31975 (+2.34%).
  - **Cost**: 32 jobs, 9.9349 USD of the cap of 27. Merged into `main` on 2026-12-07 (fast-forward, no tag).
- v2-s3-m2: the lock of the pre-ranker and the top-300 panels of F1–F4 (`docs/final_report.md` §5.3; `docs/decisions.md`, the entries of v2-s3-m2), on branch `v2-s3-m2-lock`.
  - **The user locked run A** (all four groups, lambdarank, rate 0.1, 50 trees, 63 leaves, min_data_in_leaf 500, 40 negatives). It was chosen after the F1–F4 results were seen.
  - **Its depth is 800** by the unchanged rule (0.32103; the deeper depths gain 0.29–0.64%). Trained again at 800 it scores 0.32055, and both gates pass. Its new-article Recall@300 is 5.8% below 1,500's.
  - **The lock**: `configs/v2/prerank.lock.yaml`, written once; the model is `m2-depth800-A` in `states/s3m1-search`.
  - **The panels** of F1–F4: 300 rows for each of 319,512 queries, with each pair's score and rank, in `states/s3m1-search/prerank_search/m2-panels/`. Each equals the model's record.
  - **Cost**: 3 jobs, 0.4204 USD of the cap of 2, within the plan of 0.38–0.61. Merged into `main` on 2026-12-07 (fast-forward, no tag).
- **Stage 3 is closed** (`docs/final_report.md` §5.4): 50 jobs, 11.6677 USD of its cap of 30.
- v2-s4-m0: the V weeks' panels, the ranker's wide table and samples, the untrained baselines and the unit time of the LightGBM ranker (`docs/final_report.md` §6.1; `docs/decisions.md`, the entries of 2026-12-08), on branch `v2-s4-m0-wide-table`.
  - **The user's eight decisions of 2026-12-07** start stage 4:
    - the pre-ranker's depth stays 800;
    - the ranker is chosen by the rule among LightGBM, DCNv2 and one blend (its form is in `configs/v2/ranking.yaml`);
    - DCNv2 is ported in m2;
    - the features: `configs/v2/ranking_columns.yaml`, 73 columns (F0 64, F1 5, F2 2, F3 2);
    - a cap of 30 USD (the T4 quota of 4 was granted on 2026-12-08);
    - the search rules;
    - the milestones m0–m3.
  - **The check of F4 passed, every value bit-equal**: the V path reproduces stage 3's F4 table and samples exactly. F4's model trained again has the lock's sha256.
  - **The V panels**: 300 rows for each of 300,764 queries. Pooled Recall@300 is 0.33183, 3.52% above F1–F4's 0.32055, and both gates pass in every V week.
  - **The wide table**: 186.1 M rows of the eight panels, 80 bytes a row, every check passed. **The ranker's samples** are one set per week with two readings (40 negatives per positive: 26.2 M rows; the whole panel: 104.8 M).
  - **The untrained baselines on V1–V4** (MAP@12, pooled):
    - the pre-ranker's order: 0.030259;
    - RRF: 0.021597;
    - the upper bound given the panel: 0.333968;
    - v1's record, for comparison: 0.032713.
  - **The unit time**: v1's hyperparameters on F0 train 1,000 trees on 13.4 M rows in 382.8 s; a V week is scored in 138.9 s.
  - **The state** `states/s4m0-ranking`: 835 objects, 29,243,595,312 bytes.
  - **Cost**: 20 jobs (two stopped on bugs and run again), 1.3037 USD of the cap of 6, against 2.27 planned.
- v2-s4-m1: the search of the LightGBM ranker (`docs/final_report.md` §6.2; `docs/decisions.md`, the entries of v2-s4-m1), on branch `v2-s4-m1-lgb-ranker`.
  - **The search** (`configs/v2/ranking_search.yaml`, committed before the first job; S2b added at the review before any result): S0 the reference (v1's hyperparameters on F0, three seeds), S1 the learning rate, S2 the feature groups, S2b within-query z-scores, S3 a cross of the capacity, S4 the negatives, S5 the combined run, then the final job. The rule is `configs/selection_rule.yaml` with the margin max(1%, S0's relative seed spread); the spread was 0.166%, so the margin is 1%.
  - **The selected configuration is S2-f1 at 400 trees**: v1's hyperparameters on F0+F1 (69 columns, the raw reader, 40 negatives). It scores 0.033916 MAP@12 pooled on V1–V4: +2.65% over the reference (0.033040), higher in all four weeks. It is **reported, not locked**; the lock is m3's.
  - **Against v1's trained ranker on the v2 runtime**: +3.64% (0.032724), higher in every week. Against the pre-ranker's order: +12.09%.
  - **Nothing else passed.**
    - Seven runs lie 0.01–0.59% above S2-f1, below the margin. The combined run of rule D4 (rate 0.025, F3, the z-scores, 15 leaves, min_data_in_leaf 2,000) gave +0.20%.
    - F2 (the pre-ranker's score) added +0.08% on F0.
    - The whole panel was −1.40%, and −47% on the customers without history.
  - **The kept scores** of every V1–V4 panel row for the reference and S2-f1 (for m3's blend), the importance (F1 takes 12.2% of the gain), the comparisons and the decision table are in `states/s4m1-lgb` and `results/v2_s4_m1/`.
  - **The state** `states/s4m1-lgb`: 708 objects, 1,896,277,641 bytes.
  - **Cost**: 20 jobs, 10.0964 USD of the cap of 15, against 11.91 realistic and 34.59 worst planned. Rule E never stopped phase 2. Every check passed, and no T week was touched.
- v2-s4-m2, phase A: DCNv2 ported, timed and run at the reference settings with three seeds (`docs/final_report.md` §6.3; `docs/decisions.md`, the entries of v2-s4-m2), on branch `v2-s4-m2-dcnv2`.
  - **The user's decisions of 2026-12-09**: the LightGBM arm is read at 600 trees at the lock (a choice made after m1's results); m3 gets two diagnostic runs, F0+F1+F2 and F0+F1+F3; DCNv2 trains on the T4; phase A's cap is 8 USD.
  - **DCNv2 at the reference settings** (three cross layers of rank 32, deep 256 and 128, 5 epochs, on S2-f1's 69 columns): 0.033200, 0.032838 and 0.032594 MAP@12 pooled on V1–V4 after epoch 5. That is 2.95–4.72% below S2-f1 at 600 trees (0.034208), with a seed spread of 1.83%. Its value is highest after epoch 3 (the mean of the seeds) and falls after.
  - **The preliminary blend** with S2-f1 at 600 trees: 0.034517–0.034745, +0.91% to +1.57% over S2-f1. It selects nothing.
  - **The kept scores** of every V1–V4 panel row: DCNv2's three seeds after epoch 5 and S2-f1 at 600 trees, in `states/s4m2-dcn` (440 objects, 2,266,551,237 bytes).
  - **Cost**: 9 jobs, 1.4025 USD of the cap of 8, against 1.37 realistic and 4.73 worst planned. The four T4 jobs ran side by side. The gate's first job stopped on its own check (float sums compared exactly), which was corrected and run again.
  - **Merged into `main` on 2026-12-09** (fast-forward, no tag), after the branch was rewritten: a pushed commit had held a private name in four record copies. The publication-rule tests now gate every commit through a pre-commit hook (`make install-hooks`), and a record written by a job stores paths relative to the state (`docs/decisions.md`, the entries of 2026-12-09).
- v2-s4-m2, phase B: the search of DCNv2 (`docs/final_report.md` §6.4; `docs/decisions.md`, the entries of phase B), on branch `v2-s4-m2-dcnv2`.
  - **The user's decisions of 2026-12-09**: the compact grid and two structure experiments (the epochs, the rate 0.0005, the deep branch alone, an item ID with a dropout of 0.1, attention over the last 20 purchases, a combined run), three seeds a candidate judged by their mean; m3 judges the blend on three seeds; the cap of 11 USD.
  - **The selected configuration is the reference trained for 1 epoch**: 0.033310, +1.32% over the 5-epoch reference, 2.62% below S2-f1 at 600 trees, 0.0630 USD a week a model. It is reported, not locked.
  - **Nothing else passed**: 3 epochs (+1.67%, but within 1% of 1 epoch), the rate 0.0005 (+0.18%), the deep branch alone (−1.12%), the item ID (−0.48%), the ID with the attention (−0.34%), and C, 3 epochs at 0.0005 (+0.97%, below the 1%).
  - **The blends** with S2-f1 at 600 trees: 1.06–1.52% above it in all four weeks, except the deep branch alone's. The highest is C's (+1.52%), not the selected configuration's (+1.06%); m3 shows both.
  - **The kept models and scores** of every candidate's seeds for every V1–V4 panel row are in `states/s4m2-dcn` (`ranking_dcn_search/`), which m3 reads, never writes.
  - **Cost**: 18 jobs, 3.0331 USD of the cap of 11, against 6.02 realistic and 17.15 worst. Every check passed; 21 V label reads, no T week.
- v2-s4-m3: the arms side by side and the lock of the ranker (`docs/final_report.md` §6.5; `docs/decisions.md`, the entries of v2-s4-m3), on branch `v2-s4-m3-lock`.
  - **The user's decisions of 2026-12-09**: the DCNv2 arm is C (3 epochs at 0.0005), chosen after phase B's results; the item ID and the attention are tried again at C's training (added runs); the cap is 7 USD; the final test reports the blend and LightGBM alone next to v1.
  - **The added runs stayed below C**: `C-id` −1.01% (0 weeks), `C-attention` −0.93% (1 week), the means of three seeds. So the lock was written with C.
  - **The blend serves**, by the registered rule: the mean of its three blends is 0.034729, +1.52% over S2-f1 at 600 trees (0.034208), higher in all four weeks. Seed 42's blend, the served model, scores 0.034793.
  - **Against v1** (0.032724 on the v2 runtime): +3.64% like-for-like, +6.13% with the 600 trees and the blend (chosen after results).
  - **The diagnostic runs**: F0+F1+F2 is 1.70% below S2-f1 at 600 trees, F0+F1+F3 0.06% below. **S2-f1's seed spread at 600 trees** is 0.481%.
  - **The lock** `configs/v2/rank.lock.yaml` (written once at `212ec27`, 32 sources). Its check scored V1–V4 again from the locked models: every sum equals its record exactly, the DCNv2 arm's too. The served Top-12 of V1–V4 is in `states/s4m3-final/ranking_final/lock-blend/`.
  - **The state** `states/s4m3-final`: 1,026 objects, 3,990,438,783 bytes.
  - **Cost**: 17 jobs, 3.4479 USD of the cap of 7, against 3.55 realistic and 6.72 worst. Every check passed; 41 V label reads, no T week.
- **Stage 4 is closed** (`docs/final_report.md` §6.6): 84 jobs, 19.2836 USD of its cap of 30.
- v2-s5-m0: the stage-5 path, its rehearsal on V4 and the frozen predictions of T1–T4 (`docs/final_report.md` §7.1; `docs/decisions.md`, the entries of v2-s5-m0), on branch `v2-s5-m0-frozen-predictions`. m0 computed no metric of a T week.
  - **The user's decisions of 2026-12-09** start stage 5:
    - four milestones: m0 the path, m1 the one evaluation and v1's ticks, m2 the full-customer run and the Kaggle late submissions (two, by the user's decision 1 of 2026-12-14), m3 the report;
    - the advisor's predictions and the descriptions of the result are written before the evaluation (`configs/v2/final_eval.yaml`), as is the Kaggle choice;
    - the caps: stage 5 20 USD, m0 8 USD.

    Phase 1 was approved with two additions: the chain update rehearsed, and a label-free table of the T weeks.
  - **The rehearsal on V4 passed** before any T part. Every output equals its record, the chains' rehearsed updates included. What was named as not comparable bit for bit reproduced within its tolerances: R5's refit gave part C's list, and the DCNv2 arm trained again was within 5.2e-6. The evaluation's code reproduced the records on V4 within 3.9e-16 (28 checks). Its passed row holds the fingerprint `7b84b920…` of `82e8236`.
  - **The frozen predictions** of T1–T4: five orders a week (the blend, LightGBM alone, DCNv2 alone, the pre-ranker's order, RRF), 310 files named with their sha256 in `frozen_predictions.csv` of `states/s5m0-test`. T4's label sets were never read; T1–T3's were read for the samples only.
  - **The label-free table of the T weeks** found no gross break. The inputs drift with the season: more new articles, fewer customers with a history.
  - **The chains' records** (a conflict in the approved design): the reused update code recorded counts and training losses of T1–T3's updates. They are named in `docs/final_report.md` §7.1, stayed unread until m1's evaluation had run, and are reported in §7.2. `chain_r6.csv` and `chain_r12.csv` are now in `results/v2_s5_m0/`.
  - **One rerun**: the first `r-eval` stopped on a bug (it read v1's quoted records as orders). It was fixed in `82e8236` and run again.
  - **The state** `states/s5m0-test`: 2,287 objects, 27,735,202,455 bytes.
  - **Cost**: 37 jobs (one stopped and run again), 2.6171 USD of the cap of 8, against 2.85 realistic and 5.98 worst. Every check passed.
- v2-s5-m1: the one evaluation of T1–T4 (`docs/final_report.md` §7.2; `docs/decisions.md`, "v2-s5-m1: the results"), on branch `v2-s5-m1-evaluation`. The user opened the T weeks with its task. **T1–T4 is used data; the Kaggle submission is the only number on data nobody has looked at.**
  - **What ran** (2026-12-09 UTC, at `82e8236`, nothing in `src/`, `scripts/` or `configs/` changed):
    - v1's ticks T1–T4 on `states/s1m1-v1-after-v4`;
    - a close-only tick at 2020-09-23 that closed T4. This is the one exception to the close-only rule in AGENTS.md: the task and `configs/v2/final_eval.yaml` required T4 closed, and the design reference prevails (`docs/decisions.md`);
    - the evaluation, once, through the gate. Its access row was appended first, with the rehearsal's fingerprint.
  - **Pooled MAP@12 on T1–T4**: the blend 0.041464, LightGBM alone 0.040898, DCNv2 alone 0.039891, v1 0.039163, the pre-ranker's order 0.036718, RRF 0.024735; the upper bound 0.382879. Every order is 14.5–21.4% above its V1–V4 value.
  - **v1 on the v2 runtime**: each tick's own MAP@12 equals the evaluation's exactly, and it is −0.08% against stage 1's record (0.039194). Every acceptance quantity is inside 1.0% of stage 1's.
  - **The predictions**: LightGBM alone over v1 is +4.43%, **above** 2–4%; the blend over LightGBM alone is +1.39%, **inside** 0.5–1.5%.
  - **The descriptions**: "the blend holds" is **true**, and "v2 is above v1" is **true** (+5.88%).
  - **The Kaggle rule of `final_eval.yaml` gave the blend**; the user's decision 1 of 2026-12-14 replaced it by two submissions, the blend and the LightGBM arm alone.
  - **The steps**: the step from v1 to LightGBM held (+4.43% against +4.53% on V1–V4). The step to the blend shrank (+1.39% against +1.71%), most on the new articles. The report's link to m0's label-free table (53.4% of T's queries buy a new article, against 36.6% of V's) is an interpretation, not a finding.
  - **The chains' records of T1–T3** were read after the result table existed and are reported in §7.2, Table 96.
  - **Nothing was reselected, retuned or relocked**, and no job ran twice.
  - **The states**: `states/s5m1-eval` holds the result table, the verdicts, the access row and the job's records (8 objects, 15,884 bytes). v1's ticks grew `states/s1m1-v1-after-v4` to 804 objects and 23,688,189,615 bytes.
  - **Cost**: 6 jobs, 0.9672 USD of the cap of 3, against 0.89 realistic and 1.59 worst.
- v2-s5-m2: the full-customer run of the Kaggle week and the two files of the late submissions (`docs/final_report.md` §7.3; `docs/decisions.md`, the entries of v2-s5-m2), on branch `v2-s5-m2-kaggle`. **No metric of the Kaggle week (K) exists: it has no labels.**
  - **The user's decisions of 2026-12-14**:
    - two late submissions, the blend (v2's Kaggle number is its Private score) and the LightGBM arm alone (a comparison only), no third;
    - the scores are read by `configs/v2/kaggle.yaml` (the Private score; d = first / second − 1 against ±0.01), with the advisor's predictions;
    - the cap of 10 USD;
    - m2's code merged into `main`;
    - the documents reorganised in m3.

    Phase 1 was approved with the rehearsal's rule changed (float noise accepted within 1e-6, 99% of identical Top-12s) and two checks added (R5's rows of K, the round trip of the files).
  - **What ran** (2026-12-13 UTC, 50 jobs at `b9dc16a`): the rehearsal, K's training on T1–T4 (once, by the three locks), 18 shards of 76,222 customers with their DCNv2 parts, and the submission job. No job failed or ran again.
  - **The rehearsal passed, with nothing different from m0**: for the 7,698 T4 buyers of R01 and R02, every input and output equals m0's frozen files of T4 bit for bit.
  - **R5's check in K01 passed**: every customer with factors has R5 rows, and 1,000 sampled scores are within 1.01e-7.
  - **The two files** `submission_v2_blend.csv` and `submission_v2_lightgbm.csv`, 1,371,980 rows each, passed every structural check and the round trip. They are in `states/s5m2-kaggle/submission/`, with their sha256 in `results/v2_s5_m2/submission_files_submission.csv`.
  - **The label-free table of K**: the Top-12s hold fewer new articles than T4's (0.304 against 0.390 for the blend), and the two files share 10.45 of 12 articles a customer.
  - **T4's label sets** were read twice, for K's samples only, each read recorded first.
  - **A breach of the rule for the files**: copying m2's records began to copy the two files to the laptop. It was stopped by hand; two partial copies stayed in `artifacts/v2_cloud/states/s5m2-kaggle/submission/` (ignored by git). They were removed on 2026-12-15, by the user's decision and as a one-time exception to AGENTS.md §3.4. `infra/operate.sh v2-download-records` now excludes the folder `submission/`.
  - **The state** `states/s5m2-kaggle`: 7,776 objects, 100,519,034,449 bytes.
  - **Cost**: 50 jobs, 4.4410 USD of the cap of 10, against 4.94 realistic and 8.56 worst. The submission job came 0.0011 USD above its own part's worst case.

- v2-s5-m3: the depth-1,500 follow-up (`docs/final_report.md` §7.4; `docs/proposal.md` §5.16; `docs/decisions.md`, the entries of v2-s5-m3), on branch `v2-s5-m3-depth`. **Added after the T weeks were opened; one configuration; reported only.** Nothing was reselected, retuned or relocked.
  - **The user's decisions of 2026-12-15**: no third Kaggle submission; m3 is this experiment, m4 the Kaggle verdict, the costs against the bill and the close of stage 5; stage 6 MLOps for v2, stage 7 the documents; one added evaluation on T1–T4's labels, of a configuration that is not the lock. Phase 1 was approved as designed on 2026-12-16, with the cap raised to 10 USD.
  - **The question**: had the pre-ranker's lock said depth 1,500 instead of 800, would the LightGBM arm (S2-f1 at 600 trees) be higher? The control is the record: 0.034208, 0.034068 and 0.034043 on V1–V4 (seeds 42, 43, 44), 0.040898 on T1–T4 (seed 42).
  - **The control check passed bit for bit**: m3's code at 800 reproduced V4's table, samples, pre-ranker, panel, wide table and S2-f1's model, and V4's sum of AP@12 with a difference of 0.
  - **By the readings, depth 1,500 has no detectable effect**: +0.139% on V1–V4 (the mean of three seeds, 0.034154) and +0.284% on T1–T4 (0.041014), both higher in all four weeks and below the seed spread of 0.481%.
  - **The predictions**: both pooled ranges held. The new-article predictions (+1% to +3%) were wrong: −0.66% on V, +0.09% on T, although the pre-ranker's new-article Recall@300 rose 8.2–8.5%. Fewer than 1% of the Top-12 rows come from beyond depth 800.
  - **The cost of depth**: on V1–V4 the pre-ranking steps cost 1.64 times as much at 1,500, 0.037 USD a week more (`results/v2_s5_m3/depth_costs.csv`).
  - **Three bugs of the new code, fixed and run again** (`docs/decisions.md`, 2026-12-17): the copy of a source's record (the control check moved to `states/s5m3-depth-control-2`), the naming of a control-state folder, and the evaluation's joins, which passed the memory line after its tables were written. The rerun of `eval-V` reproduced them row for row. `eval-T` ran once; m3's T door now refuses another.
  - **Cost**: 43 jobs (3 failed), 4.4038 USD of the cap of 10, against 5.17 realistic and 7.76 worst.

- v2-s5-m4: the Kaggle verdict, the computed costs against the bill, the bucket's states and the close of stage 5 (`docs/final_report.md` §7.3, §7.5, §9; `docs/proposal.md` §5.17; `docs/decisions.md`, the entries of v2-s5-m4), on branch `v2-s5-m4-close`. **No cloud job ran.** The code is `hmrec.stage5_close` and `scripts/v2_stage5_close.py` (`2d3a1a6`); the tables are `results/v2_s5_m4/`.
  - **The verdict** (`scripts/v2_kaggle_verdict.py`, unchanged, by `configs/v2/kaggle.yaml`):
    - the blend's Private score 0.03714 is **above v1's 0.03600 on the Kaggle week** (+3.17%);
    - it **cannot be told apart from the LightGBM arm's 0.03700** (+0.38%);
    - both of the advisor's predictions are inside their ranges;
    - on the unseen week the step from v1 holds and the blend's step over the LightGBM arm does not; on T1–T4 and V1–V4 both held.
  - **The position**: 3 of the 2,954 teams of the final private leaderboard, found among the scores v1 recorded, as v1's position was. **A late submission, not an official rank.**
  - **The bill** (the user's export of the project from 2026-12-01, read outside the repository; Australian dollars, the user's answer):
    - the C4 and N1 machines' billed hours equal the jobs' hours;
    - at 1.506433 AUD per USD, derived from the export, their SKUs charge the list prices the computed cost used, the C4 training SKU included;
    - **the T4 has no row in the export**;
    - 14.41 AUD (9.57 USD) of the period's bill was never computed: the image registry, the buckets' storage and operations, the jobs' boot disks, network and a Colab runtime;
    - a plan should add about 5% for the disks and operations, plus the storage at rest.
  - **The bucket** (`v2-state-size` state by state, `v2-bucket-size` to its end): 357,181,041,392 bytes, about 6.65 USD a month. **12 states, 141.50 GiB, are read by nothing any more**; nothing was deleted.
  - **Stage 5 closed**: 136 jobs, 12.4291 USD of its cap of 20, against 13.85 realistic and 23.89 worst. Stage 6 starts from K's models and the full-customer prediction set in `states/s5m2-kaggle`.
- v2-s6-m0: the design of MLOps for v2 (`docs/mlops_v2.md`) and the trial of the orchestrator, Vertex AI Pipelines (`docs/final_report.md` §10.1): every point of the trial held. 30 custom jobs, 0.3336 USD computed of the cap of 1.5. Merged into `main` at `5132df4` (no tag); the trial's two states were deleted on the user's word, each listed first in `results/v2_s6_m0/`.
- v2-s6-m1: the tick as a pipeline, rehearsed in buyers mode on T4 (`docs/final_report.md` §10.2; `docs/decisions.md`, the entries of 2026-12-18), on branch `v2-s6-m1-tick`.
  - **Every rule of `docs/mlops_v2.md` §14.1 held**: the T4 week's 17 compared items equal stage 5 m0's by sha256; T4's AP@12 sums of every order, DCNv2 and the blend included, equal `final_eval_t.csv` with relative difference 0.0; T4's samples equal `states/s5m2-kaggle`'s by sha256; both chains' updates on T4 have the records' parent and rows and meet the label-free rule on K01's panel.
  - **The resume**: a failure injected inside `o5-shard` (after its candidate and week steps) was resumed by a second run that skipped 9 finished tasks and 13 finished steps by their records and published the rehearsal release `2020-09-16-a3`; its ten checks passed.
  - **The probe**: a fourth C4 job waits for the quota, so `loop.parallelism` is 4.
  - **T4's labels** were read only by the close-only tick at K (c2-evaluate and c3-samples, once each, through stage 6's door `hmrec.eval.s6_close_labels`, recorded first).
  - **Added by the user's decisions**: the supersede command (`docs/mlops_v2.md` §6.3) and rule 8, one writer per object (§2, §6.6; the tick checked on paper for both modes). Three attempts failed on bugs of the tick's code; each was fixed and superseded (the T4 tick's attempts 1 and 2 on the user's word, K's attempt 1 on the user's standing word).
  - **Cost**: 57 custom jobs (7 pipeline runs), 1.1176 USD computed, 2.5183 USD counting each job from its creation, of the cap of 3; the plan was 1.3290 realistic and 1.9334 worst. Stage 6 so far: 1.4512 USD of its cap of 20.
- v2-s6-m2: the two full-customer ticks started by the scheduler, the releases, the service (`docs/final_report.md` §10.3; `docs/decisions.md`, the entries of 2026-12-19 to 2026-12-22), on branch `v2-s6-m2-ticks`.
  - **Both ticks ran for all 1,371,980 customers in 18 shards** and published their releases, `2020-09-16-a1` and `2020-09-23-a1` (the current one); both serve the blend. The K tick was started by its schedule, cancelled at `c3-samples`' limit of 60 minutes, and finished by one resumed hand run. A full-customer tick costs 4.14 USD and takes 2 h 9 min.
  - **Every comparison of `docs/mlops_v2.md` §14.2 passed**, two of them by rules corrected after a result (full-k after the smoke, the check of §7 for `seq_dot` after the pipeline's result); the rows that failed under a first rule stay recorded as failed.
  - **The service of v2 answers from the published release**: 100 known customers and 5 unknown ids, every answer as expected. Its first start was refused for one permission, which the user granted.
  - **A second training of the same week changes 4.3% of the lists of each arm**, most of them in the order only, and every difference that was traced comes from R12's update.
  - **T4's labels** were read by the smoke's and the pipeline's K ticks and by the check of §7, each read allowed by the user and recorded first. No further read is allowed without the user's word.
  - **Retention** listed the closed T4 week (3,852 files, 83.63 GiB) and deleted nothing. The MLflow view holds stage 6's ticks and releases.
  - **Cost**: 179 custom jobs in and beside 6 pipeline runs, 11.7094 USD computed, 17.1503 USD counting each job from its creation, of the cap of 16 (computed); the plan was 11.9557 realistic and 17.8585 worst. Stage 6 so far: 13.1606 USD of its cap of 20.
- v2-s6-m3: the tick fixed, its monitoring completed, R12's reproducibility (`docs/final_report.md` §10.4; `docs/decisions.md`, the entries of 2026-12-22), on branch `v2-s6-m3-tick-fixes`.
  - **R12's update now gives the same model twice**: under torch's deterministic algorithms two updates have equal tensors, at 1.07 times the training time, and V4's MAP@12 of the served order is 0.011% above the record. The user's three conditions hold, so later ticks use the setting. Over three updates made as before, that MAP@12 spreads by 0.012%, against 0.48% of LightGBM's seed noise.
  - **`c3-samples` at full size takes 7 minutes instead of an hour**: 79.14 GB moved in 421.2 s, every file equal to the K tick's. Its time limit is 29 minutes.
  - **The rankers' four score sources are monitored** (`docs/mlops_v2.md` §12.4): their update, the distribution of their score, its strength a week late, their share of the rankers' gain. The limits were computed once from the kept weeks by the user's formula (`configs/v2/score_source_limits.yaml`). A flag of the first two writes an alert line of its own, `score_source_flag`.
  - **m1's and m2's ticks had applied no history rule**, so no flag could have been raised; they apply now. Three gaps of the degraded path are closed, with a new short task `o4-ready`. Every table is traced to its checkpoint (`docs/mlops_v2.md` §8.4).
  - **The smoke ran again from the final images** (`image-v2-s6-m3-2`): both ticks by their schedules, all 62 judged rows of its six comparisons passed, and all 23 tasks of each tick left log lines. One signal was flagged, on R4's score at K, and nothing was broken: the smoke's customers had all just bought (`docs/mlops_v2.md` §12.4).
  - **m2's two releases can be read by m3's code**, and the live service answered its check: 105 of 105 answers as expected, in 149.5 s instead of 22 min 23 s. At 0.80 questions a second drill 5 can observe a pointer move about 48 times a poll period (derived).
  - **Labels**: F1–F4 and V1–V4 once each for the history, V4 twice for R12's repeats, and T4 by the two K ticks (five reads each) and once by `c3-check`, each recorded first. No label of T1–T3 was read.
  - **Cost**: 89 custom jobs (69 of them tasks of 3 pipeline runs), 3.8829 USD computed (0.09 of it the runs' fees), 6.0179 USD counting each job from its creation, of m3's cap of 9; 1.091 GPU hours and 3.677 CPU hours. Stage 6 so far 17.0435 USD of its cap of 26.
- v2-s6-m4: the alert policies, the nine drills, the lists and the close of stage 6 (`docs/final_report.md` §10.5, §10.6; `docs/decisions.md`, the entries of 2026-12-23), on branch `v2-s6-m4-drills`. **It changed no code of the tick**: every run and every command of the tick ran from m3's final images.
  - **Ten alert policies exist**, five of them m4's: a degraded release, a refused publish, a tick dearer than its worst case, a score source outside its limits, a failed run. Every kind of alert was provoked on purpose, and each opened its incident, 10 to 52 s after its line.
  - **Every drill passed every one of its committed rows**, drill 5 on its third try and drill 2's second form on its second:
    - a release whose parts do not agree is refused by the check made for it (3, 4, 9a), and a tick that cost too much is reported and published;
    - without DCNv2 every customer gets the LightGBM list (15 files equal the smoke's LightGBM arm, and the service named it in all 105 answers);
    - a rollback and a roll forward between two releases of 1,371,980 customers failed none of 485 questions (5);
    - a withdrawn week's two chains, made again, are equal in every tensor (7);
    - a week cut after its second day is refused and nothing of it kept (1); a task killed at its limit leaves its line, its record and the run's entry, and the next run finishes the tick (8);
    - a signal that is low for the third week in a row alerts, once (6).
  - **What the drills found**: a stale checkpoint of R12 is seen only from four weekly updates back on (9b); a cancelled run tells nobody. Neither was changed in m4. The first is what v2-s6-m5 closed (below); the second stays a stated limit (the user's decision of 2026-12-24).
  - **The runbook** is `docs/mlops_v2.md` §12.7: one row per alert and per operation, with its commands and the drill that exercised it.
  - **The lists** (`results/v2_s6_m4/`): every state, image and cloud resource, and a proposed keep set of 12.84 GiB of the bucket's 676.42. Nothing was deleted.
  - **The emails**: the user checked them against the 25 incidents, policy by policy (2026-12-24): emails of all nine policies arrived, and the counts are in order.
  - **The records of the drills** that the judges read are in `results/v2_s6_m4/state_records/`.
  - **Labels**: none was read. Drill 7 read T4's purchases for the two chains' updates, recorded first.
  - **Cost**: 123 custom jobs in and beside 9 pipeline runs, 2.4005 USD computed, 4.6312 USD counting each job from its creation, of m4's cap of 6; the plan was 2.4866 realistic and 3.6812 worst. **Stage 6: 478 jobs, 19.4440 USD of its cap of 26.**
  - Merged into `main` on 2026-12-24 (fast-forward, no tag), without the bill.
- v2-s6-m5: a chain's checkpoint is checked by what it says of itself (`docs/final_report.md` §10.7; `docs/decisions.md`, the entries of v2-s6-m5 of 2026-12-24), on branch `v2-s6-m5-chain-weeks`.
  - **Two checks** (`docs/mlops_v2.md` §8.5): every task that opens a chain's checkpoint asks the file which week it was trained on, and an update that changed no tensor is not committed. A checkpoint that fails one of them stops the tick, and no release is made with it.
  - **The smoke from m5's images equals m3's**: two ticks for 68,984 customers, both releases with 14 checks of 14; every tensor of both chains' updates and every file that a CPU makes are equal to m3's; DCNv2, trained on a GPU, differs as it does between m3's own two runs. The new check of an update's tensors costs about a second.
  - **Drill 10**: the parent's file under the update's name, the one file that no signal sees, stopped the K tick 7.1 minutes after its start, for 0.0385 USD. Nothing was computed from it, nothing was published, and both policies opened their incidents. Every row passed on the first try.
  - **Labels**: the K tick of the smoke read T4's as m3's did, each read recorded first. Nothing else read one.
  - **Not shown**: a full-customer tick by m5's images; a wrong file of R6, a wrong parent, a wrong file of the bootstrap and an update that trained nothing are shown by tests only.
  - **Cost**: 55 custom jobs in and beside 3 pipeline runs, 1.5755 USD computed, 2.7603 USD counting each job from its creation, of m5's cap of 4; the plan was 1.6425 realistic and 2.4188 worst. **Stage 6: 533 jobs, 21.0196 USD of its cap of 26.**
  - **The bill of stage 6's days** (`docs/final_report.md` §9, Table 7; the user's export for 2026-12-17 to 2026-12-23): 40.7 AUD, 27.04 USD at the rate it gives (1.505317 AUD per USD), against 21.02 USD computed.
    - A pipeline task is billed from its start to its end, as it is computed. Three jobs cancelled by hand are not billed.
    - The T4 has no row, for the second time.
    - 8.24 USD were never in a computed cost: the images, the buckets' storage and operations, boot disks, network. The operations and boot disks were 11.1% of the billed machines, against 5.1% to the end of stage 5: a plan adds that.
  - Merged into `main` on 2026-12-25 (fast-forward, no tag).

- **Compute and cost** (the user's decision of 2026-12-04): `docs/final_report.md` §9 holds every milestone's jobs, hours, computed cost and plan, and the two bills against them (Tables 5 and 7). To the end of stage 5: 381 jobs, 65.1472 USD of the budget of 100 USD; with stage 6, 914 jobs and 86.1668 USD.

## Waits for the user

- **The word for the clean-up**: the user's own message that the lists with the reported sha256 may be deleted (decision 5 of 2026-12-25). With it, three things to decide or run:
  - whether `chains/` of the T4 work state stays too: the R6 and R12 checkpoints of the T4 release, 70 MB, of which every copy is on the delete list (`docs/decisions.md`, 2026-12-26, the last entry). The lists are as the user decided them until then;
  - whether the pipeline's own retention command deletes the T4 week's shards as its first real deletion (`results/v2_s7_m0/retention.csv`; the list covers them either way);
  - the read-only commands that the operator may not run: the bucket's soft-delete setting, and the project's other kinds of resource (`infra/README.md` §9). `infra/delete_images.sh` is the user's to run, near the end of phase 2.
- **Until then** the v2 bucket costs about 14.14 USD a month and the images about 17.25; afterwards 0.26 and at most 1.12 (`results/v2_s7_m0/storage_plan.csv`).
- **The documents of stage 7** (the reorganisation recorded on 2026-12-14) start on the user's task (the user's decision 2 of 2026-12-15).
- **The T4's charge**: neither billing export (2026-12-17, 2026-12-25) has a row for it, although both bill the GPU jobs' N1 hosts. It is 27.43 hours, 11.04 USD computed (derived). Another view of the bill would settle it.
- **Nothing is resubmitted to Kaggle**: no third submission (the user's decision of 2026-12-15).
- **The evaluation is not run again** without the user's word. Its result table exists, so the gate refuses a second run in any case. The same holds for m3's added evaluation of T1–T4: its values table exists, so m3's T door refuses another.

## What exists in the cloud

- **The v2 bucket** (measured on 2026-12-17 in v2-s5-m4: every state with `v2-state-size`, 01:59–02:01 UTC, and `v2-bucket-size` to its end, 02:01–02:33 UTC: `states/` 354,641,684,288 bytes, `scratch/` 0, `inputs/` 2,539,357,104). Each state's size and what still reads it are in `results/v2_s5_m4/bucket_states.csv` and `docs/final_report.md` §9, Table 6:
  - `inputs/`: the copy of v2-s1-m0; since v2-s1-m1, `v1_r6_chain/835ef201ee4d/D1.pt`–`D3.pt` (3 × 35,172,845 bytes); since v2-s2-m0, `v2_article_departments/` (352,685 bytes);
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: the finished benchmark records of v2-s1-m0;
  - `states/s1m1-v1-baseline/`: part A of v2-s1-m1; closed for T1 by the close-only tick, so it takes no later tick;
  - `states/s1m1-v1-after-v4/`: the copy of part A after V4. In v2-s5-m1, v1's ticks T1–T4 continued it, and a close-only tick closed T4; its pointer names T4's prediction set (804 objects, 23,688,189,615 bytes, `v2-state-size` on 2026-12-10);
  - `states/s1m1-d-recall/`: parts B and C of v2-s1-m1;
  - `states/s2m0-recall/`: the stage-2 state (442 objects, 13,702,821,485 bytes, `v2-state-size` on 2026-12-04, after part A): v1's frozen files, R1 at 300, v1's R6 vectors and files at 700, the defaults and selected configurations of R7–R11, since v2-s2-m1 v2's R6 for D1–D4, since v2-s2-m2 R12 for D1–D4, and since v2-s2-m3 v2's R6 at 1,000 (`r6_twotower.v2_1000`). It is what v2-s2-m3 builds the union from;
  - `states/s2m3-candidates/`: the frozen candidates of v2-s2-m3 (1,870 objects, 10,123,722,287 bytes, `v2-state-size` on 2026-12-06): the six channels of the lock at their locked quotas for D1–D4 (copied) and F1–F4, V1–V4 (generated), one part per chunk of 5,000 queries; the query lists; R6's chain models of D4–V3 and its vectors of F1–V4; R5's factors of F1–V4; the tables. It is what stage 3 reads;
  - `states/s3m0-prerank/`: stage 3's state (536 objects, 29,743,014,055 bytes, `v2-state-size` on 2026-12-06): the F1–F4 tables, every sample, and the sources v2-s3-m0 added. It is what m1 and m2 read;
  - `states/s3m1-search/`: m1's and m2's state (1,129 objects, 7,902,585,521 bytes, `v2-state-size` on 2026-12-07): every run's models and records; the final scores of every candidate of F1–F4 of LightGBM's and the COLD-MLP's final configurations and of run A; the lock's models (`m2-depth800-A`) and the top-300 panels of F1–F4 (`m2-panels`);
  - `states/s4m0-ranking/`: stage 4's state (835 objects, 29,243,595,312 bytes, `v2-state-size` on 2026-12-07). It holds:
    - R12's chain over F4–V3;
    - the V weeks' pre-ranking tables at depth 800 and the pre-ranker's samples;
    - F4's outputs of the check;
    - the pre-ranker's models of F4 and V1–V4 (`prerank_search/m0-models/`) and the panels of V1–V4 (`m0-panels/`);
    - the ranker's wide table of the eight panels (`ranking/{week}/wide/`) and its samples (`ranking/{week}/samples/`).

    It is what m1 reads;
  - `states/s4m1-lgb/`: m1's state (708 objects, 1,896,277,641 bytes, `v2-state-size` on 2026-12-09): every run's models and records; the final job's scores of every V1–V4 panel row for the reference and the selected configuration (`ranking_search/final-reference/`, `final-final/`). It is what m3's blend reads;
  - `states/s4m3-final/`: m3's state (1,026 objects, 3,990,438,783 bytes, `v2-state-size` on 2026-12-09): the added DCNv2 runs' models and kept scores, the LightGBM runs' models (the diagnostic runs and S2-f1's seeds 43 and 44), the lock's re-scored arms (`ranking_final/lock-lgb/`, `lock-dcn/`) and the served Top-12 of V1–V4 (`ranking_final/lock-blend/`), and the tables. It is what stage 5 reads;
  - `states/s5m0-test/`: v2-s5-m0's state (2,287 objects, 27,735,202,455 bytes, `v2-state-size` on 2026-12-09). It holds the rehearsal's outputs on V4, the chains of R6 and R12 over V4–T3, and for T1–T4 the candidates, the pre-ranking tables, the panels, the wide tables and the arms' models and kept scores. The frozen predictions are in `final_test/top12-{order}/{week}/`, named by `frozen_predictions.csv`. m1's evaluation read it without writing it;
  - `states/s5m1-eval/`: v2-s5-m1's state (8 objects, 15,884 bytes), holding the evaluation's result table `final_eval_t.csv`, its verdicts, the gate's access row and the job's records;
  - `states/s5m2-kaggle/`: v2-s5-m2's state (7,776 objects, 100,519,034,449 bytes, `v2-state-size` on 2026-12-14). It holds the rehearsal's shards R01 and R02, K's models (the chains' updates on T4, R5's fit, the pre-ranker, S2-f1 and C), T4's samples, the 18 shards' candidates, tables, panels, wide tables, scores and Top-12s, and **the two files in `submission/`**;
  - `states/s5m3-depth/`: v2-s5-m3's state (1,856 objects, 63,397,900,927 bytes, `v2-state-size` on 2026-12-17). It holds the V and T weeks' pre-ranking tables and samples at depth 1,500, the pre-ranker's models and panels at 1,500 of V1–V4 and T1–T4, the panels of F1–F4 at 1,500 and F4's reuse check, the wide tables and samples of the twelve panels, S2-f1's models and kept scores (three seeds on V, one on T), and the evaluation's tables;
  - `states/s5m3-depth-control-2/`: m3's control check at 800 for V4 (147 objects, 4,538,794,088 bytes);
  - `states/s5m3-depth-control/`: the first control attempt, never written again (28 objects, 164,021,358 bytes: three incomplete copies of V4's sources);
  - `states/s4m2-dcn/`: m2's state (2,418 objects, 11,586,359,252 bytes, `v2-state-size` on 2026-12-09 after phase B): the unit parts' records, unit-gpu's model and V1 scores, the ref parts' models (seeds 42, 43, 44 for V1–V4) and their scores after epoch 5, S2-f1's scores at 600 trees (`ranking_dcn/S2-f1-600/`), the gate's tables; phase B's models, vocabularies and last-epoch scores of every candidate's seeds (`ranking_dcn_search/`) and its tables (`results/dcn_search_*`);
  - `scratch/s2m3-ceiling/` was deleted on 2026-12-06, after its 39 tables were found byte-identical to `results/v2_s2_m3/` and its 68 records were copied there (`docs/decisions.md`, "v2-s2-m3: the ceiling's scratch state deleted");
  - `scratch/smoke/`: two empty objects left by the smoke test of v2-s1-m0.
  - the trial's states of v2-s6-m0 were deleted on 2026-12-18 (the user's word), each listed first in `results/v2_s6_m0/deleted_state_*.csv`;
  - **m1's states** (`v2-state-size`, 2026-12-18 11:30 UTC): `states/s6m1-rehearsal/`, the pipeline's state (224 objects, 126,207 bytes: the pointer, the rehearsal release `2020-09-16-a3`, the attempts and their records, the tables); `states/s6m1-rehearsal-boot/`, the bootstrap (247 objects, 7,985,535,489 bytes); the work states `states/s6m1-rehearsal-20200916-a3/` (411 objects, 5,153,627,289 bytes: the T4 week) and `states/s6m1-rehearsal-20200923-a2/` (74 objects, 438,447,920 bytes: T4's close); the superseded attempts' work states `-20200916-a1` (empty), `-20200916-a2` (16 objects, 240,289,991 bytes) and `-20200923-a1` (7 objects, 171,147,585 bytes); and `scratch/s6m1-probe/` (15 objects, 2,156 bytes);
  - **m2's states** (`v2-state-size`, 2026-12-21 UTC; 228,353,706,717 bytes in all, about 4.25 USD a month): `states/s6m2-pipeline/`, the pipeline's state, which the service of v2 mounts (536 objects, 311,482,164 bytes); its bootstrap `-boot` (7,929,533,613 bytes); the work states `-20200916-a1` (T4, 7,096 objects, 90,650,032,020 bytes) and `-20200923-a1` (K, 7,422 objects, 95,152,383,395 bytes); the check's `-check` (4,886,424,935 bytes); and the same five of `states/s6m2-smoke` (29,423,850,590 bytes);
  - **m3's states** (`v2-state-size`, 2026-12-22; 75,817,617,257 bytes in all, about 1.41 USD a month): `states/s6m3-releases/`, m2's two releases read with m3's code (6 objects, 893 bytes); `states/s6m3-move/`, part F: the buyers' view moved at full size (278 objects, 4,376,875,719 bytes); `states/s6m3-history/`, part D: the signals of the kept weeks (17 objects, 42,937 bytes); `states/s6m3-r12/`, part C3: the control, the comparisons, decision 4 (87 objects, 52,001 bytes); `states/s6m3-r12-kept/`, C3: V4 with the kept checkpoint (the control) (236 objects, 4,544,301,283 bytes); `states/s6m3-r12-today1/`, C3: V4 with the update made again as before, 1 (241 objects, 4,544,382,576 bytes); `states/s6m3-r12-today2/`, the same, 2 (241 objects, 4,544,413,109 bytes); `states/s6m3-r12-today3/`, the same, 3 (241 objects, 4,544,388,846 bytes); `states/s6m3-r12-det1/`, C3: V4 with the update made under the setting (241 objects, 4,544,376,238 bytes); `states/s6m3-r12-det2/`, C3: the second update under the setting (its checkpoint only) (12 objects, 35,288,602 bytes); `states/s6m3-smoke/`, the smoke's pipeline state: two rehearsal releases, records, tables (309 objects, 17,973,514 bytes); `states/s6m3-smoke-boot/`, its bootstrap (261 objects, 8,227,781,231 bytes); `states/s6m3-smoke-20200916-a1/`, the work state of its T4 tick (926 objects, 5,874,316,794 bytes); `states/s6m3-smoke-20200923-a1/`, the work state of its K tick (1,242 objects, 10,715,617,409 bytes); `states/s6m3-smoke-check/`, its check of §7 (276 objects, 4,886,428,061 bytes); `states/s6m3-smoke2/`, the copy of the smoke's state (C4) (262 objects, 17,918,069 bytes); `states/s6m3-smoke2-boot/`, the copy's bootstrap (227 objects, 8,227,781,231 bytes); `states/s6m3-smoke2-20200923-a1/`, the work state of the copy's K tick (1,242 objects, 10,715,678,744 bytes);
  - **m4's drill states**, `states/s6m4-drill-<n>` with their bootstraps and work states: 41 folders, 8,190 objects, 50,960,455,052 bytes in all, about 0.95 USD a month (`results/v2_s6_m4/bucket_states.csv`, one row a folder);
  - **m5's states**: `states/s6m5-smoke` with its bootstrap and its two work states (23.13 GiB), and `states/s6m5-drill-10` with its work state and its bootstrap (7.53 GiB), about 0.61 USD a month in all (`results/v2_s6_m5/bucket_states.csv`);
  - `pipelines/`: the pipeline root of the trial's, m1's, m2's, m3's, m4's and m5's runs, one folder per state (`configs/v2/orchestrator_trial.yaml`, `configs/v2/tick.yaml`, `configs/v2/quota_probe.yaml`); 266 objects, 7,333 bytes on 2026-12-25 (`results/v2_s7_m0/folders.csv`). They stay (`docs/mlops_v2.md` §13.2).
- **The images**: the pipeline and GPU images of the tags `image-v2-s1-m2`, `-3`, `-4`, `image-v2-s2-m0`, `image-v2-s2-m1`, `image-v2-s2-m2`, `image-v2-s2-m3`, `-2`, `-3`, `-4`, `image-v2-s3-m0`, `-2`, `image-v2-s3-m1`, `-2`, `-3`, `-4`, `image-v2-s3-m2` and `-2`, `image-v2-s4-m0`, `-2` and `-3`, `image-v2-s4-m1`, `image-v2-s4-m2`, `-2` and `-3`, `image-v2-s4-m3` and `-2`, `image-v2-s5-m0` and `-2`, `image-v2-s5-m2`, `image-v2-s5-m3`, `-2`, `-3`, `-4` and `-5`, `image-v2-s6-m0-1` and `-2`, `image-v2-s6-m1-1` to `-6`, `image-v2-s6-m2-1` to `-4` (from m2 on also the service image of v2), `image-v2-s6-m3-1` and `-2` (`-2` ran m4's drills), `image-v2-s6-m4-1` (drill 9b's scan and agreement), `image-v2-s6-m5-1` (the smoke with the two checks, drill 10), and the pipeline image of `image-v2-s1-m2-2`, in the image repository.
- **The BigQuery dataset**: 14 external tables: `transactions`, `articles`, `customers` and `bench_v1_features`, eight of m2's read-only checks (`s6m2_check7_t4_*`, `s6m2_k_top12_blend`, `s6m2_k_r1_s01`), and two of m3's (`s6m3_table_t4_s01`, `s6m3_table_k_s01`).
- **The service of v2** (Cloud Run, private, no minimum instance, so it costs nothing at rest): serving since 2026-12-22 from `image-v2-s6-m2-1`'s service image, by its digest. It mounts `states/s6m2-pipeline` read-only and answers from the release the pointer names, now `2020-09-23-a1`. A call without a token is refused. v1's demo is unchanged.
- **The drill service of v2** (Cloud Run, private, no minimum instance), from m3's service image. It mounts the state of the last drill that used it, `states/s6m4-drill-2-r3`, scaled to zero. It goes with the clean-up, before the images: it runs one of the 108 that go.
- **Alert policies**: ten, each with the one email channel (`results/v2_s6_m4/policies_2026-12-23.csv`).
- **Stage 6's accounts and roles**: a service account for pipeline runs, two custom roles, and the grant of the token-creator role on the pipeline account to Vertex AI's service agent and the service's runtime account with two read-only bindings on the v2 bucket, the objects and the folder names below `states/s6` (`infra/setup.sh` section 11). **No pipeline schedule exists**: the trial's, m2's four and m3's two were deleted after their runs, and m4 and m5 made none.
- **No job is running.** The computed cost of v2 so far: 914 jobs, 86.1668 USD of the budget of 100 USD (the sum of the `jobs.csv` tables, `docs/final_report.md` §9).
- **At rest**:
  - **the bucket's storage**, about 6.65 USD a month: 332.65 GiB (357,181,041,392 bytes, measured on 2026-12-17) × 0.020 USD per GiB-month (the price in `infra/README.md`). Of it, 95.17 GiB are still read (a lock or K's path), 93.62 GiB are `states/s5m2-kaggle`, which stage 6 starts from, and 141.50 GiB nothing reads any more. With stage 6's states the bucket holds 707.08 GiB, about 14.14 USD a month (measured on 2026-12-24, `results/v2_s6_m5/bucket_states.csv`);
  - **the images** in Artifact Registry, billed 0.1001 USD per GiB-month (derived from the second billing export, `docs/final_report.md` §9, Table 7): 34.7 GiB-months from 2026-12-17 to 2026-12-23, 153.671 GiB on average;
  - the tables, the account and the custom role cost nothing.

## Open questions

- The machine type of each later stage: `c4-highcpu-16` is provisional (`docs/proposal.md` §6).
- Decided on 2026-12-06 and 2026-12-07 (`docs/proposal.md` §5.7–§5.9): the cheap features of the pre-ranker, the depth rule, the feature sources, and the pre-ranker itself (the lock).
- Decided on 2026-12-07 (`docs/proposal.md` §5.10): how the V weeks get their panels, and the ranker's arms and blend. The T weeks get their panels the same way in the final stage.
- Decided on 2026-12-09 (`docs/proposal.md` §5.10, §5.12): DCNv2 is searched in phase B over the compact grid and two structure experiments, and m3 judges the blend on the mean of three seeds.
- Decided on 2026-12-09 (`docs/proposal.md` §4, §5.12): DCNv2 trains and scores on the T4.
- Decided on 2026-12-09 by m3's registered rule (`docs/proposal.md` §5.13): the blend of S2-f1 at 600 trees and C serves; LightGBM alone is the alternative the final test also reports.
- Decided by v2-s4-m1's S2b: the LightGBM ranker reads raw upstream scores (the z-scores were +0.38%, below the margin). The z-score of `prerank_score` was not tested (`docs/final_report.md` §8).
- Decided on 2026-12-15 (the user's decision 2): the weekly pipeline and the service of v1 move to v2, in stage 6. Its design is `docs/mlops_v2.md` (approved on 2026-12-17); the orchestrator is Vertex AI Pipelines, whose trial held (`docs/final_report.md` §10.1).
- Answered by m1's probe: a fourth C4 job waits for the region's quota.
- Decided on 2026-12-22 by the rule fixed that day: R12's update runs under torch's deterministic algorithms in later ticks (`docs/mlops_v2.md` §12.5).
