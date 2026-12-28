# hm-recsys v2 — design

> **Status: a plan.** Written on 2026-12-01 at the start of v2 (milestone v2-s0-m0); brought up to date on 2026-12-01 with phase 1 of v2-s1-m0 (§7 written, §3, §5 and §8 changed), on 2026-12-02 with its measurements (§7), on 2026-12-02 with phase 1 of v2-s1-m1 (§3, §4, §5, §7.2, §8), on 2026-12-02 with its runs (§5.1, §8), on 2026-12-02 with phase 1 of v2-s1-m2 (§4, §5, §7.8, §8), on 2026-12-03 with the results of v2-s1-m2 (§4, §5.2, §6, §7.8, §8), on 2026-12-03 with phase 1 of v2-s2-m0 (§3, §4, §5, §5.3, §6, §7.7, §7.8, §8), on 2026-12-03 with the results of v2-s2-m0 (§5.3), on 2026-12-03 with phase 1 of v2-s2-m1 (§3, §4, §5, §5.4, §7.7, §7.8, §8), on 2026-12-03 with the results of v2-s2-m1 (§3, §4, §5.4, §8), on 2026-12-04 with phase 1 of v2-s2-m2 and the user's decision on compute (§3, §4, §5.5, §6, §7.7, §8), on 2026-12-04 with the results of v2-s2-m2 (§5.5, §8), on 2026-12-04 with phase 1 of v2-s2-m3 (§3, §5.6), on 2026-12-06 with the close of v2-s2-m3 (§5.6, §6), on 2026-12-06 with the plan of stage 3 and phase 1 of v2-s3-m0 (§3, §5, §5.7, §6), on 2026-12-06 with the results of v2-s3-m0 (§5.7), on 2026-12-07 with v2-s3-m1 and v2-s3-m2 (§5.8, §5.9, §6), on 2026-12-08 with the start of stage 4 and phase 1 of v2-s4-m0 (§1, §3, §5, §5.10, §6, §8), on 2026-12-08 with the results of v2-s4-m0 (§5.10), on 2026-12-08 with phase 1 of v2-s4-m1 and its review (§4, §5.11, §6, §8), on 2026-12-09 with the results of v2-s4-m1 (§5.11, §6), on 2026-12-09 with phase 1 of v2-s4-m2 (§4, §5.10, §5.12, §6, §8), on 2026-12-09 with the results of its phase A (§5.12), on 2026-12-09 with phase 1 of its phase B (§5.10, §5.12, §6, §8), on 2026-12-09 with the results of phase B (§5.12, §8), on 2026-12-09 with phase 1 of v2-s4-m3 (§5, §5.13, §6, §8), on 2026-12-09 with its results and the close of stage 4 (§5, §5.13, §6, §8), on 2026-12-09 with the start of stage 5 and phase 1 of v2-s5-m0 (§5, §5.14, §6, §8), on 2026-12-10 with m0's results (§5, §5.14, §8), on 2026-12-10 with m1's results (§5.14), on 2026-12-14 with the start and phase 1 of v2-s5-m2 (§5.14, §5.15, §6), on 2026-12-14 with m2's results (§3, §5.15, §6, §8), on 2026-12-16 with phase 1 of v2-s5-m3 (§3, §5.14, §5.15, §5.16, §6), on 2026-12-17 with m3's results (§3, §5.16, §6, §8), on 2026-12-17 with m4, the close of stage 5 (§3, §5.15, §5.17, §6), from 2026-12-17 to 2026-12-24 with the milestones of stage 6 (§3, §5.18–§5.22, §6), on 2026-12-24 with v2-s6-m5 (§3, §5.23, §6), on 2026-12-26 with v2-s7-m0 (§5, §5.24, §6) and v2-s7-m1 (§5, §5.25, §6), on 2026-12-26 and 27 with v2-s7-m2 (§5, §5.26, §6), on 2026-12-27 with phase 1 of v2-s7-m3 (§5, §5.26, §5.27), and on 2026-12-28 with its phase 2 (§5, §5.25–§5.27, §6) and with v2-s7-m4 (§5, §5.27, §5.28, §6). The first models of v2, the R6 models of v2-s2-m1, were trained on 2026-12-03 (§5.4); the first ranking models, the LightGBM ranker's search of v2-s4-m1, on 2026-12-08 (§5.11). It is brought up to date at the end of every milestone, and every change of design is also recorded in `docs/decisions.md`. Every number of v2 in this document is marked **planned** (a setting of the plan) or **measured** (with the table or entry it comes from).
> v1 is finished (tag `v0.3`) and archived under `docs/v1/`. Its design, `docs/v1/proposal.md` and `docs/v1/mlops.md`, still governs the code and the rules of v1, which v2 does not modify.
> The documents got their present places on 2026-12-26 (v2-s7-m1). Older text here still writes the old paths; [`docs/README.md`](../README.md) says what each one means now.

---

## 1. Purpose and scope

- **What v2 builds**: a cascade of recall, pre-ranking and ranking. The ranker is chosen by the selection rule among LightGBM, DCNv2 and one blend of the two; no arm is the main model in advance (the user's decision 2 of 2026-12-07; the plan of 2026-12-01 named DCNv2 the main ranker). The task is v1's: predict the 12 articles each customer buys in the following week, with MAP@12 as the main metric.
- **Where the work runs**: all training and analysis run in the cloud. Code is edited and smoke-tested locally, on small data.
- **A project of its own**: v2 has its own bucket with a copy of the v1 inputs, its own runtime settings and its own lock files.
- **v1 is not modified**: its code paths, lock files, platform records and result tables stay as they are. A v1 result is read from its record; it is not recomputed to replace the record.

## 2. Naming

- **Milestones**: `v2-s<stage>-m<milestone>: <content>`, for example `v2-s0-m0: v1 docs archive and v2 docs skeleton`.
- **Branches**: the milestone id plus a short slug, for example `v2-s0-m0-docs`.
- **Commits**: the message starts with the milestone id, for example `v2-s0-m0: ...`.
- **Weeks**: the names D1–D4, F1–F4, V1–V4 and T1–T4 and the dates of `configs/fold_manifest.yaml`, as in v1.

## 3. The stage design

Each stage is selected on four rolling weeks of its own and then locked. The next stage is built on the locked output of the one before.

| Stage | Selected on | To predict week w, trained on | Selection metric | What it passes on |
|---|---|---|---|---|
| Recall | D1–D4 | (statistics and models built from the history before the anchor of w) | The gain in union recall at an equal candidate budget; a new-article channel is also read on the new-article labels | The candidates of every channel |
| Pre-ranking | F1–F4 | The candidates and labels of the four weeks before w, produced by the locked recall | Recall@300 pooled by query, with retention gates for new articles and for customers without history (each at least 0.8 times the arm's overall retention), read at the lock's four nested depths (§5.7) | The top 300 of every query |
| Ranking | V1–V4 | The top-300 panels of the four weeks before w (walk-forward, below) | MAP@12 pooled by query, every query in the denominator; the new-article and no-history slices reported (§5.10) | The Top-12 |
| Final test | T1–T4 | Everything locked; models still retrained or updated every week | — (run once) | The result, with the v1 configuration and the RRF baseline next to it |

- **Selection.** Every stage uses `configs/selection_rule.yaml` in full, over its own four weeks (`docs/decisions.md`, 2026-12-01, "The selection rule of v2 in full"):
  - the primary statistic is the query-weighted pooled score (`primary: query_weighted`); the weekly mean and the per-week scores are reported next to it and are not used to select;
  - a candidate replaces the incumbent only if it improves the primary statistic by at least 1% relative (`min_relative_improvement: 0.01`);
  - and is strictly better in at least 3 of the 4 weeks (`min_folds_better: 3`, `n_folds: 4`);
  - when candidates are about equal, the simpler or cheaper one is kept (`tie_breaker: prefer_simpler_cheaper`).
- **Recall.** A week's candidates come from the history before its anchor. Window lengths are hyperparameters of the channels v2 searches (R6–R12); R1–R5 keep v1's windows with the rest of v1's hyperparameters (§5.3, §8). R6's base window is one of the options of its search (§5.4). R12, the sequential channel, is ported from the reference repository and its base trained in the cloud in v2-s2-m2 (§5.5); from v2-s2-m2 on, the base of a recall statistic is R1–R5 and v2's R6 at the reference quotas (the user's decision 2 of 2026-12-04). R12 enters the union as the chain its rule selected, with its weekly update (the user's decision 1 of 2026-12-04 for v2-s2-m3); the union's quotas, budget and members are chosen in v2-s2-m3 and then locked (§5.6). A recall selection reports, next to the union recall at an equal candidate budget, the Recall@300 of an RRF order (k = 60 over the channels' ranks), the zero-hit share, the candidates per query, and the customer and article slices of v2-s1-m1 (§5.1; the user's decision 5 of 2026-12-02).
- **The two-tower channel (R6) is searched and retrained in v2** (the user's decision 1 of 2026-12-03, evening; it replaces decision 3 of 2026-12-02, under which v2-s1-m1 to v2-s2-m0 used v1's base and chain checkpoints as they are). v2-s2-m1 trains R6's base model on the GPU profile, with one change at a time from v1's locked settings and the age bucket as its only customer field, then its weekly update, and compares v2's R6 with v1's (§5.4). v2's R6 replaces v1's only if it passes that rule; otherwise v1's R6 stays as it is. **It passed** (**measured**, §5.4): from v2-s2-m1 on, v2's recall uses v2's R6. Either way R6 keeps the structure of v1's chain: a base model with a weekly fine-tune (`docs/decisions.md`, 2026-12-01, "The two-tower channel of v2"). The challenger "a fixed sliding window trained from scratch every week" is not run in v2. The limit this leaves is stated in §8; the drift of the score scale is met by the rank columns, and S2b of v2-s4-m1 tests within-query z-scores for the ranker (§4, §5.11).
- **Ranking** (the user's decisions 2, 3 and 5 of 2026-12-07, §5.10). The ranker is chosen by the rule among LightGBM, DCNv2 and one blend: equal weights of the selected LightGBM and the selected DCNv2, in a form committed in v2-s4-m0 before any learned ranker's V result exists. The blend replaces the best single arm only by the rule. Its features are `configs/v2/ranking_columns.yaml`, computed on the panel's rows only.
- **Walk-forward panels.** The ranker's training panels are the top-300 lists of earlier weeks. Each panel was truncated by a pre-ranker trained only on the four weeks before that panel, so no pre-ranker truncates a week whose labels it saw. A week's panel is written once and never truncated again. (`docs/decisions.md`, 2026-12-01, says why this replaces cross-fitting by customer halves.)
- **Final test.** T1–T4, run once, with everything locked; the models are still retrained or updated every week, as in the weeks before. The v1 comparison continues the v1 baseline from the copy of its state after tick V4 (§5.1). T1–T4 is used data: v1 read its labels on five occasions in stages 1 and 2 (`docs/v1/final_report.md` §7.2 item 5) and again in the two replays of stage 3 (`docs/v1/final_report.md` §11.12 item 2), and some design choices of v2 come from diagnostics of those weeks. The report of v2 says so. Two Kaggle late submissions, the blend and the LightGBM arm alone (the user's decision 1 of 2026-12-14, §5.15), give the only numbers on data nobody has looked at; the blend's Private score is v2's Kaggle number. Their files are written (**measured**, §5.15), and the agent submitted them on 2026-12-16, on the user's decision of 2026-12-15. Their scores were read in m4 (**measured**, §5.17): the blend's Private score is 0.03714, above v1's 0.03600 on the Kaggle week, and not told apart from the LightGBM arm's 0.03700.
- **Known and accepted overlaps.** The pre-ranker that predicts F1 is trained on weeks the recall was selected on (D1–D4), and the ranker that predicts V1 is trained on panels of weeks the pre-ranker was selected on (F1–F4).

## 4. The rules

- **Time.** Features use only data from before their own anchor. A week's candidates and features are built once, at its anchor, and are then frozen.
- **Training length is a hyperparameter**: the number of trees, the number of epochs, and the two-tower's update epochs and learning rate. There is no separate early-stopping week.
- **Positives.** A positive that recall did not return is never added to a training set of the pre-ranker or of the ranker. Evaluation keeps every query in the denominator.
- **Upstream scores** (the user's answer 3 of 2026-12-08, at the review of v2-s4-m1's phase 1): the tables store them raw, and each channel's rank is its score normalised within the query over the channel's whole list, before any truncation. The neural models normalise their inputs (the COLD-MLP of stage 3 and DCNv2 of v2-s4-m2 by the reference's transform: z-scores with the moments of the training rows only, clipped at 10, and a missing flag per column, §5.12). The tree models read raw values: the locked pre-ranker does (§8), and so does the LightGBM ranker: S2b of v2-s4-m1 added within-query z-scores of its continuous upstream scores, which gave +0.38%, below the margin, so the ranker reads raw values (§5.11; the z-score of `prerank_score` was not tested, §8).
- **A quota** (the user's decision of 2026-12-02): a channel's candidates at quota k are the first k rows of each query's list in its file at the maximum cutoff (ranks 1 to k). A channel is generated once per week at its maximum cutoff, and every smaller quota is read from that file. For R1–R4 this is what a run at quota k returns. R5 and R6 select by a float32 matrix product at the cutoff, so at a near-tie a run at quota k can keep another last article. The comparison with v1's D-week record (runs at v1's quotas) is a sanity check: a difference at a near-tie of R5 or R6 is reported, not fixed. The v1 baseline of part A (§5.1) runs v1's configuration as it is, at v1's quotas.
- **No fixed-weight merge of the channels.** Each channel's rank and score are separate features.
- **Selections** use only a stage's own weeks, with the rule committed before a result is seen.
- **Comparisons**: all runs of one comparison use the same machine type and thread count, and every record names them (§7.4).
- **Scores** are stored in float64.
- **Snapshot fields** (the user's decision 4 of 2026-12-02): the customer fields `fn`, `active`, `club_member_status` and `fashion_news_frequency` are values at export time, not as of an anchor. The feature tables v2 builds for its pre-ranker and ranker exclude them. The R6 models v2 trains use the age bucket only (the user's decision 2 of 2026-12-03), and v2's R6 replaced v1's in v2-s2-m1 (§5.4). v1's R6, which reads two of these fields, is used only by the v1 baseline and was in the base of v2-s2-m0's search (§8). The v1 comparison keeps v1's 71 features unchanged.
- **The device rule** (the user's decision 4 of 2026-12-02; `configs/v2/gpu_compute.yaml`). A step moves to the GPU in v2 only if both hold:
  - equivalence: on the same inputs, the recall of the channel at every cutoff of its depth ladder is within 1.0% (relative) of the CPU result; for scoring alone, the share of queries whose list differs is reported too;
  - cost: the computed cost of the step on the GPU profile is not above the CPU profile's, or its run time is at most half at no more than 1.5 times the cost.

  Otherwise the step stays on the CPU, and the report gives the numbers. Comparisons of v2 are made between runs of the same machine type, thread count and device. A model trained on a GPU is not bit-reproducible: before any selection among such models, the seed-to-seed difference is measured, and the selection margin is at least that. Candidates for the GPU (the user's decision 1 of 2026-12-02): neural training (R12, DCNv2, the R6 fine-tune) and vector scoring with top-k (R5, R6, later R7, R9, R12). By the rule, v2-s1-m2 moved one R6 fine-tune to the GPU and kept scoring with top-k on the CPU, by the torch path (§5.2). **The ALS fit is no longer a candidate** (the user's decision of 2026-12-03): it takes about 51 s per week on the CPU, so a GPU fit is not needed unless the CPU is very slow; and it was tried, and implicit's GPU build does not support the T4. **R12 trains on the T4 and is scored on the CPU** (the user's rule for v2-s2-m2, 2026-12-04, §5.5): its training is measured on the CPU for speed only (one epoch of the default), not by the equivalence part of this rule. **DCNv2 trains and scores on the T4** (the user's decision 4 of 2026-12-09, §5.12): as for R12, its training is measured on the CPU for speed only (one epoch), and the equivalence part of this rule is not applied.
- **Compute and cost are results** (the user's decision of 2026-12-04): every experiment of v2 reports its time and its computed cost, as plan against actual. A milestone records its job plan (jobs, machine types, estimated minutes and cost) in `results/v2_s<n>_m<n>/job_plan.csv` before its first job; its section of `docs/final_report.md` has a plan-against-actual table; and `docs/final_report.md` §9 keeps one row per milestone, the unit costs, what was learned about speed, and the cumulative cost against the budget of v2, 100 USD.
- **Code from the reference repository** (the user's decision 1 of 2026-12-02): `../hm_recsys_v2`, a sibling folder of this repository on the user's machine, is an abandoned research copy of this project forked from `v0.2`. It is a code source and a design reference only, and it is read-only; none of its result tables is copied or used to select anything, and a finding of its pilot is design evidence only (that pilot selected on V weeks). Where its protocol differs from this document (the weekly-mean statistic, cross-fitting, R6 retraining), this document governs. Its COLD-MLP is ported as a comparison arm of stage 3 (the user's decision 2 of 2026-12-06, §5.7); the earlier design left it out. Code taken from it enters as v2 code under the rules of `AGENTS.md`, and its decision entry names the reference commit and the files taken.

## 5. Milestones

The details of a stage are written when the stage starts.

| Stage | Milestones |
|---|---|
| s0 | m0 v1 docs archive and v2 docs skeleton |
| s1 Foundation | m0 cloud environment setting (§7); m1 v1 baseline and recall diagnosis on the v2 runtime (§5.1; it replaces the planned m1 "v1 configuration on the v2 runtime" and m2 "recall diagnosis"); m2 GPU profile and compute optimisation (§5.2; before stage 2) |
| s2 Recall | m0 R7–R11 ported, searched and ablated on D1–D4; deeper R1 and R6 (§5.3); m1 the search of R6 on the GPU profile: its base model and its weekly update, against v1's R6 (§5.4); m2 R12 on the GPU profile: its base retrained in the cloud (the reference repository's models are not used), its architecture and weekly update settings, with the seed-to-seed difference measured first; m3 the union of the twelve channels: budget curve, quotas, inclusion and lock, then the frozen candidates of the F and V weeks (the user's decisions 2 and 3 of 2026-12-03) |
| s3 Pre-ranking | m0 the pre-ranking table, its feature sources, the training samples, the untrained baselines on F1–F4 and the unit times of the two learned arms (§5.7); m1 the search config committed first, then the learned arms (LightGBM and a COLD-MLP; RRF, the R6 order and a linear model as baselines; neither learned arm is the main model in advance, the user's decision of 2026-12-06), the feature groups, the depth and the gates, and the user's review (§5.8); m2 the lock and the top-300 panels of F1–F4 |
| s4 Ranking | m0 the V weeks' pre-ranking and panels, the ranker's wide table and samples, the untrained baselines and the unit time of the LightGBM ranker (§5.10); m1 the LightGBM ranker (§5.11): v1's hyperparameters on F0 with 3 seeds (S0), then the learning rate (S1), the feature groups F1, F2 and F3 (S2), within-query z-scores (S2b, added at the review), a cross of the capacity (S3), the negatives (S4) and the pre-registered combined run (S5), done on 2026-12-08; m2 DCNv2: phase A the port, the unit times (the T4, and one CPU epoch for speed), 3 seeds and the gate report, a stop for the user (§5.12); phase B (the user's decision 1 of 2026-12-09) the epochs, a lower learning rate, the ablation without the cross layers, an item ID embedding, attention over the recent purchases and one combined run, three seeds a candidate; m3 the arms side by side (LightGBM, DCNv2, the blend), the slices and the lock (the user's decision 8 of 2026-12-07), with LightGBM read at 600 trees and two diagnostic runs added after m1's results (the user's decisions 1 and 2 of 2026-12-09), C as the DCNv2 arm and two DCNv2 runs added after phase B's results (§5.13); done on 2026-12-09: the blend serves by the registered rule, the lock `configs/v2/rank.lock.yaml` is written, and stage 4 is closed. Baselines: the pre-ranker's order, the RRF order and the upper bound given the panel |
| s5 Final | m0 the stage-5 path, its rehearsal on V4 and the frozen predictions of T1–T4, **with no metric of a T week** (§5.14), done on 2026-12-09; m1 the one evaluation of T1–T4, run once at m0's commit, and v1's four ticks (the final test: the locked ranker and the LightGBM arm alone next to v1, with the predictions and descriptions fixed in m0); m2 the full-customer run and two Kaggle late submissions, the blend's (v2's Kaggle number is its Private score) and the LightGBM arm alone's (a comparison only; the user's decision 1 of 2026-12-14, §5.15); m3 the depth-1,500 follow-up, an experiment added after the T weeks were opened: one configuration, reported only (§5.16; the user's decisions of 2026-12-15, which replaced "m3 the final report" of decision 1 of 2026-12-09), done on 2026-12-16 UTC: no detectable effect on V1–V4 or T1–T4; m4 the Kaggle scores and their verdict, the computed costs against the bill, and the close of stage 5 (§5.17), done on 2026-12-17 with no cloud job: the blend is above v1 on the Kaggle week and cannot be told apart from the LightGBM arm. **Stage 5 is closed** |
| s6 MLOps for v2 | its design is `docs/mlops_v2.md` (the user's task and decisions of 2026-12-17, §5.18): m0 the design, the rules fixed before any tick, and the trial of the orchestrator (Vertex AI Pipelines), done on 2026-12-17; m1 the tick as a pipeline, rehearsed in buyers mode on T4, done on 2026-12-18 (§5.19); m2 the two full-customer ticks started by the scheduler, the releases, publishing, v2's own service and the retention of the pipeline's state, done on 2026-12-22 (§5.20); m3 the tick's fixes, the monitoring of the score sources, R12's reproducibility and the smoke again, done on 2026-12-22 (§5.21); m4 the alert policies, the nine drills and the lists of the close, done on 2026-12-23 (§5.22; the user split the old m3 on 2026-12-22); m5 the two checks of a chain's checkpoint, and then the bill (§5.23; the user's decision of 2026-12-24), done on 2026-12-25. **Stage 6 is closed.** Cap 26 USD (20 until 2026-12-22) |
| s7 Clean-up and documents | m0 the clean-up of the cloud, before the documents (§5.24; the user's decisions of 2026-12-25): every object and image on one of two committed lists, a rollback shown on a mirror of the keep list, then the deletion on the user's word, done on 2026-12-26. m1 the documents move to their final places (decision 5 of 2026-12-14), done on 2026-12-26 (§5.25). Then the documents to be read on their own, with figures generated from the result tables (the user's decision 2 of 2026-12-15): m2 the final report, done on 2026-12-27 (§5.26); m3 a design of v2 as it was built, a code map, a new root `README.md`, a page on running the code and a Word version of the final report, done on 2026-12-28 (§5.27); m4 the one table that the clean-up should have kept, brought back, and a table of what a further run reads, done on 2026-12-28 (§5.28). No further milestone of v2 is planned |

### 5.1 v2-s1-m1: v1 baseline and recall diagnosis on the v2 runtime

The user's task of 2026-12-02 (`docs/decisions.md`, the entries of v2-s1-m1). Cost cap 10 USD. **Done** on 2026-12-02: 7 jobs, 1.1855 USD computed (**measured**, `results/v2_s1_m1/jobs.csv`); the results are `docs/final_report.md` §3.2. Labels: part A reads V1–V4, parts B and C read D1–D4; no F label outside the ticks' own training data, and no T label.

- **Part A, the v1 baseline**: one kept state, the ticks V1 to V4 of the weekly pipeline with the v1 configuration on `c4-highcpu-16` with `--threads all`, then a close-only tick at T1's anchor (`scripts/weekly.py --close-only`) that closes and evaluates V4 without opening T1. Between tick V4 and the close-only tick, the state is copied as it is then, bucket to bucket, into a state root of its own (`infra/operate.sh v2-copy-state`, the user's decision of 2026-12-02): the close-only tick closes the kept state for T1, and **the final test's v1 comparison starts from that copy**, with the ticks T1–T4. The copy is compared file by file with its source (size, md5, crc32c; the empty folder markers of the mount are not compared) and its listing is recorded in `results/v2_s1_m1/` (`state_copy_<name>.csv`, a row of `state_copies.csv`); the final test first checks the copy against that listing (`v2-verify-state`). The run manifests of V1–V4 in the copy name the files where they were written, in the source state; no tick reads them. Every week is compared with the stage-1 record by the sanity check of §7.4; the recorded `cpu_quota` and `thread_source` and the step times are reported next to the 16-thread benchmark of v2-s1-m0.
- **Part B, the six v1 channels on D1–D4 at maximum cutoffs**: a batch path under the v2 runtime, not ticks (`scripts/v2_recall_generate.py`). Each channel is generated once per D week with v1's locked hyperparameters and only the output cutoff changed: R1 200, R2 100, R3 100, R4 400, R5 400, R6 500 (`configs/v2/recall_diagnosis.yaml`; generated on 2026-12-02). A smaller quota is the first k rows of a file (§4). The prefix at v1's locked quota is compared with v1's D-week record as a sanity check (`scripts/v2_recall_prefix_check.py`, the threshold of §7.4); each value says whether it is exact, and a difference at a near-tie of R5 or R6 is reported, not fixed. R6 predicts each D week with v1's model of that week (D1: the base; D2–D4: the chain models after D1–D3), copied from this machine to `inputs/v1_r6_chain/` (§7.2).
- **Part C, the diagnosis tables of D1–D4** (`scripts/v2_recall_diagnosis.py`, written to the state's `results/`, copied to `results/v2_s1_m1/`): depth curves of each channel; union profiles from v1's quotas to every maximum (union recall, candidates per query, zero-hit share, RRF Recall@300); overlap at the maximum cutoffs; customer slices (no history, last purchase within 30 days, other) and label-article slices (no prior sale, first sale within 28 days, established); and the labels no channel returns at the maximum cutoffs, by article slice, by pool membership (A(a); at least one sale in 28 days; neither) and by the customer's history (a product bought before; a product type bought before; neither). The primary statistic is the query-weighted pooled value of `configs/selection_rule.yaml`, with the weekly values and the weekly mean next to it.
- **Measured** (`docs/final_report.md` §3.2, `results/v2_s1_m1/`):
  - part A: V1–V4 inside the sanity check in every week, largest relative difference 4.4e-3 (MAP@12 of V3); 13 threads from a CPU quota of 13 (`cgroup v2 cpu.max`); the copy `states/s1m1-v1-after-v4` holds 337 files, 11,643,283,976 bytes, with 0 differences from its source;
  - part B: the prefix check has 45 comparisons, 27 exact, none outside 1.0%; R1–R4 and R6 are exact, R5 within 4.3e-5;
  - part C: union recall 0.2524 at v1's quotas (307.1 candidates per query) and 0.4427 at the maximum cutoffs (1,016.8); RRF Recall@300 0.2431 and 0.2612.

### 5.2 v2-s1-m2: GPU profile and compute optimisation

The user's task of 2026-12-02 (`docs/decisions.md`, the entries of v2-s1-m2); it comes before stage 2. Cost cap 10 USD. Every change goes into v2 code paths: the weekly pipeline of the v1 configuration is the comparison of v2 and stays as it is, its code, its lock files and its records (the user's decision 3). Labels: D1–D4 only, each read recorded; no T label.

- **Part A, the GPU profile** (§7.8): a second image for GPU jobs from the same commit and `uv.lock`, differing only in the torch build, the NVIDIA libraries it brings, and `rmm-cu13` for implicit's GPU model (the user's decision of 2026-12-03); the device setting of the v2 runtime; one GPU machine profile, `n1-standard-8` with one `NVIDIA_TESLA_T4`; a smoke test job (`scripts/v2_gpu_smoke.py`).
- **Part B, the benchmarks** (`scripts/v2_gpu_bench.py`, `hmrec.gpu_compute`), on real data, the D weeks, the batch path of v2-s1-m1. Outputs go to scratch state roots; the frozen files of `states/s1m1-d-recall` are the reference and are only read (the query lists every benchmark scores, and a sanity row). **Planned**:
  1. scoring with top-k of R5 and R6 at the maximum cutoffs, D1–D4: numpy (the current path), torch on the CPU with all threads, torch on the T4; the same vectors in all three (the CPU job saves them, the GPU job reads them);
  2. the R5 fit: implicit on the CPU with all threads, and a second CPU fit of the same week (how far two Linux fits differ, §8); implicit's GPU model on the T4 (§7.8: it needs `rmm-cu13`, in the `gpu` extra since 2026-12-03; if the smoke test finds the module unable to run, the GPU job runs with `--without-gpu-fit` and the report says so);
  3. one weekly R6 fine-tune as the pipeline does it: from the model v1's chain predicted D3 with, on D3's purchases, then predicting D4; CPU and T4;
  4. end to end: R5 and R6 of D3 as one job on the GPU profile against the same on `c4-highcpu-16`.

  For each: the run time of the step and of the job, the computed cost, the peak memory and GPU memory, and the equivalence of §4 (`gpu_equivalence.csv`).
- **Part C, inputs on local disk**: the batch path (generation, diagnosis and the benchmarks) copies the files a job needs from the mount to the machine's local disk at its start (`configs/v2/gpu_compute.yaml`, `local_inputs.folder`), checks each against its manifest by size and sha256 (`hmrec.local_inputs`), and reads them there. The CPU benchmark job also times reading every file through the mount and from the copy, and loading the shared tables both ways (`local_inputs.csv`).
- **Part D**: `docs/final_report.md` §3.3 gives one table per benchmark, the device the rule gives each step with its numbers, and the job layout of stage 2 that follows (which channels share a CPU job, which share a GPU job).
- **Results** (`docs/final_report.md` §3.3; `docs/decisions.md`, 2026-12-03, "the results of phase 2"):
  - scoring with top-k stays on the CPU (equivalent, but slower and dearer on the T4);
  - one R6 fine-tune moves to the GPU (cost ratio 0.755);
  - the end-to-end job stays on the CPU;
  - the R5 fit stays on the CPU: with rmm 26.10 implicit's GPU module does not load; with rmm 26.2 (option A) it loads, but implicit 0.7.3's CUDA extension has no kernel for the T4 (`docs/decisions.md`, 2026-12-03, "the GPU fit of R5 stays on the CPU").
  - Stage 2 runs one CPU job per D week for generation and scoring, and a GPU job only for neural training.
  - **Vector scoring with top-k in v2 uses the torch path on the CPU** (the user's decision of 2026-12-03): the same lists as numpy in 0.65–0.75 of its step time. The numpy path stays for the v1 configuration (the weekly pipeline and its records).

### 5.3 v2-s2-m0: R7–R11 ported, searched and ablated on D; deeper R1 and R6

The user's task and decisions of 2026-12-03 (`docs/decisions.md`, "v2-s2-m0 starts"). Cost cap 10 USD. Labels: D1–D4 only, each read recorded; no F, V or T label. No GPU job.

- **What is searched, and what is not** (decision 3): R1–R6 keep v1's locked hyperparameters, because of compute (the limit is in §8); only their quotas, and R6's pool, are chosen again, in m3. (R6's own search came later, in m1: §5.4.) R7–R11 are searched on the grids of `configs/v2/recall_search.yaml`, committed before the first run and never extended after a result (decision 5). The defaults are the reference repository's.
- **The quotas** (decision 4, the plan of m2):
  - R2 and R3 are taken whole, up to a cap of 100.
  - Maximum cutoffs: R1 300, R4 400, R5 400, R6 700, R7 200, R8 300, R9 200, R10 300, R11 150, R12 400. Quotas move in steps of 50.
  - The allocation starts from shallow quotas; each step gives the next 50 places to the channel that raises union recall most. The user chooses the budget from the curve, read at 800, 1,000, 1,200 and 1,500 candidates per query, with union recall and RRF Recall@300 side by side.
  - A new channel is kept if the union with it beats, by the selection rule, the union without it with its places given back to the others; R7 and R11 also if they are clearly better on their slice.
- **The search rule** (decision 5; `hmrec.recall_search.select`):
  - The statistic of a configuration is the union recall it adds to the six v1 channels at the reference quotas (R1 200, R2 and R3 whole, R4 300, R5 300, R6 500), averaged over the channel's quota ladder (50, 100, … its maximum), pooled by query over D1–D4. For R6's pools it is the recall added to the other five.
  - A configuration replaces the default only if it is at least 1% higher (relative) and higher in at least 3 of the 4 weeks (`configs/selection_rule.yaml`); the highest such configuration wins; otherwise the default stays.
  - Ablations are reported and select nothing.
  - For R7 and R11: if the configuration the rule selects is not the best on the channel's slice, both are reported and nothing is selected; the user decides. The slices (decided by the user, 2026-12-03): R7 the labels of articles first sold within 28 days, R11 the customers without history; both slices are reported for both channels, and a configuration that ties with the best on its slice counts as the best.
- **Also reported for every configuration**: the four weekly values; candidates per query at the maximum cutoff and those outside the base union; the added recall on the labels of articles first sold within 28 days (pooled over those labels) and on the customers without history (pooled over those queries), each averaged over the ladder; the generation time. R10 is reported next to R4 at the same quotas.
- **The grids** (`configs/v2/recall_search.yaml`; 47 configurations, 4 weeks each):
  - R7 (11): scorer (content; the R6 vectors; both as the mean of per-query z-scores) × pool (first sale within 28 days; within 14 days; at least one sale in 28 days); ablations text vectors only, image vectors only.
  - R8 (10): taxonomy (product type; department; hierarchical with the price kernel) × affinity window (90, 180, 365 days, the decay a third of the window); ablation hierarchical without the price kernel.
  - R9 (6): weights image/text (0.5/0.5; 0.7/0.3) × decay (7, 30 days); ablations text only, image only.
  - R10 (9): kind (directed next week; channel-directed; Swing) × window (60, 90, 180 days).
  - R11 (9): signal (3-day momentum; 7-day acceleration; price drop) × personalisation (index group, then age bucket, then global; age bucket, then global; global only).
  - R6 (2): v1's active pool A(a); the articles with at least one sale in 28 days.
- **The code** (v2 code paths only; nothing of v1 is edited):
  - `hmrec.recall_v2`: the channels R7–R11, their content history encoder (CLIP and MiniLM vectors of the processed data) and their inputs, ported from the reference repository (commit 1de8da3); every channel has a poison-row test. Customer fields: the age bucket only.
  - `hmrec.recall_search`: the batch path of stage 2. One CPU job per D week generates R6's vectors (with the model v1's chain predicted the week with), R1 at 300, R6 at 700 on both pools (the torch path on the CPU, decision 7) and every configuration at its maximum cutoff, each step in its own process; then one job reads the D labels, measures every file, applies the rule, checks the deeper R1 and R6 against v2-s1-m1's files, and writes the tables.
- **The states**: the kept state `states/s2m0-recall` starts as a copy of `states/s1m1-d-recall` (`v2-copy-state`, checked file by file), so R2–R5 are v2-s1-m1's frozen files, read only after their sha256 is checked. R6's vectors, the deeper R1, the defaults and, after the evaluation, the selected configurations are written there; every other configuration goes to `scratch/s2m0-search`, which is deleted once its records are in `results/v2_s2_m0/`.
- **The departments table** (decided by the user, 2026-12-03; it replaces the upload of decision 6): R8's department taxonomy needs `department_no`, which v1's processed articles do not have and the cloud inputs do not hold. It is built on the laptop from the raw catalog (`scripts/v2_departments.py`: 105,542 articles, 299 departments, 352,685 bytes) and uploaded to `inputs/v2_article_departments/` with its manifest (`configs/v2/article_departments_manifest.json`, `infra/operate.sh v2-upload-departments`). The content vectors are already in the inputs: the reference repository's four files are byte-identical (sha256) to `data/processed/embeddings/` of `configs/data_manifest.json`.
- **Part D**: `docs/final_report.md` §4.1 gives one table per channel with all configurations and the selected one, the ablations, the depth curves of the selected configurations, the overlap of the eleven channels at the reference quotas (R7–R11 at their maxima), and the costs. The selected configurations go to `configs/v2/recall_selected.yaml` (`scripts/v2_search_selected.py`); the lock is written in m3.
- **The result** (measured, `results/v2_s2_m0/search_selection.csv` and `search_configurations.csv`; `docs/decisions.md`, 2026-12-03, "the results of the search; R11 chosen by the user"):

  | Channel | Selected | By | Statistic against the default | Weeks higher |
  |---|---|---|---|---|
  | R7 | `r6.fresh14`: the R6 vectors, articles first sold within 14 days | the rule | +71.62% | 4 |
  | R8 | `department.d365`: departments, a 365-day affinity window | the rule | +36.72% | 4 |
  | R9 | `image_heavy.tau7`: image 0.7, text 0.3, a 7-day decay | the rule | +8.60% | 4 |
  | R10 | `channel_directed.d180`: channel-directed, a 180-day window | the rule | +26.60% | 4 |
  | R11 | `momentum_3d.global`: the 3-day momentum, one global order | the user | +1.80% | 2 |
  | R6 | `active`: v1's pool (the default kept) | the rule | – | – |

  - R11 was left to the user: the rule kept the default, which is not the best on R11's slice. The user chose `momentum_3d.global`, the best of the nine on both slices (pooled over D1–D4, without a week-by-week test).
  - The overlap table holds R11's default, because it was written before the choice; m3 measures the union with the chosen one.
  - Six jobs, 1.7725 USD computed. The scratch state was deleted after its records were copied.

### 5.4 v2-s2-m1: the search of R6 on the GPU profile

The user's task and decisions of 2026-12-03, evening (`docs/decisions.md`, "v2-s2-m1 starts"); the design and its readings: the entry "v2-s2-m1 phase 1". Cost cap 15 USD; up to 2 GPU jobs and 3 CPU jobs side by side. Labels: D1–D4 only, each read recorded.

- **Every training** starts from v1's locked R6 configuration (`configs/locks/twotower.lock.yaml`, read through `hmrec.recall.locked`) and changes one thing:
  - v1's settings: a 182-day window ending at D1's anchor, batch 512, temperature 0.05, Adam at 1e-3, 6 epochs, history 20, output 128;
  - the customer profile is the age bucket alone (decision 2), so the user MLP's input is 128 + 8.
  - The options and rules are `configs/v2/r6_search.yaml`, committed before the first run and never extended after a result.
- **The statistic** is that of R6's pools in v2-s2-m0 (§5.3): the union recall R6 adds to the other five v1 channels at the reference quotas, averaged over the ladder 50–700, pooled by query. Reported next to it:
  - R6 alone at 100, 300, 500 and 700;
  - the new-article and no-history slices;
  - the four weekly values.
- **Part B, the base model** (D1–D4, the base predicting every week alone; every training saves a checkpoint at each epoch):
  - **The baseline**: v1's settings with the age bucket, seed 42.
  - **The options**, one change each: temperature 0.03; temperature 0.1; output dimension 256 (the last Linear of both towers and the user tower's first Linear); batch 2,048; history 50; window 365 days.
  - **The ablation** (reported, selects nothing): v1's settings exactly, with v1's two export-time fields, retrained on the T4. It is reported next to v1's own base model predicting D1–D4 (does the cloud training reproduce v1's?) and next to the baseline (the effect of the two fields).
  - **The margin**: the baseline with seeds 43 and 44. It is the largest absolute difference of the statistic at epoch 4 between the three seeds.
  - **The combination**: the options that, at their best epoch, beat the baseline at epoch 4 by more than the margin and in at least 3 of the 4 weeks are combined in one training, repeated with seed 43. If both temperatures qualify, the combination takes the one with the higher statistic (at its best epoch). With fewer than two such options, no combination is trained.
  - **The base of v2**: the highest (setting, epoch) of the baseline, the options and the combination, if it beats the baseline at epoch 4 by more than the margin, by at least 1% and in at least 3 of the 4 weeks; otherwise the baseline at epoch 4.
- **Part C, the weekly update** (D2–D4, from the base of part B, with v1's replay 0.5): learning rate 1e-4 or 3e-4 × 2 or 1 epochs per week. The default is v1's (1e-4, 2). No update at all is reported and selects nothing. The margin comes from the default with update seeds 43 and 44. The rule is as in part B, with at least 2 of the 3 weeks.
- **Part D, v2's R6 against v1's**:
  - v2's R6 is D1 by the base and D2–D4 by the update. v1's R6 is v2-s2-m0's files at 700 of v1's base and chain.
  - v2's replaces v1's only if it is higher by more than the margin (the larger of parts B and C), by at least 1%, and in at least 3 of the 4 weeks.
  - **If it replaces**: its files at 700 for D1–D4 go into the stage-2 state under a name of their own, and R7's selected configuration is generated again with the new vectors. v2-s2-m0's evaluation runs again with the new R6 in the base and reports, per channel, whether the selected configuration would still be selected; if one would change, nothing is changed and the user decides. Then `configs/v2/recall_selected.yaml` and the limit of §8 are updated.
  - **If it does not replace**: v1's R6 stays in every respect.
- **The code** (`hmrec.r6_search`; v1's model, loss, data, training loop and weekly chain by import, nothing of v1 edited):
  - a CPU job builds the training arrays once; the set of v1's settings is compared file by file with v1's arrays;
  - a GPU job per option trains on the T4 and writes every epoch's vectors of D1–D4;
  - a CPU job per D week scores them with the torch path on the CPU and stores one row of sums per model, writing no candidate file;
  - small CPU jobs apply the rules (qualify, base, update, chain);
  - a GPU job per update option runs the chain on D1–D3 and writes the vectors predicting D2–D4;
  - part D's jobs run only if v2's R6 replaces v1's.
  - Jobs of different options or weeks run side by side on the search's state (`scratch/s2m1-r6`, §7.7).
- **The job plan** (estimates, **planned**; the T4's time per step from the fine-tune of v2-s1-m2, about 20 ms):
  - 10 base trainings, about 35 minutes each (history 50 and window 365 about 50–60): about 6.4 GPU hours, 5.4 USD;
  - the combination, if any: 1.3–2.5 USD;
  - 6 update chains: about 0.9 USD;
  - the week jobs: about 3.9 USD;
  - the arrays and the rules: about 0.3 USD;
  - part D, if it runs: about 0.7 USD.
  - In all about 11–14 USD of the cap of 15. The running total is checked before each job.

- **Results** (**measured**, 2026-12-03; `docs/final_report.md` §4.2, `results/v2_s2_m1/`; the decisions entry "v2-s2-m1: the results"):
  - **Part B**: only `history_50` (a history of 50 purchases) qualified, +9.22% over the baseline at epoch 4 and higher in all four weeks. The margin was 0.001990. So no combination was trained. **The base of v2 is `history_50` at epoch 2** (0.078218 against 0.071616).
  - The other five options were below the baseline at epoch 4 at their best epoch: temperatures 0.03 and 0.1, output 256, batch 2,048, window 365.
  - **The ablation**: v1's settings retrained on the T4 give 0.071848 at epoch 4, 1.89% below v1's own base model (0.073229), within the margin. The two export-time fields add 0.000232 to the age-only baseline.
  - **Part C**: **the update is learning rate 3e-4 with 2 epochs per week**, +1.05% over v1's 1e-4 with 2 epochs and higher in all three weeks; the margin was 0.000248. Without an update, the base predicts D2–D4 29.08% lower.
  - **Part D**: **v2's R6 replaces v1's**: 0.103747 against 0.096081, +7.98%, higher in all four weeks. v1's R6 measured again equals v2-s2-m0's record. Its files, models and R7's selected configuration with its vectors are in `states/s2m0-recall` under names of their own; `configs/v2/recall_selected.yaml` names them (`r6_twotower.model`).
  - With v2's R6 in the base, R7–R10's selections still hold by the rule. R11's rule outcome is the same as in v2-s2-m0 (higher in 2 of 4 weeks), so it stays the user's choice; nothing was changed.
  - **Cost**: 34 jobs, 5.9971 USD computed. A step on the T4 took about 10.5 ms, against the 20 ms of the plan. The search's state `scratch/s2m1-r6` was deleted after its records were copied.

### 5.5 v2-s2-m2: R12, the sequential channel, on the GPU profile

The user's task and decisions of 2026-12-04 (`docs/decisions.md`, "v2-s2-m2 starts"); the design and its readings: the entry "v2-s2-m2 phase 1". Cost cap 10 USD; up to 2 GPU jobs and 3 CPU jobs side by side. Labels: D1–D4 only, each read recorded.

- **R12** (ported from the reference repository, commit 1de8da3; its proposal's §3.2–§3.3): next-item retrieval from a customer's distinct earlier purchases (one per day and article), oldest first, at most L.
  - Three architectures: SASRec over the article ID and the category fields (`sasrec_id`); SASRec with the masked CLIP and MiniLM projections added (`sasrec_mm`); GRU4Rec with them (`gru4rec_mm`). SASRec has learned positions and two pre-LN causal Transformer layers; GRU4Rec one GRU layer.
  - 128-dimensional unit vectors, scored by cosine over v1's active pool A(a), at most 400 per query; a customer without an earlier purchase gets no row. No customer field.
  - The loss is R6's multi-positive LogQ softmax (τ 0.05) and the item tower R6's (v1's code, by import); the reference's other settings: batch 1,024, Adam at 1e-3, 5 epochs, a 182-day window ending at D1's anchor, widths of 128 and 256.
  - The weekly update: the week's targets plus as many replay rows from the 28 days before it, a new Adam; an update trained through week w first predicts week w + 1.
- **The statistic**: the union recall R12 adds to **the five v1 channels R1–R5 and v2's R6 at the reference quotas** (R1 200, R2 and R3 whole, R4 300, R5 300, R6 500; the user's decision 2), averaged over the ladder 50–400, pooled by query. Reported next to it: R12 alone and v2's R6 alone at 100, 200, 300 and 400; the share of R12's hits at 400 that v2's R6 at 500 also returns (pooled over the labels); rows and rows outside the base per query; the new-article and no-history slices; the four weekly values.
- **Part B, the base** (D1–D4, the base predicting every week alone; a checkpoint at every epoch):
  - **The options**: architecture (the three) × history length (20, 50; the user's decision 3), each with the reference's other settings and seed 42.
  - **The default**: `sasrec_id` with history 20 at epoch 5, the reference's planned last epoch.
  - **The margin**: the default with seeds 43 and 44; the largest absolute difference of the statistic at epoch 5 between the three seeds.
  - **The base of R12**: the highest (option, epoch) of the 30, if it beats the default at epoch 5 by more than the margin, by at least 1% and in at least 3 of the 4 weeks; otherwise the default.
- **Part C, the weekly update** (D2–D4, from the base): learning rate 1e-4 or 3e-4 × 2 or 1 epochs, with the reference's replay 0.5; the default is the reference's (1e-4, 2). No update at all is reported and selects nothing. The margin from the default with update seeds 43 and 44. The rule as in part B, with at least 2 of the 3 weeks.
- **Part D, kept**: the files of the selected chain (D1 by the base, D2–D4 by the update) for D1–D4 go into the stage-2 state under names of their own: the model that predicts each week (`search/{fold}/r12_model/`), its vectors (`r12_vectors/`) and R12 at 400 (`r12_sequential.parquet`). R12 is added to `configs/v2/recall_selected.yaml`. **Whether R12 enters the union is decided in v2-s2-m3**, not here.
- **Devices** (the user's rule): training and the vectors on the T4, scoring on the CPU by the torch path. The options and rules are `configs/v2/r12_search.yaml`, committed before the first run and never extended after a result.
- **The code** (v2 code paths only; nothing of v1 is edited): `hmrec.recall_v2.sequential` (R12) and `hmrec.r12_search` (the search), which reuses the records, the rules and the measuring of v2-s2-m1 by import. The job layout is v2-s2-m1's: a GPU job per training option and per update chain, a CPU job per D week that scores and measures, small CPU jobs for the rules, a CPU job per week for part D; jobs of different options or weeks run side by side on the search's state (`scratch/s2m2-r12`, §7.7).
- **The job plan** (estimates, **planned**; `results/v2_s2_m2/job_plan.csv`, written before any job; from the times v2-s2-m1 measured, §5.4):
  - 8 base trainings on the T4: 5 with history 20, 12–22 minutes each; 3 with history 50, 16–31 minutes: 1.51–2.84 USD;
  - 4 week jobs of round 1 (41 models each): 23–37 minutes each, 1.20–1.93 USD;
  - 6 update chains on the T4: 6–9 minutes each, 0.50–0.76 USD;
  - 3 week jobs of round 2, 3 rule stages and 4 part-D jobs: 0.42–0.55 USD;
  - the speed of the default on the CPU (the user's answer to phase 1): one epoch on `c4-highcpu-16`, 10–15 minutes, 0.13–0.20 USD. It measures R12's time per step and cost per epoch against the T4's first epoch of the same training and selects nothing; every training of the search stays on the T4.
  - In all 29 jobs and **3.76–6.27 USD** of the cap of 10. The running total is checked before each job.

- **Results** (**measured**, 2026-12-04; `docs/final_report.md` §4.3, `results/v2_s2_m2/`; the decisions entry "v2-s2-m2: the results"):
  - **Part B**: **the base of R12 is `gru4rec_mm_h50` at epoch 5** (GRU4Rec with the content projections, a history of 50): 0.009543 against the default's 0.008995, +6.10%, higher in all four weeks; the margin was 0.000129. A history of 50 was higher than 20 for every architecture. Six of the eight trainings were highest at epoch 5, the last trained.
  - **Part C**: **the update is learning rate 1e-4 with 1 epoch per week**, +4.72% over the reference's (2 epochs), higher in all three weeks; the margin was 0.0000768. **No update at all was higher than every update** (+15.50% over the default; reported, selects nothing): an update makes R12's lists more like the base's. The kept chain gives 0.008812 over D1–D4, the base alone 0.009543.
  - About 84–87% of R12's hits within 400 are also hits of v2's R6 within 500; R12 alone is below v2's R6 at every quota.
  - **Part D**: the chain's model, vectors and R12 at 400 for D1–D4 are in `states/s2m0-recall` (`r12_model/`, `r12_vectors/`, `r12_sequential.parquet`), and `configs/v2/recall_selected.yaml` names them (`r12_sequential`). D1's model is the base. Whether, and in which form, R12 enters the union is decided in v2-s2-m3.
  - **Speed**: a step on the T4 took 20–92 ms (GRU4Rec 20–34, SASRec 43–92), against 15–50 ms planned; one epoch of the default took 237.1 s on the T4 and 1,638.9 s on `c4-highcpu-16` (6.9 times; 6.4 times the cost per epoch).
  - **Cost**: 29 jobs, 5.1118 USD computed, within the plan of 3.76–6.27 USD and the cap of 10. The search's state `scratch/s2m2-r12` was deleted after its records were copied.

### 5.6 v2-s2-m3: the union of the twelve channels, the lock, the frozen candidates of F and V (closed)

The user's task and decisions of 2026-12-04 (`docs/decisions.md`, "v2-s2-m3 starts"); the design and its readings: the entry "v2-s2-m3 phase 1". Cost cap 12 USD; up to 2 GPU jobs and 3 CPU jobs side by side. Labels: D1–D4 only, each read recorded; no label of an F, V or T week.

- **The channels** (`configs/v2/union_search.yaml`), each read from the stage-2 state at its maximum cutoff and checked by its record: R1 300 (v2-s2-m0's deeper R1), R2 and R3 whole (cap 100), R4 400, R5 400, v2's R6 1,000 (generated first, from v2's R6 vectors; 700 if a memory line would be passed), R7 with v2's R6 (200), R8 300, R9 200, R10 300, R11 150 (the user's choice), R12 400 (the kept chain, the user's decision 1).
- **Part A, the allocation** (the user's decision 2): from R2 and R3 whole and every other channel at 0, each step adds 50 places to one channel, the step with the highest gain in union recall per added candidate, both pooled by query over D1–D4 and the candidates counted after deduplication; until every channel is at its maximum (73 steps). Every step reports the quotas, the candidates per query, the union recall, the zero-hit share, the RRF Recall@300 and the two slices, each pooled and per week.
- **The budgets**: the curve is read at 800, 1,000, 1,200 and 1,500 candidates per query (the last step not above each). For each: the quotas; leave one out, the allocation without each of the twelve channels to the same budget; the inclusion of R7–R12 (at least 1% higher union recall and higher in at least 3 of 4 weeks; R7 and R11 also if they are that much better on their slice, the user's decision 3; R1–R6 are reported and never dropped); the allocation without the failed channels as the proposed union; add one in from R1–R6; the overlap of the channels. **The user chooses the budget** from these tables.
- **Next to them**: v1's six channels at v1's quotas from their frozen files, which must equal v2-s1-m1's record (union recall 0.2524, 307.1 candidates per query, zero-hit share 0.5055, RRF Recall@300 0.2431).
- **How it stays cheap**: a quota is a rank prefix of a file, so every union is a mask on the ranks the files hold; the allocations read counts of pairs by their twelve rank bands and the labels one by one, never the pairs; the RRF order is measured afterwards for each reported union, with one int64 sort key per pair and a torch top-k per chunk on the CPU.
- **Part B, the lock**: `configs/v2/recall.lock.yaml` names every channel of the chosen union with its configuration and quota, R6's model (with its sha256) and update setting, the budget, the commit and the tables it comes from. From then on nothing of recall is selected again. The lock is a file (the user's decision 4).
  - **The user's choice** (2026-12-06; `docs/decisions.md`, "v2-s2-m3: the user's choice of the union, and what parts B and C do with it" and "v2-s2-m3: the union is locked: the argument"): the proposed union of the second run at 1,500, that is R1 100, R2 and R3 whole (cap 100), R5 100, v2's R6 1,350 and R7 100.
  - **The lock is an upper bound with four nested depths** (800, 1,000, 1,200, 1,500): each quota is at most the next depth's, and a quota is a rank prefix, so stage 3 reads every depth from one scored table and decides the depth on the F weeks (§6).
  - **A section `not_candidates`** lists R4 and R8–R12 with their selected configurations and R12's chain: not candidates, kept for stage 3's decision on feature sources.
  - **Part B's check** (`hmrec.union_search.lock_check`, `configs/v2/lock_check.yaml`): the lock applied to the D weeks' files of `scratch/s2m3-ceiling` must reproduce `ceiling_proposed.csv` at every depth, measure and week, or part C does not start. The same job writes the table of the channels outside the lock (the user's addition; it selects nothing).
- **Part C, the frozen candidates of F1–F4 and V1–V4** (its code written while part A runs, built into a second image of the series, and run after the user's choice of the budget):
  - The chain of each channel of the union continues with its selected update, one per week on the T4, from the model that predicts D4: updates on D4, F1–F4 and V1–V3, so that the model that predicts week w is trained only on purchases before w's anchor. Only R6's chain is in the lock; R12's is not continued (the user's choice of 2026-12-06).
  - One CPU job per week generates every channel of the union at its locked quota from the history before the week's anchor, one part per chunk of 5,000 queries (as part A's second run), each folder written once with its record. Each week's R5 factors are kept, so deeper rows of R5 can be read later from the same fit.
  - **For whom** (the user's answer of 2026-12-04): each week's buyers. The job reads the week's query list for that and records each read as "who buys, label sets dropped", as v2-s1-m1 did for the D weeks; it reads nothing else of an F or V week, and the generation itself uses only data before the week's anchor. This is not a use of labels: MAP@12 is defined over a week's buyers; the list decides only for whom candidates are computed, not what they are; and the full-customer run of stage 5 generates for everyone.
  - The candidates go into a new kept state, `states/s2m3-candidates` (the user's answer). The D weeks' files of the union's channels go there too, cut at the locked quotas from part A's second run: a locked quota is a prefix of their files.
  - Checks per week: every output against its record, each channel's lists against the week's queries and its quota, the union's candidates per query at the four depths (a D week's equal to the second run's), and R6's chain against its records and the weeks' vectors.
- **The job plan** (estimates, **planned**; `results/v2_s2_m3/job_plan.csv`, written before any job): part A 2 CPU jobs, 0.76–1.50 USD (the curve job 50–100 minutes, most of it the RRF pass); part C 2 GPU jobs and 9 CPU jobs, 1.60–2.72 USD; in all 13 jobs, 2.36–4.22 USD of the cap of 12.
- **Part A's first run** (2026-12-04; `docs/final_report.md` §4.4, `docs/decisions.md` "v2-s2-m3: part A's results"). **Not used for the decision**: the second run below replaces it.
  - The reference equals v2-s1-m1's record.
  - The curve's union recall at 800, 1,000, 1,200 and 1,500 candidates per query is 0.4414, 0.4871, 0.5265 and 0.5616.
  - By the rule, R7 stays at every budget and R8–R12 fail at every budget, so the proposed union is the allocation of R1–R7: 0.4428, 0.4873, 0.5230 and 0.5548. With R12, the RRF Recall@300 is higher at every budget; it is reported, not part of the rule.
  - The user chooses the budget. Part C's chains then run only for the chains whose channels are in the lock.
- **Part A's second run, at a uniform ceiling** (the user's decision of 2026-12-05, made after the first run's results were seen; `docs/decisions.md`, "v2-s2-m3: part A is run again at a uniform ceiling"; `configs/v2/union_ceiling.yaml`).
  - **Why**:
    - In the first run the channels had unequal maximum cutoffs. R12 reached its 400 at step 21 while its gain was still above R6's next step, so its verdicts at 1,200 and 1,500 depend on that cap.
    - Its single-channel recalls came from three milestones at different K.
    - Nothing showed what one channel alone gives.
  - **Generation**: all twelve channels with their selected configurations up to 1,500 rows per query, for every query of D1–D4. Only the number of rows changes; R2 and R3 lose their cap of 100. A channel returns what exists. The limits inside the configurations (R4's 100 and R10's 250 neighbours per seed, R7's pool of fresh articles, the channels without rows for a customer without history) are reported and unchanged.
  - **Chunks**: every channel is written one part per chunk of 5,000 queries, and the union's material is counted chunk by chunk, so no job holds a whole week of a channel. The files go to `scratch/s2m3-ceiling`.
  - **Table 1**: each channel alone at K = 12 … 1,500 (recall, rows, fill rate, the two slices, hit share; coverage and MAP@12; the pools; check values against the first run).
  - **Table 2**: R6 alone and R12 alone at K = B, every channel but R6 allocated to B, and all twelve, at B = 300, 500, 800, 1,000, 1,200 and 1,500.
  - **Table 3**: the allocation from R2 and R3 whole at 100, every other channel from 0 to 1,500, in steps of 50.
    - The curve stops at its first step above 1,500 candidates per query; every step has its gain per 100 added candidates, and each channel's step at its ceiling is recorded.
    - At 800, 1,000, 1,200 and 1,500: leave one out, inclusion by the unchanged rule, the proposed union, add one in; the per-channel table covers both the curve's and the proposed union.
  - **RRF Recall@300** is measured only for the unions it is reported for. The selection rule, the step, the slices, the RRF order and the reference are the first run's.
  - **Jobs**: four week jobs and one tables job on `c4-highcpu-16`, 2.15–3.52 USD planned (`results/v2_s2_m3/job_plan.csv`, rows "A2"); they ran on 2026-12-05 and cost 4.22 USD computed, above the run's cap of 4 USD (the tables job ran 152 minutes against 45–80 planned; `docs/decisions.md`, "v2-s2-m3: part A's second run, the results"). Then the user chooses the budget and the union again. Until then no lock is written and no part C job runs.
  - **The results** (`docs/final_report.md` §4.4, Tables 9–20):
    - the reference equals v2-s1-m1's record, the seven check values equal the first run's, and R5's refit gives the same recall at 100 and 400. The prefix checks differ only by near-ties at the old files' cuts (R5, R6, R12);
    - no channel reaches 1,500 places in the curve: R6 at most 1,200, R12 900, R1 and R7 100, R5 50; R4 and R8–R11 none;
    - the curve's union recall at 800, 1,000, 1,200 and 1,500 candidates per query is 0.4414, 0.4895, 0.5245 and 0.5727;
    - by the rule R7 stays and R8–R12 fail at every budget, so the proposed union is the allocation of R1–R7: 0.4428, 0.4873, 0.5249 and 0.5702;
    - at the same budget the twelve channels are 1.02–2.66% above R6 alone, and R12 alone is 6.97–8.00% below R6 alone.
- **The close** (2026-12-06; `docs/final_report.md` §4.4–4.5; `docs/decisions.md`, "v2-s2-m3: the union is locked: the argument" and "v2-s2-m3: parts C and D, the results"):
  - **Part B**: the lock was written once from commit `3adce9e`. Its check passed: all 168 rows equal the table (the largest relative difference 7.8e-13).
  - **The channels outside the lock** add few new candidates, or gain less per candidate than R6's last step (0.0143 per 100). R12's few new rows gain more (0.0192–0.0274), but its whole effect at equal budgets is under the rule's 1%.
  - **Part C**: R6's chain over D4–V3, the D weeks copied, and the eight F and V weeks generated for their buyers; the check's 148 rows are all ok. At 1,500 the generated weeks hold 1,474.9–1,499.5 candidates per query.
  - **Jobs**: parts B and C planned 2.84–4.46 USD for 15 jobs (`job_plan.csv`, written before them, scaled by rows and queries) and cost 1.0122 USD computed. The milestone ran 22 jobs, 6.2691 USD of its cap of 12.
  - **The scratch states**: `scratch/s2m3-ceiling` (all twelve channels at 1,500 for D1–D4, possible feature sources) stayed at the close and was deleted on 2026-12-06 too, on the user's word in the task of v2-s3-m1: stage 3 read nothing from it. `scratch/s2m3-union`, the first run's state, was deleted on 2026-12-06 (the user's answer), after its nine tables were found byte-identical to their copies in `results/v2_s2_m3/` and its two job records were copied there.

### 5.7 Stage 3: pre-ranking; v2-s3-m0: the table, the sources, the samples, the untrained baselines, the unit times (m0 closed)

The user's plan and decisions of 2026-12-06 (`docs/decisions.md`, "Stage 3 starts: the plan of the stage and the user's six decisions"); m0's design and its readings: the entry "v2-s3-m0 phase 1". Cost cap of the stage 20 USD (raised to 30 USD on 2026-12-06, §5.8), of m0 5 USD; up to 3 CPU jobs and 2 T4 jobs side by side, each part job writing only its own part.

**The stage's plan** (**planned**):

- **Goal**: cut the locked union (about 1,493 candidates per query at 1,500) to the top 300 per query. The cut of 300 is fixed.
- **Weeks**: to predict week w the pre-ranker is trained on the candidates and labels of the four weeks before w: F1 from D1–D4, F2 from D2–D4 and F1, F3 from D3, D4, F1 and F2, F4 from D4 and F1–F3. Selection is on F1–F4. **No label of a V or T week is read in stage 3.**
- **Arms**: RRF, the R6 order and a linear model are baselines. LightGBM and a COLD-MLP are the two learned arms; neither is the main model in advance (the user's decision 2 of 2026-12-06 adds the COLD-MLP as a comparison; the earlier design left it out). The rule chooses; a tie goes to the cheaper arm.
- **Features**: lookups and dot products only. One base group and four optional groups, G1–G4 (below); all four are tested (decision 1). Candidates come only from the six locked channels; R4 and R12 only score pairs that are already candidates and add no pair.
- **Selection**: Recall@300 pooled by query over F1–F4, with `configs/selection_rule.yaml` unchanged.
- **Slice gates**: retention = a slice's Recall@300 / the slice's union recall. The new-article and the no-history retention must each be at least 0.8 times the arm's overall retention (decision 3). An arm that wins and fails a gate is reported to the user.
- **Depth**: the model scores the union at 1,500 once, and Recall@300 is read at the lock's four nested depths (800, 1,000, 1,200, 1,500). The depth is the shallowest one that no deeper depth beats by at least 1% and in at least 3 of 4 weeks (decision 4); the model is then trained again at that depth to confirm.
- **Queries**: evaluation is on all queries. Sampling queries is a fallback only if a plan made from m0's measured unit times exceeds the cap; then the work stops and the user is asked (decision 5).
- **Milestones**: m0 (this section); m1 the search config committed first, then the learned arms, the feature groups, the depth and the gates, and the user's review; m2 the lock and the top-300 panels of F1–F4. Cost cap 20 USD (decision 6).

**m0's design** (`configs/v2/preranking.yaml`, `configs/v2/preranking_columns.yaml`, `hmrec.preranking`; no learned arm is evaluated in m0; labels of D1–D4 and F1–F4 only, each read recorded):

- **The state**: `states/s3m0-prerank`, a new kept state (**measured** at 29.74 GB after m0). It holds the feature sources this milestone adds, the F weeks' tables and every sample (stage 4 needs the F weeks' samples). The candidates' state and the stage-2 state are read only. Its size is **planned** at 37–75 GB: the F tables 474.8 M rows, the D samples about 134–145 M rows, the F1–F4 samples about 104–112 M rows, at 50–100 bytes per row (no table of this width has been written yet; measured in phase 2), and the sources about 1–2 GB.
- **1. The feature sources**, for D1–D4 and F1–F4, each from the history before the week's anchor:
  - **R6**: the lock's chain vectors (D weeks: the stage-2 state; F weeks: the candidates' state).
  - **R5**: the F weeks' factors are kept in the candidates' state. D1–D4 are fitted again with v1's locked configuration (part C's code) and kept; `r5_refit_{week}.csv` reports how the new fit differs from the D week's frozen R5 candidates (their stored scores, and the lists at quota 100 over A(a)).
  - **R4**: the week's seeds (with their weights) and kept neighbours (with their similarities) from R4's own code with v1's locked configuration: what scores any (customer, article) pair, S(u, j) = Σ over the seeds of q_ui · s(i → j).
  - **R12**: the kept chain continued from its model that predicts D4 with its selected update over D4, F1, F2 and F3 on the T4 (part C's code), and the F weeks' vectors (on the CPU, as part C computed vectors). D1–D4's vectors exist in the stage-2 state.
  - **R11**: the selected statistic (momentum_3d, global) as a value per article.
- **2. The pre-ranking table**: one row per candidate of the locked union at 1,500, built at each week's own anchor, one part per chunk of 5,000 queries (the frozen candidates' chunks), written once. Every column, its group, type and definition: `configs/v2/preranking_columns.yaml`.
  - **Keys**: query_id, article_idx, and the depth: the shallowest of the lock's four depths whose quotas hold the pair.
  - **Base group** (30 columns): each locked channel's rank and raw score; n_channels, best_rank, rrf_score (k 60); the article lookups (item_cnt_1w, item_cnt_prev_1w, item_cnt_4w, item_days_since_first_sale, item_days_since_last_sale, item_discount_ratio, item_price_mean_4w, item_momentum_3d, and the codes of product_type_no, section_no, colour_group_code); the customer lookups (age, user_cnt_4w, user_cnt_52w, user_days_since_last_purchase).
  - **G1**: tt_dot (v2's R6) and wals_dot (R5) for every candidate. **G2**: ui_share_ptype_52w, ui_decay_ptype, ui_share_section_52w, ui_decay_section. **G3**: icf_pair_score, R4's score of the pair (NaN if R4 has none). **G4**: seq_dot, R12's dot (NaN for a customer without an R12 vector).
  - v1's definitions are used, by import, wherever `configs/features.yaml` defines a feature of the same name; v1's code is not modified. No snapshot customer field is a column.
  - The table stores raw values. Normalising a score within a query is done by the model that reads the table, over the candidate set it uses.
  - **The F weeks get the full table. The D weeks get only their sampled rows**, with every column. Each D chunk's full set of pairs is still built in memory, for the RRF check, the misses and the draw. The alternative, a full D table in a scratch state, is **planned** to cost 0.36–0.63 USD more compute (about 445 M more rows at 154–266 k rows per second) and 29–59 GB more storage (0.55–1.1 USD a month while it is kept).
  - Each week's build reports its throughput (rows per second) and its bytes (`prerank_generation_{week}.csv`).
- **3. The training samples**, for D1–D4 and F1–F4 (F4's for the pre-ranker that predicts V1 in stage 4; the user's addition 1 of 2026-12-06): every positive of the union at 1,500, and up to 160 negatives per positive drawn within the query by numpy's `default_rng([seed, query_id])`. A query's rows are stored in drawn order: its positives, then its negatives in the order drawn. So the first 40 or 80 negatives per positive are also valid samples (each row carries `draw` and `query_positives`). A query without a positive in the union gives no row. A positive that recall did not return is never added. Each row carries its depth.
- **4. The untrained baselines on F1–F4**, all queries: RRF over the six channels at each depth with that depth's quotas, and the R6 order (tt_dot of every candidate). For each: Recall@100, @200, @300 and @500, the union recall, the retention at 300, and the new-article and no-history Recall@300 and retention, at the four depths, pooled by query and per week (`baselines.csv`). Next to them, v1's union recall on F1–F4 from v1's own record (`results/m6_candidates.csv`, scope union at v1's quotas, 480 places); v1 is not recomputed.
  - **The check on D1–D4**: the RRF Recall@300 pooled over D1–D4 at the four depths must equal the lock's values (0.2746, 0.2696, 0.2628, 0.2525) within a relative 1e-9 (`rrf_check.csv`). It is computed from the table's own columns (the pairs, the ranks, the depth), on every pair of every chunk. The F weeks' jobs start only after it holds.
- **5. The unit times of the two learned arms** (time only: no recall is computed, no F label is read, no model is kept):
  - **LightGBM**, the plan's default: binary, 63 leaves, 300 trees, learning rate 0.1, 80 negatives, the base group. Trained for the target F1 on D1–D4's samples and scored on F1's full table, on `c4-highcpu-16`.
  - **COLD-MLP**, ported from the reference repository (commit `1de8da3`, `src/hmrec/neural_preranker/`) with its reference settings: a squeeze-excitation gate over the values, the missing flags and three 8-dimensional category embeddings; residual layers of 128 and 64 with LayerNorm, SiLU and dropout 0.1; loss 0.7 row-wise BCE plus 0.3 per-query softmax cross-entropy; AdamW at 0.002 with weight decay 1e-4; 5 epochs; whole-query batches of about 4,096 rows; z-scores clipped to [-10, 10] with missing flags. Trained once for F1 on the T4, then F1's full table scored. One epoch on the CPU, for speed only.
  - Each run reports the seconds of reading, preparing, training and scoring, the rows per second and the peaks (`timing_{arm}.csv`), and the memory of each step (`timing_memory_{arm}.csv`: reading the samples, building the Dataset or the inputs, training, scoring; the user's addition 2 of 2026-12-06). The report estimates the same peaks at 160 negatives per positive, m1's option, with a way to fit them under the memory line without changing any result.
- **6. The labels the locked union does not return**, on D1–D4 only: v2-s1-m1's breakdown (the article's freshness, its pool membership, the customer's earlier purchases of the same product or product type) and the customer's history slice, pooled and per week (`misses.csv`).
- **The jobs** (`results/v2_s3_m0/job_plan.csv`, written before any job; **planned**): 12 jobs, 1.78–3.72 USD of the cap of 5. They are:
  - R12's chain on the T4;
  - one CPU part job per D week, then the RRF check on the laptop;
  - one CPU part job per F week, after the chain and the check (each writes its samples too);
  - three timing jobs: LightGBM on the CPU, the COLD-MLP on the T4, and its CPU epoch.

  Each job's time limit is the lower of twice its planned high and what the cap has left.
- **Tests**:
  - no lookup and no R4 source reads data at or after its anchor (poison rows);
  - the lookups equal v1's features of the same name;
  - the table's pairs of a week equal the lock applied to the frozen candidates;
  - the depth column agrees with the nested quotas;
  - the nested samples are prefixes;
  - the baselines' sums by hand;
  - the D/F label entry refuses V and T weeks before anything is read.

- **The results** (**measured**; `docs/final_report.md` §5.1, `docs/decisions.md`, "v2-s3-m0: the results"):
  - **The RRF check holds**: the table's RRF Recall@300 of D1–D4 equals the lock's values at the four depths, within a relative 2.1e-16.
  - **The table**: 474.8 M rows of F1–F4, at 390–432 k rows per second, 37.3–37.6 bytes per row. The samples: 228.4 M rows. The state: 29.74 GB.
  - **The sources**: the D weeks' R5 fit equals the frozen R5 scores, and every R6 and R5 dot equals its stored score. R12's chain was continued over D4–F3.
  - **The untrained baselines, F1–F4 pooled, Recall@300 at 800 / 1,000 / 1,200 / 1,500**:
    - the union recall is 0.4487 / 0.4936 / 0.5314 / 0.5784;
    - RRF: 0.2816 / 0.2773 / 0.2707 / 0.2631;
    - the R6 order: 0.2777 at every depth.

    The R6 order fails the new-article gate at 1,500. v1's union recall on F1–F4 is 0.2561–0.2633.
  - **The unit times** (66.8 M training rows):
    - LightGBM: 230.2 s for 300 trees on the CPU;
    - the COLD-MLP: 161.6 s per epoch on the T4, 245.0 s on the CPU;
    - scoring F1's table: 170.9 s (LightGBM) and 73.1 s (the COLD-MLP on the T4).

    At 160 negatives the reading would pass the memory line as written (about 31–33 GB, estimated). Allocating the arrays once and filling them by part, building the Dataset from one array and computing the moments on column views fit it under the line (about 16–20 GB) without changing a result; this is checked in m1 before such a run.
  - **Jobs**: 15 (3 first attempts stopped and were run again), 1.3124 USD computed against 1.78–3.72 planned.

### 5.8 v2-s3-m1: the search of the two learned arms, the feature groups, the depth and the gates

The user's design of 2026-12-06 (`docs/decisions.md`, "v2-s3-m1: the search's design (the user's decisions)"); its config is `configs/v2/preranking_search.yaml`, committed before any learned arm is evaluated; phase 1's code and readings: the entry "v2-s3-m1 phase 1". The stage's cost cap is 30 USD (raised from 20 on 2026-12-06); m1's cap is 27 USD. Up to 3 CPU jobs and 2 T4 jobs side by side, each writing only its own run. **No label of a V or T week is read. Nothing is locked in m1**: it stops for the user's review, and m2 writes the lock.

**The rule** (**planned**): `configs/selection_rule.yaml`, unchanged, on Recall@300 pooled by query over F1–F4, all queries, at the depth of 1,500. To predict week w a model is trained on the samples of the four weeks before w (§5.7). The rule has two forms:

- a parameter ordered by cost (trees, epochs, negatives, leaves, depth): the cheapest value that no costlier value beats by at least 1% and in at least 3 of 4 weeks;
- any other parameter: the incumbent stays unless an option beats it by at least 1% and in at least 3 of 4 weeks.

When a COLD-MLP run is compared with another training or another arm, the 1% becomes the larger of 1% and the COLD-MLP's seed spread (C1). The six design rules:

1. every default has a source (v1's selected value or the reference setting);
2. grids are spaced by ratio;
3. trees and epochs are read finely from one training;
4. an edge value that beats its inner neighbour calls for one more step outward, at most two;
5. the COLD-MLP's learning rate is refined at the geometric midpoints around its best value;
6. the search goes stage by stage, and a stage's winner is the incumbent of the later stages.

**LightGBM** (on `c4-highcpu-16`; its histogram mode is the faster of row-wise and col-wise in a time-only run before the search, and only L1's runs and L7's final curve are read every step: every other run is read once, at its own trees), from the incumbent binary, learning rate 0.1, 63 leaves, min_data_in_leaf 500, 80 negatives, the base group, the three codes categorical, no bagging or feature sampling:

| Stage | What | Grid (edge steps) | Form |
|---|---|---|---|
| L1 | learning rate × trees | 0.05 to 1,200 trees (read every 100), 0.1 to 600 (50), 0.2 to 300 (25) | trees by cost per rate, then the rate by its trees |
| L2 | feature groups | G1, G2, G3, G4 added in order | incumbent, one group at a time |
| L3 | objective | lambdarank (truncation covers the sampled list) | incumbent |
| L4 | leaves | 31, 127 (15, 7; 255, 511) | cost |
| L5 | min_data_in_leaf | 125, 2,000, 8,000 (31, 8; 32,000, 128,000) | incumbent |
| L6 | negatives per positive | 40, 160 (20, 10; 320 only if 160 beats 80, after a new draw) | cost |
| L7 | the final configuration | its trees read again to its rate's maximum; one model without each kept group (ablation); the linear baseline on its feature set | cost (trees) |

**The COLD-MLP** (on the T4), from m0's reference settings (learning rate 0.002, hidden 128 and 64, listwise weight 0.3, 5 epochs), on the groups L2 kept, 80 negatives:

| Stage | What | Grid (edge steps) |
|---|---|---|
| C0 | engineering: the inputs and the per-batch group indices prepared ahead of the loop; the losses and scores equal m0's code's | — |
| C1 | seeds 42, 43, 44: the seed spread | — |
| C2 | learning rate | 0.001, 0.004 (0.0005, 0.00025; 0.008, 0.016), then b / √2 and b × √2 around the best b |
| C3 | hidden layers | 256 and 128 |
| C4 | listwise weight | 0, 0.01, 0.1, 1.0; 0.55 if 0.3 and 1.0 differ by more than the spread |
| C5 | the final configuration | trained once to 8 epochs if it chose its 5th |

Every neural run is read after every epoch; its epoch by the cost-ordered rule. **The gate after C1** (the user's instruction of 2026-12-06): C1's three seeds run as one job per target week sharing the copied and prepared inputs and the scoring pass, as soon as L2 has fixed the groups; when C1 is done the user gets its report, and C2–C5 wait for the user's decision (`cold_mlp.after_c1: wait`). LightGBM's stages do not wait.

**The arms, the gates and the depth** (**planned**):

- **The arms**: RRF, the R6 order, the linear model, LightGBM's final configuration and the COLD-MLP's. They are ordered by measured cost per week (training plus scoring at their machines' prices), and the cheapest arm that no costlier arm beats is chosen.
- **The two learned arms' final configurations** are scored on every candidate of F1–F4 (the scores are kept). They report Recall@100, @200, @300 and @500, the retention, and the new-article and no-history Recall@300, retention and gate (0.8 times the arm's overall retention), all at the four depths.
- **The depth** of the chosen arm: the shallowest depth no deeper one beats. A learned arm is then trained again at that depth, and both numbers are reported.

**Memory and speed** (**planned**):

- **LightGBM**: the Dataset is built from the samples' files one at a time, so the raw rows are never held whole.
- **The COLD-MLP**: the inputs are prepared once into arrays allocated once, with the moments streamed in m0's blocks.
- **The check**: both are shown equal to m0's readers on the full 80-negative data (a byte-equal Dataset; equal moments and inputs) before any 160-negative run.
- **The record**: every run reports the seconds of reading, preparing, training and scoring, the rows per second, the peak memory and its computed cost.
- **Local copies** (added in phase 1, before any learned arm): a target reads the folders it needs (its samples, its table) from copies on the local disk, each file's sha256 checked against its record while copied. Reading a table's columns straight from the bucket's mount took 1,176.6 s on the T4's machine in the first time-only run, against 3.4 s on the CPU's (`results/v2_s3_m1/timing_cold_mlp.csv`, `timing_scoring_lightgbm.csv`).

**The jobs**: one job per run. The search's plan (`hmrec.preranking.search_plan`) names the runs that can start from the results in the state, and a job refuses any other. **The plan of phase 2** (`results/v2_s3_m1/job_plan.csv`, from the time-only runs' rates): 31 base jobs at 24.67–54.06 USD and up to 30 conditional jobs at 14.45–46.29 USD (**planned**), above m1's cap of 27 USD; phase 2 waits for the user's choice. The user kept the cap and every grid and made three changes (`docs/decisions.md`, "the user's three changes before phase 2"): after them the plan after L1 projected 11.96 USD. **Measured so far** (`docs/decisions.md`, the entries of L1 and of L2–L7 and C1): LightGBM's final configuration is binary, rate 0.2, 25 trees, 31 leaves, min_data_in_leaf 500, 40 negatives, the base group and G3, at 0.31243; C1's seed spread is 0.00488. **The user stopped the COLD-MLP at C1's default** (2026-12-07; it was not tuned, a limit) and added two LightGBM runs outside the search (A and B). **The results** (`docs/final_report.md` §5.2): the arm by the rule is LightGBM (0.31243 at 1,500), the depth by the rule is 800 (0.31153 read, 0.31213 trained again), and both gates pass. Runs A and B beat the final configuration (+3.41% and +2.34%); at the review the user chose A, which m2 locked (§5.9). m1 cost 9.9349 USD. Phase 1 runs two time-only jobs (no recall, no F label): `time-lightgbm` (the reader check and the unit times of each kind of variant) and `time-cold_mlp` (C0's inputs check and seconds per epoch). The job plan of phase 2 is made from their rates (`results/v2_s3_m1/job_plan.csv`).

### 5.9 v2-s3-m2: the lock of the pre-ranker and the top-300 panels of F1–F4 (closed)

The user's choice and plan of 2026-12-07 (`docs/decisions.md`, "v2-s3-m2: the user's choice of run A, and the design of m2"); its config is `configs/v2/prerank_panels.yaml`, committed before m2's first job. m2's cost cap is 2 USD. **No label of a V or T week is read**, and stage 4 is not started.

**The choice** (the user's): m1's run A, outside m1's committed search, replaces the rule's final configuration: LightGBM on the base group with G1–G4, lambdarank, learning rate 0.1, 50 trees, 63 leaves, min_data_in_leaf 500, 40 negatives per positive. It beats the rule's final configuration by 3.41% and B (without G4) by 1.04%, both in all four weeks; 200 trees would add 0.96%, under 1%, and lower the no-history gate ratio to 0.798. **Caveats**: A was chosen after the F1–F4 results of about 30 configurations were seen, so its gain may be slightly optimistic; its no-history gate ratio is 0.805; G4 is R12's dot product, so R12's chain must be continued for every later week.

**The steps** (each a job on `c4-highcpu-16` that `hmrec.preranking.panel_plan` names when it can start):

1. **The scoring** (`m2-final-A`): A's models of m1 read at 50 trees score every candidate of F1–F4; the scores are kept. It reports Recall@100, @200, @300 and @500, the retention and the two slices at the four depths, and must equal A's record at 1,500.
2. **The depth**: the unchanged depth rule (the shallowest depth no deeper depth beats by at least 1% and in at least 3 of 4 weeks). **If a gate fails at that depth, m2 stops.** Below 1,500, A is trained again at the depth to confirm (`m2-depth{d}-A`) and its gates are checked again; at 1,500 A's own models are the lock's.
3. **The lock**: `configs/v2/prerank.lock.yaml`, written once on the laptop from committed tables. It names the arm, the configuration, the feature columns, the depth, the sampling, the training window, the cut of 300, each week's model with its sha256, the measured values, the commits and the tables.
4. **The panels** (`m2-panels`): for each F week, the lock's model (trained on the four weeks before it) keeps the top 300 of each query among the candidates at the locked depth, with its score and rank, written once. Checks: each panel's Recall@300 equals the scoring's value, at most 300 rows per query, and only F labels are read.

**The job plan** (`results/v2_s3_m2/job_plan.csv`): 0.22–0.35 USD without the retraining, 0.38–0.61 USD with it.

**The results** (2026-12-07; `docs/final_report.md` §5.3, `docs/decisions.md`, "v2-s3-m2: the results"):

- **The scoring**: A's Recall@300 is 0.32103, 0.32194, 0.32235 and 0.32309 at 800, 1,000, 1,200 and 1,500, equal to A's record at 1,500.
- **The depth is 800**: the deeper depths gain 0.29–0.64%. Both gates pass (new-article ratio 1.034, no-history 0.880). The new-article Recall@300 is 5.8% below 1,500's.
- **Trained again at 800**: 0.32055, and the gates pass (1.037, 0.870).
- **The lock**: `configs/v2/prerank.lock.yaml`, written once: LightGBM, run A at 50 trees, 38 columns, depth 800, the cut of 300, the models of `m2-depth800-A`.
- **The panels**: the top-300 panels of F1–F4 hold 300 rows for each of 319,512 queries, each equal to the model's record.
- **Cost**: m2 cost 0.4204 USD; stage 3 cost 11.6677 USD of its cap of 30.
- **Stage 3 is closed.**

### 5.10 Stage 4: ranking; v2-s4-m0: the V weeks' panels, the wide table and samples, the untrained baselines, the unit time (m0 closed)

The user's task and eight decisions of 2026-12-07 (`docs/decisions.md`, "Stage 4 starts: the user's eight decisions of 2026-12-07"); m0's design: the entry "v2-s4-m0 phase 1". The stage's cost cap is 30 USD and m0's is 6 USD. Up to 3 CPU jobs run side by side. The T4 quota of 4 was granted on 2026-12-08, and m0 runs one T4 job (decision 6). **No label of a T week is read in stage 4.**

**The stage's plan** (**planned**):

- **Goal**: rank each query's top-300 panel (§5.9) and keep the Top-12.
- **Weeks**: to predict week w, the ranker is trained on the panels and labels of the four weeks before w: V1 from F1–F4, V2 from F2–F4 and V1, V3 from F3, F4, V1 and V2, V4 from F4 and V1–V3.
- **Selection**: on V1–V4 by `configs/selection_rule.yaml` unchanged, on MAP@12 pooled by query with every query in the denominator. The new-article and no-history slices are reported.
- **Arms** (decisions 2 and 3): LightGBM, DCNv2 and one blend; none is the main model in advance.
  - **The blend** is committed in m0 (`configs/v2/ranking.yaml`): each arm's scores are standardised within the query over the panel's rows (z = (s − mean) / std, z = 0 for equal scores), and blend = 0.5 · z_LightGBM + 0.5 · z_DCNv2, ties by `article_idx` ASC.
  - It replaces the best single arm only by the rule; otherwise the single arm stays.
  - **In m3 it is judged on three seeds** (the user's decision 2 of 2026-12-09): its statistic is the mean of the three blends' pooled MAP@12 (S2-f1 at 600 trees with each seed's DCNv2), and its weeks are the weekly means. It replaces the best single arm only if that mean is at least 1% higher and higher in at least 3 of 4 weeks. The three preliminary blends of phase A are +1.57%, +1.25% and +0.91% over S2-f1 at 600, so one seed would decide by chance. The final system serves one DCNv2 model a week (seed 42); the three seeds are for the selection.
- **Baselines**: the pre-ranker's order, the RRF order of the panel's rows, and the upper bound of MAP@12 given the panel. v1's record is quoted next to them, not run again.
- **Features** (decision 5): `configs/v2/ranking_columns.yaml`, committed before m0's first job and never changed after a result. 73 columns, computed on the panel's 300 rows per query, each before the week's own anchor:
  - **F0 (64)**: v1's features that still exist. That is v1's 71 without the four snapshot fields, `icf_rank`, `icf_score` and `pop_is_fallback` (v2's R1 has no fill-in row). The channel columns and the two dots come from the pre-ranking table, and the five history features use the last 50 purchases and v2's R6 vectors.
  - **F1 (5)**, from the pre-ranking table: `r7_rank`, `r7_score`, `item_momentum_3d`, `icf_pair_score`, `seq_dot`.
  - **F2 (2)**: the panel's score and rank, out of sample in every week.
  - **F3 (2)**, tested as a group: R8's and R10's own scores of the pair, NaN where the channel gives none. R8's is also NaN for a customer without any line in its 365-day window, whose affinity is 0 / 0 (the user's answer 2 of 2026-12-08).
  - **Not read**: `tt_score` and `wals_score`.
  - Upstream scores are stored raw. The LightGBM ranker reads them raw; S2b of m1 tested added within-query z-scores, and they did not pass (§4, §5.11).
- **The search rules** (decision 7):
  - a coarse grid first, refined only where the surface is not flat;
  - after the staged search, one pre-registered combined run: every option above the incumbent in at least 3 weeks, together, against the incumbent by the unchanged rule;
  - the seed spread is measured before any selection among stochastic models;
  - every cost plan gives a realistic and a worst-case number from whole-training rates.
- **DCNv2** (decision 4) is ported and timed at the start of m2, not in m0. Then the reference settings run with 3 seeds, read after every epoch, and the work stops for the user before any search.
- **Milestones** (decision 8): m0 (this section); m1 the LightGBM ranker (§5.11); m2 DCNv2 (§5.12); m3 the arms side by side, the slices and the lock.
- **For m3** (the user's decisions 1 and 2 of 2026-12-09, made after m1's results):
  - the LightGBM arm S2-f1 is read at 600 trees, not at the rule's 400 (0.034208 against 0.033916, higher in all four weeks). The like-for-like comparison with v1 stays +3.64%, both read by v1's rule;
  - two diagnostic runs are added, F0+F1+F2 and F0+F1+F3 on S2-f1's settings. They are reported only and select nothing: all four groups together are 1.18% below F0+F1, worse in 3 weeks, and m1's runs cannot say which group causes it.
- **What "v1's configuration" means in m1**: v1's hyperparameters on F0, not v1's features column by column (decision 5). The v1 comparison of the final test keeps v1's 71 features (§5.1).

**m0's design** (`configs/v2/ranking.yaml`; **planned**; no learned ranker is evaluated in m0):

1. **R12's chain**: from stage 3's model that predicts F4, R12's locked update on F4, V1, V2 and V3 in order, on the T4. Each of V1–V4 then has a model trained only on purchases before its anchor, kept in the new state. Each read of a week's purchases is recorded first.
2. **The V weeks' pre-ranking tables**: by v2-s3-m0's code and columns. Every pair of the locked union at 1,500 gets each channel's rank and score, the depth, `n_channels`, `best_rank` and `rrf_score` over the six channels at 1,500, as for an F week. Then only the rows with depth ≤ 800 are kept, and the other columns are added. So `pop_rank` and `pop_score` come from R1's list of 100, though R1 has no quota at depth 800.
   - **The check**: the same path runs on F4 first (into `prerank/F4/` of the new state). Its table must equal stage 3's F4 table at depth ≤ 800, and its samples the rows the lock reads from stage 3's F4 samples, every column value for value, with two exceptions. `seq_dot` and `icf_pair_score`, whose sources are computed again, may differ within 1e-5 relative. The four float sums (`item_price_mean_4w`, `item_discount_ratio`, `ui_decay_ptype`, `ui_decay_section`: float64 sums or means of a multi-threaded `group_by`) may differ by one float32 rounding, within 1e-6 (`configs/v2/ranking.yaml`: `float_sums`). The not-bit-equal values of every column are reported.
   - Any other difference stops m0 before the V weeks' jobs.
3. **The pre-ranker's V samples and models**:
   - **The samples** follow the lock's sampling: m0's draw on every pair at 1,500, then the positives and the first 40 × P negatives with depth ≤ 800.
   - **F4's model is trained again first**, and its sha256 must equal the lock's.
   - **The four models** follow: V1 from F1–F4, V2 from F2–F4 and V1, V3 from F3, F4, V1 and V2, V4 from F4 and V1–V3, each with its sha256. V4's samples serve the pre-ranker that predicts T1.
4. **The V panels**: the top 300 of every query, with score and rank, written once. The report gives Recall@300, the union recall at depth 800, the retention, and the two slices with their gate ratios, per week and pooled, next to F1–F4's values. They are reported only: the lock does not change.
5. **The wide table** of the eight panels (F1–F4, V1–V4): one part per panel part, written once, within the memory line.
   - **Checks**: the rows equal the panel's pairs. The columns shared with the pre-ranking table are equal to it, the four float sums within one float32 rounding (1e-6). `pop_bucket_score` equals `pop_score` on R1's rows (within 1e-5). R6's article vectors have norm 1. The pair scores of R8 and R10 equal the channels' own output on one part.
   - **No fill-in row**: each job counts the frozen R1 rows with `pop_is_fallback` set, and stops if one exists.
   - **Statistics**: the per-column statistics are written to a table.
6. **The ranker's samples**: one set per panel week, aligned row for row with the wide table's parts.
   - **Columns**: `label`, `query_positives`, and `negative_order`, v1's draw seeded by (42, query_id): −1 for a positive.
   - **The two readings m1 compares**:
     - 40 negatives per positive: `negative_order` < 40 × `query_positives`;
     - the whole panel: every row of a query with a positive.
   - A query without a positive in the panel gives no training row (v1's rule).
7. **The untrained baselines on V1–V4**: MAP@12 per week, pooled by query and as the weekly mean, of three orders:
   - the pre-ranker's order;
   - the RRF order (`rrf_score` DESC, `best_rank` ASC, `article_idx` ASC);
   - the upper bound, AP@12 = min(h, 12) / min(12, |G_q|) with h the query's positives in the panel.

   The slices:
   - **no-history**: MAP@12 over the queries without a purchase before the anchor;
   - **new-article**: for each query with a label first sold at most 28 days before the anchor, AP@12 of the same top 12 against those labels only.

   v1's record is quoted, not run:
   - stage 1's pooled 0.032713 (`results/v_phase_metrics.csv`);
   - the weeks of v1's configuration on the v2 runtime, 0.030109, 0.031305, 0.035184 and 0.034777 (`results/v2_s1_m1/s1m1-v1-baseline/metrics.csv`; pooled 0.032724, derived by query count).
8. **The unit time of the LightGBM ranker**:
   - **What runs**: v1's locked hyperparameters (through `hmrec.ranker.v2_entry`) on F0, trained for V1 on the samples of F1–F4 at 40 negatives, to 1,000 trees (seconds after every 100). Then V1's wide table is scored.
   - **What is reported**: the seconds and the peak memory of each step.
   - **Nothing is kept**: no score is evaluated or kept, and no V label is read.

- **The states**:
  - **Read, never written**:
    - `states/s2m3-candidates`;
    - `states/s2m0-recall`, for R12's settings and tables;
    - `states/s3m0-prerank`;
    - `states/s3m1-search`.
  - **New**: `states/s4m0-ranking`, **planned** at 25–35 GB, mostly the V tables (about 8.9 GB) and the wide table (186.1 M rows, 12–16 GB).
- **The labels read in m0**, each read recorded first through a new entry for F and V weeks (`hmrec.eval.fv_week_labels`, which refuses D and T weeks):
  - **F labels**: F4's for the check, and F1–F4's for the ranker's samples;
  - **V labels**: the pre-ranker's samples, the panels' reported recall, the baselines, and the ranker's samples of V1–V4. m1 needs these samples, and V4's serve the final test. The task's first list omitted them by mistake (the user's answer 1 of 2026-12-08).
- **The jobs** (`results/v2_s4_m0/job_plan.csv`): 18 jobs at 2.27 USD realistic and 5.33 USD worst case, the worst case including two CPU jobs run again, against the cap of 6. Each job's time limit is the lower of twice its worst case and what the cap has left.
- **Phase 1 stopped for the review**, which approved it on 2026-12-08 with four answers (`docs/decisions.md`). Phase 2 wrote the code (`hmrec.ranking`) and ran the jobs.

**The results of m0** (2026-12-08; **measured**; `docs/final_report.md` §6.1, `docs/decisions.md`, "v2-s4-m0: the results"):

- **The check of F4 passed, every value bit-equal**: the V path reproduces stage 3's F4 table and samples exactly, so the float-sum allowance was never used. F4's model trained again has the lock's sha256.
- **The V panels**: 300 rows for each of 300,764 queries. Pooled Recall@300 is 0.33183, 3.52% above F1–F4's 0.32055, and both gates pass in every V week.
- **The wide table**: 186.1 M rows of the eight panels, 80 bytes a row; every check passed. No R1 fill-in row exists.
- **The samples**: 56.3% of the queries have a positive in their panel. The 40-negative reading holds 26.2 M rows, the whole panel 104.8 M.
- **The untrained baselines on V1–V4** (MAP@12, pooled):
  - the pre-ranker's order: 0.030259;
  - RRF: 0.021597;
  - the upper bound given the panel: 0.333968;
  - v1's record, for comparison: 0.032713.
- **The unit time**: v1's hyperparameters on F0 train 1,000 trees on 13.4 M rows in 382.8 s and score a V week in 138.9 s.
- **Cost**: 20 jobs (two stopped and run again), 1.3037 USD against 2.27–5.33 planned.
- **m0 is finished.** m1 started on 2026-12-08 (§5.11).

### 5.11 v2-s4-m1: the search of the LightGBM ranker

The user's task and decisions of 2026-12-08 (`docs/decisions.md`, "v2-s4-m1 starts: the user's decisions and the rules of the search of the LightGBM ranker"); its config is `configs/v2/ranking_search.yaml`, committed before the first job; phase 1's readings, reader and code plan: the entry "v2-s4-m1 phase 1"; the review: the entry "v2-s4-m1: the review of phase 1". m1's cost cap is 15 USD (decision 3). Up to 3 CPU jobs run side by side; no GPU job. **m1 runs no DCNv2 and no blend, and writes no lock** (the lock is m3's). **No label of a T week is read**; the V labels are read to evaluate every run, each read recorded first.

**A run** (**planned**):

- **Training**: a configuration is trained once for each target (V1 from F1–F4, V2 from F2–F4 and V1, V3 from F3, F4, V1 and V2, V4 from F4 and V1–V3) on m0's samples and wide table, read without writing them. It scores every row of the target's panel.
- **Fixed from v1's lock** (through `hmrec.ranker.v2_entry`; not searched): lambdarank, the truncation level 30, feature and bagging fractions 0.8, the six article codes as categories, the row-wise histograms, the four-week window. A run changes only what its stage names.
- **The reader**: every column is read raw by default, as stage 3's reader did (the user's answer 1 of 2026-12-08). Only S2b adds within-query z-scores next to the raw columns.
- **The statistic**: MAP@12 pooled by query over V1–V4, every query in the denominator; the weekly values, the weekly mean and m0's two slices are reported next to it.
- **The trees, by v1's rule**: with P(k) the pooled MAP@12 with the first k trees at the reading points, k* is the smallest k with (max P − P(k)) / max P < 1%. The scores come from one pass over the trees (v1's staged scoring).
- **The extension**: a run the rule would make the incumbent whose k* is its last reading point is trained once more to 1.5 times its trees; if k* is still the last point, m1 stops and asks.

**The stages** (**planned**):

| Stage | Candidates, in order | Against | Edge step (D3) |
|---|---|---|---|
| S0 | v1's hyperparameters (0.05, 31 leaves, min_data_in_leaf 500) on F0, 40 negatives, 1,000 trees read every 100, LightGBM seeds 42, 43, 44 | — (seed 42 is the first incumbent) | — |
| S1 | learning rate 0.1 (500 trees by 50), 0.2 (250 by 25) | 0.05 | 0.025 with 2,000 trees if 0.05 wins; 0.4 with 125 if 0.2 wins |
| S2 | F0+F1, F0+F2, F0+F3, F0+F1+F2+F3 | F0 | — |
| S2b (added at the review, before any result) | the incumbent's columns plus, for each continuous upstream score among them (the channel scores, the dots, the pair scores, `prerank_score`), its z-score within the query over the panel's rows (NaN stays NaN; all-equal values give 0); the raw columns stay | the incumbent | — |
| S3 | num_leaves 15, 63 (min_data_in_leaf 500); min_data_in_leaf 125, 2,000 (31 leaves) | (31, 500) | 7 or 127 leaves; min_data_in_leaf 31 or 8,000 |
| S4 | 80 negatives per positive, the whole panel | 40 | none |
| S5 | the combined run (D4), once | the final incumbent | — |

**The rules** (the user's, D1–D5):

- **D1**: `configs/selection_rule.yaml` unchanged, with the margin max(1%, the relative seed spread of S0). Within a stage, v1's rule for several candidates in the listed order: those within 1% of the best passing one are about equal, and the first listed wins.
- **D2**: the incumbent changes only when a candidate passes; a cheaper candidate that only ties is reported with its cost and goes to D4.
- **D3**: if a stage's winner is at an edge of its grid, one more step outward, compared with the winner by D1.
- **D4**: for each parameter (S2b's reader is one if it was above the incumbent in at least 3 weeks without passing), the best value above its stage's incumbent in at least 3 weeks that was not adopted; all of them together, in one run, against the final incumbent by D1. No such value, no S5.
- **D5**: one machine type and thread count for every comparison (`c4-highcpu-16`).
- **The seed spread** is measured on the reference only; the final configuration's is measured in m3, with the arms side by side (decision 4).

**Phase 2 stops only if** the plan, recomputed from S0's measured times, puts the realistic cost of what is left above what the cap has left (checked after S0 and after every stage's decision); a k* is the last reading point after the extension; or a check fails or a job would pass the memory line.

**What m1 keeps**: a new state, `states/s4m1-lgb`. For every run: the curves, k*, the pooled and weekly values, the slices, the seconds, the memory and the cost per week. The reference's and the final incumbent's scores of every V1–V4 panel row (for m3's blend); the final incumbent's gain importance by column and group, and its differences from the reference, the pre-ranker's order and v1's record on the v2 runtime; a table of every stage's decision. The selected configuration is reported, not locked.

**Why S2b** (the user's answer 2 of 2026-12-08): the scale of the continuous upstream scores drifts from week to week (the weekly chains of R6 and R12, a pre-ranker retrained every week). m0's weekly means of `prerank_score` are 0.216, 0.105 and −0.123 in F1, V1 and V4, and of `tt_dot` 0.464, 0.447 and 0.422 (`results/v2_s4_m0/wide_stats_*.csv`). Ranks do not drift, but `seq_dot`, `wals_dot` and the pair scores have no rank column.

**The job plan** (`results/v2_s4_m1/job_plan.csv`, from m0's unit time; **planned**; with S2b's row): realistic 20 jobs, 15.2 CPU hours, 11.91 USD; worst 24 jobs, 44.2 CPU hours, 34.59 USD, above the cap, which rule E guards. If S1 adopts 0.025 with 2,000 trees, S2–S5 alone would cost about 13.6 USD (derived) and the check after S1 stops phase 2.

**Phase 1 was approved on 2026-12-08** with S2b added (the user's five answers).

**Results** (**measured**, 2026-12-08; `docs/final_report.md` §6.2, `results/v2_s4_m1/`; the decisions entry "v2-s4-m1: the results"):

- **The reference** (S0-seed42 at k* 500): 0.033040 MAP@12 pooled on V1–V4. The relative seed spread of three LightGBM seeds is 0.001660, so the margin is 1%.
- **The decisions**: S1 kept 0.05 (0.1 −0.39%, 0.2 −1.17%; the edge step 0.025 +0.31%). **S2 adopted F0+F1** (+2.65%, all four weeks). S2b's z-scores (+0.38%, 4 weeks), S3's four arms (+0.01% to +0.59%), S4's 80 negatives (+0.06%) and the whole panel (−1.40%) did not pass. S5 combined the five values of D4 (0.025 with 2,000 trees, F3, the z-scores, 15 leaves, min_data_in_leaf 2,000) and gave +0.20% in all four weeks, below the margin. No run needed the extension.
- **The selected configuration is S2-f1 at 400 trees**: v1's hyperparameters on F0+F1 (69 columns), the raw reader, 40 negatives. It scores **0.033916**: +3.64% over v1's trained ranker on the v2 runtime and +12.09% over the pre-ranker's order, higher than both in every week. It is reported, not locked; the lock is m3's. Its kept scores and the reference's are in `states/s4m1-lgb` for m3's blend.
- **The reader**: S2b did not pass, so the ranker reads raw upstream scores. The z-score of `prerank_score` was not tested: F2 was not adopted (§8).
- **Cost**: 20 jobs, 10.0964 USD computed of the cap of 15, at 0.85 of the realistic plan; rule E never stopped phase 2. No T week was touched.

### 5.12 v2-s4-m2: DCNv2, phases A and B

The user's task and decisions of 2026-12-09 (`docs/decisions.md`, "v2-s4-m2 starts" and "v2-s4-m2 phase 1"). Phase A's config is `configs/v2/ranking_dcnv2.yaml`, committed before the first job. Phase A's cap is 8 USD (decision 3).
- **What it does**: it ports DCNv2, measures its unit times, runs the reference settings with three seeds on V1–V4, and writes the gate report. Then it stops for the user, who decides whether DCNv2 is searched (phase B) and with which grid.
- **What it does not do**: it selects nothing, searches nothing and writes no lock. **No label of a T week is read**; the V labels are read to evaluate every run, each read recorded first.
- **The device** (decision 4): DCNv2 trains and scores on the T4. One CPU epoch is measured for speed only (§4).

**The model and its inputs** (**planned**; the reference repository, commit `1de8da3`, read only):

- **The inputs are the LightGBM arm's**, so the two arms differ in the model only:
  - the 69 columns of F0+F1 of m0's wide table (63 numeric, 6 article codes);
  - m0's samples at 40 negatives per positive;
  - m1's targets and windows (V1 from F1–F4, …, V4 from F4 and V1–V3).

  Every input folder is copied to the local disk first, each file checked against its record's sha256.
- **The transform** (the reference's, as stage 3 ported it):
  - each numeric value v of column j becomes z_j = clip((v − mean_j) / std_j, −10, 10), with the float64 moments of the column's finite values over **the target's training rows only** (never a row of the target week; the population std, 1 for a constant column);
  - z_j is 0 where v is missing, and a flag m_j = 1 marks it;
  - each code becomes a row of an 8-dimensional embedding (row 0 for a missing or unknown code).

  The input is 2 × 63 + 6 × 8 = 174 numbers.
- **The model** (low-rank DCNv2 with a parallel deep branch), with x_0 the input:
  - three cross layers, x_{l+1} = LayerNorm(x_l + x_0 ⊙ (U_l V_l x_l + b_l)), with V_l: 174 → 32 and U_l: 32 → 174 (rank 32);
  - a deep branch from x_0: [Linear, LayerNorm, SiLU, Dropout 0.15] to 256, then to 128;
  - one logit s = w · [x_3, deep(x_0)] + b.

  It has 116,061 parameters (derived from the vocabularies; measured in the unit time).
- **The loss** (the reference's, as stage 3 ported it), on a batch of N rows in G whole queries, with w = 0.7:

  L = (1 − w) · (1/N) Σ_i BCE(s_i, y_i) + w · (1/G) Σ_g [log Σ_{i∈g} exp(s_i) − (1/|P_g|) Σ_{i∈P_g} s_i]

  The second term is the query's softmax cross-entropy with a target uniform over its positives P_g.
- **The training**:
  - AdamW, learning rate 0.001, weight decay 1e-4, 5 epochs, batches of at most 4,096 rows of whole queries;
  - the rate follows a cosine over the run, stepped once per epoch: lr_e = 0.001 · (1 + cos(π (e − 1) / 5)) / 2, so 1.0, 0.905, 0.655, 0.345 and 0.095 times the rate.
- **The data order**: whole queries of the four training weeks, shuffled every epoch by the seed's generator. The reference compared it with week-blocked batches and kept shuffled on a tie. It is not searched (§8).
- **The value of a training** is its MAP@12 after epoch 5, the configured length. Every epoch is scored and reported, but the cosine spans the 5 epochs, so a reading after epoch k is not a training of k epochs. The number of epochs is a parameter of phase B.
- **The statistic is m1's**: MAP@12 pooled by query over V1–V4, every query in the denominator, with the weekly values, the weekly mean and the two slices.

**The parts** (**planned**; one job each; `hmrec.ranking.dcn_plan` names what is runnable):

| Part | Machine | What |
|---|---|---|
| `unit-gpu` | `n1-standard-8` with a T4 | V1, seed 42: the whole training, every epoch scored and measured; the seconds of every step, the peaks of the process and the GPU, the parameters. The model is kept as the same-seed repeat of ref-V1's seed 42 |
| `unit-cpu` | `c4-highcpu-16` | V1, seed 42: one epoch of the same training and one wide part of V1 scored, for speed only; no label read |
| (the laptop) | | the plan again from unit-gpu's times (`plan_checks.csv`): if the realistic cost of the ref parts is above what the cap has left, stop and ask |
| `lgb600` | `c4-highcpu-16` | S2-f1 scored again at 600 trees from m1's kept models, every row of V1–V4's panels, the scores kept; its sums equal m1's record at 600 exactly |
| `ref-V1` … `ref-V4` | `n1-standard-8` with a T4, up to 4 side by side | the reference settings with seeds 42, 43 and 44 on one prepared input per target; each model kept with its sha256, with its scores of every panel row after epoch 5 |
| `gate` | `c4-highcpu-16` | the gate report's tables, from the kept scores |

**The rules**:
- **The checks** (as in m1): every job measures the pre-ranker's order with its own code and compares it with m0's record. Every label read is recorded first, V weeks only.
- **The seed spread** is the largest minus the smallest of the three pooled values after epoch 5; it is also reported relative to seed 42's value. A model trained on a GPU is not bit-reproducible: unit-gpu's training is a second training of ref-V1's seed 42, and their difference is reported.
- **Selection**: the selection rule and its margin are m1's, and nothing is selected in phase A.
- **The states**: a new kept state, `states/s4m2-dcn`. m0's and m1's states are read only.
- **One machine type per comparison**, and every record names the machine and the device.

**The gate report** (the user's task, F), for each seed and pooled over V1–V4, with the four weeks and the two slices:
- **the values and the seeds**: MAP@12 after each epoch, and the seed spread;
- **the comparisons**, with the differences per week: S2-f1 at 400 trees (0.033916) and at 600, m1's reference (0.033040), v1 on the v2 runtime (0.032724) and the pre-ranker's order (0.030259);
- **the cost**: the cost per week of training and scoring one model, next to S2-f1's;
- **the preliminary blend**, labelled as such: `configs/v2/ranking.yaml`'s form, with S2-f1 at 600 trees and DCNv2 after epoch 5, for each seed. The report gives its difference from the better single arm per week, and the number of articles the two arms' Top-12 share. It selects nothing; m3's blend is made from the selected configurations;
- **a proposed grid for phase B**, with its realistic and worst-case cost from the measured times: the learning rate, the listwise weight, the capacity and the epochs; and the ablations without the cross layers, with an item ID embedding, and with attention over the recent purchases. It is a proposal only, and nothing of it is committed or run.

**The job plan** (`results/v2_s4_m2/job_plan.csv`, **planned**):
- **The basis**: stage 3's COLD-MLP on the same T4 machine (514 k training rows a second at 4,096-row batches), DCNv2's 2.8 times its multiply-adds a row, m1's measured rates, and m1's final job.
- **Realistic**: 8 jobs, 1.66 machine hours, 1.37 USD. **Worst**: 9 jobs, 5.69 machine hours, 4.73 USD. **The cap** is 8 USD.
- **Unknown until unit-gpu**:
  - the seconds of a shuffled batch on the T4 (32–88 s an epoch of 13.3 M rows);
  - the scoring and transform rates with the machine's 5 CPUs;
  - the GPU's memory;
  - whether four T4 jobs start side by side: `configs/v2/runtime.yaml` is raised from 2 to 4, and the region's N1 vCPU quota for custom training is not recorded.

**Phase 1 was approved on 2026-12-09** (the user's four answers: the corrections of m1's note and Table 62 stand; the three rule changes; the ref parts two at a time if a quota stops four; the ten readings).

**Results** (**measured**, 2026-12-08 UTC; `docs/final_report.md` §6.3, `results/v2_s4_m2/`; the decisions entries "v2-s4-m2: the gate's check …" and "v2-s4-m2: the results of phase A"):

- **The unit times**: an epoch of 13.4 M rows takes 33 s on the T4 (86.1 s on 13 CPU threads); scoring a V week takes 9.7 s a model; the model has 116,061 parameters. The T4 machine copies its inputs at 29.5–77.6 MB/s. The plan check after the unit parts left the ref parts within the cap.
- **The reference settings with three seeds**, after epoch 5: 0.033200, 0.032838 and 0.032594 MAP@12 pooled over V1–V4. That is 2.95–4.72% below S2-f1 at 600 trees (0.034208), below it in every week, with a seed spread of 1.83%. The value falls over the epochs while the training loss falls. Two trainings with one seed gave the same losses and MAP@12 sums, but not bit-identical scores.
- **The preliminary blend** with S2-f1 at 600: +0.91% to +1.57% over S2-f1, in all four weeks for two of the three seeds. The arms share about 7.9 of their 12 articles a query. It selects nothing.
- **Cost**: 9 jobs, 1.4025 USD computed of the cap of 8; the gate ran twice (its first check compared float sums exactly, and was corrected).
- **The proposed grid for phase B**: 11.71 USD realistic for the full grid, 3.78 for a compact one (`docs/final_report.md` §6.3, Table 66). The user chose the compact grid with the two structure experiments (phase B below).

**Phase B: the search of DCNv2** (the user's task and decisions of 2026-12-09; `docs/decisions.md`, "v2-s4-m2 phase B starts"; `configs/v2/ranking_dcnv2_search.yaml`, committed before its first job and never extended after a result; **planned**). Phase B's cap is 11 USD. It writes no lock, and **no label of a T week is read**.
- **What runs** (decision 1): the epochs (1 and 3), the learning rate 0.0005, the deep branch without the cross layers, an item ID embedding, attention over the recent purchases, and one combined run. Not run: the learning rate 0.002, the listwise weight, the capacity and 8 epochs. Under a seed spread of 1.83% and after m1's flat surface they are unlikely to show a difference that passes, and phase A's values fall after epoch 3.
- **A candidate** is one configuration with seeds 42, 43 and 44 for each of V1–V4, with phase A's inputs, transform, loss, data order and checks except what it changes. Its value is the mean of the three seeds' pooled MAP@12 after its last epoch, and its weeks are the weekly means. Every seed, every epoch's reading and the two slices are reported next to it. It keeps its models and its scores of every panel row after its last epoch.
- **The first incumbent** is phase A's reference: 5 epochs, mean 0.032877 (seeds 0.033200, 0.032838, 0.032594).
- **The stages, in this order**:
  - **B1, the epochs 1 and 3**, each with its own cosine. B1's own rule: a candidate is adopted if its mean is not below the incumbent's; of the adopted ones the higher mean wins, and within 1% of each other the fewer epochs. Later stages train at the adopted epochs.
  - **B2 (the learning rate 0.0005), A1 (the deep branch alone, s = w · deep(x_0) + b) and A2 (the item ID)**, each against the incumbent B1 leaves, in one job per target. The rule is `configs/selection_rule.yaml` unchanged, on the means: at least 1% above and higher in at least 3 of 4 weeks. If several pass, v1's rule for several candidates decides (within 1% of the best, the first in this order). The incumbent changes only when a candidate passes.
  - **A3 (A2 plus attention over the recent purchases)**, after that decision. The rule compares it with the incumbent; it is also compared with A2, reported only, so that the report can say what the ID adds and what the attention adds on top of it.
  - **C, the combined run** (m1's rule D4 on the means): for each parameter, the value with the highest mean among those above the incumbent they were compared with in at least 3 weeks and not adopted, all together, three seeds, against the final incumbent. It is not run if no parameter has such a value.
  - The selected configuration is the incumbent after the last decision. It is reported, not locked.
- **The item ID** (A2, A3):
  - **The vocabulary** of a target is built from the target's training rows only: the articles with at least 20 training rows, each with its own row of a table of width 16. Every other article shares one unknown row, which is trained by the training rows of the rare articles.
  - **New articles**: an article that first appears in a panel in the target week is always unknown, and the new-article slice of A2 and A3 is reported next to the incumbent's.
  - **The ID dropout** (the user's change at the review, set before any result): in training, each row's candidate ID is replaced by the unknown row with probability 0.1, drawn anew every epoch by a generator of the seed's own (the batches stay those of every candidate with the same seed); never when scoring, and never a history's IDs. Without it, the unknown row would learn only "a rarely recalled article", and every article new in the target week would get that meaning. With it, the row means "no ID information", and the model leans less on an embedding fitted on the same weeks' labels.
  - **Reported for every target**: the vocabulary's size, the share of training rows whose article is rare, the share of the target panel's rows and positives whose article is unknown, and the new-article slice.
  - **Why 20 and 16**: a row has 16 parameters and needs more rows than that. The width is twice the code embeddings' 8 for a vocabulary two to three orders of magnitude larger, and the table stays at most 1,688,704 parameters.
- **The attention** (A3): one head of scaled dot-product attention. The candidate's embedding is the query, and the customer's last 20 purchases before the row's own week's anchor (read by R6's function, `hmrec.data.histories`) are the keys and values, from A2's table:
  - q = W_q e_c, k_j = W_k E[h_j], v_j = E[h_j];
  - u = Σ_j softmax_j(q · k_j / 4) v_j over the filled slots;
  - the padding is masked; a customer without history gets u = 0 and a flag;
  - the input grows from 174 to 207 numbers.
- **The parameters**: the reference 116,061; A1 80,913; A2 at most 1,812,093 and A3 at most 1,820,391 (with every article in the vocabulary; the measured vocabulary sets the count).
- **The parts**: b1-V1…V4, b2-a1-a2-V1…V4, a3-unit (A3's unit time and its V1 seed 42), a3-V1…V4, c-V1…V4 if C runs, and one CPU job for the blends. Up to 4 T4 jobs run side by side. The plan is recomputed after every stage's decision and after a3-unit, and phase 2 stops if the realistic cost of what is left is above what the cap has left, if a check fails, or if a job would pass the memory line.
- **Reported, not selected** (the user's task, E): for every candidate, the preliminary blend with S2-f1 at 600 trees per seed and as the mean of three, with the weeks, the slices and the Top-12 overlap; its cost per week, parameters and seconds of an epoch. If the candidate with the highest blend is not the selected one, the report gives both, and m3 shows both for the user to decide.
- **The job plan** (`results/v2_s4_m2/job_plan_b.csv`, from phase A's measured rates): 22 jobs, 6.02 USD realistic with the epochs after B1 taken as 5 (4.52 at 3 epochs, 3.02 at 1), and 17.15 USD worst case, above the cap. A3's epoch is assumed at 2 times the reference's (4 worst) until a3-unit measures it.
- **Phase 1 of phase B was approved on 2026-12-09**, with the ID dropout added (`docs/decisions.md`, "v2-s4-m2 phase B: phase 1 approved").

**Results of phase B** (**measured**, 2026-12-09; `docs/final_report.md` §6.4, `results/v2_s4_m2/`; `docs/decisions.md`, "v2-s4-m2: the results of phase B"):

- **The selected configuration is the reference trained for 1 epoch**: 0.033310 (the mean of three seeds), +1.32% over the 5-epoch reference and 2.62% below S2-f1 at 600 trees. It is reported, not locked.
- **Nothing else passed**:
  - 3 epochs were +1.67%, but within 1% of 1 epoch, so B1's rule took the fewer;
  - the rate 0.0005 +0.18%; the deep branch alone −1.12%;
  - the item ID −0.48%; the ID with the attention −0.34% (+0.14% over the ID alone);
  - C (3 epochs at 0.0005, rule D4) +0.97%, below the 1%.
- **The ID**: 11,135–11,386 articles a target. 3.40–5.03% of the panels' rows and 4.55–8.53% of their positives have an unknown article.
- **The blends** with S2-f1 at 600 trees are 1.06–1.52% above it in all four weeks, except the deep branch alone's. The highest is C's (+1.52%), not the selected configuration's (+1.06%); m3 shows both.
- **Cost**: 18 jobs, 3.0331 USD of the cap of 11, against 6.02 realistic and 17.15 worst. **m2 is closed**; m3 is not started.

### 5.13 v2-s4-m3: the arms side by side, the lock of the ranker, stage 4 closed

The user's task and decisions of 2026-12-09 (`docs/decisions.md`, "v2-s4-m3 starts"). m3's config is `configs/v2/ranking_final.yaml`, committed before its first job and never extended after a result. Its cap is 7 USD (6 by the user's decision 3, raised to 7 at the review so that the worst case does not stop m3). **No label of a T week is read**, and stage 5 is not started.

**The user's decisions of 2026-12-09** (**planned**):
- **The DCNv2 arm of the blend is C** (3 epochs at the learning rate 0.0005, phase B's rule D4 run), not the rule's selection (1 epoch). It is chosen after the results: C has the highest mean (+0.97% over 1 epoch, 0.03 points short of the bar), the smaller spread and the highest blend (+1.52%).
- **Two runs are added**: C with the item ID, and C with the item ID and the attention, three seeds each. Phase B tested these structures at 1 epoch only.
- **The final test** reports the blend and the LightGBM arm alone, next to v1 (the stage table below).

**The runs** (**planned**):

| Run | What | Role |
|---|---|---|
| `diag-f012`, `diag-f013` | S2-f1's settings on F0+F1+F2 and F0+F1+F3, seed 42, 1,000 trees read every 100 | diagnostic, reported only: which group makes the four groups together 1.18% worse than F0+F1 |
| `S2-f1-seed43`, `-seed44` | S2-f1 with seeds 43 and 44 to 600 trees, read every 100 | the seed spread of the final LightGBM configuration at 600 trees |
| `C-id` | C plus phase B's item ID (width 16, ≥ 20 training rows, dropout 0.1), three seeds | added; compared with C by the rule on the means |
| `C-attention` | `C-id` plus phase B's attention (the last 20 purchases), three seeds; its first job a unit time | added; compared with C by the rule, and with `C-id` (reported only) |

- **The stop**: if `C-id` or `C-attention` beats C, m3 stops before the lock and the user decides the DCNv2 arm.
- **The arms side by side**: one table on V1–V4 (pooled, the four weeks, the two slices, the cost per week of one model, the Top-12 shared with S2-f1 at 600 trees). Its rows:
  - the pre-ranker's order, RRF and the upper bound;
  - v1's records;
  - m1's reference, and S2-f1 at 400 trees and at 600 with its three seeds;
  - DCNv2 at 1 epoch and C;
  - their two blends.
- **Where v2's gain over v1 comes from**, step by step:
  - v2's candidates and panel with v1's hyperparameters and F0 (m1's reference);
  - the group F1;
  - the reading at 600 trees;
  - the blend.

  The first two steps are read by v1's rule (like-for-like with v1); the last two are choices made after results.
- **The decision**: the blend serves only if the mean of the three blends (S2-f1 at 600 trees, seed 42, with each seed's C) is at least 1% above S2-f1 at 600 trees and higher in at least 3 of 4 weeks. Otherwise LightGBM alone serves.

**The lock** (`configs/v2/rank.lock.yaml`, written once on the laptop from committed tables by `scripts/v2_rank_lock.py write`, never edited or replaced). Its proposed layout (**planned**; every value comes from a committed table or config, each named under `sources` with its sha256):

```yaml
milestone: v2-s4-m3
written_at: <date>                    # with the commit of the tables it is written from
serve: blend                          # or lightgbm, by the registered rule
decision:                             # the registered rule's numbers
  blend_mean: <pooled>                # the mean of the three blends
  lightgbm_600: 0.034208
  relative_difference: <...>
  weeks_higher: <n of 4>
  passes: <true | false>
chosen_after_results:
  - the LightGBM arm read at 600 trees (v1's rule read S2-f1 at 400)
  - the DCNv2 arm C (3 epochs, rate 0.0005), not the rule's selection (1 epoch)
  - the blend, chosen among eight candidates' blends on V1-V4
not_bit_reproducible: the DCNv2 arm is trained on a GPU; two trainings with one seed agree
  within about 1e-5 in MAP@12, not bit for bit
training: {rule: the four weeks before the target, windows: {V1: [F1, F2, F3, F4], ...}}
lightgbm:
  source: {config: configs/v2/ranking_search.yaml, sha256: <...>, run: S2-f1}
  columns: [<the 69 columns of F0+F1, in the wide table's order>]
  reader: raw                         # no z-score columns
  negatives: 40
  hyperparameters: {<v1's locked values, configs/locks/ranker.lock.yaml with its sha256>,
                    learning_rate: 0.05, num_leaves: 31, min_data_in_leaf: 500,
                    data_random_seed: 42}
  trees: 600
  seed: 42
  models: {V1: {key: states/s4m1-lgb/ranking_search/S2-f1/V1/model.txt, sha256: <...>}, ...}
dcnv2:
  source: {config: configs/v2/ranking_dcnv2_search.yaml, sha256: <...>, run: C-combined}
  inputs: {groups: [f0, f1], negatives: 40, categorical: [<6 codes>], embedding_dim: 8,
           clip: 10.0}
  transform: z-scores with the training rows' moments, clipped at 10, missing flags
  model: {cross_layers: 3, cross_rank: 32, deep_dims: [256, 128], dropout: 0.15,
          parameters: 116061}
  loss: {listwise_weight: 0.7}
  training: {epochs: 3, learning_rate: 0.0005, weight_decay: 1.0e-4, batch_rows: 4096,
             schedule: cosine_per_epoch, data_order: shuffled, optimiser: AdamW}
  seed: 42
  device: {machine: n1-standard-8, accelerator: one NVIDIA T4}
  models: {V1: {key: states/s4m2-dcn/ranking_dcn_search/C-combined-seed42/V1/model.pt,
                sha256: <...>}, ...}
blend: {arms: [lightgbm, dcnv2], weights: [0.5, 0.5], normalisation: within_query_zscore,
        tie_order: article_idx_ascending}
measured:                             # V1-V4: pooled, the four weeks, the two slices
  lightgbm: {seed42: <...>, seed43: <...>, seed44: <...>, spread: <...>}
  dcnv2: {seed42: <...>, seed43: <...>, seed44: <...>, mean: <...>}
  blend: {seed42: <...>, seed43: <...>, seed44: <...>, mean: <...>}
cost_per_week_usd: {lightgbm: 0.0649, dcnv2: <C's>, blend: <the two>}   # computed, not the bill
alternative: {serve: lightgbm, measured: <S2-f1 at 600, seed 42>}        # stage 5 reports it too
check: {lgb_sums: exact, dcn_sum_tolerance: 1.0e-5}
sources: [{path: <a committed table or config>, sha256: <...>}, ...]
```

**The lock's check** (three parts after the lock is committed, **planned**):
- **`lock-lgb`** (the CPU): S2-f1 at 600 trees scored again from m1's models. Its sums must equal the records exactly.
- **`lock-dcn`** (the T4): C seed 42 scored again from phase B's kept models.
  - The queries must match exactly, and each sum must be within 1e-5 relative of the record.
  - The reason: another T4 machine can run other cuBLAS kernels and swap two near-equal scores. Phase B's repeated training of one seed moved 1 of 36 sums by 7.1e-6. A wrong model or input moves them by about 1%.
- **`lock-blend`** (the CPU): the blend and the Top-12 from the two re-scored arms, measured within the same tolerance. The locked ranker's Top-12 of V1–V4 is written once into m3's state, `states/s4m3-final`.

**The job plan** (`results/v2_s4_m3/job_plan.csv`, **planned**):
- **Realistic**: 17 jobs, 3.55 USD. **Worst**: 6.72 USD, within the cap of 7.
- **The plan is recomputed** after C-attention's unit time and after every decision.
- **Up to 3 CPU jobs and 4 T4 jobs run side by side.**

**Phase 1 was approved on 2026-12-09** as written, with the cap raised from 6 to 7 USD (`docs/decisions.md`, "v2-s4-m3: phase 1 approved").

**The results** (**measured**, `docs/final_report.md` §6.5 and §6.6; `results/v2_s4_m3/`; `docs/decisions.md`, "v2-s4-m3: the results"):
- **The added runs**: `C-id` 0.033295 (−1.01% against C, 0 weeks) and `C-attention` 0.033321 (−0.93%, 1 week), the means of three seeds. Neither beats C, so the lock was written with C.
- **The decision**: the mean of the three blends is 0.034729, +1.52% over S2-f1 at 600 trees (0.034208) and higher in all four weeks: **the blend serves**. The served model, seed 42's blend, scores 0.034793.
- **Against v1** (0.032724 on the v2 runtime): +3.64% like-for-like (S2-f1 read by v1's rule), +6.13% with the 600 trees and the blend, both chosen after results.
- **The diagnostic runs**: F0+F1+F2 is 1.70% below S2-f1 at 600 trees, F0+F1+F3 0.06% below: F2, the pre-ranker's score, is the group that lowers the four groups together.
- **S2-f1's seed spread at 600 trees** is 0.481% (seeds 42, 43, 44: 0.034208, 0.034068, 0.034043).
- **The lock** `configs/v2/rank.lock.yaml` was written once on 2026-12-09 from committed tables (32 sources). Its check reproduced every sum from the locked models exactly: LightGBM's, DCNv2's (difference 0 against the tolerance of 1e-5) and the blend's. The served Top-12 of V1–V4 is in `states/s4m3-final/ranking_final/lock-blend/`.
- **Cost**: 17 jobs, 3.4479 USD of the cap of 7 (0.97 of the realistic plan). Stage 4: 84 jobs, 19.2836 USD of its cap of 30. **Stage 4 is closed**; stage 5 is not started.

### 5.14 Stage 5: the final test; v2-s5-m0: the path, the rehearsal on V4, the frozen predictions of T1–T4; v2-s5-m1: the one evaluation

The user's task and decisions of 2026-12-09 (`docs/decisions.md`, "v2-s5-m0 starts"). Stage 5's cap is 20 USD, m0's 8 USD. m0's config is `configs/v2/final_test.yaml`; the evaluation's, written and rehearsed in m0 and run in m1, is `configs/v2/final_eval.yaml`. Both are committed before m0's first job and never extended after a result. **No metric of a T week is computed in m0.**

**What is said about the T weeks** (the user's section B; §3):
- T1–T4 is used data: v1 read its labels on several occasions, and some design choices of v2 come from v1's diagnostics of those weeks.
- v2 itself has read no label of a T week before stage 5.
- The Kaggle late submissions (m2) are the only numbers on data nobody has looked at.

**The user's decisions** (**planned**):
- **Four milestones**: m0 the path, the rehearsal and the frozen predictions, no T metric; m1 the one evaluation of T1–T4, run once at m0's commit, and v1's four ticks; m2 the full-customer run and two Kaggle late submissions (the user's decision 1 of 2026-12-14; it replaced the one submission of 2026-12-09); m3 the final report. **Replaced** by the user's decision 2 of 2026-12-15: m3 the depth-1,500 follow-up (§5.16), m4 the Kaggle verdict, the costs against the bill and the close of stage 5; the documents move to stage 7.
- **The predictions, written before the evaluation** (the advisor's; the user wrote no prediction), for pooled MAP@12 on T1–T4:
  - the LightGBM arm alone is 2% to 4% above v1;
  - the blend is 0.5% to 1.5% above the LightGBM arm alone.
- **The descriptions, fixed now**:
  - "the blend holds" if it is at least 1% above the LightGBM arm alone and higher in at least 3 of 4 weeks;
  - "v2 is above v1" by the same rule against v1 (v2 is the order the lock serves).

  Whatever the result, nothing is reselected, retuned or relocked after it.
- **The Kaggle submission (m2)**: the blend if its pooled MAP@12 on T1–T4 is not below the LightGBM arm alone's, otherwise the LightGBM arm alone. **Replaced** by the user's decision 1 of 2026-12-14: two submissions, the blend and the LightGBM arm alone (§5.15).

**What m0 may read of a T week** (the user's section C, **planned**):
- **Allowed**:
  - the query list of a T week (who buys, the label sets dropped), as for every earlier week;
  - the purchases of T1, T2 and T3 as history (the chains, R5's fit, the sources, the features);
  - their label sets as training labels of later weeks (the samples of T1–T3), by the unchanged time rule.
- **Not allowed**:
  - the label sets of T4;
  - any metric, recall, hit count or comparison of a T week's predictions with that week's purchases, in a job, a log, a check or a table.
- **The label entry**: `hmrec.eval.t_train_labels` gives T1–T3's label sets for the samples only. It refuses every other week (T4 included) before anything is read and records each read first. Only `hmrec.final_test.samples` imports it.
- **Blind records**: no record or log of m0 holds a count of a T week's labelled rows (positives, sample rows, the training rows or batches of a set that holds a T week), or a training loss over such a set. A T week's samples and a training that reads them are recorded by their files' bytes and sha256 only.
- **Label-free checks**: a T week's outputs are checked against their own records. Stage 4's checks that read labels (a panel's recall, the baselines) are not run for T weeks. No module of m0 that touches a T week imports a metric.

**The path of a week** (every step is stage 2's, 3's or 4's code by import, on m0's state):
1. **The chains**: R6's from part C's model that predicts V4, R12's from stage 4's. Each has one locked update before each week (V4, T1, T2, T3), giving the models of T1–T4.
2. **The candidates**: part C's week, the six channels at the lock's quotas, R5's weekly fit kept.
3. **The pre-ranking table and the pre-ranker's samples**: the table at depth 800 by stage 4's V path; the samples for T1–T3 only.
4. **The pre-ranker's model and panel**: the model by the lock on the four weeks before the target, and its panel (top 300) by a label-free builder.
5. **The wide table and the ranker's samples**: the wide table for every week, the samples for T1–T3 only.
6. **The LightGBM arm**: S2-f1 trained as m1 trained it (1,000 trees, so the rehearsal can compare its sha256 with m1's) and read at the lock's 600 trees.
7. **The DCNv2 arm**: C seed 42 on the T4.
8. **The predictions**: the blend, then the Top-12 of the blend, the LightGBM arm alone, the DCNv2 arm alone, the pre-ranker's order and the RRF order, written once with their sha256.

The windows are the locks' rule: T1 from V1–V4, T2 from V2–V4 and T1, T3 from V3, V4, T1 and T2, T4 from V4 and T1–T3. T4's samples are never built.

**The rehearsal on V4, before anything of a T week** (**planned**):
- **The candidates step in full on V4** (into `rehearsal/`) is compared with part C's V4: the query list and R1, R2, R3, R6 and R7 exactly; R5 by tolerance (below).
- **The rest of the path runs from V4's frozen candidates and R5 factors**, the inputs stage 4 used. Every output is compared with its record:
  - the table and the pre-ranker's samples;
  - the pre-ranker's model (sha256) and panel;
  - the wide table and the ranker's samples;
  - S2-f1's model (sha256 = m1's) and its scores at 600 trees (= `lock-lgb`'s);
  - the Top-12 of LightGBM alone, the pre-ranker's order and RRF.
- **Not comparable bit for bit, and why**:
  - **R5's refit**: implicit's ALS on several threads is not bit-reproducible on Linux (`docs/decisions.md`, 2026-12-02). R5's Recall@100 and the union's recall at 800 and 1,500 are compared within 1.0% of part C's V4, and the share of the frozen list kept is reported.
  - **The four float-sum columns** (`configs/v2/ranking.yaml`, `float_sums`): within 1e-6, as stage 4 allowed. If one is not bit-equal, the LightGBM scores are compared exactly on the other rows and the AP@12 sums within 1e-9.
  - **The DCNv2 arm trained again on the T4, and the blend that follows it**: within the lock's 1e-5 of C seed 42's and the blend's records.
- **The chain update is rehearsed** (the user's addition 2 of 2026-12-09; parts `r-chain-r6`, `r-chain-r12`): from each chain's kept model that predicts V3, the update on V3 by the stage-5 path, compared on V4 with the kept model that predicts V4.
  - **Exact**: the start's sha256 is the record's parent; the update's new and replay rows equal the record's (the right week).
  - **Within a tolerance**, since an update on the T4 is not bit-reproducible:
    - R6's recall on V4 at the lock's quota within 1.0e-3 relative (v2-s1-m2 measured one fine-tune on the T4 within 4.73e-4 of the CPU's);
    - R12's seq_dot on V4's panel with a correlation of at least 0.999 and a mean absolute difference of at most 1.0e-3 of the mean absolute value (no same-seed repeat of R12 exists in v2; its update's seeds moved its statistic by 0.65–0.90%).
- **Anything else that differs stops m0.** A bug of the new path is fixed and its job run again, said in the report: m0 holds no result that a rerun could bias.
- **Then the evaluation's rehearsal** (part `r-eval`): the evaluation code on V4's predictions with V4's labels. It must reproduce the lock's values (LightGBM, prerank, RRF, upper bound, the stages and v1's V4 within 1e-9; DCNv2 and the blend within 1e-5), and it writes the rehearsal row the gate reads.

**The label-free table of the T weeks** (the user's addition 3 of 2026-12-09; part `t-table`, **planned**). For each of T1–T4, next to the minimum and maximum over V1–V4, it reports:
- the queries;
- the candidates a query at depth 800 and each channel's rows a query;
- every wide column's non-missing share, mean, minimum and maximum;
- the score means of the pre-ranker and both arms;
- the articles the two arms' Top-12 share.

It reads no label and goes into m0's report; the advisor reads it before the user opens the T weeks. **m0 stops on its own only for a gross break**: a wide column all missing or constant in a T week where it is not in V1–V4, or a channel with no rows.

**The evaluation (m1)** (`configs/v2/final_eval.yaml`; run once in v2-s5-m1, below): pooled over T1–T4 and per week, with the two slices, it measures:
- the blend, the LightGBM arm alone, v1 on the v2 runtime (its ticks T1–T4 continued from `states/s1m1-v1-after-v4`, measured by the same code), the DCNv2 arm alone, the pre-ranker's order, the RRF order and the upper bound given the panel;
- per stage: the union recall at depth 800, the panel's Recall@300 and the retention.

Next to each stands its value on V1–V4. The predictions and the descriptions are applied by the config, not by judgement.

**The gate** (`hmrec.final_test.gate`, written in m0 and used once in m1; v1's M9 gate is its model). The T evaluation's label entry, `hmrec.eval.t_final_labels`, opens a T week only with a permit. The gate issues it only if, in this order:
1. the job is a job of m1: `HMREC_V2_MILESTONE`, which `infra/operate.sh v2-submit` would set, is `v2-s5-m1`. So no job of m0 can open a T week's labels.
2. the latest rehearsal row in m0's state passed, with the same fingerprint of `src/`, `scripts/` and `configs/` as the running process. That fingerprint is the code-tree hash of those entries: a commit of documents or records leaves it unchanged, any change of code or configs changes it.
3. every frozen prediction file of T1–T4 has the sha256 of its record.
4. the evaluation's result table does not exist yet.
5. a row is appended FIRST to the access table.

**The states**:
- **Written**: m0 writes only `states/s5m0-test`. m1 wrote `states/s5m1-eval`, and v1's ticks the v1 copy (`states/s1m1-v1-after-v4`).
- **Read, never written**: `states/s2m3-candidates`, `states/s2m0-recall`, `states/s3m0-prerank`, `states/s3m1-search`, `states/s4m0-ranking`, `states/s4m1-lgb`, `states/s4m2-dcn` and `states/s4m3-final`.

**The code** (**planned**):
- **A new package, `hmrec.final_test`**, which composes the steps of stages 2–4 by import, through views of their contexts on m0's state.
- **Changes to existing code**, each leaving its current behaviour unchanged when the new argument is not given:
  - R6's chain continuation takes a start from another state, as R12's already does;
  - part C's settings refuse T weeks unless stage 5's view names them;
  - LightGBM scoring and the panel builder get label-free variants;
  - `v2-submit` exports `HMREC_V2_MILESTONE`, and `hmrec.v2_runtime` reads it.
- **New label entries**: `hmrec.eval.t_train_labels`, `hmrec.eval.t_final_labels`, and three label purposes.
- **Scripts**: `scripts/v2_final_test.py --run <part>` and `scripts/v2_final_test_status.py`; `scripts/v2_final_eval.py --run t` (m1, written and tested in m0, not run).

**Phase 1 was approved on 2026-12-09** with the user's two additions (the chain update rehearsed, the label-free table of the T weeks; `docs/decisions.md`, "v2-s5-m0: phase 1 approved"). A non-finite training loss still stops a job, without its value being recorded.

**The job plan** (`results/v2_s5_m0/job_plan.csv`, **planned**):
- 36 jobs: 10 of the rehearsal and 26 of T1–T4.
- 2.8477 USD realistic and 5.9826 worst, within the cap of 8 (with the user's two additions).
- Up to 3 CPU jobs and 4 T4 jobs side by side.

**Done** (2026-12-09; `docs/final_report.md` §7.1; `docs/decisions.md`, the entries of v2-s5-m0; **measured**):
- **The rehearsal on V4 passed** before any T part. Every output equals its record, the two rehearsed chain updates included. What was named as not comparable bit for bit reproduced within its tolerances: R5's refit gave part C's list, no float sum differed, and the DCNv2 arm trained again was within 5.2e-6 of lock-dcn's scores. The evaluation's code reproduced the records on V4 within 3.9e-16 (28 checks). The passed row holds the fingerprint of `82e8236`.
- **The frozen predictions of T1–T4**: five orders a week, 310 files named with their sha256 in `frozen_predictions.csv` of `states/s5m0-test`.
- **The label-free table of the T weeks** found no gross break. The inputs drift with the season: more new articles and fewer customers with a history than in V1–V4.
- **A conflict in the approved design**: the chains' update code, reused unchanged, recorded counts and training losses of T1–T3's updates. They stayed unread until m1's evaluation had run (the user's decision of 2026-12-09) and are reported in `docs/final_report.md` §7.2.
- **One rerun**: the first `r-eval` stopped on a bug and was run again after the fix (`82e8236`).
- **Cost**: 37 jobs, 2.6171 USD of the cap of 8 (0.92 of the realistic plan). m0 computed no metric of a T week; until m1's evaluation, `src/`, `scripts/` and `configs/` did not change.

**v2-s5-m1: the one evaluation of T1–T4** (the user's task of 2026-12-10, which opened the T weeks; `docs/final_report.md` §7.2; `docs/decisions.md`, "v2-s5-m1: the results"; **measured**). T1–T4 is used data, and the Kaggle submission is the only number on data nobody has looked at.
- **What ran** (2026-12-09 UTC, 6 jobs on `c4-highcpu-16` with the image of `82e8236`):
  - v1's ticks T1–T4 on `states/s1m1-v1-after-v4`;
  - a close-only tick at 2020-09-23 that closed T4 (the one exception to the rule that a close-only tick never closes a T week; the task and `configs/v2/final_eval.yaml` required T4 closed);
  - the evaluation, once, through the gate.
- **Pooled MAP@12 on T1–T4**: the blend 0.041464, LightGBM alone 0.040898, DCNv2 alone 0.039891, v1 0.039163, the pre-ranker's order 0.036718, RRF 0.024735; the upper bound 0.382879.
- **v1**: each tick's own value equals the evaluation's exactly, and it is −0.08% against stage 1's record (0.039194).
- **The predictions**: LightGBM alone over v1 is +4.43%, **above** the range of 2–4%. The blend over LightGBM alone is +1.39%, **inside** the range of 0.5–1.5%.
- **The descriptions**: "the blend holds" is **true** and "v2 is above v1" is **true** (+5.88%), each higher in all four weeks.
- **The Kaggle rule of `configs/v2/final_eval.yaml` gave the blend.** the user's decision 1 of 2026-12-14 then replaced the one submission by two, the blend and the LightGBM arm alone (§5.15).
- **What held**: the step from v1 to the LightGBM arm held (+4.43% against +4.53% on V1–V4). The step to the blend shrank (+1.39% against +1.71% for the served seed on V1–V4).
- **What was not done**: nothing was reselected, retuned or relocked.
- **Cost**: 0.9672 USD of the cap of 3 (1.09 of the realistic plan).

### 5.15 Stage 5, v2-s5-m2: the full-customer run of the Kaggle week and the two late submissions (closed)

The user's task and decisions of 2026-12-14 (`docs/decisions.md`, "v2-s5-m2 starts"). Its config is `configs/v2/kaggle.yaml`, committed before m2's first job and never extended after a result. Its cap is 10 USD. **Phase 1 was approved on 2026-12-14**, with the rehearsal's rule changed and two checks added (below; `docs/decisions.md`, "v2-s5-m2: phase 1 approved") (**planned**).

**The user's decisions**:
- **Two late submissions, declared before the run**: the blend (the locked ranker) and the LightGBM arm alone.
  - The blend's Private score is v2's Kaggle number; the LightGBM arm alone is a comparison only.
  - No third submission, whatever the scores. This replaces the one submission of 2026-12-09 (§5.14).
- **How the scores are read**:
  - The Private score counts; the Public score is recorded only.
  - The relative difference is d = first / second − 1. It reads "above on the Kaggle week" for d ≥ +0.01, "cannot be told apart on this week" for −0.01 < d < +0.01, and "below on the Kaggle week" for d ≤ −0.01.
  - It is applied to (a) the blend against v1's recorded 0.03600 (`docs/v1/final_report.md` §4.6) and (b) the blend against the LightGBM arm alone.
  - The advisor's predictions (no formal source): (a) +3% to +7% (0.03708 to 0.03852); (b) 0% to +1.5%.
  - Nothing is reselected, retuned, relocked or resubmitted after the scores. `scripts/v2_kaggle_verdict.py` applies the readings in m3, by `configs/v2/kaggle.yaml`.
- **The agent submits both files**, once each, with the user's messages "v2 blend (4c24a38)" and "v2 LightGBM alone (4c24a38)"; no third submission under any circumstances, and a refused or failed submission stops and is reported, never retried. This is the user's decision of 2026-12-15 (`docs/decisions.md`), which replaced "the user submits both files; the agent uses no Kaggle API" for these two files only. Each file is downloaded to a folder outside the repository by `infra/operate.sh v2-download-submission` and checked against its sha256 before it is submitted.

**The Kaggle week ("K")**:
- Anchor 2020-09-23; the days Kaggle scores are 2020-09-23 to 2020-09-29.
- It has no labels: the last purchase in the data is on 2020-09-22. It is not added to `configs/fold_manifest.yaml`.
  - m2's code builds a view of the manifest that adds K after T4. K's phase, "K", is known to no label door, so every door refuses it.
- K is trained as every week before it, on the four weeks before it, T1–T4. So T4's labels become training labels here for the first time.

**The customers** (`results/v2_s5_m2/kaggle_customers.csv`, `kaggle_inputs_check.csv`; computed on the laptop in phase 1):
- **Where the list comes from**: the processed customer id map, an input of the v2 bucket checked against `configs/data_manifest.json`. `sample_submission.csv` holds exactly the map's 1,371,980 ids, in the map's `customer_idx` order (the sorted `customer_id` order). The file's sha256 and size are recorded; the job needs neither CSV.
- **Customers without a purchase before the anchor**: 9,699 of 1,371,980.
  - **How the path treats them**: the same way as the no-history queries of the T weeks, by the same code. R1 gives the age bucket's list, v2's R6 a vector from the age bucket alone, and R7 its new articles by that vector. R2, R3, R5 and R12 give nothing, and the history features are missing.
  - **The difference from T**: a no-history query of T is a first-time buyer, and most customers of K are not buyers of K at all.
  - **Activity**: 1,362,281 customers have a purchase before the anchor. 992,532 of them bought in the 52 weeks before it, 233,174 in the last 4 weeks, and 68,984 (T4's buyers) in the last week.
  - **What Kaggle scores**: only the customers who buy in K, so the predictions of the others change no score.
- **Mapping back**:
  - `customer_idx` → `customer_id` (64 characters) by the customer id map.
  - `article_idx` → `article_id` by the article id map, whose ids are stored as 10-character strings with the leading zero ("0108775015"). They are never cast to an integer. `articles.csv` holds exactly the map's 105,542 ids, each with 10 characters.
- **K's query ids**: `query_id` = 160,000,000 + `customer_idx`. That is `configs/queries.yaml`'s offset of 10,000,000 times K's place, 16, in the view. It is unique over all shards.

**The shards** (`results/v2_s5_m2/shards_plan.csv`):
- **How many and how assigned**: 18 shards. Shard s holds `customer_idx` in [76,222 (s − 1), 76,222 s), so each holds 76,222 customers and the last 76,206. The rule is deterministic, and the job of `k-base` writes the table with its sha256.
- **The basis of the size**: a shard is about one week's queries, the unit m0 measured (T1–T4: 68,984–80,253 queries; stage 4's V1: 82,802). Its peaks should be a week's: the table 4.29 GB and the wide table 5.00 GB of 25 GB on `c4-highcpu-16`, and C's job 5.67 GB of 24 GB on the T4 machine.
- **What a shard holds**: 498–588 customers without a purchase and 3,740–3,932 of T4's buyers.
- **A shard is a week of its own for m0's code** (K01 … K18): its query list is its customers, and every per-query step of m0 runs on it unchanged. The models it reads are K's, trained once.

**What is reused unchanged, and what is new**:
- **Reused by import, unchanged** (m0's `hmrec.final_test` and stages 2–4 through it):
  - the chains' locked update (`final_test.chains`, from m0's models that predict T4);
  - R5's weekly fit (`frozen_candidates.week.r5_factors_step`, on K's query list of every customer, so that the fit's factors are kept for every customer);
  - the six channels at their quotas, the pre-ranking table at depth 800, R4's source, the lookups and R12's vectors;
  - the samples' draws (stage 3's and stage 4's), the pre-ranker's training and panel, the wide table, S2-f1's training (1,000 trees, read at 600) and scoring, C's training and scoring on the T4;
  - the blend and the Top-12 (`final_test.predictions`).
- **New** (a package `hmrec.kaggle`, next to `hmrec.final_test`, and three scripts):
  - **a week without labels**: the view of the manifest with K and the rehearsal's week, K's settings (`configs/v2/kaggle.yaml`), and the views that point a shard at K's models (m0's views point a week at its models in the same way);
  - **the full customer list**: a shard's query list from the id map, and a shard's rows of K's R5 fit;
  - **the shards**: their table, and parts that run a shard's steps one after another, each step in its own process (the steps of one part may belong to different sides, never in one process), with scoring from K's saved models (m3's lock check scored from saved models in the same way);
  - **T4's samples**: a label door for T4's label sets for K's samples only (`hmrec.eval.k_train_labels`, purpose `KAGGLE_TRAINING_LABELS_PURPOSE`; it refuses every other week, and records each read first). `hmrec.eval.t_train_labels` keeps refusing T4;
  - **the submission files**: two CSVs in m2's state, their structural checks, and the label-free table of K;
  - **the verdict**: `scripts/v2_kaggle_verdict.py` and its module, tested with invented numbers;
  - **the scripts**: `scripts/v2_kaggle.py --run <part>`, a part job of `infra/operate.sh v2-submit`; `scripts/v2_kaggle_status.py` (laptop); `scripts/v2_kaggle_verdict.py` (laptop, m3).

**Does anything depend on which other customers are in the query set?** From reading the code (the user's question):
- **No statistical dependence was found at scoring.** Every channel, feature and score is either computed from all customers' purchases before the anchor, whoever is queried, or computed per customer, per query or per pair:
  - **from all customers**: R1's lists by age bucket, R3's market count, R4's graph, R5's fit, R10's weights, and the article, user-article and R8 tables;
  - **per query**: the union, the top 300, the within-query z-scores of the blend and the Top-12s;
  - **fitted on training rows and saved**: LightGBM's bins, and DCNv2's input moments (re-applied at scoring; DCNv2 has LayerNorm only, and dropout off in eval mode).
- **Places where the last bits of a float can depend on which customers share a batch.** These are not statistical:
  1. **R6's user vectors** (`hmrec.recall.twotower.model`): each batch of 5,000 customers runs the item tower once on the batch's distinct history articles, so the matrix shape changes with the batch.
  2. **R12's user vectors**, encoded in batches of customers.
  3. **R5's and R6's selection** (`hmrec.gpu_compute.scoring`, `U @ I.T` in chunks of queries): the stored scores come from per-pair dot products, so only a near-tie at the quota's place can change which article is kept.
  4. **R7's scores**, stored as they come out of a batched product (`hmrec.recall_v2.r7_coldstart`).
  5. **DCNv2's scores** on the GPU, in blocks of 32,768 rows.
  6. **The four float-sum columns** that stage 4 already compares within 1.0e-6.

  A larger query set gives a buyer other batch neighbours. Its R6 and R12 vectors, R7's scores, the derived `tt_dot` and `seq_dot` columns, and DCNv2's scores can therefore differ from m0's in their last bits. A list can then differ only at a near-tie.
- **R5's refit is not bit-reproducible on Linux**, so R5 is fitted once for K and every shard reads it. Every model of K is trained once.
- **`query_id` is a position in a week's query list**, and the training draws are seeded by it. K reuses T1–T3's samples from m0's state, and builds T4's from m0's T4 table with m0's numbering, so no training draw changes. K's own query ids are used only to order and group rows.
- **A week-level check that could stop a shard**: the wide table refuses R1 fill-in rows. A bucket's list is the same whoever is queried, and each of the 7 age buckets had 721 or more distinct articles bought in the week before K's anchor, against R1's quota of 100 (`results/v2_s5_m2/r1_buckets_K.csv`).

**The rehearsal, before any full run**: the full-customer path at T4's anchor, with m0's frozen models of T4, on two shards that hold 7,698 of T4's buyers.
- **The shards**: R01 and R02, the customers of K01 and K02.
- **Nothing is trained again**:
  - m0's models that predict T4 (R6 and R12);
  - R5's factors of T4: m0 kept only the buyers' factors, so the others get no R5 row, and only buyers are compared;
  - m0's pre-ranker, S2-f1 and C of T4.
- **It reads no label**: the buyers are m0's frozen T4 query list, read as a file.
- **The rule** (the user's approval of 2026-12-14; it replaces the exact rule of the design). Float noise from the batch composition is accepted; a structural difference is not. For T4's buyers of R01 and R02 against m0's frozen files, tol = 1.0e-6 × max(1, |m0's value|).
  - **Inputs** (any failure fails the rehearsal; m2 stops and reports the distribution of the differences):
    - R6's and R12's user vectors: the largest difference within tol. The share that is bit-equal and the largest difference are reported.
    - Every float channel score, `tt_dot`, `seq_dot` and the four float-sum columns: within tol.
    - The candidate pairs:
      - the same, except a pair whose score is within tol of the last kept score of its channel's cut;
      - the ranks equal, except among rows whose scores are within tol of each other;
      - the buyers with any such difference are counted.
  - **Outputs**:
    - **The panel**: the share of buyers with the same 300 pairs is reported, with no pass or fail.
    - **The LightGBM arm's Top-12 and the blend's Top-12**: the same ordered list for at least 99% of the compared buyers, each. The counts are reported, and for the differing lists the mean number of shared articles. Below 99% on either list, m2 stops and reports, and the user decides.
    - **Every buyer whose panel rows are bit-equal to m0's** (all pairs, all 69 columns S2-f1 reads) must have bit-equal LightGBM scores and an identical LightGBM Top-12. One exception fails the rehearsal.
    - **DCNv2**: within the lock's 1.0e-5 on the rows whose inputs are bit-equal. On the other rows the largest difference and the share above 1.0e-5 are reported only.
  - **Where the numbers come from**:
    - **1.0e-6** is float32's precision (about 6.0e-8) with a margin, and stage 4's tolerance for the float-sum columns.
    - **The 99% has no formal source**: float noise should touch far fewer than 1% of the buyers, and a structural error (a misalignment, a dependence on the query set) most of them.
- **If a list differs because something depends on the other customers**, m2 stops and reports; the path is not changed to make it pass.

**The label reads of m2**, each recorded first:
1. T4's purchases, read by R6's and R12's chain updates (`CHAIN_ROWS_PURPOSE`);
2. T4's label sets, read twice, for K's pre-ranker samples and K's ranker samples (`KAGGLE_TRAINING_LABELS_PURPOSE`).

T1–T3's labels are not read again: their samples are read as m0's files. The rehearsal reads no label; m0's T4 query list is read as a file. K has no labels.

**The job plan** (`results/v2_s5_m2/job_plan.csv`):
- **50 jobs, from m0's measured times** of the same operations, scaled by customers (a shard is a week):
  - the rehearsal: 6 jobs;
  - K's training: 7 jobs (`k-base`, the two chains, T4's samples, the pre-ranker, S2-f1, C);
  - 18 shard jobs on `c4-highcpu-16`, at 12.5 minutes realistic and 19 worst;
  - 18 DCNv2 jobs on the T4, at 4 and 8 minutes;
  - the submission job.
- **The cost: 4.9447 USD realistic, 8.5642 worst** (with one shard run again), under the cap of 10.
- **Parallel jobs**: up to 3 CPU jobs and 4 T4 jobs at once.
- **The order**: the rehearsal first. Then K's training. Then the first shard alone, whose time and peak memory go into `plan_checks.csv` before the other 17 shards run.

**The files and their checks**:
- **Where they go**: `submission_v2_blend.csv` and `submission_v2_lightgbm.csv` are written to `states/s5m2-kaggle/submission/`, never into the repository. The complete files are downloaded only to a folder outside the repository, to be submitted (the user's rule, stated for the record on 2026-12-15).
- **The checks, each pass or fail**:
  - the header;
  - 1,371,980 rows in the sample's order, and the sample's set of ids;
  - 12 distinct ids separated by one space;
  - each id with 10 characters and in the article map;
  - the sha256 and size recorded.
- **The round trip** (the user's check 3 of 2026-12-14, pass or fail): a reader written separately from the writer parses each file and maps the ids back to `customer_idx` and `article_idx` through the two maps. It compares the result with the shards' Top-12 arrays, which must be equal for every customer, with row r being `customer_idx` r.
- **R5's rows of K** (the user's check 2 of 2026-12-14, the one new data path the rehearsal cannot cover). In shard K01, before its plan check passes:
  - every customer of the shard with a factor row in K's fit has R5 rows;
  - for 1,000 sampled R5 rows, the stored score equals the dot product of the kept factors of that customer and that article, within tol.

  A failure stops m2. The label-free table also reports the rows per customer by channel, per shard.
- **Fewer than 12 predictions for any customer stops m2**, and the count is reported (how to fill is the user's decision). Every customer has at least R1's and R6's candidates, so a panel of 300 is expected for every query.
- **The label-free table of K** (`configs/v2/kaggle.yaml`, `label_free_table`) is reported with no pass or fail.

**The stop conditions** (the user's):
- the rehearsal fails;
- a structural check fails;
- the cost passes the plan's worst case or would pass the cap;
- a lock would need a change;
- a new package is needed.

New code may be fixed and its job run again, reported and labelled, as long as no lock and no frozen file changes.

**v2-s5-m2's results** (2026-12-13 UTC; `docs/final_report.md` §7.3; `docs/decisions.md`, "v2-s5-m2: the results"; **measured**). No stop condition held, no job failed or ran again, and no metric of K exists.
- **What ran**: 50 jobs at `b9dc16a`. They were the rehearsal, K's training, the 18 shards with their DCNv2 parts, and the submission job.
- **K's training** (`docs/final_report.md` §7.3, Table 98): every model once, on T1–T4, by the three locks. Among them:
  - R6's update on T4: 215,083 new rows, loss 5.1219;
  - R5's one fit: 740,816 customers with factors;
  - S2-f1: 13,583,845 rows, 1,000 trees;
  - C: 3 epochs, last loss 2.6622.
- **The rehearsal passed with nothing different from m0** (Table 99). For the 7,698 T4 buyers of R01 and R02, every input and output equals m0's frozen files of T4 bit for bit. The tolerances of the rule were not needed, and nothing depends on which other customers are queried.
- **R5's check in K01 passed**: all 41,339 customers with factors have R5 rows, and the largest difference of 1,000 sampled scores is 1.01e-7.
- **The two files passed every structural check and the round trip** (Table 100). Each has 1,371,980 rows and 270,280,083 bytes, and no customer has fewer than 12 predictions. They are in `states/s5m2-kaggle/submission/`.
- **The label-free table** (Table 101): K's Top-12s hold fewer new articles than T4's (0.304 against 0.390 for the blend), and the two files share 10.45 of 12 articles a customer.
- **Cost**: 4.4410 USD of the cap of 10 (0.90 of the realistic plan). The submission job came 0.0011 USD above its part's worst case. Stage 5 so far: 8.0253 USD of 20.
- **A breach of the rule for the files**: copying m2's records began to copy the two files to the laptop. It was stopped, and two partial copies stayed in a git-ignored folder of the repository; they were removed on 2026-12-15, by the user's decision and as a one-time exception to AGENTS.md §3.4. `infra/operate.sh v2-download-records` now excludes the folder `submission/`.
- **The submissions**: the agent submitted both files on 2026-12-16 UTC, once each, on the user's decision of 2026-12-15. The references are 59963730 (blend) and 59963758 (LightGBM alone), and both are scored (`docs/decisions.md`, 2026-12-16).
- **The verdict** (m4, the user's decision 2 of 2026-12-15, which moved it from m3; §5.17): `scripts/v2_kaggle_verdict.py` read the four scores by `configs/v2/kaggle.yaml` on 2026-12-17.

### 5.16 Stage 5, v2-s5-m3: the depth-1,500 follow-up (added after the T weeks were opened; one configuration; reported only)

> **Added after the T weeks were opened. One configuration. Reported only.** Nothing is reselected, retuned or relocked, whatever the result.

The user's task and decisions of 2026-12-15 (`docs/decisions.md`, 2026-12-16, "v2-s5-m3 starts"). m3's config is `configs/v2/depth_followup.yaml`, committed before its first job and never extended after a result. m3's cap is 10 USD (8 in the task, raised by the user's decision of 2026-12-16 to leave room for a rerun).

**The question.** Had the pre-ranker's lock said depth 1,500 instead of 800, would the LightGBM arm's MAP@12 be higher? The depth was chosen in v2-s3-m2 on Recall@300, before any ranker result existed (§5.9). At 1,500 the Recall@300 of F1–F4 is 0.64% higher and the new-article Recall@300 5.77% higher (§8). The effect on MAP@12 was never measured.

**The user's decisions** (**planned**):
- **One added evaluation on the T weeks' labels, of a configuration that is not the lock** (decision 3). m1's evaluation, its gate and its result table are not run again and not touched. T1–T4 is used data, and this is a second look at its labels.
- **The only variable is the depth.**
  - **The candidates**: the recall lock's at its nested depth 1,500, which is the whole frozen union. They are read, not generated again.
  - **The pre-ranker**: the lock's configuration (run A, its 38 columns), trained on the four weeks before each target at depth 1,500, and scoring all candidates. The cut stays 300. Each panel is written once.
  - **The ranker**: the LightGBM arm only (S2-f1: its 69 columns, the lock's sampling, 1,000 trees read at 600), trained walk-forward on the new panels. No DCNv2 and no blend.
  - **The targets**: V1–V4 (seeds 42, 43 and 44) and T1–T4 (seed 42). So the panels at 1,500 of F1–F4, V1–V4 and T1–T4 are needed, each from a pre-ranker trained on the four weeks before it.
- **The control is the record, not a new run**:
  - on V1–V4, S2-f1 at 600 trees with seeds 42, 43 and 44: 0.034208, 0.034068 and 0.034043 (`configs/v2/rank.lock.yaml`; `results/v2_s4_m3/final_sums_lock-lgb.csv`, `search_sums_seed43.csv`, `search_sums_seed44.csv`);
  - on T1–T4, m1's LightGBM arm alone: 0.040898 (`results/v2_s5_m1/s5m1-eval/final_eval_t.csv`).
- **The same machine type and thread setting as the control's runs**: `c4-highcpu-16` with the thread setting `all` (13), as every job of v2-s4-m1, v2-s4-m3, v2-s5-m0 and v2-s5-m1 (their `jobs.csv`).

**What depth means** (from reading the code and the records). A depth is a set of nested quotas, one per channel. Each pair gets the shallowest depth at which a channel ranks it within its quota (`hmrec.preranking.pairs.depth_expression`). Depth 1,500 is the lock's full quotas, so every frozen pair has a depth of at most 1,500. **No column of the pre-ranking table depends on the depth**: `n_channels`, `best_rank` and `rrf_score` are computed over the six channels at 1,500 before any filter (`configs/v2/ranking.yaml`: "No column of the table depends on the other rows of its query"). So a row's values are the same at both depths. The depth changes:
- which rows the table, the samples and the panel hold;
- the query groups of the pre-ranker's training, and with them its truncation level.

At 1,500 a week's table holds about 1.9 times the rows at 800: 1,474.9 to 1,499.5 rows a query on F1–F4, against 769.3 to 785.3 at 800 on F4, V1–V4 and T1–T4 (derived: the rows of each table's record, `table.json` in the states' records, divided by the week's queries in `results/v2_s3_m2/search_sums_m2-final-A.csv`, `results/v2_s4_m3/final_sums_lock-lgb.csv` and `results/v2_s5_m1/s5m1-eval/final_eval_t.csv`).

**What is reused** (the same configuration bit for bit) **and what is new**:

| Item | Reused or new | Evidence that it is the same configuration |
|---|---|---|
| The candidates of F1–F4, V1–V4 (`states/s2m3-candidates`) and T1–T4 (`states/s5m0-test`) | reused | every channel generated at its full quota; depth 1,500 is the whole file |
| The sources of each V and T week's table (R12's vectors, R4's source, the lookups, R5's factors, v2's R6 vectors) | reused, read from the state that holds them, checked by sha256 | not computed again. Each new table's rows with depth ≤ 800 must equal the frozen table at 800, value for value (the check of every week part) |
| F1–F4's pre-ranking tables (`states/s3m0-prerank`) | reused | built over the whole union (474.8 M rows) |
| The pre-ranker's samples of D1–D4 and F1–F4 (`states/s3m0-prerank`) | reused | drawn once over every pair (160 negatives a positive in drawn order); the depth is a filter when they are read, so at 1,500 nothing is filtered |
| Run A's models at 1,500 for F1–F4 (`added-A`), through m2-final-A's kept scores at 50 trees | reused, after a check | the lock's configuration at 1,500, except that the models were trained to 300 trees and read at 50. With `deterministic` on, the first 50 trees are those of a 50-tree training (`configs/v2/preranking_search.yaml`); in v2-s4-m0 a model trained again had the lock's sha256. **The check**: part `panels-F` trains F4's model again at 1,500 to 50 trees by m3's code, and its scores of F4 must equal m2-final-A's exactly; otherwise m3 stops |
| The pre-ranking tables of V1–V4 and T1–T4 at 1,500; the pre-ranker's samples of V1–V4 and T1–T3 at 1,500 | new | stage 4's and stage 5's tables and samples were kept at 800 only |
| The pre-ranker's models of V1–V4 and T1–T4 at 1,500, and their panels | new | each trained on the four weeks before its target |
| The panels of F1–F4 at 1,500 | new, cut from m2-final-A's kept scores | the panel builder of v2-s3-m2, on every candidate |
| The wide tables and the ranker's samples of the twelve panels | new | the panels differ |
| S2-f1: 12 trainings for V1–V4 (three seeds), 4 for T1–T4 (seed 42) | new | trained as m1 trained it. Seeds 43 and 44 are set as v2-s4-m3 set them: `seed` only, with `data_random_seed` 42, so the Dataset is the same |

**The control check, before any run at 1,500** (parts `c-week-V4` to `c-compare`, into the control check's own state, `states/s5m3-depth-control-2`). m3's own code runs at depth 800 for target V4:
- V4's table and the pre-ranker's samples equal stage 4's, value for value; the four float sums of `configs/v2/ranking.yaml` within 1e-6, as stage 4 allowed.
- V4's pre-ranker, trained on the frozen samples of F4 and V1–V3 at 800, has the sha256 of stage 4's model of V4. Its panel holds the same pairs as stage 4's, with the same scores and ranks.
- V4's wide table equals stage 4's.
- S2-f1 seed 42, trained on the frozen wide tables and samples of F4 and V1–V3, has the sha256 of m1's model of V4. Its AP@12 sum of V4 at 600 trees equals the record's (2681.126988519237, `final_sums_lock-lgb.csv`) within 1e-9, so its MAP@12 is within 1e-9.

If any of these fails, m3 stops and reports. The check covers seed 42; seeds 43 and 44 differ only in LightGBM's `seed`, set as in v2-s4-m3.

**What is measured** (at both depths, per week and pooled by query; on all queries, the new-article slice and the no-history slice, as stage 4 defines them):
- **The stages**: the union recall at the depth, the panel's Recall@300 and the retention. At 800 they are computed again from the frozen tables and panels and must equal their records.
- **MAP@12 pooled by query and per week**, with the two slices: per seed and the mean of the three seeds on V1–V4, seed 42 on T1–T4.
- **How much the deeper candidates are used**: the share of the panel's rows, and of each seed's Top-12 rows, whose depth is above 800; the share of the 1,500 panel's rows that the 800 panel also holds.
- **The cost of depth, measured**: rows per query, and the seconds and computed USD per week of the table, the pre-ranker's training and the scoring. The 800 values come from stage 4's and stage 5's records, the 1,500 values from this run. The table is computed on the laptop from the downloaded records.

**The readings and the predictions** (fixed in `configs/v2/depth_followup.yaml` before any result; applied by the config, not by judgement). d = the 1,500 value / the control's value − 1, on MAP@12 pooled by query; a week is higher when its 1,500 value is strictly above the control's in that week.
- **"Depth 1,500 helps on V1–V4"**: the mean of the three seeds is at least 1% above the control's mean and higher in at least 3 of the 4 weeks (each week the mean of the three seeds).
- **"Depth 1,500 helps on T1–T4"**: seed 42 is at least 1% above 0.040898 and higher in at least 3 of the 4 weeks.
- **Otherwise**: "hurts" if d is −1% or lower, and "no detectable effect" for the rest. The rest includes a d of +1% or more that is higher in fewer than 3 weeks; the report names that case so.
- **The yardstick for noise** is S2-f1's seed spread on V1–V4 at 600 trees, 0.481% (`configs/v2/rank.lock.yaml`). It is reported next to every d and changes no reading.
- **The advisor's predictions** (the user wrote none; no formal source): V1–V4 pooled −0.5% to +0.5%; T1–T4 pooled 0% to +1%; the new-article slice +1% to +3% on each. Each is written "inside", "below" or "above" with its measured d.

**How the labels are read.** Each read is recorded first, in m3's state.
- **F and V labels**, through `hmrec.eval.fv_week_labels` with a purpose of m3's own:
  - V4's, in the control check;
  - V1–V4's, for the pre-ranker's samples at 1,500;
  - F1–F4's and V1–V4's, for the ranker's samples;
  - V1–V4's, for the evaluation.
- **T labels, through a door of m3's own**, `hmrec.eval.depth_t_labels`, with two purposes:
  - **training**: T1–T3's label sets, for the pre-ranker's samples and the ranker's samples. T4's are refused.
  - **evaluation**: T1–T4's label sets, in part `eval-T` only, once. The door refuses once m3's T result table exists.
  - **Its guards**: it refuses every other week and every job that is not m3's (`HMREC_V2_MILESTONE`), before anything is read. Only m3's answers module imports it.
  - **m1's doors are not used**: `hmrec.eval.t_train_labels` refuses T4, and `hmrec.eval.t_final_labels` opens a week only with m1's permit, which its gate no longer issues.

**The parts** (`configs/v2/depth_followup.yaml`; a job runs only a part the walk names as runnable; up to 3 CPU jobs side by side; no GPU job):
1. **The control check**: `c-week-V4`, `c-prerank-V4`, `c-wide-V4`, `c-lgb-V4`, `c-compare`, one after another.
2. **The first wave, side by side**:
   - `panels-F`: the reuse check of run A, then F1–F4's panels;
   - `week-V1` to `week-V4` and `week-T1` to `week-T4`: the tables at 1,500, the samples, and the check against 800.
3. **The pre-ranker**: `prerank-V` after the four V weeks, and `prerank-T` after all eight weeks.
4. **The rest of the path**:
   - the twelve `wide-*` parts, each after its panel;
   - `samples-FV` and `samples-T`;
   - `lgb-V1` to `lgb-V4` (three seeds each) and `lgb-T1` to `lgb-T4`.
5. **The two evaluations**: `eval-V`, then `eval-T`. Each result table is written once.

**The code** (written in phase 2):
- **A new package, `hmrec.depth_followup`**: it composes stage 5's path (`hmrec.final_test`) and the steps of stages 3 and 4 by import, through a view of m0's context on m3's state. The view replaces the depth of `configs/v2/ranking.yaml` (`v_tables.keep_depth`) and of the pre-ranker lock in memory, and edits neither file.
- **No module of stages 3–5 was changed.** The design planned three optional arguments; m3's own modules do the same with the stages' functions instead:
  - its samples step reads the depth from the view and its labels from m3's door;
  - its week part COPIES the week's three sources (R12's vectors, R4's source, the lookups) from the frozen state into m3's state, checked by sha256, so stage 4's unchanged table step reads them there;
  - its pre-ranker trains the lock's configuration with only the depth replaced;
  - its LightGBM step sets only LightGBM's `seed`, as v2-s4-m3 did.
- **The control check writes a state of its own, `states/s5m3-depth-control-2`** (decided before any job, `docs/decisions.md`, 2026-12-16). A state root lies directly in `states/` (`hmrec.v2_runtime.require_v2_state_root`, which the LightGBM entry applies), so a folder inside m3's state cannot hold the control's outputs. Every job runs on m3's state, and every part's row goes to m3's `results/`.
- **The new T door** (`hmrec.eval.depth_t_labels`) **and three label purposes** (`hmrec.eval.label_access`).
- **Scripts**: `scripts/v2_depth.py --run <part>` and `scripts/v2_depth_status.py` (laptop: the walk). The cost-of-depth table is computed on the laptop from the downloaded records.
- **Code rules**: `tests/unit/test_depth_followup_code_rules.py`. Only `evaluate` imports a metric module. No module imports m1's evaluation, its gate or its doors, or any DCNv2 module. Only `answers` imports the T door and stage 4's F/V door. The code rules of the packages m3 reuses now name it next to `hmrec.kaggle`.

**The job plan** (`results/v2_s5_m3/job_plan.csv`, **planned**, from the measured times of the same operations): 40 jobs on `c4-highcpu-16`, 5.1707 USD realistic and 7.7563 worst (each part 1.5 times its realistic time), under the cap of 10 (8 when the plan was written).
- **Shares of the realistic cost** (derived from the plan's rows): S2-f1's 16 trainings 2.0344 USD (39.3%), the eight tables at 1,500 1.0303 (19.9%), the twelve wide tables 0.8607 (16.6%), the pre-ranker 0.4694 (9.1%) and the control check 0.3586 (6.9%).
- **Reruns**: under the cap of 8 the worst case left 0.24 USD for a job run again; the user raised the cap to 10 for that reason (2026-12-16). A job that would pass the cap stops m3.

**The stop conditions** (phase 2):
- the control check fails;
- the cost passes the plan's worst case, or the next job would pass the cap;
- a lock or a frozen file would need a change;
- a new package is needed.

New code may be fixed and its job run again; the report says what was rerun and why.

**The states**:
- **Written**: m3 writes only `states/s5m3-depth` (new) and, for the control check, `states/s5m3-depth-control-2` (new). The first control attempt wrote `states/s5m3-depth-control`, which is never written again (`docs/decisions.md`, 2026-12-17).
- **Read, never written**: `states/s2m3-candidates`, `states/s2m0-recall`, `states/s3m0-prerank`, `states/s3m1-search`, `states/s4m0-ranking`, `states/s4m1-lgb` and `states/s5m0-test`.

**The limits, stated now**: the LightGBM arm only (the blend, which serves, is not measured at 1,500); one seed on T; T is used data and this is a second look at its labels; the cut of 300 is not varied; the pre-ranker is the lock's configuration, which m1 searched at depth 1,500 on F1–F4 (§5.8), and nothing of it is tuned again.

**The results** (**measured**, 2026-12-16 UTC; `docs/final_report.md` §7.4; `results/v2_s5_m3/`). Nothing was reselected, retuned or relocked.
- **The control check passed bit for bit** (`depth_checks_c-*.csv`): m3's code at 800 for V4 gave stage 4's table, samples, pre-ranker (sha256), panel and wide table, the lock's S2-f1 model (sha256), and V4's sum of AP@12 at 600 trees with a difference of 0.
- **By the readings, depth 1,500 has no detectable effect** (`depth_readings_eval-V.csv`, `depth_readings_eval-T.csv`):
  - on V1–V4, the mean of three seeds is 0.034154 against the control's 0.034106 (+0.139%);
  - on T1–T4, seed 42 scores 0.041014 against 0.040898 (+0.284%);
  - both are higher in 4 of 4 weeks, below the 1% of the readings and below the seed spread of 0.481%. On V, seed 42 alone is 0.09% lower at 1,500 (derived).
- **The predictions**: V pooled and T pooled are inside their ranges. The new-article slice is below its range on both: −0.66% on V, +0.09% on T, against +1% to +3%.
- **The stages** (pooled): the union recall is 25–28% higher at 1,500 (derived), the panel's Recall@300 1.36% (V) and 1.83% (T) higher, and the new-article Recall@300 8.2% (V) and 8.5% (T) higher. Fewer than 1% of the Top-12 rows come from beyond depth 800 (0.69–0.77% on V by seed, 0.89% on T), against 6.76% (V) and 11.56% (T) of the panel's rows.
- **The cost of depth** (`depth_costs.csv`, computed): on V1–V4 the table, the pre-ranker's training and the panel step cost 1.64 times as much at 1,500, 0.037 USD a week more (derived). The wide table and the ranker cost the same.
- **Three jobs failed on bugs in m3's new code and ran again after the fixes** (`docs/decisions.md`, 2026-12-17): the copy of a source's record, the naming of a control-state folder, and the evaluation's joins, which passed the memory line after its tables were written. The rerun of `eval-V` reproduced its three tables row for row, and `eval-T` ran once.
- **Cost**: 43 jobs, 4.4038 USD of the cap of 10, against 5.1707 realistic and 7.7563 worst.

### 5.17 Stage 5, v2-s5-m4: the Kaggle verdict, the computed costs against the bill, the close of stage 5 (closed)

The user's task of 2026-12-17 (`docs/decisions.md`, "v2-s5-m4 starts"). **No cloud job runs in m4.** Its config is `configs/v2/stage5_close.yaml`, its code `hmrec.stage5_close` and `scripts/v2_stage5_close.py`, its tables `results/v2_s5_m4/`.

- **The verdict**: `scripts/v2_kaggle_verdict.py`, unchanged, on the four scores recorded on 2026-12-16, by `configs/v2/kaggle.yaml`. The Private score counts. Nothing is reselected, retuned, relocked or resubmitted after it.
- **The position**: where the blend's Private score would stand on the final private leaderboard, found the way v1's was. It is the count of the leaderboard scores v1 recorded on 2026-11-19 that are above it, plus one, labelled a late submission, not an official rank.
- **The bill**: the user's billing export of the project, grouped by SKU, from 2026-12-01.
  - It is read outside the repository, and only aggregated rows are written.
  - The machine and GPU hours are compared with every `jobs.csv`, with no currency.
  - The billed cost is compared with the computed one in the billing account's currency, and in USD at a rate derived from the export alone: `n1-standard-8`'s billed cost per hour against its training list price.
  - The comparison names what the computed cost never included, and what the C4 SKU charges.
- **The storage**: the bucket, state by state, measured to the end. For each state: its size, its monthly cost at the list price, and what still reads it. Nothing is deleted.

**The results** (2026-12-17; `docs/final_report.md` §7.3, §7.5, §9):
- **The verdict**: the blend's Private score 0.03714 is above v1's recorded 0.03600 on the Kaggle week (+3.17%). It cannot be told apart from the LightGBM arm's 0.03700 (+0.38%). Both of the advisor's predictions are inside their ranges.
- **The position**: 3 of 2,954, a late submission, not an official rank.
- **The bill**, in Australian dollars (the user's answer):
  - the machines' billed hours equal the jobs' hours;
  - at 1.506433 AUD per USD (derived from the export) their SKUs charge the list prices, the C4 training SKU included (−0.014% from the prediction table's price);
  - the T4 has no row in the export;
  - 14.41 AUD (9.57 USD) of the period's bill was never in a computed cost.
- **The bucket**: 357,181,041,392 bytes, about 6.65 USD a month at the list price. Of it, 141.50 GiB are in 12 states nothing reads any more; the user decides about them.
- **Stage 5**: 136 jobs, 12.4291 USD computed of its cap of 20. v2: 381 jobs, 65.1472 USD of its budget of 100.

### 5.18 Stage 6, v2-s6-m0: the design of MLOps for v2 and the trial of the orchestrator

The user's task and seven decisions of 2026-12-17 (`docs/decisions.md`, "v2-s6-m0 starts"). **The design is `docs/mlops_v2.md`**, which governs how the system runs; this document governs the system, and nothing of it changes in stage 6. m0's cap is 1.5 USD.

- **The decisions**: the orchestrator is Vertex AI Pipelines, tried first with a toy pipeline, with a driver of the project's own in a Cloud Run job as the fallback; the replay is two full-customer ticks started by the scheduler (2020-09-16 and 2020-09-23); v2 gets a Cloud Run service of its own, and v1's demo is not touched; v2's ticks and releases join the local MLflow view; the chains' recovery after a withdrawal is minimal, with a seventh drill; no state is deleted, and one retention rule for states and images is decided in stage 6.
- **Phase 1** (approved on 2026-12-17): the design, the draft configs, the proposal of `infra/setup.sh` (section 11), the trial's job plan. The two packages of `orchestration/` (kfp 2.18.3, google-cloud-pipeline-components 2.23.1) were approved by the user, in a uv project of their own that runs on the laptop and in CI only.
- **Phase 2, the trial** (`docs/mlops_v2.md` §17; `docs/final_report.md` §10.1): three runs, by hand with a task that fails on purpose, by hand again on the same state, and by a schedule. **Every point of `docs/mlops_v2.md` §17.3 held**, and the design needs no change.
  - **Found, and carried into m1**: a C4 task names its boot disk; a task's id is a signed 64-bit integer, which keys `hmrec.job_once`; a schedule's cron has no time-zone prefix and fires in UTC; a task waited 12–665 s for its machine.
  - **Not tested**: whether a fourth C4 job waits for the quota or fails.
  - **The cost**: 30 custom jobs in 5 runs, 0.3336 USD computed (start to end, plus 0.03 USD a run), 1.1496 USD counting each job from its creation, of the cap of 1.5. A short task's cost is computed from start to end, the span the bill matched in stage 5; the bill of stage 6's days showed the same for pipeline tasks (`docs/final_report.md` §9, Table 7).

### 5.19 Stage 6, v2-s6-m1: the tick as a pipeline, rehearsed in buyers mode on T4

The user's task and decisions of 2026-12-18 (`docs/decisions.md`, "v2-s6-m1 starts"); the design is `docs/mlops_v2.md` §4–§10 and §14.1; m1's cap is 3 USD. Nothing of the system changes: every task of the tick calls the functions of stages 2–5 (`hmrec.tick_v2`).

- **Phase 1** (approved on 2026-12-18): the tick's tasks, the pipeline's state and its bootstrap, the release with its checks, the pointer, stage 6's door to T4's labels, the pipeline definition, the final `configs/v2/tick.yaml` and `configs/v2/tick_monitoring.yaml`, and the job plan. Five points where the build differs from the design were agreed as built (`docs/mlops_v2.md` §4.2, §6.1, §6.2, §10).
- **Phase 2** (`docs/final_report.md` §10.2): the probe (a fourth C4 job waits for the quota, so the loop runs four at once); the T4 tick from the bootstrap, with R5's factors from m0's frozen T4 fit and a failure injected inside `o5-shard`, then its resume; the close-only tick at K's anchor; the comparisons of `docs/mlops_v2.md` §14.1. **Every rule held**: the T4 week equals stage 5 m0's files by sha256, T4's AP@12 sums equal the one evaluation's records exactly, and T4's samples and the chains' updates match the Kaggle week's run.
- **Added by the user's decisions of 2026-12-18**: the supersede command, which closes an attempt that new code replaces (`docs/mlops_v2.md` §6.3), and the rule that no two tasks that can run at the same time write the same object (`docs/mlops_v2.md` §2, §6.6). Three attempts failed on bugs of the tick's code and were superseded.
- **The cost**: 57 custom jobs, 1.1176 USD computed (2.5183 USD counting each job from its creation) of the cap of 3.

### 5.20 Stage 6, v2-s6-m2: the two full-customer ticks, the releases, the service

The user's task and decisions of 2026-12-19 to 2026-12-22 (`docs/decisions.md`, the entries of v2-s6-m2); the design is `docs/mlops_v2.md` §7–§13 and §14.2; m2's cap is 16 USD computed. Nothing of the system changes.

- **Phase 1** (approved on 2026-12-19): full-customer mode, the closed week's buyers' view, the serving form and the service of v2, rollback and withdrawal, retention, one run per state, the monitoring signals, the comparisons of §14.2 and the check of §7, the MLflow view of v2's ticks and releases. Twelve points where the build differs from the design were agreed as built.
- **Phase 2** (`docs/final_report.md` §10.3): the smoke (the same code on T4's 68,984 buyers in 5 shards), then the T4 tick and the K tick for all 1,371,980 customers in 18 shards. **The K tick was started by its schedule, cancelled at `c3-samples`' limit of 60 minutes, and finished by one resumed hand run.** Both releases are published and serve the blend, and v2's service answers from the current one.
- **Three acceptance rules were corrected**: MAP@12 of T4 before any run, full-k after the smoke's result, and the check of §7 for `seq_dot` after its result on the pipeline. Rows that failed under a first rule stay recorded as failed.
- **What was learned about the system**: a second training of the same week changes 4.3% of the lists of each arm, most of them in the order only (0.7–0.9% get another article), and every difference that was traced comes from R12's update, which is not reproducible. A customer's R12 vector can also differ in its last float step with the other customers of its batch.
- **The cost**: 179 custom jobs, 11.7094 USD computed (17.1503 USD counting each job from its creation) of the cap of 16.

### 5.21 Stage 6, v2-s6-m3: the tick fixed, its monitoring completed, R12's reproducibility

The user's task and seven decisions of 2026-12-22 (`docs/decisions.md`, the entries of v2-s6-m3); the design is `docs/mlops_v2.md` §4.4, §6.3, §6.6, §7, §8.4, §10, §11, §12.3–§12.6, §14.3 and §15; m3's cap is 9 USD computed. Nothing of the system changes, with one possible exception that the user decided by a rule: R12's update may run under torch's deterministic algorithms, which changes how torch computes and no hyperparameter, seed or row.

- **Phase 1** (built and approved on 2026-12-22; no cloud job): the tick's fixes, the score sources' signals and the formula of their limits (`configs/v2/score_sources.yaml`), the measurement of R12's repeats (`configs/v2/r12_repeats.yaml`), the timing of the move, the service's check, the job plan.
- **Added with the approval, before the first job**: an alert line of its own for a broken score source; every alert kind with the place that writes it; the reading of m2's releases with m3's code; the traces of a stopped task; the degraded path as it can run; what m4's drills need of the tick's code, because m4 changes none of it. The plan with them: 88 jobs, 4.25 USD realistic and 6.66 worst.
- **Phase 2**: (1) V4 with R12's update made again, three times as today and twice under the setting, after a control that must give V4's record; decision 4 by its three conditions. (2) The history of the signals from the kept weeks, and their limits by the formula. (3) The move of `c3-samples` at full size, exact against m2's, and its time limit (3 times the measured time). (2) and (3) may run beside (1). (4) The smoke again on new states, and its K tick trained twice if the setting is adopted. (5) The check of the live service, and m2's two releases read with m3's code.
- **Labels**: V weeks by the project's rule (the F and V door, each read recorded first); T4's only by the smoke's K ticks and its check of §7, through stage 6's door, each recorded first. No label of T1–T3 is read.
- **Phase 2 ran on 2026-12-22** (`docs/final_report.md` §10.4):
  - **Decision 4 holds**: two deterministic updates have equal tensors, at 1.07 times the training time, and V4's MAP@12 of the served order is 0.011% above the record. Later ticks use the setting. Over three updates made as before, that MAP@12 spreads by 0.012%, against 0.48% of LightGBM's seed noise.
  - **The move of `c3-samples` at full size** takes 421.2 s, against 3,574 s in m2, with every file equal. Its limit is 29 minutes.
  - **The limits of the score sources** were computed once from the kept weeks and committed before the smoke (`docs/mlops_v2.md` §12.4).
  - **m2's two releases** can be read by m3's code.
  - **The smoke** from the final images: both ticks by their schedules; all 62 judged rows of its six comparisons passed, the check of §7 without one value that differs. One of the new signals was flagged, on a score that was right, because the smoke's customers had all just bought (`docs/mlops_v2.md` §12.4).
  - **One week trained twice inside the tick**: R12's tensors are equal, and all 68,984 customers of the smoke get the same lists in both arms; without the setting 1.5–1.6% of them change.
  - **The live service**: 105 of 105 answers as expected, in 149.5 s instead of 22 min 23 s (0.80 questions a second).
- **What was found on the way**: m1's and m2's ticks had written every monitoring signal without a history or a rule; the degraded path had three gaps that no run had met. Both are fixed, and the smoke ran with the fixes (`docs/mlops_v2.md` §10, §12.3).
- **The cost**: 89 custom jobs, 3.8829 USD computed of m3's cap of 9 (4.2540 planned); stage 6 so far 17.0435 USD of its cap of 26.

### 5.22 Stage 6, v2-s6-m4: the alert policies, the nine drills, the close of stage 6

The user's task and seven decisions of 2026-12-23 (`docs/decisions.md`, the entries of v2-s6-m4); the design is `docs/mlops_v2.md` §12.6, §12.7, §13.5, §15 and §18; the drills are `configs/v2/drills.yaml`; m4's cap is 6 USD computed (it was 4). **m4 changes no code of the tick**: every pipeline run and every command of the tick runs from m3's final images. No label set is read, nothing is deleted, and the two full-customer ticks are not run again.

- **Phase 1** (built on 2026-12-23; no cloud job): the proposal of five alert policies (`infra/setup.sh`, which the user runs); the runbook; the drills' copies, doctored files, previews, evidence and judge; the scan of drill 9b with its rule; the tooling of the lists and the bill.
- **Approved on 2026-12-23**, with the user's five answers and the advisor's four corrections, made before any row ran (`docs/decisions.md`, "v2-s6-m4: phase 1 approved"). The two kinds of alert that no drill provoked are provoked now: `prediction_set_load_failed` at the start of drill 5, `tick_cost` by a check of its own on made-up tries. The keep set holds what a rollback reads, and leaves out K's 18 shards. The plan: 106 jobs and 8 runs, 2.49 USD realistic and 3.68 worst (`results/v2_s6_m4/job_plan.csv`).
- **Phase 2 ran on 2026-12-23**, after the user's word that ten alert policies exist (`docs/final_report.md` §10.5). **Every drill passed every one of its committed rows**, drill 5 on its third try and drill 2's second form on its second; every remake was for the drill's own set-up. **Drill 2's second form ran as the last drill**: one shard of five failed after DCNv2 had trained, and every customer of all five shards got the LightGBM arm's list. Every kind of alert opened its policy's incident.
  - **What was found**: the monitoring sees a stale checkpoint of R12 only from four weekly updates back on, and a run that is cancelled tells nobody. Neither was changed: the first needs a change of the tick's code, the second one of `infra/setup.sh`.
  - **The lists**: every state, image and cloud resource, and a proposed keep set of 12.84 GiB of the bucket's 676.42. Nothing was deleted.
  - **The cost**: 123 custom jobs in and beside 9 pipeline runs, 2.4005 USD computed of the cap of 6.
  - **The emails**: the user checked them against the 25 incidents, policy by policy, on 2026-12-24; emails of all nine policies arrived.
  - **m5 follows** (the user's decision of 2026-12-24): the check of the week a checkpoint names itself, and the check that an update trained anything, are built in a small milestone of their own, v2-s6-m5. **The bill of stage 6 is read once, after m5**, and m4 is merged without it.
- **Stops**: a drill that shows a fault of the tick's own code (the user decides between a fix and a recorded known fault); a drill's third remake; the cap; a refusal that needs a grant; a policy that does not open its incident.

### 5.23 Stage 6, v2-s6-m5: a chain checkpoint is checked by what it says of itself

The user's task and six decisions of 2026-12-24 (`docs/decisions.md`, the entries of v2-s6-m5); the design is `docs/mlops_v2.md` §8.5, §12.7, §14.4 and §15.7; the rows are `configs/v2/drills_m5.yaml`; m5's cap is 4 USD computed. m4 found that a checkpoint of R12 one, two or three weekly updates behind passes every check of a release and raises no signal. m5 closes that gap, and then stage 6 closes.

- **The two checks**, for both chains (R6 and R12):
  1. **The week a file names.** Every weekly update writes into its checkpoint the week it was trained on. No task of a tick computes anything from a file that names another week than the tick expects: not after an update, not from the bootstrap's copy, not from the parent, and not when the chain's task is skipped by its record. The release's check `chains` asks the files too, and its row says what they answered.
  2. **An update that trains nothing.** If every tensor of the updated model equals its parent's, the task stops before it commits the checkpoint. Otherwise the record says how many differ.
- **A checkpoint that fails one of them stops the tick, and no release is made with it** (the user's decision 3). It is no signal that only alerts.
- **Nothing else changes.** No setting, no task, no edge of the pipeline's graph, no kind of alert, no lock and no other frozen config; nothing of the service. The compiled pipeline of a tick is the one of m3's code but for the names of the state and the milestone (**measured** on the laptop, `docs/decisions.md`, 2026-12-24).
- **Phase 1** (built on 2026-12-24; no cloud job and no image): the checks and their tests; stage 6's door, open for the K tick of m5's smoke only; the declarations of the two states; the rows, the copies and the judges of the smoke and of drill 10.
- **The plan** (**planned**; `results/v2_s6_m5/`): 55 jobs and 3 runs, 1.64 USD realistic and 2.42 worst, against the cap of 4; 30.66 GiB more in the bucket; 165 minutes one after another.
- **Phase 2 ran on 2026-12-24** (**measured**, `docs/final_report.md` §10.7): the smoke equals m3's in every judged row, and drill 10 stopped the tick as it should, on its first try. The advisor accepted it as reported the same day.
- **The bill of stage 6's days** was read on 2026-12-25 (**measured**, `docs/final_report.md` §9, Table 7): 40.7 AUD, 27.04 USD at the rate it gives, against 21.02 USD computed. A pipeline task is billed from its start to its end. Stage 6 is closed.
- **What phase 2 was to do**, after the advisor's review:
  1. **m3's smoke again from m5's images**, on a state of its own with a bootstrap of its own: the T4 tick, then the K tick, 68,984 customers. The control is m3's smoke. Judged: both runs and both releases, the week each file names, every tensor of both updated chain models equal to m3's, and the label reads. What a CPU computes and what a GPU trains is reported beside m3's own second training of the K week.
  2. **Drill 10**: on a copy of that smoke after the K tick's close half, the parent's file stands under the name of R12's update, and every record names it. m4's scan read exactly 1 for both signals of that file. The tick must stop, and nothing may be published.
  3. The live service's check, the lists again, the documents, the report.
- **Labels**: the K tick of the smoke reads T4's label sets as m3's smoke did, by `c2-evaluate` and `c3-samples`, through stage 6's door, each read recorded first; the two chains read T4's purchases, recorded first. A K tick that is resumed, or runs again after a supersede, may read them again (the user's word of 2026-12-24). Nothing else reads one, and nothing is evaluated anew or selected.
- **What m5 does not show**: a full-customer tick by its images (the user's decision 5), a wrong file of R6, a wrong parent, a wrong file of the bootstrap, and an update that trained nothing. The last four are shown by tests only.
- **Stops**: a judged row of the smoke that fails; a drill's third remake; a third supersede of an attempt; the cap; a refusal that needs a grant; anything that would need a change of `infra/setup.sh`.

### 5.24 Stage 7, v2-s7-m0: the clean-up of the cloud

The user's task and seven decisions of 2026-12-25 (`docs/decisions.md`, the entries of v2-s7-m0). What stays, what goes, how an object comes back and what can no longer be done are `docs/mlops_v2.md` §13.6; the rules are `configs/v2/stage7_cleanup.yaml`; the tables are `results/v2_s7_m0/`; the cap is 1 USD computed. It is the only milestone of stage 7 that touches the cloud: stage 6 was the last stage that runs anything there, and the documents read the repository only. **Done** on 2026-12-26: 2 jobs, 0.0656 USD computed (**measured**, `results/v2_s7_m0/jobs.csv`); the results are `docs/final_report.md` §11.1.

- **Two committed lists decide the bucket, two the registry.** The keep list is made by the keep set's own rules (`configs/v2/stage6_close.yaml`) from a new listing, with `pipelines/` added; the delete list is every other object. Nothing is added to a list by hand.
- **Nothing is deleted without the user's word**, which names the sha256 of the delete lists. The advisor's review does not start phase 2.
- **The bucket's soft delete is the way back**, for seven days. It is not turned off, and nothing is purged.
- **Phase 1** (2026-12-25 and 26; no deletion, no job, no image; accepted by the advisor on 2026-12-26; **measured**):
  - **The listings equal m5's** in every folder, image and resource (`differences.csv`). New are two zero-byte markers, `states/` and `scratch/`, which m5's listing by folders could not see: 60,385 objects, 759,221,407,626 bytes.
  - **The lists**: 5,789 objects stay (13.29 GiB) and 54,596 go (693.79 GiB); 15 images stay and 108 go; 8 of the 29 other resources go. Phase 1 had 17 objects more on the delete list: the T4 release's two chain checkpoints and its R5 fit, which the user kept on 2026-12-26, so that both releases keep all six of their models.
  - **The small records** of every folder that loses something are on the laptop: 12,294 files, of which 74 were still missing and were fetched (`small_records.csv`). The rule of `v2-download-records` leaves out `.log` files and what lies in `.failed/` folders; those 258 were fetched too, after that table was written. All of these files have the content of their objects, not only the size (`small_records_content.csv`). No table that `docs/final_report.md` cites lies only in the bucket.
  - **A rollback on a mirror**: a folder on the laptop that holds only files of the keep list, 1,669 of them. `main`'s release command moved its pointer to the T4 release and back to the K release, without a network, and all six rows committed before the run passed (`mirror.csv`). On two copies, one with a named file missing and one with a changed bit, the command refused.
  - **The retention command** can delete m2's 3,852 files, all of them on the delete list. On a copy it deleted exactly its own list (`retention_on_a_copy.csv`).
  - **The commands that delete** exist for this milestone only, each property with a test. The eleven rows of the checks after the deletion are in the config, with the code that judges them.
- **The plan** (**planned**): two jobs, those of retention, which the user decided for: 0.10 USD realistic, 0.29 at worst (`job_plan.csv`); 97 minutes one after another (`time_plan.csv`). Afterwards the bucket costs about 0.27 USD a month (0.26 before the 17 objects) instead of 14.14, and the images at most 1.12 instead of 17.25. The soft-deleted week costs about 3.19 USD once (`storage_plan.csv`, derived; the bill has it, the computed cost does not).
- **Phase 2**, on the user's word of 2026-12-26, each step after the one before has passed: the listing again; the drill service, and the images' script once more without `--delete`; the restore test; retention, the smoke first; the bucket's list, one small folder first; the rows of the bucket and of the live service; the seven tables; the images, by the user's own run of `infra/delete_images.sh`; the second small list (what retention wrote into the smoke's state), on a word of its own; the listings once more.
  - **Done on 2026-12-25 (UTC)** (**measured**; `steps.csv`, `deletions.csv`, `jobs.csv`): everything before the images. Retention deleted 355 and 3,852 files, each run exactly its list, in two jobs of 31 and 271 s (0.0656 USD computed together). The run over the whole list had no failure: it deleted 50,374 objects, and the steps before it had deleted the other 4,222. After every step a new listing held what the two lists still promised, object for object.
  - **The rows judged after it** (`after_the_bucket/after.csv`, `after_the_tables/after.csv`): 10 of 11, all passed.
  - **Done on 2026-12-26 (UTC)** (**measured**): the 108 images, by the user's own run of the script; the second small list, three objects, on the user's word for its sha256; then everything looked at once more. **All eleven rows passed** (`after.csv`): the bucket holds the 5,789 kept objects unchanged and the three records that the pipeline's retention wrote, the registry exactly the 15 images that stay, and the live service gave 105 of 105 answers from an instance that started after the last deletion.
  - **Seen later**: the registry's stored size had not fallen 16 minutes after the last image went (`storage_after.csv`), nor after 1.7 hours. After 4.3 hours it was 12.92 GiB instead of 173.04 (`registry_stored_size.csv`; `docs/v2/mlops_v2.md` §13.6). It is reported, not judged.
- **Labels**: none is read. **Not touched**: v2's live service, v1's demo, the alert policies, the accounts and roles, Vertex AI's records, everything on the laptop.
- **What the mirror does not show**: the image, the bucket's mount and the job's rights. Jobs of m2 (on its smoke's state) and of m4 (drill 5) showed those with the same command, from the images of m2 and m3.
- **Stops**: a refusal, a count that differs from the list, a missing permission, a kept object that is missing or changed (it is restored first), anything that needs a new image, a package or a change of `infra/setup.sh`, and the cap.

### 5.25 Stage 7, v2-s7-m1: the documents move to their final places

The user's task of 2026-12-26, which carries out decision 5 of 2026-12-14 (`docs/v2/decisions_v2.md`). Nine documents get their final names and places. Their content does not change, nothing runs in the cloud but one reading of the registry's size, and no package is added. **Done** on 2026-12-26; the results are `docs/v2/milestone_results_v2.md` §11.2.

- **The places** are the table of `AGENTS.md` §1. The MLOps design moved with the others: the advisor added it, because decision 5 did not name it.
- **The move is a commit of its own**, made with `git mv`. Every file keeps its bytes, and every section its number. Two commits stand around it: before it, four tests learn to find the document they open by its name; after it, everything that names the new places. The pre-commit hook forces the first one, because it runs a test that opens the MLOps design.
- **Old paths are not rewritten in code, configs, results, log entries and older prose.** Many stand in frozen files, lock files and records, and the code of a tick is to stay the code of m5's image. One rule says what each old path means now, with the exception that v1's frozen files need. It stands in `AGENTS.md` §1 and at the top of `docs/README.md`.
- **Rewritten**: every path in `AGENTS.md`, in the root `README.md` (its text is a later milestone's) and on the status page, and the index `docs/README.md`. No moved document had a markdown link, so none could break.
- **From now on** a new entry, section, comment or config writes the new path. The two milestone documents stay maintained through stage 7.
- **A test holds it** (`tests/unit/test_document_references.py`): the links, the rule in its two places, the documents that the living pages name, and every section that is cited with a document's path.
- **Not touched**: the frozen files of `AGENTS.md` §3.3, the lock files, the results of earlier milestones, `src/`, `scripts/`, `configs/`, `infra/`, the cloud.
- **Two proposals wait for the user** (`docs/v2/decisions_v2.md`, 2026-12-26): matplotlib in a dependency group of its own for the figures, and pandoc on the laptop for the Word version. Nothing is installed.
- **Not started here**: the documents to be read on their own (§5.26, §5.27).

### 5.26 Stage 7, v2-s7-m2: the figures and the final report

The user's task and decisions of 2026-12-26 (`docs/v2/decisions_v2.md`). The milestone wrote the final report of v2, `docs/v2/final_report_v2.md`, and its twelve figures. It read committed files only: no cloud job, no image, no label. **Phase 1** (an outline with every number in its place, three figures, the mechanism for the numbers) was approved on 2026-12-26 with seven changes. **Phase 2** (the text, the other nine figures) was finished on 2026-12-27 (`docs/v2/milestone_results_v2.md` §11.3).

- **What the report is.** It is read on its own, in 30 to 40 minutes, by a reader who builds recommender systems and knows nothing of this repository. It reports; the record stays `docs/v2/milestone_results_v2.md`, and every section of the report ends with where its detail lies. It says no more than the readings that were agreed with the user (`docs/v2/decisions_v2.md`, 2026-12-26).
- **No number is typed by hand.** `hmrec.report_v2` makes the report from two files that are written by hand:
  - `configs/v2/final_report.yaml` declares every number once: the file, the row and the column it is, or the formula over other numbers it comes from, and its kind. (From v2-s7-m3 on, a number may also be read on a curve, on a straight line between two rows of a table: §5.27.) It declares the figures, too, and the series: a series is a set of rows that a figure draws whole, such as the tasks of a weekly run.
  - `docs/v2/final_report_v2.source.md` is the text. A number stands in it as `{{its_key}}`.
  - The script writes `docs/v2/final_report_v2.md`, the report; `docs/v2/final_report_v2.numbers.csv`, every number at full precision with its source and the places that show it; and the figures.
- **What counts as typed by hand**: every digit that is no part of a name (a file, a week, `MAP@12`), and every number written as a word from "four" on. "One" to "three" are left alone, because they are grammar as often as numbers. The same check reads the figures' words and the drawing code.
- **One kind of number has one form** (`hmrec.report_v2.formats`): MAP@12 six decimals, a relative change percent with two decimals and its sign, a cost two decimals, and so on. The report's section 11 lists them. Nothing is rounded before it is written, and a tie goes up, as a reader rounds a table by hand. So a last digit can differ from this repository's older tables of rounded values.
- **The figures are files**, drawn with matplotlib by code from the same numbers, the diagrams too, so the same file is shown on GitHub and later in the Word version.
  - **A figure has four texts**, all in the config: its title, which is its finding; its note, which holds what a reader needs in order to read it; its caption; and its description for a reader who cannot see it. The title and the note are drawn into the picture, because a picture is also shown without its caption.
  - v1, the LightGBM ranker, DCNv2 and the blend each keep one colour in every figure, and the pre-ranker has one of its own. Tests hold that each can be told from what stands beside it without seeing red or green and in grey print; in bars DCNv2 is hatched as well.
  - A small difference is shown as a relative change on an axis that starts at zero, with the values beside it.
  - What a figure was drawn from is written down (`docs/v2/figures/figure_inputs.csv`), with the hash of the file and of the code that drew it (`figures.csv`).
- **The test** is `tests/unit/test_report_v2_files.py`. It computes every number again and fails when a table and the report disagree, when a number is typed into the text, a title or the drawing code, when a number or a source is used nowhere, and when a figure is older than its numbers, its words or its code.
- **The files lie in `docs/v2/`, not in `results/`.** They are a view that is written again whenever the text changes, and `results/` holds records that are written once.
- **Commands**: `make report` draws the figures and writes the text; `make report-check` draws every figure again and compares the files. Both run in `.venv-tools`; the tests run in `.venv`, without matplotlib.
- **A figure is not the same file on every machine.** Its content and its layout are, but the pixels at the edges of letters and lines are not: on Linux (x86-64), with the same matplotlib, the advisor's drawings differed from the committed ones in 5 to 7% of the pixels (2026-12-27). So `make report-check` holds on the machine that drew the committed files. The tests and ci compare records, not pixels: the numbers and words that a figure was drawn from, the hash of the committed file and that of the code.
- **The package**: matplotlib, in the dependency group `figures`, which only `.venv-tools` installs. No image and no ci job changes with it.
- **Not touched**: every record of an earlier milestone, the locks, the frozen configs, `infra/`, the cloud.
- **Not started here**: the other documents to be read on their own, and the Word version (§5.27).

### 5.27 Stage 7, v2-s7-m3: the design document, the code map, the README and the Word version

The user's task and decisions of 2026-12-27 (`docs/v2/decisions_v2.md`). It reads committed files only: no cloud job, no image, no label. **Done on 2026-12-28**; what came out is `docs/v2/milestone_results_v2.md` §11.4.

- **What the user decided**: pandoc, and no other tool; the Word version is of the final report only, is committed, and names no person; the code map is `docs/code_map.md`; one milestone in two phases, with the advisor's review between them.
- **What it may not change**: any file under `src/`, `scripts/`, `infra/` and `orchestration/`, docstrings too, except the package of the texts, its script and what the milestone adds. The kept images were built from this code.
- **Three corrections of the final report belong to it.** Two came first, both the advisor's (`docs/v2/decisions_v2.md`, "v2-s7-m3 starts"). The third came out of the reading below: section 4 and figure 4 had compared unions of unequal length, and at an equal length no channel with places lowers the union. The record has a dated note on it (`docs/v2/milestone_results_v2.md`, below Table 17 of §4.4). No verdict of the lock changes.
- **One registry of numbers, several texts.** The mechanism of §5.26 now makes every text that shows numbers. `configs/v2/final_report.yaml` names the texts (`texts`: the source text, and the file that is written from it). A number is declared once, whichever text shows it, and so is a figure. The registry keeps its name and its place: only its header says that it serves more than the report.
  - A text numbers its figures itself, in the order in which it shows them. The table of numbers says for each number which texts show it, and where (`report: section 1, figure 1`).
  - A source text may lie in another folder than its file. Its links are written as seen from the source text, and the script writes them again as seen from the file (`hmrec.report_v2.links`).
  - `{{describes: path, path}}` stands at the end of a section and becomes a small table with links to the code, the configs and the locks that the section describes. A test fails when one of them does not exist.
  - A number may be read on a curve (`along`, `place`): on a straight line between two rows of a table, and never beyond its ends. So two lists can be compared at the same length.
  - The checks of §5.26 hold for every text: no number typed by hand, no number or source that no text uses, no figure older than what it was drawn from.
- **The design document**, `docs/v2/proposal_v2.md`, is the second text of the registry. Its reader changes a part of the system or builds it again.
  - **It describes the system as it was built and locked**, in the present tense, in fourteen sections. Results stay in the final report; where a choice needs its reason, one number and a link stand there. What is designed and not built has a section of its own, and says so.
  - **Every section ends with the files that it describes.** Its settings come from the locks and configs themselves, as numbers of the registry.
  - **It is a reference** (the advisor's change A after phase 1): tables and lists stay, and a sentence stands where a reader needs a reason, or the link between two parts. It has at most 900 lines.
  - It shows three figures of the report again: the served system, the weeks, one weekly run. Two are its own: DCNv2 as it was built, and one week's six models with the release that binds them. A test counts the parameters of DCNv2's parts on the model itself.
  - What a person chose after the results stands in the same words as in the report, and a test holds it.
  - This file stays the design milestone by milestone, and `docs/v2/mlops_v2.md` the detailed design of stage 6.
- **The code map**, `docs/code_map.md`, says which file of the code does what. `make code-map` writes it from `configs/code_map.yaml` and from the files themselves (`hmrec.code_map`, `scripts/code_map.py`).
  - **It begins with the three locks that say what is served, and with seventeen files to read first**, in the order of the served system. Then the layers. Then the files, in nineteen parts of the system, each with a paragraph.
  - **A file's line is the first line of its own docstring or comment.** For 22 files the config gives another line, with the reason: the file's own is for insiders, or not true any more, or a JSON file has none.
  - A sign marks every file that the weekly run or its service imports, directly or through other files. The script finds them by following the imports.
  - **Every config stands in the part whose code reads it**, with the first sentence of its own comment. **No test file is listed one by one**: the map gives the rule by which a test is named after its module, and the tests that guard the whole.
  - The tests: every tracked code file and every config stands in it once, and the committed map is what the script writes. So a new file, or a changed first line, fails until the map is written again.
- **The root `README.md`** is the third text of the registry. Its source text is `docs/root_readme.source.md`: below `docs/`, because a container image holds that folder and only the named files of the root.
  - v2 leads. The page has the table of the report's summary (a test holds that both texts show the same rows), figure 1 of the report and its picture of one weekly run, the findings, the limits, what can be run today, how the project was built, a short section on v1, and where to read on.
  - A test holds that every make target and every script that `README.md`, `AGENTS.md`, `docs/README.md` and `docs/running.md` name exists.
  - **How the project was built** follows the user's own account (the advisor's change F; `docs/v2/decisions_v2.md`, 2026-12-28): the author, the advisor, which is an AI, Claude, in a chat of its own, and Claude Code.
- **`docs/running.md`** is new, and written by hand. It says what can be run, what each part needs and where it stops, and it takes over v1's instructions that still hold. Its name does not say v1, because half of them hold for both versions: the installation, the tests, the container image, the data.
  - **What works without the data was tried in a fresh clone** on the laptop, without `artifacts/` and without the names of the cloud project (2026-12-28). The page says which commands were not run again.
  - Among them are the scripts that decide the searches of v2's pre-ranker and rankers again, from the committed result tables.
  - **v1 stops at its neural channel in a clone**: its lock names two model files by their hash, and they are not in this repository. The page says so, and what follows from it.

  What moves where (the old page stays readable at tag `v0.3` and, up to v2-s7-m2, in the history of `main`):

  | The old page's section | Goes to | What changes |
  |---|---|---|
  | At a glance: what it is, the table of the three stages, the limits | `README.md`, the section on v1, in a few lines | the rest stands in v1's report (`docs/v1/final_report_v1.md`), with the diagram of the architecture |
  | Summary: the system, the phases, the results, the goals, Kaggle, DeepFM, M10 to M15 | nowhere: it repeats v1's report | nothing is lost: every number of it stands in v1's documents. (The bound 0.08% on the recall of the cloud replay stands there as the largest difference, 0.075%) |
  | How this project was built | `README.md` | brought up to date with v2 |
  | Documents | `README.md`, "Where to read on", and the index `docs/README.md` | the note on the languages stands in `AGENTS.md` §11 already |
  | Install: uv, `make setup`, libomp, the commands | `README.md` in short, `docs/running.md` in full | |
  | Install: the container image | `docs/running.md` | |
  | Install: the weekly pipeline of v1, in a container on the laptop | `docs/running.md` | |
  | Install: the pipeline on Cloud Run; the service, its rollback and its deployment in the cloud | nowhere: `infra/README.md` §5 and §6 have it | `docs/running.md` links there |
  | Install: the service and its rollback on the laptop | `docs/running.md` | |
  | Install: DVC, MLflow, the figures (`.venv-tools`) | `docs/running.md` | v2's texts and the code map join the commands |
  | Data, and the layout of the data | `docs/running.md`; `README.md` keeps one row of a table | it says plainly that the vectors of the articles' pictures and texts are not in the repository and cannot be made with it |
  | Milestones and scripts of v1 | `docs/running.md` | v2's scripts stand in the code map |
  | The copyright line | `README.md` | |
- **The Word version of the final report** is made by one command, `make report-word`, from the report's Markdown file, with pandoc 3.15. pandoc is on the laptop only (Homebrew): no image and no ci job has it.
  - **Three modules prepare and check the file, and the script calls pandoc**: `hmrec.report_v2.word` changes the text on its way, `word_look` the paper and the styles, and `word_record` keeps the record and reads what is in the file. The settings are `configs/v2/final_report_word.yaml`.
  - **What changes on the way.** A link to a file of this repository leads to that file on GitHub, on `main`. A picture and its caption become one figure, so they stay on one page, and the picture's description is its alternative text. A table's columns are as wide as their texts need, so no number breaks, and a day such as 3 Jun 2020 stays on one line (the advisor's change G). The first page says that the Markdown file is the original, and where it lies.
  - **The look.** pandoc's default look fails on A4: it names no paper, all columns of a table are equally wide, and tables have the size of the text. So the script changes pandoc's own reference document each time: A4, 10.5 points, 8.5 in tables, thin lines between a table's rows, page numbers. No Word file is kept as a pattern.
  - **Before the file is written, it is read again**: it must hold the letters of the report and nothing else, exactly the report's figures, no person in its properties, and no path of a computer. The properties hold the title, the language, the day and the name of the program, pandoc. (pandoc's pattern says that Word wrote the file, and counts the words of the pattern; both are taken out.)
  - **The record** is `docs/v2/final_report_v2.word.csv`: the sha256 of the report, of each figure, of the settings and the two modules that shape the file, and of the Word file, and pandoc's version. A test compares it with the files, as for the figures. Two builds give the same bytes on one machine with one version of pandoc, because the day in the file's properties stands in the settings.
  - **A Word file is an archive**, so a search in its bytes finds no name in it. The publication-rule test now opens the Word files that git tracks and searches their parts (`tests/unit/test_infra_rules.py`).
  - **It was committed once**, as the last step, when every text was final. `tests/unit/test_report_v2_word_file.py` fails when the report, a figure, the settings or the two modules changed after it, or when the file is not the one of its record. After a change of the report, `make report-word` makes it again.
- **The independent reading starts in phase 1.** In v2-s7-m2, four statements that two readers corrected had stood in an approved outline. So four agents read the outlines and the map before the advisor does: the design against the code, the configs, the locks and the records, the README and the map against the report and the code. They named 136 points, and each was checked at its source before a text changed. Phase 2 had readings of its own, of the finished texts: one agent for the README and `docs/running.md`, two for the design. They also found five things that no document had named: two limits of the weekly run (`docs/v2/mlops_v2.md` §9.4, §12.7, §16.2), when its retention command may run (§13.1 there), one small table that the clean-up had deleted although a further run reads it (§13.6 there; it is back, §5.28), and that the code takes four settings of the LightGBM ranker from that table and not from the lock (`docs/v2/proposal_v2.md` §2). No code changed for them.

### 5.28 Stage 7, v2-s7-m4: the table that the clean-up should have kept

The user's task of 2026-12-28 (`docs/v2/decisions_v2.md`), after the advisor had confirmed what v2-s7-m3's independent reading found. **Done on 2026-12-28**; what came out is `docs/v2/milestone_results_v2.md` §11.5.

- **What it does**: `states/s4m1-lgb/results/search_parts_S2-f1.csv` comes back by the project's own command, `infra/operate.sh v2-restore-listed`, within the seven days of the soft delete. The command brings back one object of the committed lists and refuses any other key.
- **What it may not do**: restore or delete anything else, run a job, build an image, read a label, or change code. The one restore is its only write to the cloud.
- **How it is shown**: the object's state before and after, and three comparisons: it is live; it equals its row in the delete list of v2-s7-m0; it equals the committed copy. The tables of v2-s7-m0 are not edited, because they say what was decided and done then.
- **The claim that a next run's starting material stays rests on a table now**: `results/v2_s7_m4/what_a_run_reads.csv` names what a tick reads outside its own state, by which task, and whether it is kept, was deleted by a decision, or came back. It writes down the comparison that v2-s7-m3 had made, and searches no further.
- **A named limit stays**: the LightGBM ranker takes four settings from the record of its search, and not from its lock (`docs/v2/proposal_v2.md` §2 and §14).

## 6. What is not decided yet

Decided on 2026-12-06 and moved to their rules in §5.7: the list of cheap features of the pre-ranker (a base group and G1–G4), the depth the pre-ranker reads (the depth rule), and the feature sources (R4 and R12 score the candidates; R11's statistic is an article value; no channel outside the union adds a pair). Decided on 2026-12-06 and moved to §5.8: the search of the pre-ranker (its rule, stages, grids and cap). Decided on 2026-12-07 and moved to §5.9: the pre-ranker itself (the lock: LightGBM, run A, depth 800, the cut of 300). Decided on 2026-12-07 and moved to §3 and §5.10 (the user's decisions of the start of stage 4): the ranker is chosen by the rule among LightGBM, DCNv2 and one blend, none being the main model in advance; the V weeks get their pre-ranking panels from the lock's configuration trained on the four weeks before each week, with R12's chain continued (v2-s4-m0), and the T weeks will get theirs the same way in the final stage; the depth of the pre-ranker stays 800; the ranker's features. Decided on 2026-12-08 and moved to §5.11: the search of the LightGBM ranker (its stages, grids, rules and cap), and, by its S2b, that the LightGBM ranker reads raw upstream scores. Decided on 2026-12-09 and moved to §4 and §5.12: DCNv2 trains and scores on the T4 (the user's decision 4), and phase A of m2; `configs/v2/runtime.yaml` lets 4 T4 jobs run at once (the quota of 4 granted on 2026-12-08). Decided on 2026-12-09 and moved to §5.10 and §5.12: DCNv2 is searched in phase B, with its grid, and m3 judges the blend on three seeds. Decided on 2026-12-09 and moved to §5.13 and the stage table (the user's decisions of m3's start): the DCNv2 arm of the blend is C; two DCNv2 runs are added (the ID and the attention at C's training); the final test reports the locked ranker and the LightGBM arm alone. Decided on 2026-12-09 by m3's registered rule and moved to §5.13: the blend serves (the lock `configs/v2/rank.lock.yaml`), with LightGBM alone as the alternative the final test also reports.

- Decided on 2026-12-09 and moved to §5.14 and the stage table (the user's decisions of stage 5's start): stage 5's four milestones, the predictions and the descriptions of the final test, the Kaggle choice, and the caps (stage 5 20 USD, m0 8 USD).
- Decided on 2026-12-14 (the user's decisions of m2's start) and moved to §5.15: two Kaggle late submissions, how their scores are read, the advisor's predictions, m2's cap (10 USD), and that m2's code is merged into `main`. Recorded for m3 and not acted on in m2: the reorganisation of the documents (`docs/decisions.md`, 2026-12-14).
- Done on 2026-12-13 UTC: m2's full-customer run and the two files (§5.15). Decided on 2026-12-15 (the user's decision): the agent submits them. Done on 2026-12-16 UTC: both were submitted, once each (`docs/decisions.md`, 2026-12-16).
- Decided on 2026-12-15 (the user's decision): the two partial copies of the files that reached the laptop were removed, as a one-time exception to AGENTS.md §3.4 (`docs/decisions.md`, 2026-12-15).
- Decided on 2026-12-15 (the user's decisions of m3's start; `docs/decisions.md`, 2026-12-16) and moved to §5.16 and the stage table: no third Kaggle submission; m3 is the depth-1,500 follow-up on V1–V4 and T1–T4, the user's word for one added evaluation on the T weeks' labels; m4 holds the Kaggle verdict, the costs against the bill and the close of stage 5; stage 6 is MLOps for v2, and stage 7 the documents, which takes over the reorganisation recorded on 2026-12-14.
- Decided on 2026-12-15 (the user's decision 2): **the weekly pipeline and the service of v1 move to v2**, in stage 6. Its design comes later.
- Done on 2026-12-16 UTC: m3's runs (§5.16). By its readings, depth 1,500 has no detectable effect on the LightGBM arm, on V1–V4 or on T1–T4; nothing is reselected, retuned or relocked.
- Decided on 2026-12-17 (the user's task and decisions of stage 6's start) and moved to §5.18 and the stage table: stage 6's milestones, its design `docs/mlops_v2.md`, the orchestrator and its trial, and the caps (stage 6 20 USD, m0 1.5 USD). Done on 2026-12-17: m0's trial (§5.18).
- Done on 2026-12-17: m4 (§5.17), with no cloud job. The verdict and the position, the computed costs against the bill (in AUD, the user's answer of 2026-12-17), and the bucket's states; nothing was deleted. **Stage 5 is closed.**
- Done on 2026-12-18: **the trial's two states** (`scratch/s6m0-trial-hand`, `scratch/s6m0-trial-schedule`) were deleted on the user's word, after their records were in `results/v2_s6_m0/trial_records/` (`docs/decisions.md`, 2026-12-18).
- Answered on 2026-12-18 by m1's probe and moved to §5.19: **a fourth C4 job waits for the region's quota** (it is queued while three run, then runs), so the loop's parallelism is 4 (`docs/mlops_v2.md` §4.3).
- Decided on 2026-12-19 to 2026-12-22 and moved to §5.20 and `docs/mlops_v2.md`: m2's cap (16 USD), the corrected rules of full-k and of the check of §7, the rule on float values computed along two paths (`docs/mlops_v2.md` §2, rule 9), the resume of the K tick. Recorded for m3: `c3-samples` at full size, the tasks' missing log lines, the monitoring of the score sources, R12's update under deterministic algorithms, what its noise does to MAP@12 on V4, the tables written row by row through the bucket's mount, and the drill service's grants.
- Decided on 2026-12-22 (the user's decisions of m3's start) and moved to §5.21, the stage table and `docs/mlops_v2.md`: stage 6 ends with two milestones, m3 and m4; the caps (m3 9, m4 4, stage 6 26 USD); the rule that decides whether R12's update runs under deterministic algorithms in later ticks (§12.5 there); the formula of the score sources' limits (§12.4 there); nothing is deleted before the end of the project.
- Done on 2026-12-22: m3 (§5.21). Decided by its rule and moved to `docs/mlops_v2.md` §12.5: R12's update runs under torch's deterministic algorithms in later ticks. Measured and moved to §4.4 there: the time limit of `c3-samples`.
- Decided on 2026-12-23 (the user's decisions of m4's start) and moved to §5.22 and `docs/mlops_v2.md` §15: m4's cap (6 USD), the drills with the advisor's changes, what stops m4, one reading of the bill, and that the two full-customer ticks are not run again with m3's code. Answered the same day at the review of its phase 1 and moved to the same places: how the two kinds of alert without a drill are provoked, the order of a drill's three names, when the bill is exported, and the proposed keep set without K's 18 shards.
- Done on 2026-12-23: m4's drills, the lists and the close of stage 6 but for the bill (§5.22; `docs/final_report.md` §10.5, §10.6).
- Decided on 2026-12-24 (the user's decision on m4's first finding): **a chain's new checkpoint is checked for the week it names itself, and for having trained anything**, in a small milestone v2-s6-m5 before stage 6 closes. The second finding stays as it is: a cancelled run gets no alert of its own. The bill is read once, after m5.
- Done on 2026-12-24: m5's two checks, its smoke and drill 10 (§5.23; `docs/final_report.md` §10.7). Stage 6 is closed but for the bill.
- Decided on 2026-12-24 (the user's decisions of m5's start) and moved to §5.23 and `docs/mlops_v2.md` §8.5: m5's cap (4 USD); a checkpoint that fails one of the two checks stops the tick; the one more read of T4's labels, by the K tick of m5's smoke; no full-customer tick with m5's code, and no new deployment of the live service.
- Done on 2026-12-25: the bill of stage 6's days (`docs/final_report.md` §9, Table 7). It answers the question that m0 left open: a pipeline task is billed from its start to its end. **Stage 6 is closed.** Still open for the user: what is deleted, decided once at the end of the project, and why no export has a row for the T4.
- Decided on 2026-12-25 (the user's decisions of stage 7's start) and moved to §5.24 and `docs/mlops_v2.md` §13.6: what is deleted and what stays, m1's states and the probe's scratch state among what goes; the clean-up comes before the documents. Decided on 2026-12-26: the T4 release keeps its six models, and the retention command deletes the closed week for real.
- Done on 2026-12-26: v2-s7-m0, the clean-up of the cloud (§5.24; `docs/final_report.md` §11.1). Every object, image and resource of the delete lists is gone, and nothing deletes after it.
- Done on 2026-12-26: v2-s7-m1, the documents at their final places (§5.25). Proposed there, for the user to decide: the package that draws the figures and the tool that makes the Word version.
- Decided on 2026-12-26 (the user's decisions of v2-s7-m2's start) and moved to §5.26: matplotlib in a dependency group of its own draws the figures; pandoc waits for the milestone of the Word version. Done on 2026-12-27: v2-s7-m2, the final report of v2 and its twelve figures.
- Done on 2026-12-28: v2-s7-m3 (§5.27), the design of v2 as it was built, the map of the code, the root `README.md`, the page on running the code and the Word version of the final report. Done on the same day: v2-s7-m4 (§5.28), the one table that the clean-up should have kept. No milestone of v2 is planned after it.
- Not answered yet: **the T4's charge**. It has no row in either billing export (2026-12-17, 2026-12-25).
- The machine type of a stage. `c4-highcpu-16` is the provisional choice (the user's, 2026-12-02, §7.4); it is reviewed when a stage's workload is known.

## 7. The cloud environment and the runtime

Decided by the user for v2-s1-m0 (D1–D8 of its task; `docs/decisions.md`, 2026-12-01). How to operate it, command by command, is `infra/README.md` §8.

### 7.1 The runner

- **A v2 job is a Vertex AI custom training job** (Google's documentation also calls it "serverless training"): one job is the pipeline image, from a DIGEST, on a named machine type, with a time limit.
- **The pipeline stays a container that only reads and writes files** and takes its roots from the environment (`HMREC_PIPELINE_INPUTS_ROOT`, `HMREC_PIPELINE_STATE_ROOT`, as in stage 3). No module under `src/` imports a cloud SDK.
- **Images** are built only by `.github/workflows/image.yml` (a tag `image-*` that the user pushes), from a committed tree, into the image repository of stage 3. A job names the image by its digest, never by a tag. **The order** (the user's rule of 2026-12-02): the branch is pushed first, its `ci` run passes, and only then is an image tag pushed.
- **Jobs go through `infra/operate.sh`** (`v2-submit` and the other `v2-*` commands), as the operator account; every `gcloud` call goes through its function `g`.

### 7.2 Storage

- **v2 has a bucket of its own** (its name is written only in `infra/.env`, as `EXPERIMENT_BUCKET`): private, in the region of the project, uniform bucket-level access, public access prevention enforced. `infra/setup.sh` creates it.
- **Layout:**

  | Folder | What it holds |
  |---|---|
  | `inputs/` | A COPY of the inputs prefix of the stage-3 bucket: `data/processed/`, `data/bootstrap/`, `artifacts/features/category_codes.json`. Added in v2-s1-m1: `v1_r6_chain/835ef201ee4d/D1.pt`–`D3.pt`, v1's R6 chain models of the D weeks, uploaded from this machine (`configs/v2/r6_chain_manifest.json`; `infra/operate.sh v2-upload-r6-chain`) |
  | `states/<name>/` | A v2 state root that is kept: the layout of the pipeline's state (`docs/v1/mlops.md` §7.2) and its tables under `results/`. A state root may also be a copy of another, made bucket to bucket into a new folder (`v2-copy-state`, from v2-s1-m1) and recorded by its listing |
  | `scratch/<name>/` | A throw-away state root; the only folder below which `infra/operate.sh` can delete |

- **The copy** is made once by the operator, bucket to bucket (`v2-copy-inputs`), and checked against `configs/data_manifest.json`: every object's size and md5 from the listing (`v2-check-inputs`), and every file's sha256 read through the mount in the smoke test (`scripts/m13_volume_check.py --hash-inputs`). The stage-3 state prefix and the `dvc/` prefix are not copied. **Measured** (made on 2026-12-01): 35 objects, 2,433,485,884 bytes, 0 differences in size, md5 and sha256 (`results/v2_s1_m0/inputs_copy.csv`, `smoke_test_log.txt`).
- **Who may do what**: the runtime account of v2 jobs may read, create and delete objects of the v2 bucket and write log entries; it has NO permission on the stage-3 bucket. After the copy, nothing of v2 reads or writes the stage-3 bucket.
- **Inside a job** Vertex AI mounts the buckets the job's account may read under `/gcs/<bucket>/` (Cloud Storage FUSE). The roots of a job are `/gcs/<v2 bucket>/inputs` and `/gcs/<v2 bucket>/<states or scratch>/<name>`. The state goes through `hmrec.weekly.storage.MountedStateStore`, as on Cloud Run: a mounted bucket cannot rename a folder.

### 7.3 Threads and the v2 runtime

- **A v2 job uses the CPUs its container may use.** The 6 threads of v1 were a limit of the laptop, not a rule of v2.
- **The setting is given in the environment and read in one place**, `hmrec.v2_runtime.read_v2_runtime`:

  | Variable | Value |
  |---|---|
  | `HMREC_V2_THREADS` | a positive number, or `all`: the default count, the floor of the container's CPU quota (cgroup v2 `cpu.max`, or the cgroup v1 files where that file does not exist), and without a quota the CPUs in the process's affinity mask. A number overrides the default. Its presence makes a process a v2 process |
  | `HMREC_V2_MACHINE_TYPE` | the machine type of the job; the process cannot ask for it |
  | `HMREC_IMAGE_DIGEST` | the digest of the image; required in a v2 process |

  The numbers belong to `configs/v2/runtime.yaml`: the machine types a v2 job may run on, the memory line of each, the folders a v2 state root may lie in, and the threshold of the sanity check (§7.4).
- **Where the thread count goes**: Polars (`hmrec.threads.configure_polars_threads`, before polars is imported); torch, implicit (the R5 fit) and LightGBM through the tick's base config, which `hmrec.weekly.context` builds with the thread count and the memory line of the v2 runtime (`hmrec.v2_runtime.with_v2_runtime`). Chunk sizes, seeds and every other value of `configs/base.yaml` stay as they are.
- **Without the setting nothing changes**: 6 threads and the 12 GB line of `configs/base.yaml` (which stays unchanged: it is one of the configs the label gate of M8 protects), both entries of v1 to the locked Ranker as they are. No existing test changed.
- **The Ranker configuration in a v2 run** comes from a new entry, `hmrec.ranker.v2_entry.load_locked_ranker_for_v2`. It takes the hyperparameters of the v1 lock (`configs/locks/ranker.lock.yaml`), checks the configuration id and the sha256 of the referenced lock files with the strict entry's own functions, requires the LightGBM version of the lock, and takes the thread count from the v2 runtime. It refuses any process that is not a v2 process and any output location that is not below the v2 state root of the tick. `load_locked_ranker`, `load_locked_ranker_for_platform`, the lock files and the platform records are not modified; v2 does not use `configs/platforms/`.
- **A tick of the weekly pipeline** runs the v1 configuration under the v2 runtime in a v2 state root: `scripts/weekly.py` with the environment of §7.1 and §7.3. A v2 tick refuses every state root that does not lie directly in `states/` or `scratch/` of a bucket outside the repository, and refuses a calibration tick of stage 3.
- **The Linux settings of stage 3 stay**: one BLAS thread of scipy during an R5 fit (`hmrec.blas_threads`) and the deterministic R6 fine-tune (`hmrec.recall.twotower.fine_tune_runtime`). The BLAS of numpy and scipy outside the R5 fit is given no count, as on Cloud Run in stage 3, where `OMP_NUM_THREADS` was not set either; it uses the CPUs it finds.
- **The memory line of one process** is also a runtime setting: the machine type's `memory_limit_gb` in `configs/v2/runtime.yaml` replaces the 12 GB of `configs/base.yaml`. It acts exactly where that line acts today: a step of the weekly pipeline above it stops (`hmrec.weekly.context.finish_step`); elsewhere it is a warning line. The true peak of every step is recorded in its `step.json` and in the steps table of the state.

  | Machine type | vCPUs | Memory | Memory line of one process |
  |---|---|---|---|
  | `c4-highcpu-16` | 16 | 32 GB | 25 GB (**planned**: about 80% of the memory, rounded down) |
  | `c4-highcpu-24` | 24 | 48 GB | 38 GB (**planned**) |

  **Measured** on `c4-highcpu-16` (`results/v2_s1_m0/smoke_test_log.txt`, `docs/decisions.md`, 2026-12-02): the process sees 31.34 GiB, and the container's memory limit is 27.98 GiB, above the line of 25 GB. The highest true peak of a step process in the four benchmark ticks was 6.11 GB (`results/v2_s1_m0/bench-c4h16-t16/v2_runtime.csv`). The container has **a CPU quota of 13** on the 16 vCPUs of the machine. The process sees 16 logical CPUs, and all 16 are in its affinity mask, which is what `all` read in phase 2. A setting of 16 threads therefore ran 16 threads on 13 CPUs. Since the user's decision of 2026-12-02, `all` gives the floor of the quota, 13 there (§7.4). `c4-highcpu-24` was not measured (refused for quota, §7.4).

  The rest is left to the operating system, the Cloud Storage FUSE mount, the page cache and the driver process, which runs next to each step process. For scale: the highest true peak of one process in the replay of stage 3 was 7.53 GB, with 6 threads (`docs/v1/mlops.md` §8.4).

### 7.4 Runtime records and comparisons

- **Every v2 run records its machine type, logical CPUs, CPU quota, thread count, the source of its thread count and image digest**, with the memory the process sees and its memory line:
  - in the `step.json` of every step (key `runtime`);
  - in one row per tick of `{state}/results/v2_runtime.csv`, next to the steps table of the same state (joined by `run_id`);
  - in the record of a Ranker model (`v2_runtime`).
  These are v2 tables: they lie in the v2 state, never in a v1 table. The source of the thread count (`thread_source`) is `HMREC_V2_THREADS` for a number, `cgroup v2 cpu.max` or `cgroup v1 cpu.cfs_quota_us` for the default from a quota, and `affinity mask` without one. The quota (`cpu_quota`) is in CPUs, or `none`. These two columns were added on 2026-12-02. The two states of phase 2 have the earlier header and take no further tick.
- **All runs of one comparison use the same machine type and thread count, and every record names them** (the user's decision of 2026-12-02, which replaced "chosen once for the whole of v2, then fixed"). The reason is in the measurements of phase 2 (below). On the acceptance quantities of V1, each of the two settings is within 0.015% of the stage-1 record, and the two differ from each other by at most 0.0036% (MAP@12; the recall values are equal). Both are far below the 1% minimum relative improvement of a selection (`configs/selection_rule.yaml`). The 0.0036% is derived from the two `comparison.csv`, as `docs/decisions.md` (2026-12-02) shows.
- **The machine type of v2 jobs is `c4-highcpu-16`, provisionally** (the user's decision of 2026-12-02). The workload of v2 (more candidates per query, new features, DCNv2) will differ from the v1 tick measured here, so the machine type is reviewed when a stage's workload is known. `c4-highcpu-24` is not measured.
- **The default thread count is the container's CPU quota** (the user's decision of 2026-12-02; §7.3): `all` gives the floor of the quota, 13 on `c4-highcpu-16`; a number in `HMREC_V2_THREADS` overrides it. The image of v2-s1-m1 is the first to carry this, and its runs show the timings with the new default. The ticks of phase 2 ran with 16 and 8 threads given as numbers.
  - A quota above the affinity count gives the affinity count.
  - A quota below one CPU stops the process, which then needs a number.
- **Sanity check**: the v1 configuration under the v2 runtime is compared with the stage-1 record by the thresholds of `docs/v1/mlops.md` §8.3 (a relative difference of at most 1.0% on the recall of each channel, the union recall and MAP@12 of a week; the two structural checks), with the code M12 and M13 used: `scripts/m12_replay_compare.py --v2`, whose threshold is `sanity_check.max_relative_difference` of `configs/v2/runtime.yaml` (0.01). A quantity outside 1.0% is reported with what is known about its cause; nothing is changed to make it pass, and the user decides.
- **The measurements of v2-s1-m0** (**measured**, `docs/final_report.md` §3.1, `results/v2_s1_m0/`). The plan was one smoke test on `c4-highcpu-16`, then four settings, each running the first two ticks of the weekly pipeline (V1, then V2, which closes and scores V1) in a state root of its own: `c4-highcpu-16` with 16 and with 8 threads, and `c4-highcpu-24` with 24 and with 12 threads.
  - The smoke test passed.
  - The two settings of `c4-highcpu-16` ran. A tick took 788 s to 1,030 s, and V1 is inside the sanity check in both (largest difference 0.015%, MAP@12 with 16 threads).
  - `c4-highcpu-24` was refused at creation for the quota of C4 training CPUs in the region, so its two settings were not measured.
  - No T label was read.
  - The user accepted phase 2 on 2026-12-02; no further benchmark runs in v2-s1-m0.

### 7.5 Analysis

- **One BigQuery dataset** in the region of the project, private (`BQ_DATASET` of `infra/.env`; created by `infra/setup.sh`). Its tables are EXTERNAL tables over parquet files of the v2 bucket (`v2-bq-external-table`); nothing is made public.
- Aggregates of a query may be recorded, with the bytes the query processed; rows of the competition data may not.
- **Colab Enterprise** is set up by the owner in the console. No notebook is added to the repository in v2-s1-m0, and no notebook output is ever committed.

### 7.6 Cost records

- **As in M13**: `configs/v2/cloud.yaml` holds the price per hour of each machine type of custom training, read from the Vertex AI pricing page, with the date it was read (2026-12-02).
  - The page's training table lists no C4 machine type. The prices written are its C4 prices of the prediction table in us-central1: 0.7824784 USD per hour for `c4-highcpu-16` and 1.1737176 for `c4-highcpu-24`.
  - For the 39 machine types both tables list there, the two prices differ by at most 0.7%.
  - The boot disk is not in the price.
- **One row per job** is appended to `results/<milestone>/jobs.csv` by `scripts/v2_record_job.py`, from the job's own description: its id, labels, machine type, thread setting, image digest, state root (by its key below the bucket), times and state. The cost is **computed**, run time × price per hour, and the row says so; it is not the bill. The row names no project, bucket or project number.

### 7.7 Rules of every job

- An explicit time limit (at most 8 hours, `V2_MAX_TIMEOUT_MINUTES` of `infra/operate.sh`); no automatic retry (`disableRetries`) and no restart of the job when a worker restarts; standard machines, no Spot VM in v2-s1-m0.
- Labels that name the milestone, the state root, the machine type and the thread setting.
- Always the runtime account of v2 jobs. A job submitted without an account would run as the project's Vertex AI Custom Code Service Agent, which reaches every bucket of the project; `v2-submit` always names the account.
- **One job at a time per state root**, so that the ticks of one state run in order. Jobs on one state root may run side by side only when each writes only its own part's files and tables: a week, as the week jobs of stage 2 do (the user's rule of 2026-12-03), or an option of the search of R6 (v2-s2-m1, §5.4) or of R12 (v2-s2-m2, §5.5). `infra/operate.sh v2-submit --part <key>` (`--week` is the same option) puts a part label on the job, accepts only the commands that write one part, and refuses a part job beside a job that is not a part job or is a job of the same part. Jobs of different state roots may run side by side.
- A full-data job runs from a committed tree: the image is built from a commit, and the code refuses a dirty tree, as in stage 3.

### 7.8 The GPU profile (v2-s1-m2)

- **Two images, one lock.** torch is the one package of two extras of `pyproject.toml` that exclude each other: `cpu` (the CPU build `2.15.0+cpu` from the PyTorch CPU index on Linux; the PyPI build on macOS) and `gpu` (the CUDA 13.2 build `2.15.0+cu132` from the PyTorch `cu132` index, Linux x86-64 only). Both are in the one `uv.lock`; adding the `gpu` extra changed no version of any package already locked (checked package by package), and `uv export --extra cpu` equals the export before the change. The `gpu` build brings 19 packages, all Linux x86-64 wheels: the NVIDIA libraries (`nvidia-cublas`, `nvidia-cudnn-cu13`, `nvidia-cufft`, `nvidia-cusolver`, `nvidia-cusparse`, `nvidia-cusparselt-cu13`, `nvidia-nccl-cu13`, `nvidia-nvshmem-cu13`, the CUDA runtime, NVRTC, nvJitLink, CUPTI, cuFile, NVTX, CCCL), `cuda-bindings`, `cuda-pathfinder`, the meta package `cuda-toolkit`, and `triton`. Their wheels sum to 2.45 GB (the `size` fields of `uv.lock`; the cu132 torch wheel has none there). `make setup` and the pipeline image install `--extra cpu`; the Dockerfile takes `TORCH_EXTRA` (`cpu` by default), and the image workflow builds the GPU image with `TORCH_EXTRA=gpu` in a job of its own and pushes it as `<image>-gpu` (`.github/workflows/image.yml`). CI builds the CPU image only.
- **The device setting**: `HMREC_V2_DEVICE` (`cpu` or `cuda`), read only by `hmrec.v2_runtime`; absent means `cpu`, and nothing changes. A machine type with an accelerator needs `cuda`, `cuda` needs one, and `cuda` needs a CUDA build of torch. Every v2 record of the batch path and of the benchmarks adds the columns `device`, `accelerator`, `accelerator_count`, `torch_build` and `cuda_version` (read from torch's files, without importing torch). The records of the weekly pipeline keep their columns, and it never runs on the GPU profile.
- **The machine profile**: `n1-standard-8` (8 vCPUs, 30 GB) with one `NVIDIA_TESLA_T4` (16 GB), memory line 24 GB (**planned**: about 80% of 30 GB, rounded down). `infra/operate.sh v2-submit` gives a job on it the accelerator, the GPU image `<image>-gpu@<digest>`, `HMREC_V2_DEVICE=cuda` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` (the deterministic algorithms of the R6 fine-tune need it on CUDA), and refuses `scripts/weekly.py` on it.
- **Quotas** (the user's decision 2): 48 C4 CPUs and 2 T4 GPUs for custom training in the region. Jobs of different state roots may run side by side: at most 3 jobs of `c4-highcpu-16` and 2 GPU jobs (`max_parallel_jobs` of `configs/v2/runtime.yaml`, checked by `v2-submit`). On one state root, one job at a time, except part jobs that each write only their own part's files and tables (§7.7).
- **Prices** (`configs/v2/cloud.yaml`, read on 2026-12-02 from the training section of the pricing page, us-central1, on demand): `n1-standard-8` 0.4369977 USD per hour, `NVIDIA_TESLA_T4` 0.4025 USD per hour; the GPU profile 0.8394977 USD per hour. The C4 price stays the prediction table's 0.7824784 (the training table lists no C4), so a comparison of the two profiles puts a training price next to a prediction price.
- **implicit on the GPU** (found in phase 1 of v2-s1-m2): the Linux x86-64 wheel of implicit 0.7.3 carries a CUDA extension built for CUDA 13, but `implicit.gpu` imports `rmm` before it, and without the package `rmm-cu13` (the extra `gpu` of implicit) `HAS_CUDA` stays False and the GPU model refuses to start ("RMM isn't installed, can't train on GPU."). The user approved `rmm-cu13` for the `gpu` extra only (2026-12-03), on two conditions that both held: it resolves for Python 3.12 and the CUDA 13 build, and it changed no locked version (the `cpu` export is unchanged line for line). It brought `rmm-cu13` 26.10.0, `librmm-cu13` 26.10.0 and `rapids-logger` 0.3.0 (its other requirements, `cuda-bindings` and `numpy`, were already locked). So the GPU job was to fit R5 with implicit's GPU model; the smoke test reports whether the module runs. **It did not**: with rmm 26.10 the extension misses a symbol of rmm (`_ZTIN3rmm9bad_allocE`); with `rmm-cu13` pinned to `26.2.*` (option A, the user's decision of 2026-12-03, bringing `cuda-python` and `cuda-core`) it loads, but a fit fails with `cudaErrorNoKernelImageForDevice`: the extension has no kernel for the T4's compute capability 7.5. The R5 fit stays on the CPU (`r5_fit_on_gpu: false`), and nothing further is tried for it.
- **Not known before the smoke test**: the NVIDIA driver of Vertex AI's T4 hosts (CUDA 13.x needs a driver of the 580 branch or later) and whether the cu132 build has kernels for the T4's compute capability 7.5. The second smoke test answered both: driver 580.178.04, and the build has sm_75 kernels.
- **The GPU profile's CPUs**: the container on `n1-standard-8` with one T4 has a CPU quota of 5 of the 8 vCPUs, so a GPU job runs 5 threads (measured in v2-s1-m2). A GPU job should therefore hold no CPU-heavy step.
- **The first smoke test failed** (2026-12-02, `docs/decisions.md`, 2026-12-03, "the first GPU smoke test failed"): torch saw no CUDA device, `nvidia-smi` was not on the PATH, and implicit's CUDA extension could not load `libcurand.so.10`. Vertex AI started the failed container five times. What changed, with the user's decisions of 2026-12-03:
  - **The driver's settings, in two places.** The job spec of a GPU job (`v2-submit`) names the host's side: `LD_LIBRARY_PATH` with the driver's folders `/usr/local/nvidia/lib64` and `/usr/local/nvidia/lib` (`driver` of `configs/v2/gpu_compute.yaml`), `NVIDIA_VISIBLE_DEVICES=all` and `NVIDIA_DRIVER_CAPABILITIES=compute,utility`. The GPU image names its own side: it registers the folders of its wheels' CUDA libraries with the dynamic linker. The CPU image is unchanged.
  - **cuRAND**: `nvidia-curand` 10.4.5.25 in the `gpu` extra; it changed no locked version, and the `cpu` export is unchanged line for line.
  - **libquadmath0** (found by the library check in the second build of the GPU image): `torch/lib/libgfortran.so.5` of torch's CUDA build needs `libquadmath.so.0`, which the slim Debian image lacks. The GPU image installs `libquadmath0` at the pinned `libgomp1` version (`14.2.0-19`, the same GCC 14 build); the pipeline image does not get it.
  - **A build-time library check** of the GPU image (`hmrec.gpu_compute.image_check`, `gpu_image` of `configs/v2/gpu_compute.yaml`): every shared library that torch's CUDA build, implicit's GPU extension and rmm link must resolve with `ldd`, which follows their dependencies into the NVIDIA wheels, except the driver's own; otherwise the build fails. It needs no GPU.
  - **A run-once guard** (`hmrec.job_once`): every v2 job has a key (`HMREC_V2_JOB_KEY`, from `v2-submit`); a v2 batch entry point records its start and end in `{state}/jobs/`, and a container started again in the same job exits at once without running or writing anything.

## 8. Stated limits

- **R1–R5 keep v1's hyperparameters** (the user's decision 3 of 2026-12-03, for compute): they were selected at v1's quotas (R1 100, R2 30, R3 50, R4 and R5 100), not at the deeper cutoffs v2 uses. Only their quotas are chosen again.
- **R6 was searched one change at a time from v1's settings** (v2-s2-m1, §5.4), not over a full grid. Only one change qualified, so no combination was trained and no pair of changes was measured.
- **R12's weekly update lowers what it adds to the base** (**measured**, §5.5): without an update its added recall on D2–D4 is 15.50% higher than with the default update, and the kept chain is below the base alone. The rule kept an update because "no update" selected nothing; v2-s2-m3 decides R12's form in the union.
- **R12 is searched over its architecture and history length only** (v2-s2-m2, §5.5): the reference's other settings (widths, batch 1,024, learning rate 1e-3, temperature 0.05, the 182-day window, 5 epochs) are taken as they are, and its training is measured on the CPU for speed only, one epoch of the default (the user's rule and answer of 2026-12-04). Six of its eight trainings were highest at epoch 5, the last trained, so a longer training might be higher; the epochs are not extended after the results.
- **v2's R6 was chosen on the weeks its numbers are reported on**: the base is the highest of 42 (training, epoch) pairs on D1–D4, and the update the highest of four on D2–D4. Its values of §5.4 are therefore optimistic; its value on other weeks is first seen on the F and V weeks (v2-s2-m3 and later) and at the final test. The margin of part B was measured at epoch 4 only, and the base was chosen at epoch 2.
- **v2's R6 is lower than v1's on the customers without history** (0.1038 against 0.1053, **measured**, `results/v2_s2_m1/r6_chain_values.csv`); the slices are reported and are not part of the rule.
- **v2-s2-m0's selections were checked against v2's R6 for the selected configuration and the default of each channel only** (the user's answer of 2026-12-03): the other configurations were not measured with the new base, and R6's pool was not chosen again.
- **The windows of R8 and R10** (the user's decision 4 of 2026-12-03): the selected windows of R8 (365 days) and R10 (180 days) are the longest of their grids, so a longer window might be better. By the rule, the grids are not extended after the results (§5.3).
- **The content vectors of R7 and R9** (CLIP ViT-B/32, 512 dimensions; all-MiniLM-L6-v2, 384 dimensions) were made outside this project from pretrained models and cannot be regenerated from this repository (the user's decision 6 of 2026-12-03; `docs/v1/proposal.md` §2.1 lists them as precomputed and read-only).
- **The two-tower chain is validated only over the 16 weeks of this project** (D1–T4). What the v1 records show of it:
  - the Recall@100 of R6 rose from 14.52% (F1) to 16.01% (V4) and 20.46% (T4) (`docs/v1/final_report.md` §6.2, from `results/m6_candidates.csv` and `results/t_phase_recall.csv`);
  - the training loss of the 11 weekly fine-tunes F1–T3 stayed between 5.503 and 5.575 (`results/m6_twotower_chain.csv`, `docs/v1/final_report.md` §6.2);
  - the mean of the feature `tt_dot` fell week by week from 0.441 to 0.379 from F to T, 14% in all (`docs/v1/decisions.md`, 2026-11-18, "Second half of M6").

  This says nothing about a year of weekly updates. A long-running system would retrain the base model on a sliding window at intervals and continue the chain from the new base. In v2 the drift of the score scale is met by the rank columns, which do not drift, and S2b of v2-s4-m1 tests within-query z-scores for the ranker (§4, §5.11); it is not met by retraining.
- **Two R5 fits on Linux are not bit-identical** (found in v2-s1-m1; `docs/decisions.md`, 2026-12-02, "two R5 fits on Linux"): with several OpenMP threads, two fits of R5 (WALS, `implicit`) with the same settings and seed give different vectors, so their lists can differ before the last item. On macOS `implicit` fits on one thread and repeats bit for bit. What is known of the size: one Linux fit per D week, cut to v1's quota 100, gives an R5 Recall@100 within 4.3e-5 (relative) of v1's laptop record in every D week and 7.5e-6 pooled, and the union recall at v1's quotas is within 5.7e-5 (`results/v2_s1_m1/prefix_check.csv`). That compares a Linux fit with a macOS fit. On the real data (v2-s1-m2), two fits on `c4-highcpu-16` with 13 threads did not differ: the repeat fit's recall equals the first fit's at every cutoff of D1–D4, and the R5 lists of one job equal those of an earlier job for every query. A fit with another thread count (5, on `n1-standard-8`) gives other lists for 99.94% of the D3 queries, with the recall within 2.89e-4. v2 handles it by its existing rules: a week's candidates are generated once and then frozen, and a quota is a prefix of that one file (§4), so no result depends on a second fit.
- **A model trained on a GPU is not bit-reproducible** (the user's decision 4 of 2026-12-02): before any selection among such models, the seed-to-seed difference is measured, and the selection margin is at least that (§4).
- **v1's R6 reads two export-time customer fields** (the user's decision 4 of 2026-12-02): its user tower encodes `club_member_status` and `fashion_news_frequency` (`hmrec.recall.twotower.data.build_customer_profiles`), which are values at the time of the data export, not as of an anchor. The R6 models v2 trains use the age bucket only (decision 2 of 2026-12-03), except one ablation, and v2's R6 replaced v1's in v2-s2-m1 (§5.4). The limit therefore holds only for the v1 baseline (§5.1) and for v2-s2-m0's search, whose base union held v1's R6 (§5.3). In the ablation the two fields changed the statistic by 0.000232, less than the seed-to-seed spread of 0.001990 (**measured**, `results/v2_s2_m1/r6_base_values.csv`). The feature tables of the pre-ranker and the ranker exclude both fields and `fn` and `active` (§4).
- **The pre-ranker's depth is 800** (the user's decision 1 of 2026-12-07, §5.10). On F1–F4 its new-article Recall@300 is 0.29663 against 0.31478 at 1,500, 5.77% lower (derived), while its Recall@300 is 0.64% lower (**measured**, `results/v2_s3_m2/search_sums_m2-final-A.csv`). The ranker never sees the pairs the deeper depths would add. What depth 1,500 gives the LightGBM arm was measured in v2-s5-m3, after the T weeks were opened (**measured**, `docs/final_report.md` §7.4): +0.14% on V1–V4 and +0.28% on T1–T4, no detectable effect by its readings, and −0.66% and +0.09% on the new articles. The blend was not measured at 1,500.
- **The pre-ranker that writes the panels was chosen after its F1–F4 results were seen** (run A, `docs/decisions.md`, 2026-12-07). Each week's panel is out of sample: its model was trained on the four weeks before it. But the configuration was chosen on F1–F4, which are the training weeks of the ranker that predicts V1.
- **"v1's configuration" in stage 4 is v1's hyperparameters on F0** (the user's decision 5 of 2026-12-07). F0 is v1's 71 features without seven, with v2's channel columns, v2's R6 and a history of 50 purchases. The ranker's comparison with v1 on V1–V4 is therefore not a comparison with v1's system; v1's system is the v1 baseline (§5.1), whose record is quoted.
- **R8 and R10 enter only as scores of pairs that are already candidates** (F3, §5.10): they add no candidate, so their pairs outside the union are never ranked.
- **The locked pre-ranker reads raw upstream scores** (the user's answer 3 of 2026-12-08): the normalisation within the query that §4 named was not tested in stage 3, whose LightGBM runs all read raw values (§5.8). The scale of some of these scores drifts from week to week; for example the weekly mean of `tt_dot` over the panels is 0.464, 0.447 and 0.422 in F1, V1 and V4 (`results/v2_s4_m0/wide_stats_*.csv`). The lock does not change. Only the ranker tests the normalisation (S2b, §5.11).
- **The LightGBM ranker was selected on the weeks it is reported on** (v2-s4-m1, §5.11): S2-f1 was chosen among 18 runs on V1–V4, so its 0.033916 is optimistic. Seven runs lie 0.01–0.59% above it, below the 1% margin, which is six times the reference's seed spread (0.166%); such differences are neither selected nor shown to be noise. The seed spread covers LightGBM's seed on one draw of the negatives, and the selected configuration's own spread is measured in m3.
- **S2b did not test the z-score of `prerank_score`** (§5.11): it added z-scores of the incumbent's continuous scores (F0 and F1), and F2, which holds `prerank_score`, was not adopted.
- **The LightGBM arm is read at 600 trees at the lock, a choice made after m1's results** (the user's decision 1 of 2026-12-09, §5.10). v1's rule read S2-f1 at 400, and m1's curves show the rule reads early (`docs/final_report.md` §6.2, Table 62). The like-for-like comparison with v1 stays at the rule's reading. m3's two diagnostic runs are also added after m1's results, and select nothing.
- **DCNv2's data order is not searched** (§5.12): whole queries shuffled every epoch, the reference's choice after it compared that order with week-blocked batches on V weeks (design evidence only).
- **Phase B searches a compact grid** (the user's decision 1 of 2026-12-09, §5.12): the learning rate 0.002, the listwise weight, the capacity (cross rank, deep widths) and 8 epochs are not run, so DCNv2's other settings stay the reference's. The history length of the attention is 20, the plan's value, and is not searched; so are the ID's width of 16, its threshold of 20 rows and its dropout of 0.1, a conventional value with no source in this project. The attention has one form, one head and no position.
- **The blend is judged on three seeds and served with one** (the user's decision 2 of 2026-12-09, §5.10): m3 selects on the mean of three blends, and the final system serves seed 42's DCNv2, whose blend can lie above or below that mean.
- **The ranker's arms and its blend were chosen after results** (§5.13): the LightGBM arm is read at 600 trees (v1's rule read 400), the DCNv2 arm is C (the rule's selection was 1 epoch), and the blend was chosen among eight candidates' blends on V1–V4. Its gain on V1–V4 is therefore optimistic; the final test reports the LightGBM arm alone next to it.
- **The locked ranker's gain over v1 is +6.13% on V1–V4, +3.64% of it like-for-like** (**measured**, `docs/final_report.md` §6.5, Table 75): the reading at 600 trees (+0.86%) and the blend with C (+1.52%) are choices made after results.
- **The pre-ranker's score lowers the LightGBM ranker on top of F0+F1** (**measured**, one seed, `docs/final_report.md` §6.5, Table 76): −1.70% at 600 trees. It is not one of the lock's columns; why it lowers the ranker is not measured.
- **The blend costs 2.26 times LightGBM alone per week and needs a T4** (**measured**, computed from run times and list prices: 0.1466 against 0.0649 USD).
- **T1–T4 is used data** (§3, §5.14): v1 read its labels on several occasions, and some design choices of v2 come from v1's diagnostics of those weeks. v2 read no T label before stage 5. Only the Kaggle submissions are on data nobody has looked at. The one evaluation of T1–T4 (v2-s5-m1) is a result on used data.
- **The chains of the T weeks recorded counts and training losses of T1–T3's updates** (v2-s5-m0, §5.14): the approved design reused the chains' update code unchanged. The values stayed unread until m1's evaluation and were reported after it (`docs/final_report.md` §7.2); every other record of a T week was blind.
- **m0 reads the label sets of T1–T3 before the evaluation**, as training labels of later weeks (the user's section C, §5.14). They are read through a label entry that refuses T4, and blind: no count, recall or loss of a T week is recorded or logged.
- **The T weeks' candidates rest on R5 fits that cannot be repeated bit for bit** (§5.14): implicit's ALS on several threads is not bit-reproducible on Linux. The candidates are frozen once and never generated again.
- **The T weeks' chain updates are checked by one rehearsed update each** (§5.14): the update on V3 from the kept models, compared within a tolerance, since an update on the T4 is not bit-reproducible; R12's tolerance has no same-seed repeat in v2 behind it.
- **The T result is one evaluation of one seed** (**measured**, `docs/final_report.md` §7.2): the served DCNv2 is seed 42's, so the blend's +1.39% over LightGBM alone on T1–T4 has no seed spread on T. Its reading of the new-article slice (LightGBM alone +15.03% over v1 there; 53.4% of T's queries buy a new article, against 36.6% of V's) is an interpretation: v1 has no slice value on V1–V4.
- **No metric of the Kaggle week exists in the project** (**measured**, `docs/final_report.md` §7.3). K has no labels, so the two Kaggle scores are its only measure: one week, the customers who buy in it only, not compared with the pooled T1–T4 result. K's models learned from T1–T4, and the full-customer path was rehearsed at T4's anchor with m0's models, not with K's.
- **Three rules that prefer the cheaper option on a tie chose the worse one for almost no saving** (`docs/decisions.md`, "v2-s4-m3 starts"): the pre-ranker's depth, the trees of S2-f1 and the epochs of DCNv2. For the depth, v2-s5-m3 measured the LightGBM arm at 1,500: +0.14% (V) and +0.28% (T), under the seed spread, at 1.64 times the pre-ranking stage's cost on V (**measured**, `docs/final_report.md` §7.4).
- **DCNv2 was selected with a margin near its seed spread** (§5.12): the rule's 1% is about the spread of the selected configuration's three seeds (1.02%), and C missed it by 0.03 points. The ID and the attention were tried in one form each; their negative results hold for those forms.
- **DCNv2 is trained on a GPU and is not bit-reproducible** (§4): its seed spread is measured on three seeds, and the same-seed repeat on V1 shows how far two trainings with one seed differ. Phase A selects nothing. Phase B selects on the means of three seeds with the rule's 1% (the user's task, C), so a difference between two means can still come from the seeds alone; where it is small, the report says so.
