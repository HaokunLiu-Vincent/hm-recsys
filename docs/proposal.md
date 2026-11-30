# hm-recsys v2 — design

> **Status: a plan.** Written on 2026-12-01 at the start of v2 (milestone v2-s0-m0). Nothing in it has been built or run. It is brought up to date at the end of every milestone, and every change of design is also recorded in `docs/decisions.md`. A number in this document is a setting of the plan, never a result: no result of v2 exists yet.
> v1 is finished (tag `v0.3`) and archived under `docs/v1/`. Its design, `docs/v1/proposal.md` and `docs/v1/mlops.md`, still governs the code and the rules of v1, which v2 does not modify.

---

## 1. Purpose and scope

- **What v2 builds**: a cascade of recall, pre-ranking and ranking, with DCNv2 as the main ranker. The task is v1's: predict the 12 articles each customer buys in the following week, with MAP@12 as the main metric.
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
| Pre-ranking | F1–F4 | The candidates and labels of the four weeks before w, produced by the locked recall | Recall@300, with retention gates for new articles and for customers without history | The top 300 of every query |
| Ranking | V1–V4 | The top-300 panels of the four weeks before w (walk-forward, below) | MAP@12 | The Top-12 |
| Final test | T1–T4 | Everything locked; models still retrained or updated every week | — (run once) | The result, with the v1 configuration and the RRF baseline next to it |

- **Selection.** A stage is selected by the query-weighted pooled score of the rule in `configs/selection_rule.yaml` over its four weeks. The weekly mean and the per-week scores are reported next to it and are not used to select. The rule's condition "strictly better in at least 3 of the 4 weeks" stays.
- **Recall.** A week's candidates come from the history before its anchor. Window lengths are hyperparameters.
- **Walk-forward panels.** The ranker's training panels are the top-300 lists of earlier weeks. Each panel was truncated by a pre-ranker trained only on the four weeks before that panel, so no pre-ranker truncates a week whose labels it saw. A week's panel is written once and never truncated again. (`docs/decisions.md`, 2026-12-01, says why this replaces cross-fitting by customer halves.)
- **Final test.** T1–T4, run once, with everything locked; the models are still retrained or updated every week, as in the weeks before. T1–T4 is used data: v1 read its labels on five occasions in stages 1 and 2 (`docs/v1/final_report.md` §7.2 item 5) and again in the two replays of stage 3 (`docs/v1/final_report.md` §11.12 item 2), and some design choices of v2 come from diagnostics of those weeks. The report of v2 says so. One Kaggle late submission is the only number on data nobody has looked at.
- **Known and accepted overlaps.** The pre-ranker that predicts F1 is trained on weeks the recall was selected on (D1–D4), and the ranker that predicts V1 is trained on panels of weeks the pre-ranker was selected on (F1–F4).

## 4. The rules

- **Time.** Features use only data from before their own anchor. A week's candidates and features are built once, at its anchor, and are then frozen.
- **Training length is a hyperparameter**: the number of trees, the number of epochs, and the two-tower's update epochs and learning rate. There is no separate early-stopping week.
- **Positives.** A positive that recall did not return is never added to a training set of the pre-ranker or of the ranker. Evaluation keeps every query in the denominator.
- **Upstream scores** are normalised within a query, over the full candidate set before truncation.
- **No fixed-weight merge of the channels.** Each channel's rank and score are separate features.
- **Selections** use only a stage's own weeks, with the rule committed before a result is seen.
- **Comparisons** are made between runs on the same machine type with the same thread count.
- **Scores** are stored in float64.

## 5. Milestones

The details of a stage are written when the stage starts.

| Stage | Milestones |
|---|---|
| s0 | m0 v1 docs archive and v2 docs skeleton |
| s1 Foundation | m0 cloud environment setting; m1 v1 configuration on the v2 runtime (D, F and V weeks; the cost of each feature group); m2 recall diagnosis |
| s2 Recall | m0 candidate budget, quotas and windows; m1 R7 new articles and cold start; m2 R8 category popularity and R11 trending; m3 R10 transitions; m4 two-tower update strategy (incumbent: the weekly fine-tune chain of v1; challenger: a fixed sliding window trained from scratch every week); m5 union selection and channel lock |
| s3 Pre-ranking | m0 cheap features and walk-forward panels; m1 arms (RRF, the R6 dot product and a linear model as baselines; a small LightGBM as the main model) and selection; m2 lock |
| s4 Ranking | m0 wide table and panels; m1 LambdaMART (v1's configuration as the comparison, then re-tuned); m2 DCNv2 (epochs searched from 1 upward, the training length also recorded in steps); m3 ablations (item ID embedding, attention over the last 20 purchases, the pre-ranker's score as a feature, without the cross layers); m4 selection and lock. Baseline: the pre-ranker's order |
| s5 Final | m0 final test; m1 full-customer run and one Kaggle late submission; m2 report |

## 6. What is not decided yet

- The machine type and the thread count.
- The list of cheap features of the pre-ranker.
- The candidate budget.
- CPU or GPU for DCNv2.
- Whether the weekly pipeline and the service of v1 move to v2.
