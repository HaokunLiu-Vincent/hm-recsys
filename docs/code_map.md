# The code, file by file

This page says which file does what. It is for someone who wants to read the code, or to find the
place that has to change. How the system works is told in
[the design document](v2/proposal_v2.md), and what it achieved in
[the final report](v2/final_report_v2.md).

One code tree serves both versions of the system, v1 and v2.

**How to read a row.** The text of a row is the first line of the file itself, as it stands there. A
line in italics is not the file's own: [`configs/code_map.yaml`](../configs/code_map.yaml) gives it,
with the reason. A path below `src/hmrec/` is shown without that beginning. The sign ● marks a file
that the weekly run or its service imports, directly or through other files. So the file can be
loaded there, and it need not run every week.

This page is written by `make code-map` and never edited by hand. A test fails when a file is
missing here, or when its first line has changed.

**The short names in the rows**

| In the rows | What it means |
|---|---|
| R1–R12 | the recall channels. R6 is the two-tower model, R12 the sequence model |
| D, F, V and T weeks; K | the weeks for recall, for pre-ranking, for validation and for the final test; K is the week that Kaggle scores |
| on the T4 | on the GPU, an NVIDIA T4. The last test week has the same name |
| run A; S2-f1; C | the locked pre-ranker; the locked LightGBM ranker; the locked DCNv2 |
| panel | the articles that the pre-ranker keeps for each customer |
| chain | a model that is updated week after week |
| tick; shard | one weekly run; one group of customers in it |
| `c1-ingest`, `o8-publish` and the like | tasks of a weekly run. Those with a c close the week that ended, those with an o open the next one |
| fold; anchor | one predicted week; its first day. What may be used for the week lies before it |
| smoke | a short run that shows only that something works. The weekly run's smoke had the buyers of a week in place of all customers |
| COLD-MLP | a small neural network that was tried as the pre-ranker |
| M0–M15; v2-s2-m1 | a milestone of v1; a milestone of v2, by its stage and its number. Within a stage, `m1` means the milestone, and part C or phase B a piece of it |
| stage 3 | in a file of v1 its weekly pipeline in the cloud, in a file of v2 the pre-ranking |
| torch side; LightGBM side | which of the two libraries the process loads (see the layers) |
| `docs/proposal.md`, `docs/mlops_v2.md` | old paths of documents. A table in [the index](README.md) says what each means now. In v1's files, "proposal §5" is a section of v1's design |

**The parts**

| Part | Code files | Of them marked | Configs |
|---|---|---|---|
| [Dates, purchases and ids](#dates-purchases-and-ids) | 16 | 10 | 6 |
| [Evaluation, and the doors to the answers](#evaluation-and-the-doors-to-the-answers) | 20 | 9 | 1 |
| [Recall: the channels](#recall-the-channels) | 41 | 40 | 8 |
| [Recall: the locked union](#recall-the-locked-union) | 15 | 9 | 2 |
| [Recall: how it was chosen](#recall-how-it-was-chosen) | 90 | 16 | 10 |
| [The features of v1, which v2 calls too](#the-features-of-v1-which-v2-calls-too) | 13 | 8 | 2 |
| [Pre-ranking](#pre-ranking) | 47 | 32 | 5 |
| [Ranking](#ranking) | 89 | 61 | 9 |
| [The final test, the Kaggle week and the longer list](#the-final-test-the-kaggle-week-and-the-longer-list) | 62 | 14 | 4 |
| [The weekly run](#the-weekly-run) | 34 | 31 | 1 |
| [Releases and the service](#releases-and-the-service) | 15 | 13 |  |
| [Monitoring](#monitoring) | 32 | 10 | 4 |
| [What was shown of the weekly run](#what-was-shown-of-the-weekly-run) | 54 | 14 | 5 |
| [Machines, images and jobs](#machines-images-and-jobs) | 32 | 13 | 4 |
| [The cloud: set-up, costs and clean-up](#the-cloud-set-up-costs-and-clean-up) | 40 | 1 | 6 |
| [Shared tools](#shared-tools) | 7 | 7 | 1 |
| [The documents](#the-documents) | 37 |  | 3 |
| [v1: its experiments and its final evaluation](#v1-its-experiments-and-its-final-evaluation) | 98 |  | 10 |
| [v1: its weekly pipeline and its service](#v1-its-weekly-pipeline-and-its-service) | 50 |  | 4 |
| **Together** | **792** | **288** | **85** |

## Where to begin reading

These files hold the heart of the system that is served. The rule on dates and the measure come
first, then the stages in the order in which the data pass through them, then the weekly run and the
service. Each file says at its top what it does and why.

What exactly is served stands in three locks: of [recall](../configs/v2/recall.lock.yaml), of
[the pre-ranker](../configs/v2/prerank.lock.yaml) and of [the rankers](../configs/v2/rank.lock.yaml).

1. [`data/asof.py`](../src/hmrec/data/asof.py): The filter by date. Every value of the system stands on it.
2. [`eval/metrics.py`](../src/hmrec/eval/metrics.py): What is measured for one customer, and how the customers are averaged.
3. [`recall/twotower/model.py`](../src/hmrec/recall/twotower/model.py): The two-tower model. It names most of the candidates.
4. [`recall/twotower/chain.py`](../src/hmrec/recall/twotower/chain.py): How that model first predicts a week and then learns from it.
5. [`recall_v2/sequential/model.py`](../src/hmrec/recall_v2/sequential/model.py): The sequence model. It names no candidate. Its score is a feature of the pre-ranker and of both rankers.
6. [`frozen_candidates/week.py`](../src/hmrec/frozen_candidates/week.py): Every locked channel, run for one week.
7. [`preranking/table.py`](../src/hmrec/preranking/table.py): The pre-ranker's features, one row for each candidate.
8. [`final_test/prerank.py`](../src/hmrec/final_test/prerank.py): The pre-ranker, trained and applied. It keeps the best of each list.
9. [`ranking/wide.py`](../src/hmrec/ranking/wide.py): The features of both rankers, one row for each article that was kept.
10. [`final_test/lgb.py`](../src/hmrec/final_test/lgb.py): The LightGBM ranker, trained and applied.
11. [`ranking/dcn_model.py`](../src/hmrec/ranking/dcn_model.py): The second ranker, DCNv2, layer by layer.
12. [`ranking/dcn_train.py`](../src/hmrec/ranking/dcn_train.py): Its training loop and its learning rate. The loss is in `preranking/cold_mlp.py`.
13. [`final_test/predictions.py`](../src/hmrec/final_test/predictions.py): The blend of the two rankers, and the lists that are served.
14. [`orchestration/tick.py`](../orchestration/tick.py): The weekly run as a graph of tasks.
15. [`tick_v2/job_tasks.py`](../src/hmrec/tick_v2/job_tasks.py): What each of these tasks does. Most of them call the code of the stages above.
16. [`tick_v2/publish.py`](../src/hmrec/tick_v2/publish.py): The checks before a week is published, and the step that publishes or refuses it.
17. [`serving_v2/store.py`](../src/hmrec/serving_v2/store.py): How the service follows the published release.

## The layers

A file imports what stands below it in this list, and nothing above it.

- **Commands**: `scripts/`, `infra/` and `orchestration/`. A script reads its arguments, calls a
  function and writes the result. The rest is in the packages. `infra/operate.sh` does the daily
  work in the cloud, and `orchestration/` holds the graphs of the pipelines.
- **Stages and tasks**: most packages of `src/hmrec/`. A stage imports the code of the stages before
  it and never that of a later one. Two packages inside recall import each other: `union_search`
  and `frozen_candidates`.
- **Common ground**: `data/`, `eval/` and most of the single files of `src/hmrec/`, for dates,
  metrics, vectors, locks and records.
- **Settings**: `config.py` reads v1's configs. A package of v2 reads its own, most of them in a file
  named `settings.py`. `paths.py` holds the paths.

Three rules cut across the layers:

- **Two sides.** One process loads PyTorch or LightGBM, never both. Each brings its own threading
  library, and a process with both can hang or crash.
- **Doors.** A week's answers are read in a few places only, and each place refuses other weeks.
- **Small worlds.** The service imports a few files of the project and no heavy library. The
  orchestration is a project of its own with its own lock file.

Tests hold these rules. Most packages have one named `test_<package>_code_rules.py`, and a new
module has to be entered in its list.

## Dates, purchases and ids

Every stage starts from the same prepared tables of purchases, articles and customers. One file
filters the purchases by date, so that a week sees only what lies before it. The others hold the
calendar of the weeks, the list of customers who buy in a week, and the short histories that the
neural models read.

### What a week may see

| | File | What it says of itself |
|---|---|---|
| ● | [`data/__init__.py`](../src/hmrec/data/__init__.py) | Data layer: preprocessing, ID maps, folds, as-of history, catalog, queries. |
| ● | [`data/asof.py`](../src/hmrec/data/asof.py) | *The filter of the purchases by date, for the days before a week and for the week itself.* |
| ● | [`data/day_index.py`](../src/hmrec/data/day_index.py) | The ONE place that converts calendar dates to integer day indexes and back. |
| ● | [`data/folds.py`](../src/hmrec/data/folds.py) | Fold dataclass; read and validate configs/fold_manifest.yaml (proposal §3). |
| ● | [`data/queries.py`](../src/hmrec/data/queries.py) | Weekly query list and label sets G_q (proposal §2.3, §14.2). |
| ● | [`data/histories.py`](../src/hmrec/data/histories.py) | A customer's most recent purchases before a day: ONE definition for the whole project. |
| ● | [`data/catalog.py`](../src/hmrec/data/catalog.py) | Article catalog C and active pool A(a) (proposal §2.4). |

### The prepared tables

| | File | What it says of itself |
|---|---|---|
|  | [`data/preprocess.py`](../src/hmrec/data/preprocess.py) | Convert the raw Kaggle files to compact Parquet / NumPy files (proposal §1.3, §2.1). |
| ● | [`data/id_maps.py`](../src/hmrec/data/id_maps.py) | Map raw string IDs to dense int32 indexes and back (proposal §2.1). |
| ● | [`data/metadata.py`](../src/hmrec/data/metadata.py) | data/processed/metadata.json: which settings the processed data was built with. |
| ● | [`data_manifest.py`](../src/hmrec/data_manifest.py) | The data manifest: path, size and sha256 of every file DVC tracks (docs/v1/mlops.md §7.1). |
|  | [`scripts/m0_preprocess.py`](../scripts/m0_preprocess.py) | CLI for M0: convert the raw CSV files to Parquet and align the embeddings. |
|  | [`scripts/m0_build_queries.py`](../scripts/m0_build_queries.py) | CLI for M0: build the query list and label sets of each fold (proposal §2.3, §14.2). |
|  | [`scripts/m11_data_manifest.py`](../scripts/m11_data_manifest.py) | CLI: write or verify the data manifest, configs/data_manifest.json (docs/v1/mlops.md §7.1). |
|  | [`scripts/v2_departments.py`](../scripts/v2_departments.py) | CLI for v2-s2-m0: the departments table (article_idx -> department_no) and its manifest. |
|  | [`scripts/checks/check_queries.py`](../scripts/checks/check_queries.py) | Independent cross-check of artifacts/queries/ and artifacts/labels/ (see README.md). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/fold_manifest.yaml`](../configs/fold_manifest.yaml) | Fold calendar, proposal §3. |
|  | [`configs/preprocess.yaml`](../configs/preprocess.yaml) | M0 preprocessing settings (proposal §1.3, §2, §5 R1). |
|  | [`configs/catalog.yaml`](../configs/catalog.yaml) | Article catalog C and active pool A(a), proposal §2.4. |
|  | [`configs/queries.yaml`](../configs/queries.yaml) | Query IDs, proposal §2.3 / §14.2. |
|  | [`configs/data_manifest.json`](../configs/data_manifest.json) | *Path, size and hash of every data file that DVC tracks.* |
|  | [`configs/v2/article_departments_manifest.json`](../configs/v2/article_departments_manifest.json) | *Size and hash of the table of the articles' departments, an input that v2 added.* |

## Evaluation, and the doors to the answers

MAP@12 is computed in one place, for v1 and v2 alike. Each stage of v2 counts its own recall. The
purchases of a predicted week are its answers. As answers, v2 reads them through doors only. A door
opens for the weeks that its users may see and refuses every other week, and each read is written
down before it happens. v1's own doors stand beside them.

### The measures

| | File | What it says of itself |
|---|---|---|
| ● | [`eval/__init__.py`](../src/hmrec/eval/__init__.py) | Evaluation: metrics and result reports. One of two places allowed to read labels. |
| ● | [`eval/metrics.py`](../src/hmrec/eval/metrics.py) | Ranking metrics per query, and their averages (proposal §2.5, §4.1). |
| ● | [`eval/slices.py`](../src/hmrec/eval/slices.py) | As-of slices of queries and label articles, for the recall diagnosis of v2 (v2-s1-m1). |
| ● | [`eval/hit_value.py`](../src/hmrec/eval/hit_value.py) | The hit value of a week's recommendations (docs/v1/mlops.md §10, decision D12). |

### The doors of v2, in the order of the stages

| | File | What it says of itself |
|---|---|---|
| ● | [`eval/label_access.py`](../src/hmrec/eval/label_access.py) | *The record that is written before each read of a week's answers in v2.* |
|  | [`eval/d_week_labels.py`](../src/hmrec/eval/d_week_labels.py) | The label sets of a D week for the recall diagnosis of v2-s1-m1 (docs/proposal.md §3, §5). |
| ● | [`eval/df_week_labels.py`](../src/hmrec/eval/df_week_labels.py) | The label sets of a D or F week for stage 3 of v2 (v2-s3-m0; docs/proposal.md §3, §5.7). |
| ● | [`eval/fv_week_labels.py`](../src/hmrec/eval/fv_week_labels.py) | The label sets of an F or V week for stage 4 of v2 (v2-s4-m0; docs/proposal.md §3, §5.10). |
| ● | [`eval/t_train_labels.py`](../src/hmrec/eval/t_train_labels.py) | The label sets of T1, T2 and T3 as training labels of later weeks (v2-s5-m0; §5.14). |
|  | [`eval/t_final_labels.py`](../src/hmrec/eval/t_final_labels.py) | The label door of the one evaluation of T1-T4 of v2 (v2-s5-m1; docs/proposal.md §5.14). |
|  | [`eval/k_train_labels.py`](../src/hmrec/eval/k_train_labels.py) | The label sets of T4 as training labels of the Kaggle week (v2-s5-m2; docs/proposal.md §5.15). |
|  | [`eval/depth_t_labels.py`](../src/hmrec/eval/depth_t_labels.py) | The label sets of the T weeks for the depth-1,500 follow-up (v2-s5-m3; docs/proposal.md §5.16). |
| ● | [`eval/s6_close_labels.py`](../src/hmrec/eval/s6_close_labels.py) | Stage 6's door to T4's label sets: the close of T4 inside the pipeline (docs/mlops_v2.md §4.2). |

### The reports and the doors of v1

| | File | What it says of itself |
|---|---|---|
|  | [`eval/report.py`](../src/hmrec/eval/report.py) | Score candidates of one fold and summarise several folds (proposal §2.5, §4.1, §4.4). |
|  | [`eval/monitor.py`](../src/hmrec/eval/monitor.py) | Monitoring of the generated candidates of one fold (M6, proposal §6.6). Reports only. |
|  | [`eval/ranker_eval.py`](../src/hmrec/eval/ranker_eval.py) | Score ranked Top-K tables of the Ranker on a V fold (M7; proposal §2.5, §9.4). |
|  | [`eval/final_eval.py`](../src/hmrec/eval/final_eval.py) | *How v1's final evaluation reads the labels of a T fold (M8; proposal §10).* |
|  | [`eval/diagnostic_labels.py`](../src/hmrec/eval/diagnostic_labels.py) | The label door of the descriptive diagnostics after M8 (AGENTS.md §3.2). |
|  | [`eval/t_eval_labels.py`](../src/hmrec/eval/t_eval_labels.py) | The label door of the M9 evaluation on T1-T4 (proposal §16.12, AGENTS.md §3.2). |
|  | [`eval/pipeline_labels.py`](../src/hmrec/eval/pipeline_labels.py) | How the weekly pipeline gets the labels of a week it closes (docs/v1/mlops.md §6.1, §4). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/selection_rule.yaml`](../configs/selection_rule.yaml) | Selection rule for every HPO and ablation, proposal §4.1-4.2. |

## Recall: the channels

A channel looks at the purchases before a week and gives each customer a ranked list of articles.
The channels that count, the matrix factorisation and the two-tower model are v1's. v2 calls their
code unchanged, with a two-tower model that it trained again, and adds the other channels. No
channel reads an answer, and one function checks every list before it is written.

### What the channels share

| | File | What it says of itself |
|---|---|---|
| ● | [`recall/__init__.py`](../src/hmrec/recall/__init__.py) | Recall channels R1-R6. Channels never import each other or features/ranker. |
| ● | [`recall/base.py`](../src/hmrec/recall/base.py) | Shared recall interface, ranking and output schema check (proposal §5). |
| ● | [`recall/inputs.py`](../src/hmrec/recall/inputs.py) | Load what a recall channel reads for one fold (the same for D-phase trials and M6). |
| ● | [`recall/build.py`](../src/hmrec/recall/build.py) | Build R1-R5 channels from a raw config; one place for the chunk-size wiring. |
| ● | [`recall/locked.py`](../src/hmrec/recall/locked.py) | *v1's entry to its six recall channels after the lock (proposal §6.5, §11).* |
| ● | [`vectors.py`](../src/hmrec/vectors.py) | User and article vectors shared by R5 WALS and R6 Two-Tower (proposal §5, §8.3). |
| ● | [`recall/vector_scoring.py`](../src/hmrec/recall/vector_scoring.py) | Top-quota scoring from user / article vectors, shared by R5 WALS and R6 Two-Tower. |
| ● | [`fusion/__init__.py`](../src/hmrec/fusion/__init__.py) | Candidate fusion: union + dedup of the 6 channels, and RRF (proposal §7). |
| ● | [`fusion/union.py`](../src/hmrec/fusion/union.py) | Union + dedup of the six channel outputs (proposal §7.3). |
| ● | [`fusion/rrf.py`](../src/hmrec/fusion/rrf.py) | Reciprocal rank fusion (proposal §8.2, §9.5). |

### Channels that count, and matrix factorisation

| | File | What it says of itself |
|---|---|---|
| ● | [`recall/r1_popularity.py`](../src/hmrec/recall/r1_popularity.py) | R1 age-bucketed decayed popularity (proposal §5 R1), channel "pop". |
| ● | [`recall/r2_repurchase.py`](../src/hmrec/recall/r2_repurchase.py) | R2 repurchase (proposal §5 R2), channel "rep". |
| ● | [`recall/r3_sibling.py`](../src/hmrec/recall/r3_sibling.py) | R3 sibling: same product_code, other colour (proposal §5 R3, formula S2), channel "sib". |
| ● | [`recall/r4_itemcf.py`](../src/hmrec/recall/r4_itemcf.py) | R4 item-based collaborative filtering (proposal §5 R4), channel "icf". |
| ● | [`recall/r5_wals.py`](../src/hmrec/recall/r5_wals.py) | R5 WALS: time-decayed implicit ALS (proposal §5 R5), channel "wals". |

### The two-tower model

| | File | What it says of itself |
|---|---|---|
| ● | [`recall/twotower/__init__.py`](../src/hmrec/recall/twotower/__init__.py) | R6 Two-Tower recall: data, model, loss, training, inference, chain (proposal §5 R6, §6). |
| ● | [`recall/twotower/model.py`](../src/hmrec/recall/twotower/model.py) | ItemTower, UserTower and the TwoTowerModel around them (proposal §5 R6). |
| ● | [`recall/twotower/loss.py`](../src/hmrec/recall/twotower/loss.py) | Multi-positive, duplicate-aware in-batch softmax with LogQ correction (proposal §5 R6). |
| ● | [`recall/twotower/data.py`](../src/hmrec/recall/twotower/data.py) | Two-Tower training arrays and device tensors (proposal §5 R6, §6.1). |
| ● | [`recall/twotower/train.py`](../src/hmrec/recall/twotower/train.py) | Base training of the Two-Tower model (proposal §5 R6, §6.2). |
| ● | [`recall/twotower/chain.py`](../src/hmrec/recall/twotower/chain.py) | R6 weekly training chain (proposal §6.4): predict the week, THEN fine-tune on it. |
| ● | [`recall/twotower/fine_tune_runtime.py`](../src/hmrec/recall/twotower/fine_tune_runtime.py) | Runtime settings that can surround an R6 fine-tune (M10 part 3; decisions.md 2026-11-22). |
| ● | [`recall/twotower/infer.py`](../src/hmrec/recall/twotower/infer.py) | R6 Two-Tower as a recall channel (proposal §5 R6), channel "twotower". |
|  | [`recall/twotower/benchmark.py`](../src/hmrec/recall/twotower/benchmark.py) | Pre-training speed benchmark with a PLACEHOLDER Two-Tower model (proposal §1.4). |

### The channels that v2 added

| | File | What it says of itself |
|---|---|---|
| ● | [`recall_v2/__init__.py`](../src/hmrec/recall_v2/__init__.py) | The recall channels R7-R11 of v2 (v2-s2-m0; docs/proposal.md §4, §5.3). |
| ● | [`recall_v2/settings.py`](../src/hmrec/recall_v2/settings.py) | The settings of the channels R7-R11 (v2-s2-m0; docs/proposal.md §5.3). |
| ● | [`recall_v2/inputs.py`](../src/hmrec/recall_v2/inputs.py) | *What the channels that v2 added read for one week, the articles' departments among it.* |
| ● | [`recall_v2/histories.py`](../src/hmrec/recall_v2/histories.py) | A customer's last purchases before the anchor WITH their days (v2-s2-m0). |
| ● | [`recall_v2/content.py`](../src/hmrec/recall_v2/content.py) | The content history encoder and dense scoring shared by R7 and R9 (v2-s2-m0; torch side). |
| ● | [`recall_v2/r7_coldstart.py`](../src/hmrec/recall_v2/r7_coldstart.py) | R7 cold-start: new articles for every customer (v2-s2-m0; docs/proposal.md §5.3; torch side). |
| ● | [`recall_v2/r8_category_pop.py`](../src/hmrec/recall_v2/r8_category_pop.py) | R8 category popularity: taxonomy affinity x within-group popularity (v2-s2-m0). |
| ● | [`recall_v2/r9_content_active.py`](../src/hmrec/recall_v2/r9_content_active.py) | R9 active content: the content history over the whole active pool (v2-s2-m0; torch side). |
| ● | [`recall_v2/r10_transition.py`](../src/hmrec/recall_v2/r10_transition.py) | R10 transitions: directed next-purchase edges, or Swing (v2-s2-m0; docs/proposal.md §5.3). |
| ● | [`recall_v2/r11_trending.py`](../src/hmrec/recall_v2/r11_trending.py) | R11 trending: articles sold in the last 28 days, ranked by a short-window signal (v2-s2-m0). |

### The sequence model

| | File | What it says of itself |
|---|---|---|
| ● | [`recall_v2/sequential/__init__.py`](../src/hmrec/recall_v2/sequential/__init__.py) | R12, the sequential channel (v2-s2-m2; docs/proposal.md §5.5). |
| ● | [`recall_v2/sequential/settings.py`](../src/hmrec/recall_v2/sequential/settings.py) | The settings of R12, the sequential channel (v2-s2-m2; docs/proposal.md §5.5). |
| ● | [`recall_v2/sequential/model.py`](../src/hmrec/recall_v2/sequential/model.py) | The R12 model: unit item vectors and a chronological sequence encoder (v2-s2-m2). |
| ● | [`recall_v2/sequential/data.py`](../src/hmrec/recall_v2/sequential/data.py) | The training examples and the histories of R12 (v2-s2-m2; docs/proposal.md §5.5). |
| ● | [`recall_v2/sequential/train.py`](../src/hmrec/recall_v2/sequential/train.py) | Training R12, its tables and its checkpoints (v2-s2-m2; docs/proposal.md §5.5). |
| ● | [`recall_v2/sequential/chain.py`](../src/hmrec/recall_v2/sequential/chain.py) | The base fit and one weekly update of R12 (v2-s2-m2; docs/proposal.md §5.5). |
| ● | [`recall_v2/sequential/infer.py`](../src/hmrec/recall_v2/sequential/infer.py) | R12's vectors of a week, and their files (v2-s2-m2; docs/proposal.md §5.5). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/locks/channels.lock.yaml`](../configs/locks/channels.lock.yaml) | LOCKED recall configuration of R1-R5 (M5, proposal §11). |
|  | [`configs/locks/twotower.lock.yaml`](../configs/locks/twotower.lock.yaml) | LOCKED configuration and models of R6 Two-Tower (M5, proposal §6.5). |
|  | [`configs/recall/r1_popularity.yaml`](../configs/recall/r1_popularity.yaml) | R1 age-bucketed decayed popularity, proposal §5 R1. |
|  | [`configs/recall/r2_repurchase.yaml`](../configs/recall/r2_repurchase.yaml) | R2 repurchase, proposal §5 R2. |
|  | [`configs/recall/r3_sibling.yaml`](../configs/recall/r3_sibling.yaml) | R3 sibling (same product_code, other colour), proposal §5 R3 (formula S2). |
|  | [`configs/recall/r4_itemcf.yaml`](../configs/recall/r4_itemcf.yaml) | R4 ItemCF, proposal §5 R4. |
|  | [`configs/recall/r5_wals.yaml`](../configs/recall/r5_wals.yaml) | R5 WALS (time-decayed implicit ALS), proposal §5 R5. |
|  | [`configs/recall/r6_twotower.yaml`](../configs/recall/r6_twotower.yaml) | R6 Two-Tower settings, proposal §5 R6 and §6. |

## Recall: the locked union

The lock says which channels name candidates, and how many places each one has. This code wrote it,
once. From the lock it continues the neural models week by week and makes every channel's list for a
week. The later stages and the weekly run call the same functions.

### The lock

| | File | What it says of itself |
|---|---|---|
| ● | [`frozen_candidates/__init__.py`](../src/hmrec/frozen_candidates/__init__.py) | The lock of v2's recall and the frozen candidates of F1-F4 and V1-V4 (v2-s2-m3). |
| ● | [`frozen_candidates/lock.py`](../src/hmrec/frozen_candidates/lock.py) | The lock of v2's recall (v2-s2-m3, part B; docs/proposal.md §5.6). |
|  | [`frozen_candidates/lock_inputs.py`](../src/hmrec/frozen_candidates/lock_inputs.py) | The lock's content from part A's tables and the user's choice (v2-s2-m3, part B). |
|  | [`scripts/v2_recall_lock.py`](../scripts/v2_recall_lock.py) | CLI for v2-s2-m3, part B: write the lock of v2's recall once (on the laptop). |

### The lists of a week

| | File | What it says of itself |
|---|---|---|
| ● | [`frozen_candidates/settings.py`](../src/hmrec/frozen_candidates/settings.py) | The settings of the frozen candidates (v2-s2-m3, part C; docs/proposal.md §5.6). |
| ● | [`frozen_candidates/context.py`](../src/hmrec/frozen_candidates/context.py) | What every job of part C holds (v2-s2-m3; docs/proposal.md §5.6). |
| ● | [`frozen_candidates/job.py`](../src/hmrec/frozen_candidates/job.py) | The start of every job and step process of part C (v2-s2-m3; docs/proposal.md §5.6). |
| ● | [`frozen_candidates/steps.py`](../src/hmrec/frozen_candidates/steps.py) | The names of part C's outputs, shared by its chain, week and check jobs (v2-s2-m3). |
| ● | [`frozen_candidates/models.py`](../src/hmrec/frozen_candidates/models.py) | The models of R6's and R12's chains in part C (v2-s2-m3; docs/proposal.md §5.6; torch side). |
| ● | [`frozen_candidates/chains.py`](../src/hmrec/frozen_candidates/chains.py) | R6's and R12's chains continued over D4-V3 (v2-s2-m3, part C; docs/proposal.md §5.6; torch). |
| ● | [`frozen_candidates/week.py`](../src/hmrec/frozen_candidates/week.py) | The frozen candidates of one week (v2-s2-m3, part C; docs/proposal.md §5.6; torch side). |
|  | [`frozen_candidates/check.py`](../src/hmrec/frozen_candidates/check.py) | The check of the frozen candidates (v2-s2-m3, part C; docs/proposal.md §5.6). |
|  | [`scripts/v2_frozen_chain.py`](../scripts/v2_frozen_chain.py) | CLI for v2-s2-m3: one chain of part C, R6 or R12, continued over D4-V3 (a GPU v2 job). |
|  | [`scripts/v2_frozen_week.py`](../scripts/v2_frozen_week.py) | CLI for v2-s2-m3: the frozen candidates of one week, part C (a CPU v2 job). |
|  | [`scripts/v2_frozen_check.py`](../scripts/v2_frozen_check.py) | CLI for v2-s2-m3: the check of the frozen candidates of part C (a CPU v2 job). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/v2/recall.lock.yaml`](../configs/v2/recall.lock.yaml) | The lock of v2's recall (v2-s2-m3, part B; docs/proposal.md §5.6). |
|  | [`configs/v2/frozen_candidates.yaml`](../configs/v2/frozen_candidates.yaml) | The frozen candidates of F1-F4 and V1-V4 (v2-s2-m3, part C; docs/proposal.md §5.6). |

## Recall: how it was chosen

These programs chose the recall, on the recall weeks and in the order of the groups. v1's channels
were measured with long lists first. The settings of the new channels came next, then the two-tower
model, then the sequence model. At the end the places of the union were shared out among all
channels, in two runs: the second, with equally long lists for every channel, decided. The weekly
run still uses a few of these files. They build the two-tower model, put the lists together, and
read settings and records.

### v1's channels with long lists

| | File | What it says of itself |
|---|---|---|
| ● | [`recall_diagnosis/__init__.py`](../src/hmrec/recall_diagnosis/__init__.py) | The v1 recall channels on D1-D4 at maximum cutoffs, and the recall diagnosis (v2-s1-m1). |
| ● | [`recall_diagnosis/context.py`](../src/hmrec/recall_diagnosis/context.py) | What a process of the recall diagnosis checks before it starts (v2-s1-m1). |
|  | [`recall_diagnosis/evaluate.py`](../src/hmrec/recall_diagnosis/evaluate.py) | Part C of v2-s1-m1: the recall diagnosis tables of D1-D4 from the files of part B. |
|  | [`recall_diagnosis/generate.py`](../src/hmrec/recall_diagnosis/generate.py) | Part B of v2-s1-m1: the six v1 channels on one D week at maximum cutoffs (torch side). |
|  | [`recall_diagnosis/measure.py`](../src/hmrec/recall_diagnosis/measure.py) | Chunked recall measurements of one D week from its frozen candidate files (v2-s1-m1). |
|  | [`recall_diagnosis/prefix_check.py`](../src/hmrec/recall_diagnosis/prefix_check.py) | The sanity check of part B: the prefixes at v1's quotas against v1's D-week record (v2-s1-m1). |
|  | [`recall_diagnosis/r6_models.py`](../src/hmrec/recall_diagnosis/r6_models.py) | The R6 models that predict D1-D4, and the manifest of those copied to the inputs (v2-s1-m1). |
| ● | [`recall_diagnosis/records.py`](../src/hmrec/recall_diagnosis/records.py) | The step records and files of the recall diagnosis that both parts read (v2-s1-m1). |
|  | [`recall_diagnosis/settings.py`](../src/hmrec/recall_diagnosis/settings.py) | The settings of the recall diagnosis of v2-s1-m1 (configs/v2/recall_diagnosis.yaml). |
|  | [`recall_diagnosis/tables.py`](../src/hmrec/recall_diagnosis/tables.py) | The five tables of part C of v2-s1-m1, from the counts of hmrec.recall_diagnosis.measure. |
|  | [`scripts/v2_r6_chain.py`](../scripts/v2_r6_chain.py) | CLI for v2-s1-m1: the R6 chain models of the D weeks and their manifest. |
|  | [`scripts/v2_recall_generate.py`](../scripts/v2_recall_generate.py) | CLI for v2-s1-m1 part B: the six v1 channels on D1-D4 at maximum cutoffs (a v2 job). |
|  | [`scripts/v2_recall_prefix_check.py`](../scripts/v2_recall_prefix_check.py) | CLI for v2-s1-m1: the prefixes at v1's quotas against v1's D-week record (on the laptop). |
|  | [`scripts/v2_recall_diagnosis.py`](../scripts/v2_recall_diagnosis.py) | CLI for v2-s1-m1 part C: the recall diagnosis tables of D1-D4 (a v2 job). |

### The settings of the new channels

| | File | What it says of itself |
|---|---|---|
| ● | [`recall_search/__init__.py`](../src/hmrec/recall_search/__init__.py) | The recall search of stage 2 (v2-s2-m0; docs/proposal.md §5.3). |
|  | [`recall_search/evaluate.py`](../src/hmrec/recall_search/evaluate.py) | The evaluation of the recall search on D1-D4 (v2-s2-m0; docs/proposal.md §5.3). |
|  | [`recall_search/generate.py`](../src/hmrec/recall_search/generate.py) | The generation steps of the recall search for one D week (v2-s2-m0; torch side). |
| ● | [`recall_search/measure.py`](../src/hmrec/recall_search/measure.py) | Per-label and per-query measurements of one D week for the recall search (v2-s2-m0). |
| ● | [`recall_search/records.py`](../src/hmrec/recall_search/records.py) | The records of the recall search: complete outputs, sha256-checked reads (v2-s2-m0). |
|  | [`recall_search/select.py`](../src/hmrec/recall_search/select.py) | The statistic of a configuration and the search rule (v2-s2-m0). |
| ● | [`recall_search/settings.py`](../src/hmrec/recall_search/settings.py) | The settings of the recall search and its configurations (v2-s2-m0; docs/proposal.md §5.3). |
|  | [`scripts/v2_search_generate.py`](../scripts/v2_search_generate.py) | CLI for v2-s2-m0: generate every file of the recall search for D weeks (a v2 job). |
|  | [`scripts/v2_search_evaluate.py`](../scripts/v2_search_evaluate.py) | CLI for v2-s2-m0: evaluate the recall search on D1-D4 (a v2 job). |
|  | [`scripts/v2_search_selected.py`](../scripts/v2_search_selected.py) | CLI for v2-s2-m0: write configs/v2/recall_selected.yaml from the search's selection table. |

### The search of the two-tower model

| | File | What it says of itself |
|---|---|---|
| ● | [`r6_search/__init__.py`](../src/hmrec/r6_search/__init__.py) | The search of R6 on the GPU profile (v2-s2-m1; docs/proposal.md §5.4). |
|  | [`r6_search/arrays.py`](../src/hmrec/r6_search/arrays.py) | The base training arrays of the search of R6, built once by a CPU job (v2-s2-m1). |
|  | [`r6_search/context.py`](../src/hmrec/r6_search/context.py) | What every job of the search of R6 holds (v2-s2-m1; docs/proposal.md §5.4). |
|  | [`r6_search/job.py`](../src/hmrec/r6_search/job.py) | The start of every job of the search of R6 (v2-s2-m1; torch side). |
|  | [`r6_search/measure.py`](../src/hmrec/r6_search/measure.py) | One D week's measurements of the search of R6 (v2-s2-m1; docs/proposal.md §5.4). |
| ● | [`r6_search/models.py`](../src/hmrec/r6_search/models.py) | The two-tower models of the search of R6: tables, building, loading, vectors (v2-s2-m1). |
|  | [`r6_search/part_d.py`](../src/hmrec/r6_search/part_d.py) | Part D when v2's R6 replaces v1's (v2-s2-m1; docs/proposal.md §5.4; torch side). |
| ● | [`r6_search/records.py`](../src/hmrec/r6_search/records.py) | The outputs, records and tables of the search of R6 (v2-s2-m1; docs/proposal.md §5.4). |
|  | [`r6_search/select.py`](../src/hmrec/r6_search/select.py) | The values and the rules of the search of R6 (v2-s2-m1; docs/proposal.md §5.4). |
| ● | [`r6_search/settings.py`](../src/hmrec/r6_search/settings.py) | The options and the rules of the search of R6 (v2-s2-m1; docs/proposal.md §5.4). |
|  | [`r6_search/stages.py`](../src/hmrec/r6_search/stages.py) | The stages of the selection of the search of R6 and their tables (v2-s2-m1). |
|  | [`r6_search/train.py`](../src/hmrec/r6_search/train.py) | Base training of one option of part B, and its vectors (v2-s2-m1; torch side). |
|  | [`r6_search/update.py`](../src/hmrec/r6_search/update.py) | One weekly-update chain of part C (v2-s2-m1; docs/proposal.md §5.4; torch side). |
|  | [`scripts/v2_r6_arrays.py`](../scripts/v2_r6_arrays.py) | CLI for v2-s2-m1: build the base training arrays of the search of R6 (a CPU v2 job). |
|  | [`scripts/v2_r6_arrays_manifest.py`](../scripts/v2_r6_arrays_manifest.py) | CLI for v2-s2-m1: write the manifest of v1's base training arrays (on the laptop). |
|  | [`scripts/v2_r6_train.py`](../scripts/v2_r6_train.py) | CLI for v2-s2-m1: train one option of part B and write its vectors (a GPU v2 job). |
|  | [`scripts/v2_r6_measure.py`](../scripts/v2_r6_measure.py) | CLI for v2-s2-m1: measure one D week of the search of R6 (a CPU v2 job). |
|  | [`scripts/v2_r6_select.py`](../scripts/v2_r6_select.py) | CLI for v2-s2-m1: one stage of the selection of the search of R6 (a CPU v2 job). |
|  | [`scripts/v2_r6_update.py`](../scripts/v2_r6_update.py) | CLI for v2-s2-m1: one weekly-update chain of part C (a GPU v2 job). |
|  | [`scripts/v2_r6_part_d.py`](../scripts/v2_r6_part_d.py) | CLI for v2-s2-m1: part D when v2's R6 replaces v1's (CPU v2 jobs on the stage-2 state). |
|  | [`scripts/v2_r6_selected.py`](../scripts/v2_r6_selected.py) | CLI for v2-s2-m1: add v2's R6 to configs/v2/recall_selected.yaml (on the laptop). |

### The search of the sequence model

| | File | What it says of itself |
|---|---|---|
| ● | [`r12_search/__init__.py`](../src/hmrec/r12_search/__init__.py) | The search of R12 on the GPU profile (v2-s2-m2; docs/proposal.md §5.5). |
|  | [`r12_search/context.py`](../src/hmrec/r12_search/context.py) | What every job of the search of R12 holds (v2-s2-m2; docs/proposal.md §5.5). |
|  | [`r12_search/job.py`](../src/hmrec/r12_search/job.py) | The start of every job of the search of R12 (v2-s2-m2; torch side). |
|  | [`r12_search/measure.py`](../src/hmrec/r12_search/measure.py) | One D week's measurements of the search of R12 (v2-s2-m2; docs/proposal.md §5.5). |
|  | [`r12_search/part_d.py`](../src/hmrec/r12_search/part_d.py) | Part D: keep the files of the selected chain of R12 (v2-s2-m2; docs/proposal.md §5.5). |
|  | [`r12_search/records.py`](../src/hmrec/r12_search/records.py) | The tables of the search of R12 (v2-s2-m2; docs/proposal.md §5.5). |
|  | [`r12_search/select.py`](../src/hmrec/r12_search/select.py) | The values of the search of R12, pooled from the week tables (v2-s2-m2). |
| ● | [`r12_search/settings.py`](../src/hmrec/r12_search/settings.py) | The options and the rules of the search of R12 (v2-s2-m2; docs/proposal.md §5.5). |
|  | [`r12_search/stages.py`](../src/hmrec/r12_search/stages.py) | The stages of the selection of the search of R12 and their tables (v2-s2-m2). |
|  | [`r12_search/timing.py`](../src/hmrec/r12_search/timing.py) | The speed of R12's default on the job's device (v2-s2-m2; torch side). |
|  | [`r12_search/train.py`](../src/hmrec/r12_search/train.py) | Base training of one option of part B, and its vectors (v2-s2-m2; torch side). |
|  | [`r12_search/update.py`](../src/hmrec/r12_search/update.py) | One weekly-update chain of part C (v2-s2-m2; docs/proposal.md §5.5; torch side). |
|  | [`scripts/v2_r12_timing.py`](../scripts/v2_r12_timing.py) | CLI for v2-s2-m2: the speed of R12's default on the job's device (a CPU v2 job). |
|  | [`scripts/v2_r12_train.py`](../scripts/v2_r12_train.py) | CLI for v2-s2-m2: train one option of part B and write its vectors (a GPU v2 job). |
|  | [`scripts/v2_r12_measure.py`](../scripts/v2_r12_measure.py) | CLI for v2-s2-m2: measure one D week of the search of R12 (a CPU v2 job). |
|  | [`scripts/v2_r12_select.py`](../scripts/v2_r12_select.py) | CLI for v2-s2-m2: one stage of the selection of the search of R12 (a CPU v2 job). |
|  | [`scripts/v2_r12_update.py`](../scripts/v2_r12_update.py) | CLI for v2-s2-m2: one weekly-update chain of part C (a GPU v2 job). |
|  | [`scripts/v2_r12_part_d.py`](../scripts/v2_r12_part_d.py) | CLI for v2-s2-m2: part D, the kept files of R12's selected chain (CPU v2 jobs). |
|  | [`scripts/v2_r12_selected.py`](../scripts/v2_r12_selected.py) | CLI for v2-s2-m2: add R12 to configs/v2/recall_selected.yaml (on the laptop). |

### The places of the union

| | File | What it says of itself |
|---|---|---|
| ● | [`union_search/__init__.py`](../src/hmrec/union_search/__init__.py) | The union of the twelve channels on D1-D4 (v2-s2-m3; docs/proposal.md §5.6). |
|  | [`union_search/allocate.py`](../src/hmrec/union_search/allocate.py) | The greedy allocation of the union's places (v2-s2-m3; docs/proposal.md §5.6). |
|  | [`union_search/ceiling_context.py`](../src/hmrec/union_search/ceiling_context.py) | What every job and step process of part A's second run holds (v2-s2-m3; docs/proposal.md §5.6). |
|  | [`union_search/ceiling_generate.py`](../src/hmrec/union_search/ceiling_generate.py) | The twelve channels of a D week at the ceiling, chunk by chunk (v2-s2-m3; torch side). |
|  | [`union_search/ceiling_measure.py`](../src/hmrec/union_search/ceiling_measure.py) | What a D week gives at the ceiling: each channel alone, and the union's material (v2-s2-m3). |
|  | [`union_search/ceiling_run.py`](../src/hmrec/union_search/ceiling_run.py) | The tables job of part A's second run (v2-s2-m3; docs/proposal.md §5.6; torch side). |
|  | [`union_search/ceiling_settings.py`](../src/hmrec/union_search/ceiling_settings.py) | The settings of part A's second run, at a uniform ceiling (v2-s2-m3; docs/proposal.md §5.6). |
|  | [`union_search/ceiling_tables.py`](../src/hmrec/union_search/ceiling_tables.py) | The rows of the union tables of part A's second run (v2-s2-m3; docs/proposal.md §5.6). |
|  | [`union_search/channel_table.py`](../src/hmrec/union_search/channel_table.py) | Table 1 of part A's second run: each channel alone at every K (v2-s2-m3; docs/proposal.md §5.6). |
|  | [`union_search/context.py`](../src/hmrec/union_search/context.py) | What every job of the union search holds (v2-s2-m3; docs/proposal.md §5.6). |
|  | [`union_search/inclusion.py`](../src/hmrec/union_search/inclusion.py) | Leave one out, inclusion and add one in, at each budget (v2-s2-m3; docs/proposal.md §5.6). |
|  | [`union_search/job.py`](../src/hmrec/union_search/job.py) | The start of every job of the union search (v2-s2-m3; torch side). |
|  | [`union_search/lock_check.py`](../src/hmrec/union_search/lock_check.py) | Part B's check of the lock, and the channels outside it, on D1-D4 (v2-s2-m3; torch side). |
|  | [`union_search/material.py`](../src/hmrec/union_search/material.py) | A week's allocation material on the disk, and its signatures counted chunk by chunk (v2-s2-m3). |
| ● | [`union_search/pairs.py`](../src/hmrec/union_search/pairs.py) | *The pairs of customer and article of one week, each once, with one rank per channel.* |
| ● | [`union_search/parts.py`](../src/hmrec/union_search/parts.py) | *A channel's list of a week, cut into one file for each chunk of customers.* |
|  | [`union_search/r6_deep.py`](../src/hmrec/union_search/r6_deep.py) | v2's R6 at 1,000 for D1-D4 (v2-s2-m3, part A's first job; torch on the CPU). |
|  | [`union_search/rrf.py`](../src/hmrec/union_search/rrf.py) | The RRF Recall@300 and the overlap of a union on one week (v2-s2-m3; torch on the CPU). |
|  | [`union_search/run.py`](../src/hmrec/union_search/run.py) | The curve job of the union search (v2-s2-m3, part A; docs/proposal.md §5.6; torch side). |
|  | [`union_search/settings.py`](../src/hmrec/union_search/settings.py) | The settings of the union search (v2-s2-m3; docs/proposal.md §5.6). |
|  | [`union_search/tables.py`](../src/hmrec/union_search/tables.py) | The tables of the union search, as rows (v2-s2-m3; docs/proposal.md §5.6). |
|  | [`scripts/v2_union_r6_deep.py`](../scripts/v2_union_r6_deep.py) | CLI for v2-s2-m3: v2's R6 at 1,000 for D1-D4 (a CPU v2 job on the stage-2 state). |
|  | [`scripts/v2_union_curve.py`](../scripts/v2_union_curve.py) | CLI for v2-s2-m3: part A, the union of the twelve channels on D1-D4 (a CPU v2 job). |
|  | [`scripts/v2_ceiling_week.py`](../scripts/v2_ceiling_week.py) | CLI for v2-s2-m3: one D week of part A's second run, at a uniform ceiling (a CPU v2 job). |
|  | [`scripts/v2_ceiling_tables.py`](../scripts/v2_ceiling_tables.py) | CLI for v2-s2-m3: the tables of part A's second run, at a uniform ceiling (a CPU v2 job). |
|  | [`scripts/v2_lock_check.py`](../scripts/v2_lock_check.py) | CLI for v2-s2-m3, part B: the lock's check and the channels outside it on D1-D4 (a CPU v2 job). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/v2/recall_diagnosis.yaml`](../configs/v2/recall_diagnosis.yaml) | The v1 recall channels on D1-D4 at maximum cutoffs, and the diagnosis tables (milestone v2-s1-m1, docs/proposal.md §5; docs/decisions.md, 2026-12-02). |
|  | [`configs/v2/r6_chain_manifest.json`](../configs/v2/r6_chain_manifest.json) | *Size and hash of the copies of v1's two-tower models for the recall weeks.* |
|  | [`configs/v2/recall_search.yaml`](../configs/v2/recall_search.yaml) | The recall search of v2-s2-m0 on D1-D4 (docs/proposal.md §5.3; docs/decisions.md, 2026-12-03, "v2-s2-m0 starts", decisions 3-5). |
|  | [`configs/v2/r6_search.yaml`](../configs/v2/r6_search.yaml) | The search of R6 on the GPU profile (v2-s2-m1; docs/proposal.md §5.4). |
|  | [`configs/v2/r6_v1_arrays_manifest.json`](../configs/v2/r6_v1_arrays_manifest.json) | *Hash of each training array of v1's two-tower base model, to compare v2's with them.* |
|  | [`configs/v2/r12_search.yaml`](../configs/v2/r12_search.yaml) | The search of R12 on the GPU profile (v2-s2-m2; docs/proposal.md §5.5). |
|  | [`configs/v2/recall_selected.yaml`](../configs/v2/recall_selected.yaml) | *The settings of v2's channels as the searches selected them, written by script.* |
|  | [`configs/v2/union_search.yaml`](../configs/v2/union_search.yaml) | The union of the twelve channels on D1-D4 (v2-s2-m3, part A; docs/proposal.md §5.6). |
|  | [`configs/v2/union_ceiling.yaml`](../configs/v2/union_ceiling.yaml) | *The second run of the search for the union's places, with equally long lists for all (v2-s2-m3).* |
|  | [`configs/v2/lock_check.yaml`](../configs/v2/lock_check.yaml) | Part B's check of the lock, and the table of the channels outside it (v2-s2-m3, part B; docs/proposal.md §5.6). |

## The features of v1, which v2 calls too

v1 computes its features in groups: recall, closeness by vectors, the article, the customer, and the
two together. v2 takes most of them over. What comes from its own candidate lists and vectors it
computes itself. For the rest it calls v1's functions, so that a feature has one definition.

### The groups of features

| | File | What it says of itself |
|---|---|---|
| ● | [`features/__init__.py`](../src/hmrec/features/__init__.py) | Ranker wide-table feature groups A-E (proposal §8). |
| ● | [`features/base.py`](../src/hmrec/features/base.py) | Shared pieces of the feature groups (proposal §8.1). |
|  | [`features/source.py`](../src/hmrec/features/source.py) | Group A: recall-source features, 14 columns (proposal §8.2). |
| ● | [`features/dense.py`](../src/hmrec/features/dense.py) | Group B: dense scores computed for EVERY candidate, 7 columns (proposal §8.3). |
| ● | [`features/item.py`](../src/hmrec/features/item.py) | Group C: article features, 17 columns (proposal §8.4). One row per article and anchor. |
| ● | [`features/user.py`](../src/hmrec/features/user.py) | Group D: customer features, 12 columns (proposal §8.5). One row per query customer and anchor. |
| ● | [`features/user_item.py`](../src/hmrec/features/user_item.py) | Group E: customer x article features, 21 columns (proposal §8.6). |
| ● | [`features/categories.py`](../src/hmrec/features/categories.py) | Integer codes of the categorical features (proposal §8.1, §8.4, §8.5). |

### v1's table for one week

| | File | What it says of itself |
|---|---|---|
|  | [`features/build.py`](../src/hmrec/features/build.py) | Build the Ranker's wide feature table of one fold (proposal §7.3, §8). |
|  | [`features/stats.py`](../src/hmrec/features/stats.py) | Per-feature summary of a fold's wide table: results/m6_features.csv. |
| ● | [`feature_files.py`](../src/hmrec/feature_files.py) | The record of a fold's feature files: artifacts/features/{fold}/features.json. |
|  | [`scripts/m6_build_features.py`](../scripts/m6_build_features.py) | CLI for M6: build the Ranker's wide feature table of one fold (proposal §7.3, §8). |
|  | [`scripts/checks/check_features.py`](../scripts/checks/check_features.py) | Independent cross-check of artifacts/features/{fold}/ (see README.md). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/features.yaml`](../configs/features.yaml) | Ranker wide-table features, proposal §8. |
|  | [`configs/locks/features.lock.yaml`](../configs/locks/features.lock.yaml) | LOCKED feature list of the Ranker wide table (M6, proposal §8.7). |

## Pre-ranking

The pre-ranker reads one row for each candidate and keeps the best of each customer's list. The
first group makes its table and its training rows. The second searched the model, LightGBM against a
small neural network, and holds the training code that the weekly run calls. The third holds the
lock and made the lists of the pre-ranking weeks from it. The last measured baselines and running
times.

### The table and the training rows

| | File | What it says of itself |
|---|---|---|
| ● | [`preranking/__init__.py`](../src/hmrec/preranking/__init__.py) | Stage 3 of v2: the pre-ranking table, its samples and baselines (docs/proposal.md §5.7). |
| ● | [`preranking/settings.py`](../src/hmrec/preranking/settings.py) | The settings of v2-s3-m0 (docs/proposal.md §5.7): configs/v2/preranking.yaml. |
| ● | [`preranking/context.py`](../src/hmrec/preranking/context.py) | What every job and step of v2-s3-m0 holds (docs/proposal.md §5.7). |
| ● | [`preranking/job.py`](../src/hmrec/preranking/job.py) | The start of every job and step process of v2-s3-m0 (docs/proposal.md §5.7). |
| ● | [`preranking/steps.py`](../src/hmrec/preranking/steps.py) | The steps of a week of v2-s3-m0, in order (docs/proposal.md §5.7; hmrec.preranking.week). |
| ● | [`preranking/week.py`](../src/hmrec/preranking/week.py) | One week of v2-s3-m0: its sources, its table or samples, its measures (torch side, CPU). |
| ● | [`preranking/sources.py`](../src/hmrec/preranking/sources.py) | The feature sources of v2-s3-m0 (docs/proposal.md §5.7, item 1; torch side, on the CPU). |
| ● | [`preranking/r4_source.py`](../src/hmrec/preranking/r4_source.py) | R4 as a feature source: what scores any (customer, article) pair of a week (v2-s3-m0). |
| ● | [`preranking/lookups.py`](../src/hmrec/preranking/lookups.py) | The lookups of one week: article values, customer values and the category affinity (v2-s3-m0). |
| ● | [`preranking/pairs.py`](../src/hmrec/preranking/pairs.py) | The pairs of a chunk of queries from the lock's frozen candidates (v2-s3-m0). |
| ● | [`preranking/columns.py`](../src/hmrec/preranking/columns.py) | The columns of the pre-ranking table (v2-s3-m0; docs/proposal.md §5.7). |
| ● | [`preranking/table.py`](../src/hmrec/preranking/table.py) | The rows of the pre-ranking table for a set of pairs (v2-s3-m0; docs/proposal.md §5.7). |
| ● | [`preranking/answers.py`](../src/hmrec/preranking/answers.py) | The answers of a D or F week for v2-s3-m0, and their slices (docs/proposal.md §5.7). |
| ● | [`preranking/samples.py`](../src/hmrec/preranking/samples.py) | The training samples of the pre-ranker (v2-s3-m0; docs/proposal.md §5.7). |
| ● | [`preranking/training_rows.py`](../src/hmrec/preranking/training_rows.py) | The rows the learned arms train on and score, and the record of their unit times (v2-s3-m0). |
|  | [`scripts/v2_prerank_chain.py`](../scripts/v2_prerank_chain.py) | CLI for v2-s3-m0: R12's kept chain continued over D4, F1, F2 and F3 (a GPU v2 job). |
|  | [`scripts/v2_prerank_week.py`](../scripts/v2_prerank_week.py) | CLI for v2-s3-m0: one week's sources, table or samples, and measures (a CPU v2 job). |

### The search of the model

| | File | What it says of itself |
|---|---|---|
| ● | [`preranking/search_settings.py`](../src/hmrec/preranking/search_settings.py) | The settings of v2-s3-m1's search (docs/proposal.md §5.8): configs/v2/preranking_search.yaml. |
| ● | [`preranking/search_plan.py`](../src/hmrec/preranking/search_plan.py) | The stages of v2-s3-m1's search: every run, derived from the config and the results so far. |
| ● | [`preranking/search_rule.py`](../src/hmrec/preranking/search_rule.py) | The rule of v2-s3-m1's search, in its two forms (docs/proposal.md §5.8). |
| ● | [`preranking/search_context.py`](../src/hmrec/preranking/search_context.py) | What every job of v2-s3-m1's search holds, and where the search stands (docs/proposal.md §5.8). |
| ● | [`preranking/search_job.py`](../src/hmrec/preranking/search_job.py) | What every run of v2-s3-m1's search shares: targets, records, tables (docs/proposal.md §5.8). |
| ● | [`preranking/search_inputs.py`](../src/hmrec/preranking/search_inputs.py) | The training rows of a search run, read part by part (v2-s3-m1; docs/proposal.md §5.8). |
|  | [`preranking/draw.py`](../src/hmrec/preranking/draw.py) | A new draw of a training week's samples with more negatives (v2-s3-m1, L6; torch side, CPU). |
| ● | [`preranking/lgb_search.py`](../src/hmrec/preranking/lgb_search.py) | The LightGBM runs of v2-s3-m1's search (docs/proposal.md §5.8; LightGBM side). |
| ● | [`preranking/cold_mlp.py`](../src/hmrec/preranking/cold_mlp.py) | The COLD-MLP pre-ranker and its loss (v2-s3-m0; docs/proposal.md §5.7; torch side). |
| ● | [`preranking/cold_search.py`](../src/hmrec/preranking/cold_search.py) | The COLD-MLP and linear runs of v2-s3-m1's search (docs/proposal.md §5.8; torch side). |
| ● | [`preranking/search_measure.py`](../src/hmrec/preranking/search_measure.py) | The measure of a scored part of a week's table (v2-s3-m1; docs/proposal.md §5.8). |
| ● | [`preranking/search_records.py`](../src/hmrec/preranking/search_records.py) | The tables of v2-s3-m1's search: written by its jobs, read by its plan (docs/proposal.md §5.8). |
|  | [`scripts/v2_prerank_search.py`](../scripts/v2_prerank_search.py) | CLI for v2-s3-m1: one run of the pre-ranker's search (a v2 job; one side per process). |
|  | [`scripts/v2_prerank_search_status.py`](../scripts/v2_prerank_search_status.py) | CLI for v2-s3-m1: where the pre-ranker's search stands, on the laptop (no job, no label). |

### The lock, and the lists of the pre-ranking weeks

| | File | What it says of itself |
|---|---|---|
| ● | [`preranking/prerank_lock.py`](../src/hmrec/preranking/prerank_lock.py) | The lock of v2's pre-ranker (v2-s3-m2; docs/proposal.md §5.9). |
| ● | [`preranking/panel_settings.py`](../src/hmrec/preranking/panel_settings.py) | The settings of v2-s3-m2 (docs/proposal.md §5.9): configs/v2/prerank_panels.yaml. |
| ● | [`preranking/panel_plan.py`](../src/hmrec/preranking/panel_plan.py) | The runs of v2-s3-m2, derived from its config and the state's tables (docs/proposal.md §5.9). |
|  | [`preranking/panel_context.py`](../src/hmrec/preranking/panel_context.py) | Where v2-s3-m2 stands, in a job or on the laptop (docs/proposal.md §5.9). |
| ● | [`preranking/lgb_panels.py`](../src/hmrec/preranking/lgb_panels.py) | The top-300 panels of F1-F4 (v2-s3-m2; docs/proposal.md §5.9; LightGBM side). |
|  | [`scripts/v2_prerank_lock.py`](../scripts/v2_prerank_lock.py) | CLI for v2-s3-m2, on the laptop: where m2 stands, and the lock of the pre-ranker. |
|  | [`scripts/v2_prerank_panels.py`](../scripts/v2_prerank_panels.py) | CLI for v2-s3-m2: one run of the pre-ranker's lock and panels (a v2 job; LightGBM side). |

### Baselines and running times

| | File | What it says of itself |
|---|---|---|
| ● | [`preranking/measure.py`](../src/hmrec/preranking/measure.py) | The untrained baselines of the pre-ranker, the D weeks' RRF check, and the misses (v2-s3-m0). |
|  | [`preranking/tables.py`](../src/hmrec/preranking/tables.py) | The tables of v2-s3-m0 from the week jobs' sums (on the laptop; docs/proposal.md §5.7). |
|  | [`preranking/lgb_timing.py`](../src/hmrec/preranking/lgb_timing.py) | The unit times of the LightGBM arm (v2-s3-m0; docs/proposal.md §5.7, item 5; LightGBM side). |
| ● | [`preranking/cold_timing.py`](../src/hmrec/preranking/cold_timing.py) | The unit times of the COLD-MLP arm (v2-s3-m0; docs/proposal.md §5.7, item 5; torch side). |
|  | [`preranking/lgb_check.py`](../src/hmrec/preranking/lgb_check.py) | Phase 1's time-only LightGBM run of v2-s3-m1 (docs/proposal.md §5.8; LightGBM side). |
|  | [`preranking/cold_check.py`](../src/hmrec/preranking/cold_check.py) | Phase 1's time-only COLD-MLP run of v2-s3-m1: C0 (docs/proposal.md §5.8; torch side). |
|  | [`scripts/v2_prerank_tables.py`](../scripts/v2_prerank_tables.py) | CLI for v2-s3-m0, on the laptop: the RRF check and the tables from the week jobs' sums. |
|  | [`scripts/v2_prerank_lgb_timing.py`](../scripts/v2_prerank_lgb_timing.py) | CLI for v2-s3-m0: the unit times of the LightGBM arm (a CPU v2 job; LightGBM side). |
|  | [`scripts/v2_prerank_cold_timing.py`](../scripts/v2_prerank_cold_timing.py) | CLI for v2-s3-m0: the unit times of the COLD-MLP arm (a GPU or CPU v2 job; torch side). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/v2/prerank.lock.yaml`](../configs/v2/prerank.lock.yaml) | The lock of v2's pre-ranker (v2-s3-m2; docs/proposal.md §5.9). |
|  | [`configs/v2/preranking.yaml`](../configs/v2/preranking.yaml) | Stage 3, v2-s3-m0: the pre-ranking table, its feature sources, the training samples, the untrained baselines on F1-F4 and the unit times of the two learned arms (docs/proposal.md §5.7; the user's task and decisions of 2026-12-06). |
|  | [`configs/v2/preranking_columns.yaml`](../configs/v2/preranking_columns.yaml) | Every column of the pre-ranking table of stage 3 (v2-s3-m0; docs/proposal.md §5.7), in the order of the table's parts. |
|  | [`configs/v2/preranking_search.yaml`](../configs/v2/preranking_search.yaml) | Stage 3, v2-s3-m1: the search of the two learned arms (LightGBM and the COLD-MLP), the feature groups, the depth and the gates (docs/proposal.md §5.8; the user's design of 2026-12-06, docs/decisions.md). |
|  | [`configs/v2/prerank_panels.yaml`](../configs/v2/prerank_panels.yaml) | Stage 3, v2-s3-m2: the lock of the pre-ranker and the top-300 panels of F1-F4 (docs/proposal.md §5.9; the user's choice and plan of 2026-12-07, docs/decisions.md). |

## Ranking

Two models, LightGBM and DCNv2, order the articles that the pre-ranker kept, and the mean of their
standardised scores is served. The first group brought the validation weeks as far as the
pre-ranker's lists, and every later week gets its pre-ranking table from the same functions. The
table that both rankers read comes next, then baselines and running times. LightGBM has one group
with its code and its search, and DCNv2 has two. The choice between them and its lock follow. At the
end stands v1's own ranker code. v2 uses it to draw the training rows, to read LightGBM's settings
from v1's lock, and to score with LightGBM.

### The validation weeks, as far as the pre-ranker's lists

| | File | What it says of itself |
|---|---|---|
| ● | [`ranking/__init__.py`](../src/hmrec/ranking/__init__.py) | Stage 4 of v2: ranking; v2-s4-m0 (docs/proposal.md §5.10). |
| ● | [`ranking/settings.py`](../src/hmrec/ranking/settings.py) | The settings of v2-s4-m0 (docs/proposal.md §5.10): configs/v2/ranking.yaml. |
| ● | [`ranking/context.py`](../src/hmrec/ranking/context.py) | What every job and step of v2-s4-m0 holds (docs/proposal.md §5.10). |
| ● | [`ranking/job.py`](../src/hmrec/ranking/job.py) | The start of every job and step process of v2-s4-m0 (docs/proposal.md §5.10). |
| ● | [`ranking/steps.py`](../src/hmrec/ranking/steps.py) | The steps of a week job of v2-s4-m0, in order (docs/proposal.md §5.10; hmrec.ranking.week). |
|  | [`ranking/chain.py`](../src/hmrec/ranking/chain.py) | R12's chain continued over F4, V1, V2 and V3 (v2-s4-m0, item 1; torch side, on the T4). |
| ● | [`ranking/week.py`](../src/hmrec/ranking/week.py) | One week of v2-s4-m0: its sources, its table at the locked depth, its samples (torch side). |
| ● | [`ranking/vpath.py`](../src/hmrec/ranking/vpath.py) | The V path: a week's pre-ranking table at the locked depth and its samples (v2-s4-m0). |
| ● | [`ranking/check.py`](../src/hmrec/ranking/check.py) | The check of the V path on an F week (v2-s4-m0; docs/proposal.md §5.10, item 2). |
| ● | [`ranking/prerank_lgb.py`](../src/hmrec/ranking/prerank_lgb.py) | The pre-ranker's V models and the V panels (v2-s4-m0, items 3 and 4; LightGBM side). |
| ● | [`ranking/records.py`](../src/hmrec/ranking/records.py) | The result tables of v2-s4-m0, each written once (docs/proposal.md §5.10). |
|  | [`scripts/v2_rank_chain.py`](../scripts/v2_rank_chain.py) | CLI for v2-s4-m0: R12's chain continued over F4, V1, V2 and V3 (a GPU v2 job). |
|  | [`scripts/v2_rank_week.py`](../scripts/v2_rank_week.py) | CLI for v2-s4-m0: one week's sources, table at depth 800 and pre-ranker samples (a CPU job). |
|  | [`scripts/v2_rank_prerank.py`](../scripts/v2_rank_prerank.py) | CLI for v2-s4-m0: the pre-ranker's V models or the V panels (a CPU v2 job, LightGBM side). |

### The table that both rankers read, and their training rows

| | File | What it says of itself |
|---|---|---|
| ● | [`ranking/columns.py`](../src/hmrec/ranking/columns.py) | The columns of the ranker's wide table (v2-s4-m0; docs/proposal.md §5.10). |
| ● | [`ranking/wide.py`](../src/hmrec/ranking/wide.py) | The ranker's wide table of one panel week (v2-s4-m0, item 5; docs/proposal.md §5.10). |
| ● | [`ranking/f3.py`](../src/hmrec/ranking/f3.py) | F3: R8's and R10's own scores of the panel's pairs (v2-s4-m0; docs/proposal.md §5.10). |
| ● | [`ranking/trace.py`](../src/hmrec/ranking/trace.py) | Which checkpoint a table's features came from (v2-s6-m3; docs/mlops_v2.md §8.4). |
| ● | [`ranking/answers.py`](../src/hmrec/ranking/answers.py) | The answers of an F or V week for v2-s4-m0, and their slices (docs/proposal.md §5.10). |
| ● | [`ranking/samples.py`](../src/hmrec/ranking/samples.py) | The ranker's samples of a panel week (v2-s4-m0, item 6; docs/proposal.md §5.10). |
|  | [`ranking/labels_job.py`](../src/hmrec/ranking/labels_job.py) | The labels job of v2-s4-m0: the ranker's samples and the untrained baselines (items 6, 7). |
|  | [`scripts/v2_rank_wide.py`](../scripts/v2_rank_wide.py) | CLI for v2-s4-m0: the ranker's wide table of one panel week (a CPU v2 job). |
|  | [`scripts/v2_rank_labels.py`](../scripts/v2_rank_labels.py) | CLI for v2-s4-m0: the ranker's samples and the untrained baselines (a CPU v2 job). |

### Baselines and running times

| | File | What it says of itself |
|---|---|---|
| ● | [`ranking/baselines.py`](../src/hmrec/ranking/baselines.py) | The untrained baselines on V1-V4 (v2-s4-m0, item 7; docs/proposal.md §5.10). |
| ● | [`ranking/timing.py`](../src/hmrec/ranking/timing.py) | The unit time of the LightGBM ranker (v2-s4-m0, item 8; docs/proposal.md §5.10; LightGBM side). |
|  | [`scripts/v2_rank_timing.py`](../scripts/v2_rank_timing.py) | CLI for v2-s4-m0: the unit time of the LightGBM ranker (a CPU v2 job, LightGBM side). |

### The LightGBM ranker and its search

| | File | What it says of itself |
|---|---|---|
| ● | [`ranking/lgb_search.py`](../src/hmrec/ranking/lgb_search.py) | The LightGBM jobs of v2-s4-m1's search (docs/proposal.md §5.11; LightGBM side). |
| ● | [`ranking/search_settings.py`](../src/hmrec/ranking/search_settings.py) | The settings of v2-s4-m1's search of the LightGBM ranker (docs/proposal.md §5.11). |
| ● | [`ranking/search_plan.py`](../src/hmrec/ranking/search_plan.py) | The walk of v2-s4-m1's search: the runs, the incumbents and the runnable parts. |
| ● | [`ranking/search_rule.py`](../src/hmrec/ranking/search_rule.py) | The rule of v2-s4-m1's search (docs/proposal.md §5.11; configs/v2/ranking_search.yaml). |
| ● | [`ranking/search_context.py`](../src/hmrec/ranking/search_context.py) | What a job of v2-s4-m1's search holds, and where the search stands (docs/proposal.md §5.11). |
| ● | [`ranking/search_inputs.py`](../src/hmrec/ranking/search_inputs.py) | The inputs of a run of v2-s4-m1's search: training rows, features, z-scores (§5.11). |
| ● | [`ranking/search_measure.py`](../src/hmrec/ranking/search_measure.py) | MAP@12 of a run's scores, part by part (v2-s4-m1; docs/proposal.md §5.11). |
| ● | [`ranking/search_records.py`](../src/hmrec/ranking/search_records.py) | The tables of v2-s4-m1's search, and the book the plan reads them into (docs/proposal.md §5.11). |
| ● | [`ranking/lgb_rescore.py`](../src/hmrec/ranking/lgb_rescore.py) | lgb600: the LightGBM arm S2-f1 scored again at 600 trees (v2-s4-m2; LightGBM side). |
|  | [`scripts/v2_rank_search.py`](../scripts/v2_rank_search.py) | CLI for v2-s4-m1: one part of the search of the LightGBM ranker (a CPU v2 job). |
|  | [`scripts/v2_rank_search_status.py`](../scripts/v2_rank_search_status.py) | CLI for v2-s4-m1: where the search of the LightGBM ranker stands (on the laptop). |

### DCNv2

| | File | What it says of itself |
|---|---|---|
| ● | [`ranking/dcn_model.py`](../src/hmrec/ranking/dcn_model.py) | The DCNv2 ranker (v2-s4-m2; docs/proposal.md §5.12; torch side). |
| ● | [`ranking/dcn_inputs.py`](../src/hmrec/ranking/dcn_inputs.py) | The inputs of a DCNv2 training: local copies, the training rows, the transform (v2-s4-m2). |
| ● | [`ranking/dcn_order.py`](../src/hmrec/ranking/dcn_order.py) | The data order of a DCNv2 training: whole queries, shuffled every epoch (v2-s4-m2). |
| ● | [`ranking/dcn_train.py`](../src/hmrec/ranking/dcn_train.py) | The training of a DCNv2 model (v2-s4-m2; docs/proposal.md §5.12; torch side). |
| ● | [`ranking/dcn_score.py`](../src/hmrec/ranking/dcn_score.py) | The scoring of DCNv2 models on a target's panel (v2-s4-m2; docs/proposal.md §5.12). |
| ● | [`ranking/dcn_ids.py`](../src/hmrec/ranking/dcn_ids.py) | The item ID of phase B of DCNv2: the vocabulary, the table's rows, the dropout (v2-s4-m2). |
| ● | [`ranking/dcn_history.py`](../src/hmrec/ranking/dcn_history.py) | The histories of phase B's attention (A3): each query's last purchases (v2-s4-m2). |
| ● | [`ranking/dcn_settings.py`](../src/hmrec/ranking/dcn_settings.py) | The settings of phase A of DCNv2 (v2-s4-m2; docs/proposal.md §5.12). |
| ● | [`ranking/dcn_plan.py`](../src/hmrec/ranking/dcn_plan.py) | Which part of phase A of DCNv2 can run now (v2-s4-m2; docs/proposal.md §5.12). |
| ● | [`ranking/dcn_context.py`](../src/hmrec/ranking/dcn_context.py) | What a job of phase A of DCNv2 holds (v2-s4-m2; docs/proposal.md §5.12). |
| ● | [`ranking/dcn_job.py`](../src/hmrec/ranking/dcn_job.py) | The DCNv2 parts of phase A: unit-gpu, unit-cpu, ref-V1 ... ref-V4 (v2-s4-m2; torch side). |
| ● | [`ranking/dcn_gate.py`](../src/hmrec/ranking/dcn_gate.py) | The gate job of phase A: the preliminary blend and the Top-12 overlaps (v2-s4-m2). |
| ● | [`ranking/dcn_records.py`](../src/hmrec/ranking/dcn_records.py) | The tables of phase A of DCNv2, and the book the walk and the gate report read (v2-s4-m2). |
|  | [`ranking/dcn_report.py`](../src/hmrec/ranking/dcn_report.py) | The gate report of phase A, from the downloaded tables (v2-s4-m2; docs/proposal.md §5.12). |
|  | [`scripts/v2_rank_dcn.py`](../scripts/v2_rank_dcn.py) | CLI for v2-s4-m2: one part of phase A of DCNv2 (a v2 job on the T4 or the CPU). |
|  | [`scripts/v2_rank_dcn_status.py`](../scripts/v2_rank_dcn_status.py) | CLI for v2-s4-m2: where phase A of DCNv2 stands, and its gate report (on the laptop). |

### The search of DCNv2

| | File | What it says of itself |
|---|---|---|
| ● | [`ranking/dcn_search_settings.py`](../src/hmrec/ranking/dcn_search_settings.py) | The settings of phase B of DCNv2, its search (v2-s4-m2; docs/proposal.md §5.12). |
| ● | [`ranking/dcn_search_plan.py`](../src/hmrec/ranking/dcn_search_plan.py) | The walk of phase B of DCNv2 and its decisions (v2-s4-m2; docs/proposal.md §5.12). |
| ● | [`ranking/dcn_search_rule.py`](../src/hmrec/ranking/dcn_search_rule.py) | The rules of phase B of DCNv2 (v2-s4-m2; docs/proposal.md §5.12). |
| ● | [`ranking/dcn_search_context.py`](../src/hmrec/ranking/dcn_search_context.py) | What a job of phase B of DCNv2 holds (v2-s4-m2; docs/proposal.md §5.12). |
|  | [`ranking/dcn_search_job.py`](../src/hmrec/ranking/dcn_search_job.py) | The training parts of phase B of DCNv2 (v2-s4-m2; docs/proposal.md §5.12; torch side). |
| ● | [`ranking/dcn_search_blends.py`](../src/hmrec/ranking/dcn_search_blends.py) | The blends part of phase B: section E's blends and overlaps, and the decisions table (v2-s4-m2). |
| ● | [`ranking/dcn_search_records.py`](../src/hmrec/ranking/dcn_search_records.py) | The tables of phase B of DCNv2, and the book the walk and the report read (v2-s4-m2). |
|  | [`ranking/dcn_search_report.py`](../src/hmrec/ranking/dcn_search_report.py) | The report of phase B, from the downloaded tables (v2-s4-m2; docs/proposal.md §5.12). |
|  | [`scripts/v2_rank_dcn_search.py`](../scripts/v2_rank_dcn_search.py) | CLI for v2-s4-m2: one part of phase B of DCNv2, its search (a v2 job on the T4 or the CPU). |
|  | [`scripts/v2_rank_dcn_search_status.py`](../scripts/v2_rank_dcn_search_status.py) | CLI for v2-s4-m2: where phase B of DCNv2 stands, its decisions and its report (on the laptop). |

### The choice between them, and the lock

| | File | What it says of itself |
|---|---|---|
| ● | [`ranking/final_settings.py`](../src/hmrec/ranking/final_settings.py) | The settings of v2-s4-m3: the arms side by side and the ranker's lock (docs/proposal.md §5.13). |
| ● | [`ranking/final_plan.py`](../src/hmrec/ranking/final_plan.py) | The walk of v2-s4-m3 and its decision of the added DCNv2 runs (docs/proposal.md §5.13). |
| ● | [`ranking/final_context.py`](../src/hmrec/ranking/final_context.py) | What a job of v2-s4-m3 holds (docs/proposal.md §5.13). |
|  | [`ranking/final_lgb.py`](../src/hmrec/ranking/final_lgb.py) | The LightGBM parts of v2-s4-m3 (docs/proposal.md §5.13; LightGBM side). |
|  | [`ranking/final_dcn.py`](../src/hmrec/ranking/final_dcn.py) | The DCNv2 parts of v2-s4-m3 (docs/proposal.md §5.13; torch side). |
| ● | [`ranking/final_arms.py`](../src/hmrec/ranking/final_arms.py) | The arms side by side: the added runs' blends and every order's Top-12 overlap (v2-s4-m3). |
| ● | [`ranking/final_lock.py`](../src/hmrec/ranking/final_lock.py) | The lock of the ranker of v2: configs/v2/rank.lock.yaml (v2-s4-m3; docs/proposal.md §5.13). |
|  | [`ranking/final_lock_blend.py`](../src/hmrec/ranking/final_lock_blend.py) | lock-blend: the lock's check of the blend and the locked ranker's Top-12 (v2-s4-m3). |
| ● | [`ranking/final_records.py`](../src/hmrec/ranking/final_records.py) | The tables of v2-s4-m3 and the book its walk and report read (docs/proposal.md §5.13). |
|  | [`ranking/final_report.py`](../src/hmrec/ranking/final_report.py) | The report of v2-s4-m3, from committed or downloaded tables (docs/proposal.md §5.13). |
|  | [`scripts/v2_rank_final.py`](../scripts/v2_rank_final.py) | CLI for v2-s4-m3: one part of the arms side by side and the lock (a v2 job on the CPU or T4). |
|  | [`scripts/v2_rank_final_status.py`](../scripts/v2_rank_final_status.py) | CLI for v2-s4-m3: where m3 stands and its report's tables (on the laptop). |
|  | [`scripts/v2_rank_lock.py`](../scripts/v2_rank_lock.py) | CLI for v2-s4-m3: write or check the lock of the ranker, configs/v2/rank.lock.yaml (laptop). |

### v1's ranker

| | File | What it says of itself |
|---|---|---|
| ● | [`ranker/__init__.py`](../src/hmrec/ranker/__init__.py) | LightGBM LambdaMART ranker: sampling, dataset, training, prediction (proposal §9). |
| ● | [`ranker/v2_entry.py`](../src/hmrec/ranker/v2_entry.py) | The entry of v2 to the locked Ranker configuration of v1 (docs/proposal.md §7). |
| ● | [`ranker/sampling.py`](../src/hmrec/ranker/sampling.py) | In-query random negative sampling for Ranker training (proposal §9.1). |
| ● | [`ranker/locked.py`](../src/hmrec/ranker/locked.py) | *v1's entry to its Ranker configuration after the lock (proposal §9.6, §11).* |
|  | [`ranker/platform_entry.py`](../src/hmrec/ranker/platform_entry.py) | A second entry to the locked Ranker configuration, for tolerance-accepted platforms. |
| ● | [`ranker/identity.py`](../src/hmrec/ranker/identity.py) | The identity of a Ranker model configuration: model_config and its 12-character id. |
| ● | [`ranker/runtime.py`](../src/hmrec/ranker/runtime.py) | Which LightGBM and which OpenMP runtime (libomp) this process really uses. |
|  | [`ranker/window.py`](../src/hmrec/ranker/window.py) | The rolling training window and the fold guard of M7 (proposal §9.2, AGENTS.md §3.2). |
|  | [`ranker/final_window.py`](../src/hmrec/ranker/final_window.py) | The training windows and fold guards of the final evaluation (M8, proposal §9.2, §10). |
|  | [`ranker/dataset.py`](../src/hmrec/ranker/dataset.py) | Streaming LightGBM Dataset construction from sample files (proposal §1.3, §9). |
| ● | [`ranker/train.py`](../src/hmrec/ranker/train.py) | LambdaMART training on a 4-week window (proposal §9.2-9.4). |
| ● | [`ranker/predict.py`](../src/hmrec/ranker/predict.py) | Scoring candidates with the first k trees and Top-K per query (proposal §9.4, §14.2). |
| ● | [`ranker/ablation.py`](../src/hmrec/ranker/ablation.py) | Experiments: which candidate rows and which features a Ranker sees (proposal §9.5). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/v2/rank.lock.yaml`](../configs/v2/rank.lock.yaml) | The lock of the ranker of v2 (v2-s4-m3; docs/proposal.md §5.13). |
|  | [`configs/v2/ranking.yaml`](../configs/v2/ranking.yaml) | Stage 4, v2-s4-m0: the V weeks' pre-ranking tables and panels, the ranker's wide table and samples, the untrained baselines and the unit time of the LightGBM ranker (docs/proposal.md §5.10; the user's task and decisions of 2026-12-07). |
|  | [`configs/v2/ranking_columns.yaml`](../configs/v2/ranking_columns.yaml) | Every column of the ranker's wide table of stage 4 (v2-s4-m0; docs/proposal.md §5.10; the user's decision 5 of 2026-12-07), in the order of the table's parts. |
|  | [`configs/v2/ranking_search.yaml`](../configs/v2/ranking_search.yaml) | Stage 4, v2-s4-m1: the search of the LightGBM ranker on V1-V4 (docs/proposal.md §5.11; the user's task and decisions of 2026-12-08, docs/decisions.md). |
|  | [`configs/v2/ranking_dcnv2.yaml`](../configs/v2/ranking_dcnv2.yaml) | Stage 4, v2-s4-m2, PHASE A: DCNv2, ported, timed, and run at the reference settings with three seeds on V1-V4 (docs/proposal.md §5.12; the user's task and decisions of 2026-12-09, docs/decisions.md). |
|  | [`configs/v2/ranking_dcnv2_search.yaml`](../configs/v2/ranking_dcnv2_search.yaml) | Stage 4, v2-s4-m2, PHASE B: the search of DCNv2 (docs/proposal.md §5.12; the user's task and decisions of 2026-12-09, docs/decisions.md). |
|  | [`configs/v2/ranking_final.yaml`](../configs/v2/ranking_final.yaml) | Stage 4, v2-s4-m3: the arms side by side, the lock of the ranker, stage 4 closed (docs/proposal.md §5.13; the user's task and decisions of 2026-12-09, docs/decisions.md). |
|  | [`configs/locks/ranker.lock.yaml`](../configs/locks/ranker.lock.yaml) | LOCKED Ranker configuration (M7, proposal §9.6): LightGBM LambdaMART, final version. |
|  | [`configs/ranker.yaml`](../configs/ranker.yaml) | Ranker (LightGBM LambdaMART) settings, proposal §9. |

## The final test, the Kaggle week and the longer list

The first group puts the stages together: from the locks to the lists of one week. It was written
for the final test, and the weekly run calls it. The second group rehearsed that path and evaluated
the test weeks once. The third made the lists of every customer for Kaggle. The last asked, after
the test weeks were opened, what a longer candidate list would give.

### From the locks to the lists of a week

| | File | What it says of itself |
|---|---|---|
| ● | [`final_test/__init__.py`](../src/hmrec/final_test/__init__.py) | Stage 5 of v2: the final test (docs/proposal.md §5.14). |
| ● | [`final_test/settings.py`](../src/hmrec/final_test/settings.py) | The settings of v2-s5-m0: the stage-5 path, its rehearsal, the frozen predictions (§5.14). |
| ● | [`final_test/context.py`](../src/hmrec/final_test/context.py) | What a job of v2-s5-m0 holds (docs/proposal.md §5.14). |
|  | [`final_test/plan.py`](../src/hmrec/final_test/plan.py) | The walk of v2-s5-m0: which parts have finished and which may run now (§5.14). |
|  | [`final_test/job.py`](../src/hmrec/final_test/job.py) | The run of one part of v2-s5-m0 (docs/proposal.md §5.14; configs/v2/final_test.yaml). |
| ● | [`final_test/chains.py`](../src/hmrec/final_test/chains.py) | R6's and R12's chains of stage 5 (v2-s5-m0; docs/proposal.md §5.14; torch side, on the T4). |
| ● | [`final_test/candidates.py`](../src/hmrec/final_test/candidates.py) | A week's candidates by the stage-5 path (v2-s5-m0; docs/proposal.md §5.14; torch side, CPU). |
| ● | [`final_test/week.py`](../src/hmrec/final_test/week.py) | A week's pre-ranking sources, table and samples by the stage-5 path (v2-s5-m0; torch, CPU). |
| ● | [`final_test/samples.py`](../src/hmrec/final_test/samples.py) | The labels of a training week and the ranker's samples of v2-s5-m0 (docs/proposal.md §5.14). |
| ● | [`final_test/prerank.py`](../src/hmrec/final_test/prerank.py) | The pre-ranker's models and panels of stage 5 (v2-s5-m0; docs/proposal.md §5.14; LightGBM). |
|  | [`final_test/wide.py`](../src/hmrec/final_test/wide.py) | A week's wide table by the stage-5 path (v2-s5-m0; docs/proposal.md §5.14; torch side, CPU). |
| ● | [`final_test/lgb.py`](../src/hmrec/final_test/lgb.py) | The LightGBM arm of stage 5: S2-f1 trained and scored for a target (v2-s5-m0; LightGBM side). |
| ● | [`final_test/dcn.py`](../src/hmrec/final_test/dcn.py) | The DCNv2 arm of stage 5: C with seed 42 trained and scored for a target (v2-s5-m0; torch). |
| ● | [`final_test/predictions.py`](../src/hmrec/final_test/predictions.py) | The frozen predictions of stage 5: the blend and the Top-12 of every order (v2-s5-m0; §5.14). |
| ● | [`final_test/records.py`](../src/hmrec/final_test/records.py) | The tables of v2-s5-m0 (docs/proposal.md §5.14), all in {m0's state}/results/. |
|  | [`scripts/v2_final_test.py`](../scripts/v2_final_test.py) | CLI for v2-s5-m0: one part of the stage-5 path (a v2 job on the CPU or the T4). |
|  | [`scripts/v2_final_test_status.py`](../scripts/v2_final_test_status.py) | CLI for v2-s5-m0 on the laptop: the walk of the parts from the downloaded records. |

### The rehearsal and the one evaluation

| | File | What it says of itself |
|---|---|---|
| ● | [`final_test/rehearsal.py`](../src/hmrec/final_test/rehearsal.py) | The rehearsal's comparisons on V4 (v2-s5-m0; docs/proposal.md §5.14; configs/v2/final_test.yaml). |
|  | [`final_test/table.py`](../src/hmrec/final_test/table.py) | The label-free table of the T weeks (part t-table; the user's addition 3 of 2026-12-09; §5.14). |
| ● | [`final_test/eval_settings.py`](../src/hmrec/final_test/eval_settings.py) | The settings of the evaluation of stage 5 (docs/proposal.md §5.14; configs/v2/final_eval.yaml). |
|  | [`final_test/gate.py`](../src/hmrec/final_test/gate.py) | The gate of the one evaluation of T1-T4 (configs/v2/final_eval.yaml, gate; §5.14). |
|  | [`final_test/evaluate.py`](../src/hmrec/final_test/evaluate.py) | The evaluation of stage 5 (configs/v2/final_eval.yaml; docs/proposal.md §5.14). |
|  | [`scripts/v2_final_eval.py`](../scripts/v2_final_eval.py) | *CLI for the one evaluation of the test weeks, a job of v2 (v2-s5-m1). It ran once.* |

### Every customer, for the Kaggle week

| | File | What it says of itself |
|---|---|---|
|  | [`kaggle/__init__.py`](../src/hmrec/kaggle/__init__.py) | The full-customer run of the Kaggle week and its two late submissions (v2-s5-m2). |
|  | [`kaggle/settings.py`](../src/hmrec/kaggle/settings.py) | configs/v2/kaggle.yaml read into dataclasses (v2-s5-m2; docs/proposal.md §5.15). |
|  | [`kaggle/context.py`](../src/hmrec/kaggle/context.py) | What a job of v2-s5-m2 holds (docs/proposal.md §5.15; configs/v2/kaggle.yaml). |
|  | [`kaggle/weeks.py`](../src/hmrec/kaggle/weeks.py) | The weeks of m2 that the fold manifest does not hold, and their query lists (v2-s5-m2). |
|  | [`kaggle/plan.py`](../src/hmrec/kaggle/plan.py) | The walk of v2-s5-m2 and a part's start and finish (docs/proposal.md §5.15). |
|  | [`kaggle/samples.py`](../src/hmrec/kaggle/samples.py) | T4's training samples for the Kaggle week: the pre-ranker's and the ranker's (v2-s5-m2). |
|  | [`kaggle/train_lgb.py`](../src/hmrec/kaggle/train_lgb.py) | K's LightGBM models: the pre-ranker and S2-f1, trained once (v2-s5-m2; LightGBM side). |
|  | [`kaggle/base.py`](../src/hmrec/kaggle/base.py) | The base parts of m2: the shards' query lists and their rows of R5's one fit (torch side). |
|  | [`kaggle/r5_check.py`](../src/hmrec/kaggle/r5_check.py) | The check of K's R5 rows in shard K01 (v2-s5-m2; the user's check 2 of 2026-12-14). |
|  | [`kaggle/shard_torch.py`](../src/hmrec/kaggle/shard_torch.py) | A shard's torch-side steps: its candidates, its pre-ranking table, its wide table (v2-s5-m2). |
|  | [`kaggle/shard_lgb.py`](../src/hmrec/kaggle/shard_lgb.py) | A shard's LightGBM-side steps: its panel and S2-f1's scores of it (v2-s5-m2; LightGBM). |
|  | [`kaggle/dcn.py`](../src/hmrec/kaggle/dcn.py) | K's DCNv2 arm (C, seed 42) and its scores of a shard, then the shard's Top-12 (v2-s5-m2; torch). |
|  | [`kaggle/compare.py`](../src/hmrec/kaggle/compare.py) | The rehearsal's comparison: T4's buyers of R01 and R02 against m0's frozen files (v2-s5-m2). |
|  | [`kaggle/submission.py`](../src/hmrec/kaggle/submission.py) | The writer of the two submission files of the Kaggle week (v2-s5-m2; docs/proposal.md §5.15). |
|  | [`kaggle/file_check.py`](../src/hmrec/kaggle/file_check.py) | The checks of a submission file, by a reader written separately from the writer (v2-s5-m2). |
|  | [`kaggle/table.py`](../src/hmrec/kaggle/table.py) | The label-free table of the Kaggle week's predictions (v2-s5-m2; reported, no pass or fail). |
|  | [`kaggle/finish.py`](../src/hmrec/kaggle/finish.py) | The submission part of m2: the two files, their checks, the label-free table (v2-s5-m2). |
|  | [`kaggle/verdict.py`](../src/hmrec/kaggle/verdict.py) | The reading of the two Kaggle scores, by configs/v2/kaggle.yaml, not by judgement (v2-s5-m2). |
|  | [`scripts/v2_kaggle.py`](../scripts/v2_kaggle.py) | CLI for v2-s5-m2: one part of the full-customer run of the Kaggle week (a v2 job). |
|  | [`scripts/v2_kaggle_status.py`](../scripts/v2_kaggle_status.py) | CLI for v2-s5-m2 on the laptop: the walk of the parts from the downloaded records. |
|  | [`scripts/v2_kaggle_verdict.py`](../scripts/v2_kaggle_verdict.py) | *CLI for the reading of the two Kaggle scores, on the laptop (v2-s5-m2; it ran in v2-s5-m4).* |

### The longer candidate list

| | File | What it says of itself |
|---|---|---|
|  | [`depth_followup/__init__.py`](../src/hmrec/depth_followup/__init__.py) | v2-s5-m3: the depth-1,500 follow-up (docs/proposal.md §5.16; configs/v2/depth_followup.yaml). |
|  | [`depth_followup/answers.py`](../src/hmrec/depth_followup/answers.py) | The labels of a week for v2-s5-m3 (docs/proposal.md §5.16): the ONLY module that reads them. |
|  | [`depth_followup/context.py`](../src/hmrec/depth_followup/context.py) | What a job of v2-s5-m3 holds (docs/proposal.md §5.16; configs/v2/depth_followup.yaml). |
|  | [`depth_followup/costs.py`](../src/hmrec/depth_followup/costs.py) | The cost of depth of v2-s5-m3 (docs/proposal.md §5.16; laptop; plain side). |
|  | [`depth_followup/evaluate.py`](../src/hmrec/depth_followup/evaluate.py) | The evaluation of v2-s5-m3 and the comparison of its control check (§5.16; plain side). |
|  | [`depth_followup/job.py`](../src/hmrec/depth_followup/job.py) | The run of one part of v2-s5-m3 (docs/proposal.md §5.16; configs/v2/depth_followup.yaml). |
|  | [`depth_followup/lgb.py`](../src/hmrec/depth_followup/lgb.py) | The LightGBM arm of v2-s5-m3: S2-f1 trained and scored per target and seed (LightGBM side). |
|  | [`depth_followup/plan.py`](../src/hmrec/depth_followup/plan.py) | The walk of v2-s5-m3: which parts have finished and which may run now (§5.16). |
|  | [`depth_followup/prerank.py`](../src/hmrec/depth_followup/prerank.py) | The pre-ranker's models and panels of v2-s5-m3 at the view's depth (§5.16; LightGBM side). |
|  | [`depth_followup/readings.py`](../src/hmrec/depth_followup/readings.py) | The readings and the predictions of v2-s5-m3, applied by the config (docs/proposal.md §5.16). |
|  | [`depth_followup/records.py`](../src/hmrec/depth_followup/records.py) | The tables of v2-s5-m3 (docs/proposal.md §5.16), in {m3's state}/results/. |
|  | [`depth_followup/samples.py`](../src/hmrec/depth_followup/samples.py) | The ranker's samples of v2-s5-m3's panels at 1,500 (docs/proposal.md §5.16). |
|  | [`depth_followup/settings.py`](../src/hmrec/depth_followup/settings.py) | The settings of v2-s5-m3, the depth-1,500 follow-up (docs/proposal.md §5.16). |
|  | [`depth_followup/week.py`](../src/hmrec/depth_followup/week.py) | A week's sources, pre-ranking table and samples at the view's depth (v2-s5-m3; torch, CPU). |
|  | [`depth_followup/wide.py`](../src/hmrec/depth_followup/wide.py) | The ranker's wide table of a panel at the view's depth (v2-s5-m3; torch side, CPU). |
|  | [`scripts/v2_depth.py`](../scripts/v2_depth.py) | CLI for v2-s5-m3, the depth-1,500 follow-up: one part (a v2 job on the CPU). |
|  | [`scripts/v2_depth_status.py`](../scripts/v2_depth_status.py) | CLI for v2-s5-m3 on the laptop: the walk of the parts from the downloaded records. |
|  | [`scripts/v2_depth_costs.py`](../scripts/v2_depth_costs.py) | CLI for v2-s5-m3 on the laptop: the cost of depth from the downloaded records. |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/v2/final_test.yaml`](../configs/v2/final_test.yaml) | Stage 5, v2-s5-m0: the stage-5 path, its rehearsal on V4, and the frozen predictions of T1-T4 (docs/proposal.md §5.14; the user's task and decisions of 2026-12-09, docs/decisions.md). |
|  | [`configs/v2/final_eval.yaml`](../configs/v2/final_eval.yaml) | Stage 5: the one evaluation of T1-T4 (v2-s5-m1), written and rehearsed on V4 in v2-s5-m0 (docs/proposal.md §5.14, §5.15; the user's task and decisions of 2026-12-09, docs/decisions.md). |
|  | [`configs/v2/kaggle.yaml`](../configs/v2/kaggle.yaml) | Stage 5, v2-s5-m2: the full-customer run of the Kaggle week and the two late submissions (docs/proposal.md §5.15; the user's task and decisions of 2026-12-14, docs/decisions.md). |
|  | [`configs/v2/depth_followup.yaml`](../configs/v2/depth_followup.yaml) | Stage 5, v2-s5-m3: the depth-1,500 follow-up (docs/proposal.md §5.16; the user's task and decisions of 2026-12-15, docs/decisions.md, 2026-12-16). |

## The weekly run

A run closes the week that ended and opens the next one. The graph of its tasks is compiled for
Vertex AI Pipelines. Each task is one job, which skips itself when its record is there and writes
that record last. The run computes nothing of the system in a new way: its steps call the code of
the stages, mostly through the path of the final test.

### The graph

| | File | What it says of itself |
|---|---|---|
| ● | [`orchestration/tick.py`](../orchestration/tick.py) | The tick of v2 as a Vertex AI pipeline (v2-s6-m1; docs/mlops_v2.md §4). |
| ● | [`orchestration/compile_request.py`](../orchestration/compile_request.py) | Compile a pipeline of stage 6 into the body of a REST request (v2-s6-m0; docs/mlops_v2.md §3). |
| ● | [`orchestration/drills.py`](../orchestration/drills.py) | What only a drill may ask of a run of the tick (v2-s6-m3; docs/mlops_v2.md §15). |
|  | [`orchestration/tests/test_tick_compile.py`](../orchestration/tests/test_tick_compile.py) | The compile test of the tick's and the probe's pipelines (v2-s6-m1; docs/mlops_v2.md §4). |
|  | [`orchestration/tests/test_drill_compile.py`](../orchestration/tests/test_drill_compile.py) | What only a drill's run may ask of the pipeline (v2-s6-m3, for m4; orchestration/drills.py). |
|  | [`tick_v2/pipelines.py`](../src/hmrec/tick_v2/pipelines.py) | The states a pipeline of stage 6 may run on, from its own config (infra/operate.sh's check). |

### One task, from its start to its record

| | File | What it says of itself |
|---|---|---|
| ● | [`tick_v2/__init__.py`](../src/hmrec/tick_v2/__init__.py) | Stage 6, v2-s6-m1: the weekly tick of v2 as a pipeline of Vertex AI custom jobs. |
| ● | [`scripts/v2_tick.py`](../scripts/v2_tick.py) | CLI for stage 6 (v2-s6-m1): one task of the weekly tick, one of its steps, or the bootstrap. |
| ● | [`tick_v2/settings.py`](../src/hmrec/tick_v2/settings.py) | configs/v2/tick.yaml read into typed settings (docs/mlops_v2.md §4-§10, §14). |
| ● | [`tick_v2/layout.py`](../src/hmrec/tick_v2/layout.py) | Where a tick's files are (docs/mlops_v2.md §6.1, as built in v2-s6-m1). |
| ● | [`tick_v2/guard.py`](../src/hmrec/tick_v2/guard.py) | guard: which tick a run makes, from the pipeline's state alone (docs/mlops_v2.md §6.3, §6.4). |
| ● | [`tick_v2/job.py`](../src/hmrec/tick_v2/job.py) | What one task of the tick does, from its arguments (scripts/v2_tick.py; docs/mlops_v2.md §4.2). |
| ● | [`tick_v2/job_tasks.py`](../src/hmrec/tick_v2/job_tasks.py) | The work of each task of the tick (docs/mlops_v2.md §4.2), as run_unit runs it. |
| ● | [`tick_v2/task.py`](../src/hmrec/tick_v2/task.py) | One unit of a tick: skip it if it is finished, run it, record it last (docs/mlops_v2.md §6.3). |
| ● | [`tick_v2/records.py`](../src/hmrec/tick_v2/records.py) | The tick's records: write-once JSON, a task's record, a failed try's record, the tables. |
| ● | [`tick_v2/stop_signal.py`](../src/hmrec/tick_v2/stop_signal.py) | A task that the platform stops writes down that it was stopped (v2-s6-m3; mlops_v2.md §6.3). |
| ● | [`tick_v2/tries.py`](../src/hmrec/tick_v2/tries.py) | Tries that were killed: found and recorded by the next run's guard (v2-s6-m3, part B4). |
| ● | [`tick_v2/supersede.py`](../src/hmrec/tick_v2/supersede.py) | The supersede command: close an open attempt that new code replaces (docs/mlops_v2.md §6.3). |
| ● | [`tick_v2/bootstrap.py`](../src/hmrec/tick_v2/bootstrap.py) | The bootstrap state: frozen files copied once, each checked by sha256 (docs/mlops_v2.md §6.2). |
| ● | [`tick_v2/inputs.py`](../src/hmrec/tick_v2/inputs.py) | c1-ingest and the tick's inputs view: the anchor by construction (docs/mlops_v2.md §4.5). |
| ● | [`tick_v2/view.py`](../src/hmrec/tick_v2/view.py) | The tick's view of stage 5 m0's context, on an attempt's work state (docs/mlops_v2.md §4.2). |

### Closing the week that ended

| | File | What it says of itself |
|---|---|---|
| ● | [`tick_v2/close.py`](../src/hmrec/tick_v2/close.py) | The close half's evaluation, c2-evaluate (docs/mlops_v2.md §4.2); c3-samples is close_samples. |
| ● | [`tick_v2/close_samples.py`](../src/hmrec/tick_v2/close_samples.py) | c3-samples: the closed week's samples, on the torch side (docs/mlops_v2.md §4.2, §7). |
| ● | [`tick_v2/buyers_view.py`](../src/hmrec/tick_v2/buyers_view.py) | The buyers' view of a closed full-customer week (docs/mlops_v2.md §7; v2-s6-m2). |
| ● | [`tick_v2/answers.py`](../src/hmrec/tick_v2/answers.py) | The closed week's label sets for the close tasks, through stage 6's door (docs/mlops_v2.md §4.2). |
| ● | [`tick_v2/recall_sums.py`](../src/hmrec/tick_v2/recall_sums.py) | The recall sums of a pair set, by the definitions of stage 5's evaluation (v2-s6-m1; v2-s6-m3). |
| ● | [`tick_v2/read_once.py`](../src/hmrec/tick_v2/read_once.py) | Read the files of committed folders once each, several at a time, in order (v2-s6-m3, part B1). |
| ● | [`tick_v2/chain_weeks.py`](../src/hmrec/tick_v2/chain_weeks.py) | The week a chain's checkpoint names itself, and the tick's refusal of another (v2-s6-m5). |
| ● | [`checkpoint_metadata.py`](../src/hmrec/checkpoint_metadata.py) | What a model file says of itself, read without torch and without its tensors (v2-s6-m5). |

### Opening the next week

| | File | What it says of itself |
|---|---|---|
| ● | [`tick_v2/shards.py`](../src/hmrec/tick_v2/shards.py) | The customers and shards of a full-customer tick (docs/mlops_v2.md §5; v2-s6-m2). |
| ● | [`tick_v2/steps_plain.py`](../src/hmrec/tick_v2/steps_plain.py) | The tick's plain steps: o1-base, o4-ready, o5-shard's LightGBM order, o7-decide. |
| ● | [`tick_v2/steps_torch.py`](../src/hmrec/tick_v2/steps_torch.py) | The tick's steps on the torch side (docs/mlops_v2.md §4.2). |
| ● | [`tick_v2/steps_lgb.py`](../src/hmrec/tick_v2/steps_lgb.py) | The tick's steps on the LightGBM side (docs/mlops_v2.md §4.2). |
| ● | [`tick_v2/shards_torch.py`](../src/hmrec/tick_v2/shards_torch.py) | Full-customer mode on the torch side: o1-base, and o5-shard's candidates, week and wide steps. |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/v2/tick.yaml`](../configs/v2/tick.yaml) | Stage 6 (MLOps for v2): the weekly tick as a pipeline (docs/mlops_v2.md §4-§10, §14). |

## Releases and the service

The models, lists and serving files of a week are published together as one release. It is checked
first, and it can be rolled back or withdrawn as a whole. Another command lists what a closed week
no longer needs. The service looks a customer up in the release that a small file, the pointer,
names.

### Making, checking and moving a release

| | File | What it says of itself |
|---|---|---|
| ● | [`tick_v2/publish.py`](../src/hmrec/tick_v2/publish.py) | o8-publish: the checks, the release's manifest, the pointer (docs/mlops_v2.md §8, §9.1, §12.2). |
| ● | [`tick_v2/release.py`](../src/hmrec/tick_v2/release.py) | o8-publish's checks: the consistency checks and the publish checks (docs/mlops_v2.md §8, §12.2). |
| ● | [`tick_v2/publish_full.py`](../src/hmrec/tick_v2/publish_full.py) | o8-publish's checks and manifest fields of a full-customer release (docs/mlops_v2.md §8; m2). |
| ● | [`tick_v2/release_trace.py`](../src/hmrec/tick_v2/release_trace.py) | The release's check that its features come from its checkpoints (v2-s6-m3; mlops_v2.md §8.4). |
| ● | [`tick_v2/serving_form.py`](../src/hmrec/tick_v2/serving_form.py) | o8-publish's serving form of a full-customer release (docs/mlops_v2.md §8.1, §11; v2-s6-m2). |
| ● | [`tick_v2/pointer.py`](../src/hmrec/tick_v2/pointer.py) | Rollback and withdrawal of a release (docs/mlops_v2.md §9.2, §9.3; v2-s6-m2). |
| ● | [`tick_v2/retention.py`](../src/hmrec/tick_v2/retention.py) | Retention of a closed full-customer week (docs/mlops_v2.md §13.1; v2-s6-m2). |
| ● | [`scripts/v2_release.py`](../scripts/v2_release.py) | CLI for stage 6 (v2-s6-m2): roll back or withdraw a release of a pipeline state. |

### The service

| | File | What it says of itself |
|---|---|---|
| ● | [`serving_v2/__init__.py`](../src/hmrec/serving_v2/__init__.py) | The recommendation service of v2 (docs/mlops_v2.md §11; v2-s6-m2): it looks up Top-12 lists. |
| ● | [`serving_v2/app.py`](../src/hmrec/serving_v2/app.py) | The HTTP API of the recommendation service of v2 (docs/mlops_v2.md §11; v2-s6-m2). |
| ● | [`serving_v2/store.py`](../src/hmrec/serving_v2/store.py) | The release the service of v2 holds, and how it follows the pointer (docs/mlops_v2.md §11). |
| ● | [`serving_release.py`](../src/hmrec/serving_release.py) | A release of v2's pipeline as the service loads it (docs/mlops_v2.md §8, §9, §11; v2-s6-m2). |
| ● | [`serving_set.py`](../src/hmrec/serving_set.py) | The serving form of a prediction set: what the recommendation service loads (mlops §9; M14). |
|  | [`tick_v2/service_check.py`](../src/hmrec/tick_v2/service_check.py) | The service of v2's answers against its release (docs/mlops_v2.md §14.2, the last row; m2). |
|  | [`scripts/v2_service_check.py`](../scripts/v2_service_check.py) | CLI for stage 6 (v2-s6-m2): the service of v2's answers against its release (laptop only). |

## Monitoring

A run measures the week it makes and the week that closed. A rule compares a value with the weeks
before it or with a fixed limit, and a value outside is flagged in a table. The more serious cases
also write a line on which the cloud sends an email. The limits of the watched scores were computed
once, from the weeks that the project had kept. MLflow only shows the records.

### What a run measures, and the rules

| | File | What it says of itself |
|---|---|---|
| ● | [`tick_v2/monitoring.py`](../src/hmrec/tick_v2/monitoring.py) | The tick's monitoring rows (docs/mlops_v2.md §12.1, configs/v2/tick_monitoring.yaml). |
| ● | [`tick_v2/job_signals.py`](../src/hmrec/tick_v2/job_signals.py) | The monitoring of a tick, put together for its two tasks (docs/mlops_v2.md §12; v2-s6-m3). |
| ● | [`tick_v2/signals.py`](../src/hmrec/tick_v2/signals.py) | The signals of a full-customer week and the cost flags (docs/mlops_v2.md §12.1; v2-s6-m2). |
| ● | [`tick_v2/rules.py`](../src/hmrec/tick_v2/rules.py) | What a signal raises: configs/v2/tick_monitoring.yaml's rules against its history (v2-s6-m3). |
| ● | [`tick_v2/score_sources.py`](../src/hmrec/tick_v2/score_sources.py) | The score sources as feature producers: what is measured (v2-s6-m3, part D). |
| ● | [`tick_v2/score_signals.py`](../src/hmrec/tick_v2/score_signals.py) | The score sources' signals of a tick (v2-s6-m3, part D; docs/mlops_v2.md §12.4). |
| ● | [`tick_v2/score_limits.py`](../src/hmrec/tick_v2/score_limits.py) | The limits of the score sources' signals: formula, file and judging (v2-s6-m3, part D). |
| ● | [`tick_v2/gains.py`](../src/hmrec/tick_v2/gains.py) | Each score column's share of a ranker's gain, from its model file (v2-s6-m3, part D.4). |
| ● | [`tick_v2/alerts.py`](../src/hmrec/tick_v2/alerts.py) | The tick's four new alert kinds (docs/mlops_v2.md §12.1, §12.6). |
| ● | [`structured_logs.py`](../src/hmrec/structured_logs.py) | Structured log lines: one JSON object per line (docs/v1/mlops.md §9, §10; M14). |

### The limits, from past weeks

| | File | What it says of itself |
|---|---|---|
|  | [`kept_weeks/__init__.py`](../src/hmrec/kept_weeks/__init__.py) | What v2-s6-m3 measures on the weeks the project has kept (docs/mlops_v2.md §12.4, §12.5). |
|  | [`kept_weeks/history_settings.py`](../src/hmrec/kept_weeks/history_settings.py) | The weeks and folders of the score sources' history (configs/v2/score_sources.yaml, history). |
|  | [`kept_weeks/history_context.py`](../src/hmrec/kept_weeks/history_context.py) | What a step of the score sources' history holds (v2-s6-m3, part D; docs/mlops_v2.md §12.4). |
|  | [`kept_weeks/history.py`](../src/hmrec/kept_weeks/history.py) | The history of the score sources' signals: the vectors and the tables (v2-s6-m3, part D). |
|  | [`kept_weeks/history_torch.py`](../src/hmrec/kept_weeks/history_torch.py) | R6's training losses of the kept weeks, from its checkpoints' metadata (v2-s6-m3, part D). |
|  | [`kept_weeks/history_lgb.py`](../src/hmrec/kept_weeks/history_lgb.py) | The score columns' shares of the kept models' gain (v2-s6-m3, part D.4; recorded only). |
|  | [`kept_weeks/losses.py`](../src/hmrec/kept_weeks/losses.py) | The training losses of the chains' updates on the kept weeks (v2-s6-m3, part D). |
|  | [`kept_weeks/limits.py`](../src/hmrec/kept_weeks/limits.py) | The score sources' limits from the committed history (v2-s6-m3, part D; decision 5). |
|  | [`kept_weeks/answers.py`](../src/hmrec/kept_weeks/answers.py) | The label sets the measurements of v2-s6-m3 read: F1-V4 (history) and V4 (the repeats). |
|  | [`kept_weeks/records.py`](../src/hmrec/kept_weeks/records.py) | The records of v2-s6-m3's measurements, in {the job's state}/results/. |
|  | [`scripts/v2_score_history.py`](../scripts/v2_score_history.py) | CLI for v2-s6-m3, part D: the history of the score sources' signals (a v2 job on the CPU). |
|  | [`scripts/v2_score_limits.py`](../scripts/v2_score_limits.py) | CLI for v2-s6-m3, part D, on the laptop: the score sources' limits from their history. |

### The view in MLflow

| | File | What it says of itself |
|---|---|---|
|  | [`tracking/__init__.py`](../src/hmrec/tracking/__init__.py) | The local MLflow view over run manifests and result tables (docs/v1/mlops.md §7.3). |
|  | [`tracking/check.py`](../src/hmrec/tracking/check.py) | Check that every metric in the MLflow store equals the value in its source. |
|  | [`tracking/cloud.py`](../src/hmrec/tracking/cloud.py) | The replay on Cloud Run in the local MLflow view (docs/v1/mlops.md §7.3; M13). |
|  | [`tracking/records.py`](../src/hmrec/tracking/records.py) | Which runs the MLflow view holds, built from result tables and run manifests. |
|  | [`tracking/registry.py`](../src/hmrec/tracking/registry.py) | The model registry of the local MLflow view: a MIRROR of the pipeline's models (mlops §7.3). |
|  | [`tracking/store.py`](../src/hmrec/tracking/store.py) | Writing to and reading from the local MLflow store (docs/v1/mlops.md §7.3). |
|  | [`tracking/v2_releases.py`](../src/hmrec/tracking/v2_releases.py) | v2's releases (stage 6) in the model registry of the local MLflow view (docs/mlops_v2.md §16.1). |
|  | [`tracking/v2_ticks.py`](../src/hmrec/tracking/v2_ticks.py) | v2's weekly ticks (stage 6) in the local MLflow view (docs/mlops_v2.md §16.1, m2). |
|  | [`tracking/view.py`](../src/hmrec/tracking/view.py) | The whole MLflow view of this repository: which runs it holds, sync, check, UI. |
|  | [`scripts/m11_mlflow.py`](../scripts/m11_mlflow.py) | CLI: the local MLflow view over run manifests and result tables (docs/v1/mlops.md §7.3). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/v2/tick_monitoring.yaml`](../configs/v2/tick_monitoring.yaml) | Stage 6 (MLOps for v2): the monitoring rules and the publish checks of a tick (docs/mlops_v2.md §12). |
|  | [`configs/v2/score_sources.yaml`](../configs/v2/score_sources.yaml) | Stage 6 (MLOps for v2), v2-s6-m3: the score sources monitored as feature producers (docs/mlops_v2.md §12.4; the user's task of 2026-12-22, part D and decision 5). |
|  | [`configs/v2/score_source_limits.yaml`](../configs/v2/score_source_limits.yaml) | The limits of the score sources' signals, written ONCE by scripts/v2_score_limits.py from the history tables named below, by the formula of configs/v2/score_sources.yaml. |
|  | [`configs/m11_versioning.yaml`](../configs/m11_versioning.yaml) | M11 (docs/v1/mlops.md §6.3, §7): the bootstrap state of the replay and the local MLflow view. |

## What was shown of the weekly run

These programs tested the weekly run, and no task of a run calls them. The first group compares a
run with the records of the final test and of the Kaggle week, or with another run of the same week.
Two of its files only read finished releases again and time one task. The second group made one
weekly update of the sequence model again, several times and in two ways, and its measurement
decided how the update is made now. The third breaks things on purpose, on copies, and judges what
the run did. The last measured, before the first run, what the orchestrator does and how many
machines the region gives at once. Some of these files are marked all the same: the program that
starts a task can also start a comparison, and the graph of the weekly run takes the environment of
its tasks from the trial's file.

### Is a run equal to the record, or to its repeat?

| | File | What it says of itself |
|---|---|---|
| ● | [`tick_v2/compare.py`](../src/hmrec/tick_v2/compare.py) | The comparisons of m1's acceptance (docs/mlops_v2.md §14.1; configs/v2/tick.yaml, acceptance). |
| ● | [`tick_v2/compare_chains.py`](../src/hmrec/tick_v2/compare_chains.py) | Row 5 of m1's acceptance: the chains' updates on T4 (docs/mlops_v2.md §9.4, §14.1; torch side). |
| ● | [`tick_v2/compare_full.py`](../src/hmrec/tick_v2/compare_full.py) | The comparisons of m2's acceptance (docs/mlops_v2.md §14.2; configs/v2/tick.yaml, acceptance_m2). |
| ● | [`tick_v2/compare_k.py`](../src/hmrec/tick_v2/compare_k.py) | The rule of full-k (v2-s6-m2; configs/v2/tick.yaml, acceptance_m2.full_k; the part full-k2). |
| ● | [`tick_v2/check7.py`](../src/hmrec/tick_v2/check7.py) | The exact check of docs/mlops_v2.md §7, one job after the K tick (v2-s6-m2; torch side). |
| ● | [`tick_v2/compare_check7.py`](../src/hmrec/tick_v2/compare_check7.py) | The check of docs/mlops_v2.md §7 judged again by its corrected rule (v2-s6-m2; full-check7). |
| ● | [`tick_v2/compare_repeat.py`](../src/hmrec/tick_v2/compare_repeat.py) | One week trained twice inside the tick (v2-s6-m3, part C4; docs/mlops_v2.md §12.5; torch side). |
| ● | [`tick_v2/compare_smoke.py`](../src/hmrec/tick_v2/compare_smoke.py) | v2-s6-m5's smoke beside m3's: what only the files in the bucket can say (torch side). |
| ● | [`tick_v2/compare_remade.py`](../src/hmrec/tick_v2/compare_remade.py) | The chains made again after a withdrawn release (docs/mlops_v2.md §9.4, §15 drill 7; torch side). |
| ● | [`tick_v2/read_releases.py`](../src/hmrec/tick_v2/read_releases.py) | m2's two published releases, read with m3's code (v2-s6-m3; docs/mlops_v2.md §8.4). |
| ● | [`tick_v2/move_timing.py`](../src/hmrec/tick_v2/move_timing.py) | c3-samples' move of the buyers' rows, timed at full size (v2-s6-m3, part F; docs/mlops_v2.md §7). |

### The sequence model's update, made again

| | File | What it says of itself |
|---|---|---|
|  | [`kept_weeks/repeats_settings.py`](../src/hmrec/kept_weeks/repeats_settings.py) | The settings of R12's repeats on V4 (v2-s6-m3, part C3; configs/v2/r12_repeats.yaml). |
|  | [`kept_weeks/repeats_job.py`](../src/hmrec/kept_weeks/repeats_job.py) | The parts of R12's repeats and their walk (v2-s6-m3, part C3; configs/v2/r12_repeats.yaml). |
|  | [`kept_weeks/repeats_context.py`](../src/hmrec/kept_weeks/repeats_context.py) | What a job of R12's repeats holds (v2-s6-m3, part C3; configs/v2/r12_repeats.yaml). |
|  | [`kept_weeks/repeats_inputs.py`](../src/hmrec/kept_weeks/repeats_inputs.py) | What a variant of R12's repeats takes from the frozen states (v2-s6-m3, part C3). |
|  | [`kept_weeks/repeats_chain.py`](../src/hmrec/kept_weeks/repeats_chain.py) | R12's update on V3 made again, and the checkpoints compared (v2-s6-m3, part C3). |
|  | [`kept_weeks/repeats_torch.py`](../src/hmrec/kept_weeks/repeats_torch.py) | V4's path for one variant of R12's repeats, the torch side's steps (v2-s6-m3, part C3). |
|  | [`kept_weeks/repeats_lgb.py`](../src/hmrec/kept_weeks/repeats_lgb.py) | V4's path for one variant of R12's repeats, the LightGBM side's steps (v2-s6-m3, part C3). |
|  | [`kept_weeks/repeats_compare.py`](../src/hmrec/kept_weeks/repeats_compare.py) | The control of R12's repeats against V4's record (v2-s6-m3, part C3; control-check). |
|  | [`kept_weeks/repeats_evaluate.py`](../src/hmrec/kept_weeks/repeats_evaluate.py) | What R12's repeats change on V4, and decision 4 (v2-s6-m3, part C3; the part `evaluate`). |
|  | [`scripts/v2_r12_repeats.py`](../scripts/v2_r12_repeats.py) | CLI for v2-s6-m3, part C3: R12's weekly update made again, measured on V4 (v2 jobs). |

### The drills

| | File | What it says of itself |
|---|---|---|
|  | [`drills/__init__.py`](../src/hmrec/drills/__init__.py) | The drills of stage 6 (v2-s6-m4, v2-s6-m5; docs/mlops_v2.md §15), and the rows of m5's smoke. |
|  | [`drills/settings.py`](../src/hmrec/drills/settings.py) | The drills' configs, typed (v2-s6-m4, v2-s6-m5; docs/mlops_v2.md §15). |
|  | [`drills/copies.py`](../src/hmrec/drills/copies.py) | What a drill's copy takes from its source state, and the check and record of the copy (v2-s6-m4). |
|  | [`drills/written.py`](../src/hmrec/drills/written.py) | The objects a drill's tooling writes once, to keys its copy left out (docs/mlops_v2.md §15). |
|  | [`drills/preview.py`](../src/hmrec/drills/preview.py) | guard's answer on a drill state, on this machine, before anything is paid for (v2-s6-m4). |
|  | [`drills/spec.py`](../src/hmrec/drills/spec.py) | What a drill's run changes in the compiled spec of its control (docs/mlops_v2.md §14.4, §15). |
|  | [`drills/watch.py`](../src/hmrec/drills/watch.py) | Drill 5's two series of questions to the drill service (docs/mlops_v2.md §15). |
|  | [`drills/reached.py`](../src/hmrec/drills/reached.py) | What reached the drill service during drill 5's series (v2-s6-m4; docs/mlops_v2.md §15). |
|  | [`drills/scan.py`](../src/hmrec/drills/scan.py) | The scan of the kept R12 checkpoints (drill 9b; docs/mlops_v2.md §15; configs/v2/drills.yaml). |
|  | [`drills/cloud.py`](../src/hmrec/drills/cloud.py) | The two cloud parts of drill 9b (docs/mlops_v2.md §15; scripts/v2_drill_scan.py). |
|  | [`drills/evidence.py`](../src/hmrec/drills/evidence.py) | What a drill left outside its state: its runs, and its alert lines with their incidents. |
|  | [`drills/folders.py`](../src/hmrec/drills/folders.py) | The committed folders of two ticks of one week, side by side (v2-s6-m5; docs/mlops_v2.md §14.4). |
|  | [`drills/case.py`](../src/hmrec/drills/case.py) | What a drill is judged from, and the checks several drills share (docs/mlops_v2.md §15). |
|  | [`drills/judge.py`](../src/hmrec/drills/judge.py) | A drill's acceptance rows (v2-s6-m4; docs/mlops_v2.md §15), and those of m5's smoke (§14.4). |
|  | [`drills/judge_check.py`](../src/hmrec/drills/judge_check.py) | The judge of drill 10 (v2-s6-m5; docs/mlops_v2.md §15.7): a chain's file names another week. |
|  | [`drills/judge_moves.py`](../src/hmrec/drills/judge_moves.py) | The judges of the drills that move the pointer (v2-s6-m4): 5 and 7. |
|  | [`drills/judge_publish.py`](../src/hmrec/drills/judge_publish.py) | The judges of the drills that run ONE task on a finished tick's copy (v2-s6-m4). |
|  | [`drills/judge_smoke.py`](../src/hmrec/drills/judge_smoke.py) | The judge of v2-s6-m5's smoke (docs/mlops_v2.md §14.4; configs/v2/drills_m5.yaml, smoke). |
|  | [`drills/judge_ticks.py`](../src/hmrec/drills/judge_ticks.py) | The judges of the drills that run a tick (v2-s6-m4): 1, 2, 2b, 8 and 9b. |
|  | [`scripts/v2_drill.py`](../scripts/v2_drill.py) | CLI for the drills of stage 6 on the laptop (v2-s6-m4, m5; docs/mlops_v2.md §15; hmrec.drills). |
|  | [`scripts/v2_drill_scan.py`](../scripts/v2_drill_scan.py) | CLI for the two cloud parts of drill 9b (v2-s6-m4; docs/mlops_v2.md §15): v2 jobs on the CPU. |
|  | [`scripts/v2_drill_results.py`](../scripts/v2_drill_results.py) | CLI for what the drills of stage 6 showed (v2-s6-m4, m5; docs/mlops_v2.md §15; hmrec.drills). |

### The trials before the first run

| | File | What it says of itself |
|---|---|---|
| ● | [`orchestration/trial.py`](../orchestration/trial.py) | The pipeline of the orchestrator's trial (v2-s6-m0; docs/mlops_v2.md §17). |
|  | [`orchestration/tests/test_trial_compile.py`](../orchestration/tests/test_trial_compile.py) | The compile test of the trial's pipeline (v2-s6-m0; docs/mlops_v2.md §17, §19). |
|  | [`pipeline_trial/__init__.py`](../src/hmrec/pipeline_trial/__init__.py) | The trial of the orchestrator of stage 6 (v2-s6-m0; docs/mlops_v2.md §17). |
|  | [`pipeline_trial/gpu.py`](../src/hmrec/pipeline_trial/gpu.py) | What the trial's GPU task sees of the GPU (docs/mlops_v2.md §17.1, must-show 2; v2-s6-m0). |
|  | [`pipeline_trial/run.py`](../src/hmrec/pipeline_trial/run.py) | One task of the orchestrator's trial: its context, its dispatch, its output and its log line. |
|  | [`pipeline_trial/settings.py`](../src/hmrec/pipeline_trial/settings.py) | The settings of the orchestrator's trial (configs/v2/orchestrator_trial.yaml; v2-s6-m0). |
|  | [`pipeline_trial/state.py`](../src/hmrec/pipeline_trial/state.py) | The trial's state: markers, attempt records, staging and failed files (v2-s6-m0). |
|  | [`pipeline_trial/tasks.py`](../src/hmrec/pipeline_trial/tasks.py) | The trial's tasks (docs/mlops_v2.md §17.1; v2-s6-m0). |
|  | [`scripts/v2_pipeline_trial.py`](../scripts/v2_pipeline_trial.py) | CLI for v2-s6-m0: one task of the orchestrator's trial (docs/mlops_v2.md §17). |
| ● | [`orchestration/probe.py`](../orchestration/probe.py) | *The pipeline that measures how many CPU machines the region gives a run at once (v2-s6-m1).* |
| ● | [`tick_v2/probe.py`](../src/hmrec/tick_v2/probe.py) | *One job of that measurement, how many CPU machines a run gets at once (v2-s6-m1).* |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/v2/drills.yaml`](../configs/v2/drills.yaml) | The drills of stage 6 (v2-s6-m4; docs/mlops_v2.md §15): what each one copies, writes, runs and must show. |
|  | [`configs/v2/drills_m5.yaml`](../configs/v2/drills_m5.yaml) | v2-s6-m5's smoke and its one drill (docs/mlops_v2.md §14.4, §15.7): what each one runs, copies, writes and must show. |
|  | [`configs/v2/r12_repeats.yaml`](../configs/v2/r12_repeats.yaml) | v2-s6-m3, part C3: R12's weekly update made again, measured on V4 (docs/mlops_v2.md §12.5; the user's task and decision 4 of 2026-12-22, docs/decisions.md). |
|  | [`configs/v2/orchestrator_trial.yaml`](../configs/v2/orchestrator_trial.yaml) | Stage 6, v2-s6-m0: the trial of the orchestrator, Vertex AI Pipelines (docs/mlops_v2.md §17; the user's decision 1 of 2026-12-17). |
|  | [`configs/v2/quota_probe.yaml`](../configs/v2/quota_probe.yaml) | *The jobs that measured how many CPU machines a run gets at once (v2-s6-m1).* |

## Machines, images and jobs

The command that submits a job of v2 sets its device and its number of threads, and each type of
machine has a memory limit. This code reads them, copies the inputs to the machine's own disk, and
makes sure that a job's work runs once. It also writes down what a process ran on and which code it
ran. The benchmarks that decided between CPU and GPU are here too. One of their files,
`gpu_compute/scoring.py`, makes every list that comes from vectors today.

### The runtime of a job

| | File | What it says of itself |
|---|---|---|
| ● | [`v2_runtime.py`](../src/hmrec/v2_runtime.py) | The runtime of v2: thread count, memory line and runtime record of a v2 job. |
| ● | [`threads.py`](../src/hmrec/threads.py) | Set the Polars thread count BEFORE polars is imported. |
| ● | [`memory.py`](../src/hmrec/memory.py) | Measure process memory and its peak (AGENTS.md §4, proposal §1.3). |
| ● | [`local_inputs.py`](../src/hmrec/local_inputs.py) | The inputs of a v2 batch job copied to the machine's local disk (v2-s1-m2, part C). |
| ● | [`job_once.py`](../src/hmrec/job_once.py) | A v2 job's work runs once, also when its container is started again (v2-s1-m2). |

### What a process runs on, and which code

| | File | What it says of itself |
|---|---|---|
| ● | [`git_state.py`](../src/hmrec/git_state.py) | The code state of a run: HEAD commit and whether the working tree differs from it. |
| ● | [`code_tree.py`](../src/hmrec/code_tree.py) | One hash for the code tree of a container image (docs/v1/mlops.md §8.1; decision of 2026-11-22). |
| ● | [`native_libraries.py`](../src/hmrec/native_libraries.py) | Which native numeric libraries (OpenMP runtimes, BLAS) a process has really loaded. |
| ● | [`blas_threads.py`](../src/hmrec/blas_threads.py) | Limit the BLAS that `implicit` calls to one thread during an R5 fit, on Linux only. |
|  | [`platform_fields.py`](../src/hmrec/platform_fields.py) | The platform fields every tolerance-accepted result carries (docs/v1/mlops.md §8.3). |
|  | [`platform_records.py`](../src/hmrec/platform_records.py) | Platform records: which platforms are accepted, and by which thresholds (docs/v1/mlops.md §8.3). |
|  | [`platform_report.py`](../src/hmrec/platform_report.py) | Describe what this process runs on: machine, image, libraries, OpenMP, BLAS, threads. |
|  | [`scripts/code_tree_hash.py`](../scripts/code_tree_hash.py) | CLI: print the hash of the code tree (hmrec.code_tree), one line. |
|  | [`scripts/image_info.py`](../scripts/image_info.py) | CLI for M10: print what this process runs on (docs/v1/mlops.md §8). |

### CPU or GPU

| | File | What it says of itself |
|---|---|---|
| ● | [`gpu_compute/__init__.py`](../src/hmrec/gpu_compute/__init__.py) | The GPU profile and compute optimisation of v2 (v2-s1-m2, docs/proposal.md §5.2, §7.8). |
| ● | [`gpu_compute/settings.py`](../src/hmrec/gpu_compute/settings.py) | configs/v2/gpu_compute.yaml: the device rule and the benchmarks of v2-s1-m2. |
| ● | [`gpu_compute/device.py`](../src/hmrec/gpu_compute/device.py) | The torch device of a v2 process and what CUDA reports (v2-s1-m2; torch side). |
| ● | [`gpu_compute/scoring.py`](../src/hmrec/gpu_compute/scoring.py) | Top-k scoring of user and item vectors with torch, on the CPU or on CUDA (v2-s1-m2). |
|  | [`gpu_compute/rule.py`](../src/hmrec/gpu_compute/rule.py) | The device rule of v2 (the user's decision 4 of 2026-12-02; docs/proposal.md §4). |
|  | [`gpu_compute/devices.py`](../src/hmrec/gpu_compute/devices.py) | The device the rule gives each benchmarked step (v2-s1-m2; docs/proposal.md §4). |
|  | [`gpu_compute/plan.py`](../src/hmrec/gpu_compute/plan.py) | The plan of the benchmark jobs of v2-s1-m2: their steps and output names. |
|  | [`gpu_compute/bench.py`](../src/hmrec/gpu_compute/bench.py) | The benchmark steps of v2-s1-m2, part B (docs/proposal.md §5.2; torch side). |
|  | [`gpu_compute/equivalence.py`](../src/hmrec/gpu_compute/equivalence.py) | The equivalence of a device's result with the CPU's (v2-s1-m2; the device rule). |
|  | [`gpu_compute/compare.py`](../src/hmrec/gpu_compute/compare.py) | The equivalence table of v2-s1-m2: every GPU result against its CPU result. |
|  | [`gpu_compute/inputs_bench.py`](../src/hmrec/gpu_compute/inputs_bench.py) | Part C of v2-s1-m2: reading the inputs through the mount against the local copy. |
|  | [`gpu_compute/records.py`](../src/hmrec/gpu_compute/records.py) | The records of the benchmarks of v2-s1-m2: their tables and their outputs. |
|  | [`gpu_compute/smoke.py`](../src/hmrec/gpu_compute/smoke.py) | The smoke test of a GPU job of v2 (v2-s1-m2, part A; torch side). |
|  | [`gpu_compute/image_check.py`](../src/hmrec/gpu_compute/image_check.py) | The library check of the GPU image (v2-s1-m2; docs/proposal.md §7.8). |
|  | [`scripts/v2_gpu_smoke.py`](../scripts/v2_gpu_smoke.py) | CLI for v2-s1-m2: the smoke test of a GPU job (a v2 job on the GPU profile). |
|  | [`scripts/v2_gpu_bench.py`](../scripts/v2_gpu_bench.py) | CLI for v2-s1-m2: the benchmarks of part B and the inputs measurement of part C. |
|  | [`scripts/v2_gpu_devices.py`](../scripts/v2_gpu_devices.py) | CLI for v2-s1-m2: the device the rule gives each benchmarked step, from the records. |
|  | [`scripts/v2_gpu_image_check.py`](../scripts/v2_gpu_image_check.py) | CLI for v2-s1-m2: the library check of the GPU image, at build time (no GPU needed). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/v2/runtime.yaml`](../configs/v2/runtime.yaml) | The runtime of v2 (docs/proposal.md §7; docs/decisions.md, 2026-12-01). |
|  | [`configs/v2/gpu_compute.yaml`](../configs/v2/gpu_compute.yaml) | The GPU profile and compute optimisation of v2-s1-m2 (docs/proposal.md §5.2, §7.8). |
|  | [`configs/platforms/linux-amd64.yaml`](../configs/platforms/linux-amd64.yaml) | *Platform record: the x86-64 Linux container on Cloud Run (docs/v1/mlops_v1.md §8.3).* |
|  | [`configs/platforms/linux-arm64.yaml`](../configs/platforms/linux-arm64.yaml) | *Platform record: the arm64 Linux container (docs/v1/mlops_v1.md §8.3).* |

## The cloud: set-up, costs and clean-up

The owner of the project runs the set-up. The daily work goes through one script, as an account with
fewer rights. The cost of a job is computed from its run time and a price list, and was compared
with the bill twice. The package of the first comparison also placed the Kaggle scores on the
recorded leaderboard. At the end of the project most of what lay in v2's bucket and in the image
registry was deleted, from committed lists.

### Set-up and operation

| | File | What it says of itself |
|---|---|---|
|  | [`infra/setup.sh`](../infra/setup.sh) | infra/setup.sh: everything the weekly pipeline needs in the cloud project, except the job itself (docs/v1/mlops.md §11, §12; M13). |
|  | [`infra/operate.sh`](../infra/operate.sh) | infra/operate.sh: what the OPERATOR does with the cloud project (docs/v1/mlops.md §6, §9, §12; M13, M14). |
|  | [`infra/teardown.sh`](../infra/teardown.sh) | *What the owner of the project runs to remove what setup.sh and operate.sh created.* |
|  | [`bucket_listing.py`](../src/hmrec/bucket_listing.py) | Listings of the objects of one folder of a bucket: read, compare, record (v2-s1-m1). |
|  | [`scripts/v2_check_inputs_copy.py`](../scripts/v2_check_inputs_copy.py) | CLI for v2: check the copy of the pipeline's inputs in the v2 bucket against the data manifest. |
|  | [`scripts/v2_state_copy.py`](../scripts/v2_state_copy.py) | CLI for v2: check and record a copy of a v2 state, or check a state against its record. |

### Costs, and what the cloud holds

| | File | What it says of itself |
|---|---|---|
| ● | [`cloud_costs.py`](../src/hmrec/cloud_costs.py) | What a cloud run cost, from its run time: a Cloud Run execution (M13) or a v2 job. |
|  | [`scripts/m13_record_execution.py`](../scripts/m13_record_execution.py) | CLI for M13 and M14: append one execution of a Cloud Run job to an executions table. |
|  | [`scripts/v2_record_job.py`](../scripts/v2_record_job.py) | CLI for v2: append one finished Vertex AI custom job to the jobs table of a milestone. |
|  | [`stage5_close/__init__.py`](../src/hmrec/stage5_close/__init__.py) | v2-s5-m4: the Kaggle position, the computed costs against the bill, the bucket's storage. |
|  | [`stage5_close/billing.py`](../src/hmrec/stage5_close/billing.py) | The computed costs of v2 against the bill (v2-s5-m4; docs/proposal.md §5.14). |
|  | [`stage5_close/compare.py`](../src/hmrec/stage5_close/compare.py) | The three comparisons of the bill with the computed costs (v2-s5-m4; see billing.py). |
|  | [`stage5_close/position.py`](../src/hmrec/stage5_close/position.py) | Where a Private score would stand on the final private leaderboard (v2-s5-m4). |
|  | [`stage5_close/records.py`](../src/hmrec/stage5_close/records.py) | The tables of v2-s5-m4, each written once (results/v2_s5_m4/). |
|  | [`stage5_close/settings.py`](../src/hmrec/stage5_close/settings.py) | The settings of v2-s5-m4 (configs/v2/stage5_close.yaml; docs/proposal.md §5.14). |
|  | [`stage5_close/storage.py`](../src/hmrec/stage5_close/storage.py) | The storage of the v2 bucket, state by state (v2-s5-m4; docs/proposal.md §5.14). |
|  | [`scripts/v2_stage5_close.py`](../scripts/v2_stage5_close.py) | CLI for v2-s5-m4 on the laptop: the Kaggle position, the bill, the bucket's states. |
|  | [`stage6_close/__init__.py`](../src/hmrec/stage6_close/__init__.py) | The close of stage 6 (v2-s6-m4): what the cloud holds, a proposed keep set, and the bill. |
|  | [`stage6_close/bill.py`](../src/hmrec/stage6_close/bill.py) | Stage 6's computed cost against the bill (v2-s6-m4, the user's decision 6 of 2026-12-23). |
|  | [`stage6_close/bucket.py`](../src/hmrec/stage6_close/bucket.py) | What the v2 bucket holds, folder by folder, and the proposed keep set (v2-s6-m4). |
|  | [`stage6_close/images.py`](../src/hmrec/stage6_close/images.py) | The images of the registry, which a committed record names, and what runs now (v2-s6-m4). |
|  | [`stage6_close/resources.py`](../src/hmrec/stage6_close/resources.py) | What exists in the cloud beside the bucket and the images (v2-s6-m4). |
|  | [`stage6_close/settings.py`](../src/hmrec/stage6_close/settings.py) | The settings of the lists and the bill of stage 6 (configs/v2/stage6_close.yaml). |
|  | [`scripts/v2_stage6_close.py`](../scripts/v2_stage6_close.py) | CLI for the lists and the bill of stage 6, on the laptop (hmrec.stage6_close). |

### The clean-up

| | File | What it says of itself |
|---|---|---|
|  | [`stage7_cleanup/__init__.py`](../src/hmrec/stage7_cleanup/__init__.py) | The clean-up of the cloud, v2-s7-m0 (docs/proposal.md §5.24, docs/mlops_v2.md §13.6). |
|  | [`stage7_cleanup/after.py`](../src/hmrec/stage7_cleanup/after.py) | The rows of the checks after the deletion, judged from what was read (v2-s7-m0). |
|  | [`stage7_cleanup/deletion.py`](../src/hmrec/stage7_cleanup/deletion.py) | The checks and the record of a deleting run (v2-s7-m0; infra/operate.sh v2-delete-listed). |
|  | [`stage7_cleanup/differences.py`](../src/hmrec/stage7_cleanup/differences.py) | Two listings of the cloud side by side: what is new, gone or changed since a table (v2-s7-m0). |
|  | [`stage7_cleanup/images.py`](../src/hmrec/stage7_cleanup/images.py) | The two lists of images: what stays in the registry and what goes (v2-s7-m0). |
|  | [`stage7_cleanup/judge.py`](../src/hmrec/stage7_cleanup/judge.py) | The checks after the deletion: which committed table each row is judged from (v2-s7-m0). |
|  | [`stage7_cleanup/lists.py`](../src/hmrec/stage7_cleanup/lists.py) | The two lists of objects: what stays in the v2 bucket and what goes (v2-s7-m0). |
|  | [`stage7_cleanup/mirror.py`](../src/hmrec/stage7_cleanup/mirror.py) | The proof that the keep list carries a rollback, on a copy of the state (v2-s7-m0). |
|  | [`stage7_cleanup/records.py`](../src/hmrec/stage7_cleanup/records.py) | The small records of the states that are deleted, against this laptop (v2-s7-m0). |
|  | [`stage7_cleanup/resources.py`](../src/hmrec/stage7_cleanup/resources.py) | The other resources of the cloud: what stays, what goes, and why (v2-s7-m0). |
|  | [`stage7_cleanup/retention.py`](../src/hmrec/stage7_cleanup/retention.py) | Point 9 of the task: what the pipeline's own retention command would delete (v2-s7-m0). |
|  | [`stage7_cleanup/settings.py`](../src/hmrec/stage7_cleanup/settings.py) | The settings of the clean-up (configs/v2/stage7_cleanup.yaml) and the user's word (v2-s7-m0). |
|  | [`stage7_cleanup/steps.py`](../src/hmrec/stage7_cleanup/steps.py) | What the bucket must hold after each step of phase 2 (v2-s7-m0, docs/proposal.md §5.24). |
|  | [`stage7_cleanup/versions.py`](../src/hmrec/stage7_cleanup/versions.py) | One object of the bucket, its soft-deleted versions, and the way back (v2-s7-m0). |
|  | [`scripts/v2_stage7_cleanup.py`](../scripts/v2_stage7_cleanup.py) | CLI for the clean-up of the cloud, on the laptop (v2-s7-m0; hmrec.stage7_cleanup). |
|  | [`infra/delete_images.sh`](../infra/delete_images.sh) | infra/delete_images.sh: delete the container images that the clean-up gives up (v2-s7-m0, docs/mlops_v2.md §13.6). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/v2/cloud.yaml`](../configs/v2/cloud.yaml) | The prices the cost of a v2 job is computed with (docs/proposal.md §7; decision D7 of v2-s1-m0). |
|  | [`configs/m13_cloud.yaml`](../configs/m13_cloud.yaml) | M13 (docs/v1/mlops.md §12): the shape of the Cloud Run job and the prices its cost is computed with. |
|  | [`configs/v2/stage5_close.yaml`](../configs/v2/stage5_close.yaml) | Stage 5, v2-s5-m4: the Kaggle verdict's position, the computed costs against the bill, and the storage of the v2 bucket (docs/proposal.md §5.14; the user's task of 2026-12-17). |
|  | [`configs/v2/stage6_close.yaml`](../configs/v2/stage6_close.yaml) | Stage 6: the lists of what the cloud holds, a proposed keep set, and what the bill of stage 6's days needs (docs/mlops_v2.md §13; the user's task of 2026-12-23, parts C and D). m4 wrote the lists after its drills; m5 writes them again after its smoke and drill 10, by the same commands. |
|  | [`configs/v2/stage7_cleanup.yaml`](../configs/v2/stage7_cleanup.yaml) | The clean-up of the cloud, v2-s7-m0 (docs/proposal.md §5.24, docs/mlops_v2.md §13.6; the user's decisions of 2026-12-25 in docs/decisions.md). |
|  | [`configs/v2/stage7_word.yaml`](../configs/v2/stage7_word.yaml) | The user's word for the clean-up of the cloud (v2-s7-m0; decision 5 of 2026-12-25). |

## Shared tools

Small files that every other part may use. They read v1's configs into typed objects, hold the
paths, read the locks of v1, and write tables and records.

### Settings, records and logs

| | File | What it says of itself |
|---|---|---|
| ● | [`__init__.py`](../src/hmrec/__init__.py) | hmrec: H&M personalized fashion recommendation (see docs/v1/proposal.md). |
| ● | [`config.py`](../src/hmrec/config.py) | Read YAML config files into typed, frozen dataclasses. |
| ● | [`paths.py`](../src/hmrec/paths.py) | Every file path in the project comes from here (AGENTS.md §5). |
| ● | [`locks.py`](../src/hmrec/locks.py) | Read the locked configuration (configs/locks/, proposal §6.5, §8.7 and §11). |
| ● | [`logging_utils.py`](../src/hmrec/logging_utils.py) | One shared logger setup for the whole project (AGENTS.md §6.4). |
| ● | [`csv_records.py`](../src/hmrec/csv_records.py) | Append-only CSV tables for small result records (results/\*.csv). |
| ● | [`run_records.py`](../src/hmrec/run_records.py) | One row per M6 process in results/m6_runs.csv: what ran, how long, how much memory. |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/base.yaml`](../configs/base.yaml) | Global settings shared by every task. |

## The documents

The report, the design document and the front page take each number from a committed file, and their
figures are drawn by script. pandoc makes the report's Word version from its Markdown file. This map
is written by script too.

### Texts with numbers, and figures

| | File | What it says of itself |
|---|---|---|
|  | [`report_v2/__init__.py`](../src/hmrec/report_v2/__init__.py) | The numbers, the texts and the figures of v2's documents (v2-s7-m2, m3). |
|  | [`report_v2/settings.py`](../src/hmrec/report_v2/settings.py) | The declared texts, numbers, sources and figures (configs/v2/final_report.yaml; v2-s7-m2, m3). |
|  | [`report_v2/tables.py`](../src/hmrec/report_v2/tables.py) | Reading one value from a committed table, lock or config (v2-s7-m2). |
|  | [`report_v2/formula.py`](../src/hmrec/report_v2/formula.py) | The formulas of derived numbers: arithmetic over the keys of other numbers (v2-s7-m2). |
|  | [`report_v2/numbers.py`](../src/hmrec/report_v2/numbers.py) | Every declared number, computed from its source (v2-s7-m2). |
|  | [`report_v2/series.py`](../src/hmrec/report_v2/series.py) | Rows of committed tables that a figure draws one by one (v2-s7-m2). |
|  | [`report_v2/formats.py`](../src/hmrec/report_v2/formats.py) | How a number is written in the report and its figures: one form for one kind (v2-s7-m2). |
|  | [`report_v2/text.py`](../src/hmrec/report_v2/text.py) | A text with numbers: its placeholders, its check for typed numbers, its writing (v2-s7-m2, m3). |
|  | [`report_v2/links.py`](../src/hmrec/report_v2/links.py) | The links of a markdown text, as seen from another file (v2-s7-m3). |
|  | [`report_v2/build.py`](../src/hmrec/report_v2/build.py) | The files of the texts: where they lie, and writing them (v2-s7-m2, m3). |
|  | [`report_v2/drawing.py`](../src/hmrec/report_v2/drawing.py) | The look that every figure of the report shares, and its drawing tools (v2-s7-m2). |
|  | [`report_v2/figures.py`](../src/hmrec/report_v2/figures.py) | Drawing the figures of v2's texts, and writing down what they were drawn from (v2-s7-m2). |
|  | [`report_v2/figure_calendar.py`](../src/hmrec/report_v2/figure_calendar.py) | The figure `weeks`: the weeks at the end of the data, and what each was used for (v2-s7-m2). |
|  | [`report_v2/figure_channels.py`](../src/hmrec/report_v2/figure_channels.py) | The figure `channels_alone`: what each of the twelve recall channels finds by itself (v2-s7-m2). |
|  | [`report_v2/figure_cost.py`](../src/hmrec/report_v2/figure_cost.py) | The figure `cost`: the computed cost by stage, and the two bills against it (v2-s7-m2). |
|  | [`report_v2/figure_dcn.py`](../src/hmrec/report_v2/figure_dcn.py) | The figure `dcnv2`: every form of DCNv2 against the LightGBM ranker (v2-s7-m2). |
|  | [`report_v2/figure_dcn_built.py`](../src/hmrec/report_v2/figure_dcn_built.py) | The figure `dcnv2_built`: the locked DCNv2, from its features to one score (v2-s7-m3). |
|  | [`report_v2/figure_depth.py`](../src/hmrec/report_v2/figure_depth.py) | The figure `depth`: what a longer candidate list holds, and what is kept of it (v2-s7-m2). |
|  | [`report_v2/figure_options.py`](../src/hmrec/report_v2/figure_options.py) | The figure `options`: every option of the LightGBM ranker that was tried (v2-s7-m2). |
|  | [`report_v2/figure_predictions.py`](../src/hmrec/report_v2/figure_predictions.py) | The figure `predictions`: the ranges written down before the results, and the results (v2-s7-m2). |
|  | [`report_v2/figure_steps.py`](../src/hmrec/report_v2/figure_steps.py) | The figure `steps`: from v1's ranker to the locked one, step by step (v2-s7-m2). |
|  | [`report_v2/figure_system.py`](../src/hmrec/report_v2/figure_system.py) | The figure `system`: the served system from the candidates to the twelve articles (v2-s7-m2). |
|  | [`report_v2/figure_tick.py`](../src/hmrec/report_v2/figure_tick.py) | The figure `tick`: one weekly run for every customer, task by task (v2-s7-m2). |
|  | [`report_v2/figure_union.py`](../src/hmrec/report_v2/figure_union.py) | The figure `union_gain`: what each channel is worth to the union (v2-s7-m2). |
|  | [`report_v2/figure_week_models.py`](../src/hmrec/report_v2/figure_week_models.py) | The figure `week_models`: one week's models, and the days each learned from (v2-s7-m3). |
|  | [`report_v2/figure_weeks.py`](../src/hmrec/report_v2/figure_weeks.py) | The figure `test_weeks`: v2 against v1, week by week, with the scores below (v2-s7-m2). |
|  | [`report_v2/figure_record.py`](../src/hmrec/report_v2/figure_record.py) | What each figure was drawn from, and whether it still holds (v2-s7-m2). |
|  | [`report_v2/word.py`](../src/hmrec/report_v2/word.py) | The Word version of the final report: the text that pandoc writes it from (v2-s7-m3). |
|  | [`report_v2/word_look.py`](../src/hmrec/report_v2/word_look.py) | How the Word version of the final report looks (v2-s7-m3). |
|  | [`report_v2/word_record.py`](../src/hmrec/report_v2/word_record.py) | What the Word version of the final report was made from, and what is in it (v2-s7-m3). |
|  | [`scripts/v2_final_report.py`](../scripts/v2_final_report.py) | CLI for the texts of v2 whose numbers have a source, on the laptop (hmrec.report_v2; v2-s7-m2). |

### This map

| | File | What it says of itself |
|---|---|---|
|  | [`code_map/__init__.py`](../src/hmrec/code_map/__init__.py) | The map of the code, docs/code_map.md: which file does what (v2-s7-m3). |
|  | [`code_map/settings.py`](../src/hmrec/code_map/settings.py) | The parts of the map, their order and their words (configs/code_map.yaml; v2-s7-m3). |
|  | [`code_map/files.py`](../src/hmrec/code_map/files.py) | The files of the map: which there are, what each says of itself, and what a program imports. |
|  | [`code_map/places.py`](../src/hmrec/code_map/places.py) | Where every file stands in the map: once, in one group of one part (configs/code_map.yaml). |
|  | [`code_map/page.py`](../src/hmrec/code_map/page.py) | The page of the map, written from the config and from the files themselves (v2-s7-m3). |
|  | [`scripts/code_map.py`](../scripts/code_map.py) | CLI for the map of the code, docs/code_map.md, on the laptop (hmrec.code_map; v2-s7-m3). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/v2/final_report.yaml`](../configs/v2/final_report.yaml) | Where every number and figure of v2's texts comes from (v2-s7-m2 and v2-s7-m3; docs/v2/milestone_designs_v2.md §5.26 and §5.27). |
|  | [`configs/v2/final_report_word.yaml`](../configs/v2/final_report_word.yaml) | The Word version of v2's final report, made by `make report-word` (v2-s7-m3; docs/v2/milestone_designs_v2.md §5.27). |
|  | [`configs/code_map.yaml`](../configs/code_map.yaml) | The map of the code, docs/code_map.md (v2-s7-m3; docs/v2/milestone_designs_v2.md §5.27). |

## v1: its experiments and its final evaluation

How v1 was chosen and tested, in the order of its work. It searched its recall channels, made the
candidates of the later weeks, searched its ranker, and evaluated the system once on the test weeks.
Afterwards a neural ranker, DeepFM, was compared with it. None of these experiments is run again.
But v1's weekly pipeline makes its candidates with code of the second group, and trains and scores
its ranker with that of one trial. v2 follows the same selection rule,
`configs/selection_rule.yaml`, with code of its own.

### The search of recall

| | File | What it says of itself |
|---|---|---|
|  | [`hpo/__init__.py`](../src/hmrec/hpo/__init__.py) | HPO: search grids, the §4 selection rule, and the trial runner. |
|  | [`hpo/selection.py`](../src/hmrec/hpo/selection.py) | The §4 selection rule (proposal §4.1-4.2, configs/selection_rule.yaml). |
|  | [`hpo/grid.py`](../src/hmrec/hpo/grid.py) | Read the D-phase grid and order each step's candidates (proposal §4.2-4.3). |
|  | [`hpo/runner.py`](../src/hmrec/hpo/runner.py) | Run the D-phase steps of one recall channel (proposal §4.3-4.4, §5). |
|  | [`hpo/d_phase.py`](../src/hmrec/hpo/d_phase.py) | Glue for the D-phase recall experiments (proposal §5, M2). |
|  | [`hpo/records.py`](../src/hmrec/hpo/records.py) | One trial's result and its row in results/d_phase.csv (proposal §4.4). |
|  | [`hpo/robustness.py`](../src/hmrec/hpo/robustness.py) | Extra-seed runs of the best configurations of one step (reported only, never selects). |
|  | [`hpo/union_precheck.py`](../src/hmrec/hpo/union_precheck.py) | D-phase union pre-check of R1-R5: diagnostics only (proposal §5.7 items 1-3). |
|  | [`hpo/union_check.py`](../src/hmrec/hpo/union_check.py) | M4 union check of the six channels on D1-D4 (proposal §5.7). |
|  | [`hpo/lock_check.py`](../src/hmrec/hpo/lock_check.py) | M5 check: the lock files must reproduce the recorded D-phase scores (proposal §11 M5). |
|  | [`scripts/m0_benchmark_twotower.py`](../scripts/m0_benchmark_twotower.py) | CLI for the Two-Tower speed benchmark: 200 steps on one device (proposal §1.4). |
|  | [`scripts/m2_recall_hpo.py`](../scripts/m2_recall_hpo.py) | CLI for M2: D-phase ablation + HPO of recall channels R1-R5 (proposal §4, §5). |
|  | [`scripts/m2_union_precheck.py`](../scripts/m2_union_precheck.py) | CLI: R1-R5 union pre-check on D1-D4 (diagnostics only, before M4; proposal §5.7 items 1-3). |
|  | [`scripts/m3_build_twotower_data.py`](../scripts/m3_build_twotower_data.py) | CLI for M3: build the Two-Tower training arrays of the base window (proposal §6.1-6.2). |
|  | [`scripts/m3_twotower_base.py`](../scripts/m3_twotower_base.py) | CLI for M3: train the Two-Tower base model (proposal §6.2). |
|  | [`scripts/m4_union_check.py`](../scripts/m4_union_check.py) | CLI for M4: union check of the six channels on D1-D4 (proposal §5.7). |
|  | [`scripts/m5_verify_locks.py`](../scripts/m5_verify_locks.py) | CLI for M5: check that the lock files reproduce the recorded D1 scores (one channel). |

### The candidates of the later weeks

| | File | What it says of itself |
|---|---|---|
|  | [`recall/generate.py`](../src/hmrec/recall/generate.py) | Generate ONE channel's candidates for ONE post-lock fold (M6, proposal §6.6, §7.3). |
|  | [`pipeline.py`](../src/hmrec/pipeline.py) | Run the steps of a fold one after another, each in its OWN Python process (M6). |
|  | [`recall/chain_records.py`](../src/hmrec/recall/chain_records.py) | The record of the locked R6 training chain: results/m6_twotower_chain.csv (proposal §6.6). |
|  | [`scripts/m6_generate_candidates.py`](../scripts/m6_generate_candidates.py) | CLI for M6: generate the locked channels' candidates for one fold (proposal §6.6, §7.3). |
|  | [`scripts/m6_monitor_candidates.py`](../scripts/m6_monitor_candidates.py) | CLI for M6: monitor the generated candidates of one fold (reports only, proposal §6.6). |
|  | [`scripts/m6_run_folds.py`](../scripts/m6_run_folds.py) | CLI for M6: generate and monitor post-lock folds one after another, in time order. |

### The search of the ranker

| | File | What it says of itself |
|---|---|---|
|  | [`hpo/v_phase.py`](../src/hmrec/hpo/v_phase.py) | The Ranker's V phase: grid, selection and the driver (proposal §9.4, §9.5). |
|  | [`hpo/v_trial.py`](../src/hmrec/hpo/v_trial.py) | One Ranker trial of M7: train on 4 weeks, score one V fold, evaluate (proposal §9). |
|  | [`hpo/v_records.py`](../src/hmrec/hpo/v_records.py) | Result records of the Ranker's V phase (proposal §4.4, §9.4). |
|  | [`hpo/v_lock.py`](../src/hmrec/hpo/v_lock.py) | Check configs/locks/ranker.lock.yaml against the recorded V phase (proposal §9.6). |
|  | [`hpo/speed_test.py`](../src/hmrec/hpo/speed_test.py) | The speed test that runs once before the Ranker grid (docs/v1/decisions.md 2026-11-18). |
|  | [`scripts/m7_sample.py`](../scripts/m7_sample.py) | CLI for M7: draw the Ranker's training samples of one fold (proposal §9.1). |
|  | [`scripts/m7_build_dataset.py`](../scripts/m7_build_dataset.py) | CLI for M7: build the binary LightGBM Dataset of one target fold (proposal §1.3, §9.2). |
|  | [`scripts/m7_speed_test.py`](../scripts/m7_speed_test.py) | CLI for M7: the speed test that runs once before the Ranker grid. |
|  | [`scripts/m7_ranker_hpo.py`](../scripts/m7_ranker_hpo.py) | CLI for M7: the Ranker's V phase on V1-V4 (proposal §9.4, §9.5). |
|  | [`scripts/m7_train_eval.py`](../scripts/m7_train_eval.py) | CLI for M7: ONE Ranker trial = one configuration on one V fold (proposal §9.2-9.4). |
|  | [`scripts/m7_rrf_baseline.py`](../scripts/m7_rrf_baseline.py) | CLI for M7: the RRF baseline of one V fold (proposal §9.5). |
|  | [`scripts/checks/check_ranker_eval.py`](../scripts/checks/check_ranker_eval.py) | Independent cross-check of one Ranker trial's evaluation (see README.md). |

### The final evaluation, and what was read from it

| | File | What it says of itself |
|---|---|---|
|  | [`final/__init__.py`](../src/hmrec/final/__init__.py) | The final evaluation on the T folds (M8, proposal §10): rehearsal, formal run, verdict. |
|  | [`final/context.py`](../src/hmrec/final/context.py) | Everything a process of the final evaluation needs: configs, the locked Ranker, paths. |
|  | [`final/gate.py`](../src/hmrec/final/gate.py) | The gate of the formal run (M8): it starts only after a passed rehearsal, and only once. |
|  | [`final/goals.py`](../src/hmrec/final/goals.py) | The verdict on the goals G1-G3 of the final evaluation (proposal §0.1, §10). |
|  | [`final/monitor.py`](../src/hmrec/final/monitor.py) | Recall monitoring of the T folds (M8): the numbers M6 left for the final evaluation. |
|  | [`final/process.py`](../src/hmrec/final/process.py) | One step of the final evaluation in its own process (M8, called by scripts/m8_step.py). |
|  | [`final/rehearsal.py`](../src/hmrec/final/rehearsal.py) | Compare a rehearsal with the recorded M7 results (M8). It must be EXACTLY the same. |
|  | [`final/report.py`](../src/hmrec/final/report.py) | The numbers of the final evaluation and the verdict on G1-G3, from the result tables (M8). |
|  | [`final/run.py`](../src/hmrec/final/run.py) | The driver of the final evaluation (M8): which steps run, in which order, each in a process. |
|  | [`final/trial.py`](../src/hmrec/final/trial.py) | The steps of the final evaluation that train and score (M8): sampling, Dataset, trial, baseline. |
|  | [`scripts/m8_final_eval.py`](../scripts/m8_final_eval.py) | CLI for M8: the final evaluation on T1-T4 with all locked configs (proposal §10). |
|  | [`scripts/m8_step.py`](../scripts/m8_step.py) | CLI for M8: ONE step of the final evaluation for one fold, in its own process. |
|  | [`diagnostics/__init__.py`](../src/hmrec/diagnostics/__init__.py) | Descriptive diagnostics of the final evaluation (after M8): they describe, select nothing. |
|  | [`diagnostics/access.py`](../src/hmrec/diagnostics/access.py) | The gate of the diagnostics' label door: a read of T labels is checked and recorded first. |
|  | [`diagnostics/bootstrap.py`](../src/hmrec/diagnostics/bootstrap.py) | Table D: confidence intervals of the pooled MAP@12 by a cluster bootstrap over customers. |
|  | [`diagnostics/concentration.py`](../src/hmrec/diagnostics/concentration.py) | Table B: how concentrated the purchases of a label week are (results/t_diag_concentration.csv). |
|  | [`diagnostics/context.py`](../src/hmrec/diagnostics/context.py) | What the descriptive diagnostics work with: configs, folds, the identity of the locked Ranker. |
|  | [`diagnostics/decomposition.py`](../src/hmrec/diagnostics/decomposition.py) | Table A: where each fold's MAP@12 comes from (results/t_diag_decomposition.csv). |
|  | [`diagnostics/inputs.py`](../src/hmrec/diagnostics/inputs.py) | Read the saved files the diagnostics describe (IO only; the computing is elsewhere). |
|  | [`diagnostics/query_groups.py`](../src/hmrec/diagnostics/query_groups.py) | Table C: queries grouped by purchase history, and each group's scores. |
|  | [`diagnostics/recorded.py`](../src/hmrec/diagnostics/recorded.py) | The recorded numbers the diagnostics describe, and the check against them. |
|  | [`diagnostics/records.py`](../src/hmrec/diagnostics/records.py) | Shared pieces of the diagnostics' result tables (results/t_diag_\*.csv). |
|  | [`diagnostics/run.py`](../src/hmrec/diagnostics/run.py) | Run the descriptive diagnostics: compute the four tables, then write them. |
|  | [`scripts/m8_diagnostics.py`](../scripts/m8_diagnostics.py) | CLI for the descriptive diagnostics after M8 (AGENTS.md §3.2). |

### DeepFM as another ranker

| | File | What it says of itself |
|---|---|---|
|  | [`deepfm/__init__.py`](../src/hmrec/deepfm/__init__.py) | DeepFM as an alternative ranker (stage 2, M9; proposal §16). Torch side: no LightGBM here. |
|  | [`deepfm/benchmark.py`](../src/hmrec/deepfm/benchmark.py) | The device benchmark of DeepFM and the device rule (proposal §16.2, §16.6). |
|  | [`deepfm/cache.py`](../src/hmrec/deepfm/cache.py) | A disk cache of the encoded DeepFM inputs of one target week (speed only; proposal §16.8). |
|  | [`deepfm/compare.py`](../src/hmrec/deepfm/compare.py) | The arms of the M9 comparison on the V folds, from saved values (report only; §16.8). |
|  | [`deepfm/data.py`](../src/hmrec/deepfm/data.py) | Read what a DeepFM training needs: the M7 sample files and the target week's wide table. |
|  | [`deepfm/extension.py`](../src/hmrec/deepfm/extension.py) | The input-representation extension of the M9 study on V1-V4 (proposal §16.10). |
|  | [`deepfm/inputs.py`](../src/hmrec/deepfm/inputs.py) | Turn the 71 feature columns into DeepFM inputs (proposal §16.2, §16.3). |
|  | [`deepfm/loss.py`](../src/hmrec/deepfm/loss.py) | The two training losses of DeepFM (proposal §16.2, §16.3). |
|  | [`deepfm/model.py`](../src/hmrec/deepfm/model.py) | The DeepFM model (proposal §16.2, §16.3). |
|  | [`deepfm/process.py`](../src/hmrec/deepfm/process.py) | What a DeepFM process does around its one job: configs, code state, result rows. |
|  | [`deepfm/records.py`](../src/hmrec/deepfm/records.py) | The result tables of the DeepFM study and the recorded reference scores (proposal §16.4). |
|  | [`deepfm/rescore.py`](../src/hmrec/deepfm/rescore.py) | Score a finished trial's target week again and compare with what the trial saved (§16.10). |
|  | [`deepfm/score.py`](../src/hmrec/deepfm/score.py) | Score candidates with a DeepFM model and keep the Top-K of every query (proposal §16.1). |
|  | [`deepfm/study.py`](../src/hmrec/deepfm/study.py) | The DeepFM part of the M9 study on V1-V4: its rules, applied to recorded rows (proposal §16.8). |
|  | [`deepfm/study_run.py`](../src/hmrec/deepfm/study_run.py) | Run the DeepFM part of the M9 study and record what its rules decided (proposal §16.8). |
|  | [`deepfm/train.py`](../src/hmrec/deepfm/train.py) | Train a DeepFM model for a number of epochs (proposal §16.2, §16.3). |
|  | [`deepfm/trial.py`](../src/hmrec/deepfm/trial.py) | One DeepFM training with its evaluation: a configuration, a seed, one V fold (proposal §16). |
|  | [`hpo/lgb_arms.py`](../src/hmrec/hpo/lgb_arms.py) | The two LightGBM arms of the M9 comparison: one training on one V fold (proposal §16.8). |
|  | [`hpo/lgb_arms_run.py`](../src/hmrec/hpo/lgb_arms_run.py) | Run the trainings of the two LightGBM arms of M9 in order (proposal §16.8). |
|  | [`hpo/lgb_arm_records.py`](../src/hmrec/hpo/lgb_arm_records.py) | Result tables of the two LightGBM arms of the M9 comparison (proposal §16.8). |
|  | [`t_eval/__init__.py`](../src/hmrec/t_eval/__init__.py) | The single evaluation of the DeepFM configuration chosen on V, on T1-T4 (proposal §16.12). |
|  | [`t_eval/compare.py`](../src/hmrec/t_eval/compare.py) | The chosen DeepFM configuration next to the M8 record on T1-T4 (report only; §16.12). |
|  | [`t_eval/gate.py`](../src/hmrec/t_eval/gate.py) | The gate of the M9 evaluation on T1-T4: no T label before a passed rehearsal and a record. |
|  | [`t_eval/plan.py`](../src/hmrec/t_eval/plan.py) | What the M9 evaluation on T1-T4 trains, on which folds, from which files (proposal §16.12). |
|  | [`t_eval/rehearsal.py`](../src/hmrec/t_eval/rehearsal.py) | Compare a rehearsal of the M9 evaluation with the V4 records of the configuration (§16.12). |
|  | [`t_eval/run.py`](../src/hmrec/t_eval/run.py) | Run the trainings of the M9 evaluation on T1-T4 in order (proposal §16.12). |
|  | [`t_eval/trial.py`](../src/hmrec/t_eval/trial.py) | One DeepFM training of the M9 evaluation on T1-T4 (proposal §16.12). Torch side. |
|  | [`scripts/m9_deepfm_benchmark.py`](../scripts/m9_deepfm_benchmark.py) | CLI for M9: the DeepFM device benchmark on ONE device (proposal §16.6). |
|  | [`scripts/m9_deepfm_compare.py`](../scripts/m9_deepfm_compare.py) | CLI for M9: compare the four arms of the 2x2 study on V1-V4 (report only; proposal §16.8). |
|  | [`scripts/m9_deepfm_extension.py`](../scripts/m9_deepfm_extension.py) | CLI for M9: train the runs of the input-representation extension on V1-V4 (proposal §16.10). |
|  | [`scripts/m9_deepfm_rescore.py`](../scripts/m9_deepfm_rescore.py) | CLI for M9: check that the current scoring code reproduces a finished trial (proposal §16.10). |
|  | [`scripts/m9_deepfm_study.py`](../scripts/m9_deepfm_study.py) | CLI for M9: run the DeepFM part of the study on V1-V4 up to a stage (proposal §16.8). |
|  | [`scripts/m9_deepfm_trial.py`](../scripts/m9_deepfm_trial.py) | CLI for M9: ONE DeepFM training with its evaluations (proposal §16). |
|  | [`scripts/m9_lgb_comparison.py`](../scripts/m9_lgb_comparison.py) | CLI for M9: run the two LightGBM arms of the 2x2 comparison on V1-V4 (proposal §16.8). |
|  | [`scripts/m9_lgb_trial.py`](../scripts/m9_lgb_trial.py) | CLI for M9: ONE training of a LightGBM arm on one V fold (proposal §16.8). |
|  | [`scripts/m9_t_compare.py`](../scripts/m9_t_compare.py) | CLI for M9: the chosen DeepFM configuration next to the M8 record on T1-T4 (§16.12). |
|  | [`scripts/m9_t_eval.py`](../scripts/m9_t_eval.py) | CLI for M9: the single evaluation on T1-T4 of the DeepFM configuration chosen on V (§16.12). |
|  | [`scripts/m9_t_trial.py`](../scripts/m9_t_trial.py) | CLI for M9: ONE training of the evaluation on T1-T4 (proposal §16.12). |
|  | [`scripts/checks/check_deepfm_eval.py`](../scripts/checks/check_deepfm_eval.py) | Independent cross-check of one DeepFM trial's evaluation (see README.md). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/hpo/d_phase.yaml`](../configs/hpo/d_phase.yaml) | D-phase experiments of R1-R5 (proposal §5), read by hmrec.hpo.grid.load_phase_grid. |
|  | [`configs/m4_union_check.yaml`](../configs/m4_union_check.yaml) | M4 union check of the six channels on D1-D4 (proposal §5.7). |
|  | [`configs/m6_candidates.yaml`](../configs/m6_candidates.yaml) | Candidate generation for F1-T4 with the locked recall configuration (M6, proposal §6.6). |
|  | [`configs/hpo/v_phase.yaml`](../configs/hpo/v_phase.yaml) | V-phase experiments of the Ranker (proposal §9.4, §9.5), read by hmrec.hpo.v_phase. |
|  | [`configs/m8_final.yaml`](../configs/m8_final.yaml) | The final evaluation on T1-T4 (M8, proposal §10). |
|  | [`configs/m8_diagnostics.yaml`](../configs/m8_diagnostics.yaml) | Descriptive diagnostics of the final evaluation (after M8). |
|  | [`configs/deepfm.yaml`](../configs/deepfm.yaml) | DeepFM as an alternative ranker (stage 2, M9; proposal §16). |
|  | [`configs/hpo/deepfm.yaml`](../configs/hpo/deepfm.yaml) | The rules of the M9 study (stage 2; proposal §16.8). |
|  | [`configs/hpo/deepfm_extension.yaml`](../configs/hpo/deepfm_extension.yaml) | Stage 2, step 3 (M9): the input-representation extension on V1-V4 (proposal §16.10). |
|  | [`configs/m9_t_eval.yaml`](../configs/m9_t_eval.yaml) | Stage 2, step 4 (M9): the single evaluation on T1-T4 (proposal §16.12). |

## v1: its weekly pipeline and its service

v1 runs a week as steps of one container on Cloud Run. Before that, one week was computed in a
container and compared with the laptop's records. A first version of the service looks up the lists.
Its demo is still in the cloud as it was. The code has since learned to run a week on v2's machines,
which is how v1 was measured again beside v2.

### One run, step by step

| | File | What it says of itself |
|---|---|---|
|  | [`weekly/__init__.py`](../src/hmrec/weekly/__init__.py) | The weekly pipeline of stage 3 (M12; docs/v1/mlops.md §6): a tick closes a week and opens one. |
|  | [`weekly/calendar.py`](../src/hmrec/weekly/calendar.py) | Which week an anchor date is, for the weekly pipeline (docs/v1/mlops.md §6.3). |
|  | [`weekly/driver.py`](../src/hmrec/weekly/driver.py) | The driver of one tick: every step in its own process, in order (docs/v1/mlops.md §6). |
|  | [`weekly/steps.py`](../src/hmrec/weekly/steps.py) | The steps of one tick of the weekly pipeline, in the order they run (docs/v1/mlops.md §6.1). |
|  | [`weekly/run_step.py`](../src/hmrec/weekly/run_step.py) | Run ONE step of a tick in this process (called by scripts/m12_step.py). |
|  | [`weekly/context.py`](../src/hmrec/weekly/context.py) | What every step process of a tick starts and ends with (docs/v1/mlops.md §6.1). |
|  | [`weekly/storage.py`](../src/hmrec/weekly/storage.py) | The storage interface of the weekly pipeline's state (docs/v1/mlops.md §6.4, §7.2). |
|  | [`weekly/state.py`](../src/hmrec/weekly/state.py) | What the state says about a week: closed, published, the current pointer (mlops §6.4). |
|  | [`weekly/data_steps.py`](../src/hmrec/weekly/data_steps.py) | The data steps of a tick: C1 ingest, the query list, the labels of a closed week. |
|  | [`weekly/recall_steps.py`](../src/hmrec/weekly/recall_steps.py) | The recall steps of a tick: O1 (the six channels) and C4 (the R6 fine-tune). Torch side. |
|  | [`weekly/feature_steps.py`](../src/hmrec/weekly/feature_steps.py) | The feature steps of a tick: O2 for a week (`eval`) or shard by shard (`serve`). |
|  | [`weekly/ranker_steps.py`](../src/hmrec/weekly/ranker_steps.py) | The Ranker steps of a tick: C2 evaluate, C3 sample, O3 dataset and train, O4 score. |
|  | [`weekly/shards.py`](../src/hmrec/weekly/shards.py) | Shards of customers in `serve` mode (docs/v1/mlops.md §6.2, §8.4). |
|  | [`weekly/shard_recall.py`](../src/hmrec/weekly/shard_recall.py) | Recall in `serve` mode: fit every channel ONCE, then write candidates shard by shard. |
|  | [`weekly/shard_features.py`](../src/hmrec/weekly/shard_features.py) | The wide feature table in `serve` mode: shared tables once, then one shard per process. |
|  | [`weekly/outputs.py`](../src/hmrec/weekly/outputs.py) | What a tick puts out: the checked Top-K, the output signals, the prediction set (O4, O5). |
|  | [`weekly/serving_build.py`](../src/hmrec/weekly/serving_build.py) | Build the serving form of a prediction set (docs/v1/mlops.md §9; M14). |
|  | [`weekly/rollback.py`](../src/hmrec/weekly/rollback.py) | Roll back: point `current` at another published prediction set (docs/v1/mlops.md §9, §11; M14). |
|  | [`weekly/history.py`](../src/hmrec/weekly/history.py) | Where the monitoring rules get their numbers from: the state and the bootstrap tables. |
|  | [`weekly/monitoring.py`](../src/hmrec/weekly/monitoring.py) | The monitoring rules of the weekly pipeline (docs/v1/mlops.md §10). |
|  | [`weekly/replay_compare.py`](../src/hmrec/weekly/replay_compare.py) | Compare the weeks the replay closed with their stage-1 records (docs/v1/mlops.md §6.3, §8.3). |
|  | [`weekly/volume_check.py`](../src/hmrec/weekly/volume_check.py) | Check that a folder behaves as the weekly pipeline needs (docs/v1/mlops.md §8.4, M13). |
|  | [`run_manifest.py`](../src/hmrec/run_manifest.py) | The run manifest: the record one tick of the weekly pipeline writes (docs/v1/mlops.md §6.1 O6). |
|  | [`bootstrap_state.py`](../src/hmrec/bootstrap_state.py) | The bootstrap state: what the first tick of the replay starts from (docs/v1/mlops.md §6.3). |
|  | [`scripts/weekly.py`](../scripts/weekly.py) | CLI: one tick of the weekly pipeline (docs/v1/mlops.md §6). |
|  | [`scripts/m11_bootstrap_state.py`](../scripts/m11_bootstrap_state.py) | CLI: build the bootstrap state of the replay, data/bootstrap/ (docs/v1/mlops.md §6.3). |
|  | [`scripts/m12_step.py`](../scripts/m12_step.py) | CLI: ONE step of a tick of the weekly pipeline, in its own process (docs/v1/mlops.md §6.1). |
|  | [`scripts/m12_replay_compare.py`](../scripts/m12_replay_compare.py) | CLI: compare the weeks the replay closed with their stage-1 records (docs/v1/mlops.md §8.3). |
|  | [`scripts/m13_volume_check.py`](../scripts/m13_volume_check.py) | CLI for M13: what this process runs on, and whether the state folder behaves as needed. |

### One week in a container, against the laptop

| | File | What it says of itself |
|---|---|---|
|  | [`calibration/__init__.py`](../src/hmrec/calibration/__init__.py) | M10 calibration: one week in a Linux container, compared with the stage-1 records. |
|  | [`calibration/compare.py`](../src/hmrec/calibration/compare.py) | How a container result is compared with a stage-1 record (docs/v1/mlops.md §18.5). |
|  | [`calibration/context.py`](../src/hmrec/calibration/context.py) | What every calibration process starts and ends with (docs/v1/mlops.md §18.2). |
|  | [`calibration/feature_items.py`](../src/hmrec/calibration/feature_items.py) | Calibration item E, first process: the wide table from the container's own candidates. |
|  | [`calibration/r6_repeatability.py`](../src/hmrec/calibration/r6_repeatability.py) | The R6 fine-tuning repeatability reproducer (M10 part 3; torch side). |
|  | [`calibration/ranker_items.py`](../src/hmrec/calibration/ranker_items.py) | Calibration item D: LightGBM training and evaluation in the container (LightGBM side). |
|  | [`calibration/recall_items.py`](../src/hmrec/calibration/recall_items.py) | Calibration items A, B, C1, C2 and the union: recall in the container (torch side). |
|  | [`calibration/records.py`](../src/hmrec/calibration/records.py) | The result tables of the M10 calibration (results/m10_calibration/\*.csv). |
|  | [`calibration/references.py`](../src/hmrec/calibration/references.py) | The stage-1 records a calibration compares with, and the check of its inputs. |
|  | [`calibration/repeat.py`](../src/hmrec/calibration/repeat.py) | Repeatability: are two container runs of an item the same, bit for bit. |
|  | [`calibration/run.py`](../src/hmrec/calibration/run.py) | Run ONE calibration item in this process (the entry of scripts/m10_calibrate.py). |
|  | [`scripts/m10_calibrate.py`](../scripts/m10_calibrate.py) | CLI for M10: run ONE calibration item of week V4 in a container (docs/v1/mlops.md §8.3). |
|  | [`scripts/m10_r6_repeatability.py`](../scripts/m10_r6_repeatability.py) | CLI: check whether an R6 fine-tune is repeatable on this platform (M10 part 3). |

### The service

| | File | What it says of itself |
|---|---|---|
|  | [`serving/__init__.py`](../src/hmrec/serving/__init__.py) | The recommendation service (docs/v1/mlops.md §9; M14): it looks up precomputed Top-12 lists. |
|  | [`serving/app.py`](../src/hmrec/serving/app.py) | The HTTP API of the recommendation service (docs/v1/mlops.md §9; M14). |
|  | [`serving/store.py`](../src/hmrec/serving/store.py) | The prediction set the service holds, and how it follows the `current` pointer (mlops §9). |
|  | [`service_check.py`](../src/hmrec/service_check.py) | What the recommendation service SHOULD answer, derived without its serving form (M14). |
|  | [`service_probe.py`](../src/hmrec/service_probe.py) | Measure the recommendation service with synthetic requests (docs/v1/mlops.md §9; M14). |
|  | [`scripts/m14_serving_set.py`](../scripts/m14_serving_set.py) | CLI: build the serving form of a prediction set that is already published (mlops §9; M14). |
|  | [`scripts/m14_rollback.py`](../scripts/m14_rollback.py) | CLI: point `current` at another published prediction set (docs/v1/mlops.md §9, §11; M14). |
|  | [`scripts/m14_probe_service.py`](../scripts/m14_probe_service.py) | CLI for M14: measure the recommendation service with synthetic requests (mlops §9). |

**Configs**

| | File | What it says of itself |
|---|---|---|
|  | [`configs/m12_pipeline.yaml`](../configs/m12_pipeline.yaml) | M12 (docs/v1/mlops.md §6): the weekly pipeline and its replay. |
|  | [`configs/m12_monitoring.yaml`](../configs/m12_monitoring.yaml) | M12: the monitoring rules of the weekly pipeline (docs/v1/mlops.md §10). |
|  | [`configs/m10_calibration.yaml`](../configs/m10_calibration.yaml) | M10 calibration: week V4 in a Linux container, compared with the stage-1 records (docs/v1/mlops.md §8.3 and §18). |
|  | [`configs/m10_r6_repeatability.yaml`](../configs/m10_r6_repeatability.yaml) | The R6 fine-tuning repeatability reproducer (M10 part 3; docs/v1/decisions.md 2026-11-22). |

## What builds and checks the code

| File | What it does |
|---|---|
| [`Makefile`](../Makefile) | The usual commands for the laptop, for the environment, the tests, the images and the documents. |
| [`pyproject.toml`](../pyproject.toml) | The packages of the project. Their exact versions are in `uv.lock`. |
| [`orchestration/pyproject.toml`](../orchestration/pyproject.toml) | The packages of the orchestration, a project of its own. |
| [`Dockerfile`](../Dockerfile) | The image of every job, with PyTorch for the CPU or for the GPU. |
| [`Dockerfile.serving-v2`](../Dockerfile.serving-v2) | The small image of v2's service. |
| [`Dockerfile.serving`](../Dockerfile.serving) | The small image of v1's service. |
| [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | Builds the image on every push and runs lint and the tests inside it. The checks of the orchestration run beside it. |
| [`.github/workflows/image.yml`](../.github/workflows/image.yml) | Builds and pushes the images of the cloud jobs and of v2's service, on a tag that begins with `image-` or by hand. |
| [`.github/workflows/deploy.yml`](../.github/workflows/deploy.yml) | Builds and deploys v1's job and service, on every tag that begins with `v` or with `deploy-`. |
| [`.githooks/pre-commit`](../.githooks/pre-commit) | Runs the tests on private names and buckets, and refuses the commit if one fails. `make install-hooks` switches it on. |

## The tests

They are in `tests/unit/`, and a few that run a whole path are in `tests/integration/`. They are
not listed here one by one. Most test files are named after the module they test, or begin with the
name of its package. A few packages have a short form there: `test_feature_`, `test_diag_`,
`test_twotower_`. Files that begin with a prefix of `tests/suite_sides.py` run in a process of
their own, with LightGBM and without PyTorch. So most tests of v2's LightGBM code begin with
`test_ranker_`, whatever their package.

These tests hold a rule for more than one package:

| Test | The rule it holds |
|---|---|
| [`tests/unit/test_infra_rules.py`](../tests/unit/test_infra_rules.py) | No tracked file holds a private name of the cloud project, on a machine that knows these names. The cloud's scripts and workflows keep their rules. |
| [`tests/unit/test_versioning_rules.py`](../tests/unit/test_versioning_rules.py) | No address of a bucket stands in the code, and each tool stays in its own group of packages. |
| [`tests/unit/test_asof.py`](../tests/unit/test_asof.py) | Only one file asks for the purchases of a predicted week. |
| [`tests/unit/test_m7_code_rules.py`](../tests/unit/test_m7_code_rules.py) | v1's ranker code never loads PyTorch. |
| [`tests/unit/test_locks_match_records.py`](../tests/unit/test_locks_match_records.py) | v1's recall locks say what its recorded results decided. |
| [`tests/unit/test_code_tree.py`](../tests/unit/test_code_tree.py) | The hash of an image's code covers everything that enters the image, except the results. |
| [`tests/unit/test_document_references.py`](../tests/unit/test_document_references.py) | Every file that a document links to and every section that it cites exists. Links to the web are not opened. |
| [`tests/unit/test_report_v2_files.py`](../tests/unit/test_report_v2_files.py) | Every number and figure of the report, the design document and the README is what the committed records say. |
| [`tests/unit/test_code_map.py`](../tests/unit/test_code_map.py) | Every code file stands in this map, once, with its own line. |
