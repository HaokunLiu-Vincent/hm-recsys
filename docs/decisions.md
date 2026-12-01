# Decision log (v2)

**Append-only; history is not modified.** Each entry: date, decision, reason. This is the log of v2; the log of v1 is `docs/v1/decisions.md`, closed on 2026-12-01.

---

## 2026-12-01 v2 starts: its scope and its stage design

- **Decision**: v2 is a project of its own on the same repository. It builds a cascade of recall, pre-ranking and ranking with DCNv2 as the main ranker (`docs/proposal.md` §1). All training and analysis run in the cloud; code is edited and smoke-tested locally. v2 has its own bucket with a copy of the v1 inputs, its own runtime settings and its own lock files. v1's code paths, lock files, platform records and result tables are not modified.
- **Stage design** (`docs/proposal.md` §3): each stage is selected on four rolling weeks of its own and then locked. Recall on D1–D4, the pre-ranker on F1–F4 (it keeps the top 300 of every query), the ranker on V1–V4, and the final test on T1–T4, run once, with the v1 configuration and the RRF baseline next to it. The rules of `docs/proposal.md` §4 hold for every stage.
- **Reason**: v1 is finished (tag `v0.3`). Building v2 next to it, with lock files and records of its own, leaves every record of v1 valid and makes each v2 result comparable with a v1 record that nothing in v2 can change.

## 2026-12-01 Walk-forward truncation of the ranker's panels instead of cross-fitting by customer halves

- **Decision**: to predict week w, the ranker is trained on the top-300 panels of the four weeks before w. Each panel was truncated by a pre-ranker trained only on the four weeks before that panel. A week's panel is written once and never truncated again. Cross-fitting by customer halves (a pre-ranker trained on one half of a week's customers truncates the other half) is not used.
- **Reason**: the customers of one week share that week's shifts in demand, so folds made of customers are not independent with respect to time: a pre-ranker trained on one half has seen that week's demand through the other half. Only a pre-ranker that saw no label of week w truncates week w the way serving does.
- **Known and accepted**: the pre-ranker that predicts F1 is trained on weeks the recall was selected on, and the ranker that predicts V1 on panels of weeks the pre-ranker was selected on.

## 2026-12-01 The primary statistic of a selection

- **Decision**: every stage is selected by the query-weighted pooled score over its four weeks, the primary aggregation of `configs/selection_rule.yaml` (`primary: query_weighted`). The weekly mean and the per-week scores are reported next to it and are not used to select. The rule's condition "strictly better in at least 3 of the 4 weeks" stays.
- **Reason**: it is the statistic v1 selected with, so a v2 selection and a v1 record are read the same way; the per-week condition keeps one week from deciding a selection alone.

## 2026-12-01 T1–T4 is read once, for the final test; one Kaggle late submission

- **Decision**: the labels of T1–T4 are read once in v2, by the final test (milestone v2-s5-m0), with everything locked. One Kaggle late submission is made (v2-s5-m1).
- **Reason**: T1–T4 is used data. v1 read its labels on five occasions in stages 1 and 2 (`docs/v1/final_report.md` §7.2 item 5) and again in the two replays of stage 3 (`docs/v1/final_report.md` §11.12 item 2), and some design choices of v2 come from diagnostics of those weeks. The report of v2 says so. The Kaggle submission is the only number on data nobody has looked at.

## 2026-12-01 The document layout of v2 (v2-s0-m0)

- **Decision**: the v1 documents are a closed archive under `docs/v1/`: `proposal.md`, `mlops.md` (with the stage-3 designs as §17 and the M10 calibration plan as §18), `final_report.md` and `decisions.md`, whose last entry closes it and resolves the Chinese titles the lock files quote; the Chinese archive of that log is deleted (it remains at tag `v0.3`). `docs/` holds the four documents of v2: `proposal.md` (the design), `decisions.md` (this log), `status.md` (where v2 stands) and `final_report.md` (the report), and an index, `docs/README.md`.
- **How old references are read**: inside a frozen v1 file and inside an entry of the v1 decision log, a path `docs/X.md` means `docs/v1/X.md`; in code that existed at tag `v0.3`, a reference without a path ("proposal §N", "mlops §N") means the v1 document; code and comments written for v2 give the full path (`docs/proposal.md` §N). `AGENTS.md` states the rule.
- **Maintenance**: at the end of every milestone `docs/status.md` is rewritten, `docs/proposal.md` is brought up to date, and `docs/final_report.md` gets the results that exist, from result tables only.
- **Reason**: v2 is a project of its own. Keeping its four documents apart from the archive leaves the v1 documents as they were when their results were made, and gives each v2 document one job.

## 2026-12-01 v2-s1-m0: all training and analysis in the cloud; the v2 bucket with a copy of the inputs; one BigQuery dataset

- **Decision** (the user's, D1, D2, D5–D8 of the task of v2-s1-m0):
  - **Runner**: a v2 job is a Vertex AI custom training job: the pipeline image from a digest, on a named machine type, with a time limit. The pipeline stays a container that only reads and writes files and takes its roots from the environment; no module under `src/` imports a cloud SDK. Jobs go through `infra/operate.sh` as the operator account.
  - **Storage**: v2 has a private bucket of its own in the region of the project (uniform bucket-level access, public access prevention enforced). It holds a copy of the inputs prefix of the stage-3 bucket (`data/processed/`, `data/bootstrap/`, `artifacts/features/category_codes.json`), made once bucket to bucket by the operator and checked against `configs/data_manifest.json`, and everything v2 writes (`states/<name>/`, `scratch/<name>/`). The runtime account of v2 jobs may read, create and delete objects of the v2 bucket and write log entries, and has no permission on the stage-3 bucket. After the copy, nothing of v2 reads or writes the stage-3 bucket; its state prefix and its `dvc/` prefix are not copied.
  - **Analysis**: one private BigQuery dataset in the same region, whose tables are external tables over parquet files of the v2 bucket. Colab Enterprise is set up by the owner in the console; no notebook and no notebook output goes into the repository.
  - **Cost records** as in M13: `configs/v2/cloud.yaml` with the prices of the pricing page and the date they were read, and one row per job in a result table, whose cost is computed (run time × price) and says so.
  - **Every job**: an explicit time limit, no automatic retry or restart, labels that name the milestone, no Spot VM in this milestone.
- **What the operator may do in addition** (`infra/setup.sh` section 10): create, get, list and cancel custom jobs (a custom role with these four permissions: the predefined roles that hold them reach every resource of Vertex AI), attach the runtime account of v2 jobs to a job, read and write objects of the v2 bucket, run BigQuery jobs in the project, and create and read the tables of the one dataset. No Google-managed service agent gets a grant: the documentation of Vertex AI custom training requires none for an image and an account of the same project.
- **Known and accepted**: a custom job submitted without a service account runs as the project's Vertex AI Custom Code Service Agent, which reaches every bucket of the project; `infra/operate.sh v2-submit` always names the runtime account of v2 jobs, and a test checks it.
- **Reason**: all training and analysis of v2 run in the cloud (`docs/proposal.md` §1). Keeping its data and its records apart from the stage-3 bucket leaves the demo of stage 3 and its records as they are.

## 2026-12-01 v2-s1-m0: threads and the v2 runtime

- **Decision** (the user's, D3): a v2 job uses all CPUs of its machine; the 6 threads of v1 were a limit of the laptop, not a rule of v2.
  - The setting lives in the environment and is read in one place, `hmrec.v2_runtime.read_v2_runtime`: `HMREC_V2_THREADS` (a number, or `all`: the logical CPUs the process may use), `HMREC_V2_MACHINE_TYPE` and `HMREC_IMAGE_DIGEST`. The numbers are in `configs/v2/runtime.yaml`.
  - The thread count reaches Polars (`hmrec.threads`) and, through the tick's base config, torch, implicit and LightGBM. Without the setting every code path behaves as before; `configs/base.yaml` is not changed (the label gate of M8 protects it).
  - A v2 run gets the Ranker configuration through a new entry, `hmrec.ranker.v2_entry`: the hyperparameters of the v1 lock, the configuration id and the lock-file hashes checked with the strict entry's own functions, the LightGBM version of the lock, the thread count of the v2 runtime; outputs only below a v2 state root. `load_locked_ranker`, `load_locked_ranker_for_platform`, the lock files and the platform records are not modified.
  - The Linux settings stay: one BLAS thread of scipy during an R5 fit and the deterministic R6 fine-tune.
  - The memory line of one process is a runtime setting too: **planned** 25 GB on `c4-highcpu-16` (32 GB) and 38 GB on `c4-highcpu-24` (48 GB), about 80% of the machine's memory rounded down. It acts where the 12 GB line acts today: a step of the weekly pipeline above it stops; elsewhere it is a warning line.
- **Reason**: the machines of the cloud have more CPUs than the laptop; one setting read in one place keeps every library on the same count, and a new entry leaves the two entries of v1 and their records exactly as they are.

## 2026-12-01 v2-s1-m0: runtime records and one fixed machine type and thread count

- **Decision** (the user's, D4): v2 does not use `configs/platforms/`. Every v2 run records its machine type, logical CPUs, thread count and image digest (in each `step.json`, in one row per tick of `{state}/results/v2_runtime.csv`, in the record of a Ranker model). The machine type and the thread count are chosen once by the user, after the measurements of v2-s1-m0, and then stay fixed; v2 compares runs of the same machine type and thread count only. As a sanity check, the v1 configuration under the v2 runtime is compared with the stage-1 record by the thresholds of `docs/v1/mlops.md` §8.3 (`scripts/m12_replay_compare.py --v2`, threshold 0.01 in `configs/v2/runtime.yaml`); a quantity outside 1.0% is reported with what is known about its cause, nothing is changed to make it pass, and the user decides.
- **Reason**: results differ slightly with the thread count, so a comparison between two settings would mix the effect of the change with the effect of the threads.

## 2026-12-01 The selection rule of v2 in full

- **Decision** (the user's, D9): every stage of v2 uses `configs/selection_rule.yaml` in full: the query-weighted pooled score as the primary statistic, a minimum relative improvement of 1%, strictly better in at least 3 of the 4 weeks, and the simpler or cheaper candidate on a tie. This closes the open question of `docs/status.md` of 2026-12-01; the entry "The primary statistic of a selection" above named only the primary statistic and the 3-of-4 condition.
- **Reason**: it is the rule v1 selected with, committed before any score was seen; using all of it keeps a v2 selection and a v1 record comparable and keeps a change that is too small to matter from being adopted.

## 2026-12-01 The two-tower channel of v2: the weekly fine-tune chain of v1; the sliding-window challenger is not run

- **Decision** (the user's, D10): v2 keeps v1's base model of R6 with a weekly fine-tune. The challenger "a fixed sliding window trained from scratch every week" is not run; milestone m4 of stage s2 is removed and the union selection and channel lock becomes s2-m4 (`docs/proposal.md` §5).
- **Stated limit** (`docs/proposal.md` §8): the chain is validated only over the 16 weeks of this project. The v1 records show the Recall@100 of R6 rising from 14.52% (F1) to 16.01% (V4) and 20.46% (T4) (`docs/v1/final_report.md` §6.2), the training loss of the 11 fine-tunes F1–T3 between 5.503 and 5.575 (`results/m6_twotower_chain.csv`), and the mean of `tt_dot` falling from 0.441 to 0.379 from F to T (`docs/v1/decisions.md`, 2026-11-18). This says nothing about a year of weekly updates; a long-running system would retrain the base on a sliding window at intervals and continue the chain from the new base. The drift of the score scale is handled in v2 by normalising upstream scores within a query.
- **Reason**: the user's decision of 2026-12-01. The chain is the one v1 measured and locked (`configs/locks/twotower.lock.yaml`), so v2 starts its recall stage from a known channel.

## 2026-12-01 v2-s1-m0: two corrections of `infra/setup.sh` after its first run

- **Decision**:
  - The operator's role on the v2 dataset (`roles/bigquery.dataEditor`, as decided above) is given by a GRANT statement of BigQuery's data control language (`GRANT ... ON SCHEMA`), run as a query in the dataset's location and only when the dataset's access list does not hold it yet. The command `bq add-iam-policy-binding --dataset` stopped the first run of `setup.sh` at its last step: Google answered that the feature requires allowlisting.
  - Enabling the Compute Engine API creates the Compute Engine default service account, and Google usually gives it the Editor role on the project. `setup.sh` removes that binding when it exists and says so when it does not; the account itself stays, and `teardown.sh` does not give the role back.
  - Consequence for Colab Enterprise (set up by the owner, see the first entry of 2026-12-01 above): a runtime uses end-user credentials, the default of a runtime template. No service account is created for notebooks.
- **Reason**: the first is the documented way to grant a role on one dataset without allowlisting; the role and its scope are unchanged. The second keeps the rule of `setup.sh` that no identity holds Owner or Editor: nothing of v1 or v2 runs as that account.

## 2026-12-01 v2-s1-m0: the CI run of the tag `image-v2-s1-m0` failed on a test of this milestone

- **What failed**: the workflow `ci`, started by the push of the tag `image-v2-s1-m0` (commit `0c13042`), stopped in the step "Tests inside the image, torch side": 1 failed, 1,463 passed. The LightGBM side passed (403), and so did the workflow `image` for the same tag. The failed test was `tests/unit/test_weekly_v2_runtime.py::test_a_step_of_a_v2_tick_records_its_runtime_and_a_step_of_stage_3_does_not`, with `FileNotFoundError: code tree entry 'src' not found under /tmp/pytest-of-hmrec/.../repo`. No `ci` run exists for the same commit on a branch: the branch was not pushed.
- **Cause**: a defect of this branch, in the test, not in the code it tests and not in the workflow (`ci.yml` runs the same steps for a branch and a tag). The test builds a step record in a temporary workspace. On the laptop the platform fields of that record hold "not an image" for the code tree. Inside an image they hold the verified hash of the image's code tree under the project root, and the temporary workspace is not that code. Locally the test passed; with `HMREC_IMAGE_GIT_COMMIT` set it fails the same way. In a v2 job the project root is the image's own code, so the record is right there.
- **Fix**: the test file replaces the record of a step with fixed platform fields, as `tests/unit/test_weekly_context.py` does; the platform fields are tested on their own. Every test of the file now runs twice, once as the process is and once with `HMREC_IMAGE_GIT_COMMIT` set, so a reader that needs the image's code tree fails on the laptop too.
- **Consequence**: the image built from `0c13042` comes from a commit whose CI failed, and its code tree holds the faulty test. Phase 2 uses an image of the fixed commit, built by a new tag `image-v2-s1-m0-2`; the image of `0c13042` is not used.
