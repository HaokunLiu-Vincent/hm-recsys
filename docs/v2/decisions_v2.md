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

## 2026-12-02 v2-s1-m0: the measurements of phase 2 (the copy, the smoke test, the benchmark on `c4-highcpu-16`, BigQuery)

What was measured in the cloud on 2026-12-01 (UTC); the user chooses the machine type and the thread count from it (`docs/proposal.md` §6, §7.4). Nothing was chosen, tuned or changed because of a result.

- **The image**: the tag `image-v2-s1-m0-2` on commit `0e890b1`; its `ci` run passed (lint, 1,470 tests of the torch side and 403 of the LightGBM side in the linux/amd64 image) and its `image` run pushed the digest `sha256:5ab2516baa4ae5eab1a09abb3fafed53322b8019b38aa0201233bbcc85c257e7`. Every job of phase 2 ran this digest.
- **The copy of the inputs**: 35 objects, 2,433,485,884 bytes, 0 differences from `configs/data_manifest.json` in size and md5 (`results/v2_s1_m0/inputs_copy.csv`); the smoke test read all 35 files through the mount, and every sha256 equals the manifest (`results/v2_s1_m0/smoke_test_log.txt`).
- **The prices** (`configs/v2/cloud.yaml`, read on 2026-12-02): the training table of the Vertex AI pricing page lists no C4 machine type in any region, although the documentation of custom training lists the c4 machine types for us-central1. The prices written are the page's C4 prices of its prediction table in us-central1 (0.7824784 and 1.1737176 USD per hour); for the 39 machine types both tables list there, the two prices differ by at most 0.7%. Every cost of phase 2 is computed with them and is an estimate, not the bill; the boot disk is not in it.
- **The smoke test** (one job on `c4-highcpu-16`, `scripts/m13_volume_check.py --megabytes 1024 --hash-inputs` behind a one-line command that also printed the uid, the mount and a check of the stage-3 bucket):
  - the process runs as uid 1000; Vertex AI mounts `/gcs` with `allow_other`, and every file operation the pipeline uses passed on a state root below the v2 bucket (11 checks, 0 failed). Renaming a folder is refused (`Errno 24`), a reported check, as on Cloud Run: the pipeline renames no folder on a mounted bucket;
  - the stage-3 bucket: a listing and a read through the mount both failed (input/output error), and the Storage permission test gave the job none of `storage.objects.get`, `.list`, `.create`, `.delete` on it, against all four on the v2 bucket. Writing was shown by the permission test, not by an attempted write, so that nothing could reach the demo bucket;
  - **the container's CPU quota is 13 on a machine of 16 vCPUs**: the process sees 16 logical CPUs and may use all 16 (its affinity mask, which is what `HMREC_V2_THREADS=all` reads), but its cgroup quota is 13 CPUs. The memory limit of the container is 27.98 GiB (the machine's memory as the process sees it: 31.34 GiB); the planned memory line of 25 GB lies below it;
  - the first job waited 506 s for its machine; the next four waited 12 to 14 s.
- **The benchmark**: V1 and then V2 (which closes V1) in a state of its own, on `c4-highcpu-16` with 16 and with 8 threads (`results/v2_s1_m0/bench-c4h16-t16/`, `bench-c4h16-t8/`; the jobs in `results/v2_s1_m0/jobs.csv`). Job run times: V1 788 s and V2 938 s with 16 threads; V1 847 s and V2 1,030 s with 8. Highest true peak of one step process: 6.11 GB. The thread count changed the LightGBM steps most (O4_score 89.8 s against 111.3 s in V1; O3_train 177.0 s against 241.9 s in V2) and made the R6 fine-tune slower with 16 threads (120.0 s against 104.7 s), which fits 16 threads on a quota of 13 CPUs.
- **`c4-highcpu-24` was not measured**: its V1 job was refused at creation, HTTP 429 `RESOURCE_EXHAUSTED`, "The following quota metrics exceed quota limits: aiplatform.googleapis.com/custom_model_training_c4_cpus" (the user's quota of C4 training CPUs in the region was 21, a raise to 48 pending). Two requests were sent: the output of the first was cut by the command that sent it, so it was sent once more with its full output; neither created a job.
- **BLAS**: no step was found whose time is dominated by numpy or scipy BLAS. The BLAS products of the pipeline are the scoring products of R5 and R6 (`user_vectors @ item_vectors.T`, all CPUs in every setting) and the small products of two history features in O2. On synthetic arrays of the shapes of one scoring chunk, timed on the laptop, the product took 0.12 s (R5) and 0.20 s (R6), the single-threaded `np.partition` and `np.nonzero` after it 2.5 s and 2.6 s. Steps that did not change with the thread count are held by single-threaded numpy (R5, R6), `scipy.sparse` (R4), Python loops (part of O2) or reading and writing the mounted bucket (C1).
- **The sanity check of D4** (`scripts/m12_replay_compare.py --v2 --without-candidates`, threshold 1.0%): V1 of both settings is inside on every acceptance quantity. The recall of R1–R4 and R6 equals the stage-1 record; R5 differs by 0.011% and the union by 0.005%; MAP@12 by 0.015% (16 threads) and 0.012% (8 threads). Both structural checks pass. Only the labels of V1 and V2 were read (`label_access.csv` of each state); no T label.
- **The code-tree check of a real v2 step record**: all 58 step records of the two states carry the image commit `0e890b1` and the code-tree hash `03d80a2bf80db29476df53e7912a7c73f715aa38e43b8d95eba4eaca7ae59f08`, which a step records only after `hmrec.git_state` verified it inside the image; the same hash was computed on the laptop from the tree of `0e890b1`. This is the path the test of the failed CI run did not cover (the entry before).
- **BigQuery** (`results/v2_s1_m0/bigquery_checks.csv`): the row counts of the external tables over the processed transactions, articles and customers equal `data/processed/metadata.json` (31,788,324; 105,542; 1,371,980; 0 bytes processed). One grouped count over the V1 wide table of the 16-thread state, the candidates of each channel, equals the tick's own records (`feature_stats.csv` and the six recall steps; 1,210,856,064 bytes). A missing rank is NaN in the parquet files, not NULL: the first try of that count, without a NaN filter, counted every row and is recorded as such.
- **Cost**: five jobs, 0.7964 USD computed from their run times (the sum of `cost_usd` of `jobs.csv`); 0.9177 USD if the time from the creation of each job is counted too. The cap of the milestone was 15 USD.

## 2026-12-02 v2-s1-m0: phase 2 accepted; the machine type of v2 jobs is `c4-highcpu-16`, provisionally

- **Decision** (the user's): phase 2 of v2-s1-m0 is accepted, and no further benchmark runs in this milestone. v2 jobs run on `c4-highcpu-16`, as a provisional choice. The workload of v2 (more candidates per query, new features, DCNv2) will differ from the v1 tick measured in phase 2, so the machine type is reviewed when a stage's workload is known. `c4-highcpu-24` is not measured; it stays a planned machine type of `configs/v2/runtime.yaml`, which is not changed.
- **The order of a new image** (the user's rule from now on): push the branch, wait until its `ci` run passes, and only then push an image tag. Until now an image tag was the first push of a commit (`image-v2-s1-m0` on `0c13042` and `image-v2-s1-m0-2` on `0e890b1`; the entry "the CI run of the tag `image-v2-s1-m0` failed" of 2026-12-01 says what that cost).
- **Reason**: `c4-highcpu-16` is the one machine type that was measured. A tick of the v1 configuration took 788 s to 1,030 s there, with a highest true peak of 6.11 GB for one step process against a line of 25 GB (`docs/final_report.md` §3.1). A machine chosen for that tick need not fit the workload of a later stage.

## 2026-12-02 v2-s1-m0: one comparison, one machine type and thread count (replaces "chosen once, then fixed")

- **Decision** (the user's): all runs of one comparison use the same machine type and thread count, and every record names them. This replaces the rule that the machine type and the thread count are chosen once for the whole of v2 and then stay fixed (the entry "runtime records and one fixed machine type and thread count" of 2026-12-01; `docs/proposal.md` §4, §6 and §7.4 are rewritten). The runtime records of that entry stay as they are, with two more columns (the next entry).
- **Reason**: the two settings measured in phase 2 hardly differ on the acceptance quantities, set against the 1% that a selection requires (`min_relative_improvement: 0.01` of `configs/selection_rule.yaml`). On V1, each of them is within 0.015% of the stage-1 record (the largest: MAP@12 with 16 threads; `comparison.csv` of the two states in `results/v2_s1_m0/`). Between the two settings, the recall of every channel and of the union is equal, and MAP@12 differs by 0.0036%. That last number is derived from the two `comparison.csv`: 0.030107659927623542 with 16 threads and 0.030108735740832514 with 8 threads, the difference divided by the 8-thread value. Fixing one setting for all of v2 would forbid a later change of machine type that a stage's workload may need, for a difference far below what a selection can see. Keeping one setting within a comparison keeps that small difference out of every comparison.

## 2026-12-02 v2-s1-m0: the default thread count is the container's CPU quota

- **Decision** (the user's): the default thread count of the v2 runtime, the setting `HMREC_V2_THREADS=all`, becomes the container's CPU quota instead of the CPUs in the process's affinity mask (`hmrec.v2_runtime.default_thread_count`).
  - The quota is read from cgroup v2 (`/sys/fs/cgroup/cpu.max`) or, where that file does not exist, from the cgroup v1 files (`cpu.cfs_quota_us` and `cpu.cfs_period_us` in `cpu/` or `cpu,cpuacct/`). The thread count is its floor; without a quota it is the affinity count.
  - A number in `HMREC_V2_THREADS` still overrides the default, also above the quota, up to the affinity count (as before).
  - Two cases the user's decision does not name, decided in the code and open to the user's review: a quota above the affinity count gives the affinity count, because a process runs on no more CPUs than its mask holds, and the record says the count came from the affinity mask; a quota below one CPU stops the process and asks for a number, because no thread count fits it.
- **Records**: the runtime record of a v2 run gets two columns, `cpu_quota` (the quota in CPUs, or `none`) and `thread_source` (`HMREC_V2_THREADS`, `cgroup v2 cpu.max`, `cgroup v1 cpu.cfs_quota_us` or `affinity mask`). They are in the `step.json` of every step, in `{state}/results/v2_runtime.csv` and in the record of a Ranker model.
  - The header of `v2_runtime.csv` changes with them, and `hmrec.csv_records.append_row` refuses a file with another header. So the two states of phase 2 (`states/bench-c4h16-t16`, `states/bench-c4h16-t8`) take no further tick: they are finished records, and a later run uses a state of its own.
  - Their copies in `results/v2_s1_m0/` keep their header.
- **Not changed**: v1's code paths, lock files and platform records. `hmrec.platform_report` (v1, `make image-info`) keeps its own reader of `cpu.max`. `infra/operate.sh` still requires `--threads`: `all` is the default count, a number overrides it.
- **No new image in this milestone**: the image of v2-s1-m1 carries the change, and its runs show the timings with the new default. The ticks of phase 2 ran 16 and 8 threads, given as numbers, so no measured record would have changed. On `c4-highcpu-16` the default now gives 13 threads (the quota measured there).
- **Reason**: phase 2 measured a quota of 13 CPUs in a container whose affinity mask holds 16 (`results/v2_s1_m0/smoke_test_log.txt`). With `all`, 16 threads would run on 13 CPUs of time. With 16 threads the R6 fine-tune and R5 were slower than with 8, which fits 16 threads on a quota of 13 but was not measured further (`docs/final_report.md` §3.1). The quota is the number of CPUs the container may use.

## 2026-12-02 v2-s1-m1 starts: the reference repository, stage 2, R6, snapshot fields, recall reporting

- **The milestone** (the user's): v2-s1-m1, "v1 baseline and recall diagnosis on the v2 runtime", on branch `v2-s1-m1-baseline-diagnosis`. It replaces m1 and m2 of stage 1 in `docs/proposal.md` §5. Part A runs the v1 configuration in the weekly pipeline on V1–V4; part B generates the six v1 channels on D1–D4 at maximum cutoffs; part C writes the diagnosis tables of D1–D4. Cost cap 10 USD.
- **Decision 1, the reference repository** (the user's). `../hm_recsys_v2`, a sibling folder of this repository on the user's machine, is an abandoned research copy of this project, forked from `v0.2`. It holds code and tests for the recall channels R7–R12, a slice evaluator, a D-week recall evaluator, light and heavy feature tiers, a pre-ranker, DCNv2, and the tables of a pilot. It is a code source and a design reference only:
  - read-only: nothing in it is run, modified or committed;
  - none of its result tables is copied into this repository or used to select anything; a document that mentions a pilot finding says that the pilot selected on V weeks and is design evidence only;
  - where its protocol differs from `docs/proposal.md` (the weekly-mean statistic, cross-fitting, COLD-MLP, R6 retraining), `docs/proposal.md` governs;
  - code taken from it enters as v2 code under this repository's rules (layering, tests, a poison-row test for anything that reads transactions), and the decision entry names the reference commit and the files taken.
  The rule is in `AGENTS.md` §13.
- **Decision 2, stage 2** (the user's): it ports R7–R12 from the reference repository and selects their variants, the cutoffs and the inclusion of every channel on D1–D4; all six are candidates. `docs/proposal.md` §5 says this without detail.
- **Decision 3, R6** (the user's): R6 is not retrained. v2 uses v1's base and chain checkpoints as they are; the base saw only purchases before D1, and its settings were selected on D1–D4 in v1. v2 selects only R6's cutoff and its pool.
- **Decision 4, snapshot fields** (the user's): the customer fields `fn`, `active`, `club_member_status` and `fashion_news_frequency` are values at export time. The feature tables v2 builds for its pre-ranker and ranker exclude them. R6 keeps the two it uses (`club_member_status`, `fashion_news_frequency`, `hmrec.recall.twotower.data.build_customer_profiles`), stated as a limit in `docs/proposal.md` §8. The v1 comparison keeps v1's 71 features unchanged.
- **Decision 5, recall reporting** (the user's): a recall selection of v2 reports, next to the union recall at an equal candidate budget, the Recall@300 of an RRF order (k = 60 over the channels' ranks), the zero-hit share, the candidates per query, and the slices of part C.
- **Reason**: the user's decisions of 2026-12-02. The reference repository holds code v2 needs, but its pilot selected on V weeks and its protocol is not v2's, so it enters as code only, under v2's rules.

## 2026-12-02 v2-s1-m1 phase 1: the design of parts A, B and C

No cloud action in phase 1. What was decided in the code, open to the user's review:

- **Code taken from the reference repository**, commit `1de8da3cf8034ecc3638b2070bd463e5417cded1` (read, not run):
  - `src/hmrec/eval/slices.py` → `src/hmrec/eval/slices.py`. Taken with the same definitions and boundaries: `user_slices_from_recency`, `user_history_slices`, `article_freshness_slices` and the label-pair check. Changed: the window lengths are required arguments (their values are in `configs/v2/recall_diagnosis.yaml`). Not taken: `article_freshness_by_article`, `label_recall_by_slice`, `query_metrics_by_slice` and their checks (the measurement is per query in `hmrec.recall_diagnosis.measure`). New: `pool_membership_classes`, `history_relation_classes`.
  - `tests/unit/test_slices.py` → `tests/unit/test_slices.py`: the four tests of the taken functions (poison rows, the inclusive boundary, invalid recency, conflicting recency and duplicate labels), adapted to the explicit windows; new tests with poison rows for the two new classifications.
  - `src/hmrec/eval/phase1.py` → `src/hmrec/recall_diagnosis/measure.py`: the method of `Scenario`, `_read_chunk`, `_measure` and `measure_fold` (each channel file read once per chunk of whole queries, the pairs deduplicated with one rank column per channel, every scenario applied to the ranks). Changed: the per-query hit and candidate counts and the per-label hit flags are kept instead of per-chunk sums, so a pooled value is the query-weighted mean of `configs/selection_rule.yaml`, summed with `math.fsum` over all queries as `hmrec.eval.metrics` does; the weekly mean is reported only (`docs/proposal.md` §3 governs, not the reference's weekly-mean statistic); D weeks only, labels through `hmrec.eval.d_week_labels`; a label is found by sorted 64-bit keys instead of a join. New: the RRF order and its Recall@top, the overlap counts. Not taken: the scenario builder, the result writer, the V mode, the fold gate and the candidate records of the reference (their roles are taken by `configs/v2/recall_diagnosis.yaml`, `hmrec.recall_diagnosis.records` and the step records of part B).
  - The pilot's maximum cutoffs (`configs/v2_phase1.yaml` of the reference) are the starting point of the maximum cutoffs below; no result table of the reference is used.
- **Maximum cutoffs** (`configs/v2/recall_diagnosis.yaml`, fixed before any candidate exists): R1 200, R2 100, R3 100, R4 400, R5 400, R6 500. The pilot's R2 50 and R3 50 are raised to 100: both are soft quotas (never padded), so only customers with longer lists get more rows, and v1's R3 quota (50) equals the pilot's maximum, so a depth curve of R3 beyond v1's quota needs a larger maximum. v1's records of the D phase show mean list lengths of 16.2 to 16.6 for R2 at 30 and 23.8 to 24.6 for R3 at 50 (`results/d_phase.csv` trial `f562d598b0d6`, `results/m4_trials.csv` trial `06025cc3d129`, `diagnostics_json`).
- **Depth ladders and union profiles**: every ladder holds v1's locked quota and ends at the maximum. The profiles are v1's quotas (from the lock files), `deeper_1` (150, 50, 75, 200, 200, 200), `deeper_2` (200, 100, 100, 300, 300, 300) and `max_cutoffs`, nested.
- **Part B, the batch path** (`hmrec.recall_diagnosis.generate`, `scripts/v2_recall_generate.py`): one v2 job, every (D week, step) in its own process: the query list (`hmrec.data.queries.build_fold_queries`, label sets dropped, the read recorded first), then R1–R6 from v1's lock files with only the quota changed. A file is written below `recall/.staging/<run>/`, moved into place, and then its record (sha256, rows, runtime, true peak) is written last; a step with a record is skipped, a file without one stops the run. A step above the memory line of the runtime is recorded and then stops the run. Lock files are read, never modified.
- **Quotas are rank prefixes** (proved on tiny data in `tests/unit/test_recall_diagnosis_generate.py`, and on the real data by the prefix check below): R1–R4 order every scored article and then cut, so the prefix at k IS the run at quota k. R5 and R6 first select articles by a float32 matrix product at the cutoff (`hmrec.recall.vector_scoring`), so in a near-tie at place k a run at quota k can keep another article than the k-th by stored score. The unit test found such a case (two articles with stored scores 0.9999964 and 0.9999963 at place 3). The prefix keeps the article with the higher stored score, and at most the last item of a list differs.
- **The prefix check against v1's D-week record** (`scripts/v2_recall_prefix_check.py`, on the laptop from the downloaded tables): the recall of each channel at its locked quota and the union recall at v1's quotas, D1–D4 and pooled, against `results/m4_union_check_r3_active_pool.csv` (v1's record of the locked configuration, R3 limited to A(a)), with the sanity threshold of `docs/proposal.md` §7.4 (1.0%); the zero-hit share and the candidates per query are reported. Each row says whether the value is exact.
- **R6's models of the D weeks** (from v1's records: `configs/locks/twotower.lock.yaml`, `docs/v1/proposal.md` §6.4 and `docs/v1/decisions.md`, 2026-11-17, "Definition of the Two-Tower training chain"): D1 was predicted by the locked base model (`epoch_4.pt`, already in the inputs' bootstrap folder), D2 by `chain/835ef201ee4d/D1.pt`, D3 by `D2.pt` and D4 by `D3.pt`. v1's lock records the sha256 of only the base model and `D4.pt` (`f1_start`), so the manifest `configs/v2/r6_chain_manifest.json` was computed from this machine's three files (35,172,845 bytes each, 105,518,535 in all). The `D4.pt` of the same folder has the sha256 the lock records, and the prefix check compares R6's recall on D2–D4 with v1's record.
- **The upload** goes to `inputs/v1_r6_chain/835ef201ee4d/` through `infra/operate.sh v2-upload-r6-chain`, which checks each local file against the manifest, writes only below that folder, never replaces an object, and then checks the listing (size and md5). `v2-list-inputs` now lists `inputs/data/` and `inputs/artifacts/` only, so the check of the copy of v2-s1-m0 stays exact. `AGENTS.md` §13 said "nothing below `inputs/` is changed"; it now says that nothing that exists there is changed and that an input of its own is only added, in a folder of its own, by a command limited to it. This follows the user's instruction to upload under `inputs/`.
- **Part A, how V4 is scored**: a close-only tick at T1's anchor (2020-08-26), `scripts/weekly.py --close-only`, a new option of the driver for v2 `eval` ticks. It runs C1–C4 only: C1 ingests the purchases before 2020-08-26, C2 evaluates V4's published Top-12 with V4's labels, C3 and C4 close V4 as for V1–V3 (C4 writes the "closed" marker that `scripts/m12_replay_compare.py` reads). It does not run O1, so no answer of T1 is read, and it publishes nothing. Its week records the mode `close-only`, so the state takes no later tick of T1. Without it, closing V4 needs the tick of T1, whose `eval` query list reads T1's answers, or a `serve` tick over every customer (9,543 s on Cloud Run in M13, `results/m13_cloud/executions.csv`).
- **Part A, the answers each tick reads** (all recorded in `{state}/results/label_access.csv`): tick V1: V1's query list; tick V2: V1 (C2, C3) and V2's query list; tick V3: V2 and V3's query list; tick V4: V3 and V4's query list; close-only tick: V4 (C2, C3). Step C4 fine-tunes R6 on the purchases of the week it closes (V1–V4). The Ranker of a tick is trained on the samples of the four weeks before it: F1–F4 for V1 (the bootstrap state), then F2–F4 and V1, F3, F4, V1, V2, and F4, V1–V3: F labels only as the ticks' own training data. No T label.
- **Part C** (`hmrec.recall_diagnosis.evaluate`, `scripts/v2_recall_diagnosis.py`): a v2 job; D labels only, through `hmrec.eval.d_week_labels`, which refuses any other week before anything is read and records the read first. Query statistics are means over queries (recall = hits / labels of the query); article slices and misses are shares of labels. Every value is given per week, pooled (the primary statistic) and as the weekly mean. The five tables are written once into the state's `results/`.
- **Reason**: the user's task for v2-s1-m1. A batch path keeps the D weeks out of the weekly pipeline, whose ticks would read the next week's answers; one file per channel at its maximum cutoff answers every smaller quota without generating anything again.

## 2026-12-02 v2-s1-m1 phase 1 review: the user's answer

The user accepted phase 1 with three changes.

- **Accepted as proposed** (the user's):
  1. the maximum cutoffs, with R2 and R3 at 100;
  2. the close-only tick that closes and evaluates V4 at T1's anchor;
  3. the amended rule of `inputs/` in `AGENTS.md` §13;
  4. the R6 chain models `D1.pt`–`D3.pt` with the sha256 computed on this machine, which v1 did not record;
  5. in part A, step C4 still fine-tunes R6 every week, as v1's configuration does; decision 3 of 2026-12-02 is about the recall of v2.
- **Change 1, no absolute path of this machine** (the user's rule): the repository is public, so no tracked file holds an absolute path of this machine. The reference repository is named `../hm_recsys_v2`, a sibling folder of this repository on the user's machine, in `AGENTS.md`, `docs/proposal.md` and the entries above; the rule is in `AGENTS.md` §13. The check of the tracked files found one other file: `results/m10_calibration/r6_repeatability.csv`, a frozen v1 table of M10, holds the laptop path of the OpenMP library torch loaded in its column `openmp_library`, in the 6 rows written on the laptop on 2026-11-22 (rows 13–18 of the file). It is not changed (`AGENTS.md` §3.3, §13); what to do with it is the user's decision.
- **Change 2, the definition of a quota** (the user's): a channel's candidates at quota k are the first k rows of its file at the maximum cutoff. It is written in `docs/proposal.md` §4. The comparison of the prefix at v1's quota with v1's D-week record stays a sanity check: a difference at a near-tie of R5 or R6 is reported, not fixed.
- **Change 3, the state after V4** (the user's): the final test runs the v1 configuration on T1–T4 continuing from V4, and the close-only tick closes the kept state for T1. So in phase 2, after tick V4 and before the close-only tick, the state is copied as it is then, bucket to bucket, into a state root of its own, and the copy is recorded; the final test's v1 comparison starts from that copy (`docs/proposal.md` §3, §5.1).
  - **How**: `infra/operate.sh v2-copy-state <source> <target> results/v2_s1_m1` copies `states/<source>` into `states/<target>` with `gcloud storage rsync --no-clobber`, after refusing a target that holds any object. It then compares the two listings object by object (size, md5, crc32c; `hmrec.bucket_listing`, `scripts/v2_state_copy.py`) and only if they are the same writes the copy's listing once (`results/v2_s1_m1/state_copy_<target>.csv`) and a row of `results/v2_s1_m1/state_copies.csv`. `v2-verify-state` checks a state against its recorded listing; the final test runs it before its first tick. A folder marker that a mounted bucket keeps for a folder may be left out where the folder holds other objects; an empty folder of the source that the copy does not have is a difference.
  - **Names**: the kept state `states/s1m1-v1-baseline`, the copy `states/s1m1-v1-after-v4`. The run manifests of V1–V4 in the copy name the files where they were written, in the kept state (the pipeline names an output by its key below `states/`); no tick reads them.
  - **Cost** (estimates): no job; storage of about 11 GiB (twice the 5.45 GiB of a state of two ticks in v2-s1-m0), about 0.22 USD a month at 0.020 USD per GiB-month.
  - **Cheaper ways, and why not**: copying only the files a later tick reads would store less, but a later tick checks the records of earlier steps, and a wrong selection would only show at the final test. Running V1–V4 again at the final test costs about 0.83 USD (the plan's 3,800 s on `c4-highcpu-16` at 0.7824784 USD per hour), but a second run is not guaranteed to be bit-identical, so the final test would not continue the weeks reported here. Letting a later full tick of T1 run after the close-only tick needs a change of the driver, and the state would hold one week ticked in two modes. None is as safe as the copy.
- **Reason**: the user's answer to phase 1.

## 2026-12-02 v2-s1-m1: two R5 fits on Linux are not bit-identical

- **Finding**: the unit test `test_a_smaller_quota_is_a_rank_prefix_of_the_file` (`tests/unit/test_recall_diagnosis_generate.py`) compared R5's file at the maximum cutoff with a second fit at quotas 1–3. It assumed that the two fits are bit-identical, so that per query at most the last item differs, by a near-tie. On linux/amd64 the test failed on both attempts of `ci` run 46839763799 (commit `fa5d7a3`), after passing in the two `ci` runs of commit `d66513a`: two fits of R5 with the same settings and seed gave lists that differed before their last item. On Linux `implicit` fits on several OpenMP threads (`num_threads` of `configs/base.yaml`; scipy's BLAS is limited to one thread, `hmrec.blas_threads`). On macOS its wheel has no OpenMP and fits on one thread, and two fits repeat bit for bit; the test passes there. This agrees with the rule of stage 3 that bit-identical repetition on one platform is neither required nor verified (`AGENTS.md` §12).
- **What is known of the size**: the difference between two Linux fits was not measured on the real data. The prefix check of v2-s1-m1 compares one Linux fit per D week (`c4-highcpu-16`, 13 threads) with v1's laptop record (`results/v2_s1_m1/prefix_check.csv`): R5's Recall@100 is within 4.3e-5 (relative) of the record in every D week and within 7.5e-6 pooled, and the union recall at v1's quotas is within 5.7e-5 in every week and 2.4e-5 pooled. That bounds the effect of a different fit on recall at v1's quotas; it is not the difference between two Linux fits.
- **How v2 handles it** (the user's decision): by its existing rules. A week's candidates are generated once and then frozen, and a quota is a prefix of that one file (`docs/proposal.md` §4), so no result depends on a second fit. The test has one branch per platform: macOS keeps its assertions; Linux fits R5 once and takes the list at the maximum cutoff and the list at each quota from the same vectors, and asserts the same property. The finding is a stated limit in `docs/proposal.md` §8.
- **Reason**: the user's decision of 2026-12-02 after the `ci` failure.

## 2026-12-02 v2-s1-m1 phase 2: the runs, the copy of the state, the order of the parts

- **What ran** (image `sha256:93458b372261…` of commit `d66513a`, tag `image-v2-s1-m1`; its `ci` and `image` runs passed): the upload of v1's R6 chain models; ticks V1–V4 in `states/s1m1-v1-baseline`; part B and part C in `states/s1m1-d-recall`; the copy of the state after V4; the close-only tick at 2020-08-26. 7 jobs, 5,454 s, 1.1855 USD computed (`results/v2_s1_m1/jobs.csv`; the cap was 10 USD). No job failed, no sanity check was outside its threshold, and no step passed its memory line. The results are `docs/final_report.md` §3.2.
- **The order of the parts**: the user's order was the upload, part A (with the copy and the close-only tick), part B, part C. The first check of the copy refused it (below), and the close-only tick changes the source that a second check compares the copy with, so the close-only tick waited for the fix and its commit; parts B and C, which do not depend on the copy, ran before it.
- **The copy of the state after V4**: `v2-copy-state` copied the 337 files of `states/s1m1-v1-baseline` into `states/s1m1-v1-after-v4`, bucket to bucket. The source's 433 objects were those 337 files and 96 folder markers, the empty objects gcsfuse keeps for folders; `gcloud storage rsync` copied none of the markers. The first check accepted the markers of folders that hold files and refused 6: the marker of the state's own folder and five empty `.staging/` folders, so it wrote no record. A folder without files is the same as no folder to the pipeline: a step creates its staging folder when it starts, and an interrupted commit is recognised by the step record inside it (`hmrec.weekly.storage`); the v2 jobs read `inputs/`, which holds no marker at all, through the mount. So the check now compares files only (`hmrec.bucket_listing`, commit `fa5d7a3`). The second check, at commit `fa693a7` with the source unchanged, found 337 files and 11,643,283,976 bytes with 0 differences and recorded the copy (`results/v2_s1_m1/state_copies.csv`, `state_copy_s1m1-v1-after-v4.csv`). `v2-verify-state` found 0 differences again after the close-only tick.
- **The job records**: part B's job was first recorded with the kind `tick`, the only kind of a job that is not a smoke test at the time. The kind `batch` was added (commit `fa5d7a3`), and the user allowed the row of part B to be changed to `batch` before the table's first commit; part C was recorded as `batch`.
- **Answers read**: part A read V1–V4 (the query list of the week a tick opens, the labels of the week it closes); parts B and C read D1–D4 (the query lists in part B, the labels in part C), each read recorded first. No T label was read: the close-only tick ran C1–C4 and marked T1's week `close-only`.
- **Storage** (estimates, 0.020 USD per GiB-month): the milestone added 24.64 GiB (the three states, 12,065,252,245 + 11,643,283,976 + 2,643,892,072 bytes, and the upload, 105,518,535 bytes), about 0.49 USD a month. The v2 bucket now holds 37.80 GiB (`v2-bucket-size`: `inputs/` 2,539,004,419 and `states/` 38,052,995,152 bytes), about 0.76 USD a month.
- **Reason**: the user's task for v2-s1-m1 and the decisions of 2026-12-02 during phase 2.

## 2026-12-02 v2-s1-m2 starts: a GPU profile, the quotas, v2 code paths only, the device rule

- **The milestone** (the user's): v2-s1-m2, "GPU profile and compute optimisation", on branch `v2-s1-m2-gpu-compute`. It comes before stage 2 (`docs/proposal.md` §5, §5.2). Cost cap 10 USD.
- **Decision 1, a GPU profile** (the user's): v2 gets a GPU profile. Neural training (R12, DCNv2, the R6 fine-tune), vector scoring with top-k (R5, R6, later R7, R9, R12) and the ALS fit are candidates for it; each is decided by measurement, by the rule of decision 4.
- **Decision 2, quotas** (the user's): the region's quotas for custom training are 48 C4 CPUs and 2 NVIDIA T4 GPUs. Jobs on different state roots may run side by side: at most 3 jobs on `c4-highcpu-16` and 2 GPU jobs (`max_parallel_jobs`, `configs/v2/runtime.yaml`).
- **Decision 3, v2 code paths** (the user's): every change of this milestone goes into v2 code paths. The weekly pipeline with the v1 configuration is the comparison of v2 and stays as it is: its code, its lock files and its records.
- **Decision 4, the device rule** (the user's): a step moves to the GPU in v2 only if both hold: equivalence (on the same inputs, the recall of the channel at every cutoff of its depth ladder within 1.0% relative of the CPU result; for scoring alone, the share of queries whose list differs is reported) and cost (the computed cost of the step's job on the GPU profile not above the CPU profile's, or its run time at most half at no more than 1.5 times the cost). Otherwise the step stays on the CPU and the report gives the numbers. Comparisons of v2 are made between runs of the same machine type, thread count and device. A model trained on a GPU is not bit-reproducible: before any selection among such models, the seed-to-seed difference is measured and the selection margin is at least that. Written in `docs/proposal.md` §4 and `configs/v2/gpu_compute.yaml`.
- **Reason**: the user's decisions of 2026-12-02.

## 2026-12-02 v2-s1-m2 phase 1: the GPU image, the device setting, the benchmarks, local inputs

No cloud action in phase 1. What was decided in the code, open to the user's review:

- **Two builds of torch in one lock** (`pyproject.toml`, `uv.lock`): torch is no longer a plain dependency but the one package of two extras that exclude each other (`[tool.uv] conflicts`): `cpu` (the CPU build, unchanged: the PyTorch CPU index on Linux, PyPI on macOS) and `gpu` (`torch==2.15.0` from the PyTorch `cu132` index, Linux x86-64 only). Both extras pin `torch==2.15.0`, so the two images differ only in the build. Locking it changed no version of any package already locked (checked package by package), and `uv export --extra cpu --group serving` equals the export before the change. The `gpu` build brings 19 packages (the NVIDIA libraries of CUDA 13.2, `cuda-bindings`, `cuda-pathfinder`, `cuda-toolkit` and `triton`), whose wheels sum to 2.45 GB (`uv.lock`; the cu132 torch wheel has no size there). `make setup` installs `--extra cpu`; `uv run` keeps it. The Dockerfile takes `TORCH_EXTRA` (`cpu` by default, so CI, `make image-build` and the deploy workflow build the same image as before) and records it in `HMREC_IMAGE_TORCH_EXTRA`. The image workflow builds the GPU image in a job of its own (`TORCH_EXTRA=gpu`, the same pinned actions, the runner's unused toolchains removed first, no build cache) and pushes it as `<image>-gpu:<commit>`, publishing its digest and its compressed size. `infra/setup.sh` needs no change: the deployer may write to the whole image repository and the operator may read it.
- **The device setting** (`hmrec.v2_runtime`): `HMREC_V2_DEVICE` (`cpu` or `cuda`; absent means `cpu`). `RUNTIME_COLUMNS` is unchanged, so the weekly pipeline's `v2_runtime.csv` keeps its header and the copy `states/s1m1-v1-after-v4` can take its ticks; the new `DEVICE_COLUMNS` (`device`, `accelerator`, `accelerator_count`, `torch_build`, `cuda_version`) are written by the batch path of v2-s1-m1 and by the benchmarks. The torch build and its CUDA version are read from torch's files (`importlib.metadata`, `torch/version.py`), never by importing torch, so a LightGBM process can read them too.
- **The GPU machine profile** (`configs/v2/runtime.yaml`): `n1-standard-8`, 8 vCPUs, 30 GB, one `NVIDIA_TESLA_T4` of 16 GB, memory line 24 GB (planned: about 80% of 30 GB, rounded down). `infra/operate.sh v2-submit` gives a job on it the accelerator, the GPU image (`<image>-gpu@<digest>`), `HMREC_V2_DEVICE=cuda` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` (the R6 fine-tune runs with torch's deterministic algorithms on Linux, which need it on CUDA); it refuses `scripts/weekly.py` there, and refuses a job above `max_parallel_jobs` of its machine type.
- **Prices** (`configs/v2/cloud.yaml`): read on 2026-12-02 from the pricing page (now titled "Gemini platform pricing"), section "Custom-trained models", region tab "Iowa (us-central1)", on demand: `n1-standard-8` 0.4369977 USD per hour (table "Machine types"), `NVIDIA_TESLA_T4` 0.4025 USD per hour (table "Accelerators"). The training table still lists no C4. `hmrec.cloud_costs` adds the accelerators' price to a job's cost, and a job row records its accelerator; the job kind `batch` of v2-s1-m1 is used for the benchmark jobs.
- **implicit on the GPU** (found without a GPU): implicit 0.7.3's PyPI page says its Linux wheels include GPU support built with CUDA 13 and that GPU support "requires that RMM be installed" (`rmm-cu13`); its metadata lists `rmm-cu13` under the extra `gpu`; and `implicit/gpu/__init__.py` imports `rmm` before the CUDA extension, so without it `HAS_RMM` and `HAS_CUDA` stay False, and `implicit.gpu.als.AlternatingLeastSquares` raises "RMM isn't installed, can't train on GPU." `rmm-cu13` is a new package, so, as the user instructed, the ALS fit stays on the CPU (`r5_fit_on_gpu: false`); the smoke test reports what the GPU image says. The CUDA version of implicit's extension (13) matches the torch build's (13.2) in major version.
- **Not known before the smoke test**: the NVIDIA driver of Vertex AI's T4 hosts (CUDA 13.x needs the 580 branch or later; Vertex AI's documentation names no version) and whether the cu132 build has kernels for compute capability 7.5 (CUDA 13 dropped only Maxwell, Pascal and Volta).
- **The benchmarks** (`hmrec.gpu_compute`, `scripts/v2_gpu_bench.py`, `scripts/v2_gpu_smoke.py`): a plan per job (`plan.py`), one step per process (`bench.py`), outputs written once into scratch states with their record last (`records.py`), the equivalence table (`compare.py`, `equivalence.py`; the only new reader of D labels, through `hmrec.eval.d_week_labels`), the device rule (`rule.py`). The torch scoring path (`scoring.py`) replaces only the selection of the numpy path (`U @ I.T`, every item at or above the quota-th score); the stored score and the order are the numpy path's own functions, so the two can differ only at a near-tie at the cutoff. The fine-tune benchmark builds the locked chain as step C4 does, with the device changed through a copy of the configuration (`hmrec.recall_diagnosis.generate.twotower_for_week` takes an optional device); no v1 file changed. Every benchmark scores the query lists of `states/s1m1-d-recall`, read with their sha256 checked; nothing there is written.
- **Inputs on local disk** (`hmrec.local_inputs`, a bottom-layer module): the batch path copies every file of the inputs manifests (35 of `configs/data_manifest.json`, 3 of `configs/v2/r6_chain_manifest.json`) to `/tmp/hmrec-v2-inputs` at its start, checks size and sha256, and reads them there; generation passes the local root to its step processes. The CPU benchmark job also times reading each file through the mount (before the copy) and from the copy, and loading the shared tables both ways.
- **Reason**: the user's task for v2-s1-m2.

## 2026-12-03 v2-s1-m2: rmm-cu13 in the gpu extra; implicit's GPU model fits R5 in the benchmarks

- **Decision** (the user's, 2026-12-03, on the open point of phase 1): `rmm-cu13` is approved for the `gpu` extra only, on two conditions: it resolves for this Python and CUDA build, and it changes the version of no package already locked (the `cpu` export stays equal line for line). The user requires the ALS fit on the GPU in the benchmarks.
- **Both conditions held**: with `rmm-cu13` in the `gpu` extra (Linux x86-64 only, as torch's CUDA build), `uv lock` resolved 212 packages and only added; a package-by-package comparison of `uv.lock` before and after found no other version or source changed, and `uv export --frozen --no-hashes --extra cpu --group serving --no-emit-project` is identical to the export before.
- **What it brought** (all from PyPI, Linux wheels for x86-64 and aarch64, `uv.lock`): `rmm-cu13` 26.10.0 (cp311-abi3, 959,092 bytes for x86-64), `librmm-cu13` 26.10.0 (4,763,657 bytes), `rapids-logger` 0.3.0 (274,252 bytes). Its other requirements, `cuda-bindings` and `numpy`, were already locked by the CUDA build of torch and by the project.
- **So**: `r5_fit_on_gpu: true` (`configs/v2/gpu_compute.yaml`): the GPU benchmark job fits R5 of each D week with `implicit.gpu.als.AlternatingLeastSquares` (the settings of `hmrec.recall.r5_wals.build_als_model`; both models use conjugate gradient with 3 steps) and scores it with the numpy path; the end-to-end GPU job fits R5 the same way. Whether the module runs on the T4 is settled by the smoke test; if it does not, the GPU jobs run with `--without-gpu-fit` (`scripts/v2_gpu_bench.py`), the report says so with the options, and the rest of phase 2 goes on.
- **Reason**: the user's decision of 2026-12-03.

## 2026-12-03 v2-s1-m2: the first GPU smoke test failed; the driver's folders, cuRAND, a build-time library check, a run-once guard

- **The first smoke test, as it happened** (job 7607606516920614912, `s1m2-gpu-smoke`, `n1-standard-8` with one T4, the GPU image `<image>-gpu@sha256:b84abeea…` that the tag `image-v2-s1-m2` built from commit `afb22ee`, state `scratch/s1m2-gpu-smoke`; the job row is in `results/v2_s1_m2/jobs.csv`, the smoke table, copied from the state, in `results/v2_s1_m2/gpu_smoke_s1m2-gpu-smoke.csv`):
  - The job was created at 16:09:04 UTC on 2026-12-02. Vertex AI gives 16:22:18 as both its start and its end, so its run time is 0 s and its computed cost 0.0 USD. Whether the 794 s from creation to end were billed is not known; at the profile's price they would be at most 0.19 USD (794 / 3600 × 0.8394977).
  - The checks: `runtime` passed (device `cuda`, accelerator `NVIDIA_TESLA_T4`, torch `2.15.0+cu132`, CUDA 13.2). `cuda` failed: torch saw no device (`available=False, devices=0`). `kernels` and `product` failed because they had no device to run on. `driver` failed: `nvidia-smi` was not on the PATH. `implicit_gpu` (reported only) failed: `implicit.gpu.HAS_CUDA is False`, and the job log holds implicit's warning "Disabling GPU support because of 'libcurand.so.10: cannot open shared object file: No such file or directory'". `mount` passed. torch gave no warning that the driver was too old, so the driver's version stayed unknown.
  - **The container ran five times** (run ids at 16:22:11, 16:22:20, 16:22:40, 16:23:15 and 16:24:03 UTC), and each run wrote its 7 rows, 35 in all. After each exit with an error, Vertex AI started the container again, although the job has `disableRetries` and its state was already FAILED.
  - Phase 2 stopped there, as the user's instruction said. No benchmark ran.
- **What was found, read-only** (the job log, the image, the lock):
  - The GPU image is built on the plain `python:3.12-slim` image. CUDA base images set the driver's library folders (`/usr/local/nvidia/lib64`, `/usr/local/nvidia/lib`) in `LD_LIBRARY_PATH`, and set `NVIDIA_VISIBLE_DEVICES` and `NVIDIA_DRIVER_CAPABILITIES`. The plain image sets none of them. Vertex AI's documentation names neither the driver's version nor how the driver reaches a custom container.
  - torch's `cu132` build brings 19 NVIDIA and CUDA packages, but not cuRAND. implicit's CUDA extension links against `libcurand.so.10`, which nothing in the image provided.
- **The user's decisions of 2026-12-03**: A and B together, and two additions.
  - **A, the driver's settings: both places.**
    - The job spec (`infra/operate.sh v2-submit`, GPU jobs only) sets the host's side: `LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib` (the `driver.library_folders` of `configs/v2/gpu_compute.yaml`), `NVIDIA_VISIBLE_DEVICES=all` and `NVIDIA_DRIVER_CAPABILITIES=compute,utility`.
    - The GPU image sets the image's side: it registers the folders of its wheels' CUDA libraries with the dynamic linker (`/etc/ld.so.conf.d/` and `ldconfig`).
    - Why: the image describes its own files and the job spec describes the host. The driver's folders belong to the host, so they are named where a GPU machine is named, and the CPU image stays as it was.
    - The image cannot take a GPU-only base or stage, because `tests/unit/test_platform_records.py` and `tests/unit/test_infra_rules.py` pin the Dockerfile's `FROM` lines.
    - The linker cache holds for every process of the image, whatever its environment, so implicit finds cuRAND without `LD_LIBRARY_PATH`.
    - The smoke test now also looks for `nvidia-smi` in the driver's `bin` folder. Its new reported-only check `driver_files` says whether each driver folder holds `libcuda.so.1`, and gives the three variables.
  - **B, cuRAND: `nvidia-curand` in the `gpu` extra** (Linux x86-64 only), approved on the two conditions of `rmm-cu13`. Both held:
    - `uv lock` only added `nvidia-curand` 10.4.5.25 (its x86-64 wheel is 77,113,015 bytes);
    - a package-by-package comparison of `uv.lock` found no other version or source changed;
    - `uv export --frozen --no-hashes --extra cpu --group serving --no-emit-project` is identical, line for line, to the export before.
  - **Addition 1, a build-time library check** (`hmrec.gpu_compute.image_check`, `scripts/v2_gpu_image_check.py`; the GPU image only, as a `RUN` step of the Dockerfile with `TORCH_EXTRA=gpu`):
    - it runs `ldd` on every ELF file named `*.so*` below `torch`, `implicit/gpu` and `rmm` in site-packages (`gpu_image` of `configs/v2/gpu_compute.yaml`): the libraries of torch's CUDA build, implicit's GPU extension, and rmm, which `implicit.gpu` imports. `ldd` follows each file's dependencies, so every NVIDIA library they link is checked through them. A plugin of a wheel that none of them links (nvshmem's MPI or UCX transports, for example) is not checked, because it is never loaded here; neither is a library loaded with `dlopen`, which the smoke test loads;
    - a library that does not resolve fails the build, unless it belongs to the driver (names starting with `libcuda.so`, `libnvidia-` or `libcudadebugger.so`);
    - the folders it registers with the linker never include a folder named `stubs`, and a folder holding a library named like the driver's stops the build, because the linker cache would offer it in place of the host's driver;
    - it needs no GPU, and would have found `libcurand.so.10` before a job was paid for.
  - **Addition 2, a run-once guard** (`hmrec.job_once`, a bottom-layer module):
    - `v2-submit` gives every job a key, `HMREC_V2_JOB_KEY`: the job's name, the UTC time of the submission and 8 random hexadecimal digits.
    - The v2 batch entry points (`scripts/v2_gpu_smoke.py`, `v2_gpu_bench.py`, `v2_recall_generate.py`, `v2_recall_diagnosis.py`) run their work through `run_once`. It writes `{state}/jobs/{key}.started.json` before the work, and `{key}.ended.json` with the exit code after it, also when the work raised an error.
    - A container that finds the start record runs nothing, writes nothing, and exits at once: with 0 if the earlier work ended with 0, with 1 otherwise.
    - The step processes that an entry point starts get an environment without the key.
    - v1 code (`scripts/weekly.py`, `hmrec.weekly`) is not changed.
- **Then**: the tag `image-v2-s1-m2-2` builds both images again, and the smoke test runs again in a new state, `scratch/s1m2-gpu-smoke-2`.
- **Reason**: the first smoke test, and the user's decisions of 2026-12-03.

## 2026-12-03 v2-s1-m2: libquadmath0 in the GPU image; the R5 prefix test corrected

- **The second build of the GPU image** (tag `image-v2-s1-m2-2` on commit `c4725c4`): the image workflow built and pushed the pipeline image, and the build of the GPU image stopped at the new library check. The check went over 25 shared libraries. The only driver library it found missing was `libcuda.so.1`, which is allowed. It refused one file: `torch/lib/libgfortran.so.5 needs libquadmath.so.0, which does not resolve in this image`. None of the other 24 files reported `libquadmath.so.0` missing, so none of them links `libgfortran.so.5`. Why torch's `cu132` wheel ships it is not known.
- **Decision 1** (the user's, 2026-12-03): the GPU image installs `libquadmath0`, pinned to `14.2.0-19`, which is `LIBGOMP_VERSION` of the Dockerfile. It comes from the same GCC 14 build as the pinned `libgomp1`, so if Debian replaces that build, both change together. The pipeline image does not get it. The library check stays exactly as it is.
- **The R5 prefix test failed in ci** (`tests/unit/test_recall_diagnosis_generate.py::test_a_smaller_quota_is_a_rank_prefix_of_the_file`, Linux branch, from v2-s1-m1):
  - On commit `c4725c4` it failed in the branch's first `ci` attempt, passed when the job was run again on the same commit, and failed in the tag's `ci` run.
  - Both failures show the same values: in query 1 of the test week at quota 2, the deep list's prefix keeps article 6 at rank 1 (score 0.999997), and the run at quota 2 does not keep it.
  - The test had passed in every `ci` run since its last change, `fa693a7`. The change of `c4725c4` does not touch this code.
- **Cause**: R5 computes the dot products twice.
  - It selects the top items per query with a float32 matrix product and a threshold (`select_top_items` in `hmrec.recall.vector_scoring`).
  - It then ranks them by the stored score, from a second computation of the same dot products (`dot_pairs`).
  - float32 rounding differs between the two computations, and between CPUs. Since the same values failed twice and the re-run on the same commit passed, the runner's CPU, which decides which OpenBLAS kernels run, is the likely difference; the logs do not name the CPU.
  - In the test's small week, the scores are nearly 1, and three items of query 1 are tied within rounding. So the item that drops out at the cutoff need not be the last one.
- **Decision 2** (the user's, 2026-12-03): **the test is corrected**, because its expected property was wrong. It required that at most the last item of the prefix differ. The property that holds:
  - every query has the same list length;
  - every item that is in one list and not in the other has a stored score within 1e-5 of the cutoff score, which is the score of the prefix's last item (`assert_differences_near_the_cutoff`).
  - It applies to both platform branches of R5. A new test rebuilds the `ci` case, and checks that a differing item far from the cutoff, or a list of another length, is still refused.
  - The code is not changed (`hmrec.recall.vector_scoring` is v1 code). No v2 result depends on it: a quota of v2 is a prefix of one generated file (`docs/proposal.md` §4).
- **Tags** (the user's, 2026-12-03): for this milestone the agent may push `image-v2-s1-m2-3` and further tags of the same series when another rebuild is needed. A new Python or OS package still needs the user's approval first.
- **Reason**: the second build of the GPU image, the `ci` runs of `c4725c4`, and the user's decisions of 2026-12-03.

## 2026-12-03 v2-s1-m2: the results of phase 2: the device per step, the job layout of stage 2, the GPU ALS fit open

- **The runs** (all from commit `7b2efad`, the images of the tag `image-v2-s1-m2-3`; `results/v2_s1_m2/`, `docs/final_report.md` §3.3):
  - the second smoke test, which passed;
  - the CPU benchmark, the GPU benchmark, the two end-to-end jobs and the equivalence job, which all succeeded.
  - The computed total of the milestone's 7 jobs is 0.6346 USD (`jobs.csv`). No memory line was passed, and the labels read were those of D1–D4 only, each read recorded first.
- **The second smoke test**: torch sees one Tesla T4 (compute capability 7.5); the `cu132` build has sm_75 kernels; the driver is 580.178.04; the container ran once.
- **The GPU profile has 5 CPUs**: on `n1-standard-8` with one T4, the container's CPU quota is 5 of the 8 vCPUs, so `--threads all` gives 5 threads (on `c4-highcpu-16`: 13 of 16).
- **The device per step** (`results/v2_s1_m2/device_rule.csv`, written by `scripts/v2_gpu_devices.py`, the rule of `docs/proposal.md` §4):
  - **scoring with top-k of R5 and R6: CPU.** It is equivalent (the same lists as numpy for every query of D1–D4), but on the T4 it takes 1.08–1.17 times numpy's step time and 1.51–1.74 times torch's on the CPU, at a cost ratio of 1.16–1.87.
  - **one R6 fine-tune: GPU.** It is equivalent (within 4.73e-4 at every cutoff), with a time ratio of 0.703 and a cost ratio of 0.755.
  - **end to end of D3 (R5 fit and R6 fine-tune in one job): CPU**, with a cost ratio of 1.341. The GPU job fits R5 on its 5 CPU threads.
  - **the R5 fit and the R6 vectors: not decided, so they stay on the CPU.** The GPU fit did not run (below), and the equivalence of the R6 vectors computed on the GPU was not measured.
- **The job layout of stage 2 that follows** (written as the proposal of this milestone, for the user's review at the start of stage 2):
  - one CPU job per D week on `c4-highcpu-16`, for the statistical channels, the R5 fit and the scoring of every vector channel from saved vectors;
  - a GPU job on `n1-standard-8` with one T4 only for neural training (R12 in the plan; DCNv2 in stage 4). It writes the vectors, and the CPU job of the week scores them.
  - torch on the CPU gives the same lists as numpy in 0.65–0.75 of its step time; choosing it is a CPU choice for stage 2.
  - R12 and DCNv2 are measured on both devices when they are ported.
- **Two R5 fits on Linux, on the real data**:
  - On `c4-highcpu-16` with 13 threads, the repeat fit's recall equals the first fit's at every cutoff of D1–D4, and the CPU job's R5 lists equal those of v2-s1-m1's job for every query.
  - On `n1-standard-8` with 5 threads, the D3 fit gives other lists: 99.94% of the queries' lists differ, with the recall within 2.89e-4.
  - This refines the limit of 2026-12-02 ("two R5 fits on Linux are not bit-identical"): on the real data, the thread count matters, and a repeat on the same machine type did not differ in recall.
- **implicit's GPU module does not load**: `implicit/gpu/_cuda.so: undefined symbol: _ZTIN3rmm9bad_allocE`.
  - implicit 0.7.3's CUDA wheels were uploaded on 2026-05-08. Its GPU build file names rapids-cmake 26.02 and raft `v26.02.00`, and pulls RMM through rapids-cmake, so the RMM it was compiled against is most likely the 26.02 line. That is inferred from implicit's repository, not confirmed.
  - The lock has `rmm-cu13` 26.10.0, and the wheel does not bring `librmm.so`.
  - **The options for a GPU ALS fit** (the user's decision; the cpu export stays unchanged in each):
    - **A**: pin `rmm-cu13==26.2.*` in the `gpu` extra. In a scratch copy, `uv lock` changed `rmm-cu13` and `librmm-cu13` from 26.10.0 to 26.2.0 and `rapids-logger` from 0.3.0 to 0.2.3, added `cuda-python` 13.5.0 and `cuda-core` 1.2.2 (two new packages), and changed nothing else; the `cpu` export stayed identical. Then a new image tag, the smoke test, and one GPU job of the four R5 fits with an equivalence job.
    - **B**: build implicit's GPU extension in the GPU image against rmm 26.10 (new build packages: the CUDA compiler and headers).
    - **C**: an ALS fit of v2's own in torch on the GPU (no new package; new code, whose equivalence is measured like any other).
    - **D**: keep the R5 fit on the CPU, at 50.6–51.4 s per D week (Table 2 of the report).
- **Found before a commit, and fixed** (`499f36a`): the inputs benchmark wrote the mount path of the inputs, which holds the bucket's name, into the `detail` column of `local_inputs.csv`.
  - The code now writes where the tables were loaded from in words, with a test.
  - The copy in `results/v2_s1_m2/` writes the name as `<bucket>`.
  - No tracked file held it.
- **Notes on the records**:
  - `device_rule.csv` was first computed before its code was committed. It was computed again at the clean commit `499f36a` and is identical, all 26 rows.
  - Vertex AI gives short jobs a start time later than the work in their containers (the second smoke test: 01:22:38 against its run-once start record at 01:22:29), so their computed costs understate them.
  - The label reads of the equivalence job carry the purpose text of v2-s1-m1's D-week label entry ("recall diagnosis tables (part C)").
- **Reason**: the runs of phase 2.

## 2026-12-03 v2-s1-m2: option A for a GPU fit of R5: rmm-cu13 pinned to 26.2, fit-only jobs

- **Decision** (the user's, 2026-12-03): option A, as one last attempt; options B and C are not pursued.
  - `cuda-python` and `cuda-core` are approved for the `gpu` extra, with `rmm-cu13` pinned to `26.2.*`, on the same two conditions as before.
  - If implicit's GPU module loads, the GPU fit runs with its equivalence, and the device rule is applied to it at two levels: the step, and a job that does only this fit.
  - If the module does not load, or the rule keeps the fit on the CPU, that is recorded with the numbers, the R5 fit stays on the CPU, and nothing further is tried for it.
- **The two conditions held**:
  - `uv lock` resolved 215 packages.
  - Package by package, only the five packages of option A changed: `rmm-cu13` and `librmm-cu13` went from 26.10.0 to 26.2.0, `rapids-logger` from 0.3.0 to 0.2.3, and `cuda-python` 13.5.0 and `cuda-core` 1.2.2 were added.
  - `uv export --frozen --no-hashes --extra cpu --group serving --no-emit-project` is identical line for line to the export before.
  - The x86-64 wheels for Python 3.12, from the `size` fields of `uv.lock`: `rmm-cu13` 1,254,995 bytes, `librmm-cu13` 3,936,163, `rapids-logger` 202,028, `cuda-core` 6,610,599. `cuda-python` is a package without a wheel of its own for the platform in the lock; it requires `cuda-bindings`, `cuda-core` and `cuda-pathfinder`.
- **The fit-only jobs** (`hmrec.gpu_compute.plan`):
  - `fit-gpu` runs only the four R5 fits with implicit's GPU model, on `n1-standard-8` with one T4;
  - `fit-cpu` runs only the four fits with its CPU model, on `c4-highcpu-16`;
  - `fit-score` runs on `c4-highcpu-16` and scores the GPU fit's vectors with numpy, read from the `fit-gpu` job's state, for the equivalence.
  - A score step on a CPU job now reads `cuda` vectors from `--vectors-state` (`hmrec.gpu_compute.bench.vectors_state_of`). A GPU job still reads its own GPU fit from its own state.
  - `scripts/v2_gpu_devices.py --fit` writes `device_rule_r5_fit.csv`: one row per D week from the two fit-only jobs' steps, and one row for the jobs as a whole, from their run times in `jobs.csv`.
- **Reason**: the user's decision of 2026-12-03.

## 2026-12-03 v2-s1-m2: the GPU fit of R5 stays on the CPU

- **The third smoke test** (job 1337839371620974592, the GPU image `sha256:9a595f3b…` of the tag `image-v2-s1-m2-4`, built from `ac52726` with `rmm-cu13` 26.2.0; `results/v2_s1_m2/gpu_smoke_s1m2-gpu-smoke-3.csv`):
  - **implicit's GPU module now loads** (`HAS_CUDA`): rmm 26.2 has the symbol that rmm 26.10 lacked.
  - **A fit fails**: `RuntimeError: transform: failed inside CUB: cudaErrorNoKernelImageForDevice: no kernel image is available for execution on the device`. implicit 0.7.3's CUDA extension has no kernel for the T4, whose compute capability is 7.5.
  - Its GPU build file on implicit's main branch lists the architectures 80, 86, 90, 100 and 120 for CUDA 13. That was read from implicit's repository, not from the tag v0.7.3.
  - Every other check passed as in the second smoke test. The library check of the image went over 26 shared libraries.
  - Vertex AI's start and end times of the job are the same, so its computed cost is 0.0 USD.
- **So, as the user decided**:
  - the R5 fit stays on the CPU (`r5_fit_on_gpu: false` in `configs/v2/gpu_compute.yaml`), and nothing further is tried for it;
  - the fit-only jobs (`fit-gpu`, `fit-cpu`, `fit-score`) were not run, because no GPU fit can run on this profile. Their plans stay in the code, tested and unused;
  - no device-rule row exists for a GPU fit, and the rows of `device_rule.csv` for `r5_fit` say "not run on the GPU".
- **The pin stays** (`rmm-cu13==26.2.*`): with it, implicit's module loads in the GPU image, and changing it again would be a new decision.
- **Reason**: the third smoke test and the user's decision of 2026-12-03.

## 2026-12-03 v2-s1-m2 closes: torch scoring on the CPU in v2; the scratch states deleted

- **Decision** (the user's, 2026-12-03): **in v2, vector scoring with top-k uses the torch path on the CPU.**
  - The torch path gives the same lists as numpy for every query of D1–D4, for R5 and R6, in 0.65–0.75 of numpy's step time on `c4-highcpu-16` (`results/v2_s1_m2/device_rule.csv`, `gpu_equivalence.csv`).
  - The numpy path stays for the v1 configuration: the weekly pipeline and its records.
  - The torch path is `hmrec.gpu_compute.scoring`. It replaces only the selection; the stored score and the order are the numpy path's own functions. The scoring code of stage 2 uses it.
- **The scratch states of the milestone are deleted** (the user's instruction of 2026-12-03), with `infra/operate.sh v2-delete-scratch`: `s1m2-gpu-smoke`, `s1m2-gpu-smoke-2`, `s1m2-gpu-smoke-3`, `s1m2-cpu`, `s1m2-gpu`, `s1m2-e2e-cpu`, `s1m2-e2e-gpu`.
  - First, every results table of each state and every small record were copied into `results/v2_s1_m2/` and compared with the downloaded originals: 10 tables byte for byte, the inputs table except the masked bucket name, and 78 records under `state_records/` (commit `3a029d9`).
  - The candidate, vector and model files were not kept; their sha256 are in the bench tables and the records.
  - After the deletion, `v2-state-size` reports 0 objects for each of the seven, and `v2-bucket-size` gives `scratch/` 0 bytes. Before it, the six states measured on 2026-12-03 held 11,304,016,841 bytes; the third smoke test's state was not measured.
- **The milestone's cloud cost**: 8 jobs, 0.6346 USD computed (`results/v2_s1_m2/jobs.csv`), within the cap of 10 USD.
- **The images of the series** `image-v2-s1-m2`, `-2`, `-3` and `-4` stay in the image repository. The GPU build of `-2` was not pushed. The repository's size was not measured.
- **Reason**: the user's decisions of 2026-12-03, at the close of v2-s1-m2.

## 2026-12-03 v2-s2-m0 starts: the user's decisions for stage 2

- **The milestone** (the user's): v2-s2-m0, "R7-R11 ported, searched and ablated on D; deeper R1 and R6", on branch `v2-s2-m0-recall-channels`. Cost cap 10 USD. Labels: D1-D4 only, each read recorded; no F, V or T label. The reference repository is read-only.
- **Decision 1, the R5 fit stays on the CPU.** The user's reasons: it takes about 51 s per week there and uses little memory, so a GPU fit is not needed unless the CPU is very slow; and it was tried, and implicit's GPU build does not support the T4 (v2-s1-m2).
- **Decision 2, stage 2 has three milestones** (`docs/proposal.md` §5):
  - m0: R7-R11 ported, searched and ablated on D; deeper R1 and R6;
  - m1: R12 on the GPU profile. Its base is retrained in the cloud (the reference repository's models are not used), then its architecture and its weekly update settings are chosen, with the seed-to-seed difference measured first;
  - m2: the union of the twelve channels: budget curve, quotas, inclusion and lock; then the frozen candidates of the F and V weeks.
- **Decision 3, R1-R6 keep v1's hyperparameters** and are not searched again; the reason is compute. The limit (`docs/proposal.md` §8): they were selected at v1's quotas, not at v2's deeper cutoffs. Only their quotas are chosen again, and for R6 also its pool: v1's active pool, or the articles with at least one sale in 28 days.
- **Decision 4, the quotas** (the plan of m2, recorded now):
  - R2 and R3 are taken whole, up to a cap of 100.
  - Maximum cutoffs: R1 300, R4 400, R5 400, R6 700, R7 200, R8 300, R9 200, R10 300, R11 150, R12 400.
  - Quotas move in steps of 50. The allocation starts from shallow quotas; each step gives the next 50 places to the channel that raises union recall most.
  - The user chooses the budget from the curve, read at 800, 1,000, 1,200 and 1,500 candidates per query, with union recall and RRF Recall@300 side by side.
  - A new channel is kept if the union with it beats, by the selection rule, the union without it with its places given back to the others. R7 and R11 are also kept if they are clearly better on their slice.
- **Decision 5, the search rule of a channel**:
  - The statistic of a configuration is the union recall it adds to the six v1 channels at the reference quotas (R1 200, R2 and R3 whole, R4 300, R5 300, R6 500), averaged over the channel's quota ladder, pooled by query over D1-D4.
  - A configuration replaces the default only if it is at least 1% higher and higher in at least 3 of the 4 weeks (`configs/selection_rule.yaml`). The highest such configuration wins; otherwise the default stays.
  - The grids are written in a config file and committed before the first run, and are not extended after a result is seen.
  - Ablation rows are reported and select nothing.
- **Decision 6, the content vectors** (the CLIP vectors, 512 dimensions, and MiniLM vectors, 384 dimensions, of the articles) come from the reference repository and are uploaded to `inputs/` in a folder of their own, with a manifest of sizes and sha256. The limit to state: they were made outside this project from pretrained models and cannot be regenerated from this repository.
- **Decision 7, the jobs of v2**: one CPU job per D week generates and scores, with up to 3 jobs side by side, and vector scoring uses the torch path on the CPU. This milestone needs no GPU job.
- **Reason**: the user's task for v2-s2-m0, 2026-12-03.

## 2026-12-03 v2-s2-m0 phase 1: the port of R7-R11, the search path, the grids

No cloud action in phase 1. What was decided in the code, open to the user's review (`docs/proposal.md` §5.3).

- **Files taken from the reference repository** (`../hm_recsys_v2`, commit `1de8da3`, read only), as v2 code under this repository's rules:
  - `src/hmrec/recall/content.py` → `src/hmrec/recall_v2/content.py`;
  - `src/hmrec/recall/r7_coldstart.py`, `r8_category_pop.py`, `r9_content_active.py`, `r10_transition.py`, `r11_trending.py` → `src/hmrec/recall_v2/` under the same names;
  - from its `src/hmrec/recall/r4_itemcf.py`, the sparse helpers `catalog_size`, `active_pool_mask` and `score_query_chunk` → `recall_v2/r10_transition.py` (this repository's v1 R4 has no such helpers, and v1's R4 is not edited);
  - from its `src/hmrec/data/histories.py`, `recent_purchase_history_days` with `_histories_with_days` and `purchase_history_bounds` → `recall_v2/histories.py` (v1's `data/histories.py` is not edited; the new module calls its public functions);
  - from its `src/hmrec/recall/inputs.py`, the recovery of `department_no` from the raw catalog → `recall_v2/inputs.py` (`build_departments`);
  - its R7-R11 config classes of `src/hmrec/config.py` → `recall_v2/settings.py`, rewritten;
  - its tests `tests/unit/test_r7_coldstart.py`, `test_r8_category_pop.py`, `test_r9_content_active.py`, `test_r10_transition.py`, `test_r11_trending.py` and `test_content.py` → `tests/unit/test_recall_v2_*.py`, adapted.
- **Departures from the reference code, and why**:
  - **All channels**: the configs are this repository's dataclasses (`hmrec.recall_v2.settings`), with renamed fields: R7 `pool_type` becomes `pool`, R8 `mode` becomes `taxonomy` plus `price_kernel`, R10 `mode` becomes `kind`, and R11 `mode` becomes `signal`. There is no `device` field: v2 runs on the CPU (decision 7), and a device is passed in. The quota is the channel's maximum cutoff. The MPS tests are dropped.
  - **R7**: the pools without any prior sale (`unsold_sibling`, `fresh_plus_unsold_sibling`) are not ported, as the user instructed.
  - **R8**:
    - The hierarchical taxonomy without the price kernel is new (the user's ablation). For it, mixing the two levels is separated from the kernel; the reference mixed them only inside its price branch, which is the same for its three modes.
    - The affinity window is a grid with the decay a third of the window; the reference's 180 days with tau 60 is that rule.
    - `department_no` comes from the added departments table, not from the raw CSV.
  - **R9**: the pool is A(a) only, and the reference's three fixed variants (one on the relaxed pool) are replaced by the user's 2x2 grid (weights x decay).
  - **R10**: the window is a grid (60, 90, 180 days). The neighbour graph also accepts an empty seed list; that case cannot occur once there are seeds, which the channel checks first.
  - **R11**: the personalisation is a setting (index group, age bucket, global; age bucket, global; global only). The reference always used the first; the others skip the dominant group.
  - **The content encoder**: a loader of the four arrays is added, checked against the widths of `configs/preprocess.yaml`. The ablation "image only" is the weights 1/0, which keeps the text cosine for a pair without both images (the definition's fallback).
  - **Customer fields**: the age bucket only.
- **The search path** (`hmrec.recall_search`; the agent's design, for review):
  - **The statistic**:
    - Each label's rank in a configuration's file (0 when absent) is joined with whether the six v1 channels at the reference quotas hold the label.
    - added(q, k) is the labels of q with no base hit and 0 < rank <= k, divided by the labels of q; the statistic is the mean over the ladder, pooled by query over D1-D4.
    - For R6's pools, the base is the other five.
    - A default with a statistic of exactly 0 is beaten by any positive statistic that is higher in 3 of the 4 weeks (the relative rule cannot divide by 0).
    - The slices: the added recall on labels of articles first sold in [a - 28, a) is pooled over those labels; on customers without history it is pooled over those queries; each is a mean over the ladder.
    - "Candidates outside the base" counts a configuration's rows at its maximum cutoff that the base union does not hold.
  - **The ablations** are the default with the listed fields set.
  - **R10 next to R4**: R4's frozen file at R10's ladder (alone recall).
  - **The overlap of the eleven channels**: the six v1 channels at the reference quotas (R6 on its selected pool), and R7-R11 selected (or default) at their maxima.
  - **The prefix checks**: the new R1 at 200 and R6 on A(a) at 500 against v2-s1-m1's files, row by row (query, article, rank). R6 at 700 is scored by the torch path (decision 7), whose lists equalled numpy's for every query in v2-s1-m2.
  - **The states**:
    - The kept state is a copy of `states/s1m1-d-recall` (R2-R5 not generated again; every frozen file is read after its sha256 is checked against its record). It also holds R6's vectors, the deeper R1, the defaults and, after the evaluation, the selected configurations (copied from scratch, checked by sha256, recorded in `search_kept.csv`).
    - Every other configuration goes to a scratch state (`--scratch-state`), deleted once its records are in `results/v2_s2_m0/`.
    - A configuration the rule leaves to the user is kept later with `scripts/v2_search_evaluate.py --keep-only`.
  - **Week jobs side by side**: each writes only its week's files and its week's tables (`search_generation_{fold}.csv`), so up to three can run at once on the kept state (decision 7). This departs from the rule "one job at a time per state root" of AGENTS.md §13; the user's decision 7 governs here.
  - **The label reads** are recorded with their own purpose ("the recall search of stage 2"): `hmrec.eval.d_week_labels` takes an optional purpose, and the diagnosis of v2-s1-m1 keeps its own.
- **The content vectors are already in the inputs.** The reference repository's four files (`image_by_article_idx.npy`, `image_mask.npy`, `text_by_article_idx.npy`, `text_mask.npy`) are byte-identical, by sha256, to `data/processed/embeddings/` of this repository's `configs/data_manifest.json`. That folder was in the inputs copy of v2-s1-m0, because R6's item tower reads it. So decision 6's upload is not needed; the user decides.
- **The departments table** (proposed, for the user's decision): R8's department taxonomy needs `department_no`, which the processed articles do not have and the cloud inputs do not hold.
  - `scripts/v2_departments.py write` built it on the laptop from `data/raw/articles.csv` and the article id map: 105,542 articles, 299 departments, 352,685 bytes.
  - Its manifest is `configs/v2/article_departments_manifest.json`.
  - `infra/operate.sh v2-upload-departments` would copy it to `inputs/v2_article_departments/` only, never replacing an object, then check it. `infra/setup.sh` needs no change.
- **Reason**: the user's task for v2-s2-m0, 2026-12-03.

## 2026-12-03 v2-s2-m0 phase 1 review: the user's answer

- **Approved as written** (the user, 2026-12-03): the five points of phase 1.
  1. The departments table replaces the content-vector upload; the content vectors are already in the inputs.
  2. The slices: R7 is compared on the labels of articles first sold within 28 days, R11 on the customers without history.
  3. The week jobs run side by side on one state.
  4. D1 runs alone first, then D2-D4 side by side, with their time limits taken from D1's run.
  5. The definitions of the statistic and of the reported values, as written in the entry "v2-s2-m0 phase 1".
- **Addition to point 2**:
  - Both slices are reported for both R7 and R11; the selection table holds the best configuration on each slice for every channel.
  - A configuration that ties with the best on its slice counts as the best.
  - Done in `hmrec.recall_search.select` (`best_on`): an empty slice (NaN) is the lowest value.
- **Addition to point 3, the rule is rewritten** rather than left in conflict: **jobs on one state root may run side by side only when each writes only its own week's files and tables, as the week jobs of stage 2 do; otherwise one job at a time per state root.** Changed in AGENTS.md, `docs/proposal.md` §7.7 and §7.8, and `infra/README.md`.
  - `infra/operate.sh v2-submit --week <week>` enforces it. `--week` is accepted only for the week job of the recall search generating that one week (`scripts/v2_search_generate.py --folds <week> --scratch-state ...`), and the job gets a week label.
  - Such a job is refused if any job running on the state is not a week job, or is a job of the same week. A job without `--week` is refused while any job runs on the state.
- **`docs/proposal.md` brought up to date**:
  - the status line names the updates of 2026-12-03;
  - §3: window lengths are hyperparameters of the channels v2 searches (R7-R12), while R1-R6 keep v1's windows;
  - §4: the ALS fit is no longer a candidate for the GPU, with the user's two reasons;
  - §6: whether DCNv2 is the main ranker and whether a blend is allowed is discussed again at the start of stage 4;
  - §5.3: the slices and the departments table are decided.
- **Then phase 2**, without waiting: commit, push, ci, the tag `image-v2-s2-m0`, the state copy, the upload, D1 alone, D2-D4 side by side, the evaluation and the report. The stop conditions:
  - a failed ci or job, a memory line passed, the cost cap, or a decision of part C that is the user's;
  - and one more: if one configuration alone takes more than 60 minutes of a week's job, its time is reported before it runs on the other weeks.
  - When all is done and ci passes, nothing is merged before the report.
- **Reason**: the user's answer of 2026-12-03.

## 2026-12-03 v2-s2-m0: the results of the search; R11 chosen by the user

- **The runs** (phase 2; `docs/final_report.md` §4.1, `results/v2_s2_m0/`):
  - All from the image of commit `5497946` (tag `image-v2-s2-m0`), on `c4-highcpu-16` with 13 threads.
  - First the copy of `states/s1m1-d-recall` into the kept state `states/s2m0-recall` (64 objects, compared object by object).
  - Then four week jobs (D1 alone, then D2–D4 side by side), one evaluation job and one keep-only job.
  - All six succeeded: 8,155 s, 1.7725 USD computed, against the cap of 10 USD.
  - The departments table was checked against its manifest on 2026-12-03 (`infra/operate.sh v2-check-departments`: 1 object listed, 1 expected, 0 differences).
  - The labels: D1–D4 only, each of the four reads recorded first.
  - No step passed its memory line: the highest peak was 14.32 GB, against 25 GB. No configuration came near 60 minutes: the slowest step took 88.4 s.
- **The rule's outcome** (`search_selection.csv`):
  - R7: `r6.fresh14` (+71.62%, 4 weeks). It is also the best on R7's slice, the new articles.
  - R8: `department.d365` (+36.72%, 4 weeks).
  - R9: `image_heavy.tau7` (+8.60%, 4 weeks).
  - R10: `channel_directed.d180` (+26.60%, 4 weeks).
  - R6: the active pool is kept; the 28-day sale pool is −0.12% and higher in 2 weeks.
  - R11: no configuration qualified, so the rule's choice was the default, `momentum_3d.index_age_global`. That is not the best on R11's slice, the customers without history (`momentum_3d.global` is), so the rule selected nothing and the user decides.
- **The user's decision: R11 is `momentum_3d.global`.** It is the user's decision, in the case the rule leaves to the user. The user's reasons:
  1. The two configurations tie on the pooled statistic: `global` is +1.80%, but each is higher in two weeks (`global` in D2 and D4, the default in D1 and D3). On a tie the selection rule prefers the simpler one (`tie_breaker: prefer_simpler_cheaper`), and that is the global order.
  2. It is the best of the nine on both slices R11 is meant for: the customers without history (0.016409 against 0.012349) and the new articles (0.102957 against 0.084724).
  3. Personalising by index group now overlaps with R8.
  - **The caveat**: the slice values are pooled over D1–D4 without a week-by-week test. The evaluation wrote no weekly slice values, so the report does not hold them; no job was run for them (the user's instruction).
- **How the choice is applied**:
  - `hmrec.recall_search.select.apply_user_choices` and `scripts/v2_search_selected.py --user-choice r11_trending=r11_trending.momentum_3d.global` write it into `configs/v2/recall_selected.yaml`, with status "chosen by the user".
  - A choice applies only to a channel the rule left to the user, and only to one of the two configurations the rule reported for it (its own choice, or the best on the slice). `search_selection.csv` keeps the rule's row as the evaluation wrote it.
  - The keep-only job (`v2_search_evaluate.py --keep-only`, 61 s) copied the configuration's four files from the scratch state into the kept state (`search_kept_r11_trending.momentum_3d.global.csv`).
- **The overlap table holds R11's default**: the evaluation wrote it before the choice. The overlap of `momentum_3d.global` with the other channels was not measured; the union of the twelve channels in v2-s2-m2 includes it.
- **The prefix check** (`search_prefix_check.csv`):
  - R1 at 300, cut to 200, equals v2-s1-m1's file in every row of every week.
  - R6 at 700, cut to 500, differs from v2-s1-m1's file in 22, 18, 52 and 52 rows of 39–60 million per week, with equal counts on both sides. The cause was not checked row by row. It is the case `docs/proposal.md` §4 names: R6 selects by a float32 matrix product at its cutoff, so at a near-tie a run at 700 cut to 500 can keep another article than a run at 500. It is reported, not fixed.
- **The states**:
  - The kept state holds R6's vectors, R1 at 300, R6 at 700 on the active pool, and the five defaults and five selected configurations of R7–R11 (14 outputs per week).
  - The scratch state `scratch/s2m0-search` was deleted after its 164 records were copied into `results/v2_s2_m0/state_records/` and compared with the downloads.
- `configs/v2/recall_selected.yaml` is not a lock; v2-s2-m2 writes the lock.
- **Reason**: the search rule of decision 5 and the user's answer of 2026-12-03.

## 2026-12-03 v2-s2-m1 starts: the user's decisions for the search of R6

The user's task of 2026-12-03 (evening): milestone v2-s2-m1, "the search of R6 on the GPU profile", on branch `v2-s2-m1-r6-search`. Cost cap 15 USD; up to 2 GPU jobs and 3 CPU jobs side by side; D1-D4 labels only, each read recorded.

1. **R6 is searched and retrained in v2.** This replaces decision 3 of 2026-12-02 ("R6 is not retrained"). The user's reasons:
   - the recall is locked at the end of stage 2, so R6 can only be improved now;
   - R6 is the strongest channel, with by far the highest unique label recall;
   - v1's search was narrow because training ran on a laptop CPU: it chose only the base epoch and the weekly update settings;
   - the T4 makes a wider search affordable;
   - R6's score is also a pre-ranking baseline and a ranking feature.

   v2's R6 replaces v1's only if it passes the rule of part D; otherwise v1's R6 stays as it is.
2. **Every model trained in this milestone uses the age bucket as its only customer field**, except one ablation with v1's two export-time fields (`club_member_status`, `fashion_news_frequency`).
3. **The milestones of stage 2**:
   - m0: done;
   - m1: the search of R6;
   - m2: R12;
   - m3: the union, the quotas, inclusion and the lock, with the frozen candidates of the F and V weeks.
4. **A limit from v2-s2-m0**: the selected windows of R8 (365 days) and R10 (180 days) are the longest of their grids, so a longer window might be better. By the rule, the grids are not extended after the results.

- **The task**:
  - Part A: a v2 training path for the two-tower model on the T4, built on v1's code by import and on the reference repository's v3 pieces as a source.
  - Part B: the base model on D1-D4. The baseline is v1's locked settings with the age bucket only. Six single changes are tried, plus an ablation, two margin seeds, a combination and the choice of the base.
  - Part C: the weekly update on D2-D4.
  - Part D: v2's R6 against v1's R6 files.
  - Part E: report §4.2.
- **Phase 1** (no cloud action) ends with a report and waits for the user's answer.
- **Stop conditions of phase 2**: a failed ci or job, a memory line passed, the cost cap, a base training that takes more than 90 minutes (its time per epoch is reported before the others start), or a decision that is the user's.
- **Reason**: the user's task for v2-s2-m1.

## 2026-12-03 v2-s2-m1 phase 1: the training path, the options and the rules

- **The code** (`hmrec.r6_search`; v2 code paths only, nothing of v1 is edited):
  - `settings`: the options and rules of `configs/v2/r6_search.yaml`.
  - `arrays`: the base training arrays, built once by a CPU job. The set of v1's settings is compared file by file with v1's arrays (`configs/v2/r6_v1_arrays_manifest.json`, written on the laptop by `scripts/v2_r6_arrays_manifest.py`; its `customer_idx.npy` has the sha256 the R6 lock records).
  - `train`: one option per GPU job, with a checkpoint after every epoch and the vectors of every (epoch, D week).
  - `measure`: one CPU job per D week. It scores with the torch path on the CPU and measures in memory, and stores one row of the week's sums per model. No candidate file is written.
  - `stages`: the rules, run by small CPU jobs.
  - `update`: one weekly-update chain per GPU job.
  - `part_d`: only if v2's R6 replaces v1's.
- **Taken from v1, by import** (`hmrec.recall.twotower`, `hmrec.recall.locked`):
  - the model, the loss and the data code;
  - the base training loop: a new order per epoch seeded by (seed, epoch), the multi-positive LogQ loss, Adam at a constant rate;
  - the weekly chain: a new Adam each week, replay, the alarm users kept out, deterministic algorithms on Linux;
  - the vectors of a week, and the checked loading of a model file.
- **Taken from the reference repository** (commit 1de8da3, read only) as design, no file copied:
  - **The age-only profile and the chain driver** (`hmrec/recall/twotower/v3.py`): the base training with the profile as a parameter, and one weekly update from a checkpoint. The reference edits v1's `build_customer_profiles` and `load_twotower_resources` to take a profile, which v1's code here may not. v2 builds the profile with v1's `encode_table` (`hmrec.r6_search.models.customer_profiles`) and loads its models itself.
  - **The checkpoint registry** (`hmrec/checkpoint_registry.py`): its role is taken by the records of `hmrec.r6_search.records` (the sha256 of every file, the record written last, never replaced) and by the selection tables, which name the base and the update of v2's R6.
- **Readings and departures** (the user confirms or corrects them before phase 2):
  1. **The alarm users** (1% kept out and only logged) are drawn with seed 42 for every training. v1 draws them with the training seed, which is the same for seed 42. A margin seed then changes only the weights and the sample order.
  2. **The margin of part B** is the largest absolute difference of the statistic, at the reference epoch 4, between the baseline's seeds 42, 43 and 44. That of part C is the same over D2-D4 for the default update's seeds. **Part D's "the margin" is the larger of the two.**
  3. **An option qualifies for the combination** if, at its best epoch (the highest statistic; a tie goes to the earlier epoch), it is higher than the baseline at epoch 4 by more than the margin and in at least 3 of the 4 weeks. No relative rule applies here, as the task states none.
  4. **The base of v2** is the highest (setting, epoch) among the baseline, the six options and the combination. The rule is read as part D's: higher than the baseline at epoch 4 by more than the margin, by at least 1% (relative, pooled), and in at least 3 of the 4 weeks. The margin seeds, the combination's repeat and the ablation are reported and select nothing.
  5. **The combination**:
     - It takes the changes of every qualifying option in one training of 6 epochs, every epoch saved and measured. "Each at its best epoch" is read as how each option is judged.
     - If both temperatures qualify, the one with the higher statistic at its best epoch is taken.
     - The repeat with seed 43 is reported next to it and selects nothing.
  6. **"No update" in part C** is the base predicting D2-D4 alone (part B's rows of the base).
  7. **v1's R6 in part D** is v2-s2-m0's `r6_twotower.active` files at 700: v1's base for D1 and v1's chain for D2-D4, on A(a). The week jobs measure them again, so the same code measures both sides (v2-s2-m0 recorded 0.096081).
  8. **The ablation's reference**, "v1's own base model predicting D1-D4", is v1's locked base (epoch 4, checked by its locked sha256). Its vectors are computed in the ablation's GPU job, on the T4 like every other model of part B.
  9. **Output dimension 256** changes exactly three Linear layers: the last Linear of both towers (256 -> 256 instead of 256 -> 128), and the user tower's first Linear (its input, the pooled history, becomes 256 wide: (256 + 8) -> 256). The image and text projections (128), the ID and category embeddings and the hidden width (256) do not change. `tests/unit/test_r6_search_models.py` checks this.
  10. **If v2's R6 replaces v1's**, v2-s2-m0's evaluation again compares, per channel, only the default and the selected configuration. The other configurations' files were deleted with v2-s2-m0's scratch state. R6's pool is not chosen again, because the 28-day sale pool is not regenerated.
- **Jobs side by side** (needs the user's approval: it widens the rule of 2026-12-03):
  - `v2-submit --part <key>` generalises `--week`. A part job writes only its own part's files and tables: a week, or an option.
  - It is accepted only for the commands that write one part: the week jobs of both searches, one training, one update chain, and one week of part D.
  - A part job is refused beside a job that is not a part job, or beside a job of the same part.
  - Changed in `infra/operate.sh`, AGENTS.md, `docs/proposal.md` §7.7 and §7.8, and `tests/unit/test_infra_rules.py`.
- **Refactor**: `hmrec.recall_search.select` gives the pooling of v2-s2-m0's statistic as functions of their own (`add_file_week`, `merge_sums`, `values_from_sums`), so one week's sums can be stored and pooled later without reading a label again. Its tests are unchanged and pass.
- **Reason**: the user's task for v2-s2-m1, and the rule that the options and rules are committed before the first run.

## 2026-12-03 v2-s2-m1: the user's answers to phase 1

- **Decision**: the user approved phase 1 as written, with these answers:
  1. **Jobs side by side**: jobs may run side by side on one state when each writes only its own part, a week or a training option; `v2-submit --part` as built.
  2. **The five readings** of the entry "v2-s2-m1 phase 1" (the margin of part B at epoch 4; part D's margin, the larger of B and C; part B's final rule read as part D's; the combination's repeat reported only; the alarm users drawn with seed 42) are accepted as written.
  3. **If v2's R6 replaces v1's**, checking each of v2-s2-m0's selections against its default is enough; the other configurations are not generated again. The report states the limit: only the selected configuration and the default of each channel were measured against the new base.
  4. **The search's state `scratch/s2m1-r6` is deleted at the end**, once its records are in `results/v2_s2_m1/` and, if v2's R6 replaces v1's, the models and files part D needs are in the stage-2 state.
- **Wording**: "of two temperatures, the higher one" was ambiguous. If both temperatures qualify, the combination takes the one with the higher statistic at its best epoch, which is what `hmrec.r6_search.settings.combined_changes` does. The config comment and `docs/proposal.md` §5.4 say so.
- **Reason**: the user's answer to the phase-1 report.

## 2026-12-03 v2-s2-m1: the results of the search of R6; v2's R6 replaces v1's

- **Decision** (by the rules of `configs/v2/r6_search.yaml`, committed before the first run; `docs/final_report.md` §4.2, `results/v2_s2_m1/`):
  - **Part B**: only `history_50` qualified for the combination (+9.22% over the baseline at epoch 4, higher in all four weeks, margin 0.001990), so no combination was trained. **The base of v2 is `history_50` at epoch 2**: 0.078218 against 0.071616 for the baseline at epoch 4 (`r6_base_selection.csv`).
  - **Part C**: **the weekly update is learning rate 3e-4 with 2 epochs per week** (`lr3e-4_e2`), with v1's replay of 0.5: 0.106982 against 0.105868 for v1's update, +1.05%, higher in all three weeks, margin 0.000248 (`r6_update_selection.csv`).
  - **Part D**: **v2's R6 replaces v1's**: 0.103747 against 0.096081, +7.98%, higher in all four weeks, margin 0.001990 (`r6_chain_selection.csv`). v1's R6 measured by this milestone's code equals v2-s2-m0's record (0.096081 pooled, 0.083152 on D1).
- **Part D's steps**:
  - Four week jobs wrote into `states/s2m0-recall`, under names of their own, for each D week:
    - the model that predicts the week (`search/{fold}/r6v2_model/`) and its vectors (`r6v2_vectors/`);
    - v2's R6 at 700 (`r6_twotower.v2.parquet`);
    - R7's selected configuration generated again with these vectors (`r7_coldstart.r6.fresh14.r6v2.parquet`).

    v1's files were not touched. Compared with the copy listing of v2-s2-m0, the only object of the state that differs is `results/label_access.csv`, which equals v2-s2-m0's copy.
  - v2-s2-m0's evaluation ran again with v2's R6 at 500 in the base, for the default and the selected configuration of each channel only (the user's answer 3 of the entry before). **No selection changes**:
    - R7–R10 are still selected by the rule, each higher in all four weeks;
    - R11's `momentum_3d.global` is +2.41% but higher in 2 of 4 weeks (D2 and D4, as in v2-s2-m0), so the rule's outcome is the same as in v2-s2-m0, and it stays the user's choice. It is still the higher of the two on both of R11's slices. Nothing was changed.
  - `configs/v2/recall_selected.yaml` names v2's R6 (`r6_twotower.model`: the base, the update, the files of the stage-2 state; written by `scripts/v2_r6_selected.py`; not a lock).
- **A code change after the runs**: `hmrec.r6_search.stages.r6_model_entry` now also names the model and vector folders and R7's files generated again, so that the selected configurations say where everything of v2's R6 is. It changes no result; `tests/unit/test_r6_search_select.py` tests the entry.
- **The run**:
  - Every stop condition held: no ci run or job failed, and no memory line was passed. The highest true peak was 6.71 GB, in the D3 measurement on `c4-highcpu-16` (line 25 GB). The longest training was `window_365`: 1,773 s of training, at 294–297 s per epoch.
  - A step on the T4 took about 10.5 ms, against the 20 ms the plan estimated.
  - **34 jobs, 5.9971 USD computed**, against the cap of 15 USD.
- **Labels**: D1–D4 only, each read recorded before it happened:
  - 7 reads of label sets by the week jobs;
  - 18 reads of the purchases of D1–D3 by the six update chains;
  - 4 reads by part D's evaluation.
- **The search's state** `scratch/s2m1-r6` (2,465 objects, 36,702,206,213 bytes) was deleted, as the user's answer 4 asked, after:
  - its 653 records and tables were copied into `results/v2_s2_m1/` and compared with a fresh download;
  - the models of v2's R6 were in the stage-2 state, with the sha256 of the search's records.
- **Reason**: the committed rules; the user's task for v2-s2-m1 and the answers to phase 1.

## 2026-12-04 v2-s2-m2 starts: the user's decisions for R12

The user's task of 2026-12-04: milestone v2-s2-m2, "R12, the sequential channel, on the GPU profile", on branch `v2-s2-m2-r12`. Cost cap 10 USD; up to 2 GPU jobs and 3 CPU jobs side by side; D1-D4 labels only, each read recorded.

1. **R12 is ported from the reference repository and its base is trained in the cloud**; the reference repository's models are not used.
2. **The base of every statistic is now the five v1 channels R1-R5 and v2's R6**, at the reference quotas: R1 200, R2 and R3 whole, R4 300, R5 300, R6 500.
3. **The history length is an option of R12 too** (20 and 50), because it was the one setting that helped R6.

- **The task**:
  - Part A: the reference's sequential package (model, data, train, infer, chain) and its tests, as v2 code, device-agnostic and tested on the CPU in ci; the definitions of the reference proposal's §3.2 and §3.3; R6's loss and category encoding by import, nothing of v1 edited; no customer field. The base trains only on purchases before D1's anchor; an update trained through week w first predicts week w + 1. The training, measuring and rule code of v2-s2-m1 is reused wherever it fits.
  - Part B: the base on D1-D4, the base predicting all four weeks. Options: architecture (SASRec with the article ID and the category fields; SASRec with the masked CLIP and MiniLM projections added; GRU4Rec with them) x history length (20, 50), seed 42, a checkpoint at every epoch. The default: the reference's first architecture with history 20, at its planned last epoch. The margin: the default with seeds 43 and 44, the largest absolute difference at the reference epoch. The statistic: the union recall R12 adds to the base of decision 2, averaged over its ladder 50-400, pooled by query over D1-D4; reported next to it: R12 alone and v2's R6 alone at 100-400, the share of R12's hits at 400 that v2's R6 at 500 also returns, rows and rows outside the base per query, the two slices. The base of R12: the highest (option, epoch) if it beats the default by more than the margin, by at least 1% and in at least 3 of the 4 weeks; otherwise the default.
  - Part C: the weekly update on D2-D4 from the base: learning rate (1e-4, 3e-4) x epochs (2, 1) with the reference's replay; the default is the reference's; no update reported; the margin from update seeds 43 and 44; at least 2 of the 3 weeks.
  - Part D: the files of the selected chain at 400 for D1-D4, with its models and vectors, in the stage-2 state under names of their own; R12 in `configs/v2/recall_selected.yaml`. Whether R12 enters the union is decided in v2-s2-m3.
  - Part E: report §4.3, from the tables only.
- **Rules**: as in v2-s2-m1; training on the T4, scoring on the CPU with the torch path. The scratch state is deleted at the end, once its records are in `results/` and the kept files are in the stage-2 state.
- **Phase 1** (no cloud action) ends with a report and waits for the user's answer.
- **Stop conditions of phase 2**: a failed ci or job, a memory line passed, the cost cap, a base training that takes more than 90 minutes, or a decision that is the user's.
- **Reason**: the user's task for v2-s2-m2.

## 2026-12-04 Compute and cost are results of v2

The user's decision of 2026-12-04, carried out in phase 1 of v2-s2-m2: compute is a result of v2, not a footnote. In industry, time and money decide which experiments can be run at all, so every experiment of v2 reports its time and cost, as plan against actual.

1. **`docs/final_report.md` has a section "Compute and cost"** (§9), at the end, maintained at every milestone and filled now for the milestones already done, from `results/*/jobs.csv` and the benchmark tables:
   - one row per milestone: jobs, GPU hours, CPU machine hours, computed cost, the cost planned in its phase 1, and the wall-clock time from the creation of its first job to the end of its last;
   - the unit costs measured so far, each with time and computed cost;
   - what was learned about speed, each with its numbers and the table it comes from;
   - the cumulative computed cost of v2 against **the budget of v2: 100 USD**.

   The report's §1 summary has one sentence on compute.
2. **From now on, every milestone's report section has a "plan against actual" table for time and cost**, and the job plan of its phase 1 is recorded in `results/v2_s<n>_m<n>/job_plan.csv` before its first job, so the comparison can be made.
3. The rule is in AGENTS.md §13 and `docs/proposal.md` §4.

- **What the records hold** (filled on 2026-12-04, `docs/final_report.md` §9): to the end of v2-s2-m1, 60 jobs, 3.887 GPU hours and 9.103 CPU hours, 10.3860 USD computed (10.4% of the budget). Only v2-s2-m1 recorded its planned cost (about 11-14 USD, `docs/proposal.md` §5.4); for the four milestones before it the plan named only the cap, and the table says so.
- **Reason**: the user's decision.

## 2026-12-04 v2-s2-m2 phase 1: the port of R12, the options and the rules

- **The code** (v2 code paths only; nothing of v1 is edited):
  - `hmrec.recall_v2.sequential`: R12. `settings` (the configuration), `data` (the examples and the histories), `model` (the item tower and the SASRec or GRU4Rec encoder), `train` (the fit, the item tables, the checkpoints), `infer` (a week's vectors and their files), `chain` (the base fit and one weekly update).
  - `hmrec.r12_search`: the search. `settings`, `context`, `records`, `select`, `stages` (plain); `job`, `train` (one option per GPU job: a checkpoint after every epoch, the vectors of every (epoch, D week)), `measure` (one CPU job per D week; the only reader of label sets), `update` (one weekly-update chain per GPU job; each read of a D week's purchases recorded first), `part_d` (the kept files).
  - Scripts `scripts/v2_r12_train.py`, `v2_r12_measure.py`, `v2_r12_select.py`, `v2_r12_update.py`, `v2_r12_part_d.py`, and `v2_r12_selected.py` (laptop). The options and rules: `configs/v2/r12_search.yaml`, committed before the first run.
- **Taken from the reference repository** (commit 1de8da3, read only): `src/hmrec/recall/sequential/model.py`, `data.py`, `train.py`, `infer.py` and the update of `chain.py` (`_weekly_rows`, `_fit_window`); the R12 dataclasses of `src/hmrec/config.py`; the values of `configs/recall/r12_sequential.yaml`; the method `encode_history_and_targets` and the switch `use_content` it added to v1's `ItemTower`; `tests/unit/test_r12_sequential.py` (five tests with their data and expected values; its MPS test became a CUDA one). Not taken: `benchmark.py`, the variant configs, the checkpoint registry and the publication of `chain.py`.
- **Departures from the reference code** (the user confirms or corrects them before phase 2):
  1. **The item tower**: the reference edited v1's `ItemTower` (a switch for the content projections, a method for a batch). Here v1 is not edited: the two content architectures use v1's `ItemTower` as it is, `sasrec_id` uses `IdItemTower`, a v2 class built from v1's `CategoryEncoder` (the reference's tower without the projections, its layers in the same order), and the batch encoding is a function using v1's `scatter_history`.
  2. **The settings** live in `hmrec.recall_v2.sequential.settings` (v1's `hmrec.config` is not edited) and in `configs/v2/r12_search.yaml`. Not taken: `quota`, `checkpoint_mode`, `inference_device`, `training.device`, and the date `base_window.end_anchor` (the window ends at D1's anchor, read from the fold manifest). The update seed is explicit (the reference fell back to the training seed).
  3. **The device** is the v2 runtime's (cuda on the GPU profile, the CPU in tests and ci); the reference read MPS's driver memory. The process's true peak is checked after every epoch against the memory line.
  4. **Checkpoints**: one after every epoch (the reference saved the base's last), written and loaded by the sequential package (v1's functions are typed for the two-tower model), loaded only after the sha256 of the search's record and the article codes are checked. The reference's lock, sidecar files and registry are replaced by the search's records (`hmrec.r6_search.records`).
  5. **Scoring**: the search scores the saved vectors over A(a) with the torch path on the CPU (`hmrec.gpu_compute.scoring`); the reference scored with v1's numpy path in its channel class, which is not ported.
  6. **Vector files**: the four arrays of `hmrec.vectors` with a `vectors.json` of their own, because v1's `save_vectors` accepts only the sources wals and twotower.
  7. **The update** does not run under torch's deterministic algorithms: AGENTS.md §12 limits that setting to R6's fine-tune, and a fit on a GPU is not bit-reproducible anyway (the margin seeds measure it).
  8. **Every architecture reads the whole item table**; `sasrec_id` does not use the content vectors (the reference skipped loading them).
  9. The reference's `purchase_history_bounds` is `hmrec.recall_v2.histories.history_bounds` (ported in v2-s2-m0).
- **Readings** (the user confirms or corrects them before phase 2):
  1. **The default** is `sasrec_id` with history 20 at epoch 5, the reference's `training.epochs`. Every training runs 5 epochs, each saved and measured.
  2. **The margin of part B** is the largest absolute difference of the statistic at epoch 5 between the default's seeds 42, 43 and 44. **The candidates for the base** are the six options at every epoch (30); the margin seeds select nothing. A tie goes to the earlier in the list (the default first, then the options in the order of the config, epochs ascending).
  3. **v2's R6 in the base** is its file at 700 of the stage-2 state (`r6_twotower.v2`, v2-s2-m1), cut at 500. **R6 alone at 100-400** is that file measured as R12 is (its first 400 rows); its added recall is 0 by definition, since it is in the base.
  4. **The share of R12's hits at 400 that v2's R6 at 500 also returns** is pooled over the labels of the weeks: (labels R12 holds within 400 and v2's R6 within 500) / (labels R12 holds within 400).
  5. **An update** trains on every target of the week (with an earlier purchase) and as many replay rows drawn from the 28 days before it (replay 0.5), with a new Adam, the option's learning rate and epochs, and the update seed (42; 43 and 44 for the margin), which seeds the replay draw, the order and dropout.
  6. **"No update"** is the base predicting D2-D4 alone (part B's rows of the base).
  7. **Part D always runs**: R12 is a new channel, so there is no other R12 to replace. A table `r12_chain_values.csv` puts the selected chain next to the base alone over D1-D4; it selects nothing.
  8. **Customers without an earlier purchase** get no R12 row; their labels count in the denominators, as for every channel.
- **The reuse of v2-s2-m1** (by import): the outputs and their records, the rules (margin, best epoch, choose), the selection rows, the sums of a week and the measuring of a file (`hmrec.r6_search.records`, `select`, `settings`, `stages`, `measure`). `tests/unit/test_r6_search_code_rules.py` lets `hmrec.r12_search` import these modules and no other of the package; the code-rule tests of the recall search, the diagnosis and the GPU profile name the new importers. `infra/operate.sh v2-submit --part` accepts the four part commands of R12 (a week, an option), as approved for v2-s2-m1.
- **The job plan** (`results/v2_s2_m2/job_plan.csv`, written before any job): 28 jobs, 3.63-6.07 USD computed, of the cap of 10.
- **Reason**: the user's task for v2-s2-m2, and the rule that the options and rules are committed before the first run.

## 2026-12-04 v2-s2-m2: the user's answer to phase 1

The user approved phase 1 as written, with two additions; phase 2 runs without waiting.

1. **A CPU timing job**: the default (`sasrec_id`, history 20, seed 42) for one epoch on `c4-highcpu-16`, so that `docs/final_report.md` §9 has R12's time per step and cost per epoch on the T4 against the CPU. It measures speed only and selects nothing; every training of the search stays on the T4. The T4's side is the first epoch of the default's own training (the same examples in the same order). Added: `hmrec.r12_search.timing`, `scripts/v2_r12_timing.py --key cpu` (a part job: it writes only `r12_timing_cpu.csv`, and saves no model or vectors), a row of `results/v2_s2_m2/job_plan.csv` (10-15 minutes, 0.13-0.20 USD). The plan is now 29 jobs and 3.76-6.27 USD of the cap of 10. This replaces, for R12, the sentence of `docs/proposal.md` §4 that it would be measured on both devices by the device rule.
2. **The six readings** of the entry "v2-s2-m2 phase 1" are accepted as written, and so are its departures.
3. **The earlier estimates in §9**: the four milestones before v2-s2-m1 did have estimates, given in the phase-1 reports to the user in the session, though no file recorded them: v2-s1-m0 none; v2-s1-m1 about 2.5 USD (8.2 at the time limits); v2-s1-m2 about 1.64 USD (5.93 at the time limits); v2-s2-m0 3.4-6.0 USD. Table 1 of §9 holds them, marked "from the phase-1 report in the session, not from a committed file", with actual over planned for each: 0.47, 0.39, 0.30-0.52, and 0.43-0.55 for v2-s2-m1. **The actual cost was about 30% to 55% of the plan every time.** This corrects the entry "Compute and cost are results of v2" of the same day, which said the plans before v2-s2-m1 named only the cap.

- **Reason**: the user's answer.

## 2026-12-04 v2-s2-m2: the results of the search of R12

The runs of phase 2 (images of commit `cc6fe78`, tag `image-v2-s2-m2`; its `ci` and `image` runs passed), by the rules of `configs/v2/r12_search.yaml`. Records: `results/v2_s2_m2/`; report: `docs/final_report.md` §4.3.

- **Part B, the base** (`r12_base_selection.csv`): **`gru4rec_mm_h50` at epoch 5** (GRU4Rec with the content projections, a history of 50): 0.009543 against the default `sasrec_id_h20` at epoch 5, 0.008995; +6.10%, higher in all four weeks, difference 0.000549 against the margin 0.000129 (the default's seeds 42, 43, 44 at epoch 5).
  - A history of 50 was higher than 20 for every architecture at its best epoch.
  - Six of the eight trainings were highest at epoch 5, the last trained; the two `sasrec_mm` trainings at epoch 1.
- **Part C, the update** (`r12_update_selection.csv`): **`lr1e-4_e1`**, learning rate 1e-4 with 1 epoch per week: +4.72% over the reference's `lr1e-4_e2`, higher in all three weeks, difference 0.000400 against the margin 0.0000768.
- **A finding the rule did not decide on**: no update at all (the base predicting D2-D4 alone) is higher than every update: 0.009799 against 0.008484 for the default update (+15.50%) and 0.008884 for the chosen one. An update makes R12 better alone (Recall@400 0.297-0.303 against 0.236) but its lists more like the base's (rows outside the base 67.7-74.8 per query against 128.8). By the committed rule, "no update" is reported and selects nothing, so nothing was changed: the kept chain is the base on D1 and `lr1e-4_e1` on D2-D4 (0.008812 over D1-D4, the base alone 0.009543). D1's kept model is the base itself. Whether, and in which form, R12 enters the union is v2-s2-m3's decision.
- **R12 and v2's R6**: about 84-87% of R12's hits within 400 are also hits of v2's R6 within 500; R12 alone is below v2's R6 at every quota.
- **Part D**: four week jobs wrote 48 objects into `states/s2m0-recall`: for each D week, `search/{fold}/r12_model/` (the model that predicts the week), `r12_vectors/` and `r12_sequential.parquet` (R12 at 400 on A(a), by the torch path on the CPU), each with its record, and the records of the jobs; nothing else of the state changed (`v2-verify-state` against v2-s2-m0's copy record, and its `label_access.csv` equals v2-s2-m0's copy). `configs/v2/recall_selected.yaml` names R12 (`r12_sequential`, written by `scripts/v2_r12_selected.py`; not a lock).
- **Speed** (the user's answer to phase 1): one epoch of the default took 237.1 s on the T4 and 1,638.9 s on `c4-highcpu-16` with 13 threads: 6.9 times faster and 6.4 times cheaper per epoch on the T4 (derived). A step on the T4 took 20-92 ms (GRU4Rec 20-34 ms, SASRec 43-92 ms), against 15-50 ms in the plan.
- **The run**: every stop condition held. No ci run or job failed; the highest true peak was 9.89 GB (a week job; line 25 GB), 5.49 GB in a GPU job (line 24 GB); the longest training took 2,521 s (`sasrec_mm_h50`). Labels: D1-D4 only, each read recorded first: 7 reads of label sets by the week jobs, 18 reads of the purchases of D1-D3 by the update chains.
- **Cost, plan against actual**: **29 jobs, 5.1118 USD computed**, within the plan of 3.76-6.27 USD (`job_plan.csv`) and the cap of 10. The trainings cost 3.0838 USD against 1.51-2.84 planned, the measuring 1.2661 against 1.47-2.24, the CPU epoch 0.3675 against 0.13-0.20.
- **The search's state** `scratch/s2m2-r12` (1,693 objects, 20,117,400,204 bytes) was deleted after its 42 tables and 420 records were copied into `results/v2_s2_m2/` and compared with a second download (0 differences), and R12's kept files were in the stage-2 state.
- **Reason**: the committed rules; the user's task for v2-s2-m2 and the answer to phase 1.

## 2026-12-04 v2-s2-m3 starts: the user's decisions for the union

The user's task of 2026-12-04: milestone v2-s2-m3, "the union of the twelve channels: budget curve, quotas, inclusion, lock; frozen candidates of the F and V weeks", on branch `v2-s2-m3-union`. Cost cap 12 USD; up to 2 GPU jobs and 3 CPU jobs side by side; labels of D1-D4 only, each read recorded, and no label of F, V or T.

1. **R12 enters the union as the chain the rule selected** (the base `gru4rec_mm_h50`@5 and the update `lr1e-4_e1`). The finding that the base without updates adds more on D2-D4 stays a reported finding: D2-D4 lie one to three weeks after the base, so they cannot show how a model that is never updated ages, and the final test lies more than three months after it.
2. **The allocation step is made precise**: each step adds 50 places to one channel, and the step taken is the one with the highest gain in union recall per added candidate, counted after deduplication. This replaces "the channel that raises union recall most" in the plan of 2026-12-03, because the budget is counted in deduplicated candidates.
3. **The inclusion rule on a slice, for R7 and R11**: "clearly better" means at least 1% higher on the slice's recall and higher in at least 3 of the 4 weeks, the union with the channel against the union without it at the same budget.
4. **The lock is a file**; no tag starting with "v" or "deploy-" is pushed.

- **The task**:
  - Part A: the union on D1-D4 from the stage-2 state's files at their maximum cutoffs (R1 300, R2 and R3 whole, R4 400, R5 400, v2's R6, R7 with v2's R6, R8 300, R9 200, R10 300, R11 150, R12 400); first v2's R6 at 1,000 (700 if a memory line would be passed). The allocation from R2 and R3 whole and every other channel at 0, in steps of 50 by decision 2, to every maximum, with every step's values. The curve read at 800, 1,000, 1,200 and 1,500 candidates per query: the quotas, leave one out for the twelve channels with the inclusion of R7-R12 (and decision 3 for R7 and R11; a v1 channel is never dropped), the proposed union without the failed channels, add one in from R1-R6, and the overlap. Then stop: the user chooses the budget.
  - Part B: `configs/v2/recall.lock.yaml`; from then on nothing of recall is selected again.
  - Part C: the frozen candidates of F1-F4 and V1-V4 from the lock: R6's and R12's chains continued one update per week on the T4; one CPU job per week generating every channel at its locked quota; no label of an F or V week read; checks against the D weeks.
  - Part D: report §4.4 and §9, with the plan against the actual.
- **Phases**: 1 (no cloud action, then a report); 2a (part A, then the user's choice of the budget); 2b (parts B, C and D, then main).
- **Reason**: the user's task for v2-s2-m3.

## 2026-12-04 v2-s2-m3 phase 1: the allocation, how it stays cheap, the plan

- **The code** (`hmrec.union_search`; v2 code only, nothing of v1 edited):
  - `settings`, `pairs` (a week's pairs: every channel's file read once, one int16 rank column per channel, the labels located among the pairs), `allocate` (the greedy allocation), `inclusion` (leave one out, the inclusion rules, the proposed union, add one in), `tables` (plain); `rrf` (the RRF order and the overlap, torch on the CPU), `run` (the curve job), `r6_deep` (v2's R6 at 1,000), `job` (torch side).
  - Scripts `scripts/v2_union_r6_deep.py` (one CPU job on the stage-2 state) and `scripts/v2_union_curve.py` (one CPU job on `scratch/s2m3-union`). The options and rules: `configs/v2/union_search.yaml`, committed before the first run.
- **How the allocation stays cheap**:
  - A quota is a rank prefix of a file, so every union is a mask on the ranks the files already hold: nothing is generated again (as in v2-s1-m1's diagnosis).
  - For the allocation a pair's rank matters only through its band ceil(rank / 50). The pairs of all four weeks are counted by their signature, the vector of their twelve bands (packed into 36 bits), with one count per week; the labels are kept one by one with their bands. A step on a channel touches only the signatures and labels of its next band, and the pairs and label weights it newly covers give its gain. So a whole allocation to every maximum (73 steps), and each of the dozens of leave-one-out and add-one-in allocations, runs without reading the pairs again.
  - The RRF order needs the exact ranks. It is measured once per reported union, after the allocations, on each week's pairs kept on the job's local disk: one int64 key per pair orders it exactly as v2-s1-m1's sort (the float32 RRF score's bits, then the best rank, then article_idx), so the first 300 of a query come from one torch top-k per chunk. A laptop timing on a synthetic chunk of 13M pairs: about 0.2 s per union.
- **Checked by the tests**: the allocation on a week computed by hand (every step's gain, the tie, the free step, the budget readings); the RRF top against a direct np.lexsort of v2-s1-m1's order with many ties; the overlap against a direct count; leave one out, the proposed union and add one in by hand. On the tiny workspace, the reference (v1's six channels at v1's quotas) computed by the new code equals v2-s1-m1's measuring code (`hmrec.recall_diagnosis.measure`) on the same files: union recall, candidates and RRF hits. On the real data the job writes it next to v2-s1-m1's record (0.2524, 307.1, 0.5055, 0.2431).
- **Readings** (the user confirms or corrects them before phase 2a):
  1. **Candidates per query** are pooled by query over D1-D4 (all distinct pairs over all queries), as the union recall is; the weekly values are reported next to them. A budget is read at the last step whose pooled value is not above it.
  2. **A step that adds no pair** (its band is held by other channels already) adds no label either and is taken first, before any step with a gain; a tie of gains goes to the earlier channel (R1 ... R12).
  3. **Leave one out** runs the allocation without the channel to the same budget from the same start (R2 and R3 whole unless one of them is the channel left out). The union "with" is the twelve-channel curve at that budget.
  4. **Add one in** starts from R1-R6 allocated to the budget and adds, each time, the channel of R7-R12 whose allocation with the channels so far has the highest union recall at the budget.
  5. **The overlap** is given at each budget's quotas: per channel its rows, its rows no other channel returns, its recall alone and the recall of the labels only it returns, and every pair of channels' shared pairs.
  6. **v2's R6 at 1,000** is scored from v2's R6 vectors of each D week by the torch path on the CPU and written as `search/{fold}/r6_twotower.v2_1000.parquet`; its first 700 rows are compared with the file at 700, and a difference at a near-tie is reported, not fixed.
- **The job plan** (`results/v2_s2_m3/job_plan.csv`, written before any job): part A 2 jobs, 0.76-1.50 USD; part C 11 jobs, 1.60-2.72 USD; in all 13 jobs, 2.36-4.22 USD of the cap of 12. Part B is written on the laptop.
- **Part C's code** is written in phase 2b, after the user's choice of the budget, and runs from a new image of the series. Its design is in `docs/proposal.md` §5.6.
- **Reason**: the user's task for v2-s2-m3, and the rule that the options and rules are committed before the first run.

## 2026-12-04 v2-s2-m3: the user's answers to phase 1

The user approved phase 1 as written, with these answers:

1. **The F and V weeks are generated for each week's buyers.** The job reads the week's query list for that, records each read as "who buys, label sets dropped" (as v2-s1-m1 recorded the D weeks' query lists), and reads nothing else of an F or V week. Generation itself uses only data before the week's anchor. Why this is not a use of labels (`docs/proposal.md` §5.6): MAP@12 is defined over a week's buyers; the list only decides for whom candidates are computed, not what they are; and the full-customer run of stage 5 generates for everyone.
2. **The frozen candidates go into a new kept state, `states/s2m3-candidates`.**
3. **Part C's code comes with a second image tag of the series**, written while part A's jobs run, so that only the rebuild remains once the budget is chosen.
4. **The four readings** of the entry "v2-s2-m3 phase 1" are accepted as written.

- Phase 2a runs without waiting: commit, push, ci, the tag `image-v2-s2-m3`, part A, then a stop for the user's choice of the budget.
- **Reason**: the user's answer.

## 2026-12-04 v2-s2-m3: part C's code (written while part A ran)

Committed in `64870fb` before part A's curve job ended, as the user's answer 3 asked; ci passed on it. It runs from a second image of the series, built after the lock is committed, because every job reads the lock from the image's `configs/`.

- **The code** (`hmrec.frozen_candidates`, v2 code only; `docs/proposal.md` §5.6; AGENTS.md §5 lists its rules):
  - Part B: `lock` and `lock_inputs` (`scripts/v2_recall_lock.py`, on the laptop, on a clean tree). They write `configs/v2/recall.lock.yaml` once from committed files only: part A's row of the chosen budget, from `union_budgets.csv` (the twelve-channel curve) or `union_proposed.csv` (the allocation without the channels that failed inclusion); R7–R11's configurations from `configs/v2/recall_selected.yaml`; R6's and R12's base and update; and the sha256 of their kept models from the committed record copies of v2-s2-m1 and v2-s2-m2. Only channels with a positive quota enter the lock. A chain is in the lock only if its channel is.
  - Part C: `chains` (one GPU part job per chain, `scripts/v2_frozen_chain.py --chain r6|r12`), `week` (one CPU part job per F or V week, `scripts/v2_frozen_week.py --folds <week>`, each step in its own process) and `check` (`scripts/v2_frozen_check.py`). `infra/operate.sh` accepts the two part commands for `--part`.
  - Checked on the tiny workspace: both chains updated on D1 and all 15 steps of D2, and the check is ok in every row.
- **Two points where the code departs from the plan or from what the search left**:
  1. **R6's start model.** v2-s2-m1's update checkpoints (`search/D4/r6v2_model/D3.pt`) hold no model identity; its base checkpoints do. So part C loads the base (`search/D1/r6v2_model/epoch_2.pt`) with its sha256 and its identity checked against the job's tables. Then it loads the start's weights, after the start's sha256 is checked, and the shapes must match exactly (`hmrec.frozen_candidates.models.load_r6_start`). Every checkpoint the chain saves holds the identity.
  2. **The vectors of F1–V4 are computed by the week jobs, on the CPU**, from the committed chain model that predicts the week (its record and sha256 checked), one step per chain. The job plan put them in the chain jobs. This way the chain jobs only update, and every file of a week, its vectors included, is written by that week's own part job. The check job verifies that each week's vectors name the chain model they came from.
- **What it reads**: no label set, and no T week. Each week's query list (who buys, label sets dropped) and each update week's purchases are recorded before they are read (`hmrec.eval.label_access`: `FV_QUERY_LIST_PURPOSE`, `CHAIN_ROWS_PURPOSE`).
- **Reason**: the user's answer 3 of 2026-12-04; the identity check of every model loaded in v2.

## 2026-12-04 v2-s2-m3: part A's results

Two CPU jobs on 2026-12-04, image `image-v2-s2-m3` (commit `84a4877`). Both succeeded, and no memory line was passed. Their tables are copied into `results/v2_s2_m3/` (from `scratch/s2m3-union` and the stage-2 state's `union_r6_deep.csv`). The numbers are in `docs/final_report.md` §4.4.

- **Labels**: the label sets of D1–D4, read once each by the curve job, each read recorded before it (`label_access_union.csv`). The job for R6 at 1,000 read none.
- **v2's R6 at 1,000** (job `s2m3-r6-deep`, 272 s, 0.0591 USD computed) is in the stage-2 state as `search/{fold}/r6_twotower.v2_1000.parquet`. Its first 700 rows differ from the file at 700 in 56, 30, 55 and 68 queries, by 2 rows each: near-ties, reported and not fixed (reading 6). The process peaked at 22.84 GB on D3 and D4, of the line of 25 GB.
- **The reference equals v2-s1-m1's record**: 0.2524, 307.1, 0.5055, 0.2431.
- **The curve** (job `s2m3-union-curve`, 4,498 s, 0.9777 USD computed): 73 steps, from 55.2 candidates per query and a union recall of 0.0783 to 2,036.5 and 0.5962.
  - The budgets fall at steps 22 (800), 27 (1,000), 34 (1,200) and 49 (1,500), with union recall 0.4414, 0.4871, 0.5265 and 0.5616.
  - The job's log, per phase:
    - the pairs of D1–D4 at true peaks of 8.34, 8.67, 13.24 and 13.44 GB, and their signatures at 15.92 GB, by 06:15:36 (the job started at 06:05:12 UTC);
    - the four budgets' allocations, leave one out, inclusion and add one in, by 06:17:34;
    - the RRF pass, 109 unions per week, in 732.7, 662.8, 1,143.1 and 1,120.0 s, peaking at 16.21 GB;
    - the job ended at 07:20:10.
- **Inclusion, by the committed rule** (at least +1% pooled and higher in at least 3 of 4 weeks; for R7 and R11 also on their slice):
  - R7 stays at every budget: on its slice at all four, and on the whole union at 1,000 and 1,200.
  - R8, R9, R10, R11 and R12 fail at every budget. So the proposed union at every budget is the allocation of R1–R7.
  - R12 changes the union recall by −0.31%, −0.04%, +0.66% and +0.67% at the four budgets. With R12 the RRF Recall@300 is higher at every budget (0.2810 against 0.2746 at 800, 0.2772 against 0.2541 at 1,200). RRF Recall@300 is reported and is not part of the rule.
- **The allocation gives some v1 channels no places**, although the rule never drops R1–R6. A channel without places is not in a locked union.
  - R1 has none at 800 in both forms, and none at 1,000 in the curve's union.
  - R4 has none at 800 or 1,000 in both forms, and none at 1,200 in the curve's union.
- **A defect in a written table**: `union_overlap_channels.csv` has its columns `rows_per_query` and `unique_rows_per_query` written as `np.float64(...)`, the repr of a numpy number, not as a plain number. The values are right; the table is kept as written. The writer (`hmrec.union_search.tables.overlap_channel_rows`) now converts to float first, and a test checks that every value is a plain number. No later run of the curve is planned.
- **The user chooses the budget** from these tables (the user's decision of 2026-12-04). Part B writes the lock from the chosen row; parts C and D follow.
- **Reason**: the user's task for v2-s2-m3, phase 2a.

## 2026-12-05 v2-s2-m3: part A is run again at a uniform ceiling (a redesign after results were seen)

**This is a change made after part A's results were seen** (the user's decision of 2026-12-05). The first run of part A (`docs/decisions.md`, 2026-12-04, "v2-s2-m3: part A's results") cannot support the choice of the budget and the union, for three reasons the user gave:

1. **The channels had unequal maximum cutoffs** (R6 1,000, R12 400, R1 300, ...). R12 reached its maximum at step 21 while its gain per added candidate was still above R6's next step: 0.0261 against 0.0253 union recall per 100 added candidates per query (derived from `results/v2_s2_m3/union_curve.csv`: the change in recall over the change in candidates per query of steps 21 and 22, times 100). R6 and R1 also reached their maxima before the budget of 1,500. R12's inclusion verdicts at 1,200 and 1,500 are therefore conditional on its cap of 400.
2. **The single-channel recalls come from three milestones at different K**, so the channels cannot be compared side by side.
3. **Nothing answers "what if only one channel were used"**, which is the argument for having several channels at all.

- **What changes**: part A runs again with the same ceiling and the same K grid for all twelve channels (`configs/v2/union_ceiling.yaml`, committed before the first run; nothing is added or changed after a result). The first run's tables stay in `results/v2_s2_m3/` and in `docs/final_report.md` §4.4, labelled as the first run and **not used for the decision**.
- **What does not change**:
  - the selection rule (`configs/selection_rule.yaml`) and the inclusion rule of the user's decision 3;
  - the start of decision 2: R2 and R3 whole at their cap of 100;
  - the step of 50, the RRF order, the slices and the reference;
  - part C's code. No lock is written and no part C job runs until the user chooses again.
- **Scope**: D1–D4 only; the label sets of D1–D4 only, each read recorded first, with the purpose "the union at a uniform ceiling"; no F, V or T label.

**The design (phase 1)**:

- **Generation**: all twelve channels with their selected configurations, for every query of D1–D4, up to 1,500 rows per query.
  - R1–R5: v1's lock with only the quota changed.
  - R6 and R12: the week's vectors of the stage-2 state (v2's R6, R12's kept chain), over A(a), by the torch path on the CPU.
  - R7–R11: `configs/v2/recall_selected.yaml` with only the quota changed; R7 with v2's R6 vectors.
  - R2 and R3 are generated without their cap of 100.
  - No statistics window, pool, neighbour count or model setting changes. A channel returns what exists.
- **Limits inside the configurations** that keep a channel below 1,500 rows (reported, not changed):
  - R4 keeps 100 neighbours per seed (K_n), so a customer with fewer than 15 seeds has fewer than 1,500 rows.
  - R10 keeps 250 neighbours per seed, so fewer than 6 seeds give fewer than 1,500 rows.
  - R7's pool is the articles first sold in the 14 days before the anchor.
  - R2 returns only articles the customer bought in 365 days; R3 only siblings of the product codes bought in 180 days, within A(a).
  - R8 returns only articles of the customer's departments with a sale in the last 7 days.
  - R5 gives no rows to a customer without a purchase in its 180-day window; R9 and R12 none to a customer without history.
  - R1, R6, R9 and R12 score A(a); R11's pool is the articles sold in the 28 days before the anchor. The pool sizes are a table of the run.
- **Memory**: each channel is generated by chunks of 5,000 queries and written one part per chunk, as soon as the chunk is complete (`hmrec.union_search.parts`). R4's neighbour tables and R5's fit are built once per week; R5 is fitted again because its factors were not kept. Every chunk of the union reads one part of each channel. The allocation's material (the band signatures of the pairs, and the labels' bands) is counted chunk by chunk, so no job holds a whole week of a channel or of the union's pairs. The 25 GB line stays as the safety line; every step and job records its peak.
- **Check**: each new file's first rows are compared with the channel's old file at its old maximum cutoff, chunk by chunk, as `union_r6_deep.csv` did. Differences at near-ties are reported, not fixed.
- **Table 1** (`channel_recall_at_k.csv`, long format): each channel alone at K = 12, 20, 30, 50, 100, 200, ..., 1,500, pooled and per week:
  - recall@K, rows per query, the fill rate, new-article recall, no-history recall and the share of queries with a hit;
  - once per channel and week, coverage and MAP@12 of its own order;
  - the pools; the check values (R6@1,000 0.4797, R12@400 0.2950, R1@300 0.1652, R5@100 0.1081, R4@50 0.0676, R2@100 0.0443, R3@100 0.0344, from `union_overlap_channels.csv`);
  - R2's and R3's gain from K = 100 to their exhaustion, flagged above 0.001 for the user's decision.
- **Table 3**: the allocation from R2 and R3 whole, every other channel from 0 to 1,500, in steps of 50. It stops at its first step above 1,500 candidates per query, and every step reports its gain per 100 added candidates. It also records each channel's step at its ceiling, if any.
  - The budgets are 300, 500, 800, 1,000, 1,200 and 1,500.
  - At 800, 1,000, 1,200 and 1,500: leave one out, inclusion, the proposed union, add one in.
  - The per-channel table covers both the curve's union and the proposed union, now with the share of a channel's rows that R6 also returns.
- **Table 2** (`single_vs_union.csv`), at each budget:
  - R6 alone and R12 alone at K = B;
  - every channel but R6 allocated to B;
  - all twelve (the curve).
- **RRF Recall@300** is measured only for the reference, Table 2's allocations, Table 3's budget rows, the proposed unions and add one in: about 40 unions instead of the first run's 109. A channel alone keeps its own order under RRF, so its RRF Recall@300 is its recall@300 of Table 1.
- **Where the files go**: a scratch state, `scratch/s2m3-ceiling`.
  - Estimate: 15–30 GB of candidates, from 5.29 bytes per row measured on v2's R6 at 1,000 (+2,072,326,177 bytes for 391,681,000 rows, `v2-state-size` before and after; derived) and the expected rows per channel. Add 2–6 GB of material.
  - Kept states are not touched. After the user accepts the result, the files the lock does not need are listed and deleted only on the user's word.
- **Jobs** (`results/v2_s2_m3/job_plan.csv`, rows "A2", written before any job): one CPU job per D week (`scripts/v2_ceiling_week.py`, `--part`, up to 3 side by side), then one CPU job for the tables (`scripts/v2_ceiling_tables.py`).
  - Nothing needs the T4.
  - Plan: 5 jobs, 165–270 minutes, 2.1518–3.5212 USD, under this run's cap of 4 USD and the milestone's 12 USD (1.0368 spent).
  - A job above twice its planned high stops the run for the user.
- **Changes to the first run's code**, which keep its results:
  - The RRF key holds the best rank in 11 bits, for ranks up to 1,500. The first run's quotas were at most 1,000. The test that expected 1,024 to be refused encoded the old limit; it now refuses 2,048 and checks the order with ranks up to 1,496.
  - The allocation records each step's gain and can stop above a number of candidates (`run_allocation(..., stop_above)`, `Allocations(..., stop_above)`). Without it, it runs as before.
  - A week's material (`allocate.WeekMaterial`) is the one path to the allocation's data: the first run's builder goes through it, and the first run's tests pass unchanged.
  - The pairs can be built from rows already read (`pairs.pairs_from_rows`, `chunk_labels`).
  - An unmeasured RRF value is written empty.
  - `infra/operate.sh` accepts `scripts/v2_ceiling_week.py --folds <week>` as a part job.
- **Checked by the tests**:
  - **End to end on the tiny workspace** (`tests/unit/test_union_search_ceiling_run.py`):
    - R1–R5 generated chunk by chunk equal v1's frozen files in their first rows;
    - Table 1's recall@K equals a direct computation from the whole parts;
    - the material counted chunk by chunk equals the first run's material from a week's whole pairs;
    - a channel alone in Table 2 has its RRF Recall@300 equal to its Table 1 recall;
    - every label read is recorded.
  - **Hand-computed checks**: the part writer, Table 1's sums, AP@12 against `hmrec.eval.metrics`, the exhaustion rule, the signature counter, the gain and the stop of the allocation.
- **Reason**: the user's decision of 2026-12-05.

## 2026-12-05 v2-s2-m3: phase 2 of part A's second run approved, with three additions

The user approved phase 2 as designed and accepted the twelve readings of phase 1 (as stated in the session). The user added three things that do not change the design. All three were written before any job of the second run:

1. **R5 is fitted again**, so its rows may differ from its frozen file by more than near-ties.
   - Each week job reports the share of the old file's first 400 rows that are also among the new file's first 400. The share is of rows, (query, article) whatever the rank, pooled over the week's queries; the mean of the per-query shares is reported too.
   - Each week job also reports R5's recall@100 and recall@400, old file against new.
   - The run goes on only if R5's pooled recall moves by less than 2% relative at both depths. Otherwise it stops before the allocation, because that would point to a configuration difference, not to fit noise (`refit_check` of `configs/v2/union_ceiling.yaml`; `ceiling_refit.csv`). The share of the old rows kept is reported for every channel at its old depth.
2. **The tables job computes Table 1 and the check values first.** A check value not equal to four decimals stops it before the allocation, unless the channel is R6 or R12 (near-ties) or R5 (the new fit) (`check_exempt`; `hmrec.union_search.channel_table.gate_failures`).
3. **The fourth week job starts as soon as one of the first three ends.**

- The stop rules stand: a job above twice its planned high stops the run (each job's time limit is set to twice its planned high); no lock; no part C job; no label outside D1–D4.
- **Reason**: the user's approval of 2026-12-05.

## 2026-12-05 v2-s2-m3: part A's second run, the results

Five CPU jobs on `c4-highcpu-16` on 2026-12-05: the four week jobs (`scripts/v2_ceiling_week.py`, image `image-v2-s2-m3-2`, commit `cf5b536`; D4 started when D1 and D2 had ended, the user's addition 3) and the tables job (`scripts/v2_ceiling_tables.py`, image `image-v2-s2-m3-3`, commit `4da3432`). All five succeeded, and no memory line was passed. Their tables are copied into `results/v2_s2_m3/` from `scratch/s2m3-ceiling`; the numbers are in `docs/final_report.md` §4.4 (Tables 9–20).

- **Labels**: the label sets of D1–D4, read once by each week job and once by the tables job, each read recorded before it (`label_access_D1.csv` … `_D4.csv`, `label_access_tables.csv`). No other label was read.
- **A change before the tables job, for memory only** (commit `4da3432`). After the week jobs the four weeks held 49,031,380, 52,067,777, 72,571,657 and 71,367,183 signatures. The allocation's band index (`hmrec.union_search.allocate`) listed, for every channel, its band 0 too: the signatures without a row of that channel, which no step reads. At that size this was about 8 GB (the commit's estimate). Band 0 now holds no list, the rows are int32 (the index refuses 2^31 signatures or more), and the pairs a union covers are summed with a mask instead of a copy of the covered rows. The allocations and values are unchanged by construction (the same rows in the same order; integer sums); a test compares every band with a direct search. The tables job's true peak was 16.82 GB after the merged material (197,058,632 signatures, 1,506,571 labels) and the allocations, and 18.64 GB at most, in the RRF pass of D4.
- **The gates passed**: the seven check values equal the first run's to four decimals; R5's refit gives the same recall at 100 and at 400, pooled and in every week (relative difference 0).
- **The prefix checks**: R1–R4 and R7–R11 have no differing row in any week. R6 (at 1,000) differs in 53, 39, 52 and 77 queries, R12 (at 400) in 17, 27, 33 and 39, R5 (at 400) in 1, 7, 6 and 3. Every differing query differs by one article at the old file's last rank: 2 differing rows, and one old row fewer kept per differing query. These are near-ties at the old file's cut, reported and not fixed, as in the first run.
- **The results**:
  - **No channel reached 1,500 in the curve.** The curve stopped at step 47 (1,508.8 candidates per query), with R6 at 1,200, R12 at 900 (850 at step 46), R1 and R7 at 100, R5 at 50, R2 and R3 whole at 100, and R4 and R8–R11 at 0.
  - The curve equals the first run's to step 23. At step 24 it gives R12 its 450th place, which the first run's cap did not allow.
  - At 800, 1,000, 1,200 and 1,500 its union recall is 0.4414, 0.4895, 0.5245 and 0.5727.
  - **Inclusion, by the committed rule**: R7 stays at every budget; R8, R9, R10, R11 and R12 fail at every budget, as in the first run. R12 changes the union recall by −0.31%, +0.44%, −0.07% and +0.43%. So the proposed union is the allocation of R1–R7: 0.4428, 0.4873, 0.5249 and 0.5702.
  - **One channel against many** (Table 2): at every budget the twelve channels are 1.02–2.66% above R6 alone at K = B; R12 alone is 6.97–8.00% below R6 alone; every channel but R6 is 1.21–5.28% below R6 alone. The RRF Recall@300 of the twelve channels is 0.2721–0.2868, against R6 alone's 0.2755.
  - R2's and R3's gains beyond 100 (0.00013 and 0.00043) are below the flag of 0.001.
- **Two departures from the plan**:
  1. **The tables job ran 152.0 minutes, 1.90 times its planned high of 80.** This is under the stop rule of twice the planned high. The allocations took 59.5 minutes, against 2.0 in the first run, and the log does not split them further. The RRF pass took 87.1 minutes for 22 unions, about 2.9 s per chunk and union against the first run's 0.41 s, on which the plan was built.
  2. **The run's computed cost, 4.2202 USD, passed its cap of 4 USD by 0.2202 USD.** The tables job's time limit was set to twice its planned high (160 minutes), as the stop rule says. After the week jobs (2.2375 USD) the cap left 1.7625 USD, 135 minutes. The planned total was 3.2808 USD, under the cap, but the limit allowed more than the cap had left. **From now on a job's time limit is the lower of twice its planned high and what the cap has left.** The milestone's cap of 12 USD holds: 5.2570 USD for seven jobs.
- **The scratch state** `scratch/s2m3-ceiling`: 1,223 objects, 24,991,873,183 bytes (`v2-state-size`). It stays until the user has accepted the result. Then the files the lock does not need are listed, and they are deleted only on the user's word.
- **Next**: the user chooses the budget and the union. No lock is written and no part C job runs before that.
- **Reason**: the user's approval of phase 2 (2026-12-05).

## 2026-12-06 v2-s2-m3: the user's choice of the union, and what parts B and C do with it

- **The choice** (the user, 2026-12-06): the lock is the proposed union of part A's second run at the budget of 1,500 (`results/v2_s2_m3/ceiling_proposed.csv`, step 33): R1 100, R2 whole (cap 100), R3 whole (cap 100), R5 100, v2's R6 1,350, R7 100. R4 and R8–R12 are not candidate sources: that is the committed rule's verdict, now at equal ceilings. The full argument, with the numbers of the table the user added to part B's check, is written in part D's entry and in `docs/final_report.md` §4.4.
- **The lock is an upper bound with four nested depths.** The proposed unions at 800, 1,000 and 1,200 have quotas at most those at 1,500 for every channel, and a quota is a rank prefix of the channel's list. So each shallower union is the 1,500 union's rows within its quotas, and stage 3 can read Recall@300 at each depth from one scored table and decide the depth on the F weeks. The lock names the four depths with their quotas and values, R6's model (sha256) and update, the table with its sha256, the commit and the date of the choice. A section `not_candidates` lists R4 and R8–R12 with their selected configurations and R12's chain, marked "not candidates; kept for stage 3's decision on feature sources".
- **Part B's check** (`hmrec.union_search.lock_check`, `scripts/v2_lock_check.py`, `configs/v2/lock_check.yaml`): one CPU job on `scratch/s2m3-ceiling`. The lock is applied to the D weeks' files of that state, and each depth must reproduce its row of `ceiling_proposed.csv` within a relative 1e-9 (all six measures, pooled and per week, and the quotas). If a row differs, part C does not start. The same job writes the table of the user's addition (`outside_lock.csv`), which selects nothing. For each channel outside the lock at K = 50, 100, 200 and 500, it gives: the rows per query, the rows not in the locked union, the union recall gained, the gain per 100 added candidates, and the gains on the two slices, pooled and per week. It also gives R6's own last steps of 50 up to 1,350 for comparison. The job reads the label sets of D1–D4 only, each read recorded first.
- **Part C, changed before any of its jobs**:
  1. Only R6's chain continues, on the T4. R12's chain is not continued.
  2. A generated week (F1–F4, V1–V4) is written as one part per chunk of 5,000 queries, as in the second run.
  3. R5's factors of each generated week are kept in the state (`search/{week}/r5_factors/`: every article, and the week's query customers), so deeper rows of R5 can be read later from the same fit.
  4. The D weeks' files of the six channels go into `states/s2m3-candidates`, cut at the locked quotas from the second run's parts and checked against their records. Nothing of them is generated again and no label is read. The second run's parts hold the deeper rows, and that state stays.
  5. The check of part C covers the twelve weeks, the union's candidates per query at the four depths (for a D week, equal to the second run's table), and R6's chain.
- **The job plan** was appended to `results/v2_s2_m3/job_plan.csv` before any job of parts B and C. It is scaled by rows and queries from the second run's measured rates, not by an earlier unit time, and it replaces the part C rows of 2026-12-04. Planned: 2.84–4.46 USD for 15 jobs, against the 6.74 USD the milestone's cap of 12 USD has left. Each job's time limit is the lower of twice its planned high and what the cap has left.
- **The scratch states**: `scratch/s2m3-ceiling` is not deleted (all twelve channels at 1,500 for D1–D4, which stage 3 may use as feature sources). The files of the first run's scratch state are listed for the user, who decides whether to delete them.
- **Reason**: the user's choice of 2026-12-06 and its two additions.

## 2026-12-06 v2-s2-m3: the union is locked: the argument

The lock `configs/v2/recall.lock.yaml` (written once from commit `3adce9e`, sha256 `87bdb018…332e`) is the proposed union of part A's second run at 1,500: R1 100, R2 whole (cap 100), R3 whole (cap 100), R5 100, v2's R6 1,350, R7 100. **Part B's check passed**: one CPU job on `scratch/s2m3-ceiling` (image `image-v2-s2-m3-4`, commit `ded7b6d`, 1,088 s, 0.2365 USD computed) applied the lock to the D weeks' files. All 168 rows of `results/v2_s2_m3/lock_check.csv` equal `ceiling_proposed.csv`: the quotas of the four depths, and the six measures at each depth, pooled and per week. The largest relative difference is 7.8e-13. The job read the label sets of D1–D4 once each, each read recorded first (`label_access_lock_check.csv`). The argument for the choice, as the user asked it to be written (the tables are `docs/final_report.md` §4.4, Tables 10, 16, 21–23):

- **a. Why six channels.**
  - The allocation gives each step of 50 places to the channel with the highest gain in union recall per added candidate. So a channel is left out when the hits it would add are already found by the channels in the union, not because it is weak alone.
  - In the locked union (`ceiling_channels.csv`, proposed, 1,500), per query:

    | Channel | Quota | Rows | Rows no other channel returns | Recall alone | Recall only it returns | Share also in R6 |
    |---|---|---|---|---|---|---|
    | R1 | 100 | 100.0 | 23.1 | 0.0739 | 0.0037 | 0.737 |
    | R2 | 100 | 23.7 | 14.9 | 0.0443 | 0.0034 | 0.335 |
    | R3 | 100 | 31.6 | 15.3 | 0.0344 | 0.0037 | 0.455 |
    | R5 | 100 | 81.9 | 17.3 | 0.1081 | 0.0029 | 0.756 |
    | R6 | 1,350 | 1,350.0 | 1,183.4 | 0.5401 | 0.3566 | 1.000 |
    | R7 | 100 | 100.0 | 66.9 | 0.0318 | 0.0121 | 0.299 |

  - The worked example is R5. Alone it finds 0.1081 of the labels, more than R1, R2, R3 or R7 alone. But only 17.3 of its 81.9 rows are its own, the labels only it finds are 0.0029 of the union recall, and 0.756 of its rows are also R6's.
- **b. Why each channel outside the lock is out** (`outside_lock.csv`, the user's addition: each channel added to the locked union at K; it selects nothing; the gain per 100 is the union recall gained over the added candidates per query, times 100):
  - **R4: its first rows are already in the union.** Of its first 50 rows (44.9 per query), 9.2 are not in the union. They gain 0.0012 union recall, 0.0132 per 100: just below R6's last step, 0.0143. At K = 100 the gain per 100 is 0.0105, at 500 0.0068.
  - **R12: interchangeable with deeper R6.** Of its first 100 rows (92.4) only 1.0 is not in the union, and of its first 500 (462.1) only 34.6. **These few rows gain more per added candidate than R6's last step**: 0.0274 per 100 at K = 100 and 0.0192 at 500. But their whole gain is small: 0.0003 and 0.0067. At equal budgets, with equal ceilings, the union with R12 differs from the union without it by −0.31%, +0.44%, −0.07% and +0.43% at 800, 1,000, 1,200 and 1,500, because without R12 R6 takes its places. The committed rule (at least 1% higher, and higher in 3 of 4 weeks) drops it. **It is out by the rule, not because its rows are worse.**
  - **R8 and R11: new rows with a lower gain than R6's next step.** R8 gains 0.0130 per 100 at K = 50 and 0.0122 at 100; R11 0.0116 and 0.0117. R6's step to 1,350 gains 0.0143; its next step was not measured, and R6's gain falls step by step. R11's rows carry the new-article slice: at K = 100 they add 0.0454 new-article recall.
  - **R9 and R10: new rows with few hits.** R9's first 50 rows hold 28.2 new rows per query at 0.0071 per 100, and R10's 17.5 at 0.0072: half of R6's last step.
- **c. The margins are small.**
  - R6's last five steps (1,100 to 1,350) gain 0.0161, 0.0157, 0.0151, 0.0145 and 0.0143 per 100 added candidates.
  - The channels left out gain, at K = 50: R12 0.0274 (on 0.3 added candidates), R4 0.0132, R8 0.0130, R11 0.0116, R10 0.0072, R9 0.0071.
  - The weeks overlap: R4 0.0125–0.0150 and R8 0.0108–0.0181, against 0.0133–0.0150 for R6's last step.
  - **The six channels are the cheapest way to this recall on D1–D4. That is not a finding that the other channels are useless.**
- **d. A candidate source is not a feature source.**
  - The lock decides only which pairs are candidates.
  - The channels' own MAP@12 (`channel_coverage.csv`): R2 0.0202, R9 0.0173, R5 0.0170, R12 0.0157, R6 0.0150, R4 0.0133. So R4, R5, R9 and R12 are precise at the top although they add few candidates.
  - Whether their ranks and scores become features is stage 3's decision. The lock keeps their configurations (`not_candidates`), and `scratch/s2m3-ceiling` keeps all twelve channels at 1,500 for D1–D4.
- **e. Why several channels at all.**
  - Table 10 (`single_vs_union.csv`): all twelve are 1.02–2.66% above R6 alone in union recall at the same budget. The locked union at 1,500 is 1.5% above R6 alone at 1,500 (0.5702 against 0.5619, derived). So total recall is a weak argument.
  - **The argument is the new-article slice**: 0.5718 against 0.4512 for R6 alone at 1,500.
  - **And the precision at the top**: R2's MAP@12, 0.0202, is above R6's, 0.0150.
  - The RRF order settles nothing: the locked union's RRF Recall@300 is 0.2525, below R6 alone's 0.2755, and the curve's union with R12 at 850 has 0.2757. RRF is not how the union will be ranked.
- **f. Why 1,500 and why an upper bound.**
  - **The curve has no knee**: the gain per 100 added candidates falls slowly from 0.0253 at step 22 (the last step not above 800) to 0.0137 at step 46 (the last not above 1,500).
  - **The first run's drop after 1,200 came from R6's cap of 1,000**, and the recommendation of 1,200 made after the first run rested partly on it.
  - **So the D weeks cannot choose the budget.** The proposed unions at 800, 1,000 and 1,200 are nested inside the one at 1,500, so stage 3 reads Recall@300 at each depth from one scored table and decides the depth on the F weeks.
  - **1,500 is the ceiling the user set**; nothing above it was evaluated.
- **g. The options and the choice.**
  - **A: the six channels as evaluated. Chosen.**
  - **B: A plus R4 at 50** (9.2 more candidates per query, +0.0012 union recall). Not chosen: that union was not evaluated as a whole, and the gain is negligible.
  - **C: head quotas for R8–R12.** Not chosen: these channels failed the committed rule.
- **h. What this decision does not show.**
  - Every verdict is on recall, not on MAP@12.
  - Popularity alone (R1) reaches 0.4379 recall at 1,500, so deep recall is partly popular articles.
  - The allocation is greedy and not the best union at every budget.
  - R4's and R10's neighbour limits (100 and 250 per seed) keep their lists at 936.7 and 939.9 rows per query on average at K = 1,500.
  - Customers without history get nearly the same recall from R6 and R1 (0.4662 and 0.4667 at 1,500).
- **Reason**: the user's choice of 2026-12-06 and its additions 1 and 2.

## 2026-12-06 v2-s2-m3: parts C and D, the results

- **Part C ran on 2026-12-05 (UTC)**: 14 jobs from the image `image-v2-s2-m3-4` (commit `ded7b6d`, the lock's commit). They were R6's chain on `n1-standard-8` with one T4; then the four D-week copies, the eight F- and V-week jobs (up to three at once) and the check, all on `c4-highcpu-16`. All succeeded, and no memory line was passed (a step's true peak at most 2.71 GB). Records: `results/v2_s2_m3/` (`chain_r6.csv`, `frozen_generation_*.csv`, `frozen_check.csv`, `chain_check.csv`, the label-access tables, `state_records/s2m3-candidates/`). Numbers: `docs/final_report.md` §4.4, Tables 24–27.
  - **R6's chain**: from the lock's model that predicts D4 (`f617b301…`), the update `lr3e-4_e2` on D4, F1–F4 and V1–V3: 2,357,740 new rows, 273.7 s of updates. Its F1–V3 rows equal v1's chain's (`results/m6_twotower_chain.csv`). R12's chain was not continued.
  - **The D weeks** were copied from `scratch/s2m3-ceiling`, each folder checked against its record and cut at the locked quotas. **The eight generated weeks** got each week's buyers' candidates at the locked quotas, one part per chunk of 5,000 queries, with R5's factors kept.
  - **The check**: all 148 rows are ok. For every D week the union at each depth equals the second run's candidates per query. At 1,500 the generated weeks hold 1,474.9–1,499.5 candidates per query.
  - **Labels**: no label set of an F or V week was read and no T week was touched. The reads were the eight weeks' query lists (who buys) and the chain's eight reads of a week's purchases, each recorded first.
- **The plan against actual**:
  - Parts B and C: planned 2.84–4.46 USD for 15 jobs (scaled by rows and queries, written before the jobs); they cost 1.0122 USD computed (0.23–0.36 of the plan). The plan's rates held work this run did not do (the prefix checks, rows down to 1,500), and its fixed time was mostly outside a job's run time.
  - **The milestone**: 22 jobs, 28,814 s, 6.2691 USD computed of its cap of 12; its parts' plans summed to 5.75–9.48 USD.
  - **Stage 2**: 91 jobs, 19.1505 USD. **v2 so far**: 111 jobs, 21.7669 USD of the budget of 100 USD.
- **Part D**: `docs/proposal.md` §5.6 is closed and §6 updated: "the candidate budget" is removed, and two open points are added (the depth the pre-ranker reads, decided in stage 3 on the F weeks; whether channels outside the union, or deeper rows of its channels, give features). `docs/final_report.md` §4.4 has the choice and its argument (Tables 21–23), parts B and C and the plan against actual (Tables 24–27), and §4.5 the close of stage 2 (Table 28). §8 adds six limits, and §9 adds the milestone, its unit costs and the lesson on planning from data size. `docs/status.md` is rewritten.
- **The scratch states**: `scratch/s2m3-ceiling` stays (the user's instruction: all twelve channels at 1,500 for D1–D4, which stage 3 may use as feature sources). The first run's state, `scratch/s2m3-union`, holds 14 objects (127,658 bytes, `v2-state-size`): its nine tables, all copied into `results/v2_s2_m3/union_*.csv` and `label_access_union.csv`, and its job's two run-once records. Nothing of it is deleted unless the user says so.
- **Next**: the merge of `v2-s2-m3-union` into `main` (fast-forward, no tag), after its `ci` run passes. Stage 3 does not start.
- **Reason**: the user's choice of 2026-12-06.

## 2026-12-06 v2-s2-m3: the first run's scratch state deleted

- **Decision**: `scratch/s2m3-union`, the state of part A's first run, is deleted (the user's answer of 2026-12-06 to the question asked at the close). `scratch/s2m3-ceiling` stays.
- **Before the deletion**: the state's small records were downloaded again (`v2-download-records`). They are 11 files and 127,658 bytes: all the bytes of its 14 objects, the other three being empty folder markers.
  - Its nine tables are byte-identical to `results/v2_s2_m3/union_*.csv` and `label_access_union.csv`.
  - Its two run-once job records were copied into `results/v2_s2_m3/state_records/s2m3-union/jobs/`.
- **The deletion**: `infra/operate.sh v2-delete-scratch s2m3-union`. After it, `v2-state-size` gives 0 objects. `scratch/s2m3-ceiling` holds 1,228 objects and 24,991,905,744 bytes: its 1,223 objects of 2026-12-05 plus part B's check's three tables and two job records (32,561 bytes).
- **Reason**: nothing of the state is needed by the lock or by stage 3, and its records are in the repository.

## 2026-12-06 Stage 3 starts: the plan of the stage and the user's six decisions

- **Decision**: the plan of stage 3, pre-ranking, as the user approved it on 2026-12-06 (`docs/proposal.md` §5.7):
  - **Goal**: cut the locked union (about 1,493 candidates per query) to the top 300 per query; the cut of 300 is fixed.
  - **Weeks**: to predict week w the pre-ranker is trained on the candidates and labels of the four weeks before w (F1 from D1–D4, F2 from D2–D4 and F1, F3 from D3, D4, F1, F2, F4 from D4 and F1–F3); selection is on F1–F4; no label of a V or T week is read in stage 3.
  - **Arms**: RRF, the R6 order and a linear model are baselines; LightGBM and a COLD-MLP are the two learned arms, neither the main model in advance. The rule chooses; a tie goes to the cheaper arm.
  - **Features**: lookups and dot products only, one base group and four optional groups G1–G4; candidates only from the six locked channels; R4 and R12 only score pairs that are already candidates.
  - **Selection**: Recall@300 pooled by query over F1–F4, `configs/selection_rule.yaml` unchanged.
  - **Slice gates, depth, queries**: as the user's decisions 3–5 below.
  - **Milestones**: m0 the table, its sources, the samples, the untrained baselines and the unit times of the two learned arms; m1 the search config committed first, then the learned arms, the feature groups, the depth and the gates, and the user's review; m2 the lock and the top-300 panels of F1–F4.
- **The user's six decisions of 2026-12-06**:
  1. **All four feature groups are tested** (G1 the dense dots of R6 and R5, G2 the customer-by-category affinity, G3 R4's pair score, G4 R12's dot).
  2. **The COLD-MLP is added** as a comparison arm, ported from the reference repository. This changes the earlier design, which left it out (`docs/decisions.md`, 2026-12-02, decision 1: "COLD-MLP" was listed among the reference's protocol differences).
  3. **The gate at 0.8**: the new-article and the no-history retention at 300 must each be at least 0.8 times the arm's overall retention; an arm that wins and fails a gate is reported to the user.
  4. **The depth rule**: the model scores the 1,500 union once and Recall@300 is read at the lock's four nested depths; the depth is the shallowest one that no deeper depth beats by at least 1% and in at least 3 of 4 weeks; the model is then trained again at that depth to confirm.
  5. **All queries**: evaluation is on all queries; sampling queries is a fallback only if a plan made from m0's measured unit times exceeds the cap, and then the work stops and the user is asked.
  6. **The cap of the stage is 20 USD** (m0: 5 USD).
- **Reason**: the user's plan of 2026-12-06.

## 2026-12-06 v2-s3-m0 phase 1: the table, the sources, the samples, the baselines and the unit times

- **Decision**: m0 is built as `docs/proposal.md` §5.7 describes: `configs/v2/preranking.yaml`, `configs/v2/preranking_columns.yaml` (every column of the table with its group, type and definition), the package `hmrec.preranking`, the label entry `hmrec.eval.df_week_labels` (D and F weeks only, each read recorded first), five scripts (`v2_prerank_chain.py`, `v2_prerank_week.py`, `v2_prerank_lgb_timing.py`, `v2_prerank_cold_timing.py`, `v2_prerank_tables.py`), and four part jobs added to `infra/operate.sh v2-submit`. No new Python or OS package.
- **Code taken from the reference repository** (`../hm_recsys_v2`, commit `1de8da3cf8034ecc3638b2070bd463e5417cded1`): `src/hmrec/neural_preranker/model.py` (`ColdMlpPreRanker`, `_ResidualLayer`, `ranking_loss`) as `hmrec.preranking.cold_mlp`; `preprocess.py` (the finite-only moments, the clipped z-scores with missing flags), `batches.py` (whole-query batches), `train.py` (AdamW, the weeks in a seeded order each epoch) and `scoring.py` (scoring in blocks) as `hmrec.preranking.cold_timing`. Departures: the number of value and category columns comes from the settings (the reference fixed 34 and 3); the moments are computed from the training rows held in memory; the model is not kept (time only).
- **The readings I had to choose** (each open to the user's correction before phase 2):
  1. **The state**: one new kept state, `states/s3m0-prerank`, for the sources, the F weeks' tables and every sample; **planned** at 37–73 GB (about 0.69–1.36 USD a month at rest), measured in phase 2.
  2. **The D weeks: the sampled rows only**, with every column. Each D chunk's full pairs are built in memory, and the RRF check, the misses and the draw run on all of them; features are computed for the sampled rows only. The alternative, a full D table in a scratch state, would cost about 0.36–0.63 USD more compute and 29–59 GB more storage (0.55–1.1 USD a month while kept). So the D check is "from the table's code" on every pair, not from a stored D table.
  3. **One physical table**: the lookups are joined onto every row, not kept as separate tables.
  4. **Column names**: v1's name and definition wherever `configs/features.yaml` has the feature (by import of v1's functions); new names otherwise:
     - `wals_score`, `tt_score`: the raw scores of R5 and R6;
     - `r7_rank`, `r7_score`;
     - `item_momentum_3d`;
     - `icf_pair_score`: R4's score of any pair (v1's `icf_score` is R4's score only for R4's own candidates, so it is not reused);
     - `seq_dot`.

     A rank is float32 with NaN for "not returned" (v1's convention); the depth is stored as the budget (800, 1000, 1200, 1500).
  5. **RRF at a depth** (baseline and check) uses that depth's quotas, as the lock's table did; the table's `rrf_score` is the 1,500 union's. **The R6 order** is tt_dot descending, then article_idx; a pair without a dot comes last.
  6. **Retention and slices**: stage 2's definitions. A slice's retention is its Recall@300 over its own union recall at the same depth. New-article values are pooled by label, no-history values by query.
  7. **Momentum** is R11's formula; it gives 0 for an article without a sale in the last 3 days.
  8. **R4's pair score** uses R4's kept Top-100 active neighbours per seed; a pair outside them is NaN.
  9. **The dot check**: tt_dot must equal R6's stored score within 1e-5 × max(1, |score|) on every week. The candidates were scored by the torch path, the table by `hmrec.vectors.dot_pairs`. wals_dot is checked the same way on the F weeks only: the D weeks' factors are the new fit, and `r5_refit_{week}.csv` reports its differences.
  10. **R12**: the chain runs on the T4; the F weeks' vectors are computed on the CPU in each F week's job.
  11. **The timing runs**:
      - both use the base group's raw values, without normalising within a query (that is m1's choice);
      - both use 80 negatives per positive;
      - LightGBM gets the three codes as categorical features and its own defaults otherwise;
      - the COLD-MLP's CPU run trains one epoch and scores nothing;
      - `read_seconds` includes the reading of the target's table.
  12. **The misses** add the customer's history slice as a fourth classification (the user named "customers without history").
  13. **Order of the jobs**: R12's chain and the D weeks first, then the RRF check on the laptop (`scripts/v2_prerank_tables.py --stage check`). **The F weeks run only after the check holds.** The timing jobs run last.
  14. **v1's union recall on F1–F4** is read from `results/m6_candidates.csv` (scope `union`, 480 places): 0.2561, 0.2589, 0.2633 and 0.2613.
- **The job plan** (`results/v2_s3_m0/job_plan.csv`, written before any job): 12 jobs, **planned** at 1.78–3.72 USD of the cap of 5. Each line is scaled from a measured rate:
  - the table's columns from v1's feature build on `c4-highcpu-16` (25.2 M rows of 71 features in 164.3 s);
  - LightGBM from v1's training and scoring on the same machine;
  - R5, R4 and R12 from their own steps of stage 2.

  The COLD-MLP has no measured rate in the project; its range is wide (15–40 min on the T4) and its time limit follows the high end. Each job's limit is the lower of twice its planned high and what the cap has left.
- **Reason**: the user's task for v2-s3-m0 of 2026-12-06.

## 2026-12-06 v2-s3-m0 phase 2 approved: the fourteen readings, and the user's two additions

- **Decision**: the user approved phase 2 and accepted the fourteen readings of phase 1 as written ("v2-s3-m0 phase 1"). Two additions, committed before any job:
  1. **F4's training samples are written too**, in F4's job (`sample_weeks`: D1–D4 and F1–F4). Stage 4 trains the pre-ranker that predicts V1 on F1–F4's samples, and F4's job reads F4's labels anyway. The config, `docs/proposal.md` §5.7 and the job plan's line for F4 are updated (its planned minutes are unchanged: F1–F3's lines already held their samples).
  2. **The memory of each step of the timing runs** is recorded (`timing_memory_{arm}.csv`):
     - **LightGBM's steps**: reading the samples, building the Dataset, training, scoring.
     - **The COLD-MLP's steps**: reading the samples, the inputs, training and, on the T4, scoring.
     - **Each step's row**: RSS at its start and end, the largest RSS sampled every 0.2 s during it (a lower bound), the process's true peak when it ended, and the bytes of its arrays.

     The report estimates the same peaks at 160 negatives per positive (m1's option, about twice the rows), with a way to fit them under the memory line without changing any result.
- **Everything else stands**: the F weeks' jobs start only after the RRF check on D1–D4 holds; no learned arm is evaluated; no recall is computed in the timing runs; plan against actual in the report; merge to `main` with no tag when ci is green, and stop. m1 is not started and its search config is not written.
- **Reason**: the user's approval of 2026-12-06.

## 2026-12-06 v2-s3-m0: the results

- **The run** (2026-12-06, UTC; images `image-v2-s3-m0` (commit `8505596`) for R12's chain and the first D attempts, `image-v2-s3-m0-2` (commit `67db04c`) for the rest): 15 jobs, the 12 of the plan and 3 first attempts.
- **The first attempts of D1–D3 stopped** in their `samples` step:
  - **Cause**: a D week's R6-order sums need `tt_dot` on every pair, and a D week computes the columns of its sampled rows only.
  - **Fix**: commit `67db04c` computes the R6 dot of every pair of a D chunk before the sums, with a test.
  - **Rerun**: their committed first four steps were kept, and the second attempts ran only the missing step.
  - **Label reads**: each first attempt had recorded its read of the week's labels before it stopped, so D1–D3 have two recorded reads each.
- **The RRF check holds**: the RRF Recall@300 of D1–D4 from the table's columns on every pair, at the lock's four depths, is 0.2746, 0.2696, 0.2628 and 0.2525, within a relative 2.1e-16 of the lock's (`results/v2_s3_m0/rrf_check.csv`). The F weeks ran after it.
- **The sources**:
  - **R5 fitted again on D1–D4**: every frozen R5 score equals the new fit's dot. 0, 2, 3 and 2 lists at quota 100 differ, by one pair each: a near-tie at the cutoff.
  - **R12's chain** continued over D4–F3 on the T4 in 151 s.
  - **Every R6 dot equals R6's stored score** bit for bit (431,341,200 rows of the F tables), and every R5 dot too.
- **The table and the samples**:
  - **The F tables**: 474.8 M rows at 390–432 k rows per second, 37.3–37.6 bytes per row.
  - **The samples**: 228,377,550 rows (D1–D4 130.3 M, F1–F4 98.0 M).
  - **The state** `states/s3m0-prerank`: 29.74 GB.
- **The untrained baselines on F1–F4, pooled** (`results/v2_s3_m0/baselines.csv`):
  - **The union recall**: 0.4487, 0.4936, 0.5314 and 0.5784 at the depths of 800–1,500.
  - **RRF Recall@300**: 0.2816, 0.2773, 0.2707 and 0.2631.
  - **The R6 order's**: 0.2777 at every depth.
  - **The gates**: at 1,500 the R6 order fails the new-article gate (retention 0.3719 against 0.8 × 0.4801); every other case passes.
  - **v1's union recall** on F1–F4 (its record, 480 places): 0.2561–0.2633.
  - Nothing is selected from these baselines.
- **The misses of D1–D4**: the locked union misses 680,374 of 1,506,571 labels (`misses.csv`).
- **The unit times** (time only; train on 66,837,591 rows of D1–D4 at 80 negatives, score F1's 126.3 M rows):
  - **LightGBM**: 230.2 s for 300 trees and 170.9 s of scoring on `c4-highcpu-16`.
  - **The COLD-MLP**: 161.6 s per epoch and 73.1 s of scoring on the T4, and 245.0 s per epoch on the CPU.
- **The memory by step** (the user's addition 2):
  - **At 80 negatives**: reading the samples peaks at 15.7–16.2 GB (the parts and their concatenation held together), and the COLD-MLP's moments at 16.5–17.0 GB (a copy of the value columns).
  - **At 160 negatives** (an estimate, derived): about 31–33 GB, above the lines of 24–25 GB.
  - **The way to fit without changing any result**: allocate the arrays once and fill them by part, build LightGBM's Dataset from that array and release it, compute the moments on views of the columns, and, if needed, hold the integer-valued columns in int16 or int32. That gives about 16–20 GB. To be checked bit for bit in m1 before a 160-negative run (`docs/final_report.md` §5.1, Table 34).
- **Cost**: 1.3124 USD computed (5,948 s), against 1.78–3.72 planned and the cap of 5. The three stopped attempts are 0.1050 of it. v2 so far: 126 jobs, 23.0793 USD.
- **Reason**: the results of the jobs; nothing is selected or locked in m0. The branch is merged into `main` with no tag; m1 is not started and its search config is not written.

## 2026-12-06 v2-s2-m3: the ceiling's scratch state deleted

- **Decision**: `scratch/s2m3-ceiling` (part A's second run: all twelve channels at 1,500 for D1–D4, and part B's lock check) is deleted. The user approved it on 2026-12-06, in the task of v2-s3-m1. m0 read nothing from it: its sources came from the candidates' state and the stage-2 state.
- **Before the deletion**: `v2-state-size` gave 1,228 objects and 24,991,905,744 bytes. The state's small records were downloaded again (`v2-download-records`): 107 files, 556,206 bytes.
  - Its 39 tables are byte-identical to the copies in `results/v2_s2_m3/` (`ceiling_*.csv`, `channel_*.csv`, `label_access_*.csv`, `lock_check.csv`, `outside_lock.csv`, `single_vs_union.csv`).
  - Its 68 JSON records (56 output records of the ceiling's parts, 12 run-once job records) were copied into `results/v2_s2_m3/state_records/s2m3-ceiling/` (153,438 bytes).
- **The deletion**: `infra/operate.sh v2-delete-scratch s2m3-ceiling`. After it, `v2-state-size` gives 0 objects. The v2 bucket holds 94,161,910,083 bytes: 2,539,357,104 under `inputs/`, 91,622,552,979 under `states/`, 0 under `scratch/` (`v2-bucket-size`). At about 0.02 USD per GB and month that is about 1.75 USD a month at rest (derived: 87.70 GiB × 0.02).
- **Reason**: the user's decision; nothing of the state is read by the lock, by stage 3's code or by m1's search, and its records are in the repository.

## 2026-12-06 v2-s3-m1: the search's design (the user's decisions)

- **Decision** (the user's design of 2026-12-06, recorded before any learned arm is evaluated; `configs/v2/preranking_search.yaml`):
  - **The cap**: the stage's cap is 30 USD (it was 20; m0 spent 1.31). m1's cap is 27 USD.
  - **The six design rules**:
    1. every default has a source: v1's selected value or the reference setting;
    2. grids are spaced by ratio;
    3. a parameter that can be read at many points from one training is read finely (trees, epochs);
    4. the edge rule: if the value at an edge of a grid beats its inner neighbour by the rule, one more step outward is run, at most two steps;
    5. the refinement rule (the COLD-MLP's learning rate only): after the grid, the geometric midpoints on both sides of the best value are run;
    6. the search goes stage by stage, and a stage's winner is the incumbent of the later stages.
  - **The rule**: `configs/selection_rule.yaml` on Recall@300 pooled by query over F1–F4, all queries, at the depth of 1,500. A parameter ordered by cost (trees, epochs, negatives, leaves, depth): the cheapest value that no costlier value beats by at least 1% and in at least 3 of 4 weeks. Any other parameter: the incumbent stays unless an option beats it by at least 1% and in at least 3 of 4 weeks. Nothing outside the config is run; no V or T label is read.
  - **LightGBM**, from the incumbent binary, learning rate 0.1, 63 leaves, min_data_in_leaf 500, 80 negatives, the base group, no bagging and no feature sampling, the three category codes categorical:
    - **L1** learning rate and trees: 0.05 to 1,200 trees, 0.1 to 600, 0.2 to 300, read every 100, 50 and 25 trees. The trees of each rate by the cost-ordered rule; then the rate, each at its chosen trees, fewer trees the cheaper side.
    - **L2** the feature groups, added in the order G1, G2, G3, G4; a group stays if it beats the incumbent set.
    - **L3** the objective lambdarank, with a truncation level that covers the sampled list.
    - **L4** leaves 31 and 127; edge steps 15 and 255.
    - **L5** min_data_in_leaf 125, 2,000 and 8,000; edge steps 31 and 32,000.
    - **L6** negatives per positive 40 and 160. The upward edge step 320 runs only if 160 beats 80, and needs a new draw whose first 160 negatives of every positive equal the stored ones (otherwise stop and report). The downward edge step is 20.
    - **L7** the final configuration: its trees curve read again to its rate's maximum and the trees rule applied again; then one model without each kept feature group (an ablation); then the linear baseline on the final feature set.
  - **The COLD-MLP**, from m0's reference settings (learning rate 0.002, hidden 128 and 64, listwise weight 0.3, 5 epochs), on the groups LightGBM kept:
    - **C0**, engineering first: the standardised inputs and the per-batch group indices are prepared ahead of the training loop, so the loop only gathers and transfers. A small example must show the losses and scores equal to m0's code's. Then one time-only run on the T4 measures the new seconds per epoch.
    - **C1** the default with seeds 42, 43 and 44. The seed spread is the largest difference of the pooled Recall@300 among them. Every COLD-MLP comparison, and the comparison with the other arms, needs at least the larger of 1% and this spread.
    - **Epochs**: every run is evaluated after every epoch, and its epoch is chosen by the cost-ordered rule. If epoch 5 is chosen for the final configuration, it is trained once to 8 epochs.
    - **C2** learning rate 0.001 and 0.004; edge steps 0.0005 and 0.008; then the refinement rule.
    - **C3** hidden layers 256 and 128.
    - **C4** listwise weight 0, 0.01, 0.1 and 1.0 (0 is pure row-wise BCE, 1.0 pure per-query softmax). If 0.3 and 1.0 differ by more than the seed spread, 0.55 is run too.
  - **The arms, the gates, the depth**:
    - the arms are RRF, the R6 order, the linear model and the two learned arms' final configurations; they are ordered by measured cost per week (training plus scoring), and the cheapest arm that no costlier arm beats by the rule is chosen;
    - for the two learned arms' final configurations: Recall@100, @200, @300 and @500, the retention, the new-article and no-history Recall@300, their retention and the gate (0.8 times the arm's overall retention), all at the four depths; their scores of every candidate of F1–F4 are kept;
    - the depth for the chosen arm: the shallowest depth that no deeper depth beats by the rule; the arm is then trained again at that depth, and both numbers are reported;
    - nothing is locked; the work stops for the user's review, and m2 writes the lock.
  - **Memory and speed**: the readers change as m0 proposed (allocate once and fill by part, release the raw arrays after the Dataset is built, views instead of copies), with bit-equal results on the 80-negative case shown before any 160-negative run. Every run reports the seconds of reading, training and scoring, the rows per second, the peak memory and its computed cost.
  - **The flow**:
    - phase 1: the search config, the code, the tests, the documents; ci green; the image tag; C0's time-only run and any other time-only run needed; then the job plan from measured rates, stage by stage, with the conditional runs apart; stop and report (and say what to cut if the plan exceeds 27 USD);
    - phase 2, after approval: L1–L6, C1–C4, L7, the arms, the gates and the depth; up to 3 CPU and 2 T4 jobs side by side, each writing only its own part; each job's time limit is the lower of twice its planned high and what the cap has left;
    - merge to main with no tag only after the user's review.
- **Reason**: the user's design for v2-s3-m1.

## 2026-12-06 v2-s3-m1 phase 1: the search config, the code and its readings

- **Decision**: the search is `configs/v2/preranking_search.yaml` (committed before any learned arm is evaluated) and the modules `search_settings`, `search_rule`, `search_plan`, `search_records`, `search_measure`, `search_inputs`, `search_context` and `search_job` (they load neither torch nor lightgbm), `lgb_search` and `lgb_check` (LightGBM side), and `cold_search`, `cold_check` and `draw` (torch side) of `hmrec.preranking`. There are two scripts: `scripts/v2_prerank_search.py --run <run>` (one job per run, a part job; the run's side is imported inside the job only) and `scripts/v2_prerank_search_status.py` (on the laptop). `infra/operate.sh v2-submit` accepts the new part. m0's `cold_mlp.group_softmax_loss` and `cold_timing.finite_moments` are split into reusable pieces with the same operations (m0's tests pass unchanged). `preranking.answers.week_answers` takes the table and purpose of its record, so each run records its label reads in a table of its own. No new Python or OS package.
- **How a run is chosen**: `hmrec.preranking.search_plan.resolve` walks the stages with the results in m1's state and names every run and the runs that can start now. A job runs only a run it names as runnable at that moment, with the configuration it gives (`runnable_run`). The laptop script prints the same walk from the downloaded records.
- **The readings I had to choose** (each open to the user's correction before phase 2):
  1. **The state**: a new kept state, `states/s3m1-search`; m0's state is read and never written. It keeps every run's models, records and tables, and the final configurations' scores of every candidate (474.8 M rows per arm).
  2. **A run is one job** (a part: up to 3 CPU and 2 T4 jobs side by side) that trains and measures F1–F4 in turn. Each target's folder is committed with its record last, so a stopped run is resumed by its job again; the run's tables are written once, and its record row last.
  3. **The measure** is m0's: every query of the week is in the denominator, and a hit weighs 1 / |L(q)|. The order is score descending, then article_idx ascending.
     - LightGBM's score at k trees is the float64 sum of the raw scores of its blocks of trees (one block per reading step), as float32. So a point's scores are the same whichever later point the model was trained to. They differ from `Booster.predict(num_iteration=k)` only in the last bits, by the grouping of the sum (a test bounds the difference).
     - The neural arms' scores are their float32 logits.
     - The top K is found by a partition per query, equal to m0's sort (tests with ties, NaN and -0.0).
     - Every run also ranks each target by the R6 order and must give m0's recorded sums within a relative 1e-9; otherwise the job stops.
  4. **"Strictly better in a week"** means strictly higher, as in v2's other searches. When several options beat an incumbent, v1's rule for several candidates applies: those within the margin of the best passing one are about equal, and the first in the config's order wins. In L1, rates with equal chosen trees are ordered 0.1, 0.2, 0.05.
  5. **The seed spread**: each seed's run is read at its own epoch (the epoch rule), and the spread is the largest minus the smallest pooled value. The margin max(1% of the reference, spread) applies whenever a COLD-MLP run is compared with another training or another arm. Within one training (its epochs, or the depths read from one scoring) the margin is 1%.
  6. **Trees in L2–L6**: every run trains to the incumbent's trees and is read at every step up to them, and the comparison is at the incumbent's trees. L7 reads the final configuration again to its rate's maximum.
  7. **Edge steps** run only where the user named them. The second step follows the grid's ratio:
     - L4: 15 then 7, and 255 then 511;
     - L5: 31 then 8, and 32,000 then 128,000;
     - L6: 20 then 10 downward; upward 320 only (a second step, 640, would need another draw);
     - C2: 0.0005 then 0.00025, and 0.008 then 0.016.

     L1's rates, the trees, the epochs, C3 and C4 have no edge step.
  8. **The order that breaks ties** among options: L5 2,000, 125, 8,000 (nearest first), then the edge steps in the order run; C2 0.001, 0.004, the edge steps, then the refinement's points; C4 as listed.
  9. **The refinement** runs b / √2 and b × √2 around b, the C2 value with the highest pooled Recall@300 (a tie goes to the incumbent).
  10. **L3**: lambdarank's truncation level is the longest query of the target's training rows (recorded per target); lambdarank_norm is v1's (true).
  11. **LightGBM's fixed parameters** come from v1's lock:
      - the Dataset's parameters (max_bin 255, min_data_in_bin 3, bin_construct_sample_cnt 200,000, use_missing, enable_bundle, feature_pre_filter false);
      - force_row_wise, seed 42;
      - the categorical parameters, which are LightGBM's defaults.

      Two settings are added:
      - **data_random_seed 42**: LightGBM derives it from `seed` when a Dataset is built from one array, but not when it is built from parts (`Dataset.get_params` drops `seed`). Without it the two Datasets differ; with it they are byte-identical (test);
      - **deterministic true**: it removes run-to-run noise only.
  12. **The COLD-MLP and the linear model use 80 negatives per positive** (m0's setting; the user's stages search no negatives for them) and L2's kept groups. The C stages start once L2 is decided, on the T4, while L3–L6 run on the CPU.
  13. **The linear model** gives one logit per row, w · x + b, over the COLD-MLP's inputs (the standardised values and their missing flags) plus one learned bias per category code. It is trained like the COLD-MLP's default (seed 42, 5 epochs, its epoch by the cost-ordered rule), on L2's groups, in L7, on the T4.
  14. **The final scorings**: one job per learned arm scores every candidate of F1–F4 at its final point, keeps the scores and measures four depths × four Ks. LightGBM's final sums must equal its run's sums at that point; otherwise the job stops.
  15. **An arm's cost per week**, mean over F1–F4, is the seconds of reading, preparing, training to its point, reading the table and scoring one model at its point, times its machine's price per hour. Measuring is left out: it is the same for every arm. For RRF and the R6 order, the seconds of reading their columns and computing their scores are timed in LightGBM's final scoring job.
  16. **The depth**: for a trained arm, it is read from its final scoring; for RRF and the R6 order, from m0's baselines. A trained arm whose depth is below 1,500 is trained again at that depth (samples with depth ≤ d, rows with depth ≤ d), to its final point.
  17. **Memory**:
      - LightGBM's Dataset is built from the samples' files one at a time (`lightgbm.Sequence`), so the raw rows are never held whole: only the binned Dataset. This goes one step beyond m0's proposal (one array filled by part). At 160 negatives with every group, the one array alone would be about 20 GB (estimated: 133.5 M rows × 38 columns × 4 bytes) next to the bins.
      - The COLD-MLP's moments are streamed in m0's blocks, so they are bit-equal. Every row is transformed once into arrays allocated once (the values float32, the flags uint8, the codes int16).
      - Both are shown equal to m0's readers on the full 80-negative data by the time-only runs, before any 160-negative run.
  18. **C0** is shown on a small example (`tests/unit/test_preranking_cold_search.py`, on the CPU): the per-epoch losses, the weights and the scores equal m0's code's, bit for bit. On the T4 the gather's backward adds with atomics, so a GPU run is not bit-reproducible; the seed spread measures that.
  19. **The new draw at 320** (conditional) is 7 CPU jobs (D1–D4, F1–F3), each checked against m0's samples on every column. F4 is not drawn: no target of m1 trains on it.
  20. **Run names** write the decimal point as "p" (`L1-lr0p05`), since a part name and a job label hold a-z, 0-9, "_" and "-" only.
- **Phase 1's time-only runs** (`time-lightgbm`, `time-cold_mlp`; no recall, no F label): their plan is the first lines of `results/v2_s3_m1/job_plan.csv`, written before them. The search's job plan is made from their measured rates and appended after them.
- **Reason**: the user's task for v2-s3-m1 of 2026-12-06.

## 2026-12-06 v2-s3-m1 phase 1: the time-only runs, the local copies and the job plan

- **The jobs** (`results/v2_s3_m1/jobs.csv`): 4 time-only jobs (no recall, no F label), 3,742 s and 0.8569 USD computed, against 0.72–1.26 USD planned (`job_plan.csv`, the four "phase 1" lines).
  - `time-lightgbm` (`c4-highcpu-16`): 814 s, 0.1769 USD.
  - `time-cold_mlp` (the T4): 2,566 s, 0.5984 USD. It passed its planned high of 29 min because of the slow read of F1's table (below).
  - `time-read-lightgbm` and `time-read-cold_mlp`: 181 s each, 0.0393 and 0.0422 USD. They were added after the first two jobs, to measure the local copies.
- **The reader check holds on the full data** (`reader_check_lightgbm.csv`, F1's 66,837,591 training rows at 80 negatives, the base group). The Dataset built from the samples' files one at a time is byte-identical to the Dataset of one array read by m0's reader: the same sha256 over 1,562,534,624 bytes, with the same labels and query ids.
  - Building it peaks at 3.59 GB, against 16.90 GB for m0's reader and one array (`timing_memory_lightgbm.csv`, sampled peak and the process's true peak).
  - At 160 negatives with every group (130,335,712 rows) the Dataset takes 37.6 s, and training peaks at 21.48 GB, under the line of 25 GB.
  - 320 negatives would need about twice that (estimated), above the machine's 32 GB. If L6 calls for 320, the work stops and asks.
- **C0's inputs check holds on the full data** (`inputs_check_cold_mlp.csv`):
  - the streamed means and scales equal m0's; the sha256 of every row's model inputs equals m0's transform's;
  - preparing them takes 152.9 s and peaks at 10.19 GB (9.03 GB of arrays), against m0's peak of 16.51 GB;
  - **C0's loop takes 130.1 s an epoch** against m0's 161.6 s (`timing_cold_mlp.csv`). That is 19.5% less (derived: 1 − 130.1 / 161.6): the loop is bound by the T4's work per batch, not by preparing the inputs.
  - Scoring F1's table: 63.1 s of transform, 12.0 s for each epoch's model. The linear model: 95.5 s an epoch.
- **LightGBM's unit times** (`timing_variants_lightgbm.csv`, the median of trees 2–20, F1's training rows):

  | Variant | Seconds per tree |
  |---|---|
  | the incumbent | 1.34 |
  | lambdarank | 3.75 |
  | 31 / 127 / 255 / 511 leaves | 1.11 / 1.60 / 1.94 / 2.31 |
  | every group | 1.63 |
  | every group at 160 negatives | 3.11 |
  | the incumbent without `deterministic` (`timing_fixed_lightgbm.csv`) | 1.27 |

  - The truncation level lambdarank gets (the longest sampled query) is 1,627 rows at 80 negatives and 1,695 at 160.
  - Scoring F1's 126.3 M rows takes 0.882 s per tree (`timing_scoring_lightgbm.csv`); ranking them takes 3.93 s per reading point.
  - **`deterministic` stays**: dropping it saves only 5%. m0's 300 trees took 0.77 s a tree, but m0 ran LightGBM's own histogram mode without v1's Dataset parameters or min_data_in_leaf 500; which of these makes the difference is not measured.
- **The local copies** (`docs/proposal.md` §5.8; `hmrec.preranking.search_job.LocalCopies`): reading F1's table straight from the bucket's mount took 1,176.6 s on the T4's machine, against 3.4 s on the CPU's. Every run now copies the folders it reads to the local disk, sha256 checked, and reads the copies (`timing_read_*.csv`):

  | Machine | Samples, 5.97 GB: copy | Table, 4.71 GB: copy, then read |
  |---|---|---|
  | `c4-highcpu-16` | 55.6 s | 28.0 s, then 3.1 s |
  | `n1-standard-8` | 61.4 s | 49.3 s, then 10.3 s |
- **A recording slip**: the `block` column of `timing_scoring_lightgbm.csv` holds the last block's scores instead of 5, because a variable was shadowed; the code is fixed. The blocks were 5 trees (the config's `predict_block`), and the seconds are right.
- **The job plan of phase 2** (`results/v2_s3_m1/job_plan.csv`, the "phase 2" lines; every rate from the time-only runs, each target scaled by its rows):

  | Part | Jobs | Planned |
  |---|---|---|
  | base runs | 31 | 24.67–54.06 USD |
  | conditional runs (edges, 0.55, 8 epochs, the draw and 320, the ablations, a linear final, the depth's retraining) | up to 30 | 14.45–46.29 USD |

  - The range is wide mainly because the trees L2–L6 train to are known only after L1 (planned at 150–600).
  - At 150, 300 and 600 trees, the base runs are about 30.3, 34.8 and 43.8 USD (derived from the same rates, every input between the low and high ends).
  - The COLD-MLP's twelve runs of C1–C4 are about 15.4 USD of it: 1.28 USD a run, of which training is 0.68.
  - **The plan exceeds m1's cap of 27 USD**, so phase 2 waits for the user's choice of what to cut or of a higher cap.
- **Reason**: phase 1 of the user's task for v2-s3-m1.

## 2026-12-06 v2-s3-m1: the user's three changes before phase 2, and the gate after C1

- **Decision** (the user's answer of 2026-12-06 to the plan's overrun): the cap stays at 27 USD and no grid is cut. Every LightGBM grid, the edge rules, the step to 320 (stop and ask), the arms, the gates and the depth are unchanged. Three changes, recorded before any learned arm is evaluated:
  1. **LightGBM's speed, before any search run** (time only, no label; `time-mode-lightgbm`, `configs/v2/preranking_search.yaml: timing.lightgbm_modes`):
     - **The histogram mode**: the incumbent's Dataset is built once, and 20 trees are trained on it, with `deterministic` on, in each of force_row_wise, force_col_wise and neither. The fastest mode is used for the whole search, decided once and recorded with its numbers, as v1 did. v1 chose row-wise by a speed test on 10.7 M rows × 71 columns with 6 threads; here the data are 66.8 M rows × 30 columns with 13 threads, and m0's timing run left the mode to LightGBM. "Neither" lets LightGBM test both modes at the first tree and keep one, while `deterministic` asks for a forced mode, so the choice is the faster of the two forced modes; "neither" is timed and reported.
     - **Scoring in blocks of the run's reading step**: L1's runs and L7's final curve predict in blocks of 25, 50 or 100 trees, their reading steps. **A run read at one tree count predicts once.** So the runs of L2–L6, the ablations and the depth's retraining are read only at their own trees (`search_plan.single_read`); reading 4 of the phase-1 entry is replaced. The time-only run measures the seconds per tree at blocks of 25, 50 and 100 (`timing.predict_blocks`).
     - **The plan is rewritten** with the new rates.
  2. **A plan again after L1**, with the chosen rate and trees, base and conditional runs apart, reported to the user. The work continues without waiting if m1's projected total stays under 27 USD; otherwise it stops and asks.
     - My reading of "projected total": the computed cost so far plus the planned high of every base run still to come.
     - A conditional run is added to the projection when its condition fires, and the work stops and asks before a run that would take the projection over 27 USD.
  3. **The COLD-MLP runs C1 only for now**:
     - **Its three seeds share one job per target week** (`C1-F1` … `C1-F4`, `hmrec.preranking.cold_search.run_neural_group`). The job copies and prepares the week's inputs once, trains the three seeds in turn, and scores all their epochs in one pass. Each seed's target is committed on its own, and a run's tables are written once its four weeks are committed. On a small example a seed trained in the group gives the same numbers as a run of its own.
     - **C1 may start as soon as L2 has fixed the feature groups**, side by side with the LightGBM stages.
     - **The report when C1 is done**: the three seeds' Recall@300 pooled and per week at each epoch, the seed spread, LightGBM's incumbent at that moment, the two slices, and the cost per run.
     - **The gate**: C2, C3 and C4 (and C5) wait for the user's decision, while LightGBM's stages do not wait. The config records it (`cold_mlp.after_c1: wait`); only the user's decision changes it. While it waits, the COLD-MLP's final scoring, the arms and the depth wait too.
- **Reason**: the user's instruction of 2026-12-06.

## 2026-12-06 v2-s3-m1: the histogram mode is row-wise; the plan of phase 2 rewritten

- **Decision**: LightGBM's histogram mode for the whole search is **row-wise** (`force_row_wise: true`, as v1's lock had it), decided once by the speed run `time-mode-lightgbm` (`results/v2_s3_m1/timing_modes_lightgbm.csv`; F1's 66,837,591 training rows × 30 columns, 13 threads, `deterministic` on, 20 trees on one Dataset, the median of trees 2–20):

  | Mode | Seconds per tree | First tree |
  |---|---|---|
  | row-wise | 1.221 | 7.77 s |
  | col-wise | 1.762 | 4.13 s |
  | neither | 1.223 | 10.54 s |

  "Neither" runs at row-wise's speed after its test at the first tree, so LightGBM's own test keeps row-wise too. The slowdown from m0's 0.77 s a tree is therefore not the mode. m0's timing run also used LightGBM's defaults for min_data_in_leaf (20) and the Dataset's parameters; which of these makes the difference is not measured. The job cost 0.1248 USD (574 s).
- **Scoring in blocks** (`timing_blocks_lightgbm.csv`; 100 trees, F1's 126,322,306 rows): 0.628, 0.689 and 0.775 s per tree in blocks of 25, 50 and 100 trees (4, 2 and 1 calls), against 0.882 in blocks of 5 (`timing_scoring_lightgbm.csv`). Fewer, larger calls were slower here; a run read at one tree count predicts once, at the 100-tree rate in the plan.
- **The plan of phase 2, rewritten** (`results/v2_s3_m1/job_plan.csv`, the lines "phase 2 rewritten"; they replace the "phase 2" lines):
  - **Base runs**: 13.84–36.49 USD. They are L1–L6, C1 as four jobs (one per week, the three seeds sharing the inputs and the scoring), L7's final curve, the linear baseline and LightGBM's final scoring.
  - **Conditional runs**: 6.16–27.52 USD. They are the edge steps, the ablations, the depth's retraining, and the draw at 320 (stop and ask first).
  - **Not planned**: C2–C5, the COLD-MLP's final scoring, the arms and the depth. They wait for the user's decision after C1.
  - The range depends mainly on the trees L2–L6 train to (150–600, known after L1). The computed cost so far is 0.9817 USD (5 jobs).
- **Reason**: the user's change 1 of 2026-12-06.

## 2026-12-06 v2-s3-m1: L1 decided (rate 0.2 at 25 trees); the plan after L1

- **L1** (`results/v2_s3_m1/search_sums_L1-*.csv`, Recall@300 pooled over F1–F4 at 1,500):
  - **Each rate's trees by the cost-ordered rule**: 0.2 at 25 trees (0.30952), 0.1 at 50 (0.31067), 0.05 at 100 (0.31108). No later reading of a rate beats its first by 1%; the best readings are 0.31117, 0.30974 and 0.31179.
  - **The rate**, fewer trees the cheaper: **0.2 at 25 trees**. 0.1 at 50 is +0.00115 and 0.05 at 100 is +0.00156, both against a margin of 0.00310 (all four weeks higher, but below 1%).
  - Every week's R6 check matches m0's record (relative difference 0 to 2.4e-16).
  - The three jobs: 0.3739, 0.6625 and 1.0687 USD (1,720, 3,048 and 4,917 s), against 4.20–5.33 USD planned.
  - After 25 trees, the 0.2 curve falls slowly, to 0.30872 at 300.
- **The plan after L1** (the user's change 2; `job_plan.csv`, the lines "phase 2 after L1"). The runs of L2–L6 train 25 trees and are read once; their seconds are scaled from L1-lr0p2's own measured seconds.
  - **Spent so far**: 3.0867 USD (8 jobs).
  - **Base runs still to come**: 6.04–8.88 USD: L2–L6 2.11–2.63, L7's curve 0.39–0.57, C1's four jobs 2.46–3.75, the linear baseline 0.88–1.29, LightGBM's final scoring 0.20–0.63.
  - **Projected total**: 11.96 USD, under the cap of 27, so the work continues without waiting.
  - **Conditional runs**: at most 4.97 USD if every one of them fires.
- **Reason**: the user's change 2 of 2026-12-06.

## 2026-12-06 v2-s3-m1: L2–L7 decided, LightGBM's final scoring, and C1's report (the gate)

All values are Recall@300 pooled by query over F1–F4 at the depth of 1,500 (`results/v2_s3_m1/search_sums_*.csv`); every run trains 25 trees at 0.2 and is read once. Every week of every run matches m0's R6 order within a relative 2.4e-16.

- **L2, the groups, added in turn**:

  | Group | Value | Against the incumbent | Kept |
  |---|---|---|---|
  | G1 | 0.31107 | +0.00155 (0.50%) | no |
  | G2 | 0.31233 | +0.00280 (0.91%) | no |
  | G3 | 0.31292 | +0.00340 (1.10%, all four weeks) | **yes** |
  | G4, on the base group and G3 | 0.31511 | +0.00218 (0.70%) | no |

  **The groups: the base group and G3** (R4's pair score).
- **L3**: lambdarank (truncation level: the longest sampled query) gives 0.31590, +0.00297 (0.95%, all four weeks) over 0.31292. Below 1%, so **binary stays**.
- **L4**, cost-ordered: 31 leaves 0.31155, 63 leaves 0.31292, 127 leaves 0.31242. 63 is +0.00138 over 31, below the margin of 0.00312, so **31 leaves**. No edge step fires.
- **L5**, the incumbent form: 125 gives 0.31049, 2,000 gives 0.31158 and 8,000 gives 0.31214, against 0.31155 at 500. None beats it, so **500 stays**. No edge step fires.
- **L6**, cost-ordered: 40 negatives 0.31243, 80 negatives 0.31155, 160 negatives 0.30867. **40 negatives**. Neither edge fires (40 is +0.28% over 80), so the draw at 320 is not needed.
- **L7**:
  - **The curve**: the final configuration read to 300 trees every 25 gives 0.31243 at 25 trees and 0.31391 at its best (100 trees, +0.47%). The trees rule keeps **25 trees**. LightGBM's final configuration: binary, rate 0.2, 25 trees, 31 leaves, min_data_in_leaf 500, 40 negatives, the base group and G3.
  - **The ablation** without G3 (the only kept optional group): 0.30986, so G3 adds 0.00257 (0.83%). It selects nothing.
  - **The 40-negative run of L6 and L7's curve at 25 trees give the same value**: the same model, trained again.
- **LightGBM's final scoring** (`final-lightgbm`; every candidate of F1–F4 scored and kept in m1's state). Its sums at 25 trees equal L7-final's record in every week.

  | Depth | Recall@100 / @200 / @300 / @500 | Union recall | Retention | New-article Recall@300 (retention ratio) | No-history Recall@300 (retention ratio) |
  |---|---|---|---|---|---|
  | 800 | 0.18713 / 0.25913 / 0.31153 / 0.38723 | 0.44874 | 0.6942 | 0.28725 (1.031) | 0.20584 (0.895) |
  | 1,000 | 0.18711 / 0.25927 / 0.31187 / 0.38913 | 0.49357 | 0.6319 | 0.29020 (1.069) | 0.20581 (0.868) |
  | 1,200 | 0.18714 / 0.25939 / 0.31204 / 0.38964 | 0.53142 | 0.5872 | 0.29277 (1.087) | 0.20582 (0.843) |
  | 1,500 | 0.18719 / 0.25959 / 0.31243 / 0.39075 | 0.57839 | 0.5402 | 0.30107 (1.027) | 0.20615 (0.818) |

  The retention ratio is a slice's retention over the overall retention. **Both gates (0.8) pass at every depth**, the no-history gate narrowly at 1,500.
- **C1** (the default COLD-MLP on the base group and G3, 80 negatives; four week jobs `C1-F1` … `C1-F4`, the three seeds sharing the inputs and the scoring):
  - **Each seed's epoch by the rule is epoch 1**: 0.30967 (seed 42), 0.31455 (43), 0.31419 (44). No later epoch beats the first by 1%; the best is seed 42's epoch 4 at 0.31209, +0.78%.
  - **The seed spread is 0.00488**, about 1.6% of the values (derived: 0.00488 / 0.30967). So a COLD-MLP comparison needs about 1.6%, not 1%.
  - **LightGBM's incumbent at that moment** (L7-final at 25 trees): 0.31243.
  - **The slices at each seed's epoch 1**: new-article Recall@300 0.29145 / 0.30310 / 0.29630; no-history 0.20044 / 0.20680 / 0.20515.
    - Their retention ratios are 1.003 / 1.027 / 1.005 (new articles) and 0.803 / 0.816 / 0.810 (no history): the gates pass.
    - The no-history ratio falls below 0.8 at some later epochs (seed 43's epoch 5: 0.795).
  - **The cost**: the four week jobs cost 2.3713 USD (2,384–2,655 s each), 0.79 USD a run. Each seed's own seconds (the shared phases counted in full) are 0.874–0.881 USD a run. An epoch took 126–128 s.
  - **The gate**: C2–C5 wait for the user's decision (`cold_mlp.after_c1: wait`). The COLD-MLP's final scoring, the arms and the depth wait with them.
- **Reason**: the search of m1, by the rule committed before it.

## 2026-12-06 v2-s3-m1: the linear baseline, and where m1 stops for the user

- **The linear baseline** (`L7-linear`, on the base group and G3, 80 negatives, the COLD-MLP's default training, the T4): 0.30313 at its epoch by the rule (epoch 1; the best is 0.30505, from epoch 2, +0.63%). It selects nothing until the arms are compared. Its job cost 0.7882 USD.
- **Where m1 stands**: 28 jobs, 8.4317 USD computed (`results/v2_s3_m1/jobs.csv`), against the cap of 27 USD. No run is runnable: C2–C5 wait for the user's decision after C1, and so do the COLD-MLP's final scoring, the arms and the depth. Nothing is locked.

## 2026-12-07 v2-s3-m1: the COLD-MLP stays at C1's default; two LightGBM runs added after results were seen

- **Decision** (the user's, after C1's report):
  - **C2, C3, C4 and C5 are not run.** The COLD-MLP's final configuration is C1's default, seed 42 at its epoch by the rule (C1-seed42, epoch 1; `configs/v2/preranking_search.yaml: cold_mlp.after_c1: default`).
  - **Reason**: at its reference settings the COLD-MLP ties LightGBM within the seed spread. The seeds' mean is 0.3128 against LightGBM's 0.3124 (derived: (0.30967 + 0.31455 + 0.31419) / 3 = 0.31280, against L7-final's 0.31243); the spread is 0.00488, 1.6%.
    - The linear model already reaches 97% of the best arm (derived: 0.30313 / 0.31243 = 0.970).
    - A single-seed search cannot resolve gains below the spread.
    - A COLD-MLP run costs about 0.8 USD, against seconds of compute for LightGBM.
  - **A limit of m1: the COLD-MLP was not tuned.**
- **Two LightGBM runs added after results were seen** (the user's decision; outside the committed search, so they select nothing).
  - **Why**: the search rejected six options that each scored above the incumbent they were compared with, but by less than 1%: G1 +0.50%, G2 +0.91%, G4 +0.70%, lambdarank +0.95%, 63 leaves over 31 +0.44%, more trees +0.47%. Each choice saved seconds of compute.
  - **Run A** (`added-A`): the base group with G1, G2, G3 and G4, lambdarank, 63 leaves, min_data_in_leaf 500, 40 negatives, learning rate 0.1, trained to 300 trees and read every 50.
  - **Run B** (`added-B`): run A without G4.
  - **How they are read**: each gets its trees by the cost-ordered rule on its own curve. Then it is compared with LightGBM's final configuration by the unchanged rule (at least 1% and at least 3 of 4 weeks), with both measured costs per week; the two slices and the gates are reported too. The user decides at the review whether A or B replaces the final configuration.
- **Then m1 finishes as designed**: the COLD-MLP's final scoring at the four depths, the arms by cost, the gates, the depth by the rule with the confirming training at the chosen depth, and the full report. Nothing is locked or merged.
- **The plan of these jobs** (`job_plan.csv`, the lines "phase 2 after C1"): run A and run B 0.56–0.96 USD each, the COLD-MLP's final scoring 0.22–0.30 USD, the depth's retraining 0.10–0.21 USD if called for. The lines' highs add up to 2.4185 USD, so with the 8.4317 USD spent the projected total is at most 10.85 USD (derived: 8.4317 + 2.4185).
- **Reason**: the user's decision of 2026-12-07.

## 2026-12-07 v2-s3-m1: the results (for the user's review)

- **The arms**, by the rule (ordered by measured cost per week; the cheapest arm that no costlier arm beats): **LightGBM**.
  - R6 order 0.27770 and RRF 0.26312 (0.00002 and 0.00013 USD a week) are beaten by LightGBM's 0.31243 (0.02074 USD a week).
  - The linear model (0.30313, 0.08960 USD) and the COLD-MLP (C1, seed 42, epoch 1: 0.30967, 0.10091 USD) do not beat it.
- **The depth**, by the rule: **800**. 1,000, 1,200 and 1,500 are +0.11%, +0.16% and +0.29% over it.
  - Trained again at 800, LightGBM gives 0.31213, against 0.31153 read at 800 from its scoring at 1,500.
  - The new-article Recall@300 falls from 0.30107 at 1,500 to 0.28725 at 800.
- **The gates** pass for both learned arms at every depth (the no-history ratio is 0.818 for LightGBM and 0.803 for the COLD-MLP at 1,500, the narrowest).
- **The two added runs** (outside the search; they select nothing): A 0.32309 at 50 trees (+3.41% over the final configuration, all four weeks) and B 0.31975 (+2.34%, all four weeks). Both beat it by the rule and pass the gates; their costs per week are 0.03965 and 0.04355 USD.
- **Both final scorings** equal their runs' records in every week; every candidate's scores of LightGBM's and the COLD-MLP's final configurations are kept in `states/s3m1-search`.
- **Cost**: 32 jobs, 9.9349 USD computed, against 12.63–18.28 planned part by part and the cap of 27. v2 so far: 158 jobs, 33.0142 USD.
- **Nothing is locked and nothing is merged**: the user reviews m1, decides whether run A or B replaces LightGBM's final configuration, and m2 writes the lock. The full report is `docs/final_report.md` §5.2.

## 2026-12-07 v2-s3-m2: the user's choice of run A, and the design of m2 (the lock and the panels)

- **Decision** (the user's, at the review of m1): **m2 locks run A** of v2-s3-m1 (`added-A`): the base group with G1, G2, G3 and G4; lambdarank; learning rate 0.1; 50 trees; 63 leaves; min_data_in_leaf 500; 40 negatives per positive. It replaces the rule's final configuration of m1 (binary, rate 0.2, 25 trees, 31 leaves, the base group and G3).
- **Reasons** (the user's; the numbers from `results/v2_s3_m1/search_sums_added-A.csv`, `search_sums_added-B.csv` and `search_sums_L7-final.csv`):
  - **A beats the rule's final configuration by 3.41% and in all four weeks**, by the unchanged rule (0.32309 against 0.31243 at 1,500). The threshold was not lowered; the stage-by-stage path could not build this combination.
  - **A beats B by 1.04% and in all four weeks** (derived: (0.32309 − 0.31975) / 0.31975 = 0.0104): R12's dot product (G4, `seq_dot`) passes the rule as a feature when it is measured on top of the full set.
  - **50 trees**: the curve's best is 0.32619 at 200 trees, +0.96% over 50 trees (derived: 0.32619 / 0.32309 − 1), under 1%; and at 200 trees the no-history gate ratio falls to 0.798.
- **The caveats, stated plainly**:
  - A was chosen after the F1–F4 results of about 30 configurations were seen, so its gain may be slightly optimistic. No V or T label was read.
  - A's no-history gate ratio is 0.805 at 50 trees and 1,500, against the gate of 0.8.
  - **R12's chain must now be continued for every later week** (V, T and the full run): G4 is R12's dot product, and stage 2 continued only R6's chain for the F and V weeks.
- **The design of m2** (the user's plan of 2026-12-07; `configs/v2/prerank_panels.yaml`, committed before m2's first job; `docs/proposal.md` §5.9):
  1. **`m2-final-A`**: A's models of m1 (trained to 300 trees), read at 50 trees, score every candidate of F1–F4. The scores are kept, with Recall@100, @200, @300 and @500, the retention, the two slices and the gates at the four depths. Its Recall@300 at 1,500 must equal A's record, or the job stops.
  2. **The depth of A** by the unchanged depth rule (the shallowest depth that no deeper depth beats by at least 1% and in at least 3 of 4 weeks), read from `m2-final-A`. **If a gate fails at the chosen depth, m2 stops and reports.** Below 1,500, A is trained again at that depth to confirm (`m2-depth{d}-A`: samples and rows with depth ≤ d, 50 trees), and its gates are checked again; at 1,500, A's own models are the lock's.
  3. **`configs/v2/prerank.lock.yaml`**, written once on the laptop from committed tables (`scripts/v2_prerank_lock.py write`). It names the arm, A's configuration and the search's fixed parameters, its feature columns, the depth, the sampling, the training window, the cut of 300, the model of each F week with its sha256, the measured values, the commits and the tables.
  4. **`m2-panels`**: the top-300 panels of F1–F4 at the locked depth. Each week's panel comes from the lock's model trained on the four weeks before it, with the pre-ranker's score and rank of every kept pair, and is written once.
  5. **Checks**:
     - each panel's Recall@300 equals the scoring's value (the new-article hits exactly, the sums within the search's tolerance of 1e-9);
     - every panel has at most 300 rows per query;
     - no label of a V or T week is read (`hmrec.eval.df_week_labels` refuses them; every read is recorded in `label_access_{run}.csv`).
- **Where**: m2's runs write into m1's kept state `states/s3m1-search` under names of their own (`m2-…`); m1's outputs are read, never changed. The new code:
  - `hmrec.preranking.panel_settings`, `panel_plan`, `panel_context` and `prerank_lock` (neither torch nor LightGBM);
  - `hmrec.preranking.lgb_panels` (the LightGBM side);
  - `scripts/v2_prerank_panels.py` (the jobs) and `scripts/v2_prerank_lock.py` (the laptop).
  
  A job runs only the run `panel_plan.resolve` names as runnable at that moment.
- **The job plan** (`results/v2_s3_m2/job_plan.csv`, from m1's measured rates of the same operations), each on `c4-highcpu-16`:

  | Job | When | Estimated cost, USD |
  |---|---|---|
  | `m2-final-A` | always | 0.10–0.16 |
  | `m2-depth{d}-A` | only below 1,500 | 0.16–0.26 |
  | `m2-panels` | always | 0.12–0.20 |

  That is 0.22–0.35 USD without the retraining and 0.38–0.61 USD with it, against **m2's cap of 2 USD**.
- **Reason**: the user's choice and plan of 2026-12-07.

## 2026-12-07 v2-s3-m2: the results; the lock of the pre-ranker; stage 3 closed

- **The images**:
  - `image-v2-s3-m2` on `47bac41` (ci passed), digest `sha256:9d9c52ae22b2a56f6cbe4a0a7ac1778f400b1456ec9ee77a617561b512082502`: the scoring and the retraining.
  - `image-v2-s3-m2-2` on `b6b6dd1`, the commit of the lock (ci passed), digest `sha256:04bb68a7fd4d92f659243d2f37d29984143dca11b640433a1a5f28d01130679c`: the panels, which read the lock.
- **The scoring** (`m2-final-A`): A's models of m1 read at 50 trees on every candidate of F1–F4, the scores kept. Its sums at 1,500 equal A's record in every week, and the R6 order equals m0's.
  - Recall@300 is 0.32103, 0.32194, 0.32235 and 0.32309 at 800, 1,000, 1,200 and 1,500.
  - The new-article Recall@300 is 0.29663, 0.30022, 0.30361 and 0.31478.
- **The depth is 800** by the unchanged rule. 1,000, 1,200 and 1,500 are +0.29%, +0.41% and +0.64% over it (derived), higher in all four weeks but under the margin of 0.00321.
  - **Both gates pass at 800**: the new-article ratio is 1.034 and the no-history ratio 0.880.
  - The new-article Recall@300 is 5.77% below 1,500's (derived), against 0.64% overall.
- **Trained again at 800** (`m2-depth800-A`): **0.32055** (F1–F4 0.31548, 0.31836, 0.32306, 0.32561), against 0.32103 read at 800.
  - The gates pass: the new-article ratio is 1.037 and the no-history ratio 0.870.
  - Its cost is 0.03317 USD a week, against 0.03965 for A at 1,500.
- **The lock** `configs/v2/prerank.lock.yaml` (sha256 `3483d0465d0473feb751abe406152eb368198a900da514d032fab33506597880`) was written once by `scripts/v2_prerank_lock.py write` from the tables committed at `6298871`, and committed in `b6b6dd1`. It names:
  - LightGBM, run A's configuration at 50 trees with the search's fixed parameters, and the 38 columns of the base group and G1–G4 (three categorical);
  - depth 800, the cut of 300, 40 negatives per positive from m0's samples, and the training window of the four weeks before each F week;
  - each F week's model of `m2-depth800-A`, with its sha256;
  - the measured values and the depth rule's checks;
  - that A was chosen after the F1–F4 results were seen.
- **The panels** (`m2-panels`, from the lock's models): the top 300 of every query of F1–F4 at depth 800, with each kept pair's score and rank, written once in `states/s3m1-search/prerank_search/m2-panels/{week}/`.
  - Every query has exactly 300 rows: 95,853,600 rows of 319,512 queries (derived).
  - Each panel, read back and joined with its week's labels, equals the model's record: Recall@300 0.31548, 0.31836, 0.32306 and 0.32561, the new-article hits exactly equal, and the sums within 2.8e-16 relative.
  - Only F labels were read: each read was recorded first in `label_access_m2-*.csv`.
- **Cost**: three jobs, 1,934 s, **0.4204 USD computed** against the plan's 0.3782–0.6129 and the cap of 2; each job came within its range.
  - **Stage 3**: 50 jobs, 11.6677 USD of its cap of 30.
  - **v2 so far**: 161 jobs, 33.4346 USD of 100.
- **Stage 3 is closed** (`docs/final_report.md` §5.3, §5.4, and the limits in §8). Stage 4 is not started.
  - The V weeks' models and panels, and R12's chain continued for them, are not part of stage 3.
  - m2's branch is merged to main without a tag once its ci passes (the user's plan).
- **Reason**: the user's plan of 2026-12-07.

## 2026-12-08 Stage 4 starts: the user's eight decisions of 2026-12-07

The user's task of 2026-12-07 for v2-s4-m0 starts stage 4 (ranking) with eight decisions. Each is recorded here with the user's reasons; `docs/proposal.md` §3, §5, §5.10, §6 and §8 carry them.

1. **The pre-ranker's depth stays 800.** The user considered 1,500 and kept the depth rule's result. The lock `configs/v2/prerank.lock.yaml` is unchanged.
   - What 1,500 would give (`results/v2_s3_m2/search_sums_m2-final-A.csv`, run A at 50 trees, F1–F4 pooled):
     - Recall@300 0.32309 against 0.32103 (+0.64%, higher in all four weeks);
     - new-article Recall@300 0.31478 against 0.29663;
     - a cost of cents a week: 0.0065 USD a week more (derived: 0.03965 for A at 1,500 against 0.03317 trained again at 800, the entry "v2-s3-m2: the results").
   - **Reason**: Recall@100 and Recall@200 are the same at both depths (0.19416 against 0.19432, and 0.26800 against 0.26890). So the hits 1,500 adds sit at ranks 200–300 of the panel, which matter little to a Top-12. The rule's result needs no override after the results were seen.
   - The limit on new-article recall at the locked depth stays in `docs/proposal.md` §8 and `docs/final_report.md` §8.
2. **The ranker is chosen by the selection rule among LightGBM, DCNv2 and one blend. No arm is the main model in advance.** This replaces "DCNv2 as the main ranker" of the plan of 2026-12-01 (`docs/proposal.md` §1).
3. **One blend is allowed: equal weights of the selected LightGBM and the selected DCNv2.**
   - Its exact form is committed in m0, before any learned ranker's V result exists. The form is in the next entry and in `configs/v2/ranking.yaml`.
   - It replaces the best single arm only by the rule (at least 1% and better in 3 of 4 weeks); otherwise the single arm stays.
4. **DCNv2 is ported and timed at the start of m2, not in m0.** Then come the reference settings with 3 seeds, read after every epoch, and a stop for the user before any search.
5. **The ranker's features**: `configs/v2/ranking_columns.yaml`, committed before m0's first job. It gives every column with its group, dtype, definition and source. A column is not added, removed or redefined after a result is seen. Features are computed on the panel's 300 rows per query only, each strictly before the week's own anchor.
   - **F0, v1's features that still exist**: v1's 71 (`configs/features.yaml`), without:
     - the four snapshot fields;
     - `icf_rank` and `icf_score`, because R4 returns no candidate in v2 (`icf_pair_score` replaces them);
     - `pop_is_fallback`, if v2's R1 list no longer marks rows filled from the global list. It does not (next entry), so F0 has 64 columns.

     The definitions are v1's (by import; v1's code is not modified), with the differences named in the columns file:
     - the channel columns (`pop_rank` and the other ranks and scores, `n_channels`, `best_rank`, `rrf_score`) and `tt_dot` and `wals_dot` are the pre-ranking table's values;
     - the five history features (`img_sim_hist`, `txt_sim_hist`, `tt_sim_max_hist`, `tt_sim_top5_hist`, `ui_attr_match_cnt`) use the customer's last 50 purchases, and the two `tt_sim` features use v2's R6 vectors of the week.

     **The user's reason for 50**: v2's R6 is not v1's model, so keeping 20 for consistency has no meaning. v1's own rule ties this length to R6's history length, which is 50 in v2.

     **The consequence**: the arm "v1's configuration" of m1 is v1's hyperparameters on F0, not v1's features column by column. The v1 comparison of the final test keeps v1's 71 features (the v1 baseline, `docs/proposal.md` §5.1).
   - **F1, new in v2 (5)**, from the pre-ranking table: `r7_rank`, `r7_score`, `item_momentum_3d`, `icf_pair_score`, `seq_dot`.
   - **F2, the pre-ranker's output (2)**: the panel's score and rank. Each week's panel was scored by a pre-ranker trained only on the four weeks before it, so these two columns are out of sample in training and in evaluation alike.
   - **F3, tested as a group (2)**: `r8_pair_score` and `r10_pair_score`.
     - Each is the channel's own score of the pair with its selected configuration (`r8_category_pop.department.d365`, `r10_transition.channel_directed.d180`), built at the week's anchor. It is NaN where the channel gives the pair no score, and the channels add no pair.
     - The user first decided not to add them, then decided to test them: R8 and R10 are the only channels of the twelve with no signal in the table otherwise.
   - **Not read by the ranker**: `tt_score` and `wals_score`. They equal `tt_dot` and `wals_dot` where the channel returns the pair, and leaving them out means DCNv2 needs no separate list. The pre-ranker's lock keeps its 38 columns.
   - **Upstream scores stay raw in the table**; the model that reads them normalises within the query.
6. **Stage 4's cost cap is 30 USD.** The user has applied for a T4 quota of 4; until it is granted, every plan assumes 2.
7. **The search rules of stage 4**, from stage 3's lessons:
   - a coarse grid first, refined only where the surface is not flat;
   - after the staged search, one pre-registered combined run: every option that is above the incumbent in at least 3 weeks, together, compared with the incumbent by the unchanged rule;
   - the seed spread is measured before a selection among stochastic models;
   - a cost plan gives a realistic and a worst-case number from whole-training rates.
8. **The milestones of stage 4** (they replace the row of `docs/proposal.md` §5):
   - m0: this milestone (the V weeks' pre-ranking and panels, the wide table and samples, the untrained baselines, the unit time of the LightGBM ranker);
   - m1: the LightGBM ranker. v1's hyperparameters on F0 with 3 seeds, then F1, F2 and F3, the negatives, the coarse grid, and the combined run;
   - m2: DCNv2. The port, the unit times on both devices, 3 seeds, the stop, then the search and the ablations (without the cross layers, item ID embedding, attention over the recent purchases);
   - m3: the arms side by side, the slices, and the lock.
- **Labels in stage 4**: no label of a T week is read. In m0, V labels are read only for the pre-ranker's samples, the panels' reported recall and the untrained baselines (the next entry asks about the ranker's samples of the V weeks).
- **Reason**: the user's task and decisions of 2026-12-07.

## 2026-12-08 v2-s4-m0 phase 1: the design, the configs and the job plan (stops for the review)

Phase 1 writes the design, the two configs, the documents and the job plan, then **stops for the review**; no code of m0 is written and no job runs before it. The files:
- `configs/v2/ranking_columns.yaml`, the columns;
- `configs/v2/ranking.yaml`, m0's config;
- `results/v2_s4_m0/job_plan.csv`, the plan;
- `docs/proposal.md` §5.10, the section of stage 4 and m0.

- **`pop_is_fallback` is dropped: F0 has 64 columns.**
  - v2's R1 files still carry the flag: the R1 channel's output declaration (`POP_SPEC`) has it, and part C wrote R1 through it.
  - But v2's R1 is v1's R1 at v1's quota of 100, over the same weeks and queries. v1's record of that configuration has no fill-in row in any week F1–T4: the flag's maximum is 0.0 in every week (`results/m6_features.csv`).
  - So the flag is 0 on every R1 row and NaN elsewhere, and says nothing `pop_rank` does not.
  - Each wide-table job counts the rows of its week's frozen R1 file with the flag set, and stops if one exists.
- **The columns** (`configs/v2/ranking_columns.yaml`): the two keys and 73 features.

  | Group | Columns | Source |
  |---|---|---|
  | F0 | 64 | v1's group A without `icf_rank`, `icf_score` and `pop_is_fallback` (11); B (7); C (17); D without the four snapshot fields (8); E (21) |
  | F1 | 5 | the pre-ranking table |
  | F2 | 2 | the panel: `prerank_score` and `prerank_rank` |
  | F3 | 2 | the channels' code |

  - Sources: the channel columns and the two dots come from the pre-ranking table. `pop_bucket_score` comes from R1's code. Groups C, D and E and the four similarity features come from v1's code (`hmrec.features.item`, `.user`, `.user_item`, `.dense`), with v1's settings except the history length of 50.
  - **The ranks are ranks at the lock's quotas at 1,500**, also for a pair whose channel has no place at depth 800 (R1 has none there). So `pop_rank` and `pop_score` come from R1's list of 100.
- **How the V weeks keep the F weeks' definitions** (`docs/proposal.md` §5.10 item 2):
  - A V week's table is built by v2-s3-m0's code and columns. m0's `chunk_pairs` gives every pair of the locked union at 1,500, with each channel's rank and score, the depth, `n_channels`, `best_rank` and `rrf_score` over the six channels at 1,500, exactly as for an F week.
  - Only then are the rows with depth ≤ 800 kept, and `table_rows` adds every other column to them.
  - No column of the pre-ranking table depends on the other rows of its query, so keeping rows first gives the F weeks' values.
- **The check of the V path**: the path is first run on F4 into `check/F4/` of the new state. Its parts:
  - R12's vectors from the chain's model that predicts F4, R4's source and the lookups, all computed again;
  - the table at depth ≤ 800;
  - the samples by the lock's sampling.

  The table must equal stage 3's F4 table restricted to depth ≤ 800, every column value for value (NaN equal to NaN). The samples must equal the rows the lock reads from stage 3's F4 samples.
  - `seq_dot` and `icf_pair_score` come from sources computed again, so they may differ by at most m0's dot tolerance (1e-5 relative). The number of values that are not bit-equal is reported for every column.
  - Any other difference stops m0 before the V weeks' jobs. It is reported, and nothing is changed to make it pass.
- **The pre-ranker's V samples and models**:
  - **The samples** follow the lock's sampling. v2-s3-m0's draw (seed 42, 160 negatives per positive in drawn order) runs on every pair at 1,500, as for a D week. Kept are the positives and the first 40 × P negatives (P = the query's positives at 1,500), and of those only the rows with depth ≤ 800.
  - **F4's model is trained again first** by the same code, and its model file's sha256 must equal the lock's.
  - **The four models** follow: V1 from F1–F4, V2 from F2–F4 and V1, V3 from F3, F4, V1 and V2, V4 from F4 and V1–V3, each kept with its sha256.
  - **The panels of V1–V4** keep the top 300 of every query, written once. They are reported next to F1–F4's values, and the lock does not change whatever they are.
- **F3's two scores** (`configs/v2/ranking_columns.yaml`):
  - **`r8_pair_score`** = affinity(u, dept(j)) × pop(j), from R8's own `prepare_week` over the week's queries.
    - It is NaN where R8 does not score the article (not in A(a), or no line in [a − 7, a)).
    - It is 0 where R8 scores the article and the customer bought nothing in its department in [a − 365, a). This includes a customer with no line at all in the window, whose affinity row is all zeros, so R8 gives them no candidate.
  - **`r10_pair_score`** = S(u, j), the sum over the customer's seeds of the kept graph's edges, from R10's own functions (`window_lines`, `query_seeds`, the graphs, `score_query_chunk`) without the quota's cut. It is NaN where S is not positive: no seed, or no seed has j among its 250 kept targets, which includes an article outside A(a). This is the same rule as `icf_pair_score`.
  - **Check**: on the first part of each week, every panel pair that the channel's own ranked output returns at its selected quota must have the same score.
- **The blend's form** (`configs/v2/ranking.yaml`, `blend`): for each query, each arm's raw scores over the panel's rows are standardised within the query. That is z = (s − mean) / std, with the population std, and z = 0 for a query whose scores are all equal. Then blend = 0.5 · z_LightGBM + 0.5 · z_DCNv2, and the Top-12 is blend DESC, then `article_idx` ASC.
  - **Reason**:
    - a LambdaMART score and a DCNv2 logit are on different scales, and each drifts between trainings; a within-query z-score puts both on one scale for every query, without a parameter to tune;
    - unlike an average of ranks, it keeps how far apart a model puts two articles;
    - it is the normalisation within the query that `docs/proposal.md` §4 already uses for upstream scores.
- **The ranker's samples**: one written set per panel week, aligned row for row with the wide table's parts.
  - **Columns**: `query_id`, `article_idx`, `label`, `query_positives` (the query's positives in the panel), and `negative_order`.
  - **`negative_order`** is −1 for a positive. For a negative, it is the negative's place in v1's draw: v1's `negative_orders`, a generator seeded by (42, query_id) that permutes the query's negatives in `article_idx` order.
  - **The two readings m1 compares** come from this one set:
    - **40 negatives per positive**: rows with `query_positives` > 0 and `negative_order` < 40 × `query_positives`. That is v1's sampling exactly: min(negatives, 40 × positives).
    - **The whole panel**: every row with `query_positives` > 0.
  - **v1's rule stays**: a query without a positive in the panel gives no training row.
  - The labels stay out of the wide table: feature code reads no label.
- **The untrained baselines on V1–V4**: MAP@12 with every query of the week in the denominator, per week, pooled by query, and the weekly mean. Three orders:
  - the pre-ranker's order;
  - the RRF order of the panel's rows (`rrf_score` DESC, `best_rank` ASC, `article_idx` ASC, v1's order);
  - the upper bound given the panel: every positive first, AP@12 = min(h, 12) / min(12, |G_q|).

  Two slices:
  - **no-history**: MAP@12 over the queries whose customer bought nothing before the anchor;
  - **new-article**: for each query with a new-article label, AP@12 of the same top 12 against those labels only, averaged over those queries.
- **v1's record, quoted next to the baselines, not run again**. The task's quote mixes two records, so `configs/v2/ranking.yaml` quotes both with their sources:
  - **pooled 0.032713** is stage 1's record (`results/v_phase_metrics.csv`), and stage 1's weeks are 0.030112, 0.031332, 0.035029 and 0.034850;
  - **the weeks 0.030109, 0.031305, 0.035184 and 0.034777** are v1's configuration on the v2 runtime (v2-s1-m1, `results/v2_s1_m1/s1m1-v1-baseline/metrics.csv`). Their pooled value is 0.032724 (derived: the weeks weighted by their queries, 82,802, 74,833, 71,094 and 72,035; the same weighting gives stage 1's pooled value from its weeks exactly).
- **The unit time of the LightGBM ranker** (time only):
  - **What runs**: v1's locked hyperparameters on F0, trained for V1 on the samples of F1–F4 at 40 negatives, to 1,000 trees, with the seconds recorded after every 100. Then V1's wide table is scored.
  - **How the settings are read**: through `hmrec.ranker.v2_entry.load_locked_ranker_for_v2`, which `AGENTS.md` names as the only way a v2 run gets v1's Ranker configuration.
  - **Nothing is kept**: no score is evaluated or kept, and no V label is read.
- **The labels m0 reads**, each read recorded first:
  - **F labels**:
    - F4's, for the check's samples;
    - F1–F4's, for the ranker's samples.
  - **V labels**:
    - the pre-ranker's samples of V1–V4;
    - the V panels' reported recall;
    - the untrained baselines.
  - **R12's chain** reads the purchases of F4 and V1–V3 for its updates, as the stage-2 and stage-3 chains did. The task asks for these updates (item C1).
  - **No T week is touched.**
  - **For the review**: the ranker's samples of V1–V4 also read V labels, which the task's list (D) does not name. They are needed for m1, where the targets V2–V4 train on V1–V3, and V4's serve the final test. The design writes them in m0's labels job.
- **The states**:
  - **Read, never written**:
    - `states/s2m3-candidates`;
    - `states/s2m0-recall`, for R12's settings and tables;
    - `states/s3m0-prerank`;
    - `states/s3m1-search`.
  - **New, kept**: `states/s4m0-ranking`, **planned** at 25–35 GB. It holds:
    - the V tables: about 236 M rows (derived: 300,764 queries × 784.5 candidates at depth 800 on D1–D4) at 37.5 bytes a row (stage 3's), about 8.9 GB;
    - the check of F4: about 2.6 GB;
    - the wide table: 186.1 M rows (620,276 queries × 300) at 65–85 bytes a row (v1's V1 wide table is 68 bytes a row on the laptop), 12–16 GB;
    - the pre-ranker's samples, the panels, the ranker's samples, the sources and R12's models: about 3–4 GB.

    The storage is about 0.5–0.7 USD a month at 0.020 USD per GiB-month.
- **The job plan** (`results/v2_s4_m0/job_plan.csv`, from the measured rates of the same operations):

  | Part | Jobs | Machine | Realistic, USD | Worst case, USD |
  |---|---|---|---|---|
  | R12's chain | 1 | `n1-standard-8` + T4 | 0.0560 | 0.1399 |
  | the check of F4 | 1 | `c4-highcpu-16` | 0.1304 | 0.2608 |
  | the V weeks | 4 | `c4-highcpu-16` | 0.4173 | 0.8346 |
  | the pre-ranker's models | 1 | `c4-highcpu-16` | 0.2087 | 0.3912 |
  | the V panels | 1 | `c4-highcpu-16` | 0.1304 | 0.2608 |
  | the wide table | 8 | `c4-highcpu-16` | 1.0433 | 2.2953 |
  | the samples and baselines | 1 | `c4-highcpu-16` | 0.1043 | 0.2087 |
  | the unit time | 1 | `c4-highcpu-16` | 0.1826 | 0.3652 |
  | contingency (two CPU jobs run again; worst case only) | 2 | `c4-highcpu-16` | 0 | 0.5738 |

  That is **18 jobs at 2.27 USD realistic and 5.33 USD worst case, against m0's cap of 6 USD**. Up to 3 CPU jobs run side by side, each a part job writing only its own part, and the chain runs on the T4.

  **The order**:
  1. The chain and the check of F4 (the wide tables of F1–F4 may run beside them).
  2. The V weeks.
  3. The pre-ranker's models, then its panels.
  4. The wide tables of V1–V4.
  5. The samples and the baselines.
  6. The unit time.

  Each job's time limit is the lower of twice its worst case and what the cap has left.
- **The code of phase 2**:
  - **A new package `hmrec.ranking`** (upper layer). Its parts:
    - settings and the columns' check;
    - the V week's steps, reusing `hmrec.preranking`'s week, pairs, sources, samples and LightGBM code by import;
    - the wide table, reusing v1's feature code, R1's `bucket_decayed_scores` and R8's and R10's functions;
    - the samples, with v1's `negative_orders`;
    - the baselines;
    - the unit time.
  - **Its one label module** reads labels through a new entry, `hmrec.eval.fv_week_labels`. The entry takes F and V weeks only and refuses D and T weeks before anything is read.
  - **Rule changes this needs**, written into `AGENTS.md` with the code:
    - `hmrec.ranking` may import `hmrec.preranking` (today "no other code imports it");
    - `hmrec.ranking`'s timing module becomes a second importer of `hmrec.ranker.v2_entry`;
    - stage 4's code-rule test lists the package's modules and scripts.
  - **Tests**:
    - a poison-row test for every new computation: R8's and R10's pair scores, the history of 50, the wide table's assembly, the V path;
    - the pair scores against the channels' own output on fixtures;
    - the two readings of the samples;
    - the baselines and the upper bound by hand;
    - the label entry refusing D and T weeks.
- **Reason**: the user's task of 2026-12-07 (phase 1 stops for the review).

## 2026-12-08 v2-s4-m0: the review of phase 1 (the user's four answers)

- **Decision** (the user's, approving phase 1 with four answers):
  1. **The ranker's samples of V1–V4 read V labels** in m0's labels job, each read recorded. The task's list of V-label reads (D) omitted them by mistake. m1 needs them, and V4's serve the final test. The documents now list them with the other reads.
  2. **`r8_pair_score`**: the rule of phase 1 stands with one change. It is NaN where R8 does not score the article, and 0 where the customer has lines in [a − 365, a) but none in the article's department. **A customer without any line in [a − 365, a) gets NaN, not 0**: their affinity is 0 / 0, and the columns file's own convention is that a share is NaN when undefined, as `ui_share_ptype_52w` is. `configs/v2/ranking_columns.yaml` was changed before its first commit.
  3. **The three rule changes are approved**:
     - `hmrec.ranking` may import `hmrec.preranking`;
     - its timing module is a second importer of `hmrec.ranker.v2_entry`;
     - a new label entry for F and V weeks refuses D and T weeks before anything is read.
  4. **The T4 quota of 4 was granted on 2026-12-08.** `parallel_gpu_jobs` of `configs/v2/ranking.yaml` is 4. m0's plan does not change: it runs one T4 job. `configs/v2/runtime.yaml`, which `v2-submit` reads, still allows 2 T4 jobs at once; it is raised when a milestone plans more than 2.
- **Unchanged**: if the check of F4 or the sha256 of F4's model fails, m0 stops and reports, and nothing is changed to make it pass. At the end of phase 2: the plan against the actual time and cost, the merge to main with no tag when ci is green, and a stop. m1 is not started.
- **Reason**: the user's review of 2026-12-08.

## 2026-12-08 v2-s4-m0: one float32 rounding allowed for four float sums in the two checks (set before any job)

- **Decision** (the user's notes of 2026-12-08, before the image was tagged): four columns may differ by one float32 rounding, at most 1e-6 relative (|mine − theirs| / max(1, |theirs|)):
  - `item_price_mean_4w`;
  - `item_discount_ratio`;
  - `ui_decay_ptype`;
  - `ui_decay_section`.

  This holds in the two checks that compare two computations of the same value:
  - **the check of F4**: the V path's table and samples against stage 3's, for both outputs;
  - **the wide table's shared columns**: v1's code against the pre-ranking table.

  Every other column stays exact. The columns whose sources the check of F4 computes again (`seq_dot`, `icf_pair_score`) keep m0's 1e-5. The number of values that are not bit-equal is reported for every column: in `check_F4.csv`, and in each wide table's record.
- **Reason**: these four are float64 sums or means of a multi-threaded polars `group_by`, cast to float32:
  - the two price means of `hmrec.features.item` (`four_week_stats`, `discount_ratio`);
  - the decayed sums of `hmrec.features.user_item.history_aggregates`.

  The order of such a sum is not fixed (`docs/v1/proposal.md` §8.4), so two computations of the same value can fall on either side of a float32 rounding boundary. A one-rounding difference changes no feature: the wide table keeps v1's computed value. A larger difference is a difference of definition and still stops the job.
- **Where the exposure does not exist**, so the check stays exact:
  - the shares `ui_share_ptype_52w` and `ui_share_section_52w`: a ratio of two integer counts;
  - the dots `tt_dot` and `wals_dot`: `hmrec.vectors.dot_pairs`, one `einsum` per pair over the same vector files;
  - `item_momentum_3d`: from integer counts;
  - the item and customer counts, the days, `age` and the codes;
  - `rrf_score`: a row-wise sum in a fixed channel order;
  - the channel columns read from the frozen files.
- **Where it is**:
  - the rule is in `configs/v2/ranking.yaml` (`float_sums`: the four columns and `relative_tolerance` 1e-6), read by `hmrec.ranking.check` (through `week.compare_output`) and by `hmrec.ranking.wide.check_shared`;
  - it replaces phase 2's first version, a constant of `wide.py` (committed in `f63f26e`, never run) that allowed 1e-6 on every float shared column;
  - the docstrings, the config's comments and `docs/proposal.md` §5.10 now say "value for value, except the float sums".
- **A correction of the entry "v2-s4-m0 phase 1"**: the V path's check of F4 writes into `prerank/F4/` of stage 4's state, where stage 3's code writes a week's outputs, not into `check/F4/` as that entry says. The config's comment says so.
- **Reason**: the user's notes of 2026-12-08.

## 2026-12-08 v2-s4-m0: the results (the V panels, the wide table, the samples, the baselines, the unit time)

- **The images**, each tagged after its commit's ci passed:
  - `image-v2-s4-m0` on `a73ae75` (CPU `sha256:b995d920111a937973975f0b5632d4dc486f744e186567654f83ac731454a00a`, GPU `sha256:d65ab631e5312e0f762b15d7e58534a658e8cf0e27cdd7392026b25f4052d3a8`): the chain, the check of F4, the V weeks, the pre-ranker's models; wide-F1's first attempt;
  - `image-v2-s4-m0-2` on `debfccf` (CPU `sha256:a6fb6d4e78d64651f5b16debd29bcb3947593ec3fc839fec168031cf6b97dfde`): the wide tables; the panels' first attempt;
  - `image-v2-s4-m0-3` on `84344a0` (CPU `sha256:e83bda1afeebdb0d9b553ecc75592110ae55650d56250b8198782265644ec1c4`): the panels' report, the labels job, the unit time.
- **R12's chain**: from stage 3's model that predicts F4 (sha256 `ca2f0282bac7b730d11a57a870fce9896722934a858fc869028be709c99f5b9d`), the locked update on F4, V1, V2 and V3 (19.1–22.8 s each, on the T4).
- **The check of F4 passed, every value bit-equal** (`results/v2_s4_m0/check_F4.csv`): the table at depth ≤ 800 (63,112,037 rows, 41 columns) and the samples (3,336,962 rows, 44 columns) equal stage 3's, including the two recomputed columns and the four float sums. No tolerance was used.
- **F4's model trained again has the lock's sha256** (`088a56fcbf7ae6315618189657d9f497ccf977b1611f3b65e540161bf4328c6c`). The models that predict V1–V4 are in `states/s4m0-ranking/prerank_search/m0-models/`, with their sha256 in `results/v2_s4_m0/prerank_models_m0-models.csv`.
- **The panels of V1–V4**: 300 rows for each of 300,764 queries. Each panel equals the scoring's sums (within 3.1e-16; the new-article hits are equal). Pooled Recall@300 is 0.33183 (V1–V4: 0.31409, 0.34556, 0.33031, 0.33947), against F1–F4's 0.32055: +3.52% (derived). Both gates pass in every week: the new-article ratio is 1.018–1.147 and the no-history ratio 0.844–0.922. The lock is unchanged.
- **The wide table**: 186,082,800 rows of the eight panels, 73 features, 80.1 bytes a row (14.9 GB). Every check passed in every week:
  - the R6 article vectors have norm 1 within 2.4e-7;
  - no R1 fill-in row exists, in the frozen file or generated again, as phase 1 said;
  - `pop_bucket_score` equals `pop_score` exactly;
  - every shared column is bit-equal;
  - F3 equals R8's and R10's own output on the first part.
- **The ranker's samples**: 349,464 of 620,276 queries have a positive in their panel (645,945 positives). The 40-negative reading holds 26,242,750 rows and the whole-panel reading 104,839,200.
- **The untrained baselines on V1–V4, MAP@12 pooled**:
  - the pre-ranker's order: 0.030259;
  - the RRF order of the panel: 0.021597;
  - the upper bound given the panel: 0.333968.

  Against them, v1's trained ranker scores 0.032713 (stage 1's record), so the pre-ranker's order is 7.50% below it (derived).
- **The unit time of the LightGBM ranker** (v1's locked hyperparameters on F0, V1 from F1–F4 at 40 negatives: 13,428,925 rows): 500 trees in 210.6 s, 1,000 in 382.8 s; V1's 24,840,600 rows scored in 138.9 s; a true peak of 6.91 GB.
- **Two attempts stopped on bugs of the new code**, each fixed, tested, committed and run again from a new image:
  - **wide-F1**: the view of stage 3's code named only F4 and the V weeks as F weeks;
  - **the panels' report**: `pooled_slices` was given every week's rows for one week. The panels were committed before the report, so the second attempt read no label.
- **The labels read**, each recorded first:
  - F labels: F4 (the check), F1–F4 (the ranker's samples);
  - V labels: V1–V4 (the pre-ranker's samples, the panels' recall, the ranker's samples, the baselines);
  - the chain read F4's and V1–V3's purchases;
  - no T week was touched.
- **Cost**: 20 jobs, 5,989 s, **1.3037 USD computed** against 2.27 realistic and 5.33 worst case, and the cap of 6 (`results/v2_s4_m0/jobs.csv`). Stage 4 so far: 1.3037 of 30. v2 so far: 181 jobs, 34.7383 USD of 100.
- **The state** `states/s4m0-ranking` holds 835 objects, 29,243,595,312 bytes (planned 25–35 GB).
- **Next**: m1 (the LightGBM ranker) is not started; the user decides when.
- **Reason**: the user's task of 2026-12-07 and the approval of 2026-12-08.

## 2026-12-08 v2-s4-m1 starts: the user's decisions and the rules of the search of the LightGBM ranker

- **What m1 is** (the user's task of 2026-12-08): the search config committed first, then the staged search of the LightGBM ranker on V1–V4, the pre-registered combined run, and the selected configuration. m1 runs no DCNv2 and no blend, and writes no lock: the lock is m3's. No label of a T week is read. Phase 1 (the config, the code plan, the documents and the job plan) stops for the review; phase 2 runs the stages one after another and stops only where the rules below say so.
- **Decision** (the user's, 2026-12-08):
  1. **The capacity stage is a cross around v1's point** (31 leaves, min_data_in_leaf 500), not the full 3 × 3. It is refined only where the surface is not flat (the edge rule, D3 below).
  2. **The learning rates are 0.05, 0.1 and 0.2; the negatives are 40 per positive, 80 per positive and the whole panel.**
  3. **m1's cost cap is 15 USD.** The advisor's earlier estimate of 3–6 USD was too low: it did not multiply by the four target weeks.
  4. **The seed spread of the final configuration is measured in m3**, with the arms side by side. m1 measures the spread on the reference only.
- **Why these grids** (the user's reasons):
  - **The centre is v1's lock.** v1's own V-phase search (leaves 31, 63 and 127 by min_data_in_leaf 500 and 100; negatives 40, 60 and 80) kept its defaults, and its eight configurations lay between 0.0325 and 0.0330 pooled (`docs/v1/proposal.md` §9.7). So leaves go down to 15 as well as up to 63, and min_data_in_leaf moves by a factor of 4 each way (125 and 2,000).
  - **The negatives**: a query with a positive has about 1.9 positives in its panel (645,945 positives in 349,464 queries over the eight panel weeks, `results/v2_s4_m0/ranker_samples_labels.csv`: 1.85, derived). So 40 per positive is about a quarter of the panel's negatives (74 of 298, derived), and 160 per positive would already be the whole panel (296, derived): the grid is 40, 80 and the whole panel.
  - **The negatives come late** because the whole panel makes every later run about four times as large (104.8 M rows against 26.2 M over the eight weeks; 53.3 M against 13.3 M a target, derived from the same table).
- **What a run is** (the user's section B):
  - A configuration is trained once for each target: V1 from F1–F4, V2 from F2–F4 and V1, V3 from F3, F4, V1 and V2, V4 from F4 and V1–V3. It reads m0's samples and wide table without writing them, and scores every row of the target's panel.
  - **The statistic** is MAP@12 pooled by query over V1–V4, every query in the denominator. The weekly values, the weekly mean and the two slices (no-history and new-article, m0's definitions) are reported next to it.
  - **The trees, by v1's rule**: P(k) is the pooled MAP@12 with the first k trees at the configuration's reading points, and k* is the smallest k with (max P − P(k)) / max P < 1%. The scores at the reading points come from one pass over the trees (staged scoring, as v1's `staged_raw_scores`).
  - **The extension**: if the k* of a configuration that would become the incumbent is its last reading point, it is trained once more to 1.5 times its trees and read again. If k* is still the last point, m1 stops and asks.
  - **Fixed for every run, from v1's lock** (through `hmrec.ranker.v2_entry`): lambdarank, the truncation level, feature and bagging fractions 0.8, the six article codes as categories, the histogram mode, the four-week window. They are not searched.
- **The stages** (`configs/v2/ranking_search.yaml`, committed before the first job; the grids are never extended after a result, and a run added later is labelled as added):
  - **S0, the reference and the seed spread**: v1's locked hyperparameters (learning rate 0.05, 31 leaves, min_data_in_leaf 500) on F0's 64 columns, 40 negatives per positive, 1,000 trees read every 100, with LightGBM seeds 42, 43 and 44 (the sampling seed stays 42). Seed 42 is the first incumbent. The seed spread is the largest minus the smallest of the three pooled values, each at its own k*. The reference is reported next to the pre-ranker's order (0.030259), the RRF order (0.021597) and v1's two records (0.032713 of stage 1; 0.032724 on the v2 runtime, the like-for-like one), per week and pooled.
  - **S1, the learning rate**: 0.1 (500 trees, read every 50) and 0.2 (250, read every 25), against 0.05.
  - **S2, the feature groups**, on the incumbent: F0+F1, F0+F2, F0+F3 and F0+F1+F2+F3, in this order, against F0.
  - **S3, the capacity**, a cross around the incumbent's (31, 500): num_leaves 15 and 63 at min_data_in_leaf 500; min_data_in_leaf 125 and 2,000 at 31 leaves.
  - **S4, the negatives**: 80 per positive, then the whole panel, against 40. The whole panel's Dataset is built file by file, within the memory line. Queries are never sampled.
  - **S5, the combined run** (D4), once.
- **The rules**, with the user's reasons:
  - **D1, the selection rule**: `configs/selection_rule.yaml` unchanged, with one addition: **the margin is the larger of 1% and the relative seed spread of S0**. Within a stage, v1's rule for several candidates applies in the listed order: a candidate passes if it beats the incumbent by the margin and is better in at least 3 of 4 weeks; among the passing ones, those within 1% of the best are about equal and the first listed wins. *Reason*: a difference smaller than one configuration's spread over seeds cannot be told from the seed (`docs/proposal.md` §3, §4: the seed spread is measured before any selection among stochastic models, and the margin is at least that).
  - **D2, the incumbent changes only when a candidate passes.** A cheaper candidate that only ties does not replace it: it is reported with its cost and goes to D4. *Reason*: stage 3's lesson about "a tie goes to the cheaper option" for choices that cost almost nothing. In v2-s3-m1 the rule rejected six options that each scored above the incumbent they were compared with by less than 1% (G1, G2, G4, lambdarank, 63 leaves, more trees), and its cost-ordered form kept the cheaper value on such ties. Run A, which put them together, scored 3.41% above the rule's final configuration (`docs/decisions.md`, 2026-12-07).
  - **D3, the edge rule, registered now**: if the winner of S1, S3 or S4 is at the edge of its grid, one more step outward is run and compared with the new incumbent by D1: the learning rate 0.025 with 2,000 trees or 0.4 with 125; num_leaves 7 or 127; min_data_in_leaf 31 or 8,000; the negatives have no step beyond the whole panel. *Reason*: the grids are coarse (decision 7 of 2026-12-07: refine only where the surface is not flat), and a winner at an edge says the surface may still rise beyond it.
  - **D4, the combined run**: for each parameter (the learning rate, each feature group, num_leaves, min_data_in_leaf, the negatives), the value with the highest pooled MAP@12 among those that are above the incumbent of their stage in at least 3 weeks and were not adopted; all of them together with the incumbent's other values, in one run, compared with the final incumbent by D1. If no such value exists, S5 is not run. *Reason*: run A of stage 3 showed that options each below the margin can add up; registering the combination now keeps it from being chosen after the results (decision 7 of 2026-12-07).
  - **D5**: every comparison uses one machine type and thread count (`c4-highcpu-16`, the v2 runtime's threads).
- **Phase 2 stops only if** (the user's section E):
  - the plan recomputed from S0's actual times puts the realistic cost of what is left above what the cap has left;
  - a k* is the last reading point after the one extension;
  - a check fails, or a job would pass the memory line.

  Otherwise each stage starts when the plan names its runs as runnable from the state's tables. Up to 3 CPU jobs run side by side; no GPU job.
- **What m1 keeps and reports** (the user's section F):
  - a new kept state for m1's models, curves and records; m0's state is read only;
  - the scores of every panel row of V1–V4 for the reference and for the final incumbent (m3 needs them for the blend); the other runs keep their sums and curves;
  - for every run: the curve, k*, the pooled and weekly values, the two slices, the seconds and peak memory of each step, the cost per week;
  - for the final incumbent: the gain importance by column and by group (F0's v1 groups A–E, F1, F2, F3), and its difference from the reference, from the pre-ranker's order and from v1's record on the v2 runtime, per week;
  - a table of every stage's decision: candidate, pooled, difference, weeks better, passed or not, and why;
  - the labels: V labels are read to evaluate every run, each read recorded. No T label.
- **At the end of phase 2**: m1's section of `docs/final_report.md` with the plan against the actual time and cost, its §8 and §9, `docs/status.md` and the proposal's results. The selected configuration is reported, not locked. When ci is green, the branch is merged into main with no tag, and the work stops; m2 is not started.
- **Reason**: the user's task and decisions for v2-s4-m1 of 2026-12-08.

## 2026-12-08 v2-s4-m1 phase 1: the search config, the reader, the readings, the code plan and the job plan (stops for the review)

Phase 1 writes the search config, the documents and the job plan, then **stops for the review**; no code of m1 is written and no job runs before it. The files:
- `configs/v2/ranking_search.yaml`, the search: every run named, the rules, what is kept;
- `results/v2_s4_m1/job_plan.csv`, the plan;
- `docs/proposal.md` §5.11 (new) and §5, §5.10 and §6 brought up to date; `docs/status.md`; `AGENTS.md` §13 (the user's rules of m1).

- **The reader (the user's question in section B): every column is read raw, the same for every run and for the final scoring.** No column is normalised within the query, and no column is added. The upstream scores this covers:
  - the ranks: `pop_rank`, `rep_rank`, `sib_rank`, `wals_rank`, `tt_rank`, `r7_rank`, `best_rank`, `prerank_rank`;
  - the functions of the ranks: `n_channels`, `rrf_score`;
  - the channel scores: `pop_score`, `rep_score`, `sib_score`, `r7_score`, `pop_bucket_score`;
  - the dots: `tt_dot`, `wals_dot`, `seq_dot`;
  - the pair scores: `icf_pair_score`, `r8_pair_score`, `r10_pair_score`;
  - the pre-ranker's `prerank_score`.

  Why:
  1. **It is stage 3's reader.** v2-s3-m0 timed LightGBM on raw values and left the choice to m1 (its reading 11); v2-s3-m1's search and the pre-ranker's lock read raw values. v1's ranker read raw values, and m0's unit time did.
  2. **The table already holds the within-query form of every channel's score.** A channel's rank is its score normalised within the query over the channel's whole list, before the union's depth and before the panel's cut of 300: that is the "full candidate set before truncation" of `docs/proposal.md` §4. `best_rank`, `n_channels` and `rrf_score` are functions of those ranks, and `prerank_rank` is the pre-ranker's score normalised within the panel. A tree splits on these exactly as it would on a normalised score.
  3. **The rest cannot be normalised as §4 says from the committed tables.** `prerank_score` and the F3 pair scores exist only on the panel's 300 rows, so a normalisation over the candidates before truncation is not available; one over the panel's rows would be a new definition.
  4. **A transform in the reader would redefine columns** of `configs/v2/ranking_columns.yaml` after m0's results (the baselines), which that file forbids; normalised copies would add columns.

  **A conflict to resolve at the review** (`AGENTS.md` asks to point it out): `docs/proposal.md` §4 says upstream scores are normalised within a query over the full candidate set before truncation, and §5.10 and the comment of `configs/v2/ranking_columns.yaml` say that the model that reads the table normalises them within the query over the panel's rows; no LightGBM reader of v2 has done so. This proposal keeps LightGBM's reader raw. If the user wants the normalisation tested, it can be registered now, before any result, as one more candidate of S2 (for example the incumbent's columns with every continuous upstream score among them, of the twelve listed above as channel scores, dots, pair scores and `prerank_score`, replaced by its z-score within the query over the panel's rows); it is not in the config. DCNv2 (m2) needs a transform of its inputs anyway, decided with its port; the blend standardises the two arms' outputs within the query (`configs/v2/ranking.yaml`).
- **The readings I had to choose** (each open to the user's correction before phase 2):
  1. **The state**: a new kept state, `states/s4m1-lgb`. m0's state `states/s4m0-ranking` is read and never written.
  2. **A run is one job** that trains and measures V1–V4 in turn (a part job; up to 3 side by side). Each target's folder is committed with its record last, so a stopped run is resumed by its job again. **S0 is one job per target** (S0-V1 … S0-V4): the three seeds share one reading, one Dataset and one table read.
  3. **The relative seed spread** is (the largest − the smallest of the three pooled values, each at its own k* on its 1,000-tree curve) / seed 42's pooled value. The margin max(1%, spread) applies to every comparison of m1: within a stage, the edge steps and S5. **Within one training** (the trees, k*) the tolerance stays 1%, and **"about equal" among passing candidates stays 1%**, as D1 writes it.
  4. **The order of the candidates** is the task's: S1 0.1, 0.2; S2 F1, F2, F3, all three; S3 15 and 63 leaves, then min_data_in_leaf 125 and 2,000; S4 80, the whole panel.
  5. **The trees of S2–S5**: a run trains to the maximum and step of its learning rate (1,000 by 100 at 0.05, 500 by 50 at 0.1, 250 by 25 at 0.2; the edge steps 2,000 by 200 and 125 by 5), times 1.5 when the incumbent it is compared with got its reading from an extension at the same rate. Every run reads its own k*.
  6. **The extension** trains from scratch to 1.5 times the trees, rounded up to a multiple of the step, with the same seed and Dataset. LightGBM's deterministic mode gives the same first trees, so the extended curve must equal the first run's sums at every shared point; otherwise the job stops. The stage's decision is made again with the extended reading. **S0's spread is read on the three seeds' first curves**: only seed 42, the incumbent, is extended if its k* is 1,000.
  7. **The edge rule**: "the winner" is the incumbent the stage leaves, kept or new. So S1 keeping 0.05 calls for 0.025, S1 choosing 0.2 calls for 0.4, and 0.1 calls for nothing. In S3 the centre (31, 500) is no edge, and the winner's arm of the cross names its step. **S4 has no edge step**: none is named below 40, and none exists beyond the whole panel.
  8. **D4**: "above the incumbent of their stage in at least 3 weeks" means strictly higher than the incumbent the value was compared with, in at least 3 of the 4 weeks, at both runs' k*. A group's value comes from its own S2 run (F0 plus that group); the run with all three groups is reported and is a value of no single parameter. An edge step is a value of its parameter. Of several values of one parameter, the highest pooled one; on equal values, the first listed.
  9. **The seeds**: LightGBM's `seed` is 42, 43 or 44, and `data_random_seed` 42 is passed to the Dataset and to training. So the three seeds share the bins and differ in the bagging and feature-sampling draws.
  10. **The reader check** (S0-V1): the Dataset built from the files one at a time (`lightgbm.Sequence`, as stage 3) must equal, byte for byte, the Dataset m0's unit time built from one array; otherwise the job stops.
  11. **The measure**: the scores are float64 sums of blocks of `read_every` trees (v1's `staged_raw_scores`), ordered by score DESC, then `article_idx` ASC; AP@12 is v1's (`hmrec.eval.metrics`), and every query of the week is in the denominator. Every target also measures the pre-ranker's order with the run's own code, and its sums must equal m0's record within 1e-9 relative; otherwise the job stops.
  12. **The labels**: each target's V labels are read through `hmrec.ranking.answers` (`hmrec.eval.fv_week_labels`) with a new purpose, recorded first in `label_access_{part}.csv` of m1's state. Training reads m0's samples, whose labels m0 read and recorded.
  13. **The final job** scores the reference and the final incumbent again at k* from their kept models (the sums must equal the runs' records exactly). It keeps both configurations' float64 scores of every V1–V4 panel row, and writes the gain importance (F0's columns by v1's groups A–E of `configs/features.yaml`, then F1, F2, F3), the comparisons and the decision table. Every other run keeps its models (one file a target, with its sha256), its sums at every reading point and its records.
  14. **A run's cost per week** (D2's report) is the seconds of reading, the Dataset, training to k* and scoring one model at k*, the mean over the four targets, times the machine's price per hour.
  15. **Rule E is checked after S0, as written, and again after every stage's decision**: the plan of what is left is recomputed from S0's measured rates and the path chosen so far. Without the later checks, a decision that doubles every later run (S1 adopting 0.025 with 2,000 trees) could pass the cap before the next check.
  16. **Run names** write the decimal point as "p" (`S1-lr0p1`), as in stage 3.
- **The code plan** (written in phase 2, after the review):
  - **New modules of `hmrec.ranking`**, modelled on stage 3's search:
    - `search_settings` (the config), `search_rule` (k*, D1–D4), `search_plan` (the walk: the runs, the incumbents, the runnable runs), `search_records` (the run tables, the costs, the decision table), `search_measure` (MAP@12 and the slices at every reading point, part by part), `search_context` (m1's state for writing, a view of m0's state for reading): neither torch nor lightgbm;
    - `lgb_search` (LightGBM side): the training rows from m0's samples and wide parts, the Dataset file by file, training, staged scoring, the final job.
  - **Reused by import**:
    - v1's Ranker: `hmrec.ranker.v2_entry.load_locked_ranker_for_v2_batch` (the locked configuration with the v2 runtime's threads), `ranker.train.dataset_params`, `.training_params` and `.gain_importance`, `ranker.predict.staged_raw_scores`;
    - stage 3: `preranking.search_rule.Value` and `.check`, the Sequence reader and the target commit of `preranking.lgb_search` and `.search_job`, `preranking.training_rows.tracked_step`, the cost helpers of `preranking.search_records`;
    - m0: `ranking.samples` (the two readings), `ranking.answers`, `ranking.baselines` (AP@12 and the slices), `ranking.timing.training_arrays` (the reader check), `ranking.records.write_once`.
  - **v1's rule for the trees and for several candidates** (`hmrec.hpo.selection.choose_num_trees`, `.choose_winner`) is written again in `search_rule`: `hmrec.ranking` may not import `hmrec.hpo`. A test compares the two on cases.
  - **Scripts**: `scripts/v2_rank_search.py --run <run>` (one part job per run; the LightGBM side imported inside the job) and `scripts/v2_rank_search_status.py` (the walk, on the laptop). `infra/operate.sh v2-submit` accepts the new part command.
  - **Rule changes this needs** (for approval; written into `AGENTS.md` with the code, as in m0):
    - `hmrec.ranking.lgb_search` becomes a second importer of `hmrec.ranker.v2_entry` in stage 4 (today only `timing`);
    - `hmrec.eval.label_access` gets the purpose of m1's evaluation;
    - `tests/unit/test_ranking_code_rules.py` lists the new modules and scripts.
  - **Memory**: the Dataset is built from the files one at a time, so the raw rows are never held whole. The largest Dataset is the whole panel with every group, at most 53.8 M rows × 73 columns, about as many cells as stage 3's 130.3 M × 30, whose training peaked at 17.2 GB (`results/v2_s3_m1/search_memory_L6-neg160.csv`), below the line of 25.0 GB of `c4-highcpu-16`. Scoring goes part by part.
  - **Tests**: v1's k* rule and multi-candidate rule against `hmrec.hpo.selection` on cases; the margin, the edge steps and D4 on hand-made curves; the walk of the plan on fake records; the measure and the slices by hand; the two readings of the samples and the Dataset built from parts against one array; the seeds sharing a Dataset; the extension's equal first trees; a whole run on a small fixture.
- **The job plan** (`results/v2_s4_m1/job_plan.csv`, from m0's unit time: reading 63.9 s, the Dataset 5.3 s, 1,000 trees 382.8 s on 13.43 M rows of 64 columns, 24.84 M rows scored in 138.9 s):
  - **realistic: 19 jobs, 14.4 CPU hours, 11.28 USD** (the sum of the plan's rows). Its path: S0 1.54; S1 0.64 and its edge step 0.025, 0.97 (0.05 kept); S2 2.39; S3 2.39 (one group adopted, the centre kept); S4 2.56, of which the whole panel 1.66; S5 0.59; the final job 0.20. About 9 to 10 hours of wall clock with 3 jobs side by side.
  - **worst: 23 jobs, 39.8 CPU hours, 31.14 USD**. Its path: the reference extended to 1,500 trees, so every later run at 0.05 trains to 1,500; all three groups adopted; S3's edge at 127 leaves; the whole panel adopted and extended to 2,250 trees; S5 on the whole panel with 63 leaves; one job run again; every time × 1.25.
  - The worst case is above the cap of 15. Rule E stops phase 2 before the running cost passes it.
  - **The costly branch**: if S1 adopts 0.025 (2,000 trees), the realistic cost of S2–S5 alone becomes about 13.6 USD (derived from the same rates), and the check after S1 (reading 15) would stop phase 2.
- **Reason**: the user's task for v2-s4-m1 of 2026-12-08 (phase 1 stops for the review).

## 2026-12-08 v2-s4-m1: the review of phase 1 (the user's five answers); S2b added before any result

- **Decision** (the user's, approving phase 1 with five answers):
  1. **The reader**: raw for every run, as phase 1 proposed. It is the default.
  2. **One run is added now, before any result**, to test the normalisation that `docs/proposal.md` §4 names: **stage S2b**, right after S2's decision (`configs/v2/ranking_search.yaml`, `stages.S2b`, labelled as added).
     - **The run** (`S2b-zscore`): the incumbent's columns plus, for each continuous upstream score among them, one added column with its z-score within the query over the panel's rows. The raw columns stay.
       - The scores: the channel scores (`pop_score`, `rep_score`, `sib_score`, `pop_bucket_score`, `r7_score`), the dots (`tt_dot`, `wals_dot`, `seq_dot`), the pair scores (`icf_pair_score`, `r8_pair_score`, `r10_pair_score`) and `prerank_score`, as far as the incumbent's groups hold them.
       - z = (x − mean) / std over the query's non-NaN values in its panel (all 300 rows of the wide part, not only the sampled rows), with the population std. NaN stays NaN, and a query whose values are all equal gets 0.
       - The added column is named `<column>__zq`.
     - **It is compared with the incumbent by rule D1.** If it is above the incumbent in at least 3 weeks without passing, "the reader" is a parameter of rule D4. It has no edge step.
     - **Reason** (the user's): the scale of these scores drifts from week to week (the weekly chains, a pre-ranker retrained every week). m0's weekly means of `prerank_score` are 0.216, 0.105 and −0.123 in F1, V1 and V4, and of `tt_dot` 0.464, 0.447 and 0.422 (`results/v2_s4_m0/wide_stats_{F1,V1,V4}.csv`). Ranks do not drift, but `seq_dot`, `wals_dot` and the pair scores have no rank column.
     - **Its row in the job plan** (`results/v2_s4_m1/job_plan.csv`): 0.63 USD realistic (F0+F2 with 7 z-score columns, 73) and 1.16 worst (all groups with 12, 85). The worst path now carries S2b's 12 columns from S3 on.
     - **The plan's totals** move from 19 jobs and 11.28 USD to **20 jobs and 11.91 USD realistic**, and from 23 jobs and 31.14 USD to **24 jobs and 34.59 USD worst** (the sums of the plan's rows).
  3. **The documents**:
     - `docs/proposal.md` §4 now says what is done: the tables store upstream scores raw; the neural models normalise their inputs; the tree models read raw values, and whether the ranker also gets within-query z-scores is decided by S2b.
     - §8 gets a limit: the locked pre-ranker reads raw upstream scores, and the normalisation was not tested in stage 3. **The lock does not change.**
     - The sentences of §3 and §8 that said the drift is "handled by normalising upstream scores within a query" now say what holds: the rank columns, and S2b's test.
  4. **Readings 1–16 of phase 1 stand**, including the edge rule (0.05 kept calls for 0.025) and the cost check after every stage.
  5. **The two rule changes are approved**: `hmrec.ranking.lgb_search` as an importer of `hmrec.ranker.v2_entry`, and the new label-read purpose of m1's evaluation. They are written into `AGENTS.md` with the code.
- **Unchanged**: at the end, the plan against the actual time and cost, the merge to main with no tag when ci is green, and a stop. m2 is not started.
- **Reason**: the user's review of 2026-12-08.

## 2026-12-08 v2-s4-m1: the code of the search (written after the review, before any job)

- **Decision**: the search is the modules `search_settings`, `search_rule`, `search_plan`, `search_records`, `search_inputs`, `search_measure` and `search_context` of `hmrec.ranking` (neither torch nor lightgbm) and `lgb_search` (LightGBM side), with `scripts/v2_rank_search.py --run <part>` (one part job; the LightGBM side imported inside the job) and `scripts/v2_rank_search_status.py` (the walk, on the laptop). `infra/operate.sh v2-submit` accepts the new part command. The two approved rule changes are written into `AGENTS.md` §5 and §13: `lgb_search` imports `hmrec.ranker.v2_entry`, and `hmrec.eval.label_access.RANK_SEARCH_LABELS_PURPOSE` is the purpose of m1's label reads (the config's text must equal it, or the job stops). No new Python or OS package.
- **How the code reads the config** (none of it changes a rule of the config):
  1. **The walk** (`search_plan.resolve`) reads the finished parts' tables of m1's state and stops at the first stage that waits for a run; a job runs only a part it names as runnable. A part's tables count only once its parts row, written last, exists.
  2. **The measure** is m0's code (`hmrec.ranking.baselines`: v1's AP@12), applied part by part to each reading point's scores; a week's sums are (queries, sum of AP@12) per point and slice, so the pooled value is the sum over the targets divided by their queries.
  3. **The z-scores of S2b** are computed in float64 over the query's non-NaN values in its whole panel part and stored as float32. "All values equal" is read as the query's smallest non-NaN value equal to its largest, not as a standard deviation of 0, which float sums can miss.
  4. **The cost of a target up to a point** is the seconds of reading, the Dataset, training to the point, reading the target's panel and scoring to the point, times the machine's price; measuring is left out, as in stage 3. In an S0 part the three seeds share the reading and the Dataset, and each seed's rows carry them in full.
  5. **The checks that stop a job**: the pre-ranker's order of each target against m0's record (1e-9); every query of the week measured; an extension's sums at its first run's points equal to them, exactly; the reader check in S0-V1 (the file-by-file Dataset and the one-array Dataset of m0's unit time, byte for byte); a step whose true peak passes the memory line; the final job's sums at k* equal to the run's, exactly.
  6. **The final job** keeps the float64 scores (`query_id`, `article_idx`, `score`) of every V1–V4 panel row in `ranking_search/final-reference/` and `final-final/`. It also writes the gain importance by column, with the group (F0's v1 group A–E, F1, F2, F3, or S2b for an added z-score), the comparison table and the decision table.
- **Tests**:
  - v1's rules written again equal `hmrec.hpo.selection` on 500 random cases;
  - the walk on hand-made books (S0's parts, the extension and the stop, S1's edges, S2's choice, S2b, D4, S5, the final job);
  - the z-scores and the two readings by hand, and AP@12 by hand;
  - on the LightGBM side: a seed changes the draws but not the shared bins; a longer training has the same first trees; and S0's four parts, an extension and the final job run on a fake m0 state. There, the reader check is byte-equal and the extension's sums equal the first run's.
- **Reason**: the user's approval of phase 1 and the start of phase 2 (2026-12-08).

## 2026-12-09 v2-s4-m1: the results (the search of the LightGBM ranker; m1 closed)

- **Decision**: by the committed search (`configs/v2/ranking_search.yaml`) and its rule (`configs/selection_rule.yaml` with the margin max(1%, S0's relative seed spread)), **the selected LightGBM ranker is S2-f1 at 400 trees**. It is v1's hyperparameters (lambdarank, rate 0.05, 31 leaves, min_data_in_leaf 500, the fixed settings of v1's lock) on F0+F1 (69 columns), with the raw reader and 40 negatives per positive. It is **reported, not locked**: the lock is m3's, after DCNv2 and the blend (the user's task of 2026-12-08). No DCNv2 and no blend was run, and no lock was written.
- **What the search found** (`docs/final_report.md` §6.2, Tables 57–61; `results/v2_s4_m1/`): MAP@12 pooled by query over V1–V4, every query in the denominator.
  - **S0, the reference** (seed 42, k* 500): 0.033040. Seeds 43 and 44: 0.033057 and 0.033002. The relative spread is 0.001660, so the margin is 1%.
  - **S1**: 0.1 −0.39% (2 weeks better), 0.2 −1.17% (0 weeks); 0.05 stays. Its edge step, 0.025 with 2,000 trees, was +0.31% (3 weeks) and did not pass.
  - **S2**: **F0+F1 +2.65% in all four weeks, adopted**. F0+F2 +0.08% (2 weeks), F0+F3 +0.62% (4), F0+F1+F2+F3 +1.44% (2).
  - **S2b**: the z-scores of S2-f1's nine continuous upstream scores, as added columns, gave +0.38% (4 weeks), below the margin. The ranker reads raw values.
  - **S3**: 15 leaves +0.01% (3 weeks), 63 leaves +0.57% (2), min_data_in_leaf 125 +0.20% (2), 2,000 +0.59% (4). The centre stays, so no edge step ran.
  - **S4**: 80 negatives +0.06% (2 weeks), the whole panel −1.40% (1 week; −47.0% on the customers without history, +5.3% on the new articles, derived).
  - **S5**: the five values of rule D4 together (0.025 with 2,000 trees, F3, the z-scores, 15 leaves, min_data_in_leaf 2,000; 82 columns) gave +0.20% in all four weeks, below the margin. S2-f1 stays.
  - **No extension** was needed, and rule E never stopped phase 2. It was checked after S0 and after every stage (`results/v2_s4_m1/plan_checks.csv`).
- **The selected configuration against the baselines** (the final job, `final_comparison_final.csv`):
  - 0.033916 against 0.032724 for v1's trained ranker on the v2 runtime: +3.64%, higher in every week;
  - against 0.030259 for the pre-ranker's order of the same panels: +12.09%, higher in every week and both slices.

  F1 takes 12.2% of its gain (`seq_dot` 5.6%, `item_momentum_3d` 4.8%).
- **The checks**: every check passed, and no step passed the memory line (the highest true peak was 17.36 GB, S4-whole).
  - The reader check was byte-equal.
  - All 68 checks of the pre-ranker's order were within 2.12e-16.
  - The final job's sums equal the runs' records exactly.
- **Kept for m3**: the float64 scores of every V1–V4 panel row for the reference at 500 trees and for S2-f1 at 400, in `states/s4m1-lgb/ranking_search/final-reference/` and `final-final/`.
- **Labels**: V labels only, 68 reads, each recorded first with m1's purpose. No T week was touched.
- **Cost**: 20 jobs on `c4-highcpu-16` with 13 threads, 12.903 CPU hours, **10.0964 USD computed** of the cap of 15. The plan was 11.91 realistic and 34.59 worst, so m1 came at 0.85 of its realistic plan. v2 so far: 201 jobs, 44.8347 USD of the budget of 100.
- **Limits** (`docs/final_report.md` §8): the value is on the weeks it was selected on. Changes between the seed spread and the margin are neither selected nor shown to be noise. The seed spread covers LightGBM's seed only. S2b did not test the z-score of `prerank_score`, because F2 was not adopted.
- **Reason**: the committed search and rule, run as the user's task of 2026-12-08 asked. m1 ends here; m2 is not started.

## 2026-12-09 v2-s4-m2 starts: the user's decisions of 2026-12-09 (the LightGBM arm at 600 trees, m3's two diagnostic runs, phase A of DCNv2, the device)

- **Decision** (the user's, with their reasons):
  1. **At the lock (m3), the LightGBM arm S2-f1 is read at 600 trees, not at the rule's 400.**
     - Its pooled MAP@12 is 0.033916, 0.034132, 0.034208 and 0.034226 at 400, 500, 600 and 900 trees (`results/v2_s4_m1/search_sums_S2-f1.csv`). 600 is 0.86% above 400 (derived) and higher in all four weeks: 0.031074, 0.032747, 0.036343 and 0.037220 against 0.030766, 0.032526, 0.036116 and 0.036807. After 600 the curve is flat: 0.034192–0.034226 from 700 to 1,000 trees.
     - The 200 trees cost 0.0153 USD a week (derived: the cost per week of `search_timing_S2-f1.csv` is 0.0649 at 600 and 0.0496 at 400). The task said "about 0.02".
     - This is stage 3's lesson again: the 1% tolerance on the trees saves almost nothing.
     - **It is chosen after m1's results were seen**, and it is stated so wherever it is used.
     - **The like-for-like comparison with v1 stays +3.64%**: both are read by v1's rule. +4.54% at 600 trees (derived: 0.034208 / 0.032724 − 1) is reported, and is not like-for-like.
  2. **Two diagnostic runs are added to m3**: F0+F1+F2 and F0+F1+F3, on S2-f1's settings.
     - They are reported only, select nothing, and are labelled as added after m1's results.
     - Their question: all four groups together are 1.18% below F0+F1 at the rule's readings (0.033515 at 500 trees against 0.033916 at 400, derived), worse in 3 weeks. That is 7.1 times the seed spread (derived: 0.0118 / 0.00166). m1's runs cannot say which group causes it.
  3. **m2's phase A** (this task): the port, the unit times, the reference settings with three seeds, the gate report, then a stop for the user. Its cost cap is 8 USD. The advisor's earlier estimate for the whole of m2 (5–10 USD) was too low.
  4. **The device: DCNv2 trains and scores on the T4.** Its training is measured on the CPU for speed only (one epoch), as under the user's rule for R12 (2026-12-04). The equivalence part of the device rule is not applied. This closes "CPU or GPU for DCNv2" of `docs/proposal.md` §6.
- **Unchanged**: the selection rule and its margin are m1's, and nothing is selected in phase A. No label of a T week is read. m0's and m1's states are read only. One machine type per comparison, and every record names the machine and the device.
- **Reason**: the user's task of 2026-12-09, with the reasons given above.

## 2026-12-09 v2-s4-m1: the curves read again at equal reading points (the advisor's note, checked against the tables)

- **Decision**: `docs/final_report.md` §6.2 gets a table of every m1 run's pooled MAP@12 at equal reading points and its curve's maximum (Table 62), and §8 says what it shows. Nothing of m1's decisions changes: the rule read each run at its own k*, and that stays the record.
- **What the tables show** (`results/v2_s4_m1/search_sums_*.csv`; the differences are derived):
  - **At a run's own k*, the configuration and the reading point both change.** min_data_in_leaf 2,000 is "+0.59%" because it is read at 500 trees and S2-f1 at 400: at 500 trees the two are 0.034115 and 0.034132 (−0.05%).
  - **The advisor's note said the seven runs above S2-f1 at their own k* coincide with it at equal trees. That holds for min_data_in_leaf 2,000 only.** At equal trees the seven runs lie −0.85% to +1.17% from S2-f1:
    - S2b +0.38% (both at 400);
    - 15 leaves −0.85% (at 600);
    - 63 leaves +1.17% (at 300, where it rises faster);
    - min_data_in_leaf 125 +0.20% (at 400);
    - min_data_in_leaf 2,000 −0.05% (at 500);
    - 80 negatives +0.66% (at 300).

    S5 has no equal-tree counterpart: its rate is 0.025.
  - **The maxima**: S2-f1's maximum is 0.034226 at 900 trees.
    - Every other run on F0+F1, except the whole panel, has its maximum within −0.09% to +0.43% of it: S2b +0.39%, 15 leaves −0.09%, 63 leaves +0.19%, min_data_in_leaf 125 +0.21%, 2,000 +0.43%, 80 negatives +0.06%, S5 +0.11%.
    - The whole panel is −1.72% and the four groups together −1.40%. The runs without F1 lie 2.25–3.88% below: S0's three seeds, S1's three rates, F0+F2 and F0+F3.
    - **The advisor's note said "the maxima of all runs except F0+F1, the whole panel and the four groups together lie within about 0.45%". Corrected: within 0.45% are the runs that hold F0+F1, except the whole panel.**
  - **So the surface around S2-f1 is flat**, and the combined run's +0.20% (+0.11% at the maxima) agrees with it.
- **Reason**: the advisor's reading of the curves (the user's task of 2026-12-09, B), checked number by number against the tables; two statements are corrected as above.

## 2026-12-09 v2-s4-m2 phase 1: phase A's config, the transform and the loss, what is reused, the code plan and the job plan (stops for the review)

- **The config**: `configs/v2/ranking_dcnv2.yaml`, committed before the first job and never extended after a result.
  - **Every part is named**: `unit-gpu`, `unit-cpu`, `lgb600`, `ref-V1` … `ref-V4` and `gate`.
  - **The model, the inputs, the transform, the loss, the schedule and the data order** are written out in its header, and `docs/proposal.md` §5.12 repeats them.
  - **The state** is `states/s4m2-dcn` (new). m0's state (`states/s4m0-ranking`) and m1's (`states/s4m1-lgb`) are read only.
- **The port** (the reference repository `../hm_recsys_v2`, read only, commit `1de8da3`):
  - **The model**: `src/hmrec/neural_ranker/model.py` (`DCNv2Ranker`, `_CrossLayer`, `train_batch`), with its settings from `configs/v2_m2_dcnv2.yaml` (`reference`).
  - **The training**: `src/hmrec/neural_ranker/train.py` (`train_dcnv2`: AdamW, the cosine stepped per epoch, the loop).
  - **The preprocessing**: `src/hmrec/neural_ranker/preprocess.py` (`HeavyPreprocessor`, `fit_heavy_preprocessor`: training-only moments, the clip at 10, a flag per column).
  - **The scoring**: `src/hmrec/neural_ranker/score.py` (eval mode, bounded batches, a checkpoint checked before it is loaded).
  - **The data order**: `src/hmrec/neural_ranker/data_order.py` (`QueryPool.batches`, `shuffled`).
  - **Departures**:
    - the inputs are m0's 69 columns of F0+F1, not the reference's 86 Heavy columns, and the six codes are those of `configs/v2/ranking_columns.yaml`;
    - the reference's device benchmark (`benchmark_device`, the MPS choice) is dropped, because the device is the user's decision 4;
    - its artifact layer (`phase2_artifacts`) is replaced by m1's records and folders.
- **What is reused from stage 3's port** (`hmrec.preranking`, by import; the user's answer 3 of 2026-12-08):
  - **the loss**: `cold_mlp.ranking_loss_from`, `bucket_gathers`, `softmax_from_gathers` (the reference's `ranking_loss`, ported in v2-s3-m0);
  - **the transform and its moments**: `cold_timing.Inputs`, `add_moments`, `finish_moments`, `transform` (the reference's moments, clip and flags);
  - **the arrays allocated once**: the layout of `cold_search.Prepared` (float32 values, uint8 flags, int16 codes, float32 labels);
  - **the local copies with sha256**: `search_job.LocalCopies`, `local_copies`;
  - **the GPU's peak**: `gpu_compute.device`.
- **What is reused from m1** (`hmrec.ranking`):
  - the training rows and the target's panel: `search_inputs.read_index`, `part_values`, `target_parts`, `read_target_part`, `features_of` (with the raw reader and no z-scores);
  - the measure and its checks: `search_measure.week_labels`, `part_labels`, `add_sums`, `add_prerank`, `check_all_queries`, `prerank_check`, `point_sums`, `order_by_score`;
  - the labels through `answers.py`, and the records' table helpers;
  - for `lgb600`: `lgb_search.load_model` and `score_at`.
- **What is new**:
  - the DCNv2 model (the cross layers and the deep branch);
  - the shuffled whole-query batches (the reference's packing over a permutation of all queries, with the loss's gathers made per batch);
  - the cosine schedule;
  - one scoring pass over the target's panel for every epoch's model of the three seeds;
  - the kept models and scores;
  - the walk of the parts;
  - the gate job (the preliminary blend, the Top-12 overlaps, the comparisons).
- **The code plan** (new modules of `hmrec.ranking`; written in phase 2, each with its tests):
  - **neither torch nor lightgbm**:
    - `dcn_settings` (the config into dataclasses);
    - `dcn_plan` (the parts and the walk);
    - `dcn_records` (the tables `dcn_sums_*`, `dcn_timing_*`, `dcn_memory_*`, `dcn_checks_*`, `dcn_parts_*` and the gate's tables);
    - `dcn_gate` (the gate job: z-scores, blends, Top-12, overlaps, comparisons; numpy and polars).
  - **the torch side**:
    - `dcn_model` (the port, and the parameter count);
    - `dcn_inputs` (local copies, moments, the prepared arrays);
    - `dcn_order` (the shuffled batches; it uses the loss's gathers, whose module loads torch);
    - `dcn_train` (the loop and the cosine, keeping each epoch's weights);
    - `dcn_score` (one pass over the panel's parts, every model, the sums, the kept scores, the pre-ranker check);
    - `dcn_job` (the parts unit-gpu, unit-cpu and ref-V*, with the device check: cuda on the T4's parts, the CPU on `unit-cpu`).
  - **the LightGBM side**: `lgb_rescore` (lgb600).
  - **Scripts**:
    - `scripts/v2_rank_dcn.py --run <part>`: a part job, `run_once`, with the side imported inside the job;
    - `scripts/v2_rank_dcn_status.py`: the walk and the gate report, on the laptop, from the downloaded records.
  - **Other files**:
    - `hmrec.paths` (the config and the state's folders);
    - `infra/operate.sh` (the part command);
    - `infra/README.md` (the commands);
    - the code-rule tests (`test_ranking_code_rules.py`, `test_recall_diagnosis_code_rules.py`).
  - **Tests**:
    - **the torch side** (`test_ranking_dcn_*.py`): the model's shapes and parameter count by hand; the loss equal to stage 3's; the transform of training rows only, with a poison row of the target week that changes nothing; the shuffled batches (every row once, queries whole, the same permutation for the same seed); the cosine's five rates; a small training on the CPU whose losses fall; and the walk.
    - **the LightGBM side** (`test_ranker_dcn_rescore.py`): lgb600's sums equal to a fake m1 record at 600.
- **Rule changes, for the review**:
  1. `configs/v2/runtime.yaml`: `max_parallel_jobs` of `n1-standard-8` from 2 to 4, the T4 quota granted on 2026-12-08 (`configs/v2/ranking.yaml` already plans 4). Four such jobs also need 32 N1 vCPUs of the region's quota for custom training, which is not recorded in the repository. If a job cannot start for a quota, m2 stops and gives the owner the command; nothing is worked around.
  2. A new purpose for label reads, `RANK_DCN_LABELS_PURPOSE` of `hmrec.eval.label_access` (the config's `labels_purpose` must equal it, or the job stops). The reads go through `hmrec.ranking.answers` (V weeks only), each recorded first in m2's state.
  3. `AGENTS.md` §5 and §13: the m2 modules and their sides; the test files `test_ranking_dcn_*` (torch side) and `test_ranker_dcn_rescore.py` (LightGBM side); m2's state, cap and device. `lgb_rescore` imports `lgb_search`, and no new module imports `hmrec.ranker.v2_entry`.
- **Readings of the task, for the review**:
  1. **unit-gpu's model is kept and measured** on V1 after every epoch. It is a second training of ref-V1's seed 42 on the same device: its difference from ref-V1's seed 42 is reported as the same-seed repeat, which shows how far a GPU training is from bit-reproducible. It is not a fourth seed and does not enter the spread.
  2. **unit-cpu reads no label and computes no MAP** ("its MAP is not a result"): it times the copy, the inputs, one epoch (the first of the five-epoch schedule) and the scoring of one wide part of V1.
  3. **The plan is recomputed after unit-gpu (D2) on the laptop**, from its measured seconds, and recorded in `results/v2_s4_m2/plan_checks.csv`. The walk names lgb600 and the ref parts runnable once both unit parts are finished, and they are submitted only after that check. If the realistic cost of the ref parts is above what the cap has left, m2 stops and asks.
  4. **The ref parts run one job per target**: the three seeds are trained one after another on one prepared input (as m1's S0 and stage 3's C1), and every epoch's models are scored in one pass over the panel. Up to 4 such jobs run side by side.
  5. **The kept scores are the model's float32 logits** after the last epoch, for every panel row. The blend's z-scores are computed in float64.
  6. **The gate's blend, overlaps and comparisons run in a CPU job** (`gate`), because the kept scores (1.4 GB for S2-f1 at 600, 1.1 GB per DCNv2 seed) stay in the bucket. Only its small tables come to the laptop.
  7. **The Top-12 overlap** of two arms in a query is the number of articles in both Top-12 lists (0–12). It is reported as the mean over the queries per week and pooled, and as a share of 12.
  8. **The cost per week of one model** follows m1's convention: one target's training and scoring for one seed, with the shared steps (the copy, the moments, the transform, the panel's reading) in full. So it compares with S2-f1's 0.0496 at 400 trees and 0.0649 at 600.
  9. **The seed spread** is reported as the largest minus the smallest pooled value after epoch 5, and relative to seed 42's pooled value (m1's convention for 0.166%).
  10. **A job's time limit is twice its worst case** (m1's rule). Phase B's grid is proposed in the gate report from the measured times; nothing of it is committed or run.
- **The job plan** (`results/v2_s4_m2/job_plan.csv`; **planned**, from stage 3's COLD-MLP on the same T4 machine, m1's measured rates and m1's final job):
  - **realistic**: 8 jobs, 1.66 machine hours, 1.37 USD;
  - **worst**: 9 jobs (a ref job run again), 5.69 machine hours, 4.73 USD;
  - **the cap** is 8 USD.

  **Unknown until unit-gpu**: the seconds of a shuffled batch on the T4 (the plan takes 10 ms realistic and 27 ms worst, i.e. 32–88 s an epoch), the scoring and transform rates with 5 CPUs, the GPU's memory, and whether four T4 jobs start side by side.
- **Reason**: the user's task of 2026-12-09, phase 1 (G): the design, the config, the documents and the job plan, then a stop for the review.

## 2026-12-09 v2-s4-m2: the gate's check of the kept scores compares the sums within the measure's tolerance (a fix after its first job)

- **Decision**: the gate (`hmrec.ranking.dcn_gate.equal_to_records`) measures each arm again from its kept scores and compares it with the arm's record. It now compares **the queries exactly and each sum of AP@12 within the config's tolerance of a second measurement**: `measure.prerank_check_tolerance`, 1e-9 relative, the tolerance of the pre-ranker check against m0's record. Before, it compared the sums exactly.
- **What happened**: the gate's first job (`image-v2-s4-m2`) stopped on ref-seed43's V2 at epoch 5: 2361.912196541534 from the kept scores against 2361.9121965415334 in the record, 2.4e-16 relative. It had written no table, only its label-read records of V1 and V2, at 0.0197 USD.
- **Why the sums are not exact**: `hmrec.ranking.baselines.ap_sum` adds the per-query AP values in the order polars' `group_by` returns them, and that order is not fixed. Two measurements of the same scores can therefore differ in the last bits; the pre-ranker check has used a tolerance for this since v2-s4-m1. The scores themselves were read back unchanged (float32 written and read as parquet).
- **What did not change**: lgb600's check against m1's record stays exact, and it passed exactly. The scores, the records and the rule are unchanged; nothing was run again but the gate.
- **The fix**: committed as `c13be0c` with a test (a sum 1e-12 off passes; 1e-6 off and a query count off stop the job), built as `image-v2-s4-m2-2` after ci passed. The gate then passed: every sum within 2e-16 or exactly equal.
- **Reason**: a check that compares two float sums made by an unordered sum is wrong as written; the tolerance is the one the project already uses for the same measure.

## 2026-12-09 v2-s4-m2: the results of phase A (DCNv2 at the reference settings with three seeds, the gate report; a stop for the user)

- **Decision**: none is made: phase A selects nothing and writes no lock. It stops for the user, who decides whether DCNv2 is searched (phase B) and with which grid.
- **What ran** (`docs/final_report.md` §6.3, Tables 63–67; `results/v2_s4_m2/`):
  - the unit times on the T4 and on the CPU;
  - S2-f1 scored again at 600 trees;
  - the reference settings with seeds 42, 43 and 44 on V1–V4, the four ref jobs side by side on the T4 (no quota stopped them);
  - the gate.
  - **The checks**: every check passed, the gate's after its fix (above). lgb600's sums at 600 equal m1's record exactly.
- **DCNv2 at the reference settings**, MAP@12 pooled over V1–V4 after epoch 5:
  - **The values**: 0.033200, 0.032838 and 0.032594 (seeds 42, 43, 44). The seed spread is 0.000606, 1.83% of seed 42's value (derived); LightGBM's was 0.166%.
  - **Against the other arms**:
    - S2-f1 at 600 trees (0.034208): −2.95%, −4.00% and −4.72% (derived), below it in every week;
    - v1's trained ranker on the v2 runtime (0.032724): −0.40% to +1.45%;
    - the pre-ranker's order (0.030259): +7.72% to +9.72%.
  - **The epochs**: the mean of the three seeds is highest after epoch 3 (0.033388) and lowest after epoch 5 (0.032877), while the training loss falls at every epoch.
- **The same-seed repeat**: unit-gpu (V1, seed 42) and ref-V1's seed 42 gave the same mean losses at every epoch, to every digit recorded, and the same MAP@12 sums on V1 at every epoch. Their kept scores' files differ, so the scores are not bit-identical.
- **The cost per week of one model**: 0.1150–0.1154 USD after 5 epochs, against 0.0649 for S2-f1 at 600 trees, so 1.77 times (derived). An epoch takes 33 s on the T4 and 86.1 s on 13 CPU threads.
- **The preliminary blend** (configs/v2/ranking.yaml's form; S2-f1 at 600 with DCNv2 after epoch 5; it selects nothing):
  - pooled 0.034745, 0.034635 and 0.034517, that is +1.57%, +1.25% and +0.90% over S2-f1 at 600 (derived);
  - above it in all four weeks with seeds 42 and 43, and in three with seed 44;
  - the two arms' Top-12 share 7.81–7.89 articles a query, and 0.27–0.30% of queries get the same twelve.
- **The proposed grid for phase B** (a proposal, nothing committed or run; §6.3, Table 66):
  - **full**: the epochs (1, 3, 8), the learning rate, the listwise weight, the capacity, the three ablations and a combined run, three seeds each. It costs 11.71 USD realistic and 19.21 worst.
  - **compact**: epochs 1 and 3, learning rate 0.0005, without the cross layers, and the combined run. It costs 3.78 USD realistic and 6.36 worst.
  - Stage 4 has spent 12.8026 USD of its 30.
- **Cost**: 9 jobs (the gate run twice), 1.427 GPU hours and 0.261 CPU hours, **1.4025 USD computed** of phase A's cap of 8. The plan was 1.37 realistic and 4.73 worst. v2 so far: 210 jobs, 46.2372 USD of 100.
- **Labels**: V labels only, 18 reads, each recorded first; unit-cpu read none. No T week was touched.
- **Reason**: the user's task of 2026-12-09 (D, F and H): phase A ends with the gate report and a stop. Phase B and m3 are not started.

## 2026-12-09 v2-s4-m2: a private name in four record copies of lgb600 (found after a push), and the fix

- **What happened**: lgb600's record named m1's model by the mount's absolute path, which holds the v2 bucket's name. The four copies of that record in `results/v2_s4_m2/state_records/s4m2-dcn/ranking_dcn/S2-f1-600/` went into commit `e94b1ac`, which was pushed to the branch `v2-s4-m2-dcnv2` before `tests/unit/test_infra_rules.py` reported it. The test had failed in the run before the commit; the commit went ahead because its command chain did not stop on the failure. Nothing was merged into `main`.
- **The fix**:
  - `hmrec.ranking.lgb_rescore.model_key` records the model's place within the bucket (`states/s4m1-lgb/ranking_search/S2-f1/V1/model.txt`), with a test.
  - The four copies hold that relative form in place of the absolute path; every other byte is the state's record. The records in the bucket keep the absolute path: the bucket is private.
- **What is left for the user**: commit `e94b1ac` stays in the pushed branch's history until the branch is rewritten. A fast-forward merge would carry it into `main`, so the merge waits for the user's decision on rewriting the branch.
- **Reason**: AGENTS.md §12 (the names of the project are in no tracked file); the rule is the user's.

## 2026-12-09 v2-s4-m2: the branch rewritten, the commit gate, and paths in records (the user's decisions after the private name of `e94b1ac`)

- **The branch was rewritten** (the user's decision). The two commits of phase A's results (`e94b1ac`) and of the fix (`ad38071`) were squashed into one commit with the same files (`8fdb7af`; its tree is the fix's tree), on top of `c13be0c`. Only the feature branch `v2-s4-m2-dcnv2` was force-pushed, never `main`; `main` was then fast-forwarded to the branch, with no tag.
- **The old commit can stay reachable by its hash on GitHub**: a commit that no branch holds any more can still be served by its hash for a while. The user decided not to ask GitHub support to purge it. The name is an identifier, not a credential, and the user checks that the bucket's public access prevention is enforced.
- **Rule 1: the publication-rule tests gate every commit** (AGENTS.md §10, §8).
  - `tests/unit/test_infra_rules.py` and `tests/unit/test_versioning_rules.py` pass before any commit.
  - The pre-commit hook `.githooks/pre-commit` runs them and refuses the commit when one fails. It is installed once per clone with `make install-hooks` (`git config core.hooksPath .githooks`); it was installed in this clone on 2026-12-09.
  - Two tests are new. One searches the index (`git grep --cached`), which a commit records, for the private names of `infra/.env`, next to the existing search of the working tree's tracked files. The other checks the hook: it is executable, it is recorded as 100755 once tracked, it runs both test files, it exits with 1 on a failure, and the Makefile installs it. Inside an image there is no hook (`.dockerignore` is an allow-list), and the test asserts that.
  - A commit or a push never runs in the same command chain after a test unless the chain stops on the test's failure. `pytest … | tail -1 && git commit` is what let `e94b1ac` through: a pipeline has the exit status of its last command.
  - The hook does not read the commit message; a message is checked by hand.
- **Rule 2: a record written by a job stores paths relative to the state, never a mount path** (AGENTS.md §13, Records).
- **The search of v2's record writers for absolute paths**:
  - **The method**: the code of every v2 package, the v2 parts of the weekly pipeline and the `scripts/v2_*.py` were read for a path turned into text in a record. The records the jobs actually wrote were scanned: 2,457 JSON and 655 CSV files downloaded from v2's states and scratch states (`artifacts/v2_cloud/`, not in git).
  - **A mount path in a record: two writers, both already fixed.**
    - lgb600's `model` (`hmrec.ranking.lgb_rescore.model_key`, fixed in this milestone): the four records in `states/s4m2-dcn` keep the mount path, and their tracked copies hold the relative form.
    - The inputs benchmark's `detail` of `local_inputs.csv` (`hmrec.gpu_compute.inputs_bench`, fixed in `499f36a`, v2-s1-m2): the state's table of that run keeps the mount path and the local copy's `/tmp/` folder, and its tracked copy writes `<bucket>`.
    - Both kept records stay as they are: nothing under `states/` or `scratch/` is edited, and the bucket is private.
  - **No other writer** puts the path of a mount, a local copy or the project folder into a record. Every other path checked is a file name, a key below the bucket or `relative_to` a state or the project. This covers every `commit_folder` record, every serialized config (no `Path` field), `job_once`, the label-read records, `bucket_listing`, the state copies, `jobs.csv`, and the inputs and outputs of a run manifest.
  - **Absolute paths of the machine or the image** (not files of a state, and no bucket's name):
    - the platform fields `openmp_library` and `blas_libraries` (`hmrec.platform_fields`, v1's code) in a tick's `step.json`, its run manifest and `steps.csv`;
    - `libomp_path` in the weekly Ranker's model record (`hmrec.weekly.ranker_steps`);
    - the host driver's folders in the `driver` and `driver_files` rows of `gpu_smoke.csv` (`hmrec.gpu_compute.smoke`).
    - They say what a process loaded or where a driver was looked for. Rule 2 does not cover them, and they are unchanged.
  - **Free text that can carry a path**: an exception's message written into a record (a tick's `failure`, the `implicit_gpu` row of the smoke test) holds whatever path the error names.
  - **No code was changed by the search.**
- **Reason**: the user's rules after the private name of `e94b1ac` (the entry before); AGENTS.md §12 (the names of the project are in no tracked file).

## 2026-12-09 v2-s4-m2 phase B starts: the user's decisions of 2026-12-09 (the grid, the blend judged on three seeds, the cap) and phase B's phase 1 (stops for the review)

**The user's decisions of 2026-12-09** (made after phase A's gate report):

1. **Phase B is the compact grid plus the two structure experiments**: the epochs (1 and 3), the learning rate 0.0005, without the cross layers, an item ID embedding, attention over the recent purchases, and one combined run.
   - **Reason**: DCNv2 is worth having only for the structures LightGBM cannot use. On the same tabular inputs it is 2.95–4.72% below S2-f1 at 600 trees, with a seed spread of 1.83% (`docs/final_report.md` §6.3).
   - **Not run**: the learning rate 0.002, the listwise weight, the capacity and 8 epochs. Under a seed spread of 1.83%, and after m1's flat surface, they are unlikely to show a difference that passes; phase A's values fall after epoch 3.
2. **In m3 the blend is judged on three seeds**.
   - **Its statistic** is the mean of the three blends' pooled MAP@12 (S2-f1 at 600 trees with each seed's DCNv2), and its weeks are the weekly means.
   - **The rule**: it replaces the best single arm only if that mean is at least 1% higher and higher in at least 3 of 4 weeks.
   - **Reason**: the three preliminary blends are +1.57%, +1.25% and +0.91% (the last is 0.905% from the sums of `dcn_sums_gate.csv` and `dcn_sums_lgb600.csv`; Table 65 and the entry of phase A's results wrote +0.90%, from the six-digit values; the summary and Table 65 of `docs/final_report.md`, `docs/proposal.md` §5.12 and `docs/status.md` now write +0.91%), so one seed would decide by chance.
   - **The final system serves one DCNv2 model a week (seed 42)**; the three seeds are for the selection.
   - The rule is written next to the blend's form in `docs/proposal.md` §5.10.
3. **Phase B's cost cap is 11 USD.** Stage 4 has spent 12.80 of its 30 (m0 1.3037, m1 10.0964, phase A 1.4025; derived).

**What a candidate is** (the user's task, B): one configuration trained with seeds 42, 43 and 44 for each of V1–V4. It uses phase A's inputs, transform, loss, data order and checks, except what the candidate changes.
- **Its value** is the mean of the three seeds' pooled MAP@12 after its last epoch; **its weeks** are the weekly means.
- **Reported next to it**: every seed's value, every epoch's reading and the two slices.
- **Kept**: each seed's model after its last epoch and its scores of every panel row after the last epoch, for section E's blends and for m3.
- **The first incumbent** is phase A's reference (5 epochs; mean 0.032877; seeds 0.033200, 0.032838, 0.032594; weekly means 0.030705, 0.030952, 0.034356, 0.035914, derived from Table 64), read from its records and not run again.

**The rules of the stages** (the user's task, C; `configs/v2/ranking_dcnv2_search.yaml`), in this order:
- **B1, the epochs 1 and 3**, each with its own cosine over its run. **Its rule is for this stage only**: fewer epochs are cheaper and simpler.
  - A candidate is adopted if its mean is not below the incumbent's.
  - Of the adopted ones the higher mean wins. If the two are within 1% of each other, the one with fewer epochs wins.
  - Later stages train at the adopted number of epochs (5 if none is adopted).
- **B2 (learning rate 0.0005), A1 (without the cross layers: the deep branch alone on the same inputs) and A2 (an item ID embedding)** follow `configs/selection_rule.yaml` unchanged, on the means: at least 1% above the incumbent and higher in at least 3 of 4 weeks.
  - All three are compared with the incumbent B1 leaves, and they share one job per target.
  - If several pass, v1's rule for several candidates decides, as m1 applies it: those within 1% of the best passing mean are about equal, and the first in the order B2, A1, A2 wins.
  - The incumbent changes only when a candidate passes.
- **A3 (attention over the recent purchases, on top of A2)** runs after the decision of B2/A1/A2.
  - It is compared with the incumbent that decision leaves, by the rule.
  - It is also compared with A2, reported only. A2 against the incumbent says what the ID adds, and A3 against A2 what the attention adds on top of it.
- **C, the combined run**, follows m1's rule D4 on the means:
  - For each parameter (the epochs, the learning rate, the cross layers, the item ID, the attention), it takes the value with the highest mean among those that were above the incumbent they were compared with in at least 3 weeks (weekly means) and were not adopted.
  - All of them run together, three seeds, compared with the final incumbent by the rule. The attention's value carries the ID with it.
  - C is not run if no parameter has such a value.
- **The selected configuration** is the incumbent after the last decision. It is reported, not locked; the lock is m3's.

**What is reported and not selected** (the user's task, E):
- **The blends**: for every candidate (and the first incumbent), the preliminary blend with S2-f1 at 600 trees in the registered form. It is given per seed and as the mean of three, with the weekly means, the two slices and the overlap of the two arms' Top-12.
- **The selection**: the DCNv2 arm is selected by its own MAP@12. If the candidate with the highest blend is not the selected one, the report says so plainly and gives both; m3 shows both and the user decides.
- **For every candidate**: the cost per week of one model, the parameters and the seconds of an epoch.

**The two new input paths** (the user's task, D; designed in this phase, with the formulas in the config):
- **Time**: a row of week w uses only what exists before w's own anchor.
  - **The ID**: the vocabulary of a target is built from the target's training rows only (the four weeks before it, the 40-negative reading); the target week's rows are never read for it.
  - **The history**: a row's history is its query customer's purchases before its own week's anchor. A training row of F1 uses F1's anchor, not the target's. It is read by R6's function, `hmrec.data.histories.recent_purchase_histories`, which the history features also call.
- **Unknown articles**: articles with at least 20 training rows get their own row (rows 2…K+1, in `article_idx` order). Every other article maps to one shared row (row 1), and row 0 is the padding of an empty history slot (zero, never trained).
  - **The threshold of 20**: a row has 16 parameters, so an article needs more training rows than its row has parameters to be fitted rather than memorised; 20 is the next round number above 16.
  - **How the shared row is trained**: by every training row of an article below the threshold (and, in A3, every purchase outside the vocabulary). It learns the effect of a rarely seen article, and that is what an article unknown to the target's model gets.
  - **New articles**: an article that first appears in a panel in the target week is always unknown. A new article that the training weeks' panels already held 20 times, proposed before its first sale, has its own row, trained on its rows (negatives until it sells). The new-article slice of A2 and A3 is reported next to the incumbent's, not only the pooled value.
- **Sizes**: the ID's width is 16. The code embeddings use 8 for vocabularies of up to a few hundred values; the ID's vocabulary is two to three orders of magnitude larger, so it gets twice the width. The table stays at most 16 × 105,544 = 1,688,704 parameters (every article of the catalogue).
  - **The parameters** (with W the input width: 458 W + 34,049 dense for phase A's model, 256 W + 34,049 for the deep branch alone, plus 2,320 in the code embeddings; checked against the model's layers):
    - reference, B1, B2: 116,061;
    - A1: 80,913;
    - A2 (W = 190): 123,389 + 16 (K + 2), at most 1,812,093;
    - A3 (W = 207): 131,687 + 16 (K + 2), at most 1,820,391.
  - K, the vocabulary's size, is measured for each target and recorded.
  - **The history length** is 20, the plan's value; it is not searched (`docs/proposal.md` §8).
- **The attention** is one head of scaled dot-product attention over the 20 purchases, with the candidate's embedding as the query:
  - q = W_q e_c, k_j = W_k E[h_j], v_j = E[h_j], a_j = softmax over the filled slots of q · k_j / √16;
  - u = Σ a_j v_j, with u = 0 and a flag f = 1 for a customer without a purchase before the anchor;
  - x_0 gets [e_c, u, f] after phase A's 174 inputs (width 207).
  - **The padding** is masked (a padded slot gets weight 0).
  - **Why this form**: it is the cheapest standard form. The two 16 × 16 projections (512 parameters) let relevance differ from the raw similarity of two IDs. The values stay in the table's space, so the cross layers can multiply e_c with u.
  - **No position is encoded**; F0 holds the recency features.
- **Tests (phase 2)**:
  - a poison-row test of the vocabulary: an article of the target week's rows does not enter it, and neither does an article below the threshold;
  - a poison-row test of the histories: a purchase on or after a week's anchor, and a purchase between a training week's anchor and the target's, leave that week's rows unchanged;
  - the attention's mask: a padded slot's content changes nothing, and a customer without history gets u = 0 and f = 1 with no NaN;
  - each model's parameter count against the formulas above, with phase A's model unchanged (116,061, the same outputs) when no option is set.
- **A3's cost is not known**: its first job (`a3-unit`) is one full training of A3 for V1 with seed 42, and the plan is recomputed from its times before the rest of A3 runs.

**The job plan** (`results/v2_s4_m2/job_plan_b.csv`; from phase A's measured rates: about 400 s fixed a target job and 45 s a seed and epoch on the T4):
- **Realistic**: 22 jobs, 6.0159 USD (7.04 T4 hours and 0.14 CPU hours, derived). The epochs after B1 are taken as 5, so no result is presumed; 3 epochs make it 4.52 USD and 1 epoch 3.02.
- **Worst**: 17.1512 USD, above the cap of 11. It assumes the copy at unit-gpu's 29.5 MB/s, epochs 1.25 times slower, then 1.25 times the whole. A3 is taken at 4 times an epoch, C at A3's worst, and one A3 job run again.
- **Unknown until a3-unit**: A3's epoch, scoring and history times, its GPU memory, and K.
- **The stops**: the plan is recomputed on the laptop after every stage's decision and after a3-unit (`results/v2_s4_m2/plan_checks_b.csv`). Phase 2 stops if the realistic cost of what is left is above what the cap has left, if a check fails, or if a job would pass the memory line.
- **Up to 4 T4 jobs run side by side**; fewer if a quota stops them, and the report says so.

**The code plan of phase 2** (`hmrec.ranking`; nothing is written in phase 1):
- **Neither torch nor lightgbm**:
  - `dcn_search_settings`: the config and its checks, including phase A's sha256 and the rule against `configs/selection_rule.yaml`;
  - `dcn_search_rule`: B1's rule, the rule on the means, v1's rule for several candidates, D4;
  - `dcn_search_plan`: the walk, and the configuration each candidate resolves to from the records;
  - `dcn_search_records`: the tables `dcn_search_*` and the folders `ranking_dcn_search/{run}/{target}/` of m2's state;
  - `dcn_ids`: the vocabulary, the mapping and its file;
  - `dcn_history`: the histories of a week's queries mapped to the table's rows;
  - `dcn_search_blends`: section E from the kept scores, reusing the gate's functions;
  - `dcn_search_report`: the report on the laptop.
- **Torch side**:
  - `dcn_model` gains the deep-only output, the ID table and the attention; phase A's model is unchanged when none is set;
  - `dcn_train` and `dcn_score` pass the new inputs;
  - `dcn_search_job` runs a part's candidates one after another on one prepared input.
- **Scripts**: `scripts/v2_rank_dcn_search.py --run <part>` and `scripts/v2_rank_dcn_search_status.py`.
- **Rule changes**: a new label-read purpose (`RANK_DCN_SEARCH_LABELS_PURPOSE`), the part pattern of `infra/operate.sh`, and the module lists of `tests/unit/test_ranking_code_rules.py`.

**Points for the review** (readings of the task that the design takes):
1. **A3 is A2's configuration plus the attention**, trained from scratch with its own seeds (the table is A2's in form, not A2's trained weights). If the decision of B2/A1/A2 leaves B2 or A1 as the incumbent, A3 differs from that incumbent in more than the attention. A3 against A2 stays the clean measure of the attention.
2. **A1 drops the x_0 term of the output too**: s = w · deep(x_0) + b. Phase A's output reads [x_3, deep(x_0)], and with no cross layer x_3 would be x_0 itself.
3. **a3-unit counts as A3's V1 seed 42**, so a3-V1 trains seeds 43 and 44 only. Phase A ran its unit model again as a same-seed repeat; phase B does not.
4. **The history reads the processed transactions** (purchases before each week's anchor) in a DCNv2 job. That is not a label read; the query lists are the candidates' state's.
5. **Phase B's own label-read purpose** is new (phase A's text names phase A).

**Phase 1 stops here for the review.** Nothing is committed, and no job runs before the user's approval.

## 2026-12-09 v2-s4-m2 phase B: phase 1 approved, with the ID dropout (set before any result)

The user approved phase 1 of phase B with one change to A2 and A3.

- **The five readings stand**:
  - A3 is A2's configuration plus the attention, and A3 against A2 is the clean measure of the attention.
  - A1 is the deep branch alone.
  - `a3-unit` is A3's V1 seed 42.
  - The histories are purchases before each week's anchor, not a label read.
  - Phase B has its own label-read purpose.
- **The change: ID dropout** (`configs/v2/ranking_dcnv2_search.yaml`, `item_id.dropout`).
  - In training, each row's candidate ID is replaced by the unknown row with probability 0.1, drawn anew every epoch.
  - It is never applied when scoring, and the IDs of a history are never dropped.
  - **Reason** (the user's): as designed, the unknown row is trained only by articles with fewer than 20 training rows, so it learns "a rarely recalled article". At the target, every article that first appears in the target week gets that row, new and popular ones included: a combination the model never saw in training. With the dropout, the unknown row is trained mostly by ordinary articles and means "no ID information". It also limits how far the model leans on an embedding fitted on the same weeks' labels.
  - **The rate 0.1 has no source in this project**: it is a conventional value, it is not searched, and `docs/proposal.md` §8 says so.
- **The generator** (a reading of "drawn by the seed's generator"): the dropout's draws come from a NumPy generator of the seed's own, `default_rng([seed, 1])`, apart from the data order's. So a candidate with the ID gets the same batches as every other candidate with the same seed.
- **Reported for every target, next to A2's and A3's results** (the user's point 3):
  - the vocabulary's size;
  - the share of training rows whose article is rare (the unknown row without the dropout);
  - at the target, the share of the panel's rows, and of the panel's positives, whose article is unknown;
  - the new-article slice, as already asked.
- **Unchanged**: the plan is recomputed after every stage's decision and after `a3-unit`. Phase 2 stops only if the realistic cost of what is left is above what the cap has left, or a check fails. At the end: plan against actual in time and cost, a merge to `main` with no tag when ci is green, and a stop; m3 is not started.
- **The job plan stands** (`results/v2_s4_m2/job_plan_b.csv`): drawing one mask of 13.4 M rows an epoch is within its allowance for A2.

## 2026-12-09 v2-s4-m2: the results of phase B (the search of DCNv2; m2 closed)

- **Decision**: the selected DCNv2 configuration is **phase A's reference trained for 1 epoch** (`B1-e1`). It is reported, not locked; the lock is m3's.
- **What ran** (`docs/final_report.md` §6.4, Tables 68–73; `results/v2_s4_m2/`): 18 jobs on 2026-12-09.
  - B1, B2/A1/A2, A3 (with its unit time first) and C, each with seeds 42, 43, 44 on V1–V4, up to four T4 jobs side by side; then the blends on the CPU.
  - Every check passed (372 check rows), and no quota stopped a job.
  - The plan was recomputed after every stage's decision and after `a3-unit` (`results/v2_s4_m2/plan_checks_b.csv`); it never came near the cap.
- **The decisions** (the means of three seeds, pooled MAP@12 over V1–V4):
  - **B1**: 1 epoch 0.033310 (+1.32% over the reference's 0.032877, higher in 3 weeks) and 3 epochs 0.033425 (+1.67%, 4 weeks). Both are not below the incumbent and lie within 1% of each other, so B1's rule took the fewer epochs: every later stage trained 1 epoch.
  - **B2** (rate 0.0005): +0.18% (4 weeks). **A1** (the deep branch alone): −1.12% (0 weeks). **A2** (the item ID): −0.48% (0 weeks). None passed.
  - **A3** (A2 plus the attention): −0.34% against the incumbent (1 week); +0.14% against A2 (3 weeks, reported only).
  - **Rule D4** took the epochs (3, from B1-e3) and the rate (0.0005, from B2): each was above its incumbent in four weeks and not adopted. **C** (3 epochs at 0.0005) scored 0.033634, +0.97% (3 weeks), so it did not pass: it missed the 1% by 0.03 points.
- **The selected configuration**: 0.033310, 2.62% below S2-f1 at 600 trees (0.034208) in every week, with a seed spread of 1.02%. Its cost per week of one model is 0.0630 USD, about S2-f1's 0.0649.
- **A 1-epoch training is phase A's epoch-1 model trained again**: the same seed, batches and rate. Its sums equal phase A's in 35 of 36 cases, and the 36th differs by 7.1e-6 relative: a GPU training is not bit-reproducible.
- **The item ID** (`dcn_search_ids_*.csv`):
  - **The vocabulary**: 11,135–11,386 articles per target. Rare articles' rows are 0.40–0.43% of the training rows, so the dropout of 0.1 is what trains the unknown row.
  - **At the target**: 3.40–5.03% of the panel's rows and 4.55–8.53% of its positives have an unknown article.
  - **The slices**: against the selected configuration, the ID raised the new-article slice by 0.43% (A3 by 1.72%) and the no-history slice by 0.96% (A3 1.31%).
  - **The histories**: 6.25–7.05% of a week's queries have no purchase before its anchor.
- **The blends** (reported only):
  - **All but one**: every candidate's blend with S2-f1 at 600 trees is 1.06–1.52% above S2-f1 in all four weeks, except A1's (+0.12%, 3 weeks).
  - **The highest mean blend is C's** (0.034729, +1.52%), **not the selected configuration's** (0.034571, +1.06%). m3 shows both, and the user decides.
  - **Why**: the 1-epoch model's Top-12 shares more with S2-f1's (8.33 articles a query against the reference's 7.84). So its blend is 0.18% below the 5-epoch reference's, although it is 1.32% better alone.
- **Cost**: 18 jobs, 3.464 GPU hours and 0.160 CPU hours, **3.0331 USD computed** of the cap of 11. The plan was 6.0159 realistic and 17.1512 worst: it priced every stage after B1 at 5 epochs, and B1 adopted 1. m2 in all: 27 jobs, 4.4356 USD; stage 4: 15.8357 of 30; v2: 228 jobs, 49.2703 USD of 100.
- **Labels**: V labels only, 21 reads, each recorded first with phase B's purpose. No T week was touched.
- **The records**: phase B's 168 JSON records hold no absolute path (the user's rule of 2026-12-09).
- **Reason**: the user's task of 2026-12-09 for phase B (C, E and I); m3 is not started.

## 2026-12-09 v2-s4-m3 starts: the user's decisions of 2026-12-09 (C as the DCNv2 arm, the two added runs, the cap, the final test) and m3's phase 1 (stops for the review)

**The user's decisions of 2026-12-09** (made after phase B's results):

1. **The DCNv2 arm of the blend is C** (3 epochs at the learning rate 0.0005), **not the rule's selection** (1 epoch). **It is chosen after the results.**
   - **Why C**: it has the highest mean of the candidates (0.033634, +0.97% over 1 epoch, 0.03 points short of the bar) and the smaller spread. It also has the highest blend with S2-f1 at 600 trees: +1.52%, above 1% in all four weeks and with all three seeds, where 1 epoch's blend is +1.06%.
   - **The case was registered**: section E of phase B's task registered this outcome (the candidate with the highest blend is not the selected one, and the user decides).
   - **The lesson, recorded with the decision**: B1's rule, "the fewer epochs within 1%", took the cheaper configuration to save about 0.02 USD a week (0.0817 against 0.0630 USD a model, `docs/final_report.md` Table 72). This is the third time a rule that prefers the cheaper option on a tie chose the worse one for almost no saving:
     - the pre-ranker's depth (v2-s3-m1);
     - the trees of S2-f1 (v2-s4-m1: v1's rule read 400, and 600 are 0.86% higher in all four weeks for 0.0153 USD a week);
     - the epochs (v2-s4-m2).

     The advisor wrote these rules.
2. **Two runs are added after phase B's results**: the item ID, and the item ID with the attention, each on C's training (3 epochs, learning rate 0.0005), three seeds, V1–V4. They are labelled as added.
   - **Reason**: phase B tested both structures at 1 epoch only, because B1 fixed the epochs before they ran (the advisor's ordering). An embedding table and an attention learned from scratch may need more than one pass, so phase B can only say "no effect at 1 epoch".
   - **The user's principle stands**: DCNv2 is worth having only for the structures LightGBM cannot use, so they get one fair test.
3. **m3's cost cap is 6 USD.**
4. **For stage 5**: the final test on T1–T4 reports the blend and the LightGBM arm alone, next to v1.
   - **Reason**: the blend was chosen among eight candidates' blends on V1–V4, so its gain there is optimistic. The T weeks show whether it holds.
   - It is written into the stage table of `docs/proposal.md`.

**m3's design** (`configs/v2/ranking_final.yaml`, committed before m3's first job and never extended after a result; `docs/proposal.md` §5.13):
- **The LightGBM runs** (m1's code and S2-f1's settings, `configs/v2/ranking_search.yaml` checked by its sha256):
  - **the two diagnostic runs**: F0+F1+F2 and F0+F1+F3, seed 42, 1,000 trees read every 100. They are reported only, against S2-f1 at equal reading points and at the maxima, per week (Table 62's form). They ask which group makes the four groups together 1.18% worse than F0+F1;
  - **the seed spread**: S2-f1 with seeds 43 and 44 to 600 trees, read every 100. The spread at 600 trees is reported with seed 42's record (0.034208).
- **The DCNv2 runs** (phase B's code and C's settings, `configs/v2/ranking_dcnv2_search.yaml` checked by its sha256):
  - **C-id** (C plus phase B's item ID: width 16, at least 20 training rows, the dropout 0.1) and **C-attention** (C-id plus phase B's attention over the last 20 purchases), three seeds each;
  - **the rule**: each is compared with C by `configs/selection_rule.yaml` on the means. C-attention against C-id is reported only;
  - **reported next to phase B's A2 and A3**: their blends with S2-f1 at 600 trees, their ID tables and their new-article slice;
  - **the unit time first**: C-attention's first job is one target with one seed at 3 epochs, and the plan is recomputed after it.
- **The stop**: if C-id or C-attention beats C, m3 stops before the lock and the user decides the DCNv2 arm. Otherwise the lock is written with C.
- **The arms side by side** (section C of the task): one table on V1–V4 with every arm's values, slices, cost per week and Top-12 shared with S2-f1 at 600 trees, and one table of where v2's gain over v1 comes from.
  - Every MAP@12 comes from a record.
  - The part `arms` computes the Top-12 overlaps from the kept scores and the added runs' blends.
- **The decision**: the registered rule. The blend replaces the best single arm only if the mean of the three blends (S2-f1 at 600 trees, seed 42, with each seed's C) is at least 1% above S2-f1 at 600 trees and higher in at least 3 of 4 weeks.
- **The lock** (`configs/v2/rank.lock.yaml`): written once on the laptop from committed tables (`scripts/v2_rank_lock.py write`), never edited or replaced. Its proposed layout is in `docs/proposal.md` §5.13:
  - what serves;
  - the two arms in full, with their models' keys below the bucket and sha256;
  - the blend's form and the training windows;
  - the measured values with the seeds' values, and the cost per week;
  - the single-arm alternative stage 5 also reports;
  - what was chosen after results: the 600 trees, C, and the blend among eight candidates' blends;
  - that a model trained on a GPU is not bit-reproducible.
- **The lock's check** (three parts after the lock is committed and built into a new image):
  - **`lock-lgb`** (the CPU): S2-f1 at 600 trees scored again from m1's models. Every sum must equal the records exactly.
  - **`lock-dcn`** (the T4): C seed 42 scored again from phase B's kept models. The queries must match exactly and each sum must be within **1e-5 relative** of the record; the largest difference of a score from the kept score is reported.
  - **`lock-blend`** (the CPU): the blend and the Top-12 from the two re-scored arms, measured within the same 1e-5. The locked ranker's Top-12 of V1–V4 is written once into m3's state.
- **Why 1e-5 for the DCNv2 arm** (proposed):
  - **What can differ**: a fixed model scored on another T4 machine can run other cuBLAS kernels. These move a float32 logit by a few units in the last place, and two near-equal scores of a query can then swap.
  - **The evidence**: phase B repeated a whole training of one seed on two T4 machines, which leaves far more room to differ than one scoring. It measured 7.1e-6 relative in the worst of 36 sums.
  - **What 1e-5 catches**: a wrong model, input or transform moves the sums by about a seed's spread (1%).
- **The state**: `states/s4m3-final` (new). m0's, m1's and m2's states are read, never written.
- **The labels**: V weeks only, each read recorded first with a new purpose of m3's own.

**The code plan of phase 2** (`hmrec.ranking`; nothing is written in phase 1):
- **Neither torch nor lightgbm**:
  - `final_settings`: the config, with the three sources' sha256 and the rule checked against `configs/selection_rule.yaml`;
  - `final_plan`: the walk and the decision of the added runs;
  - `final_records`: m3's tables, and a book over m0's, m1's, m2's and m3's records;
  - `final_context`: m3's paths, with views of m1's search context and of phase B's context on m3's state root;
  - `final_arms`: the added runs' blends (phase B's blend code, reading lgb600's kept scores in m2's state) and every Top-12 overlap;
  - `final_lock`: the lock's writer, reader and checks;
  - `final_lock_blend`: the part `lock-blend`;
  - `final_report`: the tables of section C on the laptop.
- **The LightGBM side**: `final_lgb` runs the four LightGBM parts through m1's `lgb_search.run_part` with a context on m3's state, and `lock-lgb` through `lgb_rescore`'s scoring. It imports neither `hmrec.ranker.v2_entry` nor torch, and its test file starts with `test_ranker_`.
- **The torch side**: `final_dcn` runs the DCNv2 parts through phase B's job functions and `lock-dcn` from the kept models. Its test files start with `test_ranking_final_`.
- **Small changes to phase B's code, its outputs unchanged**:
  - `dcn_search_job.run_target` takes the candidates' configurations explicitly;
  - `dcn_search_blends.blend_target` takes the folder of lgb600's kept scores.
- **Scripts**: `scripts/v2_rank_final.py --run <part>`, `scripts/v2_rank_final_status.py` and `scripts/v2_rank_lock.py write|check` (the laptop).
- **Rule changes**:
  - the label purpose `RANK_FINAL_LABELS_PURPOSE`;
  - the lock written once, as the pre-ranker's;
  - the part pattern of `infra/operate.sh`;
  - the module lists of `tests/unit/test_ranking_code_rules.py`;
  - AGENTS.md §5 and §13.

**The job plan** (`results/v2_s4_m3/job_plan.csv`; from m1's and m2's measured rates):
- **Realistic**: 17 jobs, 3.5541 USD (2.13 T4 hours and 2.25 CPU hours, derived).
- **Worst**: 6.7214 USD, above the cap of 6. It takes m1's runs at 1.5 times their slowest, C-attention at twice its measured 1-epoch rates, and one catt job run again.
- **Unknown until `catt-unit`**: C-attention's epoch at 3 epochs and its scoring.
- **The checks of the plan**: the plan is recomputed after `catt-unit` and after every decision (`results/v2_s4_m3/plan_checks.csv`). Phase 2 stops if the realistic cost of what is left is above what the cap has left, if a check fails, or if a job would pass the memory line.
- **Side by side**: up to 3 CPU jobs and 4 T4 jobs.

**Points for the review**:
1. **The DCNv2 arm's tolerance in the lock's check** (1e-5 relative, above).
2. **Seeds 43 and 44 are trained only to 600 trees**: the spread is read at 600, as asked, and the seeds' own k* is not known.
3. **The DCNv2 and LightGBM runs write m2's and m1's table names into m3's state** (`dcn_search_*`, `search_*`): the same records, in another state.
4. **The lock states the training rule** ("the four weeks before the target"), with the V weeks' windows written out. Stage 5's T windows follow from the rule.
5. **The worst case is above the cap**, by 0.72 USD.

**Phase 1 stops here for the review.** Nothing is committed, and no job runs before the user's approval.

## 2026-12-09 v2-s4-m3: phase 1 approved, with the cap raised to 7 USD

The user approved m3's phase 1 as written.

- **The five points stand**:
  - the 1e-5 relative tolerance for the DCNv2 arm in the lock's check;
  - seeds 43 and 44 trained to 600 trees only;
  - the added runs writing m1's and phase B's table names into m3's state;
  - the lock stating the training rule, with stage 5's T windows following from it.
- **m3's cap is raised from 6 to 7 USD** (the user's approval), so that the worst case of the job plan (6.72 USD) does not stop phase 2. It is written into `configs/v2/ranking_final.yaml` (`cap_usd`) before m3's first job.
- **The rule changes are approved**: the new label purpose, the lock written once, the part pattern of `infra/operate.sh`, and the module lists.
- **Unchanged**:
  - If C-id or C-attention beats C by the rule, m3 stops before the lock and reports. Otherwise the lock is written with C and checked.
  - At the end: the plan against actual in time and cost, stage 4's closing section, and a merge to `main` with no tag when ci is green. Stage 5 is not started.

## 2026-12-09 v2-s4-m3: the results (the arms side by side, the lock of the ranker; stage 4 closed)

- **Decision**: by the registered rule, **the blend of S2-f1 at 600 trees and C serves**. The lock `configs/v2/rank.lock.yaml` was written once from committed tables at `212ec27` and is never edited or replaced.
- **What ran** (`docs/final_report.md` §6.5, Tables 74–82; `results/v2_s4_m3/`): 17 jobs on 2026-12-09, every one to its end, with up to three CPU jobs and four T4 jobs side by side.
  - Every check passed: 148 check rows of the runs and the arms, and 36 of the lock's check.
  - The plan was recomputed after `catt-unit` and after the decision on the added runs (`plan_checks.csv`); it never came near the cap.
- **The added DCNv2 runs** (the user's decision 2, labelled as added; the means of three seeds, pooled MAP@12 over V1–V4):
  - `C-id`: 0.033295, −1.01% against C (0.033634), lower in every week.
  - `C-attention`: 0.033321, −0.93%, higher in one week. Against `C-id`, +0.08% (3 weeks, reported only).
  - **Neither beats C**, so m3 did not stop and the lock was written with C (section G of the task). Their vocabularies and histories equal phase B's A2 and A3 in every column.
  - Their blends with S2-f1 at 600 trees are +1.34% and +1.35%, below C's +1.52%.
- **The decision by the rule**: the mean of the three blends is 0.034729, +1.52% over S2-f1 at 600 trees (0.034208), higher in all four weeks. The served model is seed 42's blend, 0.034793.
- **Against v1's trained ranker on the v2 runtime** (0.032724): +0.97% from v2's candidates and panels with v1's hyperparameters on F0, +2.65% from F1, +0.86% from the reading at 600 trees, +1.52% from the blend. In all, +6.13%; like-for-like (both read by v1's rule) +3.64%.
- **The diagnostic runs** (reported only): F0+F1+F2 is 1.70% below S2-f1 at 600 trees (−1.23% at the maxima), lower in every week from 200 trees on; F0+F1+F3 is −0.06% (+0.16% at the maxima). So F2, the pre-ranker's score and rank, is the group that lowers the four groups together.
- **The seed spread of S2-f1 at 600 trees** is 0.481% (0.034208, 0.034068, 0.034043), 2.9 times the reference's 0.166%.
- **The lock's check**, from the lock alone:
  - `lock-lgb`: S2-f1's four models scored again; the sums equal m1's record exactly.
  - `lock-dcn`: C seed 42's four models scored again on the T4; the sums differ from the record by 0 and the scores from phase B's kept scores by 0. The tolerance of 1e-5 was not needed.
  - `lock-blend`: the blend of the re-scored arms equals its record (difference 0). The served Top-12 of V1–V4 is written once in `states/s4m3-final/ranking_final/lock-blend/`.
- **Cost**: 17 jobs, 2.017 GPU hours and 2.243 CPU hours, **3.4479 USD computed** of the cap of 7. The plan was 3.5541 realistic and 6.7214 worst; every part came at 0.81–0.97 of its realistic price except the seed runs (1.38), whose training and scoring ran 1.18–1.32 times as long as S2-f1's in m1.
  - **Stage 4**: 84 jobs, 19.2836 USD of its cap of 30.
  - **v2**: 245 jobs, 52.7182 USD of its budget of 100.
- **Labels**: V labels only, 41 reads, each recorded first with m3's purpose. No T week was touched.
- **The records**: m3's 110 JSON records hold no absolute path (the user's rule of 2026-12-09).
- **Stage 4 is closed** (`docs/final_report.md` §6.6). Stage 5 is not started.
- **Reason**: the user's task of 2026-12-09 for m3 (sections B, C, D, G and H) and the approval of its phase 1.

## 2026-12-09 v2-s5-m0 starts: the user's decisions of 2026-12-09 for stage 5 (four milestones, predictions written first, how the result is described, the Kaggle choice, the caps) and m0's phase 1 (stops for the review)

- **Decision 1, stage 5 has four milestones** (the proposal's stage table is replaced):
  - **m0**: the path, the rehearsal and the frozen predictions of T1–T4, **with no T metric**;
  - **m1**: the one evaluation of T1–T4, run once at m0's commit, and v1's four ticks;
  - **m2**: the full-customer run and one Kaggle late submission;
  - **m3**: the final report.
  - **Reason**: the T weeks are opened once. m0's code path is new, and new code has stopped on bugs in every milestone of stage 4. With no metric in m0, a bug there can be fixed freely, because nothing has been seen.
- **Decision 2, predictions are written down before the evaluation**, so that nothing can be argued after the fact.
  - **The advisor's predictions**, for pooled MAP@12 on T1–T4: the LightGBM arm alone is 2% to 4% above v1. The blend is 0.5% to 1.5% above the LightGBM arm alone, less than its +1.52% on V1–V4, where it was chosen among eight candidates' blends.
  - The user wrote no prediction.
  - Both are in `configs/v2/final_eval.yaml` (`predictions`), and the evaluation writes for each the measured difference and whether it is inside, below or above the range.
- **Decision 3, how the result is described, fixed now**:
  - **"The blend holds"** if it is at least 1% above the LightGBM arm alone and higher in at least 3 of 4 weeks.
  - **"v2 is above v1"** by the same rule against v1. "v2" is the locked ranker, the order the lock serves (the blend); this reading is the advisor's and is listed for the review.
  - Whatever the result, nothing is reselected, retuned or relocked after it. Both descriptions are in `configs/v2/final_eval.yaml` (`descriptions`) and are applied by the evaluation, not by judgement.
- **Decision 4, the Kaggle submission, one only**: the blend if its pooled MAP@12 on T1–T4 is not below the LightGBM arm alone's; otherwise the LightGBM arm alone (`configs/v2/final_eval.yaml`, `kaggle`).
- **Decision 5, the caps**: stage 5's cap is 20 USD, m0's 8 USD. m0's realistic plan is 2.6175 USD and its worst case 5.5221 (`results/v2_s5_m0/job_plan.csv`), both under 8.
- **What is said about the T weeks** (the user's section B, repeated wherever the results stand):
  - T1–T4 is used data: v1 read its labels on several occasions, and some design choices of v2 come from v1's diagnostics of those weeks.
  - v2 itself has read no label of a T week before stage 5.
  - The Kaggle submission is the only number on data nobody has looked at.
- **The rules of m0 for data of a T week** (the user's section C):
  - **Allowed**: the query list of a T week (who buys, the label sets dropped), as for every earlier week; and the purchases of T1, T2 and T3 as history and as training labels of later weeks, by the unchanged time rule. This is the user's consent to the reads of T1–T3's label sets for the samples of m0 (AGENTS.md §13: a read of a T label needs the user's consent and a record).
  - **Not allowed in m0**: the label sets of T4, and any metric, recall, hit count or comparison of a T week's predictions with that week's purchases, in a job, a log, a check or a table. The checks that stage 4's m0 ran with labels (a panel's recall, a baseline) are not run for T weeks.
- **m0's phase 1** (the user's section F), for the review. Nothing ran:
  - **The configs**: `configs/v2/final_test.yaml` (m0: the states, the locks, the windows, the chains, the path, the rehearsal, every part) and `configs/v2/final_eval.yaml` (the evaluation: what is measured, the V1–V4 values, the predictions, the descriptions, the Kaggle rule, the rehearsal's tolerances, the gate).
  - **The label entries** (proposed):
    - `hmrec.eval.t_train_labels` gives the label sets of T1, T2 and T3 for the samples only. It refuses every other week, T4 included, before anything is read, and records each read first. Only `hmrec.final_test.samples` imports it.
    - `hmrec.eval.t_final_labels` gives a T week's labels to the evaluation only, with a permit that only `hmrec.final_test.gate` issues.
    - **Blind records**: no record or log of m0 holds a count of a T week's labelled rows, or a training loss over a set that holds a T week.
  - **The rehearsal on V4** (proposed): the candidates step in full on V4, compared with part C's (R1, R2, R3, R6, R7 and the query list exactly; R5 by tolerance). Then the rest of the path from V4's frozen candidates, every output compared with its record.
    - **Not comparable bit for bit**:
      - R5's refit (implicit's ALS on several threads is not bit-reproducible on Linux);
      - the four float-sum columns (within 1e-6, as stage 4 allowed);
      - the DCNv2 arm trained again on the T4, and the blend that follows it (within the lock's 1e-5).
    - **Not rehearsed**: the chain update itself; the rehearsal starts from the kept models, as the task says.
    - **Then the evaluation's rehearsal**: its code on V4's predictions with V4's labels must reproduce the lock's values and stage 4's records.
  - **The gate of the T evaluation** (proposed; v1's M9 gate is its model). It refuses unless:
    1. the job is a job of m1 (`HMREC_V2_MILESTONE`, which `v2-submit` would set);
    2. the latest rehearsal row passed with the same fingerprint of `src/`, `scripts/` and `configs/`;
    3. every frozen prediction of T1–T4 has its recorded sha256;
    4. the result table does not exist yet.

    A row of the access table is appended first.
  - **The states**: m0 writes only `states/s5m0-test`. It reads part C's, stage 2's, stage 3's and stage 4's states without writing them. m1 will write `states/s5m1-eval`.
  - **The job plan**: 33 jobs (8 of the rehearsal, 25 of T1–T4); 2.6175 USD realistic and 5.5221 worst.
- **Reason**: the user's task of 2026-12-09 for v2-s5-m0 (sections A to F). Phase 2 waits for the advisor's review.

## 2026-12-09 v2-s5-m0: phase 1 approved, with two additions (the chain update rehearsed, a label-free table of the T weeks)

The user approved m0's phase 1 with two additions, set before any job of m0.

- **The five points stand**:
  - "v2" in "v2 is above v1" is the served blend;
  - the LightGBM arm is trained to 1,000 trees and read at 600;
  - the blind records cover the DCNv2 training loss of T2–T4. A non-finite loss still stops the job, without its value being recorded;
  - R5's tolerance in the rehearsal is 1%;
  - `v2-submit` exports the milestone in `infra/operate.sh`.
- **Addition 2, the chain update is rehearsed**:
  - **Why**: "the chain starts from another state's model" is new code, T1–T4 depend on four updates of each chain, and m0 computes no metric that would show a wrong start model or a wrong week's purchases.
  - **The models that predict V3 are kept**: R6's `chains/r6/V2/V2.pt` in part C's state and R12's `chains/r12/V2/V2.pt` in stage 4's, with their records (`results/v2_s2_m3/chain_r6.csv`, `results/v2_s4_m0/chain_r12.csv`).
  - **Two rehearsal parts before `r-eval`** (`r-chain-r6`, `r-chain-r12`): from each, the update on V3 by the stage-5 path, compared on V4 with the kept model that predicts V4.
  - **Exact**:
    - the start's sha256 is the kept V4 model's recorded parent;
    - the update's new and replay rows equal the record's (R6 238,334; R12 226,185): the right week.
  - **The tolerances, from v2's repeatability measurements** (an update on the T4 is not bit-reproducible):
    - **R6**: the rehearsed model's list at the lock's quota (1,350), its recall on V4 within 1.0e-3 relative of the kept model's. v2-s1-m2 measured one R6 fine-tune on the T4 within 4.73e-4 of the same fine-tune on the CPU at every cutoff; the update's seeds moved R6's statistic by up to 0.23%.
    - **R12**: seq_dot on V4's panel, with a Pearson correlation of at least 0.999 and a mean absolute difference of at most 1.0e-3 of the mean absolute value. v2 never repeated an R12 update with one seed, and its update's seeds moved R12's statistic by 0.65–0.90%; these are proposals about ten times tighter than a seed's effect.
    - The differences are reported, with the same numbers between the kept models one week apart for scale.
- **Addition 3, a label-free table of the T weeks** (part `t-table`, after the predictions). For each of T1–T4, next to the minimum and maximum over V1–V4, it reports:
  - the queries;
  - the candidates a query at depth 800 and each channel's rows a query;
  - every wide column's non-missing share and mean;
  - the score means of the pre-ranker and both arms;
  - the articles the two arms' Top-12 share.

  It reads no label, it goes into m0's report, and the advisor reads it before the user opens the T weeks. **m0 stops on its own only for a gross break**: a column all missing or constant in a T week where it is not in V1–V4, or a channel with no rows. Everything else is reported.
- **The job plan**: 36 jobs, 2.8477 USD realistic and 5.9826 worst (`results/v2_s5_m0/job_plan.csv`), under the cap of 8.
- **Unchanged**:
  - no metric of a T week in m0, and no T part before the rehearsal has passed;
  - at the end, the plan against actual in time and cost, and a merge to `main` with no tag when ci is green, then a stop.

  The evaluation is not run and m1 is not started: the user opens the T weeks.

## 2026-12-09 v2-s5-m0: the evaluation's rehearsal stopped on a bug, was fixed and run again

- **What stopped**: the first `r-eval` job (the evaluation's code on V4, image `image-v2-s5-m0`, commit `e798963`) stopped with a `KeyError`. It took every row of stage 4's `baselines_labels.csv` as an order to measure, but that table also quotes v1's records (orders `v1_record_*`), which no part measures.
- **The fix** (`82e8236`, with a test): the evaluation reads only stage 4's three orders from that table (`prerank`, `rrf`, `upper_bound`). The stopped attempt had written its values table (`final_eval_rehearsal_values.csv` of m0's state). Since nothing in a state is replaced, each attempt now writes its values and checks under its run id, and the rehearsal row names the run.
- **The rerun**: `r-eval` ran again on the image `image-v2-s5-m0-2` (`82e8236`; tagged after the branch's ci passed) and passed its 28 checks. Every T part then ran on that image, so the fingerprint of the passed rehearsal row is the code of `82e8236`.
- **Why a rerun is allowed**: the task's rule for m0 (a bug of the new path is fixed and its job run again). m0 holds no result that a rerun could bias, and the stopped job read V4's labels only. The rerun cost 0.0130 USD, the stopped attempt 0.0135 USD (`results/v2_s5_m0/jobs.csv`).

## 2026-12-09 v2-s5-m0: the T chains recorded counts and losses of T1-T3's updates (a conflict in the approved design); the user's decision to continue

- **What happened**: the chains of T1-T4 (parts chain-r6 and chain-r12) ran part C's and R12's update code unchanged, as the approved design said (`docs/proposal.md` §5.14: "every step is stage 2's, 3's or 4's code by import"). That code records and logs, for every update, the week's new and replay purchase rows, its steps and its training loss. For the updates on T1, T2 and T3 these are counts and losses of training sets that hold a T week, which the approved blind-records rule forbids (`configs/v2/final_test.yaml`, blind_t_records). **The conflict was in the approved design**: the chains' update code was to be reused unchanged, and that code records these values. The rest of the T path records and logs no such count or loss (R5's fit computes no training loss; the samples, the pre-ranker's and both arms' records are blind by stage 5's code).
- **Where the values are**, so that they can be found and left unread (their values are not printed here, in a report or in a conversation):
  - `{states/s5m0-test}/results/chain_r6.csv` and `chain_r12.csv`: the rows whose `trained_week` is T1, T2 or T3, fields `n_new`, `n_replay` and `steps` (the rows of V3, the rehearsal, and of V4 hold V weeks only);
  - R6's model files `{states/s5m0-test}/chains/r6/{T1,T2,T3}/{T1,T2,T3}.pt`: the checkpoint metadata `n_new`, `n_replay` and `fine_tune` (its `steps`, `n_train_samples`, `n_alarm_samples`, `mean_train_loss` and `alarm_loss`);
  - the logs of the two jobs (Cloud Logging, job ids 8313860631153344512 and 767657243029012480): R6's lines "<week> fine-tune: ... new + ... replay rows, ..., loss ..., alarm loss ..." and "step ...: mean loss so far ...", and R12's lines "R12 epoch ...: ... steps in ... s, loss ...", for the updates on T1, T2 and T3.
- **None of these values has been read.** No metric of the frozen predictions of a T week exists. The two chain tables are not copied into `results/v2_s5_m0/` before m1's evaluation has run.
- **Decision (the user's, 2026-12-09)**: continue m0 in this state and report it. The values stay unread until the evaluation of m1 has run; after it they are reported normally. The advisor will not open the T rows of `chain_r6.csv` and `chain_r12.csv` before then.
- **Reason**: the values are the chains' own training statistics, not a measure of the frozen predictions; redoing the T path blind would need a new state (nothing in a state is deleted) and leave these records where they are.

## 2026-12-10 v2-s5-m0: the results (the stage-5 path rehearsed on V4, the frozen predictions of T1–T4; no metric of a T week)

- **The rehearsal on V4 passed** (`docs/final_report.md` §7.1, Tables 85 and 86), before any part of a T week. Every output was compared with its record and was exact:
  - the candidates, the pre-ranking table and samples, the pre-ranker's model and panel, the wide table and the ranker's samples;
  - LightGBM's model (sha256 = m1's) and its scores (= lock-lgb's);
  - the three orders.

  What `configs/v2/final_test.yaml` named as not comparable bit for bit reproduced within its tolerances:
  - R5's refit gave part C's list (recall difference 0);
  - no float sum differed;
  - the DCNv2 arm trained again scored within 5.2e-6 of lock-dcn's kept scores.

  The two rehearsed chain updates (addition 2) were exact in their start and rows. R6's lists were identical. R12's seq_dot had a correlation of 0.99999987 and a mean absolute difference of 4.8e-5 of the mean (the kept models one week apart: 0.884 and 0.046). The evaluation's code reproduced the lock's and stage 4's records on V4 within 3.9e-16 (28 checks). Its passed row holds the fingerprint `7b84b920…` of `82e8236`.
- **The T path ran to frozen predictions.** It ran the chains of R6 and R12 from the models that predict V4, then the candidates, tables, panels, wide tables, samples of T1–T3, and both arms for each of T1–T4, then the blend. `frozen_predictions.csv` names 310 files with their sha256: the blend, LightGBM alone, DCNv2 alone, the pre-ranker's order and RRF, for each week. The manifest's sha256 is `66831ee4…0bbd`. T4's label sets were never read. T1–T3's were read twice each, for the samples only, each read recorded first.
- **The label-free table of the T weeks** (addition 3; `results/v2_s5_m0/t_table.csv`, 158 metrics) found **no gross break**, so m0 did not stop on it. 113 metrics have a T week outside V1–V4's range. The inputs drift with the season: more new articles (R7 on 14–18% of panel rows, against 7–10%), fewer customers with a history, and higher prices. The arms' score means stay inside V's range except in T4. The table describes inputs and scores only.
- **The chains' records**: the counts and losses of T1–T3's updates exist, unread (the entry before this one).
- **Cost**: 37 jobs, 2.6171 USD computed, 0.92 of the realistic plan (2.8477) and 0.33 of the cap of 8. GPU hours 0.806, CPU hours 2.480. v2 to the end of m0: 282 jobs, 55.3352 USD of the budget of 100.
- **No metric of a T week exists.** The predictions are frozen. m1's gate checks the rehearsal's fingerprint and every file's sha256 before it opens T1–T4's labels. So **`src/`, `scripts/` and `configs/` must not change before m1's evaluation**, or the rehearsal must run again. The documents and `results/` are outside the fingerprint.
- **m0 is closed.** The evaluation is not run and m1 is not started: the user opens the T weeks.

## 2026-12-10 v2-s5-m1: the results (the one evaluation of T1–T4)

- **What ran** (2026-12-09 UTC). The user opened the T weeks with the task of v2-s5-m1. The job plan (`results/v2_s5_m1/job_plan.csv`) was committed before the first job: 0.8868 USD realistic and 1.5911 worst, under the cap of 3. Every job ran on `c4-highcpu-16` with the CPU image of `82e8236`, the rehearsed commit. `src/`, `scripts/` and `configs/` did not change in m1.
  - **v1's ticks T1–T4** ran on `states/s1m1-v1-after-v4` (after `v2-verify-state`: 337 files, 0 differences), with v1's configuration, lock files and code unchanged.
  - **A close-only tick at 2020-09-23** closed and evaluated T4. It opened nothing, and the state's pointer still names T4's prediction set.
  - **The one evaluation** (`scripts/v2_final_eval.py --run t`) ran once, through the gate. The gate's access row was appended at 2026-12-09T15:31:46 UTC, with the fingerprint `7b84b920…d9f4` of the passed rehearsal. The evaluation wrote `final_eval_t_verdicts.csv`, then `final_eval_t.csv` in `states/s5m1-eval` (copies in `results/v2_s5_m1/s5m1-eval/`).
  - Nothing was reselected, retuned or relocked, and no job ran twice.
- **The result, pooled MAP@12 on T1–T4** (`docs/final_report.md` §7.2, Table 91). T1–T4 is used data: v1 read its labels on several occasions, and v2 read none of them before stage 5. The Kaggle submission is the only number on data nobody has looked at.
  - the blend, the locked ranker: 0.041464;
  - the LightGBM arm alone: 0.040898;
  - the DCNv2 arm alone: 0.039891;
  - v1 on the v2 runtime: 0.039163;
  - the pre-ranker's order: 0.036718;
  - RRF: 0.024735;
  - the upper bound given the panel: 0.382879.

  Every order is 14.53–21.35% above its V1–V4 value (v1 +19.68%).
- **The predictions, the descriptions and the Kaggle choice**, applied by `configs/v2/final_eval.yaml` (Table 93):
  - **The advisor's prediction "LightGBM alone 2–4% above v1" is above its range**: +4.43%, against +4.53% on V1–V4.
  - **The prediction "the blend 0.5–1.5% above LightGBM alone" is inside**: +1.39%, against +1.71% for the served seed on V1–V4 (+1.52% the mean of three).
  - **"The blend holds" and "v2 is above v1" (+5.88%) are both true**, each higher in all four weeks.
  - **The one Kaggle submission of m2 will be the blend.**
- **v1 on the v2 runtime** (Table 94):
  - Each tick's own MAP@12 equals the evaluation's v1 value exactly in all four weeks (the tolerance was 1e-9 relative).
  - Against stage 1's record of T1–T4 (`results/t_phase_metrics.csv`, 0.039194 pooled), it is −0.08% pooled and −0.57% to +0.51% per week.
  - `scripts/m12_replay_compare.py --v2` found every acceptance quantity of T1–T4 inside 1.0%: channel recall within 0.081%, union recall within 0.018%, MAP@12 within 0.573%. Both structural checks pass.
- **The steps** (Table 95):
  - **The step from v1 to the LightGBM arm holds.** On the new-article slice it is +15.03% on T1–T4. 53.4% of T's queries buy a new article, against 36.6% of V's.
  - **The step to the blend shrinks**, most on the new articles (+0.50% against +1.76%). There the DCNv2 arm alone is −3.42% against LightGBM alone (+0.17% on V).
  - **The report reads the link to m0's label-free table as an interpretation, not a finding.** v1 has no slice value on V1–V4 to check it against.
- **The chains' records of T1–T3's updates** were read only after `final_eval_t.csv` existed, as the user decided on 2026-12-09, and are reported normally (Table 96). `chain_r6.csv` and `chain_r12.csv` are now copied into `results/v2_s5_m0/`.
  - R6's alarm loss on T1–T3's updates is 5.5364–5.7085, against 5.3502 on V4's.
  - The training losses fall a little with each update.
  - Nothing used them.
- **A conflict with AGENTS.md, resolved by the design reference** (AGENTS.md §1):
  - AGENTS.md §13 says of the close-only tick: "never use it to close a T week".
  - The task of m1 ("v1's ticks T1-T4 …, T4 closed too") and `configs/v2/final_eval.yaml` (each tick's own MAP@12 compared with the evaluation's) needed T4 closed by v1's pipeline. Only a later tick closes a week. A full `eval` tick at 2020-09-23 would open a week that has no fold in the manifest, and its query list is refused.
  - So the close-only tick closed T4, as the job plan committed before the first job named it (`close-T4`). It read T4's label sets in C2 and C3, each read recorded first in the v1 state's `label_access.csv`, and published nothing.
  - The rule was written for v2-s1-m1, when no T label was to be read. AGENTS.md now names this one use.
- **The label reads of m1**, each recorded first:
  - v1's ticks: 14 rows (V4's label sets; T1–T3's query lists and label sets; T4's query list and label sets);
  - the evaluation: the gate's one access row, then T1–T4's label sets.
- **Cost**: 6 jobs, 0.9672 USD computed: 1.09 of the realistic plan, 0.61 of the worst case and 0.32 of the cap of 3. The ticks ran 996–1,029 s against the 15 minutes planned. Stage 5 so far: 3.5843 of its cap of 20 USD. v2 to the end of m1: 288 jobs, 56.3024 USD of the budget of 100.
- **m1 is closed.** m2 (the full-customer run and the one Kaggle late submission) is not started: its plan comes after the user has read this result.

## 2026-12-14 v2-s5-m2 starts: the user's decisions of 2026-12-14 (two Kaggle late submissions, how their scores are read, the cap, the merge, the documents of m3)

These are recorded first, before any design or job of m2.

- **Decision 1, two late submissions, declared before the run**: the blend (the locked ranker) and the LightGBM arm alone.
  - **The blend's Private score is v2's Kaggle number.** The LightGBM arm alone is a comparison only.
  - **There is no third submission**, whatever the scores.
  - **This replaces decision 4 of 2026-12-09** (one submission, the blend unless its pooled MAP@12 on T1–T4 was below the LightGBM arm alone's). `configs/v2/final_eval.yaml` is not edited, because its hash is recorded. Its `kaggle` block and the `kaggle` row that m1's evaluation wrote ("the blend") stay as records of the earlier rule; the submissions of m2 follow this decision. The documents that say "one submission" are updated.
- **Decision 2, how the scores are read, fixed now, before any score exists**:
  - **The Private score counts**; the Public score is recorded only.
  - **The relative difference** is d = first / second − 1:
    - d ≥ +0.01: "above on the Kaggle week";
    - −0.01 < d < +0.01: "cannot be told apart on this week";
    - d ≤ −0.01: "below on the Kaggle week".
  - **It is applied to two pairs**:
    - (a) the blend against v1's recorded Private score, 0.03600 (`docs/v1/final_report.md` §4.6);
    - (b) the blend against the LightGBM arm alone.
  - **The advisor's predictions** (the user wrote none, and neither has a formal source): (a) +3% to +7%, that is 0.03708 to 0.03852; (b) 0% to +1.5%.
  - **Whatever the scores, nothing is reselected, retuned, relocked or resubmitted.**
  - The readings and the predictions are written into `configs/v2/kaggle.yaml` before m2's first job. `scripts/v2_kaggle_verdict.py` applies them in m3, when the user has the scores.
- **Decision 3, the cap**: m2's cap is 10 USD. Stage 5's cap stays 20 USD, of which m0 and m1 spent 3.5843 (`docs/final_report.md` §9).
- **Decision 4**: m2's code is merged into `main`.
- **Decision 5, for m3, recorded now and not acted on in m2**: the documents will be reorganised.
  - v1's documents become `docs/v1/*_v1.md`.
  - `docs/v2/` gets a new `proposal_v2.md` and `final_report_v2.md`, each written as a complete standalone document.
  - Today's `docs/proposal.md` and `docs/final_report.md` are kept, with their section numbers, as `milestone_designs_v2.md` and `milestone_results_v2.md`.
  - The decision log and the status become `decisions_v2.md` and `status_v2.md`.
  - A code map of every file and an updated root `README.md` are added.
- **The Kaggle week ("K")**: anchor 2020-09-23, days 2020-09-23 to 2020-09-29.
  - It has no labels and is not added to `configs/fold_manifest.yaml`. Its settings go in a new file, `configs/v2/kaggle.yaml`, committed before m2's first job.
  - The predictions cover every customer of `sample_submission.csv` (1,371,980).
  - Everything comes from the three locks; nothing is tuned. The lock files, `configs/v2/final_test.yaml` and `configs/v2/final_eval.yaml` are not edited.
  - K is trained as every week before it, on the four weeks before K (T1–T4), so T4's labels become training labels here for the first time. Every label read is recorded before the read.
- **Reason**: the user's task of 2026-12-14 for v2-s5-m2. Phase 1 (the design, `configs/v2/kaggle.yaml` and the job plan) runs no job and stops for the advisor's review.

## 2026-12-14 v2-s5-m2: phase 1, the design of the full-customer run and of the two submissions (for the review)

Nothing ran in the cloud. The design is `docs/proposal.md` §5.15 and `configs/v2/kaggle.yaml`. The laptop's checks are in `results/v2_s5_m2/`.

- **The customers and the files**:
  - `sample_submission.csv` holds exactly the 1,371,980 customer ids of the processed customer id map, in its `customer_idx` order (the sorted id order).
  - `articles.csv` holds exactly the 105,542 article ids of the article id map, each with 10 characters and its leading zero (`kaggle_inputs_check.csv`, with both files' sha256). So a job writes and checks the files from the two maps, which the bucket already holds; neither CSV is uploaded.
  - 9,699 customers have no purchase before the anchor (`kaggle_customers.csv`). The path treats them as the no-history queries of T1–T4, by the same code.
- **The shards**: 18 shards of 76,222 customers (the last 76,206), by `customer_idx` (`shards_plan.csv`). A shard is about one week's queries, the unit m0 measured. For m0's code a shard is a week of its own; K's models are trained once and read by every shard. R5 is fitted once, because its fit on several threads is not bit-reproducible on Linux.
- **From reading the code, no value of a customer depends on the other customers in a statistical way.** The last bits of some floats depend on which customers share a batch:
  - R6's user vectors (the item tower runs on each batch's distinct history articles);
  - R12's user vectors;
  - the selection products of R5 and R6;
  - R7's stored scores;
  - DCNv2 on the GPU;
  - the four float sums.

  So a list can differ only at a near-tie. The training draws are seeded by a query's position; K reuses m0's samples of T1–T3 and builds T4's from m0's numbering, so no draw changes.
- **The rehearsal**: the full-customer path at T4's anchor, on the customers of K01 and K02 (7,698 of T4's buyers), with m0's frozen models of T4. Nothing is trained again, and no label is read. **One point is for the review**: the exact rule for the scores of R6, R7, `tt_dot` and `seq_dot` will probably fail on last bits. The advisor proposes a tolerance of 1.0e-6, with a differing pair accepted only at a near-tie of the cut.
- **The job plan** (`job_plan.csv`): 50 jobs, 4.9447 USD realistic and 8.5642 worst (with one shard run again), under the cap of 10. It is built from m0's measured times of the same operations: a shard is one of m0's weeks without training.
- **Reason**: the user's task of 2026-12-14, phase 1. Phase 2 starts after the advisor's review.

## 2026-12-14 v2-s5-m2: phase 1 approved, with the rehearsal's rule changed and two checks added

The user approved phase 1 on 2026-12-14. All three changes below are written into `configs/v2/kaggle.yaml` and `docs/proposal.md` §5.15 before the first job.

- **1. The rehearsal's rule, which replaces the exact rule.** Float noise from the batch composition is accepted; a structural difference is not. For the T4 buyers of R01 and R02 against m0's frozen files, tol = 1e-6 × max(1, |m0's value|).
  - **Inputs** (any failure fails the rehearsal):
    - R6's and R12's user vectors within tol;
    - every float channel score, `tt_dot`, `seq_dot` and the four float-sum columns within tol;
    - the candidate pairs the same, except at a near-tie of a channel's cut, and the ranks equal, except among rows within tol of each other.
  - **Outputs**:
    - the panel's share of buyers with the same 300 pairs is reported only;
    - the LightGBM arm's and the blend's Top-12 are the same ordered list for at least 99% of the compared buyers, each; below that, m2 stops and the user decides;
    - every buyer whose panel rows are bit-equal to m0's must have bit-equal LightGBM scores and the same LightGBM Top-12, and one exception fails the rehearsal;
    - DCNv2 is within the lock's 1e-5 on the rows whose inputs are bit-equal, and reported only on the others.
  - **Where the numbers come from**: 1e-6 is float32's precision with a margin, and stage 4's value for the float-sum columns. The 99% has no formal source: noise should touch far fewer than 1% of the buyers, and a structural error most of them.
- **2. R5's rows of K**, the one new data path the rehearsal cannot cover. In shard K01, before its plan check passes:
  - every customer with a factor row in K's fit has R5 rows;
  - for 1,000 sampled R5 rows, the stored score equals the dot product of the kept factors, within tol.

  A failure stops m2. The label-free table reports the rows per customer by channel, per shard.
- **3. A round-trip check of the two files**, pass or fail. A reader written separately from the writer parses each file, maps the ids back through the two maps, and compares them with the shards' Top-12 arrays: equal for every customer, row r being `customer_idx` r.
- **Everything else is approved as written**: the 18 shards, the parts and their order, the plan (4.9447 USD realistic, 8.5642 worst, cap 10), the label reads and the stop conditions.

## 2026-12-14 v2-s5-m2: the results (the full-customer run of the Kaggle week and the two files); the records download excludes the files; m2 closed

The 50 jobs of m2 ran on 2026-12-13 UTC, at `b9dc16a` (`docs/final_report.md` §7.3; `results/v2_s5_m2/`). No job failed or ran again, and no stop condition held.

- **K's training**: every model trained once on T1–T4, by the three locks.
  - R6's and R12's chains were updated on T4 from m0's models that predict T4.
  - R5 was fitted once at K's anchor: 740,816 customers with factors.
  - T4's samples were drawn; T4's label sets were read twice, each read recorded first through `hmrec.eval.k_train_labels`.
  - The pre-ranker, S2-f1 (13,583,845 rows, 1,000 trees, read at 600) and C (3 epochs on the T4) were trained.
- **The rehearsal passed**, with nothing different from m0 in the last bit. For the 7,698 T4 buyers of R01 and R02, everything equals m0's frozen files of T4 bit for bit: R6's and R12's user vectors, the six channels' pairs, ranks and scores, the table's and the wide table's float columns, the panels, both Top-12s and DCNv2's scores. The tolerances of the approved rule were not needed.
- **R5's check in K01 passed**: all 41,339 customers with factors have R5 rows, and the largest difference of 1,000 sampled scores is 1.01e-7.
- **The two files passed every structural check and the round trip.** Each has 1,371,980 rows and 270,280,083 bytes:
  - `submission_v2_blend.csv`, sha256 `11d5d2e5…2550`;
  - `submission_v2_lightgbm.csv`, sha256 `c3059c39…a842`.

  Both are in `states/s5m2-kaggle/submission/`, not in the repository. No customer has fewer than 12 predictions.
- **The cost**: 4.4410 USD computed, 0.90 of the realistic plan and 0.44 of the cap of 10. The submission job came 0.0011 USD above its own part's worst case (725 s against 12 minutes): its plan did not price the label-free table's reading of every shard. Stage 5 so far: 8.0253 USD of 20. v2 so far: 338 jobs, 60.7434 USD of 100.
- **A breach of the user's rule for the files, and a fix of the download command.**
  - **What happened**: to copy m2's records into `results/v2_s5_m2/`, the laptop ran `infra/operate.sh v2-download-records states/s5m2-kaggle`. That command takes every CSV of a state, so it also began to copy the two files onto the laptop, against the user's rule that they never come to this machine. It was stopped by hand within minutes.
  - **What stayed**: two partial temporary copies (`submission_v2_blend.csv_.gstmp`, 254,524,273 bytes, and `submission_v2_lightgbm.csv_.gstmp`, 223,826,248 bytes) in `artifacts/v2_cloud/states/s5m2-kaggle/submission/`, a folder git ignores. Nothing entered the repository.
  - **The two rules in conflict**: AGENTS.md §3.4 forbids deleting under `artifacts/`, and the user's rule says the files never come to the laptop. The copies are left as they are, and **the user decides whether they are removed**.
  - **The fix**: `v2-download-records` now excludes the folder `submission/` of a state, and `tests/unit/test_infra_rules.py` checks the exclusion. The records were downloaded again with it, and m2's tables and records were copied from that download.
- **Reason**: the user's task of 2026-12-14 for v2-s5-m2, phase 2. m2 is closed; m3 starts on the user's task, with the scores. Nothing is submitted by the agent and no Kaggle API is used.

## 2026-12-15 v2-s5-m2: the two partial copies of the Kaggle files removed (the user's decision; a one-time exception to AGENTS.md §3.4)

- **The decision** (the user's, 2026-12-15): remove exactly the two partial copies that the records download of 2026-12-14 left on the laptop ("v2-s5-m2: the results"), and nothing else under `artifacts/`:
  - `artifacts/v2_cloud/states/s5m2-kaggle/submission/submission_v2_blend.csv_.gstmp` (254,524,273 bytes);
  - `artifacts/v2_cloud/states/s5m2-kaggle/submission/submission_v2_lightgbm.csv_.gstmp` (223,826,248 bytes).
- **A one-time exception to AGENTS.md §3.4**, which forbids deleting files under `artifacts/`. It covers these two files only. The rule stands for everything else, and the folder itself was kept.
- **What was done**: the folder was listed before and after the removal.
  - Before, it held the two files above and nothing else, both dated 2026-12-14.
  - After, it is empty.
  - Nothing else was removed and no job ran. The bucket was not touched: the two complete files are still in `states/s5m2-kaggle/submission/`, with their sha256 in `results/v2_s5_m2/submission_files_submission.csv`.
- **The user's rule for the files, stated for the record**: the two files never enter the repository. The user downloads the complete files to a folder outside the repository to submit them. The wording "never onto this machine" or "never onto the laptop" of m2's task and documents means this. The entry of 2026-12-14 is not edited, and AGENTS.md, `docs/proposal.md` §5.15 and the comments of the download command now state the rule this way. The partial copies broke it because they were written into the repository's folder `artifacts/`, which git ignores.
- **Reason**: the user's decision of 2026-12-15, which closes the open item of `docs/proposal.md` §6.

## 2026-12-15 v2-s5-m2: the agent makes the two Kaggle late submissions (the user's decision; replaces "the user submits both files" for m2's two files only)

- **The decision** (the user's, 2026-12-15): the agent submits m2's two files to the competition `h-and-m-personalized-fashion-recommendations`, exactly once each, in this order:
  1. `submission_v2_blend.csv`, with the message "v2 blend (4c24a38)";
  2. `submission_v2_lightgbm.csv`, with the message "v2 LightGBM alone (4c24a38)".
- **What it replaces**: "the user submits both files; the agent never submits to Kaggle and never uses the Kaggle API" (decision 1 of 2026-12-14, "v2-s5-m2 starts"), **for these two files only**. For anything else, the agent still never submits to Kaggle and never uses the Kaggle API.
- **No third submission, under any circumstances.** If a submission is refused or errors, the agent stops and reports; it does not retry or resubmit on its own.
- **The files**:
  - Each is downloaded to a folder outside the repository by a new command, `infra/operate.sh v2-download-submission <blend|lightgbm> <folder>`. The command names only these two files of `states/s5m2-kaggle/submission/`, refuses a folder inside the repository and never replaces a file. `tests/unit/test_infra_rules.py` checks it, and `v2-download-records` still excludes the folder.
  - Each file's sha256 is checked against `results/v2_s5_m2/submission_files_submission.csv` before it is submitted.
- **The tool**: the `kaggle` command-line tool, approved by the user as a new package. It is installed as a uv tool, outside the project's environments, and is in neither `pyproject.toml` nor `uv.lock`.
- **The token**: a temporary Kaggle API token of the user's. The tool reads it from outside the repository. It is never printed and never written into the repository.
- **The scores**: once both files are scored, the agent reads the Public and the Private score, the time and the reference of each, and reports them. `scripts/v2_kaggle_verdict.py` runs in m3, and decision 2 of 2026-12-14 (how the scores are read) is unchanged. Whatever the scores, nothing is reselected, retuned, relocked or resubmitted.
- **Reason**: the user's decision of 2026-12-15.

## 2026-12-16 v2-s5-m2: the two Kaggle late submissions made (by the agent, on the user's decision of 2026-12-15)

- **What was done**, as the entry of 2026-12-15 decided, each file once:

  | Order | File | Message | Kaggle reference | Submitted (UTC, Kaggle's listing) | Status |
  |---|---|---|---|---|---|
  | 1 | `submission_v2_blend.csv` | "v2 blend (4c24a38)" | 59963730 | 2026-12-16 11:26:52 | complete |
  | 2 | `submission_v2_lightgbm.csv` | "v2 LightGBM alone (4c24a38)" | 59963758 | 2026-12-16 11:27:47 | complete |

  The second file was submitted only after the first was scored without an error. Neither was refused, and nothing was retried or submitted a third time.
- **The files**: both were downloaded with `infra/operate.sh v2-download-submission` to a scratch folder outside the repository. Before either was submitted, each had the size (270,280,083 bytes), the rows (1,371,980) and the sha256 of `results/v2_s5_m2/submission_files_submission.csv`.
  - The first attempt broke off: gcloud's sliced download failed a component of each file.
  - The second attempt was cut off by a restart of the laptop, which also cleared the scratch folder and its partial copies.
  - The third attempt, with the sliced download switched off (`CLOUDSDK_STORAGE_SLICED_OBJECT_DOWNLOAD_THRESHOLD=0`), copied both files whole.
  - No partial or complete copy entered the repository.
- **The token**: the user placed it in the tool's own token file in the user's home folder, outside the repository. It was never printed and never written into the repository.
- **The four scores**, as Kaggle's submissions listing gives them (`kaggle competitions submissions`), recorded and not read here:

  | File | Public | Private |
  |---|---|---|
  | `submission_v2_blend.csv` | 0.03624 | 0.03714 |
  | `submission_v2_lightgbm.csv` | 0.03602 | 0.03700 |

  `scripts/v2_kaggle_verdict.py` has not run. It runs in m3, by decision 2 of 2026-12-14, unchanged. Nothing is reselected, retuned, relocked or resubmitted after these scores.
- **Reason**: the user's decision of 2026-12-15 and the user's go-ahead of 2026-12-16, after the user placed the token.

## 2026-12-16 v2-s5-m3 starts: the user's decisions of 2026-12-15 (no third submission, the order of what is left, the depth-1,500 follow-up on V1–V4 and T1–T4)

These are recorded first, before any design or job of m3.

- **Decision 1, no third Kaggle submission.** A submission of the DCNv2 arm alone was considered and declined before any score existed. Nothing changes in m2's two files or in `configs/v2/kaggle.yaml`.
- **Decision 2, the order of what is left.** It replaces the stage table's "m3 the final report" (decision 1 of 2026-12-09) and moves decision 5 of 2026-12-14 (the reorganisation of the documents) out of m3:
  - **m3**: the depth-1,500 follow-up (below).
  - **m4**: the Kaggle scores and their verdict (`scripts/v2_kaggle_verdict.py`, by decision 2 of 2026-12-14, unchanged), the computed costs against the bill, and the close of stage 5. Where `configs/v2/kaggle.yaml`, the verdict script's docstring or an earlier entry says the scores are read "in m3", that is now m4; those files are not edited.
  - **Stage 6, MLOps for v2**: an orchestrated weekly tick, a release manifest that binds a week's models, publishing and the service, monitoring, and rollback drills. This decides the open item of `docs/proposal.md` §6, "whether the weekly pipeline and the service of v1 move to v2": **yes**. Its design comes later; nothing is done about it now.
  - **Stage 7, the documents**: the reorganisation recorded on 2026-12-14 (decision 5) moves here from m3, with figures generated from the result tables and a Word version of the final report.
- **Decision 3, the depth-1,500 follow-up includes T1–T4.** This is the user's word for **one added evaluation on the T weeks' labels, of a configuration that is not the lock**.
  - **The question**: had the pre-ranker's lock said depth 1,500 instead of 800, would the LightGBM arm's MAP@12 be higher? The lock was chosen on Recall@300 before any ranker result existed, and the effect of the depth on MAP@12 was never measured.
  - **The arm**: the only variable is the depth. The candidates are the recall lock's at its nested depth 1,500, read and not generated again. The pre-ranker is the lock's configuration (run A, its columns), trained on the four weeks before each target at depth 1,500, scoring 1,500 candidates, with the cut at 300. The ranker is the LightGBM arm only (S2-f1, 1,000 trees read at 600), trained walk-forward on the new panels; no DCNv2 and no blend. The targets are V1–V4 (seeds 42, 43 and 44) and T1–T4 (seed 42).
  - **The control is the record, not a new run**: on V1–V4, S2-f1 at 600 trees, seeds 42, 43 and 44 (0.034208, 0.034068, 0.034043); on T1–T4, m1's LightGBM arm alone (0.040898).
  - **T's labels**: T1–T3's are read as training labels, and T1–T4's for this one added evaluation, through a door and a purpose of the experiment's own, each read recorded first. m1's evaluation, its gate (`hmrec.final_test.gate`) and its result table are not run again and not touched.
  - **Wherever its results stand**, the experiment is labelled: added after the T weeks were opened; one configuration; reported only. **Nothing is reselected, retuned or relocked, whatever the result.** The lock files, the frozen configs and the Kaggle files are not edited; frozen states are read and never written; m3 writes only a new state of its own.
  - **The control check**, before any run at 1,500: the experiment's own code at depth 800 for target V4 reproduces the frozen panel of V4 (the same pairs) and S2-f1's MAP@12 of V4 at seed 42 within 1e-9, or m3 stops.
  - **The readings, fixed now and applied by the config**:
    - "Depth 1,500 helps on V1–V4": the mean of the three seeds is at least 1% above the control's mean and higher in at least 3 of the 4 weeks.
    - "Depth 1,500 helps on T1–T4": seed 42 is at least 1% above 0.040898 and higher in at least 3 of the 4 weeks.
    - Otherwise "no detectable effect" (between −1% and +1%) or "hurts" (−1% or lower). The yardstick for noise is S2-f1's seed spread on V1–V4, 0.48%.
  - **The advisor's predictions** (the user wrote none; no formal source): V1–V4 pooled −0.5% to +0.5%; T1–T4 pooled 0% to +1%; the new-article slice +1% to +3% on each.
  - **m3's cap is 8 USD.** Its config, `configs/v2/depth_followup.yaml` (the arm, the readings, the predictions), is committed before the first job and not extended after a result.
- **Reason**: the user's task of 2026-12-15 for v2-s5-m3. Phase 1 (the design, the config and the job plan) runs no job and stops for the advisor's review.

## 2026-12-16 v2-s5-m3: phase 1, the design of the depth-1,500 follow-up (for the review)

Nothing ran in the cloud. The design is `docs/proposal.md` §5.16 and `configs/v2/depth_followup.yaml`; the job plan is `results/v2_s5_m3/job_plan.csv`. Everything below comes from reading the code, the configs and the committed records.

- **What depth is**: a set of nested per-channel quotas (`configs/v2/recall.lock.yaml`, `depths`); each pair gets the shallowest depth at which a channel ranks it within its quota (`hmrec.preranking.pairs.depth_expression`). Depth 1,500 is the lock's full quotas, so it is the whole frozen union. No column of the pre-ranking table depends on the depth (`configs/v2/ranking.yaml`, `v_tables`). The depth changes the rows of the table, the samples and the panel, and the query groups of the pre-ranker's training. At 1,500 a week holds 1,474.9 to 1,499.5 rows a query on F1–F4, against 769.3 to 785.3 at 800 (derived: rows of the tables' records divided by the weeks' queries).
- **What exists at 1,500**:
  - The frozen candidates of F1–F4, V1–V4 and T1–T4 hold the whole union.
  - F1–F4's pre-ranking tables and the pre-ranker's samples of D1–D4 and F1–F4 (stage 3) are built over every depth.
  - Run A's models at 1,500 (`added-A`) and their kept scores of every F1–F4 candidate at 50 trees (`m2-final-A`) exist.
  - The V and T weeks' tables, samples, models and panels exist at 800 only.
- **Reused**: the candidates, the V and T weeks' sources (read, not computed again), F1–F4's tables, the D and F samples, and run A at 1,500 through m2-final-A's scores. **New**: the tables of V1–V4 and T1–T4 at 1,500, the pre-ranker's samples of V1–V4 and T1–T3, eight pre-ranker models, twelve panels, twelve wide tables, the ranker's samples of eleven weeks, and 16 trainings of S2-f1.
- **The job plan**: 40 jobs on `c4-highcpu-16` (thread setting `all`, as the control's runs), 5.1707 USD realistic and 7.7563 worst, under the cap of 8. It is built from the measured times of the same operations in v2-s3-m0, v2-s3-m1, v2-s3-m2, v2-s4-m0, v2-s4-m3 and v2-s5-m0 (each row names its basis). The worst case leaves 0.24 USD for a job run again.
- **Points for the review**:
  1. **A reading the task does not cover**: a d of +1% or more that is higher in fewer than 3 weeks. The config reads it as "no detectable effect" and the report names the case. "Hurts" carries no condition on the weeks, as written.
  2. **Run A's reuse at 1,500**: added-A's models were trained to 300 trees and are read at 50. With `deterministic` on, the first 50 trees equal a 50-tree training's. Part `panels-F` checks this by training F4's model again at 1,500 to 50 trees and comparing its F4 scores with m2-final-A's exactly; m3 stops if they differ.
  3. **The sources are read, not computed again**: each new table at 1,500 is checked against the frozen table at 800 on its rows with depth ≤ 800, value for value. Computing them again could add a difference other than the depth (stage 4 allowed 1e-5 relative on two columns whose sources it computed again).
  4. **The control check's ranker trains on the frozen inputs at 800** (the wide tables and samples of F4 and V1–V3 in `states/s4m0-ranking`), as m0's rehearsal did. m3's builders are tested at 800 on V4's own table, samples, panel and wide table.
  5. **Seeds 43 and 44** are not covered by the control check, which is seed 42's. They are set as v2-s4-m3 set them: `seed` only, with `data_random_seed` 42.
  6. **The new-article predictions** apply to the pooled slice: on V1–V4 the mean of the three seeds, on T1–T4 seed 42.
  7. **The T door** is one door with two purposes, training (T1–T3) and evaluation (T1–T4, part `eval-T` only, once). It is bound to m3's milestone. `eval-T` runs after `eval-V`.
  8. **Code changes to stages 3–5** (each unchanged without its new argument): a depth for the pre-ranker's samples step and training, a sources state for the table step, and a seed for the LightGBM arm in m3's path only.
- **Reason**: the user's task of 2026-12-15, phase 1. Phase 2 starts after the advisor's review.

## 2026-12-16 v2-s5-m3: phase 1 approved as designed; m3's cap raised to 10 USD (the user's decision)

- **Phase 1 is approved as designed** (the user's review of 2026-12-16). The eight points of the phase-1 entry stand as written; the six the review named are agreed:
  1. A d of +1% or more that is higher in fewer than 3 weeks reads "no detectable effect", and the report names the case.
  2. Run A's models at 1,500 are read at 50 trees, checked by training F4's model again; a difference stops m3.
  3. The V and T sources are read, not computed again, and each new table's rows with depth ≤ 800 must equal the frozen table.
  4. The control check's ranker trains on the frozen inputs at 800; m3's builders are tested on V4.
  5. Seeds 43 and 44 change only LightGBM's `seed`, as in v2-s4-m3.
  6. The new-article predictions apply to the pooled slice.
- **m3's cap is 10 USD, not 8** (the user's decision of 2026-12-16), to leave room for a rerun. It is written in `configs/v2/depth_followup.yaml` (`cap_usd`) before the first job. The job plan (40 jobs, 5.1707 USD realistic, 7.7563 worst) and the other stop conditions are unchanged. Stage 5's cap stays 20 USD, of which m0, m1 and m2 spent 8.0253 (`docs/final_report.md` §9).
- **Reason**: the user's review of 2026-12-16. Phase 2 writes the code and runs the jobs.

## 2026-12-16 v2-s5-m3: phase 2's code; the control check writes a state of its own (before any job)

- **The code** (`hmrec.depth_followup`, `hmrec.eval.depth_t_labels`, `scripts/v2_depth.py`, `scripts/v2_depth_status.py`; AGENTS.md §5): a view of stage 5's path with the pre-ranker's depth replaced in memory. **No module of stages 3–5 was changed**: the three optional arguments the design planned are not needed, because m3's own modules compose the stages' functions:
  - the samples step reads the depth from the view and the labels from m3's door;
  - the week part copies the three sources from the frozen state into m3's state, each checked by sha256 against its record, so stage 4's table step runs unchanged;
  - the pre-ranker trains the lock's configuration with only the depth replaced;
  - the LightGBM step sets only `seed`.

  Changed outside the package: the config's path (`hmrec.paths`), three label purposes (`hmrec.eval.label_access`), `v2-submit`'s list of part commands (`infra/operate.sh`), and the import allow-lists of the code-rule tests of the eight packages m3 reuses (m3 is named next to `hmrec.kaggle`).
- **A correction found before any job: the control check writes `states/s5m3-depth-control`, not a folder `control/` inside m3's state.**
  - **Why**: a state root lies directly in `states/` or `scratch/` (`hmrec.v2_runtime.require_v2_state_root`, which the LightGBM entry applies), and the read states are found two levels above a state root (`hmrec.paths.RecallDiagnosisPaths.other_state_root`). A nested folder would have stopped `c-lgb-V4` and sent every read of the control view to a wrong path.
  - **What changed**: `configs/v2/depth_followup.yaml` names the control check's state (`control_check.state`) instead of a folder. The settings now refuse a control state that is not a state root next to m3's. Everything else of the design is unchanged.
  - Every job still runs on m3's state, and every part's row goes to m3's `results/`.
- **The tests**: the T door (8), the settings and the walk (10), the readings (5), the measures (8, with m3's stage sums equal to m1's on the same input), and the code rules (4). `make lint` passes; `make test-fast` passes.
- **Reason**: the user's approval of phase 1 (2026-12-16). Next: the branch is pushed, its ci run must pass, then the image tag, then the control check.

## 2026-12-17 v2-s5-m3: the first control-check job stopped on a bug of the copy; fixed; the check runs again in a new state root

- **What stopped**: `c-week-V4` (image `image-v2-s5-m3`, commit `de40fe6`) copied V4's three sources into the control state and then stopped in the table step with `KeyError: 'n_articles'`. Stage 3's reader of R4's source takes `n_articles` from the folder's record, and m3's copy wrote a record of its own with only `fold`, `copied_from` and `run_id`. Nothing was compared and no label was read. The job ran 61 s after 10 minutes in the queue (`results/v2_s5_m3/jobs.csv`).
- **The fix** (`hmrec.depth_followup.week.copy_folder`, with a test): the copy's record holds every field of the source's record (its files' sha256 included), plus `copied_from` and `copied_by_run`. After the copy, the record is compared with the source's, field for field.
- **A new control state, `states/s5m3-depth-control-2`**: the first attempt committed the three incomplete copies in `states/s5m3-depth-control`. An output is never replaced and nothing under `states/` is deleted, so that state stays as the record of the failed attempt and is never written again. `configs/v2/depth_followup.yaml` (`control_check.state`) names the new one. No result exists, so nothing is changed after a result.
- **The images**:
  - `image-v2-s5-m3-2` (`aa0b7d9`, the per-target timing rows) was built and is not used, because it has the bug.
  - The fixed commit gets `image-v2-s5-m3-3` after its ci run passes.
  - The control check and every run at 1,500 use that one image.
- **Reason**: new code may be fixed and its job run again (the user's stop conditions of 2026-12-15); the report says what was rerun and why.

## 2026-12-17 v2-s5-m3: the control check's pre-ranker part stopped on a records bug; fixed; it runs again

- **`c-week-V4` passed** on `image-v2-s5-m3-3` (`8d615dd`): V4's table and pre-ranker samples at 800, built by m3's code from the copied sources, equal stage 4's.
- **`c-prerank-V4` stopped after its outputs were committed**: V4's pre-ranker was trained and its panel written in the control state. Then the part's file rows named each folder relative to m3's main state root, and a folder of the control state is not below it (`ValueError` in `folder_rows`). No check had run yet.
- **The fix**: every file row of m3's parts names its folder by its key below the bucket (`states/<state>/…`, AGENTS.md §13), through `DepthView.bucket_root`, for the main view and the control's alike.
- **The rerun**: the part runs again on the next image. Its committed model and panel are found, checked against their records and reused, never replaced. The control state's outputs are unaffected, so no new state is needed. The failed job's row is in `results/v2_s5_m3/jobs.csv`.

## 2026-12-17 v2-s5-m3: eval-V passed the memory line after its tables were written; the evaluation's lookups fixed; eval-V runs again, then eval-T

- **The control check passed** on `image-v2-s5-m3-3` and `image-v2-s5-m3-4` (`af3dc35`): V4's table, samples, pre-ranker (sha256), panel, wide table and S2-f1's model (sha256) equal stage 4's and the lock's, and V4's AP@12 sum at 600 trees is the record's with a difference of 0 (`depth_checks_c-*.csv` of m3's state). Every part at 1,500 then ran on `image-v2-s5-m3-4`, from `panels-F` to `lgb-T4` (36 parts).
- **What stopped**: `eval-V` computed every value and wrote its three tables (`depth_readings_eval-V.csv`, `depth_checks_eval-V.csv`, `depth_values_eval-V.csv`). Then the part's memory check found a true peak of 25.56 GB against the line of 25.0 GB, and the part stopped without its parts row. `eval-T` did not start: it waits for `eval-V`. No label of a T week was read for the evaluation.
- **The cause**: the usage rows joined the table at 1,500 (about 120 million rows a week) with the panel and with each seed's Top-12. Each join built a hash table of the whole table. On a synthetic table of 30 million rows, the joins add 4.4 GB above the inputs and the fix adds 0.84 GB, with the same counts (measured on the laptop, no project data).
- **The fix** (`hmrec.depth_followup.evaluate`, with two tests):
  - a pair's depth is found by binary search over the table's sorted keys (`DepthLookup`). The counts are the same integers as the joins', and a test compares them on a random table;
  - the memory line is now checked before anything is written. `eval-T`'s values table closes m3's T door, so an `eval-T` run that passed the line writes nothing and can run again;
  - the job logs its process peak after each week.
- **The rerun of `eval-V`**: the three tables are written once and never replaced. The rerun computes every row again and passes only if each table holds exactly the rows it computes (`hmrec.final_test.records.write_rows`). It then writes its parts row. It reads V1–V4's labels again, recorded first.
- **The values that were written**: the memory line is an alert threshold and changes no computed value (AGENTS.md §4). `eval-V`'s tables stand as written, and the rerun checks them row for row.
- **Reason**: new code may be fixed and its job run again (the user's stop conditions of 2026-12-15). The report says what was rerun and why. The fixed commit gets `image-v2-s5-m3-5` after its ci run passes. `eval-V` and `eval-T` run on it.

## 2026-12-17 v2-s5-m3: the results

**Added after the T weeks were opened; one configuration; reported only.** Nothing is reselected, retuned or relocked. The three locks, the frozen configs and the Kaggle files are unchanged, and m1's evaluation, gate and result table were not used or touched.

- **The run**: 43 jobs on 2026-12-16 UTC, all on `c4-highcpu-16` with 13 threads (`results/v2_s5_m3/jobs.csv`). There were 40 parts; three of them ran again after the three fixes recorded above. `eval-V` ran again on `image-v2-s5-m3-5` (`2dd9156`): its three tables held exactly the rows it computed, and its peak was 7.01 GB. `eval-T` ran once, on the same image, with a peak of 6.73 GB.
- **The control check passed bit for bit** (`depth_checks_c-*.csv`): V4's table, samples, pre-ranker (sha256), panel and wide table, S2-f1's model (sha256), and V4's sum of AP@12 at 600 trees, with a difference of 0.
- **The readings** (`depth_readings_eval-V.csv`, `depth_readings_eval-T.csv`, applied by the config):
  - V1–V4, the mean of three seeds: 0.034154 against 0.034106, d = +0.139%, higher in 4 of 4 weeks: **no detectable effect**;
  - T1–T4, seed 42: 0.041014 against 0.040898, d = +0.284%, higher in 4 of 4 weeks: **no detectable effect**.
- **The predictions**: V pooled (−0.5% to +0.5%) and T pooled (0% to +1%) are inside. The new-article slice is below +1% to +3% on both: −0.662% on V, +0.092% on T.
- **The stages, pooled**:
  - the union recall at 1,500 is 25–28% higher than at 800 (derived);
  - the panel's Recall@300 is 1.36% (V) and 1.83% (T) higher, and the new-article Recall@300 8.2% and 8.5% higher;
  - the 800 side of every stage equals its record: 45 values on V, 36 on T.
- **The use of the deeper rows**: 6.76% (V) and 11.56% (T) of the panel's rows, and 0.69–0.89% of the Top-12 rows, come from beyond depth 800.
- **The cost of depth** (`results/v2_s5_m3/depth_costs.csv`, written on the laptop by `scripts/v2_depth_costs.py` at `f7a9b69` from the downloaded records): on V1–V4 the table, the pre-ranker's training and the panel step cost 1.64 times as much at 1,500, 0.037 USD a week more (derived). Stage 5's panels of T1–T4 recorded no time at 800.
- **The label reads**, each recorded first:
  - F and V weeks through stage 4's F/V door with `DEPTH_FV_LABELS_PURPOSE`. `eval-V` read V1–V4 twice, once by the stopped run and once by its rerun.
  - T1–T3 as training labels through m3's T door. T1–T4 once through it, by `eval-T`.
- **The records**: every table of m3's three states is copied to `results/v2_s5_m3/s5m3-depth/`, `s5m3-depth-control-2/` and `s5m3-depth-control/`.
- **Cost**: 43 jobs (3 failed), 4.4038 USD computed of the cap of 10, against 5.1707 realistic and 7.7563 worst (0.85 and 0.57, derived). v2 so far: 381 jobs, 65.1472 USD.
- **Reported in** `docs/final_report.md` §7.4, §1, §8 and §9; `docs/proposal.md` §5.16, §6 and §8; `docs/status.md`.
- **Reason**: the user's task of 2026-12-15 and its approval of 2026-12-16. As the task says, the branch is merged into `main` with no tag once its ci run passes. m4 starts on the user's task.

## 2026-12-17 v2-s5-m4 starts: the Kaggle verdict, the computed costs against the bill, the storage, the close of stage 5 (the user's task; no cloud job)

- **The task** (the user's, 2026-12-17):
  - run `scripts/v2_kaggle_verdict.py` on the four scores recorded on 2026-12-16, its table in `results/v2_s5_m4/`;
  - place the blend's Private score on the final private leaderboard the way v1's position was found (`docs/v1/decisions.md`, 2026-11-19), labelled a late submission, not an official rank;
  - compare the computed costs with the billing report of the project;
  - measure the bucket per state;
  - close stage 5 in `docs/final_report.md` §7.5.
  - **No cloud job runs in m4.** When ci is green, the branch is merged into `main` with no tag; stage 6 starts with the advisor's design, on the user's task.
- **The verdict ran unchanged.** The script and `configs/v2/kaggle.yaml` are not edited. Its option `--out` writes the table to `results/v2_s5_m4/kaggle_verdict.csv` instead of its default in m2's folder, as the task asks.
- **The position**: v1 recorded the final leaderboard's first Private scores from the Kaggle CLI: 0.03792, 0.03741, 0.03623, then 0.03563, of 2,954 teams (branch `kaggle-late-submission`, commit `84b25be`, its `docs/decisions.md`). They are enough to place 0.03714, so the user was not asked for more of the leaderboard. The position is the count of recorded scores above a score, plus one, as for v1. A score below the last recorded one is refused.
- **The billing export**:
  - **The file.** It was not at the path the task named; the same folder, outside the repository, held a file of the same report under the console's default name. Asked, the user placed the file at the named path, and it is the same file. It is read there and never copied into the repository; only aggregated rows (service, SKU, usage, unit, cost, currency) are written to `results/v2_s5_m4/`.
  - **The T4.** The export has no row for the T4 GPU, although it bills the N1 hosts of the same jobs. The agent asked how to go on; the user said to use the file. The report gives the T4's computed cost without a billed figure.
  - **The currency**: the export writes its costs as "$" without naming the currency. **The user's answer of 2026-12-17: the billing account is in Australian dollars (AUD).**
  - **The rate of AUD to USD comes only from the export**: the billed cost of `n1-standard-8`'s core and RAM SKUs over its machine hours, against its list price in `configs/v2/cloud.yaml`. That list price is the pricing page's training price, the table the bill's SKUs belong to. No exchange rate is taken from anywhere else.
- **The code** (`2d3a1a6`): `hmrec.stage5_close` (`settings`, `records`, `position`, `billing`, `compare`, `storage`; neither polars, torch nor lightgbm) and `scripts/v2_stage5_close.py position|billing|storage`, from `configs/v2/stage5_close.yaml`, with its tests. The script refuses an export inside the repository and writes each table once.
- **Reason**: the user's task of 2026-12-17 and the user's two answers about the export.

## 2026-12-17 v2-s5-m4: the results; stage 5 closed

Nothing is reselected, retuned, relocked or resubmitted after the scores. No cloud job ran: m4 read records on the laptop and listed the bucket with `infra/operate.sh`.

- **The verdict** (`results/v2_s5_m4/kaggle_verdict.csv`, applied by `configs/v2/kaggle.yaml`; the Private score counts):
  - **the blend over v1's recorded submission**: 0.03714 against 0.03600, d = +3.17%: **above on the Kaggle week**. The advisor's prediction, +3% to +7%, holds (inside);
  - **the blend over the LightGBM arm alone**: 0.03714 against 0.03700, d = +0.38%: **cannot be told apart on this week**. The prediction, 0% to +1.5%, holds (inside);
  - the Public scores, recorded only: 0.03624, 0.03602 and v1's 0.03548 (d = +2.14% and +0.61%).
- **The position** (`kaggle_position.csv`): two recorded scores are above 0.03714 (0.03792 and 0.03741), so the blend's Private score would stand at **position 3 of 2,954: late submission, not an official rank**. The LightGBM arm's 0.03700 would also stand at 3. The same count gives v1's 0.03600 its recorded position 4.
- **Against T1–T4 and V1–V4** (the report's §7.3): the step from v1 to the blend holds on the Kaggle week, as on T1–T4 ("v2 is above v1", +5.88%) and V1–V4 (+6.32%, the served seed). The step from the LightGBM arm to the blend does not: on T1–T4 "the blend holds" was true (+1.39%), but on the Kaggle week the two cannot be told apart. The single week's numbers are not compared with the pooled values.
- **The bill against the computed cost** (`billing_hours.csv`, `billing_rate.csv`, `billing_compare.csv`, `billing_skus.csv`; the export covers 2026-12-01 to the day it was exported, 2026-12-17):
  - **the hours match**: the C4 SKUs bill 952.19 core-hours and 1,904.37 GiB-hours against 952.19 and 1,904.37 from the jobs' 59.512 hours (16 vCPUs, 32 GiB); the N1 SKUs bill 177.06 and 663.99 against 177.06 and 663.99 from the GPU jobs' 22.133 hours (8 vCPUs, 30 GiB). Every ratio is within 0.003% of 1;
  - **the T4 is not in the export**: no SKU holds "T4", against 22.133 accelerator hours (8.9086 USD computed);
  - **the rate**: 1.506433 AUD per USD (`n1-standard-8`: 14.57 AUD for 22.1325 machine hours, against 0.4369977 USD), known to ±0.069% from the export's rounding of cents;
  - **the C4 SKU charges the price the computed cost used**: "Vertex AI: Training/Pipelines on C4 Instance Core/RAM in Iowa", 0.78237 USD per hour of `c4-highcpu-16` at the rate, −0.014% from the prediction table's 0.7824784, within the rounding;
  - **like for like**: the machines' SKUs bill 84.71 AUD, 56.2322 USD at the rate, against 56.2387 USD computed for the same machines (−0.01%). With the T4's 8.9086 USD the computed total is 65.1472 USD;
  - **never in the computed cost**: 14.41 AUD (9.5656 USD at the rate). That is the image registry's storage 5.12 AUD, the buckets' storage 3.04, the buckets' operations 2.33, the jobs' boot disks 1.99, a Colab runtime 1.68, network 0.22 and network monitoring 0.03; logging, the scheduler and licence fees billed 0;
  - **the whole bill**: 99.12 AUD before savings (65.7978 USD at the rate). The export's savings bring the amount to 14.342229 AUD.
- **The bucket** (`bucket_states.csv`): 20 state roots measured one at a time with `v2-state-size` (2026-12-17, 01:59–02:01 UTC). They add up exactly to the 354,641,684,288 bytes of `states/` by `v2-bucket-size`, whose `gcloud storage du` ran 32 minutes to its end. `scratch/` holds 0 bytes (`scratch/smoke`: two empty objects), `inputs/` 2,539,357,104. The bucket holds 357,181,041,392 bytes, about 6.65 USD a month at 0.020 USD per GiB-month (derived), the figure derived at the end of m3.
  - **still read** (a lock or K's path names them): 7 states, 95.17 GiB, about 1.90 USD a month;
  - **the state stage 6 starts from**, `states/s5m2-kaggle`: 93.62 GiB, about 1.87 USD a month;
  - **nothing reads them any more**: 12 states, 141.50 GiB, about 2.83 USD a month. Their milestones' tables are in `results/`.
  - **Nothing was deleted: the user decides.**
- **Stage 5 closed**: 136 jobs, 12.4291 USD computed of its cap of 20, against 13.8499 realistic and 23.8942 worst (0.90 and 0.52, derived from the four `job_plan.csv`). v2: 381 jobs, 65.1472 USD computed of the budget of 100.
- **Reported in** `docs/final_report.md` §7.3, §7.5, §1, §8 and §9; `docs/proposal.md`; `docs/status.md`; AGENTS.md §13.
- **Reason**: the user's task of 2026-12-17. The branch is merged into `main` with no tag once its ci run passes. Stage 6 starts with the advisor's design, on the user's task.

## 2026-12-17 The bucket's 12 states that nothing reads any more are not deleted now; one retention rule, with stage 6's design (the user's decision)

- **The decision** (the user's, 2026-12-17, after m4's results): **none of the 12 states that nothing reads any more is deleted now** (`results/v2_s5_m4/bucket_states.csv`; `docs/final_report.md` §9, Table 6; 141.50 GiB, about 2.83 USD a month at the list price, as in the entry "v2-s5-m4: the results; stage 5 closed").
- **When it is decided**: once, with stage 6's design, as **one retention rule for the bucket's states and the image registry's images**. The states and the images are decided together by that rule, not one by one before it.
- **What stays open**: the open item of `docs/proposal.md` §6 on the 12 states stays as it is. The registry's size was not measured in m4 (`docs/status.md`).
- **Reason**: the user's decision of 2026-12-17.

## 2026-12-17 v2-s6-m0 starts: MLOps for v2; the user's seven decisions and the addition on point 5

- **Stage 6 is MLOps for v2** (the user's decision 2 of 2026-12-15). Its milestones (the user's task of 2026-12-17):
  - **m0**: the design (`docs/mlops_v2.md`), the rules fixed before any tick, and the trial of the orchestrator;
  - **m1**: the tick as a pipeline, rehearsed in buyers mode on T4;
  - **m2**: the two full-customer ticks, the releases, publishing, the service, the retention of the pipeline's own state;
  - **m3**: the alerts, the drills, the decisions on old states and images, the close.
- **The user's decisions** (2026-12-17):
  1. **The orchestrator is Vertex AI Pipelines** (the Kubeflow Pipelines SDK). m0 runs a minimal trial first. If the trial does not work, m0 stops and reports; the fallback, a driver of the project's own in a Cloud Run job, is decided then.
  2. **The replay is two full-customer ticks started by the scheduler**, at the anchors 2020-09-16 (T4's week) and 2020-09-23 (the Kaggle week).
  3. **v2 gets a Cloud Run service of its own.** v1's demo (its state, job, service and scheduler job) is not touched.
  4. **v2's ticks and releases join the existing local MLflow view.**
  5. **Recovering a chain (R6, R12) after a release is withdrawn** was left open until before m3; the release manifest records every chain checkpoint's parent either way. **Decided the same day (the user's addition, below).**
  6. **Stage 6's cap is 20 USD; m0's is 1.5 USD.** The user raised the billing budget.
  7. **From m4**:
     - the user looked for a T4 SKU in the billing report on 2026-12-17 and found none. It is checked again on December's invoice, and the computed cost keeps its 8.91 USD;
     - the Colab runtime on the bill was the user's own;
     - no state is deleted: one retention rule for states and images is decided in stage 6 (the entry above).
- **The user's addition on point 5** (2026-12-17): **recovering a chain is built in its minimal form, with one drill in m3.**
  - **What is built**: a "withdrawn" mark on a release; the next tick continues each chain from the last checkpoint that is not withdrawn; the withdrawn week's update is made again from that parent.
  - **The drill** (the seventh) withdraws the update on T4 and makes it again from the checkpoint after T3. The result must equal the original checkpoint by the rule the chain's rehearsal used in v2-s5-m0.
  - **Catching up more than one missed week is designed, not built.**
- **The rules of stage 6** (the user's task):
  - **Nothing of the system changes**: no lock, feature or model setting. The pipeline calls the functions of stages 2–5; no value of the system is computed by new code.
  - **Frozen states are read, never written.** The pipeline has a state root of its own, and every drill a state of its own.
  - **The anchor is the only clock.**
  - **The monitoring rules and the publish checks are committed before the first tick** and not changed after a result.
  - **T is open.** T4's labels are read again only to close T4 inside the pipeline, through a door of stage 6's own, each read recorded first. Those numbers are a verification of the pipeline, not a new evaluation. Nothing is submitted to Kaggle.
  - **`infra/setup.sh` is changed only as a proposal in m0.** The advisor reads it and the user runs it. Every new resource, API, account and role is listed, with the least privilege that works.
  - **Every new package is listed for the user's approval before it is installed**: name, version, why, and in which environment.
- **m0's phase 1** writes the design, the drafts of the configs it names, the proposed change of `infra/setup.sh`, the list of packages and the trial's job plan. It creates no cloud resource and runs no job, then stops for the advisor's review. **Phase 2** (after the review, the user's run of `setup.sh` and the approval of the packages) runs the trial. If the orchestrator cannot do what the design needs, m0 stops and reports with the evidence.
- **Reason**: the user's task and decisions of 2026-12-17.

## 2026-12-17 v2-s6-m0: phase 1 approved; the advisor's answers to the eight questions; the two packages approved

- **Phase 1 is approved** (the advisor's review of 2026-12-17). It was committed in three commits (the decision log; the design, the draft configs and the trial's job plan; the proposed change of `infra/setup.sh`). **The trial waits for the user's run of `infra/setup.sh`.**
- **`infra/setup.sh`, section 11**: read by the advisor, no change needed. One correction outside it: the closing "Done" text named stage 3's count ("4 service accounts, 1 custom role") as if it were the whole. It now gives the totals: 7 service accounts and 4 custom roles (stage 3: 4 and 1; v2's jobs: 1 and 1; stage 6: 2 and 2). The correction went into the proposal's commit.
- **The two packages are approved by the user, as proposed**: `kfp` 2.18.3 and `google-cloud-pipeline-components` 2.23.1, with what they pull in, in the uv project `orchestration/` on the laptop only. Nothing changes in `.venv`, `.venv-tools` or any image. **By m1, CI gets a job of its own** that installs `orchestration/`'s environment and runs the compile test: the pipeline definition is production code, and CI should see it.
- **The answers to the eight questions** (`docs/mlops_v2.md` §21):
  1. **A week without labels**: R6 takes R12's label-free form on `tt_dot` (a Pearson correlation of at least 0.999, a mean absolute difference of at most 1.0e-3 of the mean absolute value). Also reported: bit equality of the remade checkpoint, and the share of customers whose R6 list is identical.
  2. **m1's close-only tick is wanted.** Both reads of T4's labels inside the pipeline (m1's close-only tick in buyers mode, m2's K tick) are a verification of the pipeline, through stage 6's door, each read recorded first, and **their numbers must equal the records**.
  3. **The pipeline's own retention**: m2 builds a command limited to the named folders of a closed week of a stage-6 state. It lists what it would delete and deletes nothing by default. **Before its first real deletion, the agent stops and asks the user, with the sizes.** `AGENTS.md`'s rule against deleting under `states/` is changed only for this command. The 12 old states and the registry's images stay for m3.
  4. **The same-week monitoring rules record and raise nothing in the replay**, as in v1.
  5. **The alert policies of stage 6** get a second proposal of `infra/setup.sh` in m3, read by the advisor and run by the user.
  6. **A permission the trial is refused** is added to the custom role that lacks it, as a new proposal of `infra/setup.sh` that the user runs. **After three such rounds, the agent stops and asks the user** whether the pipeline account gets the predefined role instead.
  7. **Submitting through the REST API with the operator's token is agreed.** The token is never printed, logged or written to a file, and the compiled pipeline stays outside the repository.
  8. **The trial's states are under `scratch/`**, and they are deleted only on the user's word, after their records are in `results/v2_s6_m0/`.
- **Reason**: the advisor's review and the user's approvals of 2026-12-17.

## 2026-12-17 v2-s6-m0: the trial's build approved; the image tags; the operator's token in two older commands; every custom job of a run in the report

- **The build of the trial is approved** (the advisor's review of 2026-12-17), in three commits: the review's answers; the trial's code (task code, pipeline definition, final config, tests, CI's job "orchestration"); the pipeline commands of `infra/operate.sh` and the records of pipeline runs.
- **The user's OK for this milestone's image tags**: `image-v2-s6-m0-<n>` may be pushed once ci has passed on its commit (`AGENTS.md` §12: the agent pushes `image-*` tags only with the user's OK for the milestone).
- **Two older lines of `infra/operate.sh`** (the advisor's addition; they predate stage 6):
  - `memory` put the operator's token in a curl header on the command line. It now hands the token to curl on its standard input as a config line, as `v2_rest`, `service-metric` and the BigQuery helper do.
  - `token` printed the operator's token. Nothing in the repository used it, so it is removed.
  - A test checks that every line of `operate.sh` that takes the operator's token hands it to curl on its standard input, and that no command prints it.
- **The trial's report, point 10**: it lists every custom job that exists for a run, whether or not a task of ours created it, with its machine type and times, so that a launcher machine shows up if there is one. `infra/operate.sh v2-pipeline-jobs <run>` lists every custom job of the region created while the run lasted, with no label filter; our tasks carry the labels `pipeline` and `task`. A launcher that does not run as a custom job would not be in that list; the report says so if the bill shows one.
- **The trial starts when the user says `infra/setup.sh` has run.**
- **Reason**: the advisor's review and the user's OK of 2026-12-17.

## 2026-12-17 v2-s6-m0: the trial's first run was refused before any task; a proposal of infra/setup.sh for Vertex AI's service agent

- **What ran**: ci passed at `4c5bef8` (after one fix commit: the two rule tests of `orchestration/` got the image branch the infra tests have, asserting that the image holds no `orchestration/`). The tag `image-v2-s6-m0-1` built the pipeline image `sha256:38ffb3c3e37114373c98f4de2c1344b90a8d906fe84fb43e7ea8f54b6c1e196d` and the GPU image `sha256:d69d3ed78ac5ea56d8e0cf731c47522804ef4073b5f47f7008076362d83e1a9b`. Run 1 (by hand, `fail=true`, `scratch/s6m0-trial-hand`) was created by the operator through the REST API.
- **What happened**: Vertex AI accepted the request (the operator's custom role holds what it needs), then ended the run `FAILED` before any task. Its error: "Failed to create pipeline job", because Vertex AI's service agent needs `roles/iam.serviceAccountTokenCreator` to get an access token for the pipeline account. No task ran and no custom job was created (`v2-pipeline-jobs` lists none). The run is recorded in `results/v2_s6_m0/jobs.csv` with the fee per run (0.03 USD), although a run that never started may not be charged it; the bill will say.
- **This is not a permission of our custom roles**: the refusal names a role for a Google-managed account. `docs/mlops_v2.md` §18 left such a grant to the user's decision. The rule of the advisor's answer 6 (three rounds, then the predefined role for the pipeline account) does not cover it, and the predefined role on the pipeline account would not supply it.
- **The proposal** (a new grant in section 11 of `infra/setup.sh`, for the advisor to read and the user to run): `roles/iam.serviceAccountTokenCreator` to Vertex AI's service agent, **on the pipeline account only**, not on the project. The service agent gets nothing else. `infra/teardown.sh` deletes the pipeline account, which removes the grant with it. `tests/unit/test_infra_rules.py` counts 36 grants and checks this one's scope.
- **Found on the way**: the refusal named the service agent by an address that holds the project number, and the mask of `infra/operate.sh` did not cover that form. The mask now also replaces the number in a Google service agent's address. The text was shown only on the laptop's terminal; nothing of it was written into the repository.
- **The trial stops here** until the user has run the grant; then run 1 is submitted again with the same arguments, on the same state, which no task has written.
- **Approved** (the advisor's review of 2026-12-17): the token-creator role for Vertex AI's service agent, on the pipeline account only. In the same commit, the two older comments of `infra/setup.sh` that said no Google-managed service agent gets a grant (the header's item 10 and section 10) now say that section 11 gives one, for pipeline runs only. The user runs `infra/setup.sh` again; then run 1 is submitted again.
- **The rule for later refusals** (the advisor's word of 2026-12-17): if a refusal again asks for a grant to a Google-managed service agent on one of our accounts, it is proposed the same way, as a grant on that one account in `infra/setup.sh`, and the trial stops for the review.

## 2026-12-17 v2-s6-m0: every bucket binding of infra/setup.sh and infra/teardown.sh names its condition

- **What happened**: the user's second run of `infra/setup.sh` stopped at an interactive prompt in section 10. Section 11 had added two conditional bindings to the v2 bucket, and the unconditional bucket bindings of section 10 did not say `--condition=None`, so gcloud asked for a condition. The user answered "None" each time.
- **The fix** (the user's instruction of 2026-12-17): every unconditional bucket binding passes `--condition=None`, as `project_role` already does for the project. That covers the two of section 10 and, by the same rule, the two on the bucket of stage 3. `infra/teardown.sh`'s three unconditional bucket removals get it too, because they would stop at the same prompt; its two removals of the conditional bindings keep `--all`. A test checks that every bucket binding of the two scripts names exactly one of `--condition=None`, `--condition-from-file` and `--all`.
- **Nothing else changes**: the grants are the same 36; only the way gcloud is told that a binding has no condition.
- **Then** run 1 of the trial was submitted again (with the same arguments, the same images and the same compiled spec, sha256 `782595626253b7c7ffb22cb197c7dcef62f40790b9d1db0f38a1000401ba3090`).

## 2026-12-17 v2-s6-m0: run 1 started its tasks; the C4 tasks need the boot disk hyperdisk-balanced; the trial stops for a commit

- **What ran**: run 1 again (`6957781667297624064`, by hand, `fail=true`, `scratch/s6m0-trial-hand`), with the service agent's grant in place. The run started. **The GPU task succeeded** as a custom job on `n1-standard-8` with a T4. Its JSON line reached Cloud Logging, and its `message` field shows as `jsonPayload`. The custom job carries our labels and two of Vertex AI's (`vertex-ai-pipelines-run-billing-id`, `vertex_pipelines`). Its scheduling reads `disableRetries: true`, although the custom-job component has no parameter for it.
- **The CPU task was refused** when its custom job was created: "The machine type 'c4-highcpu-16' requires the boot disk type to be 'hyperdisk-balanced'." The custom-job component always writes a disk spec, `pd-ssd` by default; `infra/operate.sh v2-submit` writes none, and Vertex AI picks the C4's disk there. With the failure policy "slow", the GPU task ran to its end after the refusal; every task that depended on `cpu` was not triggered, and the run ended `FAILED`.
- **Every custom job of the run** (`v2-pipeline-jobs`, no label filter): one, the GPU task's. No launcher machine appeared as a custom job.
- **The times of a custom job**: Vertex AI marked the GPU job "running" at 10:23:49, after the container had already written its JSON line at 10:23:39. So the job's start and end times are equal, and the cost computed from them (`jobs.csv`, start to end) is 0 USD. From creation to end it took 258 s, which at the price of `n1-standard-8` with a T4 is about 0.060 USD (derived: 258 / 3,600 × 0.8394977). The trial's cap check counts every job from creation to end, an upper bound. Spent so far by that count: 0.12 USD (two run fees and this job).
- **The fix** (code, so it waits for the user's commit, `AGENTS.md` §3.4):
  - the trial config names the boot disk per machine (`hyperdisk-balanced` for `c4-highcpu-16`, `pd-ssd` for `n1-standard-8`), and the definition passes it to the component; the compile test checks it;
  - every task's component is named after its task. Vertex AI names a run's task by its component, and the run's task list showed `plain`, `plain-2`;
  - the mask of `infra/operate.sh` also hides the project number in the text of a task's error ("project_number = N", "Project number: N"), with a test on made-up names. As before, the number appeared only on the laptop's terminal.
- **This is a change of the trial's config after a run**. It changes how the C4 tasks are created and nothing the trial measures, and it is recorded here. No image is built again: the task code is unchanged.
- **Next**: after the commit, run 1 is submitted again on the same state. The GPU task's marker exists there, so that task will find it and record "skipped", which is point 7 (resuming by the project's state) seen early. The other tasks run for the first time.

## 2026-12-17 v2-s6-m0: run 1 ran as designed; the tasks' boot disk is v2-submit's; the mask replaces the project number itself; the span of a short task's cost

- **The user's word of 2026-12-17**: the two commits as proposed, then run 1 again on the same state. Two additions: the pipeline's tasks get the boot disk that v2-submit's jobs got, so that their times and costs compare with stage 5's like for like; and the mask replaces the project number itself, not one pattern per form it was seen in. The report says which span the cost of a short task is computed from.
- **What ran**: run 1 (`3518579664358473728`, the third submission; by hand, `fail=true`, `scratch/s6m0-trial-hand`), at `b63ac32`, from 12:29:45 to 12:41:13 UTC. It ended `FAILED`, as designed:
  - `fail` failed on purpose ("the task fail fails on purpose (the run's fail=true)"), and `after-failure` ran after it;
  - `cpu`, `items`, `decide`, `branch-a` and the four loop items ran (`branch-b`'s condition was not triggered);
  - the loop ran at most 3 items at once: three started at 12:34:07, and the fourth at 12:37:23, one second after the first had ended;
  - `gpu` found its marker from the second submission and recorded "skipped".
- **Every custom job of the run** (`v2-pipeline-jobs`, no label filter): eleven, all ours (each carries the labels `pipeline` and `task`). No launcher machine appeared as a custom job.
- **The boot disk** (read back with `v2-describe <job> json`, the job's `diskSpec`): Vertex AI gave stage 5's C4 jobs `hyperdisk-balanced` of 100 GB (`7708637754178928640`) and its T4 jobs `pd-ssd` of 100 GB (`4232343726476754944`). Run 1's tasks had the same, read back from each of the eleven jobs: the type named by the config, and the size the custom-job component's default of 100 GB. The config now names the size too (`boot_disk_gb: 100`), the compile test checks both against the values read back, and `v2-pipeline-jobs` shows each job's boot disk (`docs/mlops_v2.md` §17.4).
- **The mask** now replaces the project's number itself wherever it stands as a number of its own; another number stays, also a run's or a job's id that holds the same digits. A command reads the number once, from the resource name of an enabled service (`g services list`), keeps it in its shell and never prints it; without it the command stops. The first try read it with `g projects describe`, which the operator cannot call (the Resource Manager API is not enabled in the project); that command stopped before it showed an answer, and gcloud's error (the project's names and number) reached only the laptop's terminal. On run 1's description the mask replaced 27 occurrences and left no 12-digit number. Tests on made-up names.
- **The wait** stopped once on a broken transfer (curl exit 18) when it read the ended run's description. A read through `v2_rest` (a GET) is now tried again up to 3 times; a write (a run, a schedule, a cancel, a delete) is never repeated, because it could act twice. A test checks both.
- **The times of a short task**: creation to start took 12–136 s for the C4 tasks and 193 s for the T4 task. Six of the seven short tasks logged their own line 0–8 s before Vertex AI's "Job is running" (`fail`, 1 s after it); start to end took 0–6 s for the tasks that only read or wrote a record and 85–110 s for the loop items (90 s of hold). The teardown ended 1.9–3.9 minutes after each job's end time.
- **Which span a short task's cost is computed from** (the user's question): **start to end**. That is the span the bill matched for v2's 381 jobs up to the close of stage 5 (their machine hours computed from start to end against the billed core hours: 1.000004 for C4, 0.999975 for N1, `results/v2_s5_m4/billing_hours.csv`), where provisioning and teardown were not billed as machine hours. A pipeline task's start comes a few seconds after its container's first line (up to 8 s in run 1; 10 s in the second submission, where the GPU job's start equalled its end), so start to end may undercount such a task by those seconds. `jobs.csv` keeps start to end, as for every v2 job; the cap check keeps creation to end, an upper bound. **The bill settles it**: every custom job of a run carries the run's billing label `vertex-ai-pipelines-run-billing-id`, so the bill of these days, read by that label, gives each run's billed machine hours against both spans.
- **Spent**: run 1's eleven tasks 0.0925 USD computed (start to end), 0.2764 USD from creation to end, and its fee 0.03 USD. The trial so far: 0.1825 USD on the computed basis, 0.4265 USD on the conservative one (creation to end and three fees), of m0's cap of 1.5 USD.
- **Next**: the changes are code, so they wait for the user's commit (`AGENTS.md` §3.4). Then run 2 (the same state, `fail=false`): its worst case, twice run 1's creation-to-end cost plus its fee (about 0.62 USD), keeps the conservative total under the cap.

## 2026-12-17 v2-s6-m0: run 2 resumed by the project's state; a schedule's cron; a task's id is a signed integer

- **The user's word of 2026-12-17** for the rest of m0: a fix that touches only the trial's code, config, tests, records or documents is committed and the trial continues without asking; the trial stops only for a change of `infra/setup.sh`, a refusal that needs a grant, the cap, or a result that changes the design in `docs/mlops_v2.md`. Every such fix is reported at the end.
- **Run 2** (`3251178436483350528`; by hand, `fail=false`, `scratch/s6m0-trial-hand`), at `fc6eef8`, from 13:57:59 to 14:14:02 UTC, ended `SUCCEEDED`:
  - `cpu`, `gpu`, `branch-a` and `after-failure` started, found their markers and recorded "skipped";
  - `items` read the loop's items again and output an empty list (every item has its marker), so the loop ran no item; `decide` output `a` again, and `branch-b`'s condition was not triggered;
  - `fail` ran for the first time with `fail=false` and succeeded;
  - seven custom jobs, all ours; no task was taken from a cache: each ran its own custom job. The run's own log says "Using system cache key" seven times; with caching off, the key is computed and not used;
  - its compiled spec has the sha256 of run 1's (`9ea83e45…`): naming the boot disk's size changed nothing in it.
- **Provisioning took longer in run 2**: `cpu` and `gpu` waited about 8 minutes before Vertex AI began to prepare them (created 13:58:02, preparing at 14:05:56 and 14:05:51); each then ran 2–4 s. Their 10.2 and 11.2 minutes from creation to end make run 2's conservative count 0.3729 USD, against 0.0044 USD computed from start to end.
- **The schedule's cron** (two fixes of the trial's code, `82c35c1`, `c131eec`): Vertex AI refused `TZ=UTC 30 14 17 12 *` and then `TZ=UTC 32 * * * *` with "Invalid cron schedule". Its reference documents the prefix `TZ=` with a name of the IANA database (its example: America/New_York), and nothing in it refuses these two. It took `33 * * * *`, with no prefix. An hourly cron fires exactly once in the schedule's window of 30 minutes either side of the moment, whatever its time zone, and the most runs is 1, so the schedule still starts one run. Which zone Vertex AI takes without a prefix is read from run 3's start time. A refused creation created nothing: the list of schedules was empty after each.
- **A task's id is a signed 64-bit integer**: the trial's records show that Vertex AI resolves `{{$.pipeline_task_uuid}}` for every task, to the task's id, not a UUID. 8 of the hand state's 19 attempts had a negative id (`-2279463577779699712`). The trial's code took a negative id as unresolved and gave the attempt a random key, so for those tasks a container started again would not have found its first start through `hmrec.job_once`. No container was started again (retries are disabled and a task does not restart), so nothing ran twice. **The fix** (`f2d177e`, trial code): a negative id gives the key `{unit}-n{digits}`, which neither a positive id nor a UUID can take; ci passed, and the tag `image-v2-s6-m0-2` builds the images again from that commit.
- **The first schedule of run 3 was deleted before it fired**: created for 14:33 UTC, deleted at 14:30:06, so that run 3 runs the fixed images and checks the key in the cloud. It started no run, and the list of schedules was empty afterwards. It cost nothing.
- **For m1**: the tick's tasks key `hmrec.job_once` by the task's id in this form; a schedule's cron has no time-zone prefix until a form with one is found that Vertex AI takes.
- **Spent**: run 2's seven tasks 0.0044 USD computed and its fee 0.03 USD. The trial so far: 0.2169 USD computed, 0.8295 USD on the conservative count, of m0's cap of 1.5 USD. Run 3's worst case, twice run 1's conservative cost plus its fee (0.5827 USD), brings the conservative total to 1.41 USD in the plan's worst case, under the cap.

## 2026-12-17 v2-s6-m0: run 3 by a schedule; the trial's report

- **The images of `image-v2-s6-m0-2`** (from `f2d177e`, after ci passed on it): the pipeline image `sha256:f68ce969becd1f35271dd38c2257f57d5cf9c3a624df44a8840d63cf5716e12f`, the GPU image `sha256:389500f94bdf98b69bb92de2c843cd10460ec9f813e3d0a5f8184f853e84bcbf`.
- **Run 3** (`trial-20261217065500553`; `fail=false`, `scratch/s6m0-trial-schedule`), at `d376313`: the schedule `8964179762792628224` (cron `55 * * * *`, a window of 30 minutes either side, at most 1 run and 1 at once) created it at 14:55:00 UTC, as the pipeline account, with the run's labels. It ended `SUCCEEDED` at 15:06:52. Eleven custom jobs, all ours; the loop ran at most 3 at once; the GPU task saw one Tesla T4.
  - **A cron without a time-zone prefix fires in UTC.** The run's name is the pipeline's and the moment in US Pacific time; its billing label and `{{$.pipeline_job_uuid}}` hold its number, `7330032323997466624`.
  - **The key of a negative task id holds**: all 11 task ids resolved, 6 of them negative, each with the key `{unit}-n{digits}`.
  - **The schedule** went to `COMPLETED` with one started run and started no second; it was deleted after the run, and the list of schedules was empty.
- **The trial's records**: the `trial/` and `jobs/` folders of both states (108 JSON files, 432 KB; `v2-download-records` skips the staging and failed folders) are copied into `results/v2_s6_m0/trial_records/`. The states are kept until the user's word (`docs/mlops_v2.md` §21, answer 8).
- **The report** (`docs/final_report.md` §10.1; `docs/mlops_v2.md` §17.6): every point of `docs/mlops_v2.md` §17.3 held, and none failed in a way the design needs, so the design needs no change and the fallback is not needed. **Not tested**: whether a fourth C4 job waits for the quota or fails; the trial's graph never had four at once.
- **Spent**: run 3's eleven tasks 0.0867 USD computed and its fee 0.03 USD. The trial: 30 custom jobs in 5 runs, 0.3336 USD computed (0.15 USD of it the runs' fees), 1.1496 USD counting each job from its creation, of m0's cap of 1.5 USD.
- **Next**: the branch stops for the review before it is merged (the user's word of 2026-12-17).

## 2026-12-18 v2-s6-m0 closes: merged; the trial's two states deleted

- **The review of v2-s6-m0 is done** (the user's word of 2026-12-18): its branch `v2-s6-m0-design` is merged into `main` by fast-forward at `5132df4`, with no tag, and `main` is pushed.
- **The trial's two states are deleted** (the user's word), with `infra/operate.sh v2-delete-scratch`, on 2026-12-18 at about 02:18 UTC, after their records were copied into `results/v2_s6_m0/trial_records/`:
  - **What was deleted** is listed object by object, before the deletion, with the new read-only command `infra/operate.sh v2-state-list` (a path relative to the state and its size): `results/v2_s6_m0/deleted_state_s6m0-trial-hand.csv` (85 objects, 25,391 bytes) and `results/v2_s6_m0/deleted_state_s6m0-trial-schedule.csv` (59 objects, 16,952 bytes). Each listing equals `v2-state-size` of its state.
  - **Every file was in `results/` but one**: of the hand state's 67 files, 66 are in `trial_records/`; the one that is not is `trial/.failed/fail-fail-1794886710107045888.json` (602 bytes), run 1's failed staging record, which `v2-download-records` skips by design. Its attempt record, which is copied, holds the same attempt's outcome and names it. The schedule state's 42 files are all copied. The other objects (18 and 17) are empty folder markers.
  - **After the deletion** `v2-state-size` gives 0 objects for both states.

## 2026-12-18 v2-s6-m1 starts: the tick as a pipeline, rehearsed in buyers mode on T4

- **The user's task of 2026-12-18**: m1 builds the tick's tasks (guard, the close half, the open half, decide, publish), each calling the functions of stages 2–5, with no value of the system computed by new code; the pipeline's own state, the bootstrap, the release manifest with its consistency checks, the pointer and publishing, and stage 6's door to T4's labels; the tick's pipeline definition in `orchestration/` with CI's compile test, and the commands of `infra/operate.sh` it needs, the "run after a failure" step built with the trial's workaround for kfp; `configs/v2/tick.yaml` and `configs/v2/tick_monitoring.yaml` in their final form, committed before the first tick and never changed after it. Monitoring in m1 writes its rows and structured lines; the alert policies, the service, the retention command and full-customer mode's run are m2's and m3's. **Nothing of the system changes** (`docs/mlops_v2.md` is the design).
- **Phase 1** runs no job and stops for the advisor's review with: the code, the tests, the final configs, `results/v2_s6_m1/job_plan.csv`, and a report of each task and the function of stages 2–5 it calls, the bootstrap, the label reads, the time plan (with each task's wait for a machine), the job plan against the cap, and what building it showed wrong or missing in the design.
- **Phase 2** (after the review): a probe of four small C4 tasks at once (does the fourth wait or fail); the T4 tick in buyers mode from the bootstrap, by hand, with R5's factors from the frozen T4 fit; a failure injected into one of its tasks and a second run that resumes without computing a finished task again; the close-only tick at the Kaggle week's anchor (T4 evaluated, its samples built, the two chains updated); every comparison of `docs/mlops_v2.md` §14.1 by its rule. **A rule that fails stops the milestone**: diagnose read-only from the first step that differs, tune nothing, run nothing again with other settings.
- **The user's decisions for m1** (recorded here first):
  1. **m1's cap is 3 USD.**
  2. **Image tags `image-v2-s6-m1-<n>`** may be pushed once ci has passed on their commit.
  3. **A fix that touches only stage 6's code, tests, records or documents** may be committed and the work continued without asking. **The work stops for**: a change of `infra/setup.sh`, a refusal that needs a grant, the cap, a failed acceptance rule, a change of the design in `docs/mlops_v2.md`, or anything that would touch a lock, a frozen config or a frozen state. Every such fix is reported at the end.
- **The branch** is `v2-s6-m1-tick`. Its first commit adds `v2-state-list`, which listed the trial's states before their deletion.

## 2026-12-18 v2-s6-m1: phase 1 built; what building it showed in the design

- **Built** (no job ran; for the advisor's review): the package `hmrec.tick_v2` (the tick's tasks, its state, the bootstrap, the inputs view, the release's checks and manifest, the pointer, the monitoring rows, the alert lines of the three new kinds, the probe), stage 6's door to T4's labels `hmrec.eval.s6_close_labels` (with the purpose `S6_CLOSE_LABELS_PURPOSE`), `scripts/v2_tick.py`, the pipelines `orchestration/tick.py` and `orchestration/probe.py` with their compile test, the commands of `infra/operate.sh` for them, the final forms of `configs/v2/tick.yaml` and `configs/v2/tick_monitoring.yaml`, `configs/v2/quota_probe.yaml`, and `results/v2_s6_m1/job_plan.csv` (38 custom jobs, 1.3290 USD realistic, 1.9334 USD worst, of m1's cap of 3 USD).
- **Every task calls the functions of stages 2–5 by import**, as stage 5's buyers path and its full-customer run call them; the code of stages 2–5 is not edited. Eight code-rule tests of stages 2–5 name the tick as a reuser, as they name stage 5's packages.
- **What building it showed in the design** (each is the advisor's to accept):
  1. **The layout of §6.1 cannot hold stage 5's outputs.** Stage 5's code runs on a state root that lies directly in `states/` (it resolves every other state as `state_root.parent.parent / key`, `hmrec.paths.RecallDiagnosisPaths.other_state_root`), so the outputs of an attempt cannot live in `weeks/<anchor>/a<n>/` of the pipeline's state. **As built**: the pipeline's state holds the pointer, the releases, the attempts and the task records (`weeks/<anchor>/a<n>/<unit>/task.json`) and the tables; each attempt's outputs are in a WORK STATE of their own next to it (`states/<pipeline>-<yyyymmdd>-a<n>`, stage 5's layout), and the bootstrap in `states/<pipeline>-boot`. A new attempt starts from nothing of an earlier one because it has a work state of its own. The service's IAM condition (objects below `states/s6`) covers them all.
  2. **The bootstrap needs the window's wide tables too.** The rankers' training reads `(wide part, sample part)` pairs (`hmrec.ranking.search_inputs.week_parts`); §6.2 names only the samples. The bootstrap copies the wide tables of V4, T1, T2 and T3 too: 6.54 GiB of about 7.4 GiB (`infra/operate.sh v2-state-list`, 2026-12-18). It is one job of its own before the first tick (`scripts/v2_tick.py --bootstrap`), not a task of every tick.
  3. **A model is trained by its own task and a shard is scored by another**, so stage 5's part functions that train and score in one call are split: o3-lgb trains S2-f1 with stage 5's `train` and commits the model; o5-shard's score step calls stage 5's `commit_target`, which finds the model committed and only scores. o4-dcn trains C and keeps `model.pt`; o6-dcn scores its shard with that model, as v2-s5-m2 scored K's shards (stage 5's `commit_target` of DCNv2 trains again when the scores are missing).
  4. **The degraded release's LightGBM order** is written by o5-shard into `final_test/top12-lightgbm-alone/<shard>` with stage 4's `order_by_score` (float64, as stage 5's writer): stage 5's `write_week` writes the five orders together and refuses a folder that exists, so o5 cannot write the LightGBM order into its folder.
  5. **A close-only tick** (m1's K tick) has no o8-publish: guard runs its close tasks only (`opens: no`), and it is done when every close task has its record. c3-samples is on the torch side (stage 3's week module, as v2-s5-m2's samples module was).
- **Also found**: kfp gives `ignore_upstream_failure()` only to a task whose inputs from upstream tasks have a default, so o7-decide's plan has the default "" (it runs inside guard's conditions, so the plan is always set). guard has four outputs: the plan, the shards still to run, whether the tick opens a week, whether there is a tick at all.
- **Not built in phase 1**: the comparisons of §14.1 (their rules are final in `configs/v2/tick.yaml`; their code is written before the first tick's result exists, as the first commit of phase 2); full-customer mode (o1-base and the shards of a full-customer tick, the serving form, the publish checks on it), the channels' recalls, the hit value and the cost flags: v2-s6-m2's.

## 2026-12-18 v2-s6-m1: phase 1 approved; three rules for phase 2

- **Phase 1 was approved by the advisor's review** (the user's word of 2026-12-18), and committed in four commits (`3532976`, `96b873c`, `9f5c130`, `2f6c9cf`). **The five points where the build differs from the design are agreed as built**: the work state of an attempt as a sibling state; the wide tables in the bootstrap; training and scoring as separate tasks, with DCNv2 scored from the saved model as in v2-s5-m2; the LightGBM-alone order in a folder of its own; no publish in a close-only tick. **The default `""` on o7-decide's plan input is agreed too.** `docs/mlops_v2.md` states each of them as built (§4.2, §6.1, §6.2, §10).
- **Three rules for phase 2** (the user's):
  1. **The comparisons of §14.1 are committed before the T4 tick is submitted**, not only before its result exists.
  2. **The injected failure is put inside `o5-shard`, after one of its middle steps.** It is the longest task, and it shows both kinds of resuming at once: the finished tasks skipped by their records, and the finished steps inside the failed task skipped by theirs. **As planned**: `fail_task=o5-shard:week`, which raises after the shard's candidates and its pre-ranking week (part C's and stage 4's steps, each recorded) and before its panel, wide table, LightGBM scores and LightGBM-alone order. The report says where it was put.
  3. **`loop.parallelism` of `configs/v2/tick.yaml` is set from the probe's answer before the T4 tick, and not changed after it.** If the fourth C4 job fails instead of waiting, it stays 3.

## 2026-12-18 v2-s6-m1: the comparisons of §14.1, committed before the T4 tick

- **Built** (the user's rule 1 of phase 2): `hmrec.tick_v2.compare` (plain) and `hmrec.tick_v2.compare_chains` (torch side), run by `scripts/v2_tick.py --compare t4|close|chains`, each part a v2 job of its own on the pipeline state, which writes `results/acceptance_<part>.csv` once (one row per compared item: its rule, what was measured, and `yes`, `no` or `reported`) and then ends with an error if a row failed. **Three parts, not the plan's two compare jobs**: `t4` runs right after the T4 tick (rows 1 and 6), so a failed rule there stops the milestone before the close-only tick is paid for; `close` (rows 2, 3, 4) and `chains` (row 5) run after the close-only tick. The plan's 13 compare minutes are kept as the estimate of the three.
- **How a folder is compared** (`configs/v2/tick.yaml`, `acceptance.t4_exact`, which names every compared folder; the file is changed before the first tick, as the rule allows): by its record's sha256 of every file; where one differs, a parquet part by its rows (exact but for the four float-sum columns, within 1.0e-6 relative, NaN where the other is NaN), an `.npy` array exactly, any other file (a model) not at all: it fails. A file that differs from its own record, or a missing output, raises before the table is written: that is a broken state, not a comparison.
- **Row 3 also holds c2-evaluate's union and panel sums** (the `stage_sum` rows) to `sums_if_inputs_differ` (1.0e-9): their inputs are row 1's table and panel, compared exactly. §14.1 does not list them; they are c2-evaluate's numbers, which the advisor's answer 2 says must equal the records.
- **Row 6** reads the attempt's rows of `results/tasks.csv` and its `.failed/` records (every unit done exactly once and only skipped after that; a failure injected; the unit that failed done in a later run), and o5-shard's step tables in the work state (`frozen_generation_T4.csv`, `prerank_generation_T4.csv`: every step recorded once).
- **Row 5** computes the remade checkpoints' vectors of K01's queries on the CPU with part C's and stage 3's own functions (as v2-s5-m2's shards computed the reference), from the close-only tick's own inputs; it reads no label.
- `tests/unit/test_r12_search_code_rules.py` names the tick as a reuser of R12's inference (as it names stages 3–5 and `hmrec.kaggle`).

## 2026-12-18 v2-s6-m1: the probe's answer; the loop's parallelism is 4

- **The probe ran** (run `2539117114149568512`, from `image-v2-s6-m1-1`: commit `2d56b62`, the pipeline image `sha256:55f9be5cccbd22417c6dbb8185c31d5c7c181cb6fd8af2eb8846e663e24bb94f`, the GPU image `sha256:8735a07d02c6e20387f10d205f9c2c203d86f0129f17c07de5c7983a310e2e16`): four C4 tasks in one loop at parallelism 4, each holding its machine 90 s, on `scratch/s6m1-probe`. The run SUCCEEDED in 413 s; the four jobs cost 0.0796 USD computed, and the run's fee 0.03 (`results/v2_s6_m1/jobs.csv`; plan 0.13).
- **The fourth C4 job waits; it does not fail.** All four were created at 04:16:21 UTC. Three ran from 04:18:15–04:18:30 to 04:19:39–04:20:07; the fourth (item p3) showed `JOB_STATE_PENDING`, then `JOB_STATE_QUEUED` while the three ran, then `JOB_STATE_PENDING` again, started at 04:21:34 after the three had ended, and succeeded (`results/v2_s6_m1/probe_states.csv`, the jobs' states read every 30 to 60 seconds). No error and no log line names the quota: the wait shows only as the state `QUEUED` and a start after the others' ends.
- **So `loop.parallelism` of `configs/v2/tick.yaml` is 4** (the user's rule 3 of phase 2; `docs/mlops_v2.md` §4.3: four iterations keep three CPU jobs and one GPU job busy). It is set before the T4 tick and not changed after it. For m2: four `o5-shard` jobs are created at once and the fourth waits for one of the three to end; any other C4 task of the tick that runs beside the loop waits the same way.

## 2026-12-18 v2-s6-m1: the T4 tick's first run failed before any task; the plan travels as base64url

- **The bootstrap ran** (job `7831411421559652352`, from `image-v2-s6-m1-1`): 247 objects, 7,985,535,489 bytes in `states/s6m1-rehearsal-boot`, each file checked by sha256 before and after its copy, the record `bootstrap.json` written last; 241 s, 0.0524 USD computed.
- **The second images** (`image-v2-s6-m1-2`, commit `5acb0e3`, after ci passed on it, so that the T4 tick's tasks run the commit its pipeline is compiled from): the pipeline image `sha256:1210a154c96d78704b7c42f83d2a1cefea9fb9669465ab4d972e50d9808dc76c`, the GPU image `sha256:a83bb48d127a534c1f73b5e36e760483598e6fd624a0e94241e6faa8c53bb239`.
- **The T4 tick's first run** (run `4387281811231735808`, `fail_task=o5-shard:week`) **failed before any task's work ran**: guard ran (7 s) and opened attempt 1; Vertex AI refused to create `c1-ingest`'s custom job ("Failed to parse the container spec json payload"). **The cause is the tick's code**: guard's plan was a JSON string, and the custom-job component puts a task's arguments into the JSON of the job's request without escaping them, so the plan's double quotes made the request unreadable. The trial's arguments held no quote, so the trial did not meet it. The run left only guard's records: `weeks/2020-09-16/a1/attempt.json`, a row of `results/ticks.csv` and guard's two `job_once` records; the work state `states/s6m1-rehearsal-20200916-a1` holds nothing. Cost: 0.0015 USD for guard and the run's fee of 0.03.
- **The fix** (stage 6's code only, committed under the user's standing word): the plan travels as base64url of its JSON (`hmrec.tick_v2.guard.encode_plan`, `decode_plan`; the characters A–Z, a–z, 0–9, "-", "_", "="), between guard and the tasks and between o5-shard and its step processes; a test checks that the argument holds no double quote and refuses one that does.
- **What the fix does not settle**: attempt 1 is open, and guard continues an open attempt only with the code it was opened with (`require_same_code`; the release's check `one_tick` holds the same rule). The fix is new code, so guard refuses attempt 1, and the design closes an attempt only by its publish, a refused publish or a withdrawal (`docs/mlops_v2.md` §6.3). **A way to close an attempt that new code replaces is a change of the design**: m1 stops here for the user's decision.

## 2026-12-18 v2-s6-m1: the supersede command (an addition to docs/mlops_v2.md §6.3)

- **The user's decision**, on the stop of the T4 tick's first run: build the supersede command recommended in the stop's report. It is an addition to the design (`docs/mlops_v2.md` §6.3), which closed an attempt only by its publish, a refused publish or a withdrawal, while guard continues an open attempt only with the code it was opened with.
- **Its rules** (the user's): it closes an open attempt by writing `superseded.json` into it once (the reason, the commit that opened the attempt, the commit that supersedes it, the time), as a recorded job; it refuses an attempt that has published (a release is withdrawn, never superseded); it changes and deletes nothing else, and the attempt's records and work state stay as the record (retention treats them like any other closed attempt's); guard treats a superseded attempt as closed, and the next run of that anchor opens the next attempt from nothing, so no output of a superseded attempt is ever reused; each use is a person's decision, like a withdrawal, and writes one line to the tick's monitoring record; a test for each rule.
- **As built**: `hmrec.tick_v2.supersede` (plain), `scripts/v2_tick.py --supersede <anchor> --attempt <n> --reason "..."`; guard's `superseded` and its use in `attempt_closed` and `tick_done` (a superseded close-only attempt does not make its tick done); the comparisons' `closed_attempt` skips a superseded attempt. The record also names the image digests and the units the attempt had finished; the monitoring line is a row of the pipeline state's `results/monitoring.csv` with the signal `attempt_superseded`, its value the attempt's number, and the reason in its source. Tests: `tests/unit/test_tick_v2_supersede.py` (written once with both commits; a published attempt refused; a closed, a missing attempt and an empty reason refused; nothing else changes but the record and one monitoring row; guard opens attempt 2 from nothing with the new code; the comparisons skip it).
- **`configs/v2/tick.yaml` is not changed**: the files that close an attempt (`refused.json`, `withdrawn.json`) are named in guard's code, not in the config, and `superseded.json` is named beside them. No tick has produced a result yet.
- **The user's word for its first use**: supersede attempt 1 of the T4 tick of `states/s6m1-rehearsal`, with the reason "its guard passed the plan as JSON, which broke the next task's job request; fixed in 1733cff".

## 2026-12-18 v2-s6-m1: attempt 1 superseded; attempt 2 failed on the shared tasks table; each try's row is a file of its own

- **The third images** (`image-v2-s6-m1-3`, commit `0815042`, after ci passed on it): the pipeline image `sha256:bbfdc9f101c6480db472ab5c8810adee56ccdeb75a6b7cf7d40352fe291c6ae3`, the GPU image `sha256:fd1744815b470d093db746573f7d5bc674867ae2c3668f550b2c505812252774`.
- **Attempt 1 of the T4 tick was superseded** (job `3950539995789393920`, the user's word, with the user's reason; 30 s, 0.0065 USD computed): `weeks/2020-09-16/a1/superseded.json` (817 bytes) and one row of `results/monitoring.csv` were written, nothing else.
- **Attempt 2's first run** (run `5315023334470057984`, `fail_task=o5-shard:week`) **failed before the open half, not on the injected failure.** guard opened attempt 2 with the new code; c1-ingest, c2-evaluate and c3-samples (nothing to close on the first tick) and c4-chain-r12 succeeded. **c4-chain-r6 finished its work and wrote its record `task.json`, then its row's append to the pipeline state's `results/tasks.csv` failed with `OSError: [Errno 116] Stale file handle`.** The four close tasks run side by side on four machines and appended to one CSV through the bucket's mount, which rewrites a whole object on each append: c4-chain-r12's row was written at 06:06:25 and c4-chain-r6's append failed at 06:06:26. No row was lost this time; two appends at once can lose one. Cost: 0.0389 USD computed for the six tasks and 0.03 for the run's fee.
- **The audit of every table a task writes**: only `results/tasks.csv` of the pipeline state is written by tasks that run side by side. Stage 5's writers the tick calls write tables of their part, chain or week (`files_c4-chain-r6.csv`, `chain_r6.csv`, `label_access_chain_r6.csv`, `wide_generation_<week>.csv`, ...); `ticks.csv` is guard's alone; the monitoring rows come from c2-evaluate, o8-publish and the supersede command, which never run side by side; `job_once` writes a file per key.
- **The fix** (stage 6's code only, committed under the user's standing word): **each try of a unit writes its row to a file of its own**, `results/tasks/<anchor>-a<n>.<try key>.<status>.csv`, created once, which no other task writes (`hmrec.tick_v2.records.write_task_row`; the comparisons read them all with `task_rows`). `results/tasks.csv` keeps the rows of attempts 1 and 2 and is not written again. A test runs three tries of two units and checks three files and no `tasks.csv`.
- **Attempt 2 is open with the code of `0815042`**, so the fix cannot continue it: superseding it is a person's decision. m1 stops here for the user's word.

## 2026-12-18 v2-s6-m1: attempt 2 superseded; one writer per object; v2-logs masked

- **The fourth images** (`image-v2-s6-m1-4`, commit `c68bf58`, after ci passed on it): the pipeline image `sha256:1451620b752a13532c81fbbcef99de1a9d86a48e221452067b48d56aeb40255a`, the GPU image `sha256:b98738053b75730fb4a9a3c53c38c5c178aa00595631d78cd08e809dda646926`.
- **Attempt 2 of the T4 tick was superseded** (the user's word, with the reason "its tasks appended their rows to one results/tasks.csv through the bucket's mount, and c4-chain-r6's append failed with a stale file handle; fixed in c68bf58"; job `5277905617212669952`, from the fourth image): `weeks/2020-09-16/a2/superseded.json` (977 bytes) and one row of `results/monitoring.csv` were written, nothing else. Vertex AI reports the job's start equal to its end (09:02:50 UTC), as it did once in m0, so `results/v2_s6_m1/jobs.csv` holds 0 s and 0.0000 USD computed from start to end; from its creation (09:00:33) to its end it took 137 s, 0.0298 USD, which the cap's conservative count uses.
- **The user's word for the rest of m1**: on `states/s6m1-rehearsal` only, when an attempt has failed on a bug of stage 6's own code and the fix is committed, the agent may supersede it without asking, at most three more times; each is recorded with its reason and reported at the end, and a fourth stops m1 for the review. On m2's pipeline state every supersede stays the user's decision (`AGENTS.md` §13).
- **The rule behind the fix of `c68bf58`** (the user's): **no two tasks that can run at the same time ever write the same object; what many tasks report is a file per writer, read by listing.** It is rule 8 of `docs/mlops_v2.md` §2 and is in `AGENTS.md` §13. **The tick was checked against it on paper for both modes** (`docs/mlops_v2.md` §6.6, the code of `c68bf58`): every object a task writes is the task's, the try's, the chain's, the part's or the week's own, and a shard is a week for stage 5's code, so m2's loop of 18 shards four at a time adds no shared object. Three tables have more than one writer, never at once: `results/ticks.csv` (`guard`, one run per state), `results/monitoring.csv` (`c2-evaluate`, then `o8-publish` after it; the supersede job, a person's, after the run has ended), and the pointer and releases (`o8-publish`; rollback and withdrawal, a person's). **Two things m2 builds** so that "one run per state" stays true: a run started by a schedule is created without `infra/operate.sh`'s check, so nothing else is run on the state while a schedule of it can fire; and `v2-submit` will refuse a job on a state while a pipeline run of that state has not ended (today it sees a task's job, not a run between two tasks).
- **`v2-logs` passes its output through the mask** (the user's word): it reads the project's number with `require_v2_pipeline` and sends both streams of `gcloud logging read` through `v2_mask`, as the pipeline commands do; `tests/unit/test_infra_rules.py` checks it. Its earlier output named the project's number once in the agent's terminal; nothing of it was copied anywhere.
- **Attempt 3's first run** was submitted from the fourth image with `fail_task=o5-shard:week` (run `9132668443596685312`): the failure is injected inside `o5-shard`, after its steps of the kinds `candidates` and `week` (stage 4's week steps: R12's vectors, R4's source, the lookups, the pre-ranking table, and the samples where the week has them) and before `panel`, `wide`, `lgb` and `lgb_order` (`hmrec.tick_v2.job_tasks.shard`, `inject_after(unit, "o5-shard", kind)`).

## 2026-12-18 v2-s6-m1: the T4 tick ran, failed where injected, resumed and published; the first T4 comparison stopped on a reading bug

- **Attempt 3's first run** (run `9132668443596685312`, from the fourth image, `fail_task=o5-shard:week`) ran guard, c1-c4, o1-o4 and o5-shard; **o5-shard failed on the injected failure** (`InjectedFailure: o5-shard fails on purpose after week`) after its 9 candidate steps and 4 week steps were committed, and before its panel. Its failed try is `weeks/2020-09-16/a3/.failed/o5-shard-t4.<try key>.json` with its row `results/tasks/…o5-shard-t4-….failed.csv`. o7-decide ran after the failure (`ignore_upstream_failure`), answered "stop", and o8-publish was not triggered. Twelve tasks, 0.3442 USD computed, and the run's fee 0.03 (`results/v2_s6_m1/jobs.csv`). The candidate steps found the query list and R5's factors that o1-base had placed from the bootstrap (m0's frozen T4 fit) and skipped them, as designed.
- **The resume** (run `6679895496540028928`, the same images, no injected failure) **SUCCEEDED**: every task that had finished in run 1 found its record and wrote a row with the status `skipped` (1 to 19 s each); o5-shard's step processes skipped its 13 finished steps by their records and computed the panel, the wide table and the LightGBM scores and order; o6-dcn, o7-decide (the blend) and o8-publish ran. Its compiled spec has the same sha256 as run 1's (`0056ef92…`), though `6252923` (documents only) had been committed between them. Fourteen tasks, 0.1684 USD computed, and the fee 0.03.
- **The rehearsal release `2020-09-16-a3`** (state `rehearsal`, the blend served) passed all ten checks of `results/release_checks.csv` (one tick, one configuration, the chains, R5's frozen fit, the models' window V4-T3, 68,984 queries of 68,984, the rows, the ranker, 36 files by sha256, no later release); the pointer moved once (`results/pointer_moves.csv`), and o8-publish wrote six same-week monitoring rows, none raised.
- **The first T4 comparison stopped before it wrote a row** (job `5547329946482900992`, 121 s, 0.0263 USD): the part of row 6 that counts o5-shard's steps read stage 2-5's step tables (`frozen_generation_T4.csv`, `prerank_generation_T4.csv`) with `hmrec.csv_records.read_rows`, which wants a table's whole header, and named only the two columns it needs (`run_id`, `step`); the tables have 18 and 19. The unit test had written the two columns only, so it passed. Row 1's part ran to its end before the stop. `job_once` refused the three restarts Vertex AI made of the container after the error.
- **The fix** (stage 6's code only, under the user's standing word; **no rule, tolerance or compared object changes**, and the acceptance table was not written): `hmrec.tick_v2.compare.step_table_rows` reads these two tables by the two columns, refusing a table that lacks one; the test writes the tables' real headers (stage 2-5's `GENERATION_COLUMNS`) and a new test refuses a table without `step`. Run on the downloaded tables, the check reads 11 steps, each recorded once, all by run 1's o5-shard. The other reads of the comparisons were checked: `final_eval_t.csv` (and the history table of c2-evaluate's signals, `results/v2_s5_m1/s5m1-eval/final_eval_t.csv`) have exactly the columns read, and the chains' rows are read by stage 5's own reader. The comparisons run from a fifth image with the fix; the close-only tick keeps the fourth, the code of the T4 tick.

## 2026-12-18 v2-s6-m1: the K tick's first attempt failed on the previous release's work state

- **A correction of the entry before this one**: stage 2-5's step tables `frozen_generation_T4.csv` and `prerank_generation_T4.csv` have 28 and 29 columns, not 18 and 19 (their downloaded headers).
- **The fifth images** (`image-v2-s6-m1-5`, commit `9a93913`, after ci passed on it): the pipeline image `sha256:151877416ff435cd411f982232cfdac3adbb695c3d920a8c4ab03615de591249`, the GPU image `sha256:0044f735b48b033545f594aca2d0193f3439ce45321395fc9b32394f2260c378`. No job ran from them: the fix below came first.
- **The close-only tick at K, attempt 1** (run `1468104827765522432`, from the fourth image, the T4 tick's code): guard opened attempt 1 (close-only) and c1-ingest wrote the tick's inputs; **c2-evaluate, c3-samples, c4-chain-r6 and c4-chain-r12 each stopped with `KeyError: 'work_state'`** while building their view, before stage 6's door was called: no label of T4 and no purchase was read (the work state `states/s6m1-rehearsal-20200923-a1` holds the inputs only, and no label-access table). Six tasks, 0.0449 USD computed, and the run's fee 0.03. **The cause is the tick's code**: `hmrec.tick_v2.job.tick_week` read the previous release's work state from its manifest, and the manifest's writer (`hmrec.tick_v2.publish.manifest_of`, `docs/mlops_v2.md` §8.1) names the release's files and checkpoints, not a work state. The unit tests' made-up manifests held a `work_state`, so they passed; the T4 tick was the state's first and had no previous release, so it did not meet it.
- **The fix** (stage 6's code only, under the user's standing word): the previous release's work state is read from the record of the release's attempt, `weeks/<anchor>/a<n>/attempt.json`, written once by guard, which names it (`hmrec.tick_v2.guard.release_work_state`, `hmrec.tick_v2.layout.release_attempt`). The published manifest of `2020-09-16-a3` is not touched. The tests' made-up release now holds its attempt's record and a manifest without a work state; a test reads the work state of a release, and another checks that the manifest's writer names none.
- **What follows, under the user's standing word**: attempt 1 of the K tick failed on a bug of stage 6's own code, so once the fix's image exists it is superseded (the first of the three the word allows), and attempt 2 runs from that image; the comparisons run from it too.

## 2026-12-18 v2-s6-m1: the rehearsal ran; every rule of docs/mlops_v2.md §14.1 holds

- **The sixth images** (`image-v2-s6-m1-6`, commit `34aca11`, after ci passed on it): the pipeline image `sha256:bea109631c24ea6780bb239832f12f1792e3a738c80f6cd4dfab56e47ba4429d`, the GPU image `sha256:0a3359e41a002dbf16a0d9fdbe5bdc13bdd89feed85812fa228a9bfcd7ec61db`. The comparisons, the supersede of the K tick's attempt 1 and its attempt 2 ran from them; the T4 tick's attempt 3 ran from the fourth images, as it was opened with them.
- **The order of the comparisons was kept**: the T4 comparison ran (from the sixth images) before the K tick read any label, so a failed rule there would have stopped m1 before T4's labels were read. The K tick's attempt 1 had run before it only because the first T4 comparison stopped on its reading bug; that attempt read no label.
- **The T4 comparison** (job `172002316239503360`; `results/v2_s6_m1/state_records/s6m1-rehearsal/results/acceptance_t4.csv`): **every row passed**. Row 1: the query list and 16 folders (R6's and R12's vectors, the six channels, the table at depth 800, the pre-ranker, the panel, the wide table, S2-f1's model and scores at 600 trees, the LightGBM Top-12, and the LightGBM-alone order against the LightGBM order) equal `states/s5m0-test` file by file by sha256. Row 6: 12 units, each as the rule says; o5-shard failed where injected and was then done; 9 units skipped by their records on the resume; o5-shard's 11 recorded steps each recorded once, all by run 1's o5-shard.
- **The K tick's attempt 1 was superseded** (job `3465259543754178560`; **the user's standing word, the first of the three it allows**; the reason "its close tasks read the previous release's work state from its manifest, which names none; fixed in 34aca11"): `weeks/2020-09-23/a1/superseded.json` and one monitoring row. The two other supersedes the word allowed were not used.
- **The close-only tick at K, attempt 2** (run `7525446326578839552`) **SUCCEEDED** in 529 s: guard, c1-ingest, c2-evaluate (T4 evaluated), c3-samples (T4's samples) and the two chains' updates on T4; the open half was not triggered. **The label reads, each recorded first** in the work state `states/s6m1-rehearsal-20200923-a2`: c2-evaluate and c3-samples read T4's label sets once each through stage 6's door, with `S6_CLOSE_LABELS_PURPOSE` (`label_access_c2-evaluate.csv`, `label_access_c3-samples.csv`); each chain read T4's purchases once for its update (`label_access_chain_r6.csv`, `label_access_chain_r12.csv`). Six tasks, 0.0794 USD computed, and the fee 0.03.
- **The close comparison** (job `3458504144313122816`; `acceptance_close.csv`): **every row passed**. Rows 2 and 3: the AP@12 sums and counts of the five orders on the three slices, and the union's and the panel's stage sums, equal `final_eval_t.csv` of `states/s5m1-eval` with relative difference 0.0 (the blend 3063.518943589679, LightGBM 3032.232650172098, DCNv2 2996.9649471211806 on all queries). Reported: C's T4 scores differ from `states/s5m0-test`'s by at most 5.245208740234375e-06, and the blend's Top-12 is identical, in order, for all 68,984 queries. Row 4: T4's two sample folders equal `states/s5m2-kaggle`'s by sha256.
- **The chains comparison** (job `1267925138062442496`; `acceptance_chains.csv`): **every row passed**. Each update has K's parent checkpoint and the same rows (R6 215,083 new and 215,083 replayed; R12 201,022 and 201,022); the checkpoints are not bit-equal (reported). On the panel of K01 (22,866,600 pairs), R6's dot products have correlation 0.9999999999999998 and mean absolute difference 0.0, and its K01 lists are identical for 76,222 queries; R12's have correlation 0.9999996476724395 and mean absolute difference 0.0001152 of the mean (the rule: at least 0.999, at most 0.001).
- **m1's jobs** (`results/v2_s6_m1/jobs.csv`): 57 custom jobs (49 pipeline tasks and 8 batch jobs) in 7 pipeline runs: 0.884 CPU hours and 0.258 GPU hours, **1.1176 USD computed** (0.21 of it the runs' fees), 2.5183 USD counting each job from its creation, of m1's cap of 3; the plan was 1.3290 realistic and 1.9334 worst. The small records of the three states are copied into `results/v2_s6_m1/state_records/`.

## 2026-12-19 v2-s6-m2 starts: the user's decisions and one acceptance rule corrected before any run

- **The advisor's review of v2-s6-m1 passed**: every number of the report was recomputed from `results/v2_s6_m1/` and agrees. m2 is built as `docs/mlops_v2.md` designs it (§7 to §13, §14.2, §16.1), with the changes below.
- **The user's decisions** (2026-12-19):
  1. Before the real ticks, the new full-customer code is run once at small size, on a state of its own ("the smoke").
  2. m2's cap is 14 USD computed (start to end, plus run fees); stage 6's cap stays 20. The conservative count is reported. The agent stops and asks before a job that would pass the cap.
  3. One stop, after phase 1.
  - [A] The smoke's second tick may read T4's labels once more: through stage 6's door, each read recorded first, as a verification of the pipeline. Nothing is selected from it.
  - [B] On the smoke's state only: an attempt that failed on a bug of stage 6's own code may be superseded without asking once the fix is committed, at most three times, each recorded; a fourth stops m2. On `states/s6m2-pipeline` every supersede is the user's decision.
- **One acceptance rule changed before any run** (the advisor's correction). `docs/mlops_v2.md` §14.2 asked for T4's MAP@12 within 1.0e-5 relative of `final_eval_t.csv` and also let up to 1% of buyers differ in their Top-12, because R5 is fitted again for every customer; the two do not agree. **The rule is now**: where every T4 buyer's Top-12 is identical for an order, its AP@12 sum must be within 1.0e-5 relative; where some differ, the 99% rule alone judges, and the difference of the sum is reported with the number of buyers that differ (`configs/v2/tick.yaml`, `acceptance_m2.map_relative`).
- **One schedule per tick** (the user's task): each with `max_runs` 1; a state's second schedule is created only after the comparisons of its first tick passed, so the scheduler starts both ticks and the order "compare, then read labels" holds; each schedule is deleted after its run. `configs/v2/tick.yaml` said one schedule with `max_runs` 2; it was changed (`replay.schedule`), before m2's first tick.

## 2026-12-19 v2-s6-m2: phase 1 built (no cloud job)

Phase 1 built full-customer mode, the release commands, the service, retention, one run per state, the comparisons of §14.2 and the smoke's plan. No cloud job ran; the registry's listing is phase 2's first read. **Every point where the build differs from `docs/mlops_v2.md`, for the advisor's review:**

1. **The closed week's buyers' view** (§7). §7 says `c3-samples` takes the buyers' rows from the shards "with the query id the buyers mode gives a query (`query_id_base` of the week plus `customer_idx`)". The buyers mode numbers a week's queries by their POSITION among the week's buyers sorted by `customer_idx` (`configs/queries.yaml`: base plus position), not by `customer_idx`. As built (`hmrec.tick_v2.buyers_view`): `c3-samples` of the closing tick reads the week's label sets through stage 6's door, takes the door's query list of buyers (base plus position), checks that every buyer is in the closed week's shards (else it stops: "a buyer is missing from the kept rows"), and MOVES the buyers' rows of every shard into the closing tick's work state as the closed week's buyers-mode folders, with the buyers-mode ids and the buyers mode's parts (chunks of the week's query chunk size): its query list, the six channels, the table at depth 800, the panel, the wide table and every Top-12 the release made. No value is computed: every row is a shard's row with another query id. The draws of the samples are seeded by `(seed, query_id)` (`hmrec.ranker.sampling.negative_orders`), so with the buyers-mode ids the samples are the buyers mode's. Then m1's buyers-mode close code runs on that view unchanged.
2. **`c2-evaluate` runs after `c3-samples`** (§4.3), in both modes: it evaluates the closed week on the buyers' view `c3-samples` moved (in buyers mode, on the previous release's work state as in m1). It still does not hold up the open half; the publish waits for it. The view is also what the next tick's rankers train on (T4's wide table and samples in the K tick's work state). `c3-samples`' time limit is 60 minutes (it reads the T4 week's shards, about 82 GiB derived in §13.1).
3. **The shards** (§5): `S01` … `S18` (the smoke's `S01` … `S05`), each a week of its own for stage 5's code with the phase `S` in its view of the fold manifest, its query list every customer of the shard with `query_id` = base plus `customer_idx`, the bases of v2-s5-m2 (T4 170,000,000, K 160,000,000; `configs/v2/tick.yaml`, `modes.full-customer`), so a shard's files compare with v2-s5-m2's by query. **v2-s5-m2's composition of the shard steps is written again in the tick** (`hmrec.tick_v2.shards_torch`, `steps_lgb.full_lgb_scores`): the tick may not import `hmrec.kaggle` (AGENTS.md §5); it computes nothing of its own. o1-base writes the week's query list of every customer, R5's ONE fit at the anchor, each shard's query list and its rows of the fit, and the shards' table `results/shards.csv` of the work state.
4. **o7-decide and o8-publish read every shard of the tick**, not the plan's shards. The plan names only the shards whose `o6-dcn` had not finished, so a resumed full-customer run would have checked only the shards it ran. This was a bug of m1's code that buyers mode, with one shard, could not show.
5. **The serving form lies in the pipeline state**, `releases/<id>/serving/` beside the manifest (§8.1 names no place), because the service mounts the pipeline state only. o8-publish builds it once (`hmrec.tick_v2.serving_form`: the served Top-12 of every shard by the original ids, the fallback list from the tick's own R1 candidates, as v1's builder) and loads it with the service's own loader (`hmrec.serving_release.load_checked_serving`) BEFORE the manifest is written; a form that does not load refuses the release.
6. **The service's loader is a bottom-layer module of its own**, `hmrec.serving_release` (the pointer, the manifest, the serving form, with every check), which the service (`hmrec.serving_v2`), o8-publish and the rollback all use, so the check and the service cannot disagree. §11 named only `hmrec.serving_set` and `hmrec.structured_logs` as the service's imports. The loader refuses a `published` release that does not serve the blend, and a degraded one that does not serve the LightGBM arm (§8.2, §10).
7. **The exact check of §7 is a job of its own**, `--compare check7`, after the K tick: on a check state `states/<pipeline>-check` it builds T4 in buyers mode from the T4 tick's own R5 factors (the buyers' rows of its one fit) and models with m1's buyers-mode steps, then T4's samples, and compares everything with the K tick's buyers' view value for value. **Its samples read T4's label sets through stage 6's door as a third caller, `c3-check`, which the door now accepts for v2-s6-m2 only**, each read recorded first. §7 designed the check, and its samples need the labels; the door's callers were `c2-evaluate` and `c3-samples` only. **This is for the advisor's decision.**
8. **Withdrawing the only servable release is refused** (§9.3 says the withdrawal first rolls back to the latest earlier servable release; with none, the service would have nothing to answer from, and a person decides).
9. **Retention** (§13.1, `hmrec.tick_v2.retention`, `scripts/v2_tick.py --retention <anchor> [--delete]`, a job on the pipeline state): the named folders of every shard of a closed week's work state (`search/<shard>/…`: the channels, R6's vectors and R5's rows of the shard; `prerank/<shard>/…`: R12's vectors, R4's source, the lookups, the table; the panel; the wide table; the two arms' scores), each with its record. It refuses a state that is not a stage-6 pipeline state of the config, a week without a published release, and a week whose next tick has not finished `c2-evaluate` and `c3-samples`. It lists by default (one table per run, `results/retention_<anchor>.<run>.csv`, no row of which names a customer); it deletes only with `--delete`, which the agent passes only after the user's word.
10. **One run per state** (§6.6): `v2-submit` refuses a job on a state while a pipeline run of that state has not ended, or while an ACTIVE schedule of the state can still start one (a scheduled run is created by Vertex AI without `infra/operate.sh`'s checks).
11. **The consistency checks of a full-customer release** (§8.3): check 4 holds because every shard's R5 rows name the sha256 of the fit's record; check 6 (`partition`) compares the shards' query lists, in order, with the week's; a new publish check `week_after` holds §9.1's rule that the release is the week after the latest earlier release that is not withdrawn. The manifest holds §8.1's fields as built (the shards' customer ranges and Top-12 records, the training windows' samples by key and record sha256, each chain's update record and parent release, the serving form, the monitoring counts, the models' records). A state whose releases are not served (the smoke) makes rehearsal releases, which the rollback may target only within that state.
12. **Not built in phase 1, for the advisor's decision**: the same-week signals that need a full-customer week (the popularity share, the new articles' share, the customers without history, each channel's rows per query, the wide columns' missing rate and mean), the channels' recall at their quotas, the hit value and the cost flags. In the replay the same-week rules record and raise nothing (§12.3), and the labelled ones have their history only for the orders and stages m1 already writes. o8-publish writes the signals m1 built (queries, candidates per query, distinct articles, the two score means, the arms' agreement), now over every shard.

**The smoke** (the user's decision 1): `states/s6m2-smoke`, full-customer mode with the SAME code as the pipeline; only its customer list (T4's 68,984 buyers, stage 5 m0's frozen T4 query list read as a file) and its shards (5 of 13,797, the last 13,796) differ, and its releases are rehearsals. Its plan is in `results/v2_s6_m2/job_plan.csv`: about 53 jobs, 2.38 USD realistic and 3.54 USD worst, above the 2 USD the user named; the floor is set by the four trainings of each tick, which train on the whole window whatever the customer list, and by T4's 68,984 buyers, every one of whom `c3-samples` must find in the shards.

**m2's plan**: 157 jobs, 11.77 USD realistic and 17.60 USD worst (1.5 times), against the cap of 14 USD; the agent stops before a job that would pass the cap.

## 2026-12-19 v2-s6-m2: phase 1 approved; the user's decisions C to E; the signals of point 12 are built before the smoke

- **Phase 1 is approved** (the advisor recomputed the plan from `results/v2_s6_m2/job_plan.csv` and read the entry "v2-s6-m2: phase 1 built"); **the twelve points are agreed as built**. The six commits were made (`ff8cbdd` … `68173e1`).
- **The user's decisions** (2026-12-19):
  - [C] `c3-check` may read T4's label sets through stage 6's door, once on the smoke's check state and once on the pipeline's, each read recorded first. It builds samples and compares them; it computes no metric.
  - [D] **m2's cap is 16 USD computed** (it was 14); stage 6's cap stays 20. The agent stops before a job that would pass it.
  - [E] `.venv-tools` may be removed and rebuilt with `make setup-tools`; no new package. It was rebuilt on 2026-12-19 (its scripts named the repository's old folder).
- **The answers to the four questions**: the door's third caller, yes, by [C]. **The signals of point 12 are built now, before the smoke, so the smoke runs them**: the same-week signals of `docs/mlops_v2.md` §12.1 (the popularity share, the new articles' share, the customers without history, each channel's rows per query, the wide columns' missing rate and mean); in `c2-evaluate` the channels' recall at their locked quotas and the hit value; the cost flags and the `tick_cost` alert line. Where the tick already writes the numbers (the wide tables' stats, the generation tables, the Top-12s), their records are aggregated and no shard's table is read again. A signal without four weeks of history records and raises nothing (§12.3); the report lists each signal's history. **The smoke runs whole, as planned**; its comparisons and its check are judged by the same rules as the real ticks', and a failed rule on the smoke stops m2 before the real ticks. The cap is 16 USD.
- **One addition to the smoke** (the user's): point 4 (o7-decide and o8-publish read only the plan's shards after a resume) was a bug one shard could not show, and no cloud run has resumed a tick with several shards. So **the smoke's T4 tick gets one failure injected inside one middle shard's o5-shard** while the other shards go on, then a resume by a hand run of the same images; the resume must compute no finished task or step again, and o7-decide and o8-publish must read all five shards. As built: `fail_task` may name one shard's unit (`o5-shard-s03:week`; `hmrec.tick_v2.task.inject_after`), and `configs/v2/tick.yaml` allows an injection on `s6m2-smoke` as well as `s6m1-rehearsal`, never on the pipeline's state. Its cost is added to the plan: two rows of the resume run, 0.18 USD realistic; the smoke is now 67 jobs, 2.56 USD realistic and 3.80 worst, and m2 171 jobs, 11.96 and 17.86.
- **Left for m3**: the torch-side suite's 2 min 18 s.

## 2026-12-19 v2-s6-m2: the signals of point 12 built, before the smoke

- **As the user answered** (question 2 of phase 1's review), built and tested before the smoke so the smoke runs them (`docs/mlops_v2.md` §12.1, the table "As built in m2"): o8-publish's same-week signals of a full-customer week (`hmrec.tick_v2.signals`: candidates per query and each channel's rows per query from the shards' generation tables; each wide column's missing rate and mean from the shards' wide statistics; S2-f1's and C's score means from their score folders' records, which the tick's scorers now write with the scores' sum and rows; the popularity share, the new articles' share and the customers without history from the served Top-12 and the tick's own transactions); in `c2-evaluate` each locked channel's recall at its quota on the three slices and the hit value of the served order; the cost flags of the attempt's tasks and the alert line `tick_cost`. No shard's table is read again for them. m1's own `candidates_per_query_800`, which read every shard's table, now comes from the generation tables in both modes.
- **The hit value reads the closed week's purchase values through stage 6's door** (`hmrec.eval.s6_close_labels.load_close_purchase_values`): the same refusals as the label sets, `c2-evaluate` only, recorded first in `label_access_c2-evaluate.csv` with `S6_CLOSE_LABELS_PURPOSE`; the values come from `hmrec.data.queries.label_week_purchase_values`, the one other reader of the label week. It is recorded only.
- **The numbers the configs state in words** were written into them before m2's first tick: `configs/v2/tick_monitoring.yaml`, `same_week.popularity` (7 days, 100 articles, as its signal's text says); `configs/v2/tick.yaml`, `plan.lists` (each task's realistic minutes and each tick's realistic and worst cost by customer list and week, from `results/v2_s6_m2/job_plan.csv`). No rule or threshold changed.
- **History**: no signal of this entry has four earlier weeks of the same population and definition in the replay (two full-customer weeks; stage 5's evaluation holds orders and stages only), so each records and raises nothing (§12.3); the cost flags are judged against the plan, not a history.

## 2026-12-19 v2-s6-m2: the smoke ran; one rule failed (full-k) and the check of §7 stopped on a bug: m2 stops before the real ticks

- **The images** (`image-v2-s6-m2-1`, commit `3420be3`, after ci passed on it): the pipeline image `sha256:5141b373b250f3a22c4f7974d1fa8ce241f786d000578718db037a862a8b5234`, the GPU image `sha256:b1d4a99052439d89ed041c9c0e9a01e06ca4088b98006a06689501b2b9d8e161`, the service of v2's image `sha256:897d0f2e31cd6a243e1aa8422bcee9cf49d0709ae205ad1e4938def3b015829a`. The bootstrap `states/s6m2-smoke-boot` (job `4644393405567205376`): 242 s, after 10.5 minutes of waiting for its machine.
- **The smoke's T4 tick, started by its schedule** (schedule `4973286805500592128`, one run at 16:23 UTC, then COMPLETED; run `tick-20261218082300484`, `fail_task=o5-shard-s03:week`): `o5-shard-s03` failed on purpose after its 9 candidate steps and 4 table steps were committed; S01, S02, S04 and S05 finished `o5-shard` and `o6-dcn`; `o7-decide` ran after the failure and the publish was not triggered; the run ended FAILED, as designed. **The resume** (run `6450035993683689472`, by hand, the same images; its compiled spec has the same sha256 as the scheduled run's, `27624cc4…`): guard "continues attempt 1"; the nine finished units skipped by their records; `o5-shard-s03` (149 s) skipped its 13 finished steps (each recorded once, by run 1's try); `o6-dcn-s03`, `o7-decide` and `o8-publish` ran. **o8-publish read all five shards**: the rehearsal release `2020-09-16-a1` passed its 13 checks (`partition`: 5 shards hold 68,984 customers; 46 files; the serving form of 68,984 customers loads), and o8 wrote 181 monitoring rows, none raised (the computed cost so far 0.677 USD, under the plan's realistic 0.8296).
- **full-t4 on the smoke: every row passed** (`acceptance_full-t4.csv`): R5's list kept 5,693,200 of stage 5 m0's 5,693,200 T4 pairs; the pre-ranker's and S2-f1's files are sha256-equal to m0's; the LightGBM and the blend Top-12 are identical for all 68,984 buyers.
- **The smoke's K tick, started by its schedule** (schedule `5056603398606946304`, created after full-t4 passed, one run at 17:44 UTC; run `tick-20261218094400547`): SUCCEEDED in 50 minutes; `c3-samples` moved the buyers' rows of the five shards in 8.5 minutes, then `c2-evaluate`. **The label reads, each recorded first** in the K tick's work state: `c2-evaluate` twice (T4's label sets, and the purchase values of the hit value), `c3-samples` once (both through stage 6's door), each chain once (T4's purchases). The rehearsal release `2020-09-23-a1` passed its 13 checks and the pointer names it. **The sharded T4 week, closed through the buyers' view, gives AP@12 sums equal to `final_eval_t.csv` for all five orders** (relative difference 0.0; the blend 3063.518943589679 over 68,984 queries); each channel's recall and the hit value (729.2549 for the blend) are recorded.
- **full-close: every row passed**: the five orders' sums (DCNv2's Top-12 differ for 2 buyers, the 99% rule; the sum's relative difference 0.0); T4's samples equal `samples-T4` of `states/s5m2-kaggle` row for row (2,916,257 and 20,695,200 rows); so K's pre-ranker and S2-f1 were held exact, and both are sha256-equal to v2-s5-m2's. **full-chains passed** (the label-free rule on K01's panel). **The question of m1 is answered**: R6's updated checkpoint differs from v2-s5-m2's by sha256 while all 19 of its tensors are equal (largest difference 0.0): the file holds more than the model's tensors. R12's update has 0 of 18 tensors equal (largest difference 0.0034). **releases passed.**
- **full-k FAILED its rule**: the smoke's K Top-12, against the submitted files' Top-12 for the same 68,984 customers: LightGBM 67,733 identical (0.98187), the blend 67,856 (0.98365), below 0.99. **Diagnosed read-only, from the records**: everything K's models are trained from equals v2-s5-m2's (the samples, both models); the chains' parents and rows are v2-s5-m2's, and R6's update has equal tensors, but **R12's update does not** (a training on the T4, not bit for bit, as §9.4 says), and R12's dot product is a feature of the pre-ranker (G4) and of the ranker; R5 is fitted again at K's anchor (the fit reads every customer's history whatever the list; implicit's ALS on several threads is not bit-reproducible on Linux, §7). The 99% rule is v2-s5-m2's rehearsal rule, which compared files made from m0's frozen models and chains; at K the chains are updated again, which the rule did not foresee. Which step first differs per customer is not in any record; a read-only job would name it. **The same rule applies to the pipeline's K tick.**
- **The check of §7 stopped on a bug of stage 6's code before it compared anything** (job `9007325913326551040`): its buyers-mode build of T4 on `states/s6m2-smoke-check` (the candidates, the table, the panel, the wide table) was committed; then its samples step read T4's label sets through stage 6's door on a view of the T4 tick's inputs (every row before T4's anchor), which hold no purchase of T4, and stopped ("the closed week's query list is not the week's buyers"). **The read was recorded first** (`label_access_c3-check.csv`, 18:48:26 UTC): the one read the user's decision C allows on the smoke's check state is used. **The fix** (`hmrec.tick_v2.check7`, with a test): the samples' view takes the K tick's inputs (T4's purchases lie before K's anchor); the week's steps keep the T4 tick's. Running the check again reads T4's labels a second time on the smoke's check state: the user's word.
- **By the user's rule, a failed rule on the smoke stops m2 before the real ticks.** Nothing was tuned or run again. Not run yet on the smoke: the retention listing and the rollback. m2's cost so far: 66 rows of `results/v2_s6_m2/jobs.csv`, 1.9305 USD computed (3.5691 counting each job from its creation) of the cap of 16; the small records of the smoke's four states are in `results/v2_s6_m2/state_records/`.

## 2026-12-19 v2-s6-m2: the rule of full-k replaced (the advisor's correction, after the smoke's result and before any real tick); the user's decision F

- **The advisor's review of the smoke** recomputed the numbers from `results/v2_s6_m2/` (63 custom jobs and 3 runs, 1.9305 USD computed, 3.5691 from creation; full-k 67,733 and 67,856 of 68,984) and found the stop right.
- **The user's decision F** (2026-12-19): `c3-check` may read T4's label sets once more on the smoke's check state, recorded first. Its first read returned no label: the view ended before T4's purchases.
- **The rule of full-k is replaced**: the advisor's correction, made AFTER the smoke's result and before any real tick. **The smoke's failed row stays recorded as failed under the old rule** (`acceptance_full-k.csv` of `states/s6m2-smoke`). The reason: the 99% rule came from v2-s5-m2's rehearsal, where the chains were frozen; at K, R12 is updated again on a GPU and R5 is fitted again, so two runs of one week cannot give the same lists, and a share of identical lists has no source for its threshold. The new rule (`configs/v2/tick.yaml`, `acceptance_m2.full_k`; `docs/mlops_v2.md` §14.2; the part `full-k2`, `hmrec.tick_v2.compare_k`) separates what must be exact from what the two trainings may move:
  1. exact, for every compared customer: the lists of R1, R2, R3, R6 and R7; and, on the rows both runs hold, every column of the table at depth 800 and of the wide table that is not derived from R12 or R5 (the four float-sum columns within 1.0e-6 relative, as in every stage-5 comparison: their sums run over another chunk of customers);
  2. R5's fit at K: the pairs kept of v2-s5-m2's K list, at least 0.9999 (the T4 row's rule);
  3. the derived columns, on the rows both hold: a correlation of at least 0.999 and a mean absolute difference of at most 1.0e-3 of the mean absolute value (the chain rule's thresholds; for R5's columns they have no source of their own);
  4. reported, not judged, for both arms: the share of identical ordered Top-12, the share identical as sets, the mean number of shared articles, the rows only one run holds, and, for the customers whose lists differ, the first step that differs.
  A difference under point 1 is not explained by the two trainings: it stops m2 as a bug.
- **The derived columns, and how they were found**: by reading every column's definition in `configs/v2/preranking_columns.yaml` (the table at depth 800) and `configs/v2/ranking_columns.yaml` (the wide table). A column is derived when its definition names R5's list or factors (`wals_rank`, `wals_score`, `wals_dot`), R12's vectors (`seq_dot`), an aggregate over the six locked channels, which include R5 (`n_channels`, `best_rank`, `rrf_score`, and the table's `depth`: the shallowest depth whose quotas hold the pair), or the pre-ranker's output (`prerank_score`, `prerank_rank`: its locked columns, `configs/v2/prerank.lock.yaml`, hold `wals_dot` and `seq_dot`). Every other column comes from the history, R1-R3, R6, R7, R4, R8, R10 or R11, whose inputs are the same in both runs (R6's updated tensors are equal, `acceptance_full-chains.csv`).
- **Where it runs**: on the smoke, points 1 to 3 on the smoke's customers that lie in K01's range, against K01 of `states/s5m2-kaggle`; on the pipeline's K tick, on S01 against K01 (the same customers). Point 4's Top-12 statistics on every customer of the state. **The cheaper form proposed for point 4's first step that differs**: it is found on the compared customers only (points 1 to 3 read every step's rows of those customers: R5's list, the table, the panel, the wide table, both arms' scores), not on every customer, which would read every shard's tables of both runs again (about 82 GiB a run, `docs/mlops_v2.md` §13.1). The compared customers are read in batches of 5,000, so no process holds a shard's whole table.
- **The order now**: the rule and the comparison's code are committed with tests before running; on the smoke, the new full-k, the fixed check of §7 (by F), the retention listing, the rollback and back; if every rule holds, the real ticks without another stop, from the digests of `image-v2-s6-m2-1`. The comparisons and the check may run from a newer image if the diff since `3420be3` touches only the comparison and check modules, their tests, the acceptance part of the config and documents.

## 2026-12-19 v2-s6-m2: the smoke's second part (the new rule of full-k, the check of §7 again, retention, the rollback): every rule holds

- **Where they ran**: the comparison `full-k2` and the second try of the check of §7 from `image-v2-s6-m2-2` (`363b04f`; pipeline digest `sha256:df6dffd8dde0505c283f984be577eb73786fcc4c4db4301ab20d11960e35524a`); the retention listing, the rollbacks and the pipeline's bootstrap from `image-v2-s6-m2-1` (`3420be3`), the digests of the smoke's ticks. **The code changed since `3420be3`** is only the comparison and check modules (`src/hmrec/tick_v2/check7.py`, `compare.py`, `compare_full.py`, `compare_k.py`), their tests (`tests/unit/test_tick_v2_check7.py`, `test_tick_v2_compare_k.py`, `test_tick_v2_code_rules.py`), the acceptance part of `configs/v2/tick.yaml` (its one hunk is inside `acceptance_m2`), documents and records. So the real ticks run from `image-v2-s6-m2-1`'s digests, as the smoke's did, and the comparisons and the check from `image-v2-s6-m2-2`.
- **`full-k2`** (job `3939571267790700544`, 151 s, 0.0328 USD; `acceptance_full-k2.csv` of `states/s6m2-smoke`): every judged row passes.
  - Point 1 on the 3,829 smoke customers that lie in K01's range: the lists of R1, R2, R3, R6 and R7 differ for 0 customers; no column of the table at depth 800 or of the wide table that is not derived from R12 or R5 differs.
  - Point 2: R5 kept 382,900 of v2-s5-m2's 382,900 pairs (1.0).
  - Point 3: `depth`, `wals_rank`, `wals_score`, `wals_dot`, `n_channels`, `best_rank` and `rrf_score` have a correlation of 1.0 and a mean absolute difference of 0.0 in both tables, so R5's fit at K gave the same pairs and values on these customers. What moved is R12's update: `seq_dot` 0.9999998291 and 1.164e-4 of the mean (table), 0.9999997292 and 1.024e-4 (wide); `prerank_score` 0.9999881405 and 4.914e-4; `prerank_rank` 0.9999494397 and 8.071e-4.
  - Point 4 (reported): LightGBM 67,733 of 68,984 Top-12 identical in order (0.98187), 68,743 as sets (0.99651), 11.99651 shared articles on average; the blend 67,856 (0.98365), 68,763 (0.99680), 11.99680. Of the compared customers, 73 (LightGBM) and 63 (blend) differ, and for every one of them the first step that differs is the table's derived columns (`seq_dot`). The table holds no row only one run holds; the wide table holds 404 rows of each run that the other does not (the panel's top-300 cut, moved by `prerank_score`).
  - **The old rule's row stays failed** in `acceptance_full-k.csv`.
- **The check of §7, its second try by the user's decision F** (job `8550694336264667136`, 302 s, 0.0656 USD): the read of T4's label sets was recorded first (2026-12-19T03:13:35, the second row of `label_access_c3-check.csv` of `states/s6m2-smoke-check`; the first row, 2026-12-18T18:48:26, is the read that returned no label). All 12 rows of `acceptance_check7.csv` pass: the query list's sha256 is equal; the six channels, the table, the panel, the wide table and both sample folders are exact, with 0 float sums not bit-equal.
- **The retention listing** of the closed T4 week (job `2462285036896911360`, 212 s, 0.0461 USD): 355 files, 5,562,911,177 bytes of the five shards, every one `listed`, nothing deleted (`retention_2020-09-16.*.csv`). By kind: search 180 files (1,052,411,925 bytes), prerank 95 (2,536,620,625), panel 20 (108,752,937), wide 20 (1,584,975,474), lgb_scores 20 (182,262,636), dcn_scores 20 (97,887,580).
- **The rollback and back**: `--to previous` (job `2093095420568797184`, 31 s, 0.0067 USD) moved the pointer to `2020-09-16-a1` (manifest `cbb07f11…`), and `--to next` (job `5786047115012603904`, 30 s, 0.0065 USD) back to `2020-09-23-a1` (`e936ab41…`); two rows of `pointer_moves.csv`, both releases rehearsal releases.
- **The pipeline's bootstrap** (`states/s6m2-pipeline`; job `5799557913894715392`, 271 s, 0.0589 USD).
- **Spend so far**: 72 rows of `results/v2_s6_m2/jobs.csv`, 2.1472 USD computed (3.8834 counted from each job's creation) of m2's cap of 16. The plan's real parts left: 9.34 USD realistic, 13.98 worst.
- **Next, without another stop** (the order of 2026-12-19): the real T4 tick, started by its schedule, then `full-t4`.

## 2026-12-19 v2-s6-m2: the real T4 tick and full-t4 passed; the K tick's first run stopped on c3-samples' time limit: m2 stops for the user

- **The real T4 tick** (run `tick-20261218192600520` on `states/s6m2-pipeline`, started by its schedule `464620628549304320` at 03:26 UTC, from the digests of `image-v2-s6-m2-1`; no failure injected): **SUCCEEDED** in 2 h 9 min (03:26:01–05:35:06 UTC), 48 tasks and the run's fee, 4.1443 USD computed (the plan's 4.1216 realistic). The release `2020-09-16-a1` was published (state `published`, manifest `cdcb75d3…`): its 13 checks passed (`release_checks.csv`: 18 shards hold 1,371,980 customers, the week's list 1,371,980; 618 files, none differing; the serving form loads). The pointer moved once. o8-publish wrote 207 monitoring rows (161 of the same week, 46 of cost), each with 0 weeks of history, none raised (§12.3). The schedule was deleted after its run.
- **full-t4** (job `2563791950373191680`, image `-2`, 90 s, 0.0196 USD): **every row passes**: R5 5,693,200 of 5,693,200 pairs kept; the pre-ranker's and S2-f1's models of T4 equal by sha256; the LightGBM Top-12 identical for 68,984 of 68,984 buyers, the blend's for 68,983 of 68,984.
- **The K tick's first run** (run `tick-20261218215100613`, started by its schedule `8712963346078367744` at 05:51 UTC, the same digests and the same compiled spec, sha256 `4884187…`): **FAILED** at 06:57. guard, c1-ingest and both chains succeeded; **c3-samples' custom job (`4799266215409221632`) was cancelled by Vertex AI at its time limit of 60 minutes** (`configs/v2/tick.yaml`, `tasks.c3-samples.timeout_minutes`; running 05:56:33–06:57:04), so c2-evaluate and the open half were not triggered. Nothing was published. 0.8805 USD computed for the run.
- **Where the time went** (read-only, from the attempt's work state `states/s6m2-pipeline-20200923-a1`): c3-samples recorded its read of T4's label sets first (05:56:55, `label_access_c3-samples.csv`), then **moved and committed all 15 folders of T4's buyers' view** (the six channels, the table, the panel, the wide table and the six Top-12 orders; 68,984 buyers each, e.g. the table 53,070,198 rows, the wide table 20,695,200), and had written 9 files (84,077,303 bytes) of T4's pre-ranker samples in its staging folder when it was cancelled. The folders it reads in T4's work state hold 79.96 GB (derived from `v2-state-list`: the table 36.27, the wide table 29.13, R6 10.09, the panel 2.21), each read twice through the bucket's mount (its sha256 checked, then its rows read). The plan gave c3-samples 20 minutes realistic and 30 worst (`job_plan.csv`, from the smoke's 5 shards of buyers only, 5.56 GB); the full week's move is about 15 times that. The task's container wrote no line to Cloud Logging (nor did the smoke's: a pipeline task's own lines are not in the `ml_job` entries `v2-logs` reads), so the move's own time is not known to the minute.
- **The stop**: a time limit of the tick's own config is not "a reason outside the code" (a machine, a quota), so the run is not resumed without the user's word (the stops of the task). The tick's code is unchanged; the attempt is open, and guard continues it only with the same images.
- **Spend so far**: 128 rows of `jobs.csv`, 7.1916 USD computed (10.4077 counted from each job's creation) of m2's cap of 16.

## 2026-12-20 v2-s6-m2: the K tick resumed by one hand run (the user's decisions of 2026-12-20, G); what the killed try left; records for m3

- **The advisor's review** recomputed the numbers from `results/v2_s6_m2/` (123 custom jobs, 7.1916 USD computed, 10.4077 from creation), read the new rule of full-k on the smoke row by row, and found the stop on the time limit right.
- **The user's decisions** (2026-12-20): resume attempt 1 of the K tick by ONE hand run of the same images (`image-v2-s6-m2-1`); nothing of the tick's code or config changes in m2. [G] In that run `c3-samples` may read T4's label sets once more through stage 6's door, recorded first. If the resumed run fails again, for any reason, m2 stops.
- **Before the resume, read-only: what the killed try left** (`c3-samples`, the first task the platform killed instead of a task that raised). In the work state `states/s6m2-pipeline-20200923-a1` (`v2-state-list`, unchanged from the listing made after the kill): its staging folder `final_test/.staging/c3-samples-20261219T055630Z/`, holding the empty folder markers of the 15 buyers'-view folders it had committed and `prerank-samples-T4/` with 8 part files (84,077,303 bytes; the entry of 2026-12-19 counted its folder marker as a ninth file), and an empty staging folder `search/.staging/c3-samples-20261219T055630Z/T4/queries/`. **Neither `prerank/T4/samples` nor `ranking/T4/samples` exists, with or without its record**, so nothing would be refused as a half-finished output, and the resume started. Nothing was moved or deleted.
- **What the state and the log show after a kill at the time limit**: the task wrote no record of its end (no `task.json` of `c3-samples`, no row in `results/tasks/` of the pipeline state, which a try writes only when it ends, done or failed), no monitoring row and no alert line (the driver writes `step_failed` only for an error the code raises). Its custom job's log holds only Vertex AI's lines ("Job is running." at 05:56:33, then "Finished tearing down training program." and "Job cancelled." at 06:57:54). **The run's own log entries** (resource type `aiplatform.googleapis.com/PipelineJob`) hold the failure: an ERROR entry for `c3-samples` ("Custom job in JOB_STATE_CANCELLED state is unexpected"), then the downstream tasks "not triggered because there are unsuccessful upstream tasks". In the state, what it committed before the kill stays committed (each folder with its record), and its staging folder stays as it was.
- **The resume** (run `4308504002124840960`, `s6m2-pipeline-k-resume`, by hand, 15:47 UTC on 2026-12-19; its compiled spec has the sha256 of both scheduled ticks, `4884187…`): guard wrote "continues attempt 1" (`ticks.csv`); c1-ingest and both chains were skipped by their records ("finished before"). `c3-samples` recorded its read of T4's label sets first (15:52:50, decision G, the second row of `label_access_c3-samples.csv`), found the 15 folders of the buyers' view committed before the kill with their records and did not move them again, and built the samples: 147.2 s of work (its `task.json`), 15:50:47–15:55:15 as Vertex AI reports the task. `c2-evaluate` recorded its two reads first (the label sets, and what each buyer paid, for the hit value). Every task SUCCEEDED; the run ended at 18:07:54 UTC with the release of K published. Its 48 custom jobs and its fee are 49 rows of `jobs.csv`, 4.0762 USD computed. **m2 so far**: 177 rows, 11.2678 USD computed (16.3994 counted from each job's creation) of the cap of 16.
- **Recorded for m3** (the user's; no change in m2):
  - `c3-samples` at full size: the move reads about 80 GB twice through the mount. It must read once, or move per shard in parallel, and its time limit must come from a measured rate. The smoke runs again after that change.
  - T4's shard intermediates are kept until that fix has been timed at full size; the final report's retention question says so.
  - The tasks' own log lines were not found in Cloud Logging. m3's alert policies match log lines, so m3 starts by finding out why, read-only.
  - A task killed at its time limit writes no alert line itself and leaves no failed record (above).
  - **Monitoring of the score sources** (the user's decision of 2026-12-20): the pre-ranker and the ranker read `seq_dot` (R12) and `icf_pair_score` (R4), and neither source has a quality signal of its own. m3 designs their monitoring as feature producers, in four layers: the update itself (loss, vector norms, agreement with the previous checkpoint), the score columns' distribution (PSI and missing rate), their strength one week late (the order by one score alone), and their share of the rankers' gain. The thresholds come from the kept checkpoints and tables of earlier weeks. Nothing is built now; m2's report answers three questions for that design.

## 2026-12-20 v2-s6-m2: the K tick finished and full-k2 passed; the check of §7 failed on one float32 step of `seq_dot` in 2 buyers: m2 stops for the user

- **The resumed K tick SUCCEEDED** (run `4308504002124840960`, 15:47:07–18:07:54 UTC on 2026-12-19; above). The release `2020-09-23-a1` is published (`pointer/current.json`, manifest `02fb344c…`, by o8-publish at 18:04:31).
- **full-k2 on the pipeline: every judged row passes** (job `9097758545687871488`, image `-2`, 392 s, 0.0852 USD; `acceptance_full-k2.csv` of `states/s6m2-pipeline`):
  - Point 1, on S01's 76,222 customers against K01 of `states/s5m2-kaggle`: the lists of R1, R2, R3, R6 and R7 differ for 0 customers; no column of the table at depth 800 or of the wide table that is not derived from R12 or R5 differs.
  - Point 2: R5 kept 4,133,900 of v2-s5-m2's 4,133,900 pairs (1.0).
  - Point 3: every column derived from R5 or from the six channels (`depth`, `wals_rank`, `wals_score`, `wals_dot`, `n_channels`, `best_rank`, `rrf_score`) has a correlation of 1.0 and a mean absolute difference of 0.0 in both tables; `seq_dot` 0.9999998042 and 1.144e-4 of the mean (table), 0.9999997255 and 1.055e-4 (wide); `prerank_score` 0.9999835678 and 4.535e-4; `prerank_rank` 0.9999378889 and 8.672e-4.
  - Point 4 (reported): LightGBM 1,312,391 of 1,371,980 Top-12 identical in order (0.95657), 1,360,210 as sets (0.99142), 11.99142 shared articles on average; the blend 1,312,847 (0.95690), 1,361,854 (0.99262), 11.99262. Of the compared customers, 3,351 (LightGBM) and 3,245 (blend) differ, and for every one the first step that differs is the table's derived columns. The table holds no row only one run holds; the wide table 7,846 of each.
- **The check of §7 FAILED its rule** (job `6131293766134267904`, image `-2`, 754 s, 0.1639 USD; `acceptance_check7.csv` of `states/s6m2-pipeline`). It read T4's label sets once, recorded first (2026-12-19T18:40:00, `label_access_c3-check.csv` of `states/s6m2-pipeline-check`; decision C's one read on the pipeline's check state). 9 of its 12 rows pass: the query list (sha256 equal), the six channels, the panel and the ranker's samples are exact. **3 rows fail on one column, `seq_dot` (R12's dot product)**: the table at depth 800, the wide table and the pre-ranker's samples ("columns not equal: ['seq_dot']"; the rule is exact, with only the four float sums within 1.0e-6).
- **Diagnosed read-only, from the first step that differs** (BigQuery external tables over the two states' parquet files, `s6m2_check7_t4_{table,wide,psamples}_{rebuilt,view}`; aggregates only, 7,786,000,464 bytes processed in four queries; `configs/v2/cloud.yaml` holds no BigQuery price):
  - the table: 775 of 53,070,198 rows differ, all in 2 of 68,984 buyers (whose 1,653 rows hold the 775); the largest difference 1.1920928955078125e-7, one float32 step at these values (the mean absolute `seq_dot` is 0.40); no value is missing in one table only;
  - the wide table: 262 of 20,695,200 rows, the same 2 buyers, the same largest difference;
  - the pre-ranker's samples: 8 of 2,916,257 rows, 1 of the same 2 buyers, the same largest difference.
  - So the first value that differs is R12's user vector of 2 buyers, in its last bit (inferred from `seq_dot`: the vector files themselves were not compared). Both paths loaded the same checkpoint (`T3/T3.pt`), on `c4-highcpu-16` with 13 threads and torch `2.15.0+cpu` (`prerank_generation_*.csv`). What differs is what each path encodes: R12's encoder (`hmrec.recall_v2.sequential.infer.encode_vectors`) encodes the warm customers in batches, and a full-customer shard encodes a buyer among the shard's other customers (75,399 warm customers in S01), while the check encodes T4's 63,412 warm buyers alone; a matrix product's last bits can depend on the rows in the call (`AGENTS.md` §5). **This is the likely cause, not a proven one.** The smoke's check passed exactly because its shards held only T4's buyers, so it could not show this.
- **The stop**: by the user's order of 2026-12-19 ("if a rule fails, or the check of §7 fails again: stop"), m2 stops. Nothing was tuned or run again. Not run: full-close, full-chains, releases, the service, the retention listing, the MLflow view.
- **The registry, measured read-only** (`infra/operate.sh v2-images-list`, `results/v2_s6_m2/registry_images.csv`, the repositories by their role): 105 images, every one tagged, 194,212,025,640 bytes listed (the images' sizes summed; layers shared between images are counted once per image, so the stored bytes are fewer). By role: GPU 45 (158,542,444,157 bytes), pipeline 55 (35,320,055,144), v1's service 3 (209,699,963), v2's service 2 (139,826,376). A committed file of `results/`, `configs/` or `docs/` names 76 of the 105 digests; 29 are named by none (GPU 16, pipeline 9, v1's service 3, v2's service 1). For m3 (§13.4); nothing is deleted.
- **Spend so far**: 179 rows of `jobs.csv`, 11.5169 USD computed (16.6982 counted from each job's creation) of m2's cap of 16.

## 2026-12-22 v2-s6-m2: the rule of §7's check corrected (the advisor's third correction of an acceptance rule in m2, made after the result); records for m3

- **The advisor's review** recomputed the numbers of the entry above from `results/v2_s6_m2/jobs.csv` (173 custom jobs, 11.5169 USD computed, 16.6982 from creation). The stop was right. **The check is not run again and no label is read again.**
- **The correction, made AFTER the result.** The check compares the full-customer path with a buyers-mode rebuild. v2-s5-m2's rehearsal compared the same two paths and already held R12's user vectors and `seq_dot` to `tol = 1.0e-6 x max(1, |the value|)` (`configs/v2/kaggle.yaml`, `rehearsal.tolerance`). §7's "exact" did not reuse that rule. The corrected rule (`configs/v2/tick.yaml`, `acceptance_m2.check7.corrected`):
  - `seq_dot`, in the table at depth 800, the wide table and the pre-ranker's samples: within that `tol`, NaN equal to NaN. Reported: the rows and buyers that differ, and the largest difference.
  - Every other value: as before (exact, the four float sums within 1.0e-6).
  - The three failed rows of `acceptance_check7.csv` (`states/s6m2-pipeline`) stay recorded as failed under the first rule.
- **One comparison-only job judges it**: the part `full-check7` (`hmrec.tick_v2.compare_check7`, a plain module; `acceptance_full-check7.csv`). It builds nothing, reads no label and imports no label door. It compares committed outputs only:
  1. **the cause**: R12's vectors of T4 on the two paths, the 18 shards of `states/s6m2-pipeline-20200916-a1` against `states/s6m2-pipeline-check`. The item vectors must be equal, and the user vectors of T4's warm buyers must be the same buyers', within `tol`. Reported: the checkpoint each path loaded, the buyers whose vector differs, and how many of them are the buyers whose `seq_dot` differs (by counts; no customer id enters the table);
  2. **the check again**, on its committed files and folders, by the corrected rule.
  - m2 stops if the item vectors differ, if a difference is beyond `tol`, or if a value outside `seq_dot` differs. Otherwise the check of §7 passes, and m2 goes on without another stop: full-close, full-chains and releases, the service, the retention listing, the MLflow view, the report.
- **Built, before the job runs**: the module and its tests (one float step passes and names its buyer; a difference beyond `tol`, another column, an item vector, other warm buyers, or a value missing on one path only fails), the config's section, the part's name in `compare.py` and `compare_full.py`. No code of a tick changes; the job runs from a new image, whose tag is for the comparison's code only.
  - The files of the image that changed since the ticks' commit 3420be3: `configs/v2/tick.yaml` (the acceptance part), `src/hmrec/tick_v2/{check7,compare,compare_full,compare_k,compare_check7}.py`. The others are tests, documents, `results/` and `infra/operate.sh` (laptop only).
- **A rule for every later comparison** (`docs/mlops_v2.md` §2, rule 9): a comparison of one float value computed along two paths uses the project's float tolerance, not "exact", unless the two paths share every input and every call.
- **`docs/mlops_v2.md` §5 said that a customer's predictions do not depend on the other customers of the run.** It is corrected to what was measured: R12 encodes customers in batches, so a customer's vector can differ in its last float32 step with the batch's other rows.
- **For m3 (the user's decisions of 2026-12-22; nothing is built or run now)**:
  - **R12's update under deterministic algorithms.** R12's update is not reproducible and R6's is (19 of 19 tensors equal in every run: R6's fine-tune runs under torch's deterministic algorithms). m3 tries R12's update under the same setting, twice, and compares the tensors. It reports whether it runs, what it costs in time, and whether the two are equal. Using it in later ticks is the user's decision after that. Nothing published is made or compared again.
  - **What R12's retraining noise does to MAP@12**, measured on V4, a validation week (no label of T): the update that predicts V4 is made again, everything else is held, and the orders are evaluated against the record. It is read beside the LightGBM seed noise (0.48%).
  - **From the three answers on the score sources**: R12's update must write its loss into its record, since a log line is all that holds it today; and m3's design says how a samples folder is traced to the checkpoint its features came from, since its record names only its run.
  - **The cap of stage 6 is reviewed with m3's job plan.**

## 2026-12-22 v2-s6-m2: the check of §7 passed by its corrected rule; full-close passed; the service of v2 was refused at its mount and needs one grant (a proposal of `infra/setup.sh`)

- **`full-check7` passed** (job `777045972818591744`, image `image-v2-s6-m2-3`, commit `4907738`, digest `sha256:17f64b73…`; 302 s, 0.0656 USD; `acceptance_full-check7.csv`; no label read): all 17 judged rows.
  - **The cause is named, as expected.** Every path loaded one checkpoint (`47d221a8…`). The 105,542 item vectors are equal in all 18 shards and the check. Of T4's 63,412 warm buyers, the user vectors of 2 differ, in 140 of 8,116,736 elements, by at most 5.960464477539063e-08. They are exactly the 2 buyers whose `seq_dot` differs in the table and in the wide table; the pre-ranker's samples hold differing rows of 1 of them.
  - **The check again, on its committed outputs**: `seq_dot` within the tolerance in its three folders (775, 262 and 8 rows differ, by at most 1.1920928955078125e-07; no value missing on one path only); every other column, the query list, the six channels, the panel and the ranker's samples exact, with 0 float sums not bit-equal.
- **`full-close` passed** (job `2845887051641913344`, 91 s, 0.0198 USD): the AP@12 sums of T4's five orders equal the one evaluation's (relative difference 0.0); every buyer's Top-12 is identical for LightGBM, the pre-ranker and RRF, and 68,983 and 68,982 of 68,984 for the blend and DCNv2. T4's samples against v2-s5-m2's: 2,916,249 of 2,916,257 rows equal (the pre-ranker's; the 8 others are the rows of `seq_dot` above) and 20,695,200 of 20,695,200 (the ranker's). Because 8 rows differ, K's models are reported and not judged: both files are sha256-equal to v2-s5-m2's all the same.
- **The service of v2 did not start** (`infra/operate.sh v2-create-service`, the service image of `image-v2-s6-m2-1`, `sha256:897d0f2e…`, 15:20 UTC on 2026-12-21). The container never ran: Cloud Run could not mount the pipeline's state. Its log names the refusal: the service's runtime account has no `storage.objects.list` on `…/folders/states/s6m2-pipeline/`.
  - **Why**: the service mounts one folder of the bucket. Cloud Storage FUSE asks for that folder's storage layout, and Cloud Storage checks the list permission for the prefix it is given (the method's documentation), on a FOLDER resource. The account's grant (`infra/setup.sh`, section 11; `docs/mlops_v2.md` §18, item 8) has a condition that names the bucket and the objects below `states/s6`, not the folders. Phase 1 said that `infra/setup.sh` needs no change; that was wrong, and no test on the laptop could show it.
  - **The proposal** (`docs/mlops_v2.md` §18, item 11): a second conditional grant of `roles/storage.objectViewer` to the same account, on the folder names below `states/s6` only. It opens no object the first grant does not. `infra/teardown.sh` needs no change: it removes the role's bindings whatever their condition. The advisor reads it and the user runs it. Nothing was worked around: the agent changed no permission and no mount.
  - The service exists in Cloud Run with one failed revision, private, with no instance running. v1's demo is untouched.
- **One more trace of the task killed at its time limit** (the entry of 2026-12-20): the pipeline state's `jobs/` holds a start record without an end record for that try (`c3-samples-n1263752225147060224.started.json`).

## 2026-12-22 v2-s6-m2: full-chains and releases passed, so every comparison of §14.2 has passed; the retention listing does not fit its hour at full size (stopped, a fix for the user's word)

- **`full-chains` passed** (job `2684601889986707456`, 151 s, 0.0328 USD): both updates on T4 have v2-s5-m2's parents and rows (R6 215,083 new and 215,083 replayed, R12 201,022 and 201,022). On K01's panel (22,866,600 pairs each), R6's dot products have a correlation of 0.9999999999999998 and no difference, R12's 0.9999997254581191 and a mean absolute difference of 1.0548703943985636e-4 of the mean. Reported: 19 of 19 of R6's tensors are equal, 0 of 18 of R12's (largest difference 0.0035904692485928535); R6's ordered lists of K01 are identical for all 76,222 customers.
- **`releases` passed** (job `9121371657405988864`, 31 s, 0.0067 USD): both releases passed their 13 checks and load with the service's own loader (published, 1,371,980 customers each), and the pointer names `2020-09-23-a1`, the latest.
- **The retention listing of the closed T4 week was stopped by the agent** (job `3338186785908850688`, 280 s, 0.0608 USD; it deletes nothing). It appends its table row by row, and in the mounted bucket every append uploads the whole object again. At about one row a second, the week's 3,852 files would have passed the job's limit of 60 minutes. The smoke had shown the rate (355 files in 212 s) and the plan priced it at 2 minutes. Its partial table stays in the pipeline state (`retention_2020-09-16.s6m2-pipeline-retention-t4-20261221t154029z-6703d6a4.csv`).
  - **What it would have listed**, read from `v2-state-list` of `states/s6m2-pipeline-20200916-a1` by the command's own folders: 3,852 files, 89,797,986,364 bytes (83.63 GiB): the shards' prerank folders 38,959,255,029, wide 29,134,602,356, search 13,880,563,201, lgb_scores 3,670,244,512, panel 2,208,357,386 and dcn_scores 1,944,963,880.
  - **The fix** (`hmrec.tick_v2.retention.record`, with a test): the table is one write. No tick's code changes. It is not run on the pipeline's state: new code after a failure there is the user's decision.
- **The same pattern costs time in every tick** (for m3; a tick's code does not change in m2): `o8-publish` appends its 207 monitoring rows one by one after it moves the pointer. From the move to the job's end were 181 s of its 353 s in the T4 tick and 188 s of 355 s in the K tick (derived from `pointer_moves.csv` and `jobs.csv`).
- **The MLflow view holds stage 6** (`make mlflow-sync`, then `make mlflow-check`: 0 differences over 74 runs and 2,730 metric values): 9 attempts of ticks and 5 releases.
- **Spend**: 184 rows of `jobs.csv` (178 custom jobs, 6 run fees), 11.7027 USD computed (17.1147 counted from each job's creation) of m2's cap of 16.

## 2026-12-22 v2-s6-m2: the service of v2 answers from the published release; the retention listing at full size; m2 is finished; records for m3

- **The grant.** The advisor read the proposal of `infra/setup.sh` (the second binding of the service's account, `docs/mlops_v2.md` §18, item 11) against Google's documentation and agreed: the role holds get and list permissions only; the condition names folder resources below `states/s6` of the v2 bucket only, in the documented form, and an object's name has another form, so the binding opens no object; `infra/teardown.sh` removes it with the account's other binding of the role. **The user ran `infra/setup.sh`.**
- **The service was deployed again from the same digest** (`sha256:897d0f2e…`, the service image of `image-v2-s6-m2-1`), and the mount succeeded (revision 2, 02:08 UTC).
  - It serves `2020-09-23-a1` (published, the blend, 1,371,980 customers), from commit `3420be3` (`/v2/health`).
  - **It is private.** The deploy command warned that it could not set the access policy (it asks for the removal of a public binding, and the operator may not change who can call a service). So the refusal was tested: a call without a token got 403 on both routes.
  - From the service's log: an instance is ready 7.4 and 7.1 s after its start (two starts), 2.6 and 2.5 s of it loading the release.
- **The answers (`docs/mlops_v2.md` §14.2, the last row): 105 of 105 as expected** (`scripts/v2_service_check.py`; `results/v2_s6_m2/service_check.csv`, which holds no customer id). 100 customers drawn with seed 42 got the 12 articles of `2020-09-23-a1` in order, from the ranker; 5 unknown ids got the fallback list; every answer named the release and the blend.
  - The expected answers come from the release's serving form, downloaded to a folder outside the repository: its record equals the published manifest's sha256, and its three arrays equal the record's.
  - **The form itself equals the tick's predictions.** v1's probe took its expected answers from the prediction files, not from the serving form, so that link was checked too, read-only and by aggregates (BigQuery, 407,130,240 bytes processed). Two fingerprints, each a sum over every customer and rank of a product of a hash of the customer and a hash of the article and the rank, are equal between the form and the 288 Top-12 files of the blend, S01 to S18 (16,463,760 rows, 1,371,980 customers): 17675640183664427 and 17679739597251089. A changed order, article or customer in one list moved both sums in all 60 trials. The fallback list is R1's first 12 articles for each of the 63 customers without an age among the first 5,000 of S01 (756 of 756 rows), in the file whose sha256 the record names.
  - From the service's own log lines of the 105 requests: a median of 0.598 ms, a 95th percentile (nearest rank) of 1.212 ms and a maximum of 3.196 ms inside the service. No line holds a customer id.
- **The retention listing at full size** (the user's word for one job; image `image-v2-s6-m2-4`, commit `dbd7093`, whose only code change since `-3` is `hmrec.tick_v2.retention`; job `2640376783538487296`, 31 s, 0.0067 USD): 3,852 files, 89,797,986,364 bytes, every row `listed`. Every key and size equals the state's own listing (`v2-state-list`), which was the same before and after the job, and the 288 rows the stopped job had written are among them. **Nothing was deleted.** The stopped job stays in `jobs.csv`.
- **The retention question.** T4's shard intermediates stay until m3 has timed the fix of `c3-samples` at full size: it reads most of them (the channels, the table, the panel and the wide table). Then the user decides the first real deletion.
- **A correction to the entry of 2026-12-19 on the K tick's first run**: it says that the plan's 20 minutes for `c3-samples` came from the smoke. The plan was written before the smoke ran. The smoke then ran the task in 6.4 minutes (386 s) on 5.56 GB of shards, which did not show the problem.
- **Recorded for m3 (the user's; nothing is changed in m2):**
  - **A table in the mounted bucket is written once, never row by row**: each append uploads the whole object again. `o8-publish` writes its monitoring rows that way today, about 3 of its 6 minutes. m3 finds every such write in the tick's code, on paper, and fixes them with the `c3-samples` change, before the smoke runs again. A first search found three loops: the monitoring rows (207 in `o8-publish`, 16 in `c2-evaluate`), `c2-evaluate`'s 55 values and the 13 release checks (`docs/mlops_v2.md` §6.6).
  - **m3's drills deploy a drill service on a drill state.** Before m3's phase 2 it is checked on paper that both bindings of the service's account cover the drill states' names.
- **m2 is finished**: 185 rows of `jobs.csv` (179 custom jobs, 6 run fees), 11.7094 USD computed (17.1503 counted from each job's creation) of its cap of 16. Stage 6: 266 custom jobs, 13.1606 USD of its cap of 20. v2: 647 jobs, 78.3079 USD of the budget of 100. m3 starts on the user's task.

## 2026-12-22 v2-s6-m3 starts: the tick fixed, its monitoring completed, R12's reproducibility; the user's seven decisions; the change of the service's check

- **The review of m2 passed.** The advisor recomputed every number of the report from `results/v2_s6_m2/` (179 custom jobs, 11.7094 USD computed, 17.1503 from creation) and found the documents in step.
- **The user's decisions** (2026-12-22):
  1. What is left of stage 6 is **two milestones**. m3 is this one (branch `v2-s6-m3-tick-fixes`). **m4 holds the alert policies, the drills and the close of stage 6**, and starts on the user's task. m4 gets two drills more than the seven of `docs/mlops_v2.md` §15: a task killed at its time limit, and R12 served from a wrong checkpoint. They are recorded there; nothing of m4 is built now.
  2. **The caps, computed**: m3 9 USD, m4 4 USD, stage 6 26 USD (it was 20). The agent stops and asks before a job that would pass m3's cap.
  3. **Nothing is deleted before the end of the project**: no state, no image, no retention deletion. m3 and m4 list. The user decides everything once, at the end.
  4. **R12's deterministic update is used in later ticks if all three hold**: two runs give equal tensors; the update takes at most 3 times its time today; on V4 the MAP@12 of the served order is not more than 0.5% below the record. The 0.5% has no formal source: it is the LightGBM seed noise (0.48%) used as a yardstick. Otherwise the agent stops and asks.
  5. **The thresholds of the new signals follow a formula fixed before any history is read.** The strength of a score source: the channel rule (more than 10% below the mean of the 4 weeks before). The update itself and the distribution: outside the mean plus or minus 4 standard deviations of the history, on the side that means worse; PSI also not below 0.1. The 4 has no source: it is wide so that a rule catches a broken update, not a week's normal movement. A signal with fewer than 8 weeks of history records and raises nothing.
  6. **T4's labels may be read as in m2**, through stage 6's door, each read recorded first, nothing selected: by `c3-samples`, `c2-evaluate` and the two chains of each K tick of the smoke, and once by `c3-check` on each check state of the smoke. The door opens for v2-s6-m3 for these readers only. No other label of a T week is read: none of T1–T3 is read to make a history.
  7. **On the smoke's states only**, an attempt that failed on a bug of stage 6's own code may be superseded without asking once the fix is committed, at most three times, each recorded. A fourth stops m3.
  - m3 runs nothing on `states/s6m2-pipeline` or its work states; it only reads them. The live service is touched only by the check of part E.
- **The parts**: A, the tasks' log lines (read-only, first). B, the tick's fixes: `c3-samples` at full size, every table in one write, the same-week signals' history, killed tries recorded. C, R12: its loss in its record, the deterministic setting, its noise measured on V4 and, if the setting is adopted, the smoke's K tick trained twice. D, the score sources' monitoring in four layers, and each feature traced to its checkpoint. E, the service's check. F, the move of `c3-samples` timed at full size. G, the smoke again on new states. **Phase 1** builds, tests and plans, runs no cloud job except read-only readings, and stops for the advisor's review.
- **The change of the service's check** (part E). The user decided it on 2026-12-22 after m2 had closed, so it is recorded here first. It matters beyond the waiting: drill 5 must show that no request fails while the pointer moves and that the service serves the new release within its poll period of 60 s; at 12.8 s a question that is four or five observations a period. The user's two conditions:
  - The token's rule holds: "The address and the token are read once per check and kept in the process's memory only. The token goes to curl on stdin, as v2_rest does, and is never printed, logged, written to a file or put on a command line. If the service answers 401, read a new token once and go on; never one per question."
  - "The download gets a time limit. A download that passes it is stopped and tried again under the existing rule for reads (up to 3 times), and each file's sha256 is still checked. Record the hang of 2026-12-22 as seen once and not explained."
  - It is the laptop's operating script, in no image and not the tick's code, so it does not make the smoke run again; it is committed with a test. Drill 5 reports the request rate it reached.
  - **The facts behind it.** m2's check asked 105 questions in 22 min 23 s, 12.8 s each: `v2-call` started gcloud twice for every question, once for the address (7.4 s, timed once) and once for a token. The service itself took at most 3.196 ms. **The hang, seen once and not explained**: the first download of the serving form (4 files, 154.7 MB) had all 87,806,848 bytes of `customer_ids.npy` and then stayed idle for more than 4 minutes, until it was stopped; the second fetched only that file and ended normally. Stopping gcloud alone had left the shell around it idle for 49 minutes, so a time limit has to end the whole process group.

## 2026-12-22 v2-s6-m3: part A, the tasks' log lines do arrive in Cloud Logging; most tasks had written none (m2's conclusion corrected)

- **The cause: most tasks of the tick wrote no line.** A pipeline task's lines arrive in Cloud Logging as `ml_job` entries, a JSON line as `jsonPayload`, as m0's trial had found (`docs/final_report.md` §10.1, point 9). But of the tick's own code, only the shards' steps, the LightGBM scoring and the supersede, release and retention commands wrote a line. Most of the lines that did arrive came from the code of stages 2 to 5.
- **The evidence** (read-only; the new command `infra/operate.sh v2-pipeline-lines`; `results/v2_s6_m3/log_lines_m2_smoke_k.csv`, m2's smoke K run `tick-20261218094400547`): of its 22 tasks, 9 wrote lines (each `o5-shard` 61, `c4-chain-r6` 7, `c4-chain-r12` 5, `o1-base` 5, `o3-lgb` 1) and 13 wrote none (guard, `c1-ingest`, `c2-evaluate`, `c3-samples`, `o2-prerank`, `o4-dcn`, the five `o6-dcn`, `o7-decide`, `o8-publish`). The pipeline's K tick shows the same: its run 1 holds R12's line ("R12 epoch 1/1: 393 steps in 17.1 s, loss 6.152198"), and one `o5-shard` of its run 2 holds 174 lines.
- **The correction.** The entries of 2026-12-19 and 2026-12-20 say that the tasks' own lines are not in the `ml_job` entries, or were not found in Cloud Logging, and `docs/final_report.md` §10.3 repeated it. That was concluded from `c3-samples` alone, whose code had no log call. The report's two places are corrected, with a note.
- **An alert line arrives as m4 needs it.** The failure injected into m2's smoke is an entry of the resource type `ml_job`, severity ERROR, with `jsonPayload.hmrec_alert` = `step_failed` and the unit, the anchor, the attempt and the run beside it. **No grant is needed, so there is no proposal of `infra/setup.sh`.**
- **What a task killed at its limit could have left** (`c3-samples` of the K tick's run 1): it started at 05:56:33 UTC with a limit of 3,600 s and ended at 06:57:04, 31 s after the limit. It left no line, because its code wrote none. The likely course, inferred and not proven (Vertex AI's documentation does not say): SIGTERM at the limit, about 30 s, then SIGKILL, and python as the container's first process ignores a SIGTERM it has no handler for. What exists without the task's help is the run's own ERROR entry (resource type `aiplatform.googleapis.com/PipelineJob`, "Custom job in JOB_STATE_CANCELLED state is unexpected"), so m4's policy on a failed run can read that. A handler that writes the failed record and the alert line in those seconds is possible. It is not built: only m4's drill of a killed task could show that it works.
- **What m3 builds**: every try of a unit logs a line at its start and one at its end, guard and `o7-decide` log their decision, the closed week's move a line per folder, each comparison its result (`hmrec.tick_v2.task`, `.job`, `.buyers_view`). Part G looks for each task's lines.
- **A read quota**: Cloud Logging allows a project 60 reads a minute, and 41 reads of single jobs side by side were refused. `v2-pipeline-lines` reads a whole run with one query.

## 2026-12-22 v2-s6-m3: phase 1 built (no job run); the design of each part, what building it found, and where it differs from the task

Phase 1 built parts B to G, wrote the definitions of the new signals and the job plan, and ran no cloud job (only read-only log reads and listings). `docs/mlops_v2.md` holds the design as built (§4.4, §6.3, §6.6, §7, §8.4, §11, §12.3 to §12.5, §14.3, §15).

**B1. `c3-samples` at full size.**
- **What the rates say** (`results/v2_s6_m3/move_rates_m2_k.csv`, derived from two read-only listings of m2's states): the K tick's move read 79.14 GB of shard files twice, one file after another, in 59 min 34 s. (m2's records say 79.96 GB; the listing of the 15 moved folders gives 79.14, and no conclusion depends on the difference.) The table's 36.27 GB took 1,678 s (43 MB/s over the two readings), the wide table's 29.13 GB 1,245 s (47), R6's lists 10.09 GB 204 s (99), the panel's 2.21 GB 83 s (53). Each of the eleven small folders took 23 to 52 s for its 288 files, mostly whatever their size. Files read from the same mount without parsing came at 101 MB/s (`results/v2_s1_m2/local_inputs_s1m2-cpu.csv`).
- **The design**: every shard file is read once, the bytes that are hashed are the bytes that are parsed, and 8 files are read, hashed and parsed at a time inside the one task; the results arrive in the files' order, so the output is written as before (`hmrec.tick_v2.read_once`, `.buyers_view`). Expected: about 7 minutes for the move and 9 for the task, 15 and 18 at worst (derived; part F measures it). **The 8 has no source**: a job has 13 CPUs.
- **The time limit** is ceil(1.5 × (F's move + 147.2 s) / 60) minutes. F reads no label, so it cannot draw the samples; 147.2 s is what `c3-samples` took in the K tick's resumed run, where every folder had been moved before.

**B2. Every table in one write.** The 244 modules a task of m2's tick imports were walked for appends. Three loops wrote a table row by row in a tick: the monitoring rows (207 in `o8-publish`, 16 in `c2-evaluate`), `c2-evaluate`'s 55 values and the release's 13 checks. Each is one write now (`hmrec.csv_records.append_rows`). What is left appends one row for one step or event: the generation tables, the label reads, the pointer's moves, `ticks.csv`, a supersede. Two more loops append, and neither costs a tick anything: a chain's table (one row a week, so one a tick) and the learned arms' memory table (no tick runs it).

**B3. The signals' history, and a gap that was larger than recorded.** m2's report said that the same-week signals did not read the earlier tick. In fact **the tick applied no history rule at all**: m1's and m2's code wrote every signal without a history and without a rule, so no flag of `configs/v2/tick_monitoring.yaml` and no `quality_alert` could have been raised, whatever the history; and the one rule that needs none, the blend above the LightGBM arm, was told that the closed week's release was not published. Nothing was missed: no signal had its four weeks, and in the K tick T4's blend was above RRF and above the LightGBM arm. `hmrec.tick_v2.rules` applies the config's rules now, unchanged: the state's own earlier ticks of the same mode, one value an anchor, the last 4; T1–T3 for the orders and stages; an alert after 3 weeks.

**B4. Killed tries.** Every try writes a start record before its work (`.started/<unit>.<try>.json`). guard runs alone at the start of a run, so a start without an end is a try that no longer runs: guard records it as killed (a failed record and one row) before it plans (`hmrec.tick_v2.tries`). The MLflow view shows it in the unit's tag.

**C. R12.**
- **Its loss**: the update's record, the checkpoint's metadata and the task's record hold `fine_tune` (epochs, steps, seconds, the last epoch's mean loss, torch's runtime setting), for R6 and R12 alike. The chains' tables keep their columns.
- **The setting**: `configs/v2/tick.yaml`, `r12_update: {deterministic: false}`; `true` runs the update inside R6's own runtime. **This widens the scope of torch's deterministic algorithms from R6's fine-tune to R12's update, on Linux only, by the user's decision 4** (AGENTS.md §12 said not to widen it); macOS is unchanged, and it stays off until the decision is applied.
- **The measurement on V4** (`configs/v2/r12_repeats.yaml`, `scripts/v2_r12_repeats.py`, `states/s6m3-r12`): eight jobs in seven steps. The control puts the kept checkpoint through R12's vectors, the table, the panel, the wide table, both arms' scores and the five Top-12s, and must give V4's record (the lists by the float tolerance, the AP@12 sums within 1.0e-9); without it no other part can run. Then the update that predicts V4 is made five times, each in a fresh process: three as today, two under the setting. Four checkpoints go through the week; the fifth is compared with the fourth by its tensors. The last part writes the values, the spread beside the seed noise and decision 4's three conditions.
- **The K tick trained twice** (C4, only if the setting is adopted): after the smoke's T4 tick and its comparison, its pipeline state and its bootstrap are copied (`v2-copy-state`) to `states/s6m3-smoke2`; the K tick runs on both; the part `repeat-k` compares the two releases for every customer (`hmrec.tick_v2.compare_repeat`).

**D. The score sources** (`configs/v2/score_sources.yaml`, final and committed before any history is read; `docs/mlops_v2.md` §12.4):
- **Same week, the update**: the last epoch's mean loss (R6, R12; above); vectors whose norm is not within 0.001 of 1 (R6, R12, which are normalised; above); the mean norm of the articles' factors (R5; both sides); the mean cosine of an article's vector before and after (R6, R12; below); the mean share of an article's nearest neighbours that it keeps (R6, R12, R5, and R4 from its own lists; below). Over the 1,000 most purchased articles of the last 28 days that both weeks know, with 20 neighbours searched among them.
- **Same week, the distribution**: the PSI of `tt_dot`, `seq_dot`, `wals_dot` and `icf_pair_score` over the table at depth 800 against the week before, on ten bins whose edges are the deciles of T3.
- **A week late, the strength**: Recall@300 of the closed week's candidates by one score alone, for each of the four, by stage 3's definition.
- **The gain**: each column's share in the pre-ranker (its 50 trees) and in S2-f1 (its first 600). Recorded only.
- **Parameters without a source**: the 28 days, the 1,000 articles, the 20 neighbours, the 0.001, the ten bins, a bin's floor of 0.0001, and the 4 deviations. **The user's**: the 8 weeks and PSI's 0.1.
- **The history** (`scripts/v2_score_history.py`, one read-only job on `states/s6m3-history`; 96 kept folders, all found in the bucket): the update's signals D2–T3, 14 weeks; PSI F2–T3, 10 weeks (the D weeks have no table); the strength F1–V4, 8 weeks, of which T4 is judged by V1–V4 (T1–T3's labels are not read); the gain V1–T3, 7 weeks. The weeks end at T3, so no week the smoke judges is in its own limits. The limits are computed on the laptop by the formula (`scripts/v2_score_limits.py`) into `configs/v2/score_source_limits.yaml` and committed before the smoke; **guard refuses a tick while that file is missing**.
- **A limit of this history**: the kept weeks are buyers-mode weeks, each with its own buyers, while the pipeline scores the same customers every week; so its PSI also holds the change of customers, and its limits are wider than a full-customer pipeline needs. **Designed, not built**: thresholds calibrated on full-customer weeks, and a periodic ablation of one feature.
- **Tracing**: a table's, a wide table's and a samples folder's record name the vectors' folders and the sha256 of the model behind each (`hmrec.ranking.trace`), and a release has a 14th check, `trace`: every shard's tables come from the release's own checkpoints and its one R5 fit, and the closed week's samples from the previous release's.
- **Seen before the definitions were committed**: some losses. R6's and R12's of D1 and D2 are in committed tables of stage 2 (R6 5.3738 and 5.3572; R12 6.0649 and 6.1135), and part A's log reads and the chain jobs' lines showed R12's of V4 (6.224149), T1 (6.208959), T2 (6.186601), T3 (6.163661) and T4 (6.152198). The formula is the user's and was fixed before; the loss's definition has no parameter to choose.

**E. The service's check.** `infra/operate.sh v2-ask pipeline` reads paths from standard input and writes one line an answer; the address and the token are read once and stay in its memory; the token and the URL go to curl on standard input. One new token on a first 401; a second 401, or a 403, stops the check. **A failed question is never asked again**, so drill 5 sees every failure. A question may take 90 s. `v2-download-serving` has 300 s a try, which end its whole process group, and up to 3 more tries. `scripts/v2_service_check.py` writes a second table with the request rate.

**F. The move at full size** (`scripts/v2_tick.py --time-move`, `states/s6m3-move`): the tick's own move on the shards of `states/s6m2-pipeline-20200916-a1` with the query list the K tick committed; every folder must equal the K tick's, value for value.

**G. The smoke again**: `states/s6m3-smoke`, m2's customers and shards; both ticks by their schedules, m2's comparisons by their rules as they stand, the retention listing, the new signals' rows, each task's lines. No rollback and no injected failure this time: the task lists neither.

**Every point where the build differs from the task or the design, for the review:**
1. Part A needs no proposal of `infra/setup.sh`. A handler for SIGTERM is not built; it is an option for m4.
2. The time limit of `c3-samples` adds a measured 147.2 s for the samples to F's measured move (B1).
3. T3's vectors, factors and neighbour lists join the bootstrap (298 MB), because a state's first tick compares T4 with T3. No prediction reads them.
4. On a state's first tick the update's loss has no value (its checkpoints are the bootstrap's), and the PSI of a first tick over ALL customers is recorded and not judged: T3's table holds a week's buyers, another population. The smoke's first tick is judged.
5. `broken_vectors` counts every article and the first shard's customers, not every customer.
6. The histograms behind the PSI are a new step at the end of `o5-shard` (about 15 to 20 s a full shard, an estimate), so that `o8-publish` reads no shard's table again.
7. In full-customer mode a table the close moved names, in its trace, the models by sha256 and the shards it was moved from, not each vectors' folder.
8. A state made by m2's code cannot be continued by m3's: its tables have no trace. m4's drills start from copies of m3's smoke states.
9. guard completes killed tries for the tick's anchor only.
10. C3's five updates give four checkpoints that go through the week, as the task says; the second deterministic one is compared by its tensors only.
11. C3 uses one small state a variant (`states/s6m3-r12-<variant>`, about 4 to 5 GB each) next to its main state, so that no two jobs write one file.
12. If torch refuses an operation under the setting, that is recorded as the result (decision 4 then fails, and m3 stops and asks), not as an error of the job.
13. The time condition is judged twice, on the whole update and on the training alone, and both must hold: today's update is 19 s, most of it training.
14. C3's control judges the lists and the sums; every folder on the way is compared and reported, so a control that fails names the first step that differs.
15. "V4's record" is stage 5's rehearsal week (`states/s5m0-test`; `results/v2_s5_m0/final_eval_rehearsal_values.csv`): its DCNv2 is stage 5's own training of C, not stage 4's file.
16. In C4 one row beyond the task is a rule: R12's tensors must be equal, decision 4's first condition inside the tick. Everything else is reported.
17. R12's losses of F1 to T3 exist only in log lines (kept 30 days). They are copied once into a table after the definitions are committed; a line is matched with its week by its place and its steps.
18. The check of §7 is judged by its corrected rule in its own part, which now also compares R12's vectors of the two paths. The first rule's code is gone; its failed rows stay recorded.
19. **Two refusals that were missing**: guard refuses a job whose milestone is not its state's, and stage 6's door, which had checked the job, the task and the anchor but not the state, now opens for v2-s6-m3 on the smoke's states only, once on each check state. It is closed for m1 and m2.
20. The drills' states are `s6m4-drill-<n>`.

**`make test-fast` is back under its minute**: 152 s and 44 s one after the other when m3 began, 45.4 s on 2026-12-22 with the same laptop. Each side's test files are split into parts that run side by side (`tests/run_parts.py`: six pytest processes of the torch side, two of the LightGBM side); every file is in exactly one part, a part that fails, stops or collects nothing fails the run, and no test was removed or skipped for it (2,619 passed and 3 skipped on the torch side, 463 passed on the LightGBM side). `make test` and CI still run one process a side.

**The plan** (`results/v2_s6_m3/job_plan.csv`; realistic / worst, USD computed): C3 1.0731 / 1.6515 (8 jobs), D 0.1565 / 0.3912 (1), F 0.1174 / 0.2608 (1), G 1.9638 / 2.9366 (51 and two run fees), C4 0.8911 / 1.3426 (23 and a run fee): **84 jobs, 4.2019 / 6.5827 USD against the cap of 9**. E costs no job. The worst case leaves 2.42 USD for a resume or a superseded attempt. The time: about 6 hours of wall clock in all (derived from m2's waits and run times): C3 1 h 15, D 25 min, F 11 min, two rounds of images 15 min each, G 2 h 15, C4 55 min.

**No package needs approval.**

## 2026-12-22 v2-s6-m3: phase 1 approved; the user's decisions and answers; four additions and three gaps of the degraded path, built before the first job

- **The advisor's review of phase 1: approved.** The advisor recomputed the plan (84 jobs, 4.2019 / 6.5827 USD) and read `configs/v2/score_sources.yaml` and `configs/v2/r12_repeats.yaml`: both are as the task asked. The points where the build differs from the task are agreed as built, except the factor of the time limit (answer 2). The five commits are made and phase 2 runs without another stop, in the task's order. The stops and the cap of 9 USD are unchanged.
- **The user's decisions** (2026-12-22):
  - **[H]** Decision 6 also covers the K tick on the copy (C4), and a K tick of the smoke that is resumed or runs again after a supersede: each read through stage 6's door, recorded first.
  - **Decision 4 is the user's word for the deterministic setting**: the rule of `AGENTS.md` on torch's deterministic algorithms is widened to R12's update if the three conditions hold, on Linux only.
- **The answers to the four questions**:
  1. T4's labels: as [H] says. The door already opens for every attempt of the smoke's and the copy's K tick (a test holds it), so nothing changed.
  2. **The time limit of `c3-samples` is 3 times, not 1.5 times**, (the move's measured seconds + 147.2), rounded up to a minute. This is the advisor's correction of the task, made before any measurement: a limit guards against a task that hangs, and the plan's worst case, 1.5 times, is what the cost flag is for; the config's own ratio for this task was 60 minutes to a plan of 20. The task's planned minutes become the measured ones, and the cost flag stays at 1.5 times them. The entry above still says 1.5: it is superseded here.
  3. D and F may run beside C3, each on its own state.
  4. **A stopped task writes its own traces, built now and not in m4**, because m4 must not change the tick's code. It is a best effort: the platform documents no signal. m4's policy still rests on the run's own ERROR entry, and drill 8 reports which of the three traces appeared.

**The four additions.**

- **a. An alert line for a broken score source.** A flag of an update's signal or of a PSI also writes one line `score_source_flag` (`hmrec.tick_v2.job_signals`, in `o8-publish`), so that an incident can open in the week of the tick. It blocks nothing. A flag of the strength stays under the labelled rule (3 weeks in a row, `quality_alert`). m4 adds the policy. One comment of `configs/v2/score_sources.yaml` was changed for it after the advisor had read the file; no value was (sha256 `8057b28c…` in `configs/v2/tick.yaml`).
- **b. Every alert kind and what writes it** is the table of `docs/mlops_v2.md` §12.6: eight kinds, held by a test that reads the source files (`tests/unit/test_tick_v2_alert_kinds.py`). **m4 needs only policies and drills.** To make that true, the following was missing and was built now:
  - **a line for a failure outside a unit.** `guard`, `o7-decide` and whatever a task does before its unit begins wrote no alert line; a refused run would have left only the run's own entry. They write `step_failed` now;
  - **the degraded path's three gaps** (below);
  - **what the drills need of the tick's code** (below).
- **c. What m3's code can do with a state of m2** is the table of `docs/mlops_v2.md` §8.4. In short: load its releases, roll back, roll forward and withdraw, list its retention, compare and show what it committed, and read its shards. It cannot run a tick on it, continue one of its attempts, publish a week that closes one of its weeks, or read T4's labels for it. The service's loader has not changed since m2. On the laptop, the two manifests, the pointer and the two serving records of `results/v2_s6_m2/state_records` pass its checks, and the release commands find their targets in both directions (`tests/unit/test_tick_v2_read_releases.py`). In phase 2 one read-only job on `states/s6m3-releases` makes every check of a rollback to each release and loads the one the pointer names (`scripts/v2_tick.py --read-releases`). If one cannot be read, m3 stops: drill 5 and the live service depend on it.
- **d. F reports its true peak memory** beside the machine type's line of 25 GB.

**Three gaps of the degraded path** (`docs/mlops_v2.md` §10), found while listing the writers of the alerts. No run of m1 or m2 had a DCNv2 failure, so none of them showed.

1. **A failed `o4-dcn` would have stopped the whole loop**, the LightGBM arm included: kfp gives a dependency of a task inside a loop to the whole loop. So the design's sentence "if `o4-dcn` fails, no `o6-dcn` runs, and every shard still ends with its LightGBM scores" was not true of the compiled pipeline. A new short task, **`o4-ready`**, runs after `o4-dcn` even after its failure and says whether C is there; `o6-dcn` runs only if it is. A tick has 49 tasks now; the new one costs about 0.013 USD and no wall clock.
2. `o8-publish` would have failed on a week where one shard has DCNv2 scores and no Top-12s.
3. The tick after such a week would have failed in `c3-samples`, looking for Top-12s that some shards never wrote.

A test takes a made-up full-customer week through the degraded path, publishes it and closes it (`tests/unit/test_tick_v2_degraded.py`). The smoke runs the path where C is there; m4's drill 2 runs the other.

**What the drills need, built now** (`docs/mlops_v2.md` §15; `configs/v2/tick.yaml`, `drills`): their states and the note of their alert lines; two more places where a failure can be injected (the start of every unit; `o6-dcn` between its scores and its Top-12s); two options of a drill's run, a short time limit and a doctored copy of the inputs; the pipeline `tick-chains` and the comparison `remade-chains` for drill 7. All of them are refused on any other state, and the label door refuses m4 and every drill state. On paper, both bindings of the service's account cover every name a drill gives a state (30 names and what lies next to them, all below `states/s6`), as the user asked on 2026-12-22.

**Recorded, nothing to build.**

- **The strength of T4 is judged against V1–V4, which are not next to it.** Accepted by the user; stated as a limit in `docs/mlops_v2.md` §12.4 and in the report.
- **Drill 9 has two forms.** In the first, R12's vectors come from another checkpoint than the release names, and the trace refuses the release. In the second, every record names the wrong checkpoint consistently, the trace passes, and the signals and the alert line of (a) must catch it.
- **R12's losses of F1–T3 are copied first**, right after the commits: they live only in log lines that expire from about 2027-01-05.

**The plan, with what the approval added** (`results/v2_s6_m3/job_plan.csv`): one `o4-ready` a tick (3 jobs) and the reading of m2's releases (1): **88 jobs, 4.2540 / 6.6610 USD** (realistic / worst, computed) against the cap of 9.

## 2026-12-22 v2-s6-m3: phase 2, the first images; m2's releases can be read; `c3-samples` timed at full size; the score sources' limits, computed once

- **The first images** (tag `image-v2-s6-m3-1`, commit `0a83338`, after ci had passed on it): the pipeline image `sha256:65711d631c36fe0311bb9a951e6fb0223548c5191d91122f599c5f759c226b2e`, the GPU image `sha256:f23cc653d0cc129c0139749f519d642e63f8fb60d99da7d4aa4c33ce7fdaa45b`, the service image `sha256:0dda2343440ff53975aaedf4a629215bc17e73f95487dfefa9859d18cf91038c` (not deployed). They ran C3, D, F and the reading of m2's releases. By the user's answer 3, D and F ran beside C3, each on its own state.
- **m2's two published releases can be read by m3's code** (addition c; job `4883908269782859776`, 151 s, 0.0328 USD; `release_reading.csv` of `states/s6m3-releases`): `2020-09-16-a1` and `2020-09-23-a1` each pass everything a rollback to them checks (618 files, 67.4 and 66.5 s) and load for 1,371,980 customers with 12 articles each and 12 fallback articles, and the pointer names `2020-09-23-a1` with the manifest it had. The job read `states/s6m2-pipeline` and wrote only its own state. It took 151 s, above its planned worst of 90 s: each release's files are hashed through the mount.
- **Part F: the fixed move at full size** (job `1766291427735633920`, 513 s, 0.1115 USD; `move_timing.csv` of `states/s6m3-move`): 79.14 GB of the 18 shards of m2's T4 tick were read once, 8 files at a time, and moved in **421.2 s**, against 3,574 s in m2's K tick. **Every file of the 15 folders has the sha256 of the K tick's**: the rule was exact, and it holds. The table's 36.27 GB took 137.7 s with its writing, the wide table's 29.13 GB 95.5 s, R6's lists' 10.09 GB 48.7 s. **The true peak was 5.04 GB, against the line of 25 GB** (addition d). No label was read.
  - **The time limit of `c3-samples` is 29 minutes**: 3 × (421.2 + 147.2) s = 28.4 minutes, rounded up (it was 60). Its planned minutes for a full-size tick are the measured 9.5 (they were 20), so the K tick's plan is 4.3136 USD, 6.4553 at worst (it was 4.4505 and 6.6607). A test reads both numbers back from the table.
- **Part D: the history of the score sources** (`states/s6m3-history`; the tables are in `results/v2_s6_m3/state_records/s6m3-history/`): the update's signals of D2–T3 (14 weeks), the PSI of F2–T3 (10), the strength of F1–V4 (8), the gain of V1–T3 (7). The label sets of F1–F4 and V1–V4 were read through stage 4's door, each read recorded first, and nothing is selected from them; no label of a T week was read.
  - **A cross-check nobody asked for**: the strength of `tt_dot` equals stage 3's untrained R6-order baseline at depth 800 in F1–F4 (the four sums differ by at most 3.7e-12), because the 300 best candidates by R6's score are R6's own first 300. So the job measured what stage 3 defined.
  - **The limits** were computed once by the formula of decision 5 from the committed tables (`scripts/v2_score_limits.py write`), into `configs/v2/score_source_limits.yaml` (sha256 `f645ab81…`, pinned in `configs/v2/tick.yaml`), and committed before the final images and before any tick they judge. `docs/mlops_v2.md` §12.4 has the table. They are never changed after a result; a test recomputes them from the tables with the standard library.
  - **What the history shows about the rule, recorded and not acted on**: it is not flat. R4's neighbour overlap falls from 0.92 (F4) to 0.84 (T3), R6's from 0.85 to 0.79 and R5's norm from 0.288 to 0.265, and the PSI of `tt_dot` is highest in T3 (0.063). A drift of the season that goes on can raise a flag without a broken update. For `wals_dot` and `icf_pair_score` the PSI's limit of 0.1 is far above anything seen (0.0015 and 0.0025 at most), so for these two columns it is a coarse rule.

## 2026-12-22 v2-s6-m3: part C3, R12's update made again on V4; decision 4: all three conditions hold, so later ticks run R12's update under torch's deterministic algorithms

- **The control reproduced V4's record bit for bit** (`repeats_control.csv` of `states/s6m3-r12`, 16 rows): with the kept checkpoint, R12's vectors have the record's every value, the table, the panel, the wide table and both arms' scores have the record's sha256 in each of their files, the five Top-12s (864,420 places each) are equal in every place, and the five AP@12 sums differ by 0.0. So whatever differs below comes from R12's checkpoint alone.
- **The two deterministic updates are equal**: 18 of 18 tensors, largest difference 0.0. The three updates made as today differ from one another, from the deterministic ones and from the kept checkpoint in every tensor (0 of 18; largest differences 0.0036 to 0.0040; `repeats_tensors.csv`). The two files' sha256 still differ, because a checkpoint's metadata holds the training's measured seconds; so a rule on two trainings compares tensors, as `repeat-k` and `remade-chains` do.
- **Their time**: the slower deterministic update took 25.60 s against a mean of 28.52 s as today (0.90), its training alone 18.73 s against 17.50 s (1.07). The job's first update, one of the three as today, was the slowest (37.97 s; why was not measured); without it the ratios are 1.08 and 1.12.
- **What the update's noise does to V4** (`repeats_values.csv`, `repeats_spread.csv`; everything but R12's checkpoint held at the record's files):

  | V4's MAP@12 | record | as today, 1 | as today, 2 | as today, 3 | deterministic | spread of the three |
  |---|---|---|---|---|---|---|
  | the served order (the blend) | 0.038086 | 0.038092 (+0.016%) | 0.038088 (+0.004%) | 0.038091 (+0.011%) | 0.038091 (+0.011%) | 0.012% |
  | S2-f1 alone | 0.037220 | 0.037224 (+0.010%) | 0.037224 (+0.012%) | 0.037229 (+0.025%) | 0.037224 (+0.011%) | 0.015% |
  | DCNv2 alone | 0.037126 | 0.037124 (-0.006%) | 0.037126 (-0.002%) | 0.037132 (+0.015%) | 0.037131 (+0.013%) | 0.021% |
  | the pre-ranker's score | 0.033210 | 0.033202 (-0.024%) | 0.033202 (-0.023%) | 0.033203 (-0.019%) | 0.033204 (-0.017%) | 0.004% |
  | RRF | 0.023123 | 0.023123 (+0.000%) | 0.023123 (+0.000%) | 0.023123 (+0.000%) | 0.023123 (+0.000%) | 0.000% |

  - Over the three updates made as today, MAP@12 spreads by 0.012% for the served order and 0.015% for S2-f1 alone. Beside it, the seed noise of LightGBM, S2-f1 trained with three seeds, is 0.48% pooled over V1–V4 and 0.83% on V4 alone (`configs/v2/rank.lock.yaml`): the update's noise is far below it.
  - It changes lists all the same: of V4's 72,035 buyers, 1.8–2.1% get another ordered Top-12 of the served order than the record's, and 0.3–0.4% another set of articles. `seq_dot` moves on average by 0.005–0.007% of its mean value, and by at most 0.0007.
- **Decision 4** (`repeats_decision.csv`): all three conditions hold. **Tensors**: 18 of 18 equal. **Time**: 0.90 times today's update, and 1.07 times for the training alone, against at most 3. **MAP@12 of the served order**: 0.03809062 against the record's 0.03808630, 0.011% above it, against at most 0.5% below. **So the setting is adopted**: `r12_update: {deterministic: true}` in `configs/v2/tick.yaml`, from the final images on, on Linux only, and AGENTS.md §12's rule on deterministic algorithms is widened to it (the user's word for point 16). A test compares the config with the recorded table. It selects nothing about the model: the hyperparameters, the seed and the rows are the lock's. Part C4 follows: the smoke's K tick is trained twice.
- **The labels**: V4's label sets were read twice through stage 4's door, for the control's sums and for the evaluation, each recorded first (`label_access_control-check.csv`, `label_access_evaluate.csv`). The five updates read V3's purchases, each recorded first (`label_access_chain_r12.csv` of each checkpoint's state). Nothing else is selected from V4, whose labels chose stage 4's models: these values measure noise and are no new estimate of the system.
- **The cost**: 8 jobs, 0.9579 USD computed, against 1.0731 realistic and 1.6515 worst in the plan (1.2184 USD counting each job from its creation).

## 2026-12-22 v2-s6-m3: the final images, the smoke again, the K tick trained twice, the service's check; m3 is finished

- **The final images** (tag `image-v2-s6-m3-2`, commit `44fdb3e`, after ci had passed on it): the pipeline image `sha256:f6b0dcff9db9cfb90bc6cb9f3baf6261bf42b61dee82e3872d2493103f35d81a`, the GPU image `sha256:71f572c52ae68b74a5a6ee3ea81ea7e89e7b7d4c0ccac22c188ce6589815816b`, the service image `sha256:256d7399fef3fcfa8a33ce84efa2519830889e1590360f00115aad06330ba4eb` (not deployed). Every job from the smoke's bootstrap on ran from them, and m4 runs them too.
- **The smoke** (`states/s6m3-smoke`): both ticks were started by their schedules and succeeded at the first try. T4, `tick-20261222020500549`: 10:05:00 to 10:47:13 UTC, 23 tasks, 0.6915 USD with the run's fee. K, `tick-20261222030400545`: 11:04:00 to 11:49:29 UTC, 23 tasks, 0.8143 USD. Both rehearsal releases passed 14 of 14 checks, `trace` included. At K `c3-samples` took 328 s and `o8-publish` 81 s, against 386 and 199 s in m2's smoke. The retention listing for the closed T4 week names 355 files, 5,562,901,741 bytes, and deleted nothing. Each schedule was deleted after its run.
- **Its comparisons** (§14.3 of `docs/mlops_v2.md`, by their rules as they stood): all 62 judged rows passed. full-t4 5 of 5. full-close 7 of 7: T4's MAP@12 equals the evaluation's for all five orders, and K's pre-ranker and S2-f1 are sha256-equal to v2-s5-m2's. full-chains 4 of 4: R6 19 of 19 tensors equal, R12's `seq_dot` within 0.000093 of its mean (the limit is 0.001). full-k2 24 of 24: 67,946 (LightGBM) and 67,914 (the blend) of 68,984 customers get v2-s5-m2's ordered Top-12, and every difference that was traced starts at a column derived from R12. releases 5 of 5. The check of §7 17 of 17, without one value that differs.
- **The score sources' signals**: all 21 same-week signals of the T4 tick, all 23 of the K tick and the four strengths of T4 are written, and the PSI values were recomputed from the histograms and are equal. **One flag**: `psi:icf_pair_score` at K, 0.205 against the limit of 0.1, with its `score_source_flag` line in Cloud Logging. Nothing was broken: the smoke's customers are T4's buyers, so at K all of them had bought the week before. On shard S01 of m2's pipeline (76,222 customers, not chosen by a purchase) the same PSI is 0.0001 (`results/v2_s6_m3/psi_all_customers_s01.csv`; two external tables of the dataset, `s6m3_table_t4_s01` and `s6m3_table_k_s01`; 5,432,041,104 bytes processed). No limit is changed. **For m4**: on a copy of the smoke's state this flag appears in every K tick, so drill 9b must look for R12's own signals, not for any `score_source_flag` line.
- **The log lines**: all 23 tasks of each of the three ticks wrote lines, 1 to 65 a task (`log_lines_smoke_t4.csv`, `log_lines_smoke_k.csv`, `log_lines_smoke2_k.csv`); in m2's smoke K run 9 of 22 tasks had. The alert line of the flag arrived with severity ERROR in both K ticks.
- **The K tick trained twice** (C4): the copy's K tick, run `7886772235745099776`, was started by hand from the same images: 12:27:29 to 13:13:19 UTC, 23 tasks, 0.7890 USD, 14 of 14 release checks. The compiled specs of the two K runs differ only in the state's name (34 of 2,229 values). `repeat-k`: R12's parent, rows and 18 tensors are equal, which is its rule. Reported: R6 19 of 19 tensors equal, both LightGBM files sha256-equal, no value of `seq_dot` (53,221,342) or of R5's lists (6,898,400) differs, DCNv2 0 of 31 tensors equal with a largest difference of 0.0000017, and **both arms' Top-12 identical in order for all 68,984 customers**. m2's finding, that a second training of a week changes lists, is closed for R12's update; it was measured on the smoke's customers, not on all.
- **The service's check** (part E): run once against the live service on 2026-12-22 at 13:22 UTC (`results/v2_s6_m3/service_check.csv`, `service_check_times.csv`): 105 of 105 answers as expected. The first answer came after 19.6 s (the address, the token, a cold start), the other 104 in 129.9 s, 0.80 questions a second. A request took 1.16 s (median) and 7.6 s at most, the cold start; one later request took 7.1 s, which is not explained. By the service's own log lines an answer took 0.6 ms (median), 1.1 ms (95th percentile) and at most 7.1 ms inside it. No 401 came. The serving form was downloaded outside the repository in 28.8 s, at the first try, and deleted from the laptop after the check.
- **A second gcloud call hung.** The listing that ends the copy of the smoke's state did not end (no CPU time, its connection open); the copy itself was complete, and the same check, run again, took 16 s and found 0 differences. It is the second hang of 2026-12-22, after the download of m2's serving form, and neither is explained. The listing of a state now follows that download's rule: 120 s a try, up to 3 more tries, nothing of an ended try in the answer (`infra/operate.sh`, commit `bbdabb2`; the script is in no image).
- **The labels**: 26 reads, each recorded first (`results/v2_s6_m3/state_records/*/results/label_access_*.csv`): F1–F4 and V1–V4 once each for the signals' history; V4 twice for C3; V3's purchases five times for the five updates; T4 eleven times, five in each of the two K ticks and one by `c3-check`. No label of T1–T3 was read. Nothing was selected with them.
- **Supersedes and resumes**: none; all 89 jobs and all 3 runs succeeded at their first try.
- **The cost**: 89 custom jobs (69 of them tasks of 3 pipeline runs), 3.8829 USD computed (0.09 of it the runs' fees), 6.0179 USD counting each job from its creation, of m3's cap of 9; 1.091 GPU hours and 3.677 CPU hours. That is 0.91 of the realistic plan and 0.58 of the worst case (`results/v2_s6_m3/jobs.csv`, `job_plan.csv`). Stage 6 so far: 355 jobs, 17.0435 USD of its cap of 26. v2: 736 jobs, 82.1907 USD of its budget of 100.
- **The MLflow view** (`make mlflow-sync`, then `make mlflow-check`): 0 differences over 78 runs and 2,810 metric values. It holds 4 attempts and 4 releases more; the copy's state brings the T4 tick a second time.
- **Tests at the close**: `make lint` without an error; `make test-fast` 3,151 passed, 3 skipped, in 55.0 s.
- **What m4 starts from**: the final images above, the smoke's two states and `docs/mlops_v2.md` §12.6 and §15. m4 changes no code of the tick. It starts on the user's task.

## 2026-12-23 v2-s6-m4 starts: the alert policies, the nine drills, the close of stage 6; the user's seven decisions; the advisor's changes to the drills

- **The review of m3 passed.** The advisor recomputed every number of the report from `results/v2_s6_m3/` (89 custom jobs and 3 runs, 3.8829 USD computed, 6.0179 from creation; the smoke's 62 judged rows; the three conditions of R12's setting; the K week trained twice) and found the documents in step.
- **The user's decisions** (2026-12-23):
  1. **m4's cap is 6 USD computed** (it was 4). Stage 6's cap stays 26 (17.0435 so far). The agent stops and asks before a job that would pass m4's cap.
  2. **The alert policies are a second proposal of `infra/setup.sh`**: the advisor reads it, the user runs it. The user expects the drills' emails; every alert line of a drill carries the note.
  3. **A drill that shows a fault of the tick's own code stops m4**: it is reported and nothing is changed. A fix means new images and the smoke again, so the user decides between a fix and a recorded known fault.
  4. **No label set is read, and the door stays shut for m4.** Drill 7's two chain tasks read T4's purchases as update rows, recorded first. The copies carry what m3's smoke made of T4's labels (its samples, its committed values), and a K tick's open half trains on them as every K tick does. Nothing is evaluated, and nothing is selected.
  5. **A drill that failed on its own set-up** (its copy, its doctored file, its command) may be made again on its next name, at most twice per drill, each time recorded with the reason. A third stops m4.
  6. **The bill is read once in m4**, from an export the user makes as on 2026-12-17.
  7. **The two full-customer ticks are not run again with m3's code.** The close says at which scale each property was shown.
  - Unchanged: nothing is deleted before the end of the project (m4 lists). Nothing runs on `states/s6m2-pipeline` or its work states; drill 5 copies from them and reads them. The live service is touched only by its check. v1's demo is not touched.
- **What is frozen.** m4 changes no code of the tick: no file that m3's final images run for a tick, a release command or the service; nothing in `orchestration/`; no lock or frozen config; not `configs/v2/tick.yaml`, `tick_monitoring.yaml`, `score_sources.yaml` or `score_source_limits.yaml`. Every pipeline run and every job of the tick's own commands runs from m3's final images (`image-v2-s6-m3-2`, commit `44fdb3e`). m4 writes drill tooling, tests and documents. A tool that must run in the cloud and is not in m3's images runs from an image of m4's own, as a job of its own, never as a task of a run.
- **The advisor's changes to the drills** of `docs/mlops_v2.md` §15:
  1. Drill 1 takes the form that gives `input_check_failed` and then `step_failed` (the real `metadata.json`, a transactions file whose new week is cut), if its inputs cost little. The resumed run may be cancelled once `c1-ingest` has passed.
  2. Drills 1 and 8 are buyers-mode ticks, which m3's images have not run in the cloud: the plan says what such a tick meets for the first time, and what the fallback is.
  3. Drill 8's resumed run finishes the tick, and its lists are compared with a reference that needs no label; the rows say which parts must be equal and which are reported.
  4. Drill 2 runs the failure before DCNv2's training. The second form (one shard's `o6-dcn` after its scores) runs last of all drills, on drill 2's next free name, only if a name is free and the measured total plus its worst case stays within the cap. Gap 3 of §10 (the next tick closes a degraded week) cannot run without labels.
  5. Drill 9b has two steps: a scan of the kept R12 checkpoints, and a rule recorded before the scan runs (the least stale checkpoint with at least one of the two update signals outside its limit by one standard deviation of the history or more; if there is none, the oldest). The one deviation has no source: it keeps the drill's own value off the limit itself.
  6. Drill 5 also records the live pointer's sha256 and the live service's health answer before and after m4, and the drill service's memory at the switch if the operator can read it.
  7. One table of every alert kind: its writer, its policy, the drill that provokes it, what was seen. A kind that no drill provokes is listed as such. No second writer is built for it. An existing drill that could provoke one for under 0.1 USD without a change of the tick is proposed.
- **The parts**: A, the alert policies. B, the drills. C, the lists of every state, image, service, policy, schedule and table, and a proposed keep set. D, the close: a runbook, the report, the bill, the documents. **Phase 1** builds the tooling, tests it and plans; it runs no cloud job except read-only readings and listings, writes nothing to the bucket, and stops for the advisor's review. **Phase 2** starts after the review and the user's word that `infra/setup.sh` has run.

## 2026-12-23 v2-s6-m4: phase 1 built (no job run); the proposal of the policies, the drills' plan and tooling, what building them found, and where the plan differs

Phase 1 ran no cloud job and wrote nothing to the bucket. What it did in the cloud was read: logs, incidents, listings, a few small records, one Top-12 part, and gcloud's own dry runs of the copies. `docs/mlops_v2.md` holds the design as built (§12.6, §12.7, §13.5, §15, §18, §20); `configs/v2/drills.yaml` the drills; `configs/v2/stage6_close.yaml` the lists.

**A. The alert policies** (`infra/setup.sh`, section 9; a proposal until the user runs it).
- **Five policies**: `release_degraded`, `publish_refused`, `tick_cost`, `score_source_flag`, and a failed pipeline run. They have the form of the older ones (one log condition, the same email channel, at most one notification in 5 minutes, an incident closes after 30 minutes without a new entry), and their text names the runbook, the run and the note. No role, account, API or `infra/.env` name is new. `infra/teardown.sh` also removes v2's service and the drill service.
- **What each filter has matched** (30 days of logs, read on 2026-12-22): of v2's jobs, `step_failed` six times on 2026-12-18 and `score_source_flag` twice on 2026-12-22; of v1's drills on 2026-11-23, `step_failed`, `input_check_failed`, `quality_alert` and `prediction_set_load_failed` once each. **No entry exists yet** for `release_degraded`, `publish_refused` and `tick_cost`. The policy of `step_failed` already opened incidents for v2's lines: three on 2026-12-18, 13, 21 and 36 s after their lines.
- **The failed run's filter reads the run's own state**, not a severity: until then there were 40 ERROR entries for 9 failed runs, and exactly one entry a run names its state. **Whether a cancelled run writes an entry is not known**: no run of the project ever ended `CANCELLED`, and Google's pages list the state without saying so. The filter does not match one; drill 1's cancelled run will show what is written.
- **Both bindings of the service's account cover the drill states** (names that begin with `states/s6`), and the operator already has what the drills need, on paper: nothing is added.

**B. The drills.**
- **The tooling**: `hmrec.drills` with `scripts/v2_drill.py` (the copies' rules, the doctored files, `guard`'s preview), `scripts/v2_drill_scan.py` (the scan and the agreement of drill 9b, in m4's own image) and `scripts/v2_drill_results.py` (the evidence and the judge, on the laptop); the drill commands of `infra/operate.sh`, which write only below `states/s6m4-drill-`, never over an object, and delete nothing. Two older commands changed for drill states only: `v2-submit` gives a job there the note, and `v2-download-records` also brings `.failed/`.
- **What was already tried without a cost**: gcloud's own dry run of the 24 copies whose source exists (drill 1 copies from drill 8's bootstrap, made in phase 2) lists exactly the keys the rules name, and the sources' records give the sha256 of every object left out. `v2-drill-copy` makes this check itself before it copies anything; every doctored file was made once on the laptop from the real records; `guard`'s own function was run on the copies as they will be (drills 3, 4 and 9a: attempt 1 goes on with only `o8-publish` left; 6: `c2-evaluate` too; 2 and 9b: the five tasks of the close half finished, five shards to run; 2's second form: shard S03 only); the evidence code read the real incidents, lines and run descriptions of m1 to m3.
- **The spec stays the smoke's**: the spec compiled from m4's code for the smoke's own K tick equals the one Vertex AI holds of that run in all 1,881 values, and each drill's spec differs from it only in the state's names, the note, and the one option the drill uses.
- **The scan**: 16 checkpoints from the one after T3 back to the base, a control row, R6's two signals beside R12's. The rule in numbers: `item_cosine:r12` at most 0.9791 or `neighbour_overlap:r12` at most 0.8662 (derived from `configs/v2/score_source_limits.yaml`). Both were recorded here before the scan ran.

**C. The lists** (`hmrec.stage6_close`, `scripts/v2_stage6_close.py`, two read-only commands of `infra/operate.sh`). They are made after the drills. A trial on 2026-12-22 (16:15 UTC) found 57 folders with 48,909 objects and 628.96 GiB, about 12.58 USD a month, and a keep set of 91.15 GiB, of which 78.37 GiB are K's 18 shards. It found 117 images, of which 31 are named by no record, and 14 BigQuery tables. (`docs/status.md` had listed 12.)

(These are the sets as reviewed; the keep set was corrected after the review, next entry.)

**D. The close**: the runbook (`docs/mlops_v2.md` §12.7) and the bill's tooling. The bill needs m4's own jobs and the user's export; the report follows the drills.

**Found while building:**
1. **A chain's checkpoint that is exactly one week old passes everything.** If the update's file were its parent's file, `item_cosine` and `neighbour_overlap` would read 1.0, and their limits have a lower side only; the checks `chains` and `trace` compare what the records say, not the files with one another. A comparison of the new file's sha256 with its parent's would see it at once. It is not built: m4 changes no code of the tick.
2. **An older policy opens one incident at a time.** Its lines carry no run, so a second `step_failed` within about 35 minutes opens nothing new. The order of the drills allows for it, and the new policies tell runs apart.
3. **In a run whose first task fails, the later tasks are never started** (Vertex AI does not trigger a task whose upstream was not triggered, although it may ignore an upstream that failed). So drill 1's first run has two jobs, and its resume has no finished task to skip but `guard`'s; drill 8 shows the skipping.
4. **Two dry runs of `gcloud storage rsync` from one source at the same time shared one temporary listing** and gave a wrong list. The drill copies set a folder of their own per command. `v2-copy-state` has the same weakness, but compares every file afterwards.
5. **No tick can follow K on this pipeline's state as it is**: the data end on 2020-09-22, and m3's code does not continue a state of m2 (`docs/mlops_v2.md` §8.4). The keep set therefore has K's shards on a row of its own.
6. **The benchmark states** of `docs/mlops_v2.md` §13.3 are v2-s1-m0's, not v2-s1-m2's; corrected.

**Every point where the plan differs from the task or from §15 as m3 left it:**
1. Drill 1's inputs keep the new week's first two days (up to 2020-09-10), so both rules of the check fail. Its `lines` row covers the first run; what the cancelled run writes is reported.
2. Drills 3, 4, 6 and 9a run their one task as a job, on `guard`'s plan of the copy, not as a pipeline run: it is the cheapest form, and drills 1, 2 and 8 show a failed run's own entry.
3. Drill 2's run ends `FAILED` although the release is published (§10): this is expected and is a row.
4. Drill 5's pointer cannot end byte-identical, as §15 said: the file holds the time, the job and "rollback". The row asks for the same release, state and manifest sha256.
5. Drill 6's history is made up whole: four weeks, because a rule needs four and the state has none of its own.
6. Drill 8 cannot use `--compare t4`, whose sixth row needs an injected failure. The drills' judge compares the same folders by sha256.
7. Drill 9a's vectors are the right ones, and only the records of S03 name another checkpoint: the trace compares records.
8. Drill 9b has a second job of m4's own image, the share of the changed lists: `repeat-k` refuses any other state. The scan has a control row that the task did not ask for: if it does not give the smoke's own values, no checkpoint is chosen.
9. On a copy of the smoke every publish writes the `score_source_flag` line of `psi:icf_pair_score`, also a refused one. So drills 3, 4 and 9a open incidents of that policy first.
10. The copies are made by `v2-drill-copy`, by rules, not by `v2-copy-state`, which copies whole states only.
11. m4 builds more than drill tooling: the package and the script of the lists and the bill, which read and describe.
12. The keep set has two additions beside the task's list: the tables that close a door to T's labels, and the models the three locks name (0.56 GiB).
13. The MLflow view leaves the drills out: it reads the pipeline states that `configs/v2/tick.yaml` names, and a drill's releases are not the pipeline's.
14. The export of the bill should start on 2026-12-17: stage 5's last job ended the day before, and a day of the bill is a day in Pacific time.

**The plan as reviewed** (33 rows; the tables of `results/v2_s6_m4/` hold the plan after the review, next entry; USD computed, realistic / worst): drills 3, 4, 9a and 6 0.0261 / 0.0391 each; 7 0.1400 / 0.1950; 5 0.0652 / 0.0978; 1 0.1289 / 0.1633; 8 0.6823 / 0.9934; 2 0.5086 / 0.7478; 9b 0.7342 / 1.1580; 2's second form 0.0969 / 0.1304. **105 jobs and 8 runs, 2.4605 / 3.6421 USD against the cap of 6.** The worst case leaves 2.36 USD for drills made again. The copies take 19.41 GiB, and the drills add 43.56 GiB in all, about 0.87 USD a month. 307 minutes of wall clock one after another.

**Proposed for the two kinds no drill provokes** (not built; for the advisor's answer): `prediction_set_load_failed` in drill 5, by creating the drill service before the state's pointer object is written (no cost); `tick_cost` on drill 3's next free name, by two made-up rows of killed tries (one job, about 0.03 USD).

**No package needs approval.**

## 2026-12-23 v2-s6-m4: phase 1 approved; the user's five answers; the advisor's four corrections; what they changed before any row ran

- **The review.** Phase 1 is approved. The advisor recomputed the plan from `results/v2_s6_m4/` (33 rows, 105 jobs and 8 runs, 2.4605 / 3.6421 USD; 43.56 GiB; 307 minutes), read every changed line of `infra/setup.sh`, `infra/teardown.sh` and `infra/operate.sh`, and read `configs/v2/drills.yaml` and `configs/v2/stage6_close.yaml`. The tick's files, `orchestration/` and the four frozen configs are as m3 left them. The fourteen differences of the entry above are agreed.
- **The proposal of `infra/setup.sh` is agreed as written.** The user runs it after m4's commits and the agent's word that the failed-run policy finds its field. **The field is there** (read on 2026-12-23, read-only): all nine entries that the policy's filter matches hold `jsonPayload.pipelineJobDisplayName`, the name the run was submitted with (`results/v2_s6_m4/failed_run_entries.csv`). So neither the extractor nor `hmrec.drills.evidence` changed. Two facts were added to `docs/mlops_v2.md` §12.6: a log policy opens at most 20 incidents a day (m4's most on one policy is 7), and every run of a drill needs a name of its own, because two runs of one name within half an hour would share an incident.
- **The user's answers**:
  1. **`prediction_set_load_failed` is provoked at the start of drill 5**, with rows of its own: the line with the note; v1's policy opens its incident; 503 before the pointer is written and 200 after it; the seconds between the pointer's write and the first 200 (reported). Drill 5's own series starts after the first 200, so its row `no_failure` keeps its meaning. If the service cannot be created without a pointer, the pointer is written first and the kind is listed as not provoked: no remake is spent on it.
  2. **`tick_cost` is provoked by a check of its own**, not a try of drill 3, once drill 3 has passed: the cost signal above the worst case; one line with the note; its policy's incident; the release published with every check passed. It is reported as what it is: the rule, the line and the policy on made-up tries.
  3. **K's 18 shards stay out of the keep set**, on a row of their own with their size. No tick can follow K. The user decides at the end.
  4. **The bill's export**: grouped by SKU, from 2026-12-17, made at least one full day after the last drill ended (the report's day is a day in Pacific time). When only the bill is missing, the agent reports and waits for it. The bill's table and the merge come after it.
  5. **A drill's three names** go in one order: its own remake first, a fallback second, an added form or check last (drill 2's second form, the check of `tick_cost`). If the names run out, what is last is listed as not run.
- **The advisor's four corrections** (no row had run):
  - **a. Drill 9b, row `scan_values`.** The cosine keeps rule 9. The overlap does not: it is a mean of counts, one neighbour of 20,000 moves it by 5.0e-5, fifty times rule 9's tolerance, so two encodings of one checkpoint that differ in a float's last bit could fail the row with nothing wrong. The rule is now: a signal that the scan put a deviation or more beyond its limit is flagged by the tick; the overlap's two values are reported with their difference. **The question whether the scan's kept vectors and the tick's were made by the same code on the same kind of machine**: by the same encoding code, all 16; on the same kind of machine, 12 of them (F1 to T4; `c4-highcpu-16`, 13 threads); the 4 that predict D1 to D4 were encoded on the T4 GPU (`docs/mlops_v2.md` §15.4).
  - **b. Drill 5, `watch.follow_seconds`: 120, not 80.** 80 was the plan, one poll period and one measured load, with 0.4 s to spare. A limit guards the rule and is not the plan: 60 + 3 × 19.6, rounded up, by the factor of the tick's own time limits; it has no other source. The plan (79.6 s) and the limit are both reported.
  - **c. The keep set missed what a rollback reads.** A rollback's check reads every file that its target's manifest names, by its key below the bucket. The T4 release's 618 files (0.062 GiB: three models and the two served orders) lie in `states/s6m2-pipeline-20200916-a1`, which the set left out: after such a clean-up a rollback to T4 would have been refused. They are a row of the set now, and `scripts/v2_stage6_close.py bucket` checks every key of both releases' manifests against the listings and the set, and stops if one is not kept. On the listings of 2026-12-22 every one is (`results/v2_s6_m4/lists_2026-12-22/rollback_files.csv`). The set is 12.84 GiB; K's shards beside it are 78.37 GiB.
  - **d. Finding 1 of the entry above names the wrong remedy.** A comparison of the new file's sha256 with its parent's catches a copied file only. Two trainings with equal tensors give files with different sha256 (m3: the metadata holds the measured seconds), so an update that trained nothing would pass it. The designed check compares the tensors, or gives the limit of `item_cosine` an upper side, a cosine of exactly 1 being a flag (`docs/mlops_v2.md` §16.2). It is not built.
- **Also**: the runbook says that a run which published a degraded release ended `FAILED` and is not resumed (`guard` finds the week published); drills 3, 4, 6 and 9a as jobs are agreed, and "a refusal inside a pipeline run" stays on the list of what is not shown; if the scan's rule falls back to the oldest checkpoint and the tick then flags no signal of R12, that is a finding on the reach of the monitoring and does not stop m4.
- **What this changed in the tooling** (built and tested after the review, before any run):
  1. `configs/v2/drills.yaml`: the entry `cost` with its rows and two made-up tries; the four rows of drill 5's start; the corrected rules a and b; the copy rule `publish-work-passes`. A publish that passes opens more than a refused one, every shard's R1 lists and the samples of its training window, so this check copies 1.27 GiB, not the 0.49 of drill 3.
  2. `scripts/v2_drill_results.py`: the actions `opening` (both routes asked until both answer) and `pointer` (when the bucket got the pointer, read before a move replaces it); the judges of the new rows.
  3. A line of the drill service stands in the tables as "(the drill service)": its name is private.
  4. gcloud's dry run of the four new or changed copies lists exactly the keys their rules name, as it did for the 24 before the review. Drill 1's copy still waits for its source, drill 8's bootstrap, which phase 2 makes.
  5. **One change of `infra/operate.sh` that the review did not see**, found by a test under load: `v2_limited`, the time limit of a read (m3), set the trap that ends the limited command only after the command had started. A stop of the script in that moment ended the script and left the command running. The stop is noted from the start now, and acted on as soon as the command's group is known. A test holds the script in that moment: the old function left the command, the new one ends it. The function limits reads on the laptop; it is in no image.
- **The plan now** (`results/v2_s6_m4/`; 34 rows): **106 jobs and 8 runs, 2.4866 / 3.6812 USD** against the cap of 6. The check of `tick_cost` adds one job, 0.0261 / 0.0391 USD. The copies take 20.68 GiB, and the drills add 44.84 GiB in all, about 0.90 USD a month. 320 minutes one after another: the check adds 9, drill 5's start 4.
- **Phase 2 starts** after the user's word that `infra/setup.sh` has run. The stops and the cap are unchanged.

## 2026-12-23 v2-s6-m4: infra/setup.sh stopped at its tenth policy; what exists now; the fix, a second small proposal

- **What happened.** The user ran `infra/setup.sh` as pushed with phase 1 (`e9c775d`). Section 9 left the five older policies as they were and created four of the five new ones: `release_degraded`, `publish_refused`, `tick_cost` and `score_source_flag`. The fifth, the failed run's, was refused five times with "`display_name` must not be more than 100 characters", and the script stopped. Sections 10 and 11 did not run again; they hold nothing new.
- **What exists now** (read on 2026-12-23, read-only): nine policies, each enabled and with one channel. No drill has started.
- **The cause** (the advisor's reading, confirmed). A policy's file holds two names. The policy's own has 34 characters. Its condition's was "a log entry with " and the whole filter: 116. No name of the nine others has more than 60. The audit log holds four creations (01:49:42 to 01:49:59 UTC) and five refusals (01:50:04 to 01:50:56 UTC), each refusal with this message and with the long name. Google's reference gives 512 characters for a policy's name and no limit for a condition's; its table of limits has none either.
- **Who missed it.** The agent made the name from the filter and did not count it. The tests build each policy's file and compare its fields, with a stand-in for the call to the API; none measured a name. The advisor read the line in his review and did not count it either.
- **The fix** (`infra/setup.sh`; no cloud job; the user runs it):
  1. `v2_alert_policy` takes the condition's name as an argument of its own. The failed run's is "the last entry of a pipeline run that failed", 44 characters. The four others pass the text they had, so their JSON does not change by a byte: a policy that exists is left as it is, and the script has to go on describing it.
  2. `alert_policy`, through which all ten policies pass, compares both names with 100 characters before its first call, and stops with a plain message.
  3. `tests/unit/test_infra_rules.py`: both names of all ten policies, built from the script as it stands, have at most 100 characters; the four created policies are built byte for byte as the first run's script builds them (`tests/fixtures/alert_policies/`, with a made-up channel); a name of 101 characters stops the script before any call. With the first run's script the first of these tests fails.
- **How far "what the first run sent" is shown.** The names, texts, filters and extractors of the four files match the four accepted requests in the audit log, one request each (Cloud Logging compares without regard to case). The log keeps no `alertStrategy` for any of them, so the 5 minutes between notifications and the 30 minutes until an incident closes rest on the script alone.
- **What is not shown.** The API may name one error at a time, so a second refusal of this policy cannot be excluded. Its file has the form of the four that were accepted. What differs is the filter, which has matched nine entries in Cloud Logging, and the field its `run` is read from, which all nine hold.
- **Next.** The advisor reads the change in the script, and the user runs it again. Expected: nine policies "exists", the failed run's created, nothing new in sections 10 and 11, and "10 alert policies exist (10 expected)". A rehearsal of section 9 on the laptop gave this, with a stand-in for gcloud that refuses long names; with the first run's script it gave the first run's refusal. Phase 2 starts after the user's word, as agreed. Nothing else changes.
- **Found on the way, not changed here: `infra/operate.sh v2-log-entries` ignores its time span.** It reads oldest first, and gcloud's `--freshness` works only newest first. So the runbook's "every alert line of 2 days" gives the oldest 20 lines of the whole log instead, and once there are more than 20 the newest are missing. A filter with a `timestamp` and a higher limit reads the right ones. The evidence of the drills is read with this command, so it is corrected before the first drill's lines are read.

## 2026-12-23 v2-s6-m4: phase 2 starts; ten policies exist; v2-log-entries reads its time span

- **The user's word**: `infra/setup.sh` has run a second time and ended with "10 alert policies exist (10 expected)". Listed read-only: ten policies, each enabled and with one channel; the failed run's was created at 2026-12-23T04:47:45Z (`results/v2_s6_m4/policies_2026-12-23.csv`). Phase 2 starts.
- **`infra/operate.sh v2-log-entries` is corrected**, as the entry before this one announced. It reads the entries newest first, which is the only order in which gcloud keeps to a time span, and turns them round, so they still come oldest first. It returns the newest 200 (it was the oldest 20), and says on standard error when that limit is reached. A test runs the command with a stand-in for gcloud. On the real log, 2 days now give the two lines of m3's smoke; before, they gave lines of 2026-11-23 too.
- Three other commands of the script have the same flaw and are not changed: `service-logs` and `alert-lines` are v1's, and `v2-service-logs` is read with a text that only few lines hold. The commands that read one job's or one run's lines are not touched by it: the job or the run is their span.
- **m4's own image**: the tag `image-v2-s6-m4-1` on `49bface`, whose ci passed. It runs the scan and the agreement of drill 9b and nothing else.

## 2026-12-23 v2-s6-m4: the drill commands go on after a network error (before any drill ran)

- **Why**: this machine's connection to Google failed in bursts: 7 of 45 handshakes measured in 20 minutes ended without an answer, and the others took 0.6 to 12 seconds. The check of drill 3's copy failed on one, with nothing copied. A copy that breaks halfway would cost one of a drill's three names, because a copy never goes into a state that holds an object.
- **What**: `v2-drill-copy` makes its dry run and its copy again after an error, up to 3 times, by the rule of the reads. `v2-drill-put` and `v2-drill-object` can be run again.
- **What they may do does not change**: gcloud leaves an object that exists as it is (`--no-clobber`, or a precondition that refuses it), every object is compared with its source at the end, and only then is it recorded, once. Tests run the commands with a stand-in for gcloud that fails.

## 2026-12-23 v2-s6-m4: drill 5 is made again, because two of its questions never left this machine

- **What happened** (`results/v2_s6_m4/watch_s6m4-drill-5.csv`). The drill's two moves went as planned. The service answered from the other release 18.6 s after the rollback and 15.4 s after the move forward (the limit is 120 s, the plan 79.6 s), and `guard`'s answer did not change. But 2 of the series' 452 questions got no answer. Each ended after 5.006 s without an HTTP status, one before the first move and one between the two. So the committed rows `no_failure` ("every question of the series got HTTP 200") and `right_lists` do not pass.
- **It was not the service** (`reached_s6m4-drill-5.csv`). In the time of the series Cloud Run's own request log holds 450 requests and the service's own lines 450, every one with status 200: as many as there were answers. Neither log holds a request in the two spans of 5 seconds. The questions' connections failed on this machine's side, as in the entry before this one.
- **Decision: the drill is made again** on its next name, `s6m4-drill-5-r2`, by the user's decision 5: what failed is the drill's own command. Its rules in `configs/v2/drills.yaml` are not changed, and the first try's table keeps its two failed rows. It costs two jobs more (the plan has 0.0652 USD realistic and 0.0978 worst for them) and a copy of 0.29 GiB.
- **What is corrected**: `infra/operate.sh v2-ask`. curl says how much of a question it sent. If that is nothing, and no transfer had begun, the question is asked again, up to 3 times, and each time is said on standard error. A question that was sent and got no answer is shown as before and never asked again: that can be the service. Tried on the laptop against local servers: a connection closed before its handshake, a proxy that gives up and a refused connection all show 0 bytes sent; a server that reads the question and closes shows 78.
- **What is added**: the table `reached_<state>.csv` (`hmrec.drills.reached`). It is reported and judges nothing. `v2-log-entries` now shows a request's status too, never its address, which holds a customer id.
- **When**: not before the incident of the first try's `prediction_set_load_failed` line has closed. v1's policy takes only the note from a line, so while that incident is open a second line would open none.
- The check of the live service at the end of m4 asks through the same command.

## 2026-12-23 v2-s6-m4: drill 5's second try, and why it is made once more; an upload that stood still

- **The second try's moves** (`results/v2_s6_m4/watch_s6m4-drill-5-r2.csv`): 355 questions in 476 s, every one answered 200 with the right list. One of them was asked again, because its connection failed before anything was sent; the platform's log and the service's hold 355 requests each, none failed (`reached_s6m4-drill-5-r2.csv`).
- **What did not come is a new incident for the service's line.** The first try's incident closed at 10:17:59 UTC. The service, started on the new state, wrote its `prediction_set_load_failed` line at 10:18:47, 48 s later, and Cloud Monitoring **opened the closed incident again** instead of a new one: at 10:18:24 the API gave its state as CLOSED, and at 10:28 the same incident as OPEN, with its old times. Google documents this for metric policies: within about a minute of the closing the closed alert is reopened and notified again, later a new one is opened ([Alerts for metric-based alerting policies](https://docs.cloud.google.com/monitoring/alerts/incidents-events)). So the committed row `load_failed_incident` ("opens an incident after the line") does not pass.
- **It was the drill's set-up**: the agent started the service as soon as the incident was closed, without a margin. Neither the policy nor the service did anything wrong.
- **Decision: drill 5 is made once more**, on its last name, `s6m4-drill-5-r3`, by the user's decision 5 (this is the second remake; a third would stop m4). The rules stay as committed, and the two earlier tries stay in the tables with the rows they failed. It costs two jobs and a copy of 0.29 GiB. The service is started at least 3 minutes after the incident has closed. The same margin holds for drill 1's `step_failed` line.
- **For the runbook** (`docs/mlops_v2.md` §12.7): a line that comes within about a minute of its incident's closing shows as the old incident, open again.
- **An upload stood still, twice.** Drill 1's inputs did not arrive at first: gcloud's upload of 775 bytes had written its object and then waited for 16 minutes, and the next one waited before its first byte. In both, gcloud's parent process and its worker process waited for each other and no transfer was open. `infra/operate.sh` now writes a drill's files through `v2_write_once`: one process and one thread (gcloud then uses no worker), a time limit by the file's size, up to 3 more tries, and no composite upload, which would write parts outside the drill's state and leave an object without an md5. The two hangs of 2026-12-22, which m3 could not explain, may have been the same; that is not shown.
- **Every mask of `infra/operate.sh`** now replaces the bucket's name before the project's, with a test on made-up names: two names can share a part, and neither may be left half shown.
- **Drill 9b's checkpoint** (`results/v2_s6_m4/stale_scan.csv`, one job of 121 s): the scan's control gives the four values that the smoke's K tick recorded. By the committed rule the drill serves **the checkpoint that predicts T1**, four weekly updates behind the one a K release should hold. It is the least stale one with a signal of R12 a deviation or more beyond its limit: `neighbour_overlap:r12` 0.8545 where at least 0.8796 is expected (1.88 deviations), `item_cosine:r12` 0.9791 where at least 0.9824 is expected (0.98 deviations). **The three that are one, two and three updates behind are inside both limits**: the signals of the update would not notice them. The first of the three is the T4 release's own checkpoint, whose cosine with itself is 1, which is what an update that trained nothing would give (`docs/mlops_v2.md` §16.2 has the check for it, designed and not built).

## 2026-12-23 v2-s6-m4: drill 2's second form is made again, because its copy had left out a folder that the decision needs

- **What happened** (`results/v2_s6_m4/acceptance_s6m4-drill-2-r2.csv`; run `7250383701681373184`, 598 s from start to end, 0.0675 USD computed). Shard S03's `o6-dcn` failed on purpose after its scores, as planned. Then `o7-decide` answered `stop`, not `lightgbm`. The publish was not triggered, the run ended `FAILED`, and the pointer still names the T4 release. Eight of the nine committed rows do not pass; `close_kept` does.
- **It was the drill's copy.** `o7-decide` reads the state, and `lightgbm` needs every shard's order of S2-f1 alone (`final_test/top12-lightgbm-alone/<shard>`, `docs/mlops_v2.md` §10). S03's was missing. In the smoke `o5-shard-s03` had written it: its `task.json` names the three files and their record. The copy's record lists the four as left out, because the rule's glob `final_test/top12-*/S03**`, meant for what `o6-dcn` writes, matches that folder too. In a tick this cannot happen: `o5-shard` writes its record last, after the order.
- **The tick did what its rule says**: a shard without an order means no release. That is no fault of its code, and it is the third answer of `o7-decide`, seen on the way.
- **Why it was not seen before the run.** The play of the judge's test wrote all five shards' orders itself, and `guard`'s answer on the copy names the units that are left, not what they will read.
- **Decision: the form is made again** on drill 2's last name, `s6m4-drill-2-r3`, by the user's decision 5: what failed is the drill's own copy. If this one fails on its set-up too, no name is left and the form is listed as not run (the user's answer 5). It costs about the plan's 0.0969 USD again (worst 0.1304) and a copy of 2.0 GiB.
- **What is corrected, before the run.** `configs/v2/drills.yaml` gets a rule of its own for the third name, `one-shard-work-again`, which names the five orders that `o6-dcn` writes. The rule of the second name stays as it was, and so do the nine acceptance rows. On the smoke's listing the new rule leaves out, of S03's `final_test/`, exactly the 24 files that `o6-dcn-s03`'s record names.
- **What is tested now**: the tick's own `o7-decide` and `o8-publish` run on what each of the two rules leaves of a made-up tick. The old rule gives `stop`; the new one gives `lightgbm` and a published, degraded release that the service's loader reads. The judge now gives a run that published nothing its rows, instead of ending with an error.

## 2026-12-23 v2-s6-m4: what the drills showed

- **Every drill passed every one of its committed rows** (`results/v2_s6_m4/acceptance_<state>.csv`; the table is in `docs/final_report.md` §10.5). Drill 5 passed on its third try, drill 2's second form on its second. No drill showed a fault of the tick's own code, no policy failed to open its incident, no grant was refused, and nothing was deleted.
- **Two drills were made again, each time for their own set-up** (the entries before this one): drill 5 twice, and drill 2's second form once. No other drill was made again, no run was resumed for a reason outside a drill, and no attempt was superseded.
- **What the drills taught about the system**, and what is done about it:
  1. **A stale checkpoint of R12 is seen only from four weekly updates back on.** Drill 9b's scan put the checkpoints one, two and three updates behind inside both limits. The drill served the one four updates behind. All 14 checks passed, the release was published, and `item_cosine:r12` and `neighbour_overlap:r12` flagged it, at exactly the scan's values. **What would see the younger ones too is in the file already**: the checkpoint of every weekly update names in its own metadata the week it was trained on (`trained_week` for R12, `fold` for R6), the loaders drop it, and the check `chains` compares records only. Set against the week that a release closes, it shows a stale file of any age, without a threshold. The check that phase 1 designed, the new tensors against the parent's, shows only an update that trained nothing. `docs/mlops_v2.md` §16.2 now describes both; neither is built, because m4 changes no code of the tick.
  2. **A cancelled run tells nobody.** Drill 1's second run ended with one log entry of the state `PIPELINE_STATE_CANCELLED` and severity INFO, no error entry and no incident. Who cancels a run knows it; a run that the platform cancelled would be silent. Not changed.
  3. **A task that is stopped before its program starts writes nothing.** The two chain tasks that drill 1's cancellation met had only the platform's own lines. A task killed at its limit, as in drill 8, left all three traces.
  4. **The policies that take only the note from a line hold one incident for all runs** (`step_failed`, `input_check_failed`, `quality_alert`, `prediction_set_load_failed`). A second failing run within about 35 minutes sends an email at most and opens no incident of its own. The failed run's policy, which takes the run's name too, does open one. Not changed: every failed run has that second policy.
- **One comparison more in `spec_differences.csv`.** Before drill 1's second run the tool refused the spec: 34 values, all of them two folders of the mount, were not the smoke's. The saved copy of the smoke's definition had been written with an older form of the mask of `infra/operate.sh`, which was changed on the same day. The definition was read again, the comparison passed (0 unknown differences), and only then did the run start.
- **A fault of a helper script outside the repository** delayed drill 5's second move by 9 minutes: it read the first job's id twice from one answer and waited for a job that does not exist. The series of questions went on meanwhile, so the drill lost nothing.
- **The upload times in the list of images were the laptop's local time.** `infra/operate.sh v2-images-list` printed what gcloud gives by default, under a column named `created_utc`. It asks for UTC now (all 120 times moved by exactly 11 hours, nothing else changed), and `hmrec.stage6_close.images` refuses a time without the mark. `results/v2_s6_m2/registry_images.csv` has the same fault: it is a record and is not edited, so its `created_utc` is to be read as UTC+11.
- **A reported number of drill 9b was half of the true one.** The agreement job counted 137,968 customers: it read every folder of an arm's Top-12s, and in a K tick's work state one of them holds the lists of the closed week, T4, which the copy shares with the smoke (14 files an arm, equal by size and md5). Its counts of changed lists are right, so the shares over K's 68,984 customers are 68,529 (99.34%) for the LightGBM arm, 68,891 (99.87%) for DCNv2 and 68,776 (99.70%) for the blend, not 49.7, 49.9 and 49.8%; the articles in common are 10.31, 9.95 and 10.15 of 12 on average (each twice the table's mean less 12). The row has no rule, so the verdict does not change. `stale_agreement.csv` and `acceptance_s6m4-drill-9b.csv` stay as they were written; `hmrec.drills.cloud` now reads the shards only, and its test holds a folder of T4.
- **Labels**: none was read. The purchases of T4 were read twice, by drill 7's two chain updates, each recorded first.
- **Cost**: 123 custom jobs and 9 pipeline runs, 2.4005 USD computed of the cap of 6, against 2.4866 realistic and 3.6812 worst; 4.6312 USD counting each job from its creation. The three tries that did not pass cost 0.1459 USD of it (derived).
- **What `1 different` means in one committed row.** `acceptance_s6m4-drill-7.csv` says of its row `untouched` "2 listings of the smoke's K work state, 1 different" and that it passed: the two listings have one distinct value, so they are equal. The judge now writes "all equal", as in drill 5's three tables, which were written after the change; no verdict changed.

## 2026-12-24 v2-s6-m4 is accepted: the emails, the drills' records, and what follows

- **The advisor's review of m4's phase 2**: accepted as reported. The numbers of `docs/final_report.md` §10.5 were computed again from `results/v2_s6_m4/` and the branch's history, and they agree.
- **The emails** (the user's word): the user checked the alert emails against the 25 incidents, policy by policy. Emails of all nine policies arrived, and the counts are in order.
- **The drills' records are committed**, because §10.5 quotes numbers that no committed table held. `results/v2_s6_m4/state_records/<state>/` holds what the judges read, unchanged: each state's tables (`results/`), its task records, failed tries, attempts and refusals (`weeks/`), its pointer, each release's `manifest.json` or `withdrawn.json`, and the 34 output records that a judge reads besides. That is 1,954 files of 28 states.
  - **Left out**: what no judge reads. These are the records of the 12 bootstraps, of the other output folders, and of the jobs' starts and ends. Nothing was left out for the publication rules: the files hold no private name, no path of a mount or of this machine, no address and no email.
  - **Checked**: every judge ran again on the committed copies, with the committed records of m3's smoke, m2's pipeline and stage 5's T4 as its references. All 136 verdicts are the committed ones, and 135 rows are equal word for word. The one that differs is drill 7's `untouched`, whose wording changed after its table was written (the entry before this one).
- **The user's decision on m4's first finding**: the two checks of `docs/mlops_v2.md` §16.2 are built now, as a small milestone of their own, **v2-s6-m5**, before stage 6 closes. **On the second**, the cancelled run that tells nobody: it stays a stated limit, and m5 adds no policy.
- **The bill is read once, after m5.** This replaces the order of the user's answer 4 of 2026-12-23: m4 is merged into `main` without it, with no tag, and stage 6 closes with m5.

## 2026-12-24 v2-s6-m5 starts: a chain checkpoint is checked by what it says of itself; the user's six decisions; what m5 may change

- **Why.** m4 found that a checkpoint of R12 one, two or three weekly updates behind passes every check of a release and raises no signal. `docs/mlops_v2.md` §16.2 had designed two checks against it. The user decided on 2026-12-24 that both are built now, before stage 6 closes.
- **The user's decisions** (2026-12-24):
  1. **m5's cap is 4 USD computed.** Stage 6's cap stays 26 (19.4440 so far). The agent stops and asks before a job that would pass m5's cap.
  2. **T4's labels**: the K tick of m5's smoke reads them as m3's smoke K tick did, and nothing else does. `c2-evaluate` and `c3-samples` read through stage 6's door, each read recorded first; the two chain tasks read T4's purchases as update rows, recorded first. The door opens for v2-s6-m5 and for m5's smoke state only. No `c3-check`. The drill's state reads no label. Nothing is evaluated anew, and nothing is selected.
  3. **A chain checkpoint that fails one of the two checks stops the tick, and no release is made with it.** It is not a signal that only alerts.
  4. On m5's smoke and drill states the agent may supersede an attempt after a bug of m5's own code, **at most twice in m5**, each recorded with its reason; a third stops m5. A drill that failed on its own set-up may be made again on its next name, at most twice.
  5. **No full-customer tick runs with m5's code, and the live service is not redeployed** (decision 7 of 2026-12-23 stands). The close says at which scale m5 was shown.
  6. The bill is read once, after m5.
  - Unchanged: nothing is deleted before the end of the project. Nothing runs on `states/s6m2-pipeline` or its work states. The live service is touched only by its check. v1's demo is not touched. No new package. `infra/setup.sh` is not changed.
- **What m5 may change.** Of the code that the images run for a tick: only what the two checks need, and the door. In `configs/v2/tick.yaml`: only the declaration of m5's states. No setting of the tick, no lock and no other frozen config; no new task, no change of the pipeline's graph, no new kind of alert line; nothing of the service. m4's committed rows (`configs/v2/drills.yaml`) are not edited: m5's smoke and drill have rows of their own.
- **The parts**: A, the end of m4's branch (done; the entry before this one). B, the two checks. C, m3's smoke again from m5's images. D, drill 10. E, the close and the bill. **Phase 1** is A and B, the rows, the plan and the documents, without a cloud job or an image; it stops for the advisor's review.

## 2026-12-24 v2-s6-m5: phase 1 built (no job run, no image); where the two checks sit, what they cost and do not see; the rows; where the build differs from the task; the plan

`docs/mlops_v2.md` holds the design as built: §8.5 the checks, §12.7 the runbook, §14.4 the smoke, §15.7 drill 10. The rows are `configs/v2/drills_m5.yaml`; the plan is `results/v2_s6_m5/`.

**A. The two checks.**
- **The week a file names (P1)** is checked where a file is opened (`hmrec.tick_v2.chain_weeks`):
  - in `c4-chain-r6` and `c4-chain-r12`: the parent before the update, the bootstrap's file before and after its copy, the new file after the update, and the file of a finished task before it is skipped by its record;
  - in `o5-shard`: both files before its first step, and each again in the step that loads it, in both modes;
  - in `o8-publish`: both files, in the check `chains`.
- **The release shows it (P2)**: the row `chains` says for each chain the week its file names and the expected one. **`o8-publish` asks the file itself, not a record.** It may load no torch, but the metadata of a checkpoint can be read without it: a checkpoint is a zip archive, and `hmrec.checkpoint_metadata` reads the one small member that holds the metadata, with a reader that builds plain values only. This is the simpler way the task asked for: no record stands in between, so a forged record changes nothing. A file whose own metadata were changed would still pass. That is the limit of every check that believes what it reads.
- **An update that trains nothing (P3)** stops before its checkpoint is committed (`hmrec.frozen_candidates.chains`). The parent's tensors come from the parent's file, which the update has checked by sha256 and started from. Otherwise the record says how many tensors differ (`changed_tensors`). **Its cost**: two files of 35 MB on the CPU. On the laptop, two made-up checkpoints of 33.9 MB took 11 ms to load and 2.3 ms to compare. The reading through the bucket's mount is not measured; about a second is an estimate.
- **What a tick has spent when a wrong file stops it** (`results/v2_s6_m5/stop_costs.csv`; derived from the measured ticks of m2 and m3): at the chain's task 13 minutes and 0.19 USD at the smoke's size, 18 minutes and 0.25 USD for every customer. At a shard's start it would be 30 minutes and 0.44 USD, or 50 and 0.54; at the publish 45 and 0.81, or 148 and 4.22. The last two need a file that changed after the chain's task had ended.
- **The checkpoints that name no week** are the base models of both chains. The check refuses them. The bootstrap hands a first tick only the two checkpoints after T3, and both were saved by code that writes the week.
- **The file's week and the tick's name of the closed week are the same word** in both modes and on every state: both come from one view of the fold manifest. A shard is a week of its own for stage 5's code, but no chain is updated on a shard.
- **The records that gain a field**: `chains/<chain>/<week>.json`, and with it the manifest's `chains.<chain>.update`; the text of the row `chains` in `release_checks.csv` is longer. The comparisons with m3's records read a record's `files` and the rows of `chain_<chain>.csv`, whose columns did not change; only m5's own rows read the new field.
- **What neither check sees**: an update trained on the wrong rows under the right name, and a file whose own metadata were changed.

**B. What did not change.** The compiled pipelines of `s6m2-pipeline`, `s6m3-smoke` and `s6m4-drill-2` are the same from m3's final code (`44fdb3e`) and from m5's; that of `s6m5-smoke` equals the one of `s6m3-smoke` but for the names of the state and the milestone. No setting of `configs/v2/tick.yaml` changed. **Against m3's images the diff is**: 12 changed files of `src/` (`frozen_candidates/chains.py`, `eval/s6_close_labels.py`, and `tick_v2/`: `job`, `job_tasks`, `task`, `steps_torch`, `shards_torch`, `publish`, `settings`, `pipelines`, `compare`, `compare_repeat`), three new ones that a tick or its comparison runs (`checkpoint_metadata.py`, `tick_v2/chain_weeks.py`, `tick_v2/compare_smoke.py`), the declarations of `configs/v2/tick.yaml`, and `orchestration/drills.py` with its test. m4's and m5's other new files are tooling beside the tick, which no task imports.

**C. The smoke's rows.** Five are judged: the runs, the releases with the row `chains`, the weeks the files name when they are read again with torch, every tensor of both updated chain models against m3's, and the label reads. Nine are reported, each beside what m3's second training of the K week saw. One K tick on a copy of m3's smoke would cost about 0.75 USD less, but it would not show a state's first tick, so the whole smoke is proposed.

**D. Where the build differs from the task, or adds to it.**
1. **Drill 10 stops earlier than the task's text supposes.** kfp starts the open half only when the whole close half has succeeded, and `c4-chain-r12` checks its file also when its record would skip it. So the run ends there: no task of the open half starts, and the open half writes nothing. The row `nothing_computed` says that, instead of a list of what was written.
2. **An addition**: one `o5-shard` task alone, as a job on the drill's state (0.01 USD), because the run cannot reach the check at a shard's start. If the review declines it, its row and its job leave the config before any job runs.
3. **Three reported rows of the smoke are added**: each tick's transactions file, `c2-evaluate`'s values against m3's, and the alert lines with their incidents.
4. **A K tick of the smoke that is resumed, or runs again after a supersede, reads the labels again**, each read through the door and recorded first. The user decided so for m3's smoke (decision H of 2026-12-22), and decision 2 says "as m3's smoke K tick did".
5. **m5's drill state may ask for what m4's drill states may** (the note, a failure on purpose, a short limit, doctored inputs), because one rule in the code serves all drill states. Drill 10 uses only the note, which is m5's own, so its lines open incidents of their own.
6. **P3 sits in the chain code that stages 2 to 5 share.** A later run of a chain by that code has the check too. None is planned.
7. **The drills' tooling now reads one config a milestone** (`hmrec.drills`, `scripts/v2_drill.py`, `scripts/v2_drill_results.py`, the drill commands of `infra/operate.sh`). m4's judges ran again on its committed records after the change: all 136 verdicts are the committed ones.

**E. Found while writing the runbook** (no code changed): a release cannot simply be withdrawn while the week after it has an open attempt. `guard` makes the withdrawn week again and then continues that open attempt, whose finished tasks have read the withdrawn release. The check `trace` would refuse the result, but only after a whole tick. `docs/mlops_v2.md` §12.7 now says to supersede the open attempt first. It matters for m5 because a wrong parent is met by the week after its release.

**F. The plan** (`job_plan.csv`, `storage_plan.csv`, `time_plan.csv`): 55 custom jobs and 3 runs, 1.6425 USD realistic and 2.4188 worst against the cap of 4; 30.66 GiB more in the bucket, about 0.61 USD a month; 165 minutes one after another. A second whole smoke after a bug would fit the realistic numbers (about 3.23 USD) and not the worst (about 4.78): the agent would stop and ask first.

## 2026-12-24 v2-s6-m5: phase 1 approved; the seven differences agreed; a K tick of the smoke that runs again may read T4's labels again

- **The review.** Phase 1 is approved. The advisor read the tick's own diff (the reader of a checkpoint's metadata, the week check and its call sites, the check of an update's tensors, the door, the declarations of `configs/v2/tick.yaml`), the rows, the plan and the documents, and recomputed the plan: 55 jobs and 3 runs, 1.6425 USD realistic and 2.4188 worst, 165 minutes, 30.66 GiB. Both recommendations are accepted: the lone `o5-shard` job stays in drill 10, and the whole smoke runs. The seven differences from the task (part D of the entry above) are agreed as built.
- **The user's word on difference 4**: a K tick of m5's smoke that is resumed, or runs again after a supersede, may read T4's labels again, each read recorded first, as for m3's smoke. Decision 4 bounds it at two supersedes.
- **Added to the report**: the seconds of the two chain tasks in both ticks, beside m3's. The cost of the tensors' comparison through the bucket's mount is an estimate so far.
- **Added to the close**: `docs/mlops_v2.md` §16.2 gets what part E of the entry above found. `guard` continues an open attempt whose finished tasks read a release that was withdrawn since; the runbook orders the two steps, and a refusal by `guard` is not built.
- **The images** are built from `0f6f162`, the commit that was read and whose ci had passed (tag `image-v2-s6-m5-1`). Nothing else changes.

## 2026-12-24 v2-s6-m5: the results; the smoke equals m3's; drill 10 stopped the tick; the lists; only the bill is missing

`docs/final_report.md` §10.7 is the report. The tables are `results/v2_s6_m5/`.

- **The images** `image-v2-s6-m5-1` are built from `0f6f162`, the commit the advisor read. A commit of its own named their digests in `configs/v2/drills_m5.yaml` before the first job; no row changed with it.
- **The smoke** (`states/s6m5-smoke`): both ticks ended `SUCCEEDED` (T4 in 2,293 s, K in 2,621 s), started by hand. **Every judged row passed**: both releases with 14 checks of 14, the row of `chains` naming each file's own week (T3 and T3 for the T4 release, T4 and T4 for the K release); the four files read again with torch name the same weeks; R12's 18 and R6's 19 tensors after the update on T4 equal m3's; the label reads are exactly the allowed ones. No attempt was superseded and no run was resumed.
  - **What a CPU makes equals m3's by sha256**: 98 of 98 folders of the T4 tick and 113 of 113 of the K tick, R5's fit included. DCNv2, trained on the T4, differs, as it does in m3's own repeat (largest difference of a score 5.5e-6 and 7.4e-6, the repeat's 5.0e-6).
  - **One reported row differs where m3's repeat was equal**: the blend's Top-12 of the K week, one customer of 68,984, the 12th article. The cause is DCNv2's training. S2-f1's scores of that part have one sha256 in both runs, and the customer's places 12 and 13 lie 1.6e-8 (m3) and 3.3e-7 (m5) apart in the blended score, while two trainings move that score by up to 3.1e-6 in that part. How it was derived: the parts of shard S05 were read on the laptop, outside the repository, each checked against its record's sha256, and blended with the lock's weights by the ranker's own function. In the T4 week three customers have two neighbours in the other order.
  - The monitoring rows of both states were compared value by value: 183 of 202 are equal in the T4 tick and 202 of 224 in the K tick. The others are run times, the cost, DCNv2's mean score and, in the K tick, the share of new articles, which moved by the one article above. The K tick wrote the expected `score_source_flag` line (`psi:icf_pair_score`, 0.20531303291730746, as in m3's smoke), and its incident opened 33 s later.
- **The two chain tasks beside m3's** (the approval's point 2): in the K tick, seconds of the job / of the task / of the update: R6 125 / 110.0 / 29.4 (m3 103 / 106.6 / 29.4, its repeat 113 / 104.5 / 27.9), R12 106 / 87.6 / 38.3 (m3 104 / 81.2 / 37.3, its repeat 88 / 80.8 / 37.2). In the T4 tick, which copies: R6 48 / 37.4 (m3 30 / 35.7), R12 53 / 41.5 (m3 33 / 35.4). The platform noted the jobs' ends 6 to 25 s after the tasks', so the tasks' own clocks are the ones to compare. **The comparison of the tensors through the bucket's mount costs about a second**: 3 s from the end of the training to the commit for each chain, against 2 to 3 s in m3's ticks, which compare nothing (the tasks' log lines). The estimate of phase 1 holds.
- **Drill 10** (`states/s6m5-drill-10`): it passed on the first try, every judged row.
  - **What happened**: `c4-chain-r12`, finished by its record, asked its file before it was skipped and stopped with "r12's checkpoint chains/r12/T4/T4.pt names the week T3, and the tick expects T4: nothing is computed from it". The run ended `FAILED` 7.1 minutes after its start, for 0.0385 USD. No task of the open half had a job, no object was written into the work state or the bootstrap, and nothing lies below the K release's folder; the pointer is unchanged. An `o5-shard` job alone on the same state refused the same file with the same words, before its first step.
  - **Lines and incidents**: two `step_failed` lines, both with the note. "A tick stopped" opened its incident 32 s after the first, the failed run's policy 30 s after the run's entry, and the job's line joined the open incident.
  - **`guard` afterwards** would continue the attempt, because it reads records: a resumed run would stop at the same check. The runbook orders the supersede (`docs/mlops_v2.md` §12.7).
  - **The row `incidents` was read twice, and the tool was corrected between the readings.** At first the matcher found no opener for the two lines (`alerts_s6m5-drill-10.first-reading.csv`). The cause: **the Monitoring API names for an open incident the job of the latest line that joined it, not of the line that opened it.** Read at 03:54:41 UTC, the incident named the chain's job; read at 03:57:11, it named the shard's job, whose line had joined it at 03:55:57. The matcher (`hmrec.drills.evidence`) now also goes by the labels that the policy took from the line, which stay. The row's rule was not changed. The uncorrected matcher gives the same table from the earlier answer, so the verdict does not rest on the correction. On m4's saved answers the corrected matcher changes only lines of `step_failed`, from "none" to "opened" or "joined an open one"; m4's tables stay as they are, and its text already says that those lines came while an incident of their policy was open.
- **Labels**: T4's, by the K tick of the smoke only: `c2-evaluate` twice, `c3-samples` once, and T4's purchases once by each chain's update, each read recorded before it happened (Table 25). Drill 10's state read none. Nothing was selected from them.
- **The live service** was only read: before the first job and after the last it had the same pointer and gave the same answer about its health, with the K release. Its one check asked 105 questions, and none failed; one question had not left the laptop and was asked again.
- **The lists** of `docs/mlops_v2.md` §13.5 were made again: the bucket holds 707.08 GiB (676.42 after m4), the difference being m5's seven folders, 30.658 GiB as planned. The proposed keep set (12.84 GiB), the files that a rollback reads and the 29 other resources are unchanged. The registry holds 123 images, m5's three new ones among those to keep. Nothing is deleted.
- **Supersedes, resumes, remakes**: none. No attempt was superseded, no run was resumed, and the drill was not made again.
- **Added to the design at the close** (the approval's point 3): `docs/mlops_v2.md` §16.2 has the open attempt that read a release withdrawn since. While writing it the code was read again: **two checks refuse such a release at the end of the tick, not one**. `trace` does, because the closed week's samples name the withdrawn release's R5 fit; `chains` does, because an update made again is another file. The entry of phase 1 had named `trace` alone.
- **Small changes beside the tick**: the tool of the lists and of the bill (`hmrec.stage6_close`, `scripts/v2_stage6_close.py`, `configs/v2/stage6_close.yaml`) now writes into `results/v2_s6_m5/`, describes m5's states and keeps m5's images. It was changed after the last job had been submitted, so no job ran from it.
- **The cost**: 55 custom jobs and 3 runs, 1.5755 USD computed, 2.7603 counting each job from its creation, of m5's cap of 4; the plan was 1.6425 realistic and 2.4188 worst. Stage 6: 533 jobs, 21.0196 USD of its cap of 26. v2: 914 jobs, 86.1668 USD of 100.
- **What is missing**: the bill. The user exports it at least one full day after m5's last job ended (2026-12-24 03:56 UTC), grouped by SKU, for the report's days from 2026-12-17 to 2026-12-23 (Pacific time). Then its table, ci, and the merge into `main` with no tag.

## 2026-12-24 v2-s6-m5: phase 2 is accepted as reported; when the bill is exported; no merge before the bill's table

- **The advisor's review of m5's phase 2**: accepted as reported. The numbers were computed again from `results/v2_s6_m5/` and the branch's history, and they agree: 55 jobs and 3 runs for 1.5755 USD, all from m5's images; the smoke's five judged rows and drill 10's seven; the blend's changed lists (one customer in the K week, three in the T4 week); 707.08 GiB in the bucket.
- **After the reviewed commit** (`0f6f162`) no code that a tick runs changed, and no row changed after its run. The agent's own check gives the same: outside the documents, the tests and the result tables, what differs is the images' digests in `configs/v2/drills_m5.yaml`, the tool of the lists and of the bill (`hmrec.stage6_close`, its script and its config), and the matcher of incidents (`hmrec.drills.evidence`).
- **The matcher's correction is agreed**: the row's rule did not change, and the first reading is kept (`results/v2_s6_m5/alerts_s6m5-drill-10.first-reading.csv`).
- **The bill's export** follows on the evening of 2026-12-25, Sydney time: grouped by SKU, for the report's days from 2026-12-17 to 2026-12-23. **This corrects the time in the entry before this one**, which counted the full day from the end of m5's last job. It is counted from the end of the report's last day: 2026-12-23 in Pacific time ends at 2026-12-24 08:00 UTC, so the full day has passed at 2026-12-25 08:00 UTC, 19:00 in Sydney.
- **Nothing is merged before the bill's table** (the user's word). The order stays: the export, its table in `docs/final_report.md` §9, ci, and the merge into `main` with no tag. Stage 6 closes with it.

## 2026-12-25 v2-s6-m5: the bill of stage 6 is read; a pipeline task is billed from its start to its end; stage 6 is closed

- **The export**: the user's billing report of the project, grouped by SKU, for the report's days 2026-12-17 to 2026-12-23, downloaded on the evening of 2026-12-25, Sydney time, after the full day had passed. It was read where it lies, outside the repository, and only aggregated rows were written: the seven tables `results/v2_s6_m5/billing_*.csv` (`scripts/v2_stage6_close.py bill`). The table is `docs/final_report.md` §9, Table 7.
- **The tool refused the file at first, and its reader was corrected before any table was written** (`f9e8db4`). The export of 2026-12-17 ended with the footer row "Filtered total", the only one the reader knew; this one ends with "Subtotal", "Tax" and "Total". The reader now takes "Filtered total" or, without one, "Subtotal", the sum before tax. The check is unchanged: the SKU rows must add up to that sum, and they do (40.668648 AUD). An export with neither row is refused. The SKU "Metadata storage" of Vertex AI got a category of its own, as the config foresees for a SKU that no rule matches.
- **Whether the export holds this project alone**: the user says so, and nothing in it speaks against it. Google's pages on the billing reports do not say when a report ends with "Total" and when with "Filtered total", so the footer settles nothing. The rows were compared with the project's own records:
  - every SKU is one that v2 or v1's demo uses;
  - the machines' hours are the jobs' hours (below);
  - the buckets' storage fits: 125.7 GiB-months billed, where the project's own records give 109 to 128 (derived from `results/v2_s6_m5/bucket_states.csv`: the folders of stage 6 counted from their last or from their first job on, everything older and v1's bucket for the whole week);
  - the export's column of change gives the amounts of the seven days before, 10 to 16 December (derived; the column holds whole percents). For the machines and their disks they are those of the first export: 11.12 to 11.17 AUD against 11.16 after savings.
- **The first export was about 1.0 AUD short.** For storage, images, operations and downloads the same column gives 4.22 to 4.23 AUD for 10 to 16 December, where the first export held 3.19 AUD after savings for its whole period.
  - That is about one day of them: 11.1 to 11.2 GiB-months of storage are missing, and one day of both buckets was 11.9 (derived).
  - The first export was made on the day its period ended. The likely reason is that such costs arrive later than the machines'.
  - No table of stage 5 is changed. **An export is made at least one full day after its last day**, as the user did this time.
- **The question that m0 left open is answered: a pipeline task is billed from its start to its end.** The billed core-hours are 0.9961 (C4) and 0.9959 (N1) of the jobs' hours from start to end, and 0.6651 and 0.4473 of those from creation to end. No computed cost changes: `jobs.csv` counts from start to end.
- **A job that was cancelled by hand is not billed; a task stopped at its time limit is.** The missing 0.4% is m2's first retention listing (280 s) and the two chain tasks of drill 1's cancelled run (36 and 44 s; they had not started). The export names no job; this is read from the sums, which agree within 0.011% without the three.
- **32 fees for 33 runs**, 0.03 USD each at the rate. Which run has none the export does not say.
- **The T4 has no row, as in the first export**: 2.131908 USD computed, not checked against a bill. Why is not known.
- **The whole bill is 40.7 AUD, 27.04 USD at the rate it gives (1.505317 AUD per USD), which is more than 26, the number of stage 6's cap.** The cap counts computed costs (the user's decision 2 of 2026-12-22), and those are 21.02 USD. 8.24 USD of the bill were never in a computed cost: the image registry, the buckets' storage and operations, boot disks, network. The bill is the project's, so v1's demo is in it.
- **For a later plan**: boot disks and bucket operations were 11.1% of the billed machines, against 5.1% in the first period. With nothing running, the v2 bucket and the images cost about 0.95 USD a day until the user decides what is deleted.
- **Stage 6 is closed.** The branch is merged into `main` (fast-forward, no tag) once ci is green. Nothing was deleted. Stage 7, the documents, starts on the user's task. Open for the user: every deletion, decided once at the end of the project; an alert for a run that is cancelled, which is a change of `infra/setup.sh`; and the T4's charge.

## 2026-12-25 v2-s7-m0 starts: the clean-up of the cloud, before the documents; the user's seven decisions; what stays and what goes

- **The advisor's review of the bill and of the close of stage 6** (2026-12-25): accepted as reported. Table 7 recomputes from `results/v2_s6_m5/billing_*.csv`; `main` is `726c6d2`, a fast-forward with no tag; the four commits after phase 2's report changed no code that a tick runs.
- **Stage 7 starts with this milestone.** It is the only one of stage 7 that touches the cloud. The documents follow in later tasks.
- **The user's decisions** (2026-12-25):
  1. **The billing account holds one project only, this one.** So the export of 2026-12-25 covers this project alone, whatever its footer says. Nothing is exported again. (This settles what the entry before this one had left as "nothing in it speaks against it".)
  2. **The clean-up is done now, before the documents, as `v2-s7-m0`.** It replaces "decided once at the end of the project" (decision 3 of 2026-12-22): stage 6 was the last stage that runs anything in the cloud, and stage 7 reads the repository only.
  3. **What stays and what goes**:

     | What | Decision |
     |---|---|
     | The keep set that m4 proposed and m5 listed again (13 parts, 5,506 objects, 12.84 GiB) | stays |
     | `pipelines/` (266 objects, 7,333 bytes) | stays. The advisor's addition: the console's pages of the runs keep opening, and it costs nothing |
     | K's 18 shards (78.37 GiB) | deleted |
     | Every other object of the v2 bucket: the rest of `states/`, and `scratch/` | deleted |
     | The images of v1's time (the nine made on 2026-11-22 and 23) | stay, all nine: the rule of 2026-11-23 for v1's demo is not changed, and one of them is the image of a platform record |
     | The three images of `image-v2-s6-m2-1` and the three of `image-v2-s6-m5-1` | stay: what the live service runs and what made its two releases, and the current code |
     | The other 108 images | deleted, also those that a record names: an image can be built again from its commit (`docs/mlops_v2.md` §13.4) |
     | v2's drill service | deleted |
     | A BigQuery table that reads a deleted file | deleted |
     | v2's live service; v1's demo (its bucket, state, inputs, DVC data, job, service, scheduler job, images); the alert policies and their channel; the accounts and roles; the dataset and the tables of the inputs; Vertex AI's records of jobs and runs; everything on the laptop | not touched |

  4. **The bucket's soft delete is the way back.** A deleted object stays recoverable for the bucket's soft-delete time: 7 days if the bucket has Cloud Storage's default (`infra/setup.sh` set nothing). The policy is not turned off and nothing is purged by hand; the storage of that week is paid.
  5. **The task alone deletes nothing.** Phase 1 lists and proves. Phase 2 starts only when the user writes that the lists with the reported sha256 may be deleted. The advisor's review does not start it.
  6. **Cap: 1 USD computed.** No new image, no new package, no change of `infra/setup.sh`. If one of them is needed, the agent stops and says why.
  7. **An alert for a cancelled run is not built** (the user's decision of 2026-12-24 stands).
- **Phase 1** (no deletion, no job): the listings again; the two lists of objects and of images, committed with their sha256; the small records on the laptop; a rollback on a local mirror that holds only files of the keep list; the bucket's soft delete; the other resources; the commands that delete, each property with a test; the question of retention's first real deletion; the rows of the checks after the deletion; the plan.
- **Phase 2**, only on the user's word with the sha256 of the two lists: the restore test, retention if the user decides for it, the bucket's list, the checks, the drill service and the tables, the images by the user's own run of a script, the listings once more. It stops at once on a refusal, on a count that differs from the list, or on a missing permission.

## 2026-12-26 v2-s7-m0: phase 1 built (nothing deleted, no job run); the lists and their sha256; a rollback on a mirror; retention on a copy; what the operator may not read; what is proposed for phase 2

- **No object, image or resource was deleted, no job ran and no image was built.** The computed cost is 0. The tables are `results/v2_s7_m0/`.
- **The listings of 2026-12-25 equal m5's** (`differences.csv`): all folders, the keep set part by part, the files a rollback reads, 123 images, 29 resources, no schedule. Two differences, both explained:
  - **two objects more, 60,385 in all**: the zero-byte markers `states/` and `scratch/`. m5's listing went folder by folder and could not see an object that lies in none. The bytes are the same. Both are on the delete list, which therefore holds 54,613 objects and not the 54,611 of the task;
  - six images are named by one record more than on 2026-12-24: records that m5 itself committed after its table was written.
- **The four lists** (sha256):
  - `objects_delete.csv`: 54,613 objects, 745,434,107,215 bytes: `a8ba867fcf8be5336b8b75cc1d4f0389c306b8042d7a787ca519a38379526d32`;
  - `images_delete.csv`: 108 images: `a51a54c8fb0ec0dd04b76658612249fdf9d6427bd281fe51a4247c890dcf6512`;
  - `objects_keep.csv`: 5,772 objects, 13,787,300,411 bytes: `bb29757f8a556c5cdea282ab2517b395469686a233c3ad01718bb9df00035e53`;
  - `images_keep.csv`: 15 images: `c66c84080f5ccf7355920dd8190be0fa1e9d212935bfcec3cbe611fcee02d38e`.
- **How the lists are written.** Plain CSV files, so that a reader can search them. Every object has a crc32c, and 7 kept ones have no md5 (they were uploaded in parts). In 249 keys below `pipelines/` the name of a folder is the project's number: it is written `<project number>`, as everywhere in this repository. Those keys are kept, and no command deletes below `pipelines/`.
- **The small records** (`small_records.csv`): of the 12,294 that `v2-download-records` takes from the folders that lose something, 74 were missing on the laptop, in 7 folders, and were fetched. Its rule leaves out 252 `.log` files and 6 files of `.failed/` folders (473,673 bytes): they were fetched too, because a document could want them. Of what else it leaves out, only 261 files are text, and all of them are LightGBM models (`model.txt`, 592.9 MB) of the stages and drills. They were not fetched and go; the 14 that a lock, a release or a Kaggle file needs are on the keep list.
- **No table that `docs/final_report.md` cites lies only in the bucket.** Two are not in git: `submission_files_submission.csv` and `submission_checks_submission.csv` of v2-s5-m2 (sha256 values and check rows, no customer). `.gitignore` catches them with `submission*.csv`, which is meant for Kaggle files. They are on the laptop and in the kept part of `states/s5m2-kaggle`. Adding them is proposed, not done.
- **The keep list carries a rollback** (`mirror.csv`; the six rows were committed before the run). A folder on the laptop held the 1,669 files of `states/s6m2-pipeline` and of the two releases' manifests, each compared with its hash. `main`'s own release command moved the pointer there to the T4 release and back to the K release, and changed nothing but the pointer and its table. The runs had no network: they ran in the system's sandbox, where a connection tried on purpose was refused, without gcloud and without a name of the project. As controls, a copy with one named file missing and a copy with one changed bit were both refused by the command. **Not shown**: the image, the mount, the job's rights.
- **Point 9, the retention command.**
  - m2's 3,852 keys are all in the bucket with their sizes, all on the delete list, none on the keep list (`retention.csv`). `--delete` has never run in the cloud.
  - **On a copy it did what it should** (`retention_on_a_copy.csv`): empty files with the listed names and sizes, the command of m5's image commit, no network. Of the smoke's 767 files exactly the 355 of the rule were gone, of the pipeline's 6,252 exactly the 3,852; nothing else changed. Each run wrote three files: two job records and its table.
  - **m5's pipeline image can run it**; m2's writes the table row by row through the mount and cannot end in time. The minutes come from how long the T4 tick took to move the same files through the mount (`retention_rates.csv`; a move writes and deletes, so a deletion alone should be faster): about 7 for the pipeline's week, 20 at the slowest rate, and about 1 for the smoke's.
  - The live service is not at risk: it mounts only its own state, read-only, and the command writes there only below `jobs/` and `results/`.
  - A weakness, not fixed: the command writes "deleted" into its table before it deletes. The listing after the run is what shows it.
- **The bucket's soft delete.** The operator may not read the setting (`storage.buckets.get`); the owner's command is `infra/README.md` §9. What can be seen: all 18,319 soft-deleted versions of the bucket last exactly seven days, those of 2026-12-24T03:45Z included (`soft_deleted_before.csv`). The operator may list and restore: both permissions were asked of the bucket itself.
- **The images.** The drill service runs one of the 108. `infra/delete_images.sh`, tried without `--delete` as the operator, found all 123 images and then refused for that reason, as it should.
- **The alert policies.** One of v1's opens on a metric, without a log line: a failed execution of v1's job. The clean-up starts none. The other nine match log lines, and no command of the clean-up writes one. An instance of the drill service would write `prediction_set_load_failed` if it were started after its state was deleted.
- **What else could cost while idle.** The bill of 17 to 23 December names no disk but the jobs' own, no address and no other service. The operator may not list buckets, repositories, disks, addresses, instances, snapshots or compute images: the owner's command is in `infra/README.md` §9.
- **How a deletion is made.** One request per whole key to Cloud Storage's own interface, 64 at a time, and not `gcloud storage rm`: `rm` reads patterns into a name, and the record needs an answer for every key. A part of the list with any answer but "deleted" or "already gone" is the last one that is sent. The listing after every step is compared with what the lists still promise (`steps.csv`); its first row is phase 1's own listing.
- **Two rules of older tests changed, because the task changes the rule**: `tests/unit/test_infra_rules.py` allows one more DELETE through the REST call, a BigQuery table; `tests/unit/test_stage6_close_code_rules.py` lets the new package import stage 6's lists. No expected value of a computation changed.
- **The plan** (`job_plan.csv`, `time_plan.csv`, `storage_plan.csv`): two jobs if retention runs, 0.10 USD realistic and 0.29 at worst, against the cap of 1; none otherwise. 97 minutes one after another. The minutes of the images are not measured. The soft-deleted week costs about 3.19 USD (derived).
- **Proposed for the user's word, not decided:**
  1. the retention command deletes the T4 week's shards, on the smoke's state first;
  2. the drill service goes before the bucket's list and not after it, so that no instance of it can start on a state that is gone;
  3. the three files that the retention writes into the smoke's state are on no list yet, because their names hold the job's key. They would get a small second list, and its sha256 the user's word when the images' script is run.

## 2026-12-26 v2-s7-m0: a correction and three additions to phase 1's entry

- **Correction.** The entry above says that six images "are named by one record more". That holds for four of them. The two of `image-v2-s6-m5-1` that m5's jobs ran from are named by 32 (pipeline) and 33 (GPU) records more (`differences.csv`). The reason stands: m5 committed those records two minutes after its image table was measured.
- **The small records have the content of their objects, not only the size** (`small_records_content.csv`): 12,294 small records, 252 log files and 6 files of failed tries were compared with the hash of their objects, and none differs. `small_records.csv` was written before the last 258 were fetched, so its column `left_out_but_here` says 0.
- **A kept file needs no folder marker** (`docs/mlops_v2.md` §13.6). The delete list also takes 74 zero-byte markers of folders that hold kept files, 47 of them in the T4 work state that a rollback reads. The mirror, a folder on a laptop, cannot show whether the bucket's mount still finds such files. `inputs/` shows it, which has no marker at all, and so does the last state of drill 5, whose release folders had none: the release command moved its pointer in both directions there, as a job. The lists stay as they are.
- **What the deletion costs** (Google's pricing page for Cloud Storage, read on 2026-12-26): a soft-deleted object is billed like a live one of its class, a request that deletes an object is free, and the class Standard has no shortest storage time. The 3.19 USD of the plan (derived) were computed that way.

## 2026-12-26 v2-s7-m0: the T4 release's two chain checkpoints are on the delete list; keeping them is proposed

- **The two lists were checked again by a script that uses no module of the project.** Together they are the whole listing, no object is on both, and every size and crc32c is the listing's. The keep rules, matched anew, give the same 5,772 objects.
- **Found.** The T4 release's manifest names two files outside its list of 618: the chain checkpoints that its lists came from, `chains/r6/T3/T3.pt` and `chains/r12/T3/T3.pt` of `states/s6m2-pipeline-20200916-a1`. The keep set of v2-s6-m4 holds for this release what a rollback's check reads, which is the 618. The bucket holds 19 copies of the first and 20 of the second, and **every copy is on the delete list**.
- **A rollback does not need them**: `changed_files` (`hmrec.tick_v2.pointer`) reads the 618, and the mirror's rollback passed without the two.
- **What is lost with them**:
  - they are two of the T4 release's seven models. Of the other five, the pre-ranker and the two rankers are on the keep list, and R5's fit came out equal in every file when v2-s6-m5 repeated it. R12's checkpoint does not come out bit for bit again: its chain ran before the update was deterministic (v2-s6-m3);
  - K cannot be made again after a withdrawal of its release, because its update starts from them. Its close also reads the T4 week's shards, which go in any case. This row was missing from the table of `docs/mlops_v2.md` §13.6.
- **Proposed**: `chains/` of that work state stays too, nine objects (the two checkpoints, their two records, five folder markers), 70,450,995 bytes, about 0.001 USD a month. The keep list would hold 5,781 objects and 13,857,751,406 bytes, sha256 `5e647cc9d673bd33cb957db1905e38d82686d80dd4ebff34e0d29fed6fee52f9`. The delete list would hold 54,604 objects and 745,363,656,220 bytes, sha256 `79adc225c6d906b1582a65402f363bd08602117aee544e9e6124733c37c9c752`: it is today's file without the nine lines that begin with `states/s6m2-pipeline-20200916-a1/chains/`.
- **Nothing is changed before the user decides.** The committed lists are those of the user's decision 3 of 2026-12-25. If the word names the second sha256, the config and the lists are changed and committed first, and the made list must have it.

## 2026-12-26 v2-s7-m0: a correction to the entry above, and three stale sentences

- **Correction.** The entry above speaks of "the T4 release's seven models" and of "the other five". A release has **six**: R5's fit, the checkpoints of R6 and R12, the pre-ranker, the LightGBM ranker and DCNv2 (`r5`, `chains` and `models` of its manifest). So the other models are four, not five: three on the keep list, and R5's fit. The number came from `docs/mlops_v2.md` §1, which names six and has said seven since v2-s6-m0; it says six now. The proposal and its numbers do not change.
- **Stale sentences.** `AGENTS.md` §13, `docs/proposal.md` §5.6 and `docs/final_report.md` still said that `scratch/s2m3-ceiling` is kept. It was deleted on 2026-12-06 (the entry of that day), so no listing of stage 6 or 7 holds it and it is on neither list. The three say so now.

## 2026-12-26 v2-s7-m0: phase 1 is accepted; the user's answers; the T4 release keeps its six models, and the lists change

- **The advisor's review**: phase 1 is accepted. They recomputed the four lists, read the deleting commands and `infra/delete_images.sh`, and asked for no change of them.
- **Soft delete of the v2 bucket is on, for seven days**: `retentionDurationSeconds` is 604800 (read by the owner on 2026-12-26). So a deleted object can come back until its seventh day.
- **Nothing else costs while nothing runs**: the owner counted two buckets, one repository, and no disk, address, instance, snapshot or image of a machine in the project.
- **The T4 release stays whole** (the user's decision; it goes further than what was proposed). `states/s6m2-pipeline-20200916-a1/chains/` (9 objects, the checkpoints of R6 and R12) and `states/s6m2-pipeline-20200916-a1/search/T4/` (8 objects, R5's fit) stay: 17 objects, 477,584,547 bytes. The K release keeps all six of its models, and the release that a rollback goes to does so too. R5's fit came out equal when v2-s6-m5 repeated it, but that is not promised.
- **The lists were changed first**, by one entry of the config's `also_kept`:
  - `objects_delete.csv`: 54,596 objects, 744,956,522,668 bytes, sha256 `9af6b75905539022bf31c9da1c2edad8bf8b29bcaa8e5091bed47252ee7b89a3`, the one that the user's message named before the list was made;
  - `objects_keep.csv`: 5,789 objects, 14,264,884,958 bytes, sha256 `f3c28e9e8e6b49d197c05954e1d9ae6edde83344fd7b1101ac91ef55d2d2a407`;
  - the lists of images are unchanged. `folders.csv` and `lists.csv` follow the new lists. The first versions of these four tables are at commit `9cf3191`. The plans of phase 1 stay as they were written; the kept objects cost about 0.27 USD a month instead of 0.26 (derived).
- **Retention deletes for real** (the user's decision): first the closed week of `states/s6m5-smoke`, then that of `states/s6m2-pipeline`, by jobs from m5's image, with a listing before and after each.
- **The three smaller proposals** (the user's yes to all):
  - the drill service goes before the bucket's list, and the images' script runs once more without `--delete` when it is gone;
  - the three files that the retention command writes into the smoke's state go on a second small list, whose sha256 the user names when they run the images' script;
  - the two tables of v2-s5-m2 that name the Kaggle files and their checks are added to git (`submission_files_submission.csv`, `submission_checks_submission.csv` of `results/v2_s5_m2/`). They hold file names, rows, bytes, hashes and check rows, no customer and no prediction. A rule of `.gitignore` had kept them out; it stays as it is.
- **What was built for it**, with tests: an entry of `also_kept` may name parts of a folder; `scripts/v2_stage7_cleanup.py second-list` makes the second list, only from objects that were named when phase 2 wrote them and whose folder goes whole; and a look after a deletion may keep its tables in a folder of its own. That last point is needed because the live service is looked at twice: after the bucket's list, and again after the images and the second list, since the rule of the row `a_new_instance` counts from the last deletion. The rules of the rows are as they were committed. No command that deletes was changed.

## 2026-12-26 v2-s7-m0: the user's word for phase 2

- **The user's words** (2026-12-26): "The objects of `objects_delete.csv` with the sha256 `9af6b75905539022bf31c9da1c2edad8bf8b29bcaa8e5091bed47252ee7b89a3` and the images of `images_delete.csv` with the sha256 `a51a54c8fb0ec0dd04b76658612249fdf9d6427bd281fe51a4247c890dcf6512` may be deleted. That covers the drill service and the seven BigQuery tables of `resources.csv`. It holds for lists with exactly these sha256 and for nothing else." They are in `configs/v2/stage7_word.yaml`, which every command that deletes reads.
- **The order of phase 2**: the task's, with the drill service first. It stops where the task says, and when it is the user's turn to run `infra/delete_images.sh`.

## 2026-12-26 v2-s7-m0: phase 2 without the images is done

- **What ran** (UTC, 2026-12-25; `steps.csv`, `deletions.csv`, `jobs.csv` and `step_times.csv` of `results/v2_s7_m0/`):
  - 15:15, the bucket listed again: equal to phase 1's listing, object for object (60,385);
  - 15:18, the drill service deleted. The other 28 resources describe as before. The images' script, run once more without `--delete`, would refuse nothing: 15 images stay, 108 go;
  - 15:20, the restore test: one object of 133 bytes was deleted, was then listed as soft-deleted, came back with its bytes and its hash, and was deleted again;
  - 15:34, retention on the closed week of `states/s6m5-smoke`: 355 files, 5,562,846,008 bytes, a job of 31 s, 0.0067 USD computed;
  - 15:39, retention on the closed week of `states/s6m2-pipeline`: 3,852 files, 89,797,986,364 bytes, a job of 271 s, 0.0589 USD computed. These are the first real deletions of the retention command, and each deleted exactly its list;
  - 15:47, the list's first folder, `scratch/s6m1-probe`: 14 objects deleted, 1 already gone;
  - 15:49 to 15:56, the whole list: 54,596 requests, 50,374 objects deleted, 4,222 already gone by the steps before, none failed;
  - 16:00, the seven BigQuery tables deleted.
- **After every step a new listing held what the two lists still promised**: every kept object with its bytes and its hash, and besides them only the six files that the two retention jobs wrote, each named (`written_smoke.csv`, `written.csv`). The bucket now holds 5,795 objects, 14,265,401,950 bytes.
- **The rows**: 10 of the 11 are judged, and all passed (`after_the_bucket/after.csv`, `after_the_tables/after.csv`). The live service gave 105 of 105 answers from an instance that loaded the release at 15:57:55, after the last deletion of 15:56:45. The row `no_incident` counts from the first deleted object at 15:20:37; no incident opened between the drill service's deletion at 15:18 and that time either (`after_the_tables/incidents.csv`: the newest is of 2026-12-24).
- **A fault in the clean-up's own checking code, found before it was used.** The judge of the rows expected `cloud_resources.csv` without its last column, `measured_at_utc`, and would have stopped with an error. A trial on an earlier listing showed it. The reader is corrected, with a test on v2-s6-m5's own tables. No rule of a row changed, and no command that deletes was touched.
- **What waits for the user**: `infra/delete_images.sh`, first without `--delete`, then with it; and the word for the second small list, `objects_delete_second.csv`: the three records that retention wrote into the smoke's state, 41,859 bytes, sha256 `c7b975bb2523d8456f792ae8572f17bd03a630dc348d84a13edac82ad39d24c2`. Their copies are in `results/v2_s7_m0/state_records/`.
- **The live service is looked at once more at the end**, after the images and the second list, because its row counts from the last deletion.

## 2026-12-26 v2-s7-m0: the images and the second small list are deleted; all eleven rows hold; the clean-up is closed

- **The user's second word** (2026-12-26): "The three objects of `objects_delete_second.csv` with the sha256 `c7b975bb2523d8456f792ae8572f17bd03a630dc348d84a13edac82ad39d24c2` may be deleted. This holds for a list with exactly this sha256 and for nothing else." It was recorded in `configs/v2/stage7_word.yaml` and committed before the deletion.
- **The images.** The user ran `infra/delete_images.sh` with `--delete` and pasted its last lines: "deleted by this run: 108; in the registry: 15 images; of the images that stay 0 are missing; others: 0". The project's audit log holds the 108 deletions between 01:44:49 and 02:06:11 UTC (`step_times.csv`), about 12 s an image where the plan had guessed 5 (derived).
- **The second small list**: three objects deleted between 02:11:15 and 02:11:20 UTC, none failed (`deletions.csv`). A new listing then held 5,792 objects, 14,265,360,091 bytes: the 5,789 kept ones unchanged, the three records of the pipeline's retention, and nothing else (`steps.csv`, `bucket_after.csv`).
- **The last look: all eleven rows passed** (`after.csv`). The registry holds exactly the 15 digests of the keep list, which are also the 15 that the user pasted (`registry_after.csv`). The live service gave 105 of 105 answers, from an instance that loaded the release at 02:13:54 UTC, after the last deletion.
- **The way back**: every deleted object has a soft-deleted version with the bytes and the hash of its list (`soft_deleted_after.csv` counts 54,599 versions of phase 2: the restore test's object is there twice, and the folder marker `states/` was looked at alone). They go for good between 2027-01-01, 15:20 UTC, and 2027-01-02, 02:11 UTC.
- **The registry's stored size has not followed yet**: 185,799,472,980 bytes at 02:22 UTC, against 185,799,884,111 the day before. Google's page on managing images says that unreferenced layers are deleted daily, not with the image; it names no time for the stored size or the bill. So the images' lower cost, at most 1.12 USD a month instead of 17.25, is derived from the 15 images' sizes and not measured. The size is to be read once more in a few days.
- **v1's demo is as it was**: its bucket holds the same bytes as on 2026-11-23, folder by folder (`storage_after.csv`). An old revision of v1's service, `00001-rrk`, names an image that is not in the registry. It is on no list of the clean-up, and v2-s6-m4's and m5's tables of the registry do not have it either, so it was gone before. The revision that serves has its image.
- **Stage 6's commands for the bucket's and the registry's lists stop after the clean-up**, by their own rule: their config describes folders and names images that are gone. The clean-up got two read-only commands instead, with tests: `scripts/v2_stage7_cleanup.py bucket-after` and `registry-after`. The judge reads the registry from the second one's table. The rule of the row `the_registry` is as it was committed, and no command that deletes was changed.
- **Cost and time**: 2 jobs, 0.0656 USD computed (planned 0.1014 realistic, 0.2944 worst; cap 1). The timed parts took 71.5 minutes, planned 89 (derived from `step_times.csv`).
- **Nothing deletes in the cloud from now on.** Stage 7 goes on with the documents, on the user's tasks.

## 2026-12-26 v2-s7-m1: the documents move to their final places; one rule reads the old paths

- **The task** (the user's, 2026-12-26) carries out decision 5 of 2026-12-14. With it came the advisor's review of v2-s7-m0: accepted as reported. The advisor added the MLOps design to the move, which decision 5 did not name.
- **The move** (commit `cc71139`, which holds nothing else): nine documents renamed with `git mv`. Each has the bytes it had, and no section number changed. The table of `AGENTS.md` §1 has the nine old and new paths.
- **Old paths are not rewritten** in code, configs, result tables, the entries of this log and older prose. Many stand in frozen files, lock files and records, and the code of a tick is to stay the code of m5's image. **One rule says what each old path means now.** It stands in `AGENTS.md` §1 and at the top of `docs/README.md`. It replaces the rule of 2026-12-01, whose exception for v1's frozen files goes on with the new names.
- **Rewritten**: every path in `AGENTS.md`, in the root `README.md` and on the status page, which say what holds today, and the index `docs/README.md`. The four tests that open a document open it at its new place. No moved document had a markdown link, so none broke.
- **The count** (`results/v2_s7_m1/path_mentions.csv`): 2,417 mentions in 683 files before the milestone, against the task's estimate of about 1,700 in some 500. 338 were rewritten, and 2,079 are left to the rule.
- **A test holds it** (`tests/unit/test_document_references.py`). Every markdown link of `docs/`, `AGENTS.md` and the root `README.md` leads to a file and a heading that exist. The rule is the same in its two places. Those pages name no document that is not there. And a document that is cited with a section, anywhere in the repository, has that section; the test names the five that the rule does not lead to (`docs/v2/milestone_results_v2.md` §11.2).
- **A known exception stays as it is, recorded here once**: `results/m10_calibration/r6_repeatability.csv` has six lines with a local path. It is a frozen result of v1, and it is in the history in any case.
- **The reading left over from v2-s7-m0** (`results/v2_s7_m0/registry_stored_size.csv`): on 2026-12-26 at 03:49 UTC, 1 h 43 min after the last image went, the registry still gave 185,799,472,980 bytes stored (173.04 GiB). That is above the task's 20 GiB, so it is read once more at the start of the next task.
- **An old path outside the repository**: the emails of v2's five alert policies name the runbook by its old path, as `infra/setup.sh` wrote it. `infra/` and the cloud are not touched by this milestone, and the rule reads the path.
- **Two proposals for the next milestones. Nothing is installed; the user decides.**
  - **Figures: matplotlib in a dependency group of its own**, `figures`, as the advisor suggests. Tried in a copy outside the repository on 2026-12-26: `pyproject.toml` gets three lines and `uv.lock` four. No package is new and no version moves (215 packages before and after), because MLflow already brings matplotlib 3.11.2 into the lock. What the pipeline image, the GPU image, both service images, `make setup`, the tools' environment and ci's orchestration job install is the same with and without the group (`uv export`, compared). No Dockerfile and no workflow changes; the next image build repeats its install step once, because the two files that it copies have changed. The scripts would run in `.venv-tools`, which already holds matplotlib 3.11.2, polars and the project, so nothing is downloaded. The group never goes into `.venv` (`AGENTS.md` §12, versioning), so the code loads matplotlib inside the function that draws, as `hmrec.tracking.store` does with MLflow. Nothing else is proposed: any other plotting package would be new in the lock.
  - **The Word version: pandoc on the laptop**, which the user installs once with Homebrew (`brew install pandoc`). It reads the markdown with its tables and pictures and takes the styles from one reference file, so the Word file is made again with one command whenever the text changes. Figures are drawn as PNG for it. It is no package of the project: no lock, image or ci changes. A Python package such as python-docx would mean writing a converter of our own.
- **Cost**: nothing. No job, no image, no package. The only cloud command was the reading of the registry's size.

## 2026-12-26 v2-s7-m2 starts: the figures and the final report of v2; matplotlib is added

- **The task** (the user's, 2026-12-26), with the advisor's review of v2-s7-m1: accepted as reported. The alert policies keep their text; no path is worth a change of `infra/setup.sh`.
- **The user's three decisions**:
  1. matplotlib is added, in a dependency group of its own. No image and no ci job installs it; the figure scripts run in `.venv-tools`.
  2. pandoc waits for the milestone that makes the Word version.
  3. This milestone writes `docs/v2/final_report_v2.md` and its figures. The design document, the code map and the root `README.md` come after it. No cloud job, no image, no label; it costs nothing.
- **What the report may say.** The readings agreed with the user on 2026-12-14 and since, as the task lists them. The report says no more than they do:
  - The test weeks are used data, opened once, after the locks, and nothing was selected again afterwards. Kaggle is one week with no interval, and a late submission is not a rank.
  - With the same inputs and the settings we chose, LightGBM is slightly ahead of DCNv2; neither was tuned exhaustively. Item embeddings and attention did not change that, in the range we tried.
  - The blend is about 1.4 to 1.5% above LightGBM alone on the validation and test weeks and passed the rule fixed before. It is not called significant. On Kaggle it is +0.38%, which cannot be told apart.
  - v2's gain comes mostly from the cascade and the features. On unseen data the gain over v1 is about half of that on the test weeks, and DCNv2 has no measurable part in it.
  - Two rankers cost about 2.3 times one a week, for a gain that cannot be told apart on unseen data: a first deployment would run LightGBM alone.
  - Recall was selected on its own weeks only, by what each channel adds to the union at an equal number of candidates. That is a limit, and the report says so.
  - What did not help is reported as plainly as what did, and so is every place where a rule chose wrongly or an estimate was off. Each property of the MLOps stage is given with the scale at which it was shown, and what was designed and not built is called that.
- **Two phases**: phase 1 is an outline with every number in its place, three finished figures and the mechanism for the numbers; it stops for the advisor's review. Phase 2 writes the text.
- **The registry's size, read at the start** (`results/v2_s7_m0/registry_stored_size.csv`): 13,871,564,082 bytes, 12.92 GiB, on 2026-12-26 at 06:21 UTC, 4.26 hours after the last image went. At 03:49 UTC it was still 173.04 GiB. So the deletion has reached the registry, and the images cost about 1.24 USD a month (derived: 0.10 USD for each GiB above the first 0.5). It is not read again.

## 2026-12-26 v2-s7-m2: phase 1 built: every number from a committed file, an outline, three figures

- **The dependency group** `figures` holds matplotlib alone (3.11.2, the version that MLflow already brings). `uv.lock` has 215 packages before and after, and no version moved. What seven places install was compared before and after with `uv export`, and all seven are equal: the pipeline image and `make setup`, the GPU image, the runtime alone, the service images, ci's orchestration job, `orchestration/`, and the tools' environment. A test holds that no other group, no image and no workflow names it (`tests/unit/test_versioning_rules.py`).
- **The mechanism** (`docs/v2/milestone_designs_v2.md` §5.26; `hmrec.report_v2`): one config declares every number with its source, one text holds the placeholders, and a script writes the report, the table of all numbers and the figures. At the end of phase 1 there are 550 declared numbers from 175 committed files, of which 436 are shown and 105 are formulas over others.
- **What counts as a number typed by hand**: every word with a digit that is no name (a file, a channel, a week, MAP@12, v2 ...), and every number written as a word from "four" on. "One" to "three" are left alone, because they are grammar as often as numbers. The same check reads the figures' titles and captions, the descriptions of the sources and the texts in the drawing code.
- **The figures are drawn by code, the diagrams too.** Mermaid would be drawn by GitHub and not stand in a Word file, and Graphviz would be one more program to install.
- **Where the outline differs from the task's outline, and why**:
  - Six channels were locked, but at the length of the list that is served popularity has no place, so five propose candidates there.
  - Two channels became sources of features only, co-purchase and the sequence model, as the task says. Two more give features beside them: the growth that the trending channel measures, and popularity's rank and scores.
  - The best DCNv2 that was trained has neither the item embedding nor the attention. So the outline says that adding them did not change the picture, not that the best one with them still trails.
  - The table of the drills has thirteen rows: ten drills, the second forms of two of them, and the check of the cost alert.
  - "The four layers of monitoring" is read as the four layers that watch the scores the rankers lean on: the update, the distribution, the strength, the gain (`docs/v2/mlops_v2.md` §12.4).
  - Two figures are added: the options that were tried on the LightGBM ranker, because most did not help, and the predictions written down before the test weeks. The figure of the test weeks shows the validation weeks and Kaggle beside them, because the gain gets smaller from one to the next.
- **Two readings that the writing corrected before anything was published**: the smaller recall channels do not earn their places at the top of the list. With as many candidates, the two-tower model alone finds about as much, in short lists too (`results/v2_s2_m3/channel_recall_at_k.csv`, `ceiling_curve.csv`); only on new articles do the others find clearly more. And v2's weekly update of that model has a higher learning rate than v1's (0.0003 against 0.0001), not a lower one.
- **The remaining nine figures and the text follow in phase 2**, after the advisor's review.

## 2026-12-26 v2-s7-m2: phase 1 approved, with seven changes; phase 2 starts

- **The advisor's review**, passed on by the user: approved. The advisor checked the dependency group, looked at the three figures as pictures, read the outline whole, and recomputed the comparison of its section 4 from the recall lock and `channel_recall_at_k.csv` (43.69% against 44.28% of the purchases, 33.38% against 42.25% on new articles). The registry's reading is accepted; the user does not ask Google about it.
- **The four changes of the task are accepted**: five channels name candidates in the served list; the best DCNv2 has neither the item embedding nor attention; the drills are thirteen rows; the two added figures stay.
- **The three open points, answered**:
  1. LightGBM against DCNv2 on the validation weeks stays at −1.39%, like for like: the mean of three seeds each. The record's −1.68% is named once, in small print, with what it compares: the mean of DCNv2's three seeds with the one LightGBM seed that serves.
  2. The report keeps the last digits that it computes from unrounded values. Its section 11 says once that a last digit can differ from the record for that reason.
  3. The generated files stay in `docs/v2/`.
- **Seven changes for phase 2**:
  - **A.** Section 8 said more than the record: "The same week trained twice now gives the same lists". v2-s6-m5's repeat of the same two weeks did not. The blend's list differed for 3 of 68,984 customers in one week and for 1 in the other, because DCNv2's training on a GPU is not repeatable bit for bit (`docs/v2/milestone_results_v2.md` §10.7). Both repeats are reported, also among the limits and in the table of scales.
  - **B.** The bills: "+7.74%" is true and misleads, because it is the sum of two gaps that have nothing to do with each other. The summary and the title of the cost figure name the two (17.80 USD that was never computed, 11.04 USD computed for GPUs that no bill shows) and say that machine time itself was billed as computed.
  - **C.** v1's score is said once to be v1's locked system measured again in v2's environment (0.039163 on the test weeks), with the value of v1's own report beside it (0.039194).
  - **D.** What a reader needs in order to read a figure stands in the picture and not only in its caption, because the picture will also stand in the README and in the Word version.
  - **E.** The headline of section 8 does not read as if no drill had needed another try. Two had.
  - **F.** Sections 1 to 10 stay within about 900 lines. A paragraph holds a handful of numbers, and not those that the figure or the table beside it shows.
  - **G.** Section 10 gets a line each on DCNv2's training, which is not repeatable bit for bit, and on the GPUs' charge, which could not be checked.

## 2026-12-27 v2-s7-m2: phase 2 built: the text and all twelve figures

- **The report is written**: `docs/v2/final_report_v2.md`, 1,018 lines, of which sections 1 to 10 take 838. The seven changes (A to G) are in it. It has twelve figures: the three of phase 1, drawn again with their notes, and nine new ones.
- **The mechanism, as it stands** (`docs/v2/milestone_designs_v2.md` §5.26):
  - A figure has a note of its own in the config, and the note is drawn into the picture below it (change D).
  - A figure can draw a whole set of rows, called a series, such as the tasks of a weekly run. A changed cell of a series makes the figure old, as a changed number does.
  - The outline's own form is gone, with the small print of files under its bullets. Where a number comes from stands in the report's section 11 and in `final_report_v2.numbers.csv`.
  - 665 numbers are declared now, from 185 committed files; 127 are formulas over others, and 581 are shown.
- **The pre-ranker has a violet of its own** (`#8212b2`). The first one could not be told from LightGBM's blue by a reader who does not see green. A test that was written with the new figures found it.
- **Tables of the outline that are gone, because a figure shows the same**: the steps from v1's ranker, the forms of DCNv2, and the two bills.
- **Two independent readings.** When the text was finished, two subagents that had no part in writing it read it against the record and were asked to refute it: one the opening and sections 1 to 6, the other sections 7 to 10. They named 35 and 32 points. Each was looked up at its source, every one held, and all were corrected. What had been wrong, and not only unclear:
  - the table of section 5 named the pre-ranker trained on 1,500 candidates as the locked one; the lock holds the one trained on 800;
  - "no fields from the future": the customer's age is such a field, and v2 uses it;
  - the worth of the channels was called their worth in the served list; it was measured in a union of all twelve channels of the same length;
  - "never won a place" was true of the planning run that was used, and not of the one before it; and two channels had gone in whole before the places were given out;
  - 2,954 is the number of teams on Kaggle's final leaderboard, not of recorded scores;
  - the first weekly run for every customer took longer than planned, and it copied the two neural recall models instead of updating them;
  - the 618 files that a release names by their hash are its lists and rankers, not every file of the week;
  - a bill's total was called what was charged; the savings that the exports show come off it;
  - section 9 said that no plan had been far too low in money; some had been, and the text names them now;
  - one time limit rested on an estimate, and not on a small run; and the clean-up ended on 26 December.
- **A tie is rounded up now** (`hmrec.report_v2.formats`). A table's 0.245 USD stood as 0.24 in the report and as 0.25 in the record, because Python rounds the binary value. Two of all numbers sat on a tie; one of them is shown.
- **Added to the outline**:
  - where the system runs (Google Cloud: Vertex AI Pipelines, Cloud Storage, Cloud Run; the two machine types), because a reader who builds such systems asks for it;
  - that a cancelled run raises no alert (`docs/v2/mlops_v2.md` §12.6);
  - the parts that went above their highest estimate, and what the bills were after the savings that their exports show;
  - what v2's files and images cost a month, before and after the clean-up.
- **The root `README.md`** links to the report now, in two sentences, one of which had still said that v2's record holds no result. Its rewriting is a milestone of its own.
- **What the report leaves out on purpose**, with the place where it stands:
  - the two public scores of Kaggle, because the rule fixed before reads the private ones (§7.3 of the record);
  - the search of every single recall channel but the two neural ones (§4.1 to §4.3), and most of the recall tables by slice and by week;
  - which step runs on a GPU, and the measurements behind it (§3.3);
  - the trial of the orchestrator, the first weekly runs at small size with their failed attempts, and the permissions that had to be added (§10.1 to §10.4);
  - what is inside v1 (`docs/v1/final_report_v1.md`).
- **Cost**: nothing. No job, no image, no label, no cloud command after the one reading of phase 1.

## 2026-12-27 v2-s7-m3 starts: the design document, the code map, the README and the Word version; pandoc is installed

- **The task** (the user's, 2026-12-27), with the advisor's review of v2-s7-m2: accepted as merged. The advisor computed all 665 declared numbers again from the committed files, with code that shares nothing with `hmrec.report_v2`, and all are equal.
- **The user's five decisions**:
  1. pandoc is approved, installed with Homebrew. Nothing else is: if the Word version needs another tool or package, it is proposed first.
  2. The Word version is of the final report only, and it is committed as `docs/v2/final_report_v2.docx`, with a record and a test.
  3. The Word file names no person, neither on its first page nor in its properties.
  4. The code map is `docs/code_map.md`. One code tree serves v1 and v2.
  5. One milestone in two phases. Phase 1 stops for the advisor's review.
- **pandoc is 3.15** (2026-12-27). The installation changed no other formula. In particular libomp is still 22.1.4, the version that v1's ranker lock records.
- **What stays as it is**: no file under `src/`, `scripts/`, `infra/` or `orchestration/` changes, not even a docstring, except `src/hmrec/report_v2/`, `scripts/v2_final_report.py` and what the milestone adds. The kept images were built from this code, and the code of the weekly run is the same as theirs. No record, no lock and no frozen config is edited. No cloud job, no image, no label; it costs nothing.
- **The rules for the words** of v2-s7-m2 and the advisor's seven changes hold for every text of this milestone. No number is typed by hand in any of them, and a number has one declaration, whichever text shows it.
- **The independent reading is part of the task.** Four of the statements that the two readers of v2-s7-m2 had corrected stood in the outline that the advisor had read whole and approved.
- **Two corrections, made first**, both the advisor's:
  - **The repeatable update of the sequence model costs almost no time.** The report had said that it takes 0.90 times as long as before. That compares the whole update with a mean that holds one slow first update, and it is the more favourable of two clocks. The record reads the other one: the update's training takes 1.07 times as long, and "it costs almost no time" (`docs/v2/milestone_results_v2.md` §10.4). The report says that now.
  - **A figure is not the same file on every machine.** The advisor drew all twelve again on Linux (x86-64) with the same matplotlib: content and layout are the same, but 5 to 7% of the pixels differ. So `make report-check` holds on the machine that drew the committed files. `docs/v2/milestone_designs_v2.md` §5.26, `AGENTS.md` and the comment in `hmrec.report_v2.drawing` say so. The tests and ci compare records, not pixels, and stay as they are.

## 2026-12-28 v2-s7-m3: phase 1 built: the outlines, the code map, a trial of the Word version; a third correction of the final report

- **One registry of numbers serves three texts.** `configs/v2/final_report.yaml` names them: the final report, the design and the root `README.md`. A number has one declaration, and `docs/v2/final_report_v2.numbers.csv` says which texts show it, and where. It holds 858 numbers, 665 at the end of v2-s7-m2. The registry keeps its name and its place (`docs/v2/milestone_designs_v2.md` §5.27).
- **The design document** (`docs/v2/proposal_v2.md`) stands as an outline in the fourteen sections of the task, in its order. Every number is in its place, and every section ends with the files that it describes. The outline has 900 lines, the most that the finished document may have. In phase 2 the text replaces the bullets.
- **The code map** (`docs/code_map.md`) is whole. It shows every config once, in the part whose code reads it, and no test file one by one. For 22 files the config gives another line than the file's own, each with its reason: thirteen code files, whose first line is for insiders or not true any more; three configs, for the same reason; four JSON files, which can hold no comment; and the two platform records, which name v1's design by a path that means something else today.
- **The root `README.md`** stands as an outline, with its table and two figures. v1's instructions that still hold move to a new document, `docs/running.md`, in phase 2.
  - What the page says about running the project was tried in a fresh clone, without the data and without the cloud's names. Every command that it names ended without an error.
- **The Word version was tried** in an ignored folder. pandoc's default look fails: it names no paper, all columns of a table are equally wide, and tables have the size of the text. So the script makes the reference document itself, each time, from pandoc's own.
  - Two builds gave the same bytes on this machine. The file holds the report's letters, the twelve figures and no name of a person. Every part of it is valid against the schema of the format.
  - **It was not seen in Word itself.** Its pages were looked at in the preview of macOS, which draws no lines and no bullets of a list.
- **The publication rule now looks into Word files.** A Word file is an archive, so the old search in its bytes would have found no name in it. The two private-name tests open the Word files that git tracks.
- **The outlines were read independently before the review.** Four agents that were started for this compared the design with the code, the configs, the locks and the records, and the README and the map with the report and the code. They named 136 points. Each was checked at its source before a text changed. The most frequent: a property without the scale at which it was shown; a choice that a person made after the results, told as the rule's; a setting said to come from a lock that comes from a config; a file's first line that later work had made untrue.
- **A third correction of the final report**, found on the way. Section 4 and figure 4 said that matrix factorisation, repurchase and the channel for new articles cost the union some of what it finds. The table behind them (`results/v2_s2_m3/ceiling_leave_one_out.csv`) compares two unions at their last step below the same budget, and these are not equally long: at 800, 768.3 candidates per query with matrix factorisation and 799.1 without it.
  - Read at an equal length, no channel with places lowers the union. At about the length of the served list the three add +0.04%, +0.26% and +0.33%.
  - No verdict of the recall lock changes. The lock and the result tables are untouched. The report, its figure and a dated note in `docs/v2/milestone_results_v2.md` §4.4, below Table 17, say it.
- **One file cuts the purchases by date itself**, against the letter of `AGENTS.md` §3.1: `src/hmrec/kaggle/table.py`, the table that describes the Kaggle week's lists (v2-s5-m2). It does so twice instead of asking `hmrec.data.asof`. The cut is right: only days before the anchor. The table reads no label and chooses nothing. No code may change in this milestone, so it is recorded and stays; the map gives `data/asof.py` a line that no longer calls it the only place.

## 2026-12-28 v2-s7-m3: phase 1 accepted, with seven changes; who the advisor is

- **The advisor's review of phase 1** (on `c59f1e0`): accepted. What the advisor did:
  - read the curve of the recall search again, with code of its own, at the length of each union without one channel, for all four budgets. Every value of the new table below Table 17 (`docs/v2/milestone_results_v2.md` §4.4) and of figure 4 is equal. **The third correction is right, and the error was also the advisor's**: it had seen the 768 against 799 candidates in its review of v2-s7-m2 and taken it for a matter of wording;
  - computed all 858 numbers of the registry again: all equal;
  - read the design's outline whole and compared it with the code and the locks at about fifteen places: no statement was wrong;
  - compared the code map with the files: 790 code files and 85 configs, each once and none missing, and its 288 marks with a closure of imports of its own;
  - opened the Word trial, also as a PDF made by LibreOffice: 27 pages on A4, tables with their lines, lists with their bullets, figures as wide as the page, no name of a person, no path.
- **Accepted as proposed**: the independent reading already in phase 1; the Word file committed once, as the last step; the private-name tests that open Word files; `docs/running.md`; what the map shows of configs and tests, and its 22 own lines. The date filter in `src/hmrec/kaggle/table.py` stays as recorded.
- **The user's answers**:
  1. The README says what the advisor is (below).
  2. Its second figure stays the weekly run.
  3. The proposed description of the repository is taken. The user sets it on GitHub.
  4. The user looks at the finished Word file at the end. Phase 2 does not wait for that.
- **Who did what in this project.** The records never said who the advisor is, so this is the user's own account:
  - The author set the goals and the constraints, made every decision, and ran the cloud project.
  - **The advisor is an AI**: Claude, in a chat of its own, apart from the coding agent. The author and this advisor worked out the designs and the rules of choice together. The advisor wrote the task texts for the coding agent and reviewed its reports. The author accepted, changed or rejected what it proposed. This holds for v1 too.
  - Claude Code wrote the code.
- **The changes for phase 2**:
  - A. The design document stays a reference: its tables and lists are kept. Sentences are added where a reader needs a reason, or the link between two parts. It stays within 900 lines.
  - B. Its section 2 gives the final report's list of what a person chose after the results, in the same words.
  - C. Its section 8 gives both numbers of tasks: 49 today, 48 in the two runs that were made, because `o4-ready` came after them.
  - D. Its section 2 names the one table that cuts the purchases by date itself.
  - E. **"At an equal number of candidates" is wrong for how recall was selected.** The rule compared two unions under the same limit of candidates, and their lists differ by up to 31. The phrase came from the wording rules of v2-s7-m2 (above, the entry of its start). It is corrected in the final report, section 4, "The limits of this stage", and in the design. Figure 4 compares at an equal length, so its words stay.
  - F. The README's section on how the project was built follows the account above.
  - G. In the Word file, a date does not break over two lines.

## 2026-12-28 v2-s7-m3: phase 2 built: the texts, the Word version, and what their readers found

- **What was written**: the design document (`docs/v2/proposal_v2.md`), the front page (`README.md`), a page on what can be run (`docs/running.md`), and the Word version of the final report (`docs/v2/final_report_v2.docx`) with its record and its test. The code map is that of phase 1, with the new files. What came out is `docs/v2/milestone_results_v2.md` §11.4.
- **The seven changes after phase 1 are made.**
  - The phrase of change E stood in a third place, the final report's table of sources. It is corrected there too.
  - The design has two figures of its own, where three were allowed: DCNv2 as it was built, with the parameters of each part, and the six models behind one week's lists with the release that names them.
  - A test holds that the design and the final report give the same list of what a person chose after the results (change B).
- **Three agents read the finished texts** and were asked to refute them. They named 66 points: 23 on the README and `docs/running.md`, 43 on the design. Each was checked at its source, all held, and all are corrected.
- **They found five things that no document had named.**
  1. **The clean-up deleted one small table that a further weekly run reads**: `states/s4m1-lgb/results/search_parts_S2-f1.csv`, 485 bytes, the record of S2-f1's search. The keep set of v2-s6-m4 took S2-f1's four models and overlooked it, and so did the lists of v2-s7-m0.
     - Without it, `o3-lgb` and every `o5-shard` of a further run stop. The service and a rollback do not read it.
     - Nothing is lost: `results/v2_s4_m1/search_parts_S2-f1.csv` holds the same bytes.
     - It can be brought back until 2027-01-01, 15:20 UTC, with `infra/operate.sh v2-restore-listed`. **It was not**: this milestone touches no cloud, and the user decides (`docs/v2/mlops_v2.md` §13.6).
  2. **The LightGBM ranker does not take all its settings from its lock.** The learning rate, the leaves, the rows in a leaf and the negatives stand in `configs/v2/rank.lock.yaml`, but the code reads them from that table (`hmrec.final_test.lgb`). It compares only the trees, the seed and the features with the lock. The values are equal, so no result is touched; but a new lock would not change them, and nothing would say so.
  3. **A stop between a release and its pointer** leaves a week that counts as made and is not served (§12.7 and §16.2 there).
  4. **Only the latest week can be made again** after its release was withdrawn. The slower way that §9.4 had named is not built either.
  5. **The retention command accepts a week before the run that closed it has published**, and that run still reads some of its files (§13.1 there).

  The last four were found by reading the code; none has happened. No code changed for any of the five, because this milestone may not change the code of the system. They stand as known limits.
- **What the final report says differently since the review of phase 1**, besides change E. No number changed; one is new, the first of these:
  - DCNv2's training and scoring were 22.9% of the cost of the first run for every customer. (The factor of 2.26 beside it is that of one week's buyers.)
  - The list of what a person decided after the results has one more: the small neural network of pre-ranking was not tuned after its first result.
  - A lock holds what was chosen and the hash of every model. The report had said "every setting".
  - The summary, too, says that the longer list was tried after the test weeks were opened, and only reported.
  - An alert comes when a channel or a stage finds clearly fewer purchases three weeks in a row. MAP@12 is recorded, and no limit watches it.
  - The places went to the channel that raises the share of purchases found the most for each new candidate.
  - A stop at the wrong moment would need a person (3), and one small table is missing in the cloud (1).
- **What a clone can do was tried**: every command that `docs/running.md` gives for a clone without the data ended without an error in a fresh one, on the laptop.
- **Left to the user**: whether the small table comes back; a look at the finished file in Word, where nobody has opened it yet; the description on GitHub; and the tag, whose name decides what it starts (`docs/v2/status_v2.md`).
- **Cost**: nothing. No cloud job, no image, no label.

## 2026-12-28 v2-s7-m4: the table that the clean-up should have kept comes back

- **The user's decision** (2026-12-28): `states/s4m1-lgb/results/search_parts_S2-f1.csv` comes back by the project's own command, before its last day. One restore; nothing else restored, nothing deleted; no job, no image, no label, no change of code.
- **The advisor's review of v2-s7-m3**: accepted as merged (`main` at `336171e`). What the advisor did:
  - computed all 873 numbers of the registry again, with code of its own: all equal;
  - read every change of the final report since phase 1, the finished README, and what phase 2 added to the design. The seven changes are made;
  - checked the code map again (792 code files and 85 configs, each once), the Word file (its record against the 17 files that it names, its properties, no private name inside, 27 pages on A4, every date on one line) and the two new figures;
  - found no private name in the changes or the messages, and no change of the code outside the files of the texts and the map.

  212 tests of the documents passed on the advisor's side. `test_report_v2_files.py` did not run there, because it needs torch, and ci could not be read.
- **The advisor confirms the deleted table, and had missed it twice as well**: in its reviews of v2-s6-m4's keep set and of v2-s7-m0's lists.
- **What was run** (`results/v2_s7_m4/object_state.csv`, `restore.csv`):
  - before: the object was not live, and one deleted version could be restored;
  - `bash infra/operate.sh v2-restore-listed states/s4m1-lgb/results/search_parts_S2-f1.csv`, once, at 09:05 UTC. It is the only write to the cloud of this milestone;
  - after: the object is live, with 485 bytes and the crc32c `r9ODjg==`. They are those of its row in `results/v2_s7_m0/objects_delete.csv` and those of the committed copy, `results/v2_s4_m1/search_parts_S2-f1.csv`.
- **A time corrected**: this object could be restored until 2027-01-01, **15:50 UTC**. The entry above, and the texts of v2-s7-m3, say 15:20, which is that of the first object that the clean-up deleted.
- **What a run reads outside its own state is a table now** (`results/v2_s7_m4/what_a_run_reads.csv`): the comparison of v2-s7-m3 written down, with the counts from the two lists of v2-s7-m0. Nothing further was searched, and no run was made.
  - Kept: the inputs, the training rows, the checkpoints of both chains, the lists of 12 of K's 18 shards.
  - Deleted by the user's decision of 2026-12-25: the candidates, tables, panels and wide tables of K's shards, and the first shard's vectors, factors and neighbour lists.
  - Back: the small table.
  - **Two groups that are kept are read by no task of a run**: the base and the start of both chains, which the recall lock names, and K's own models. The keep set of v2-s6-m4 had named K's models among what a next tick starts from.
- **What does not change**: the ranker takes four of its settings from the record of its search, and not from its lock. It stays a named limit (`docs/v2/proposal_v2.md` §2 and §14).
- **The lists and tables of v2-s7-m0 are not edited**: they say what was decided and done then.
- **Cost**: one request that writes and eight that only read, together less than 0.0001 AUD (derived, `docs/v2/milestone_results_v2.md` §11.5).
- **Left to the user**: a look at the Word file in Word, the description on GitHub, and the tag.
