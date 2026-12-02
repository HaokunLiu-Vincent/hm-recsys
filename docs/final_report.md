# hm-recsys v2 — report

> **No model result of v2 exists yet.** The measurements of the cloud environment (v2-s1-m0) exist; they are in §3. v2-s1-m1 has no result yet (§3.2). A stage's section is written when its results exist, from result tables only. The design is `docs/proposal.md`; the report of v1 is `docs/v1/final_report.md`.

---

## 1. Summary

No model result exists yet. The cloud environment of v2 runs the v1 configuration on Vertex AI custom jobs: on `c4-highcpu-16`, a tick of the weekly pipeline took 13 to 17 minutes, and V1 equals the stage-1 record within 0.015% on every acceptance quantity (§3.1).

## 2. Stage 0: documents

This stage reorganised the documents (v2-s0-m0) and produces no result.

## 3. Stage 1: Foundation

### 3.1 v2-s1-m0: the cloud environment and the runtime

The cloud environment and the runtime of v2 (`docs/proposal.md` §7), measured on 2026-12-01 (UTC) with the image `sha256:5ab2516baa4a…` of commit `0e890b1`. The records are in `results/v2_s1_m0/`, and the decision entry is `docs/decisions.md`, 2026-12-02, "the measurements of phase 2". The measurements chose nothing. The user's decisions taken from them are at the end of this section.

**The copy of the inputs** (`inputs_copy.csv`): 35 objects, 2,433,485,884 bytes, 0 differences from `configs/data_manifest.json` in size and md5. Read through the mount in the smoke test, every file's sha256 equals the manifest (`smoke_test_log.txt`).

**The smoke test** (`smoke_test_log.txt`; one job on `c4-highcpu-16`):

| What | Found |
|---|---|
| User of the process | uid 1000 (`hmrec`) |
| Writing to `/gcs` | works: Vertex AI mounts `/gcs` with `allow_other`; 11 checks, 0 failed (a folder rename is refused with `Errno 24`, a reported check) |
| The stage-3 bucket | a listing and a read through the mount fail (input/output error); the Storage permission test gives the job no permission on it, and `storage.objects.get`, `.list`, `.create`, `.delete` on the v2 bucket |
| CPUs | 16 logical, 16 in the process's affinity mask, **a cgroup quota of 13 CPUs** |
| Memory | 31.34 GiB seen, a container limit of 27.98 GiB (the memory line of a step process is 25 GB, `configs/v2/runtime.yaml`) |
| Wait for a machine | 506 s for the first job, 12 to 14 s for the next four (`jobs.csv`, creation to start) |

**The benchmark** (`jobs.csv`, `bench-c4h16-t16/`, `bench-c4h16-t8/`): ticks V1 and then V2 (which closes V1), each setting in a state of its own. `c4-highcpu-24` was refused for quota at creation (HTTP 429, `custom_model_training_c4_cpus`), so its two settings were not measured.

| Setting | Tick | Job run time (s) | Sum of the tick's steps (s) | Highest true peak of a step (GB) | Cost of the job (USD, computed) |
|---|---|---|---|---|---|
| `c4-highcpu-16`, 16 threads | V1 | 788 | 765.1 | 6.11 | 0.1713 |
| `c4-highcpu-16`, 16 threads | V2 | 938 | 893.6 | 5.77 | 0.2039 |
| `c4-highcpu-16`, 8 threads | V1 | 847 | 814.6 | 6.06 | 0.1841 |
| `c4-highcpu-16`, 8 threads | V2 | 1,030 | 992.5 | 5.95 | 0.2239 |

The job run time is start to end, as Vertex AI reports it (`wall_seconds`); the sum of the steps is `total_seconds` of `v2_runtime.csv`. The cost is the run time × 0.7824784 USD per hour, the C4 price of the pricing page's prediction table: its training table lists no C4 (`configs/v2/cloud.yaml`). It is an estimate, not the bill. For scale, the same two ticks on Cloud Run with 6 vCPUs in M13 took 1,540 s and 1,579 s (`results/m13_cloud/executions.csv`).

Per step (`steps.csv` of the two states; seconds; the ratio is 16 threads / 8 threads; peak is the higher of the two settings):

| Tick | Step | 16 threads | 8 threads | Ratio | Peak (GB) | What runs (from the code) |
|---|---|---|---|---|---|---|
| V1 | C1_ingest | 71.4 | 70.8 | 1.01 | 1.07 | reads and writes the mounted bucket |
| V1 | O1_recall_r1–r3 (sum) | 11.0 | 12.4 | 0.89 | 2.63 | Polars |
| V1 | O1_recall_r4_itemcf | 29.5 | 33.4 | 0.88 | 2.64 | Polars; `scipy.sparse` products (one thread) |
| V1 | O1_recall_r5_wals | 66.8 | 65.0 | 1.03 | 2.27 | implicit (fit); scoring: a BLAS product, then `np.partition` (one thread) |
| V1 | O1_recall_r6_twotower | 29.3 | 28.9 | 1.01 | 3.14 | torch (user tower); scoring as R5 |
| V1 | O2_features | 161.2 | 163.9 | 0.98 | 6.11 | Polars; a Python loop with small BLAS products |
| V1 | O3_dataset | 31.7 | 36.7 | 0.86 | 1.75 | Polars, LightGBM |
| V1 | O3_train | 181.2 | 187.9 | 0.96 | 2.00 | LightGBM |
| V1 | O4_score | 89.8 | 111.3 | 0.81 | 2.32 | LightGBM |
| V2 | C1_ingest | 61.9 | 64.6 | 0.96 | 1.08 | reads and writes the mounted bucket |
| V2 | C2_evaluate | 41.5 | 43.9 | 0.95 | 2.57 | Polars |
| V2 | C3_sample | 13.0 | 14.2 | 0.92 | 3.81 | Polars |
| V2 | C4_fine_tune_r6 | 120.0 | 104.7 | 1.15 | 3.03 | torch (deterministic on Linux) |
| V2 | O1_recall_r1–r3 (sum) | 9.5 | 9.6 | 0.99 | 2.54 | Polars |
| V2 | O1_recall_r4_itemcf | 31.5 | 31.8 | 0.99 | 2.65 | as in V1 |
| V2 | O1_recall_r5_wals | 69.2 | 62.9 | 1.10 | 2.21 | as in V1 |
| V2 | O1_recall_r6_twotower | 23.6 | 23.9 | 0.99 | 3.06 | as in V1 |
| V2 | O2_features | 146.3 | 158.8 | 0.92 | 5.95 | as in V1 |
| V2 | O3_dataset | 24.4 | 27.2 | 0.90 | 1.59 | as in V1 |
| V2 | O3_train | 177.0 | 241.9 | 0.73 | 1.97 | LightGBM |
| V2 | O4_score | 80.7 | 101.1 | 0.80 | 2.32 | LightGBM |

The rows "r1–r3 (sum)" add the three steps' seconds and show the highest peak of the three. O1_queries and O5_publish took 1 to 4 s in every setting. In V1, steps C2 to C4 have nothing to close.

- **The thread count shows most in the LightGBM steps.** O4_score is 19% to 20% faster with 16 threads, and O3_train 27% faster in V2 but only 4% in V1.
- **With 16 threads, the R6 fine-tune and R5 are slower** (ratios 1.15 and 1.03 to 1.10). This fits 16 threads on a quota of 13 CPUs; it was not measured further.
- **No step was found whose time is dominated by numpy or scipy BLAS**, which uses all CPUs in every setting. The BLAS products are the scoring products of R5 and R6 and small products of two history features in O2. On synthetic arrays of the shapes of one scoring chunk, timed on the laptop, the product took 0.12 s (R5) and 0.20 s (R6). The single-threaded `np.partition` and `np.nonzero` after it took 2.5 s and 2.6 s (`docs/decisions.md`, 2026-12-02).
- **The steps that do not move with the thread count** are held by single-threaded work or by the mounted bucket: numpy in R5 and R6, `scipy.sparse` in R4, a Python loop in O2, file reads and writes in C1 and O5.

**The sanity check against the stage-1 record** (`comparison.csv` of each state, `scripts/m12_replay_compare.py --v2 --without-candidates`; threshold 1.0%, `docs/v1/mlops.md` §8.3). V1, relative differences:

| Quantity | 16 threads | 8 threads |
|---|---|---|
| Recall of R1, R2, R3, R4, R6 | 0 | 0 |
| Recall of R5 | 0.011% | 0.011% |
| Union recall | 0.005% | 0.005% |
| MAP@12 (record 0.030112) | 0.015% (0.030108) | 0.012% (0.030109) |
| Structural checks | both pass | both pass |

Both settings are inside the threshold on every acceptance quantity. Only the labels of V1 and V2 were read (`label_access.csv`); no T label.

**The code-tree check of a real v2 step record.** All 58 step records of the two states carry the image commit `0e890b1` and the code-tree hash `03d80a2bf80d…`. A step records that hash only after `hmrec.git_state` verified it inside the image, and the same hash was computed on the laptop from the tree of `0e890b1`.

**BigQuery** (`bigquery_checks.csv`; external tables over the v2 bucket):

- The row counts of the processed transactions, articles and customers equal `data/processed/metadata.json`: 31,788,324, 105,542 and 1,371,980 (0 bytes processed).
- One grouped count over the V1 wide table of the 16-thread state, the candidates of each channel, equals the tick's own records (1,210,856,064 bytes processed).

**Cost** (`jobs.csv`): five jobs (the smoke test and four ticks), 0.7964 USD computed from their run times. Counting each job from its creation instead, it is 0.9177 USD. The cap was 15 USD.

**The user's decisions after phase 2** (2026-12-02; the three entries of that date in `docs/decisions.md` that follow "the measurements of phase 2"). Phase 2 is accepted, and no further benchmark runs in this milestone.

- **Machine type**: `c4-highcpu-16`, provisionally. The workload of v2 will differ from the v1 tick measured here, so the machine type is reviewed when a stage's workload is known. `c4-highcpu-24` is not measured.
- **Comparisons**: all runs of one comparison use the same machine type and thread count, and every record names them. This replaces "chosen once for the whole of v2, then fixed". On the acceptance quantities of V1, each setting is within 0.015% of the stage-1 record (table above). The two settings differ from each other by at most 0.0036%: MAP@12 0.030107659927623542 against 0.030108735740832514, relative to the 8-thread value; the recall values are equal. That is derived from the two `comparison.csv`, and set against the 1% minimum relative improvement of a selection.
- **Default thread count**: `HMREC_V2_THREADS=all` now gives the floor of the container's CPU quota, 13 on `c4-highcpu-16`, instead of the 16 CPUs of the affinity mask; a number still overrides it. Each run records the quota and where its thread count came from (`cpu_quota`, `thread_source`).
  - This is a change of code only. No image was built for it in this milestone, and none of the ticks above ran with it (they gave 16 and 8 as numbers).
  - The image of v2-s1-m1 is the first to carry it, and its runs will show the timings with the new default.

### 3.2 v2-s1-m1: the v1 baseline and the recall diagnosis

No result exists yet. Phase 1 (code, tests and documents, no cloud action) is done; the runs are phase 2 (`docs/proposal.md` §5.1). This section will hold the comparison of V1–V4 with the stage-1 record, the recorded CPU quota and thread source with the step times next to the 16-thread benchmark of §3.1, the prefix check of the D-week files against v1's record, and the five diagnosis tables of D1–D4, from `results/v2_s1_m1/` only.

## 4. Stage 2: Recall

No result exists yet.

## 5. Stage 3: Pre-ranking

No result exists yet.

## 6. Stage 4: Ranking

No result exists yet.

## 7. Stage 5: Final test, full-customer run and Kaggle late submission

No result exists yet. This section will say that T1–T4 is used data (`docs/proposal.md` §3).

## 8. Limitations

Written before any result of v2; the section grows with the results.

- **The two-tower chain is validated only over the 16 weeks of this project** (D1–T4). v2 keeps v1's base model of R6 with a weekly fine-tune and does not run the challenger "a fixed sliding window trained from scratch every week" (`docs/decisions.md`, 2026-12-01). What the v1 records show of the chain: the Recall@100 of R6 rose from 14.52% (F1) to 16.01% (V4) and 20.46% (T4) (`docs/v1/final_report.md` §6.2, from `results/m6_candidates.csv` and `results/t_phase_recall.csv`); the training loss of the 11 weekly fine-tunes F1–T3 stayed between 5.503 and 5.575 (`results/m6_twotower_chain.csv`); the mean of the feature `tt_dot` fell week by week from 0.441 to 0.379 from F to T, 14% in all (`docs/v1/decisions.md`, 2026-11-18). This says nothing about a year of weekly updates: a long-running system would retrain the base model on a sliding window at intervals and continue the chain from the new base. In v2 the drift of the score scale is handled by normalising upstream scores within a query (`docs/proposal.md` §4), not by retraining.
