# hm-recsys v2 — report

> **No model result of v2 exists yet.** The measurements of the cloud environment (v2-s1-m0), the v1 baseline and recall diagnosis on the v2 runtime (v2-s1-m1), and the GPU profile's benchmarks (v2-s1-m2) exist; they are in §3. The recall search of R7–R11 on D1–D4 (v2-s2-m0) is in §4.1. A stage's section is written when its results exist, from result tables only. The design is `docs/proposal.md`; the report of v1 is `docs/v1/final_report.md`.

---

## 1. Summary

No model result exists yet. The cloud environment of v2 runs the v1 configuration on Vertex AI custom jobs: on `c4-highcpu-16`, a tick of the weekly pipeline took 13 to 17 minutes, and V1 equals the stage-1 record within 0.015% on every acceptance quantity (§3.1). With 13 threads, V1–V4 equal the stage-1 record within 0.45% on every acceptance quantity (MAP@12 of V3), and the six v1 channels on D1–D4, cut to v1's quotas, reproduce v1's D-week record within 0.006%. On D1–D4, the union recall rises from 0.2524 at v1's quotas (307 candidates per query) to 0.4427 at the maximum cutoffs (1,017), while the Recall@300 of an RRF order rises from 0.2431 to 0.2612 (§3.2). A GPU profile (`n1-standard-8` with one T4) was measured against `c4-highcpu-16`. By the device rule, scoring with top-k stays on the CPU, since the T4 is slower and costs 1.16–1.87 times as much. One R6 fine-tune moves to the GPU, at a cost ratio of 0.755. The R5 fit stays on the CPU, because implicit's GPU build has no kernel for the T4. Vector scoring in v2 uses torch on the CPU, which gives numpy's lists in 0.65–0.75 of the time (§3.3). The five new channels R7–R11 were searched on D1–D4 by the union recall each adds to the six v1 channels. The rule replaced the defaults of R7 (+71.6%), R8 (+36.7%), R9 (+8.6%) and R10 (+26.6%), each higher in all four weeks, and kept R6's pool. R11 was left to the user, who chose its global three-day momentum (+1.8%, higher in two weeks, the best on the customers without history and on the new articles). At their maximum cutoffs the selected configurations add between 0.0080 (R9 at 200) and 0.0257 (R7 at 200) to the union recall of the six v1 channels (§4.1).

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

Run on 2026-12-02 (UTC) with the image `sha256:93458b372261…` of commit `d66513a`, on `c4-highcpu-16` with `--threads all`. The records are in `results/v2_s1_m1/`; the decision entries are `docs/decisions.md`, 2026-12-02, the five entries of v2-s1-m1. Nothing was selected or tuned. Numbers are rounded from the tables; the tables hold the full values.

**The jobs** (`jobs.csv`; the cost is run time × 0.7824784 USD per hour, an estimate, not the bill):

| Job | Kind | Run time (s) | Cost (USD, computed) |
|---|---|---|---|
| tick V1 (2020-07-29) | tick | 756 | 0.1643 |
| tick V2 (2020-08-05) | tick | 940 | 0.2043 |
| tick V3 (2020-08-12) | tick | 880 | 0.1913 |
| tick V4 (2020-08-19) | tick | 1,030 | 0.2239 |
| part B: R1–R6 on D1–D4 | batch | 816 | 0.1774 |
| part C: the diagnosis tables | batch | 790 | 0.1717 |
| close-only tick at 2020-08-26 (closes V4) | tick | 242 | 0.0526 |
| **7 jobs** | | **5,454** | **1.1855** |

The cap of the milestone was 10 USD. The upload of v1's R6 chain models (`r6_chain_upload.csv`): 3 objects of 35,172,845 bytes, 0 differences from `configs/v2/r6_chain_manifest.json`.

#### Part A: the v1 baseline on V1–V4

**Runtime** (`s1m1-v1-baseline/v2_runtime.csv`): every tick ran with 13 threads, from a CPU quota of 13 (`thread_source` = `cgroup v2 cpu.max`), on 16 logical CPUs. The highest true peak of a step was 7.44 GB (O2_features of V1), below the line of 25 GB.

**Against the stage-1 record** (`s1m1-v1-baseline/comparison.csv`, the sanity check of `docs/proposal.md` §7.4, threshold 1.0%): every acceptance quantity of every week is inside, and both structural checks pass every week.

| Week | MAP@12 | Record | Relative difference | Union recall | Record | Largest relative difference of the week |
|---|---|---|---|---|---|---|
| V1 | 0.030109 | 0.030112 | 1.2e-4 | 0.254391 | 0.254379 | 1.2e-4 (MAP@12) |
| V2 | 0.031305 | 0.031332 | 8.9e-4 | 0.275385 | 0.275415 | 8.9e-4 (MAP@12) |
| V3 | 0.035184 | 0.035029 | 4.4e-3 | 0.263896 | 0.263840 | 4.4e-3 (MAP@12) |
| V4 | 0.034777 | 0.034850 | 2.1e-3 | 0.276134 | 0.276163 | 2.1e-3 (MAP@12) |

The recall of R1–R4 equals the record exactly in all four weeks. R5 differs by 2.4e-5 to 1.6e-4, R6 by 0 (V1) to 3.9e-4 (V2). The pooled MAP@12 of the comparison script needs all eight weeks of the stage-3 replay and is not computed for four.

**Answers read** (`s1m1-v1-baseline/label_access.csv`, 11 rows, each written before the read): the query list of the week a tick opens (V1–V4, step O1) and the labels of the week it closes (V1–V4, steps C2 and C3). No answer of T1 was read: the close-only tick at 2020-08-26 ran C1–C4 only (66.6, 46.6, 11.4 and 79.6 s), marked T1's week `close-only` and published nothing; the state's pointer stays at V4.

**Step times next to the 16-thread benchmark of §3.1** (`steps.csv`; seconds; 13 threads here, 16 there; same machine type):

| Tick | Step | 13 threads | 16 threads |
|---|---|---|---|
| V1 | C1_ingest | 64.3 | 71.4 |
| V1 | O1_recall_r5_wals | 64.4 | 66.8 |
| V1 | O2_features | 164.3 | 161.2 |
| V1 | O3_train | 158.8 | 181.2 |
| V1 | O4_score | 78.7 | 89.8 |
| V1 | **sum of the steps** | **722.9** | **765.1** |
| V2 | C4_fine_tune_r6 | 102.0 | 120.0 |
| V2 | O2_features | 158.5 | 146.3 |
| V2 | O3_train | 148.0 | 177.0 |
| V2 | O4_score | 64.9 | 80.7 |
| V2 | **sum of the steps** | **904.0** | **893.6** |

The sums of V3 and V4 are 872.5 and 942.4 s. One run per setting: the differences are not repeated measurements.

**The copy of the state after V4** (`state_copies.csv`, `state_copy_s1m1-v1-after-v4.csv`): `states/s1m1-v1-baseline` was copied bucket to bucket into `states/s1m1-v1-after-v4` before the close-only tick. The copy holds the source's 337 files, 11,643,283,976 bytes, with 0 differences in size, md5 and crc32c. The source's 96 folder markers were not copied (`docs/decisions.md`, 2026-12-02, "v2-s1-m1 phase 2"). Checked again after the close-only tick (`v2-verify-state`): 0 differences. The final test's v1 comparison starts from this copy (`docs/proposal.md` §5.1).

#### Part B: the six v1 channels on D1–D4 at maximum cutoffs

`s1m1-d-recall/recall_generation.csv`: 28 steps (the query list and six channels per week), each in its own process; the highest true peak was 12.62 GB (R6 on D4). The weeks have 78,193, 77,306, 120,190 and 115,992 queries (391,681 in all). R6 predicted D1 with the locked base model and D2, D3 and D4 with the chain models `D1.pt`, `D2.pt` and `D3.pt`, each checked by sha256 before its weights were loaded. Part B read the D weeks' query lists only (`s1m1-d-recall/label_access.csv`).

**The prefix check** (`prefix_check.csv`): the files cut to v1's quotas against v1's D-week record (`results/m4_union_check_r3_active_pool.csv`), D1–D4 and pooled: 45 comparisons, 27 exact, none outside 1.0%. R1–R4 and R6 are exact in every week. R5 differs by at most 4.3e-5 (D2) and the union recall by at most 5.7e-5 (D2); the zero-hit share and the candidates per query (reported) by at most 2.6e-5.

#### Part C: the diagnosis tables of D1–D4

`s1m1-d-recall/recall_*.csv`. Query statistics are pooled over the 391,681 queries of D1–D4 (the query-weighted value of `configs/selection_rule.yaml`); the tables hold each week and the weekly mean next to it. Article slices and misses are shares of the 1,506,571 labels (the sum of the article slices). The part read the D weeks' labels only, each read recorded first.

**Union profiles** (`recall_profiles.csv`; quotas R1, R2, R3, R4, R5, R6):

| Profile | Quotas | Union recall | Candidates per query | Zero-hit share | RRF Recall@300 |
|---|---|---|---|---|---|
| v1's quotas | 100, 30, 50, 100, 100, 100 | 0.2524 | 307.1 | 0.5055 | 0.2431 |
| deeper_1 | 150, 50, 75, 200, 200, 200 | 0.3297 | 539.0 | 0.4075 | 0.2543 |
| deeper_2 | 200, 100, 100, 300, 300, 300 | 0.3853 | 763.8 | 0.3468 | 0.2597 |
| maximum cutoffs | 200, 100, 100, 400, 400, 500 | 0.4427 | 1,016.8 | 0.2923 | 0.2612 |

By week, the union recall at v1's quotas is 0.2651, 0.2715, 0.2346 and 0.2497 (weekly mean 0.2552), and at the maximum cutoffs 0.4441, 0.4644, 0.4260 and 0.4447.

**Depth curves** (`recall_depth.csv`; pooled recall at each cutoff; candidates per query in brackets where a channel returns fewer than the cutoff):

| Channel | Recall by cutoff |
|---|---|
| R1 popularity | 25: 0.0241 · 50: 0.0430 · 100: 0.0739 · 150: 0.0998 · 200: 0.1232 |
| R2 repurchase | 10: 0.0370 (7.7) · 20: 0.0412 (12.9) · 30: 0.0427 (16.4) · 50: 0.0438 (20.4) · 100: 0.0443 (23.7) |
| R3 sibling | 10: 0.0199 (7.2) · 25: 0.0281 (15.4) · 50: 0.0324 (24.1) · 75: 0.0338 (28.9) · 100: 0.0344 (31.6) |
| R4 ItemCF | 25: 0.0485 (22.5) · 50: 0.0676 (44.9) · 100: 0.0933 (89.8) · 200: 0.1276 (176.5) · 300: 0.1515 (259.1) · 400: 0.1699 (337.5) |
| R5 WALS | 25: 0.0592 (20.5) · 50: 0.0804 (40.9) · 100: 0.1081 (81.9) · 200: 0.1443 (163.7) · 300: 0.1706 (245.6) · 400: 0.1922 (327.5) |
| R6 two-tower | 25: 0.0634 · 50: 0.0972 · 100: 0.1463 · 200: 0.2155 · 300: 0.2667 · 400: 0.3083 · 500: 0.3433 |

**Overlap at the maximum cutoffs** (`recall_overlap.csv`):

| Channel | Candidates per query | Unique candidates per query | Unique label recall | Channels per candidate (mean) |
|---|---|---|---|---|
| R1 | 200.0 | 95.1 | 0.0228 | 1.738 |
| R2 | 23.7 | 13.3 | 0.0025 | 1.893 |
| R3 | 31.6 | 9.5 | 0.0021 | 2.423 |
| R4 | 337.5 | 172.5 | 0.0167 | 1.784 |
| R5 | 327.5 | 153.1 | 0.0232 | 1.824 |
| R6 | 500.0 | 278.7 | 0.1177 | 1.642 |
| union | 1,016.8 | | | 1.397 |

A unique candidate is one no other channel returns for the query; the unique label recall is the recall of those candidates alone.

**Customer slices** (`recall_slices.csv`; share of queries; union recall and zero-hit share at v1's quotas → at the maximum cutoffs; channel recall at the maximum cutoffs):

| Slice | Share | Union recall | Zero-hit share | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---|---|---|---|---|---|---|---|---|
| no history | 0.0757 | 0.1300 → 0.2876 | 0.7103 → 0.4772 | 0.1442 | 0 | 0 | 0 | 0 | 0.2629 |
| last purchase within 30 days | 0.4786 | 0.3071 → 0.4954 | 0.4418 → 0.2482 | 0.1167 | 0.0786 | 0.0567 | 0.2394 | 0.2813 | 0.3711 |
| other | 0.4456 | 0.2146 → 0.4126 | 0.5391 → 0.3083 | 0.1266 | 0.0151 | 0.0163 | 0.1241 | 0.1292 | 0.3270 |

**Label-article slices** (share of labels; share of labels returned at v1's quotas → at the maximum cutoffs; channel shares at the maximum cutoffs):

| Slice | Share | Union | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---|---|---|---|---|---|---|---|
| no prior sale | 0.0214 | 0 → 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| first sale within 28 days | 0.1037 | 0.1812 → 0.3375 | 0.1392 | 0.0200 | 0.0277 | 0.0716 | 0.0943 | 0.2372 |
| established | 0.8749 | 0.2385 → 0.4384 | 0.1214 | 0.0351 | 0.0308 | 0.1661 | 0.1826 | 0.3387 |

**Misses at the maximum cutoffs** (`recall_misses.csv`; 875,988 of the 1,506,571 labels, the sum of the misses of each dimension):

| Dimension | Class | Labels | Missed | Share of the misses | Miss rate |
|---|---|---|---|---|---|
| article slice | no prior sale | 32,311 | 32,311 | 0.0369 | 1.0000 |
| article slice | first sale within 28 days | 156,166 | 103,464 | 0.1181 | 0.6625 |
| article slice | established | 1,318,094 | 740,213 | 0.8450 | 0.5616 |
| pool membership | in v1's active pool A(a) | 1,447,554 | 817,297 | 0.9330 | 0.5646 |
| pool membership | sold in the 28 days, not in A(a) | 18,643 | 18,401 | 0.0210 | 0.9870 |
| pool membership | not sold in the 28 days | 40,374 | 40,290 | 0.0460 | 0.9979 |
| customer's history | a product bought before | 121,555 | 12,603 | 0.0144 | 0.1037 |
| customer's history | a product type bought before | 810,414 | 465,251 | 0.5311 | 0.5741 |
| customer's history | neither | 574,602 | 398,134 | 0.4545 | 0.6929 |

**What the tables say** (descriptive; nothing was selected):

- Going from v1's quotas to the maximum cutoffs raises the union recall from 0.2524 to 0.4427, with 3.3 times the candidates per query (307.1 → 1,016.8), and lowers the zero-hit share from 0.5055 to 0.2923. The RRF Recall@300 rises far less, from 0.2431 to 0.2612: an RRF order over the deeper lists brings few of the added labels into its first 300.
- R6 has the highest recall of the six at every cutoff from 25 up and the highest unique label recall (0.1177); the next are R5 (0.0232), R1 (0.0228) and R4 (0.0167). R2 and R3 add 0.0025 and 0.0021 alone, and their lists end early (23.7 and 31.6 candidates per query at a cutoff of 100).
- Customers without history (7.57% of queries) get candidates only from R1 and R6; their zero-hit share is 0.4772 even at the maximum cutoffs.
- No channel returns an article that had no sale before the anchor (2.14% of the labels, 3.69% of the misses). Articles outside v1's active pool are almost never returned (miss rates 0.9870 and 0.9979) but are 6.70% of the misses (0.0210 + 0.0460); 93.30% of the misses are articles of the active pool.
- An article of a product the customer bought before is missed in 10.37% of the cases; one of a product type bought before in 57.41%; one with neither relation in 69.29%.

### 3.3 v2-s1-m2: the GPU profile and compute optimisation

**Records** (`results/v2_s1_m2/`):

| File | What it holds |
|---|---|
| `jobs.csv` | the 7 jobs, their run times and computed costs |
| `gpu_smoke_s1m2-gpu-smoke.csv`, `gpu_smoke_s1m2-gpu-smoke-2.csv` | the two smoke tests |
| `gpu_bench_<state>.csv` | the steps of the four benchmark jobs, copied from their scratch states |
| `gpu_equivalence.csv` | 220 rows: every comparison at every cutoff of its channel's depth ladder |
| `device_rule.csv` | 26 rows: the rule of `docs/proposal.md` §4 applied by `scripts/v2_gpu_devices.py` (commit `499f36a`) |
| `local_inputs_s1m2-cpu.csv` | part C; the bucket's name is written `<bucket>` |
| `label_access_s1m2-cpu.csv`, `label_access_s1m2-gpu.csv` | the label reads: D1–D4 only |
| `gpu_smoke_s1m2-gpu-smoke-3.csv` | the third smoke test (rmm 26.2) |
| `state_records/<state>/` | the 78 small records of the scratch states: output records, vector records, run-once records |

The scratch states were deleted on 2026-12-03, after every table and record above was copied and compared with its original. The candidate, vector and model files are gone; their sha256 are in the bench tables and the records.

**How to read the numbers:**
- Every benchmark job ran from commit `7b2efad`, with the images of the tag `image-v2-s1-m2-3`, and the thread setting `all`.
- That gave 13 threads on `c4-highcpu-16`. On `n1-standard-8` with one T4 it gave 5 threads: the container's CPU quota is 5 of the machine's 8 vCPUs (cgroup `cpu.max`, as recorded in the bench tables).
- The time of a step is its own process from start to end (`step_seconds`). The work timed inside the step (`seconds`) is in the bench tables.
- The cost of a step is its time × the price per hour of its profile: 0.7824784 USD on `c4-highcpu-16`, 0.8394977 USD on `n1-standard-8` with one T4 (`configs/v2/cloud.yaml`). Every cost is computed, not the bill.

**The GPU image and the smoke tests** (`docs/decisions.md`, 2026-12-03):
- **The first smoke test failed** (job 7607606516920614912, the images of `image-v2-s1-m2`):
  - torch saw no CUDA device, and `nvidia-smi` was not on the PATH;
  - implicit's CUDA extension could not load `libcurand.so.10`;
  - Vertex AI started the failed container five times.
  - The fixes: the driver's folders in the GPU job's spec, `nvidia-curand`, a build-time library check, and a run-once guard.
- **The second build of the GPU image** stopped at the new library check: torch's `libgfortran.so.5` needs `libquadmath.so.0`. The GPU image now installs `libquadmath0`.
- **The second smoke test passed** (job 2681249066716758016, the images of `image-v2-s1-m2-3`):
  - torch `2.15.0+cu132` sees one Tesla T4: 14.56 GB, compute capability 7.5;
  - the build has kernels for sm_75, sm_80, sm_86, sm_90, sm_100 and sm_120;
  - a matrix product on the T4 is within 7.629e-06 of the CPU's;
  - the driver is 580.178.04 (`nvidia-smi` in `/usr/local/nvidia/bin`), with `libcuda.so.1` in `/usr/local/nvidia/lib64`;
  - the container ran once.
- **implicit's GPU model cannot fit on the T4.** So no R5 fit ran on the GPU, and the GPU jobs ran with `--without-gpu-fit`.
  - With rmm 26.10, its module did not load: `implicit/gpu/_cuda.so: undefined symbol: _ZTIN3rmm9bad_allocE`. The library check could not catch this: every library is there, but one symbol is missing.
  - With `rmm-cu13` pinned to 26.2 (option A, the third smoke test, job 1337839371620974592, tag `image-v2-s1-m2-4`), the module loads, but a fit fails with `cudaErrorNoKernelImageForDevice`: implicit 0.7.3's CUDA extension has no kernel for the T4's compute capability 7.5.
  - As the user decided, the R5 fit stays on the CPU, and nothing further was tried (`docs/decisions.md`, 2026-12-03, "the GPU fit of R5 stays on the CPU").
  - **The user's reasons** (decision 1 of v2-s2-m0, 2026-12-03): the fit takes about 51 s per week on the CPU and uses little memory (Table 2: 50.6–51.4 s and at most 2.08 GB per D week), so a GPU fit is not needed unless the CPU is very slow; and it was tried, and implicit's GPU build does not support the T4.

**Table 1: scoring with top-k** (R5 at cutoffs 25–400, R6 at 25–500; all three arms score the same vectors, those of the CPU job). Seconds, with the computed cost in USD in brackets.

| Week | Channel | numpy, CPU | torch, CPU | torch, T4 | T4 / numpy: time, cost | T4 / torch CPU: time, cost | Device |
|---|---|---|---|---|---|---|---|
| D1 | R5 | 26.8 (0.00582) | 17.6 (0.00382) | 30.6 (0.00714) | 1.144, 1.227 | 1.741, 1.868 | CPU |
| D1 | R6 | 33.0 (0.00718) | 24.2 (0.00525) | 38.6 (0.00899) | 1.168, 1.253 | 1.596, 1.712 | CPU |
| D2 | R5 | 26.3 (0.00571) | 17.1 (0.00372) | 28.5 (0.00664) | 1.083, 1.162 | 1.662, 1.783 | CPU |
| D2 | R6 | 32.7 (0.00710) | 23.9 (0.00519) | 37.7 (0.00878) | 1.152, 1.236 | 1.576, 1.691 | CPU |
| D3 | R5 | 37.3 (0.00811) | 26.8 (0.00583) | 40.5 (0.00944) | 1.085, 1.164 | 1.510, 1.620 | CPU |
| D3 | R6 | 50.6 (0.01100) | 38.0 (0.00826) | 57.3 (0.01335) | 1.132, 1.214 | 1.506, 1.616 | CPU |
| D4 | R5 | 36.0 (0.00783) | 25.7 (0.00558) | 39.5 (0.00921) | 1.096, 1.176 | 1.539, 1.651 | CPU |
| D4 | R6 | 50.1 (0.01089) | 37.6 (0.00818) | 57.2 (0.01334) | 1.142, 1.225 | 1.519, 1.630 | CPU |

- **Equivalence**: torch on the CPU and torch on the T4 give numpy's recall at every cutoff (relative difference 0). No query's list differs at the largest cutoff (`lists_differ_share` 0.0), in every week and both channels.
- **Why the T4 does not help**: on the T4 only the matrix product of the selection moves to the GPU. The stored score (`dot_pairs`), the ranking and the reading of the vectors stay on the CPU, which on the GPU profile has 5 threads instead of 13. Even in the timed work, the T4 arm is not faster: summed over D1–D4 (the `seconds` of the bench tables), R5 took 91.05 s on the T4, 95.20 s with numpy and 68.59 s with torch on the CPU; R6 took 137.00 s, 136.68 s and 99.86 s.
- **Peak memory**: process memory up to 12.66 GB on `c4-highcpu-16` (R6 of D3, torch) and 10.85 GB on `n1-standard-8` (R6 of D3), against memory lines of 25 GB and 24 GB. GPU memory peaked at 0.578 GB.
- **torch on the CPU** gives the same lists as numpy in 0.65–0.75 of numpy's step time: the ratio of the two CPU times of `device_rule.csv` per week and channel, from 0.652 (R5 of D2, 17.1 / 26.3) to 0.752 (R6 of D3 and of D4). That is a choice between two CPU paths, which the device rule does not make. **The user decided it on 2026-12-03: vector scoring in v2 uses the torch path on the CPU**, and the numpy path stays for the v1 configuration.

**Table 2: the R5 fit** (implicit; the settings of `hmrec.recall.r5_wals.build_als_model`):

| Week | CPU fit, s | Repeat CPU fit, s | Peak process memory, GB |
|---|---|---|---|
| D1 | 51.4 | 49.3 | 1.55 |
| D2 | 50.9 | 49.7 | 2.05 |
| D3 | 50.6 | 49.6 | 2.06 |
| D4 | 50.9 | 51.1 | 2.08 |

- The GPU fit did not run: implicit 0.7.3's GPU model has no kernel for the T4. **The rule does not decide this step; it stays on the CPU.**
- **Two Linux fits on the same machine type**: the repeat fit's recall equals the first fit's at every cutoff, in all four weeks (relative difference 0).
- The CPU job's R5 lists also equal those of the frozen files of v2-s1-m1, an earlier job on the same machine type, for every query at the maximum cutoff (sanity rows, `lists_differ_share` 0.0). The R6 lists equal them too.

**Table 3: one weekly R6 fine-tune** (the model v1's chain predicted D3 with, fine-tuned on D3's purchases for 2 epochs, then predicting D4):

| | CPU, `c4-highcpu-16` | T4, `n1-standard-8` |
|---|---|---|
| step, s (USD) | 206.0 (0.04477) | 144.9 (0.03379) |
| timed work, s | 154.6 | 59.4 |
| train loss / alarm loss | 5.5371 / 5.6181 | 5.5371 / 5.6182 |
| peak process / GPU memory, GB | 12.61 / – | 11.47 / 0.673 |

- **Equivalence**: the D4 recall of the T4 model is within 4.73e-4 of the CPU model's at every cutoff; the largest difference is at cutoff 25 (0.060802 against 0.060773).
- The CPU fine-tune lies within 8.44e-4 of v1's chain, the frozen R6 file of D4 (sanity).
- **Device: GPU**, with a time ratio of 0.703 and a cost ratio of 0.755.

**Table 4: end to end, D3** (R5 fit and R6 fine-tune of one week; each run is a job of its own):

| | CPU, `c4-highcpu-16` | GPU profile, `n1-standard-8` + T4 |
|---|---|---|
| step, s (USD) | 132.8 (0.02886) | 166.0 (0.03870) |
| job, s (USD) | 181 (0.0393) | 242 (0.0564) |
| peak process / GPU memory, GB | 13.38 / – | 12.31 / 0.691 |

- The GPU job fitted R5 with implicit's CPU model on its 5 threads, and fine-tuned R6 on the T4.
- **Equivalence**: R5 is within 2.89e-4 at every cutoff, but 99.94% of the queries' lists differ: a fit on 5 threads is not the fit on 13. R6 has a difference of 0 at every cutoff, and 7.71% of its lists differ.
- **Device: CPU**: the time ratio is 1.250 and the cost ratio 1.341.

**Table 5: the inputs on local disk** (part C; the CPU benchmark job, 38 files, 2,539,004,419 bytes):

| Measurement | Seconds |
|---|---|
| read every file through the mount (before the copy; the sum of 38 reads) | 25.12 |
| copy to the local disk | 1.16 |
| check of the copy (size and sha256 of every file) | 5.51 |
| read every file from the copy (the sum of 38 reads) | 0.42 |
| load the shared tables through the mount / from the copy | 0.0147 / 0.0088 |

- The copy and the reads from it come right after the reads through the mount. Their bytes were most likely in the page cache, so these two numbers do not measure the disk.
- "Load the shared tables" checks the metadata and reads two small columns of the customers and the articles. The transactions are only scanned lazily (`hmrec.recall.inputs.load_shared_tables`), so these numbers do not measure loading the data either.
- What part C settles: a job reads its inputs once through the mount (25.12 s for 2.54 GB here) and then works from a checked local copy.

**The jobs** (`jobs.csv`; times and costs from Vertex AI's start and end times):

| Job | Profile | Run time, s | Computed cost, USD |
|---|---|---|---|
| first smoke test (failed) | `n1-standard-8` + T4 | 0 | 0.0 |
| second smoke test | `n1-standard-8` + T4 | 1 | 0.0002 |
| third smoke test (rmm 26.2) | `n1-standard-8` + T4 | 0 | 0.0 |
| CPU benchmark | `c4-highcpu-16` | 1,454 | 0.3160 |
| end to end, CPU | `c4-highcpu-16` | 181 | 0.0393 |
| end to end, GPU | `n1-standard-8` + T4 | 242 | 0.0564 |
| GPU benchmark | `n1-standard-8` + T4 | 643 | 0.1499 |
| equivalence | `c4-highcpu-16` | 334 | 0.0726 |
| **total, 8 jobs** | | | **0.6346** |

- The total is the sum of the `cost_usd` column, within the cap of 10 USD.
- Vertex AI gives the smoke tests start times later than the work in their containers. For example, the second one's run-once record started at 01:22:29 and Vertex AI's start time is 01:22:38. So their computed costs understate them.
- The first smoke test ran for 794 s from its creation to its end. If that time was billed, it would be at most 0.19 USD at the profile's price.

**The device per step, and the job layout of stage 2:**

| Step | Device | Why (`device_rule.csv`) |
|---|---|---|
| scoring with top-k (R5, R6) | CPU | equivalent, but on the T4 it is slower than both CPU arms and costs 1.16–1.87 times as much |
| R5 fit | CPU | not decided: implicit 0.7.3's GPU model has no kernel for the T4, so no GPU fit can run |
| R6 user and item vectors | CPU | not decided: the GPU vectors' equivalence was not measured (1.2–2.8 s of work on either device) |
| one R6 fine-tune (neural training) | GPU | equivalent, time ratio 0.703, cost ratio 0.755 |
| end to end, R5 fit + R6 fine-tune in one GPU job | CPU | equivalent, cost ratio 1.341: the R5 fit runs on the GPU profile's 5 threads |

What follows for stage 2:
- **One CPU job per D week on `c4-highcpu-16`** (up to 3 at once on different state roots). It generates the statistical channels, fits R5, and scores every vector channel with top-k from saved vectors (R5, R6, and later R7, R9 and R12) with the torch path on the CPU (the user's decision of 2026-12-03).
- **A GPU job on `n1-standard-8` + T4 only for neural training** (up to 2 at once). It writes its model's vectors into the state, and the CPU job of the week scores them.
- R6 was not to be retrained in v2 when this was written, so in stage 2 that meant R12. Its training, and that of DCNv2, is to be measured on both devices when it is ported (`docs/proposal.md` §6). (The user decided on 2026-12-03, evening, that R6 is searched and retrained in v2-s2-m1, on the GPU profile: §4.2.)
- A GPU job should hold no CPU-heavy step, because its container has 5 CPUs.

## 4. Stage 2: Recall

Stage 2 has four milestones (`docs/proposal.md` §5; the user's decision 3 of 2026-12-03, evening): m0 R7–R11 and the deeper R1 and R6, m1 the search of R6, m2 R12, m3 the union of the twelve channels.

### 4.1 v2-s2-m0: R7–R11 ported, searched and ablated on D; deeper R1 and R6

Run on 2026-12-03 (UTC) with the image `sha256:2acc2c7195c3…` of commit `5497946` (tag `image-v2-s2-m0`), on `c4-highcpu-16` with `--threads all`: 13 threads from a CPU quota of 13, and a memory line of 25 GB (`search_generation_D*.csv`, `search_runs.csv`). The decision entries are `docs/decisions.md`, 2026-12-03, the entries of v2-s2-m0. Labels: D1–D4 only. The evaluation recorded each of its four reads before it read (`label_access_s2m0-recall.csv`, the rows of run `search-evaluate-20261203T064607Z`). Numbers are rounded from the tables; the tables hold the full values.

**Records** (`results/v2_s2_m0/`):

| File | What it holds |
|---|---|
| `jobs.csv` | the 6 jobs, their run times and computed costs |
| `state_copies.csv`, `state_copy_s2m0-recall.csv` | the copy of `states/s1m1-d-recall` into the kept state `states/s2m0-recall`: 64 objects, 2,643,892,072 bytes, compared object by object |
| `search_generation_D1.csv` … `search_generation_D4.csv` | the 49 steps of each week job: work time, peak memory, runtime |
| `search_configurations.csv` | 47 rows: every configuration's statistic, its four weekly values, the two slices, rows per query, generation time and peak |
| `search_selection.csv` | the rule's outcome per channel, as the evaluation wrote it (R11: "the user decides") |
| `search_depth.csv` | 249 rows: added and stand-alone recall at every quota of every configuration's ladder, and of R1 and the frozen R4 |
| `search_overlap.csv` | 275 rows: the pairs of the eleven channels, per week and pooled |
| `search_prefix_check.csv` | the deeper R1 and R6 against the files of v2-s1-m1 |
| `search_kept.csv`, `search_kept_r11_trending.momentum_3d.global.csv` | the files copied from the scratch state into the kept state, with their sha256 |
| `search_runs.csv` | the evaluation's run |
| `label_access_s2m0-recall.csv` | the label reads of the kept state (those of v2-s1-m1, copied with it, and the four of this milestone) |
| `state_records/s2m0-recall/`, `state_records/s2m0-search/` | the 232 small records of the two states (68 of the kept state, 164 of the scratch state): one per output file, and the run-once records of the jobs |

The scratch state `scratch/s2m0-search` (the 41 configurations that are not defaults, per week) was deleted on 2026-12-03, after its records were copied here and compared with the downloads. Its candidate files are gone; their sha256 are in its records.

**How to read the numbers** (`docs/proposal.md` §5.3; `hmrec.recall_search.select`):
- **The statistic** of a configuration is the union recall it adds to the six v1 channels at the reference quotas (R1 200, R2 and R3 whole, R4 300, R5 300, R6 500). It is averaged over the configuration's quota ladder (50, 100, … its maximum) and pooled by query over D1–D4, on 391,681 queries (78,193, 77,306, 120,190 and 115,992; derived from R1's rows at quota 200 in `search_prefix_check.csv`, 200 per query). For R6's pools it is the recall added to the other five channels.
- **D1–D4** are the same statistic within each week.
- **New article**: the added hits on the labels whose article was first sold within the 28 days before the anchor, divided by those labels, pooled over D1–D4 and averaged over the ladder.
- **No history**: the statistic over the customers without history only.
- **Rows per query** at the maximum cutoff, and the rows outside the base union per query.
- **Generation**: the work time of the configuration's step, summed over the four week jobs.
- **The rule**: a configuration replaces the default only if it is at least 1% higher (relative) and higher in at least 3 of the 4 weeks; the highest such configuration wins. Ablations select nothing. For R7 and R11, if the rule's choice is not the best on the channel's slice, nothing is selected and the user decides.

**Table 1: the selection** (`search_selection.csv`; `configs/v2/recall_selected.yaml`):

| Channel | Default | Selected | By | Statistic: default → selected | Against the default | Weeks higher |
|---|---|---|---|---|---|---|
| R7 | `content.fresh28` | `r6.fresh14` | the rule | 0.010620 → 0.018227 | +71.62% | 4 |
| R8 | `product_type.d180` | `department.d365` | the rule | 0.009290 → 0.012700 | +36.72% | 4 |
| R9 | `balanced.tau30` | `image_heavy.tau7` | the rule | 0.004743 → 0.005151 | +8.60% | 4 |
| R10 | `directed.d90` | `channel_directed.d180` | the rule | 0.005601 → 0.007091 | +26.60% | 4 |
| R11 | `momentum_3d.index_age_global` | `momentum_3d.global` | the user | 0.012400 → 0.012623 | +1.80% | 2 |
| R6 | `active` | `active` (default kept) | the rule | 0.096081 | – | – |

- **R7**: `r6.fresh14` is the rule's choice and also the best on R7's slice, the new articles (0.181458). On the customers without history the best R7 is `both.fresh28` (0.018935, against 0.016604); that slice is reported and decides nothing for R7.
- **R11 is the user's choice** (`docs/decisions.md`, 2026-12-03, "the results of the search; R11 chosen by the user"):
  - No R11 configuration qualified, so the rule kept the default. But `momentum_3d.global` is the best of the nine on R11's slice, the customers without history (0.016409 against 0.012349), so the rule selected nothing.
  - The user chose `momentum_3d.global`, with three reasons: the two configurations tie on the pooled statistic (each is higher in two weeks: `global` in D2 and D4, the default in D1 and D3), and on a tie the selection rule prefers the simpler one, which is the global order; it is the best of the nine on both slices R11 is meant for (no history 0.016409 against 0.012349; new article 0.102957 against 0.084724); and personalising by index group now overlaps with R8.
  - **The caveat**: the slice values are pooled over D1–D4, without a week-by-week test. The evaluation wrote no weekly slice values, so they are not in this report; no job was run for them.
  - A job copied its four files from the scratch state into the kept state (`search_kept_r11_trending.momentum_3d.global.csv`). `search_selection.csv` keeps the rule's row as written; the choice enters `configs/v2/recall_selected.yaml` through `scripts/v2_search_selected.py --user-choice`.
- **R6** keeps v1's active pool: the pool of articles sold in the last 28 days is 0.12% lower and higher in 2 weeks. It is the better of the two on the new articles (0.079654 against 0.079154).

**Table 2: R7, the cold-start channel** (maximum cutoff 200; slice: new article). Selected in bold.

| Configuration | Statistic | D1 | D2 | D3 | D4 | Against the default | Weeks higher | New article | No history | Rows per query | Outside the base per query | Generation, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `content.fresh28` (default) | 0.010620 | 0.011374 | 0.010969 | 0.008717 | 0.011853 | – | – | 0.104956 | 0.018654 | 200.0 | 180.1 | 60.5 |
| `content.fresh14` | 0.012055 | 0.012546 | 0.013292 | 0.009918 | 0.013115 | +13.51% | 4 | 0.122176 | 0.018865 | 200.0 | 187.1 | 54.8 |
| `content.sold28` | 0.005516 | 0.005769 | 0.005111 | 0.005193 | 0.005948 | -48.07% | 0 | 0.019851 | 0.018654 | 200.0 | 153.7 | 288.9 |
| `r6.fresh28` | 0.017058 | 0.018354 | 0.015964 | 0.014473 | 0.019593 | +60.62% | 4 | 0.161570 | 0.016760 | 200.0 | 150.9 | 27.5 |
| **`r6.fresh14`** | 0.018227 | 0.018269 | 0.018574 | 0.015270 | 0.021031 | +71.62% | 4 | 0.181458 | 0.016604 | 200.0 | 177.2 | 20.5 |
| `r6.sold28` | 0.000050 | 0.000065 | 0.000075 | 0.000050 | 0.000021 | -99.53% | 0 | 0.000224 | 0.000000 | 200.0 | 0.6 | 169.8 |
| `both.fresh28` | 0.016106 | 0.017113 | 0.016106 | 0.013419 | 0.018212 | +51.65% | 4 | 0.154746 | 0.018935 | 200.0 | 157.4 | 66.2 |
| `both.fresh14` | 0.017428 | 0.017786 | 0.018610 | 0.014570 | 0.019360 | +64.10% | 4 | 0.174784 | 0.018550 | 200.0 | 178.5 | 58.4 |
| `both.sold28` | 0.004454 | 0.004290 | 0.004247 | 0.004497 | 0.004659 | -58.06% | 0 | 0.007164 | 0.001321 | 200.0 | 48.3 | 312.3 |
| `text_only` (ablation) | 0.009825 | 0.010272 | 0.010009 | 0.008353 | 0.010925 | -7.49% | 0 | 0.096652 | 0.018654 | 200.0 | 182.0 | 60.2 |
| `image_only` (ablation) | 0.009789 | 0.010677 | 0.010096 | 0.007773 | 0.011074 | -7.83% | 0 | 0.096068 | 0.018654 | 200.0 | 182.0 | 59.5 |

**Table 3: R8, category popularity** (maximum cutoff 300):

| Configuration | Statistic | D1 | D2 | D3 | D4 | Against the default | Weeks higher | New article | No history | Rows per query | Outside the base per query | Generation, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `product_type.d180` (default) | 0.009290 | 0.011366 | 0.009097 | 0.008967 | 0.008352 | – | – | 0.018016 | 0.000000 | 242.9 | 134.7 | 143.4 |
| `product_type.d90` | 0.007384 | 0.008328 | 0.007308 | 0.006977 | 0.007219 | -20.52% | 0 | 0.015262 | 0.000000 | 201.6 | 111.9 | 143.4 |
| `product_type.d365` | 0.011395 | 0.014765 | 0.011072 | 0.010792 | 0.009964 | +22.67% | 4 | 0.020258 | 0.000000 | 267.9 | 149.1 | 134.6 |
| `department.d180` | 0.009950 | 0.011589 | 0.009573 | 0.009568 | 0.009494 | +7.11% | 4 | 0.023077 | 0.000000 | 236.9 | 125.2 | 169.6 |
| `department.d90` | 0.007705 | 0.008211 | 0.007428 | 0.007515 | 0.007746 | -17.05% | 0 | 0.018417 | 0.000000 | 195.4 | 104.1 | 152.7 |
| **`department.d365`** | 0.012700 | 0.015998 | 0.012177 | 0.011847 | 0.011710 | +36.72% | 4 | 0.027607 | 0.000000 | 264.5 | 142.2 | 174.2 |
| `hierarchical_price.d180` | 0.008961 | 0.010617 | 0.008566 | 0.008543 | 0.008541 | -3.54% | 1 | 0.019882 | 0.000000 | 245.6 | 113.2 | 157.8 |
| `hierarchical_price.d90` | 0.007119 | 0.007834 | 0.007021 | 0.006588 | 0.007251 | -23.37% | 0 | 0.016553 | 0.000000 | 204.4 | 94.3 | 177.3 |
| `hierarchical_price.d365` | 0.010864 | 0.013828 | 0.010313 | 0.010045 | 0.010080 | +16.95% | 4 | 0.022664 | 0.000000 | 269.5 | 124.6 | 146.4 |
| `hierarchical_no_price` (ablation) | 0.008557 | 0.010333 | 0.008463 | 0.008131 | 0.007865 | -7.88% | 0 | 0.018167 | 0.000000 | 245.6 | 109.4 | 133.8 |

**Table 4: R9, content similarity to active articles** (maximum cutoff 200):

| Configuration | Statistic | D1 | D2 | D3 | D4 | Against the default | Weeks higher | New article | No history | Rows per query | Outside the base per query | Generation, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `balanced.tau30` (default) | 0.004743 | 0.005156 | 0.004298 | 0.004772 | 0.004730 | – | – | 0.007907 | 0.000000 | 184.9 | 134.4 | 190.2 |
| `balanced.tau7` | 0.004982 | 0.005327 | 0.004580 | 0.004976 | 0.005023 | +5.04% | 4 | 0.008384 | 0.000000 | 184.9 | 134.9 | 190.3 |
| `image_heavy.tau30` | 0.004932 | 0.005428 | 0.004535 | 0.004890 | 0.004906 | +3.99% | 4 | 0.008574 | 0.000000 | 184.9 | 134.0 | 192.7 |
| **`image_heavy.tau7`** | 0.005151 | 0.005556 | 0.004803 | 0.005083 | 0.005179 | +8.60% | 4 | 0.008941 | 0.000000 | 184.9 | 134.4 | 193.5 |
| `text_only` (ablation) | 0.004296 | 0.004593 | 0.003770 | 0.004431 | 0.004306 | -9.43% | 0 | 0.007229 | 0.000000 | 184.9 | 139.4 | 189.9 |
| `image_only` (ablation) | 0.004797 | 0.005373 | 0.004395 | 0.004928 | 0.004539 | +1.14% | 3 | 0.008337 | 0.000000 | 184.9 | 148.9 | 187.3 |

**Table 5: R10, transitions** (maximum cutoff 300):

| Configuration | Statistic | D1 | D2 | D3 | D4 | Against the default | Weeks higher | New article | No history | Rows per query | Outside the base per query | Generation, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `directed.d90` (default) | 0.005601 | 0.005890 | 0.005260 | 0.005363 | 0.005879 | – | – | 0.005911 | 0.000000 | 194.5 | 112.4 | 101.1 |
| `directed.d60` | 0.004915 | 0.005117 | 0.004615 | 0.004649 | 0.005253 | -12.25% | 0 | 0.005248 | 0.000000 | 169.3 | 98.9 | 87.4 |
| `directed.d180` | 0.006987 | 0.007683 | 0.006486 | 0.006762 | 0.007084 | +24.74% | 4 | 0.006887 | 0.000000 | 238.4 | 139.8 | 137.6 |
| `channel_directed.d90` | 0.005656 | 0.005905 | 0.005278 | 0.005470 | 0.005935 | +0.99% | 4 | 0.006030 | 0.000000 | 194.5 | 111.7 | 141.7 |
| `channel_directed.d60` | 0.004991 | 0.005152 | 0.004639 | 0.004724 | 0.005394 | -10.88% | 0 | 0.005384 | 0.000000 | 169.3 | 98.5 | 123.6 |
| **`channel_directed.d180`** | 0.007091 | 0.007813 | 0.006493 | 0.006925 | 0.007173 | +26.60% | 4 | 0.007051 | 0.000000 | 238.4 | 139.1 | 198.6 |
| `swing.d90` | 0.004487 | 0.004268 | 0.004319 | 0.004443 | 0.004794 | -19.88% | 0 | 0.001241 | 0.000000 | 189.3 | 79.5 | 134.0 |
| `swing.d60` | 0.003635 | 0.003252 | 0.003584 | 0.003508 | 0.004059 | -35.10% | 0 | 0.001628 | 0.000000 | 155.7 | 63.5 | 104.5 |
| `swing.d180` | 0.005449 | 0.005657 | 0.005413 | 0.005225 | 0.005566 | -2.71% | 1 | 0.001035 | 0.000000 | 237.6 | 108.1 | 215.5 |

**Table 6: R11, trending** (maximum cutoff 150; slice: no history; the selection is the user's):

| Configuration | Statistic | D1 | D2 | D3 | D4 | Against the default | Weeks higher | New article | No history | Rows per query | Outside the base per query | Generation, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `momentum_3d.index_age_global` (default) | 0.012400 | 0.011343 | 0.013717 | 0.010631 | 0.014066 | – | – | 0.084724 | 0.012349 | 150.0 | 100.4 | 10.5 |
| `momentum_3d.age_global` | 0.008585 | 0.007634 | 0.009056 | 0.007023 | 0.010531 | -30.76% | 0 | 0.058959 | 0.012349 | 150.0 | 67.8 | 9.8 |
| **`momentum_3d.global`** | 0.012623 | 0.011151 | 0.015410 | 0.009309 | 0.015190 | +1.80% | 2 | 0.102957 | 0.016409 | 150.0 | 108.2 | 9.5 |
| `accel_7d.index_age_global` | 0.008148 | 0.010118 | 0.009972 | 0.009140 | 0.004575 | -34.29% | 0 | 0.050261 | 0.006252 | 150.0 | 89.1 | 10.6 |
| `accel_7d.age_global` | 0.004490 | 0.005736 | 0.006289 | 0.004542 | 0.002398 | -63.79% | 0 | 0.026339 | 0.006252 | 150.0 | 51.3 | 9.9 |
| `accel_7d.global` | 0.007045 | 0.009153 | 0.009828 | 0.006881 | 0.003938 | -43.19% | 0 | 0.051035 | 0.009551 | 150.0 | 90.6 | 9.6 |
| `price_drop.index_age_global` | 0.006547 | 0.008244 | 0.005047 | 0.008027 | 0.004869 | -47.20% | 0 | 0.000939 | 0.009039 | 150.0 | 120.5 | 10.9 |
| `price_drop.age_global` | 0.007000 | 0.009260 | 0.006108 | 0.009228 | 0.003764 | -43.54% | 0 | 0.001661 | 0.009039 | 150.0 | 114.8 | 10.1 |
| `price_drop.global` | 0.006622 | 0.008335 | 0.005582 | 0.008234 | 0.004489 | -46.60% | 0 | 0.000995 | 0.008343 | 150.0 | 120.8 | 9.7 |

**Table 7: R6's pool** (at 700; the statistic is the recall added to the other five v1 channels):

| Configuration | Statistic | D1 | D2 | D3 | D4 | Against the default | Weeks higher | New article | No history | Rows per query | Outside the base per query | Generation, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`active` (default)** | 0.096081 | 0.083152 | 0.097141 | 0.098230 | 0.101863 | – | – | 0.079154 | 0.105308 | 700.0 | 453.9 | 159.3 |
| `sold28` | 0.095965 | 0.082564 | 0.097175 | 0.098205 | 0.101872 | -0.12% | 2 | 0.079654 | 0.105231 | 700.0 | 454.5 | 164.8 |

What the tables show:
- **R7**: in the two pools of new articles (first sold within 28 or 14 days), the R6 vectors score better than the content vectors, and both together lie between them; the 14-day pool beats the 28-day pool for every scorer. The pools of all articles sold within 28 days add 48–99.5% less than the default: there R7 mostly ranks articles the base already holds (153.7, 0.6 and 48.3 rows per query outside the base union, against 180.1 for the default).
- **R8, R9, R10** add nothing on the customers without history (0 in every configuration): they start from a customer's purchases. R8 and R10 gain with the window in every taxonomy and kind: the longest of their grids (365 and 180 days) is the highest.
- **R11**: the three-day momentum beats the 7-day acceleration and the price drop in every personalisation.
- **No history**: among R7–R11 only R7 and R11 add recall there: R7 0.016604–0.018935 (except the pools of articles sold within 28 days), R11 at most 0.016409. R6's pools add 0.105 to the other five v1 channels.

**The ablations** (they select nothing):
- **R7**: text vectors only −7.49%, image vectors only −7.83% against the default, which uses both.
- **R8**: without the price kernel, 0.008557 against 0.008961 for `hierarchical_price.d180`, the same configuration with it (−4.50%, derived as 0.008557 / 0.008961 − 1).
- **R9**: text only −9.43%; image only +1.14% and higher in 3 weeks, below the selected `image_heavy.tau7` (+8.60%).

**Table 8: the depth curves** (`search_depth.csv`): the union recall added to the six v1 channels at each quota, pooled over D1–D4, with the recall of the configuration alone in brackets. R1 and R4 are in the base up to 200 and 300, so they add 0 there; R10 is shown next to R4 at the same quotas.

| Quota | R7 `r6.fresh14` | R8 `department.d365` | R9 `image_heavy.tau7` | R10 `channel_directed.d180` | R11 `momentum_3d.global` | R11 default | R1 | R4 (frozen) |
|---|---|---|---|---|---|---|---|---|
| 50 | 0.009072 (0.021424) | 0.003363 (0.048631) | 0.002248 (0.047894) | 0.001827 (0.041130) | 0.006485 (0.016427) | 0.006524 (0.018752) | 0 (0.042985) | 0 (0.067597) |
| 100 | 0.016466 (0.030111) | 0.006995 (0.078180) | 0.004211 (0.059450) | 0.003864 (0.060671) | 0.013212 (0.029965) | 0.012613 (0.035454) | 0 (0.073883) | 0 (0.093321) |
| 150 | 0.021719 (0.035883) | 0.010782 (0.101331) | 0.006156 (0.068345) | 0.006027 (0.076532) | 0.018171 (0.043726) | 0.018062 (0.052366) | 0 (0.099848) | 0 (0.112562) |
| 200 | 0.025651 (0.040040) | 0.014593 (0.120445) | 0.007988 (0.075919) | 0.008209 (0.089917) | | | 0 (0.123199) | 0 (0.127594) |
| 250 | | 0.018306 (0.137177) | | 0.010309 (0.101944) | | | 0.006659 (0.145147) | 0 (0.140462) |
| 300 | | 0.022162 (0.151989) | | 0.012307 (0.112341) | | | 0.012960 (0.165204) | 0 (0.151549) |

R6's active pool, added to the other five v1 channels (with R6 alone):

| Quota | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 | 650 | 700 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| added | 0.013419 | 0.027889 | 0.042247 | 0.056283 | 0.069422 | 0.082078 | 0.094167 | 0.105818 | 0.116880 | 0.127560 | 0.137751 | 0.147776 | 0.157289 | 0.166555 |
| alone | 0.097230 | 0.146338 | 0.184001 | 0.215529 | 0.242623 | 0.266688 | 0.288392 | 0.308282 | 0.326416 | 0.343290 | 0.358922 | 0.373858 | 0.387916 | 0.401118 |

- Every curve still rises at its maximum cutoff. The quotas are chosen in v2-s2-m2 from the union of the twelve channels.
- From R6's 500 places to 700 the added recall rises from 0.127560 to 0.166555; R1's places 201–300 add 0.012960.

**Table 9: the overlap of the eleven channels** (`search_overlap.csv`, pooled over D1–D4): the share of the row channel's (query, article) pairs that the column channel also returns. The v1 channels are at the reference quotas, R7–R11 at their maxima, and R2 and R3 are whole; the rows per query of each channel are in brackets. **The R11 row and column are the default, `momentum_3d.index_age_global`**: the evaluation wrote the table before the user's choice, and the overlap of `momentum_3d.global` with the other channels was not measured.

| Row channel (rows per query) | R1 | R2 | R3 | R4 | R5 | R6 | R7 | R8 | R9 | R10 | R11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 (200.0) | – | 0.4% | 0.8% | 11.4% | 9.3% | 47.8% | 7.2% | 16.8% | 2.1% | 14.1% | 19.6% |
| R2 (23.7) | 3.7% | – | 0.7% | 26.1% | 31.5% | 22.0% | 0.3% | 17.9% | 11.9% | 13.1% | 0.9% |
| R3 (31.6) | 5.3% | 0.5% | – | 54.8% | 43.9% | 27.9% | 1.9% | 28.2% | 21.3% | 25.6% | 2.0% |
| R4 (259.1) | 8.8% | 2.4% | 6.7% | – | 33.8% | 33.1% | 0.6% | 19.3% | 12.2% | 18.0% | 1.7% |
| R5 (245.6) | 7.6% | 3.0% | 5.6% | 35.6% | – | 38.5% | 0.6% | 21.6% | 11.2% | 18.3% | 2.2% |
| R6 (500.0) | 19.1% | 1.0% | 1.8% | 17.1% | 18.9% | – | 1.8% | 16.3% | 4.9% | 13.5% | 4.5% |
| R7 (200.0) | 7.2% | 0.0% | 0.3% | 0.7% | 0.7% | 4.6% | – | 6.5% | 1.5% | 1.6% | 21.5% |
| R8 (264.5) | 12.7% | 1.6% | 3.4% | 18.9% | 20.0% | 30.7% | 4.9% | – | 9.9% | 12.8% | 7.0% |
| R9 (184.9) | 2.3% | 1.5% | 3.6% | 17.1% | 14.9% | 13.2% | 1.7% | 14.1% | – | 6.7% | 1.4% |
| R10 (238.4) | 11.8% | 1.3% | 3.4% | 19.6% | 18.9% | 28.4% | 1.4% | 14.2% | 5.2% | – | 2.8% |
| R11 (150.0) | 26.1% | 0.1% | 0.4% | 2.9% | 3.6% | 14.9% | 28.7% | 12.3% | 1.7% | 4.4% | – |

The shares are derived from the pooled rows as `shared` divided by the row channel's pairs; the rows per query as its pairs / 391,681.

- R7's candidates are the most separate: at most 7.2% of them (with R1) are in a v1 channel. 21.5% of them are also in R11.
- R11 (the default) shares 26.1% of its pairs with R1 and 28.7% with R7. 12.3% of its pairs are also in R8.

**Table 10: the deeper R1 and R6 against the files of v2-s1-m1** (`search_prefix_check.csv`): this milestone's file at its maximum cutoff, cut to v2-s1-m1's quota, against v2-s1-m1's file.

| Week | R1 at 300, first 200: rows | Rows that differ | R6 at 700, first 500: rows | Rows only in the new / only in the old |
|---|---|---|---|---|
| D1 | 15,638,600 | 0 | 39,096,500 | 22 / 22 |
| D2 | 15,461,200 | 0 | 38,653,000 | 18 / 18 |
| D3 | 24,038,000 | 0 | 60,095,000 | 52 / 52 |
| D4 | 23,198,400 | 0 | 57,996,000 | 52 / 52 |

- R1's first 200 rows at 300 equal v2-s1-m1's file at 200 in every week.
- R6 differs in at most 52 rows of 60 million per week. The cause was not checked row by row. It is the case `docs/proposal.md` §4 names: R6 selects by a float32 matrix product at its cutoff, so at a near-tie a run at 700 cut to 500 can keep another article than a run at 500. The equal counts on both sides fit a swapped article.

**Time and memory** (`search_generation_D*.csv`, `search_configurations.csv`):
- The slowest step was R7 `both.sold28` in D3, 88.4 s of work; no configuration came near the stop of 60 minutes.
- The highest peak was 14.32 GB (R6's `sold28` pool in D3), against the line of 25 GB. Every R7–R11 step stayed at or below 7.79 GB.
- Each week's steps took 1,168–1,574 s of work in all; the evaluation took 1,789 s and peaked at 3.72 GB.

**The jobs** (`jobs.csv`; the cost is run time × 0.7824784 USD per hour, an estimate, not the bill):

| Job | Run time, s | Computed cost, USD |
|---|---|---|
| generation D1 (alone) | 1,336 | 0.2904 |
| generation D2 (side by side with D3 and D4) | 1,423 | 0.3093 |
| generation D3 | 1,757 | 0.3819 |
| generation D4 | 1,758 | 0.3821 |
| evaluation | 1,820 | 0.3956 |
| keep-only: R11 `momentum_3d.global` | 61 | 0.0133 |
| **6 jobs** | **8,155** | **1.7725** |

The cap of the milestone was 10 USD.

### 4.2 v2-s2-m1: the search of R6 on the GPU profile

No result exists yet. Phase 1 (the code, the tests, the options and rules of `configs/v2/r6_search.yaml`, the documents; no cloud action) is written; the runs are phase 2 (`docs/proposal.md` §5.4). This section will hold, from `results/v2_s2_m1/` only: every option of parts B and C with its weekly values, the margins, the ablation, the outcome of part D, R6 alone at 100, 300, 500 and 700 for v1's and v2's R6, and the costs with the training time of every run.

## 5. Stage 3: Pre-ranking

No result exists yet.

## 6. Stage 4: Ranking

No result exists yet.

## 7. Stage 5: Final test, full-customer run and Kaggle late submission

No result exists yet. This section will say that T1–T4 is used data (`docs/proposal.md` §3).

## 8. Limitations

Written before any result of v2; the section grows with the results.

- **R11's configuration is the user's choice on pooled slice values** (v2-s2-m0, §4.1): `momentum_3d.global` is the best of the nine on the customers without history and on the new articles, but these values are pooled over D1–D4 without a week-by-week test, and the evaluation wrote no weekly slice values. Its overlap with the other channels was not measured (the overlap table holds the default).
- **R1–R5 keep v1's hyperparameters** (the user's decision 3 of 2026-12-03, for compute). They were selected at v1's quotas, not at the deeper cutoffs of v2; only their quotas are chosen again. R6 is searched in v2-s2-m1, one change at a time from v1's settings (`docs/proposal.md` §5.4).
- **The windows of R8 and R10** (the user's decision 4 of 2026-12-03, evening): the selected windows of R8 (365 days) and R10 (180 days) are the longest of their grids (§4.1, Tables 3 and 5), so a longer window might be better. By the rule, the grids are not extended after the results.
- **The content vectors of R7 and R9** (CLIP ViT-B/32, 512 dimensions; all-MiniLM-L6-v2, 384 dimensions) were made outside this project from pretrained models and cannot be regenerated from this repository (the user's decision 6 of 2026-12-03).
- **Two R5 fits on Linux are not bit-identical** (found in v2-s1-m1, `docs/decisions.md`, 2026-12-02): with several OpenMP threads, two fits with the same settings and seed differ, so their lists can differ before the last item. One Linux fit per D week, cut to v1's quota, gives an R5 Recall@100 within 4.3e-5 (relative) of v1's laptop record and a union recall within 5.7e-5 (`results/v2_s1_m1/prefix_check.csv`, §3.2). On the real data, two fits on `c4-highcpu-16` with 13 threads did not differ: in v2-s1-m2 the repeat fit's recall equals the first fit's at every cutoff of D1–D4, and the R5 lists of one job equal those of an earlier job for every query (§3.3). A fit with another thread count differs: on `n1-standard-8` (5 threads) 99.94% of the D3 lists differ, with the recall within 2.89e-4 (§3.3). A week's candidates are generated once and then frozen, and a quota is a prefix of that one file (`docs/proposal.md` §4), so no result depends on a second fit.
- **The two-tower chain is validated only over the 16 weeks of this project** (D1–T4). v2 keeps v1's base model of R6 with a weekly fine-tune and does not run the challenger "a fixed sliding window trained from scratch every week" (`docs/decisions.md`, 2026-12-01). What the v1 records show of the chain: the Recall@100 of R6 rose from 14.52% (F1) to 16.01% (V4) and 20.46% (T4) (`docs/v1/final_report.md` §6.2, from `results/m6_candidates.csv` and `results/t_phase_recall.csv`); the training loss of the 11 weekly fine-tunes F1–T3 stayed between 5.503 and 5.575 (`results/m6_twotower_chain.csv`); the mean of the feature `tt_dot` fell week by week from 0.441 to 0.379 from F to T, 14% in all (`docs/v1/decisions.md`, 2026-11-18). This says nothing about a year of weekly updates: a long-running system would retrain the base model on a sliding window at intervals and continue the chain from the new base. In v2 the drift of the score scale is handled by normalising upstream scores within a query (`docs/proposal.md` §4), not by retraining.
