# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-02, after the user accepted phase 2 of v2-s1-m0.

## Milestone in progress

**v2-s1-m0: cloud environment setting** (`docs/proposal.md` §7), on branch `v2-s1-m0-cloud-env`. Both phases are done and phase 2 is accepted. The milestone waits for the branch's `ci` run and the user's merge.

- **Phase 1 (code and documents, no cloud action): done.**
  - The v2 runtime: `hmrec.v2_runtime`, `configs/v2/runtime.yaml`, and the thread count and memory line applied in a tick.
  - The v2 entry to the locked Ranker: `hmrec.ranker.v2_entry`.
  - The runtime records: `step.json`, `{state}/results/v2_runtime.csv` and the model record.
  - The cost config and recorder of v2 jobs: `configs/v2/cloud.yaml`, `scripts/v2_record_job.py`.
  - The check of the copied inputs: `scripts/v2_check_inputs_copy.py`.
  - The infra scripts: `setup.sh` section 10, `teardown.sh`, the `v2-*` commands of `operate.sh`, and `infra/README.md` §8.
  - After the first run of `setup.sh`: the dataset role by a GRANT statement, and the removal of the Editor role of the Compute Engine default service account.
  - The CI run of the first image tag failed on a test of this milestone, which was fixed (`docs/decisions.md`, 2026-12-01).
- **Phase 2 (in the cloud): done and accepted.** The results are in `docs/final_report.md` §3.1 and `results/v2_s1_m0/`; the decision entry is `docs/decisions.md`, 2026-12-02, "the measurements of phase 2".
  - The image of `0e890b1`.
  - The copy of the inputs, checked.
  - The prices: the C4 prices of the pricing page's prediction table, because its training table lists no C4.
  - The smoke test.
  - The benchmark on `c4-highcpu-16` with 16 and with 8 threads: V1 inside the sanity check in both settings.
  - Two BigQuery checks.
  - Five jobs, 0.7964 USD computed.
  - Not measured: `c4-highcpu-24` (24 and 12 threads). Its job was refused at creation for the quota of C4 training CPUs in the region, and the user decided not to measure it.
- **The user's decisions after phase 2** (`docs/decisions.md`, the three entries of 2026-12-02 after "the measurements of phase 2"):
  - The machine type of v2 jobs is `c4-highcpu-16`, provisionally; it is reviewed when a stage's workload is known.
  - All runs of one comparison use the same machine type and thread count, and every record names them (no longer "fixed for the whole of v2").
  - The default thread count (`HMREC_V2_THREADS=all`) is the floor of the container's CPU quota, and the affinity count without a quota; a number overrides it. The runtime records got two columns, `cpu_quota` and `thread_source`.
    - Code and tests are done; no image was built for the change.
    - The image of v2-s1-m1 carries it.
  - The order of a new image: push the branch, its `ci` run passes, then an image tag.

## Done

- v2-s0-m0: the v1 documents are archived under `docs/v1/`, and the v1 decision log is closed; the four documents of v2 and the index `docs/README.md` exist.

## Waits for the user

1. Review of the commits of the branch, and its merge into `main`, once its `ci` run has passed.

## What exists in the cloud

- **The v2 bucket**:
  - `inputs/`: 2.27 GiB;
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: 5.45 GiB each. They are finished records: their `v2_runtime.csv` has the header from before 2026-12-02, so they take no further tick;
  - `scratch/smoke/`: two empty objects left by the smoke test.
- **The BigQuery dataset**: four external tables (`transactions`, `articles`, `customers`, `bench_v1_features`).
- **No job is running.**
- **At rest**: the bucket's storage, about 0.26 USD a month. That is 13.16 GiB (the sum of `v2-bucket-size` on 2026-12-01) × 0.020 USD per GiB-month (the price in `infra/README.md`). The tables, the account and the custom role cost nothing.

## Open questions

- The machine type of each later stage: `c4-highcpu-16` is provisional (`docs/proposal.md` §6).
- The four other points of `docs/proposal.md` §6:
  - the cheap features of the pre-ranker;
  - the candidate budget;
  - CPU or GPU for DCNv2;
  - whether the weekly pipeline and the service move to v2.
- Closed on 2026-12-01: `configs/selection_rule.yaml` applies to v2 in full (`docs/decisions.md`, "The selection rule of v2 in full").
- Closed on 2026-12-02: the thread count is no longer fixed for the whole of v2; a comparison fixes its own.
