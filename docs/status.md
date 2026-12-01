# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-02, at the end of phase 2 of v2-s1-m0.

## Milestone in progress

**v2-s1-m0: cloud environment setting** (`docs/proposal.md` §7), on branch `v2-s1-m0-cloud-env`. Both phases are done; the milestone waits for the user's choice and merge.

- **Phase 1 (code and documents, no cloud action): done.**
  - The v2 runtime: `hmrec.v2_runtime`, `configs/v2/runtime.yaml`, and the thread count and memory line applied in a tick.
  - The v2 entry to the locked Ranker: `hmrec.ranker.v2_entry`.
  - The runtime records: `step.json`, `{state}/results/v2_runtime.csv` and the model record.
  - The cost config and recorder of v2 jobs: `configs/v2/cloud.yaml`, `scripts/v2_record_job.py`.
  - The check of the copied inputs: `scripts/v2_check_inputs_copy.py`.
  - The infra scripts: `setup.sh` section 10, `teardown.sh`, the `v2-*` commands of `operate.sh`, and `infra/README.md` §8.
  - After the first run of `setup.sh`: the dataset role by a GRANT statement, and the removal of the Editor role of the Compute Engine default service account.
  - The CI run of the first image tag failed on a test of this milestone, which was fixed (`docs/decisions.md`, 2026-12-01).
- **Phase 2 (in the cloud): done.** The results are in `docs/final_report.md` §3.1 and `results/v2_s1_m0/`; the decision entry is `docs/decisions.md`, 2026-12-02.
  - The image of `0e890b1`.
  - The copy of the inputs, checked.
  - The prices: the C4 prices of the pricing page's prediction table, because its training table lists no C4.
  - The smoke test.
  - The benchmark on `c4-highcpu-16` with 16 and with 8 threads: V1 inside the sanity check in both settings.
  - Two BigQuery checks.
  - Five jobs, 0.7964 USD computed.
- **Not measured**: `c4-highcpu-24` (24 and 12 threads). Its job was refused at creation for the quota of C4 training CPUs in the region.

## Done

- v2-s0-m0: the v1 documents are archived under `docs/v1/`, and the v1 decision log is closed; the four documents of v2 and the index `docs/README.md` exist.

## Waits for the user

1. **The choice of the machine type and the thread count of v2** (`docs/proposal.md` §6, §7.4), from `docs/final_report.md` §3.1. A measured fact to weigh: the container of a `c4-highcpu-16` job has a CPU quota of 13, so a setting of 16 threads runs 16 threads on 13 CPUs.
2. Whether `c4-highcpu-24` is measured after the quota is raised (two more settings, a new cloud run that needs the user's permission and a cost cap).
3. Review of the commits of the branch, and its merge into `main`.

## What exists in the cloud

- **The v2 bucket**:
  - `inputs/`: 2.27 GiB;
  - `states/bench-c4h16-t16/` and `states/bench-c4h16-t8/`: 5.45 GiB each;
  - `scratch/smoke/`: two empty objects left by the smoke test.
- **The BigQuery dataset**: four external tables (`transactions`, `articles`, `customers`, `bench_v1_features`).
- **No job is running.**
- **At rest**: the bucket's storage, about 0.26 USD a month. That is 13.16 GiB (the sum of `v2-bucket-size` on 2026-12-01) × 0.020 USD per GiB-month (the price in `infra/README.md`). The tables, the account and the custom role cost nothing.

## Open questions

- The machine type and the thread count (above).
- The four other points of `docs/proposal.md` §6:
  - the cheap features of the pre-ranker;
  - the candidate budget;
  - CPU or GPU for DCNv2;
  - whether the weekly pipeline and the service move to v2.
- Closed on 2026-12-01: `configs/selection_rule.yaml` applies to v2 in full (`docs/decisions.md`, "The selection rule of v2 in full").
