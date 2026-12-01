# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-01, at the end of phase 1 of v2-s1-m0.

## Milestone in progress

**v2-s1-m0: cloud environment setting** (`docs/proposal.md` §7), on branch `v2-s1-m0-cloud-env`.

- **Phase 1 (code and documents, no cloud action): done.**
  - The v2 runtime: `hmrec.v2_runtime`, `configs/v2/runtime.yaml`, and the thread count and memory line applied in a tick.
  - The v2 entry to the locked Ranker: `hmrec.ranker.v2_entry`.
  - The runtime records: `step.json`, `{state}/results/v2_runtime.csv` and the model record.
  - The cost config and recorder of v2 jobs: `configs/v2/cloud.yaml`, `scripts/v2_record_job.py`. The prices are marked "not read yet".
  - The check of the copied inputs: `scripts/v2_check_inputs_copy.py`.
  - The infra scripts: `setup.sh` section 10, `teardown.sh`, the `v2-*` commands of `operate.sh`, and `infra/README.md` §8. After the first run of `setup.sh`: the dataset role by a GRANT statement, and the removal of the Editor role of the Compute Engine default service account.
  - The documents: this file, `docs/proposal.md` §3, §5, §6, §7, §8, `docs/decisions.md`, `docs/final_report.md` §8, and `AGENTS.md` §1, §4, §12, §13.
- **Phase 2 (in the cloud): not started.** It waits for the user's "continue with phase 2".

## Done

- v2-s0-m0: the v1 documents are archived under `docs/v1/`, and the v1 decision log is closed; the four documents of v2 and the index `docs/README.md` exist.

## Waits for the user

1. Review of the commits of phase 1, and the push of the image tag `image-v2-s1-m0-2` on the commit the report names (it builds the image of phase 2). The tag `image-v2-s1-m0` (commit `0c13042`) built an image, but its CI run failed on a test of this milestone; that image is not used (`docs/decisions.md`, "the CI run of the tag `image-v2-s1-m0` failed").
2. As the owner:
   - add the v2 names of `infra/env.example` to `infra/.env` and run `infra/setup.sh`. Its first run stopped at its last step, the operator's role on the dataset; that step is now a GRANT statement, and the Editor role of the Compute Engine default service account is removed (`docs/decisions.md`, "two corrections of `infra/setup.sh`"). Run it again: what exists is left alone;
   - raise the budget alert;
   - check the Vertex AI custom-training quota of `c4-highcpu-16` and `c4-highcpu-24` in the region.
3. "continue with phase 2": the copy of the inputs, the prices, the smoke test, the four benchmark settings, the BigQuery checks (`docs/proposal.md` §7.4, §7.5), with a cap of 15 USD.
4. After phase 2: the choice of the machine type and the thread count of v2 (`docs/proposal.md` §6, §7.4).

## Open questions

- The machine type and the thread count (above).
- The four other points of `docs/proposal.md` §6:
  - the cheap features of the pre-ranker;
  - the candidate budget;
  - CPU or GPU for DCNv2;
  - whether the weekly pipeline and the service move to v2.
- Closed on 2026-12-01: `configs/selection_rule.yaml` applies to v2 in full (`docs/decisions.md`, "The selection rule of v2 in full").
