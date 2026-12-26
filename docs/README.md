# Documents

## How an old path is read

The documents got their present places on 2026-12-26 (v2-s7-m1). Code, configs, result tables, the entries of the decision logs and the older prose of the documents still name the old places, and they are not rewritten. This rule reads them; it stands here and in [`AGENTS.md`](../AGENTS.md) §1, which also lists the frozen v1 files:

| Old path | Means now |
|---|---|
| `docs/proposal.md` | `docs/v2/milestone_designs_v2.md` |
| `docs/final_report.md` | `docs/v2/milestone_results_v2.md` |
| `docs/decisions.md` | `docs/v2/decisions_v2.md` |
| `docs/status.md` | `docs/v2/status_v2.md` |
| `docs/mlops_v2.md` | `docs/v2/mlops_v2.md` |
| `docs/v1/proposal.md` | `docs/v1/proposal_v1.md` |
| `docs/v1/mlops.md` | `docs/v1/mlops_v1.md` |
| `docs/v1/final_report.md` | `docs/v1/final_report_v1.md` |
| `docs/v1/decisions.md` | `docs/v1/decisions_v1.md` |

- **Section numbers did not change**: `docs/proposal.md` §5.24 is §5.24 of `docs/v2/milestone_designs_v2.md`.
- **Inside a frozen v1 file and inside an entry of the v1 decision log, `docs/X.md` means `docs/v1/X_v1.md`** instead: `docs/proposal.md` is v1's design there, and `docs/mlops.md` is `docs/v1/mlops_v1.md`. Only the closing entry of that log (2026-12-01) is read by the table.
- A path that a text calls the reference repository's (`../hm_recsys_v2`) is that repository's own document.
- New text writes the new path. No old path means a document that comes later in stage 7.

## v2

| File | What it is | Maintained |
|---|---|---|
| [`v2/milestone_designs_v2.md`](v2/milestone_designs_v2.md) | The design of v2, milestone by milestone: the design reference for v2 work | Yes, through stage 7, at the end of every milestone |
| [`v2/milestone_results_v2.md`](v2/milestone_results_v2.md) | The results of v2, milestone by milestone, written from result tables | Yes, through stage 7, at the end of every milestone |
| [`v2/decisions_v2.md`](v2/decisions_v2.md) | The decision log of v2 | Yes, append-only |
| [`v2/status_v2.md`](v2/status_v2.md) | Where v2 stands: the milestone in progress, open questions | Yes, rewritten at the end of every milestone |
| [`v2/mlops_v2.md`](v2/mlops_v2.md) | The design of stage 6, MLOps for v2: the tick as a pipeline, releases, the service, monitoring, the runbook (§12.7), retention, the clean-up (§13.6), drills, the trial of the orchestrator | Yes, with any later work on the pipeline or the service (stage 6 was closed on 2026-12-25) |

### The final report

**Start here to learn what v2 is and how good it is.** The report is read on its own, in about half an hour. It was finished in v2-s7-m2 (2026-12-27). A script takes every number of it from a committed file.

| File | What it is | Written by |
|---|---|---|
| [`v2/final_report_v2.md`](v2/final_report_v2.md) | The final report of v2, to be read on its own | `make report`; it is not edited by hand |
| [`v2/final_report_v2.source.md`](v2/final_report_v2.source.md) | Its text, with a placeholder for every number | hand |
| [`v2/final_report_v2.numbers.csv`](v2/final_report_v2.numbers.csv) | Every number of it: its value, the file it comes from, where it is shown | `make report` |
| [`v2/figures/`](v2/figures/) | Its figures, and what each was drawn from | `make report` |

## To come in stage 7

Each one is written in a milestone of its own. None exists yet.

| File | What it will be |
|---|---|
| `docs/v2/proposal_v2.md` | The design of v2, to be read on its own |
| a code map (its place is not decided) | Which part of the code does what |
| the root `README.md`, written again | The project at a glance, with v2 in it |
| a Word version of the final report | The same text and figures, made from `v2/final_report_v2.md` |

## v1: a closed archive

| File | What it is |
|---|---|
| [`v1/proposal_v1.md`](v1/proposal_v1.md) | The design of v1 (stages 1 and 2) |
| [`v1/mlops_v1.md`](v1/mlops_v1.md) | The design and record of stage 3 of v1; §17 the stage-3 designs, §18 the M10 calibration plan |
| [`v1/final_report_v1.md`](v1/final_report_v1.md) | The report of v1 (tag `v0.3`) |
| [`v1/decisions_v1.md`](v1/decisions_v1.md) | The decision log of v1, closed on 2026-12-01 |
