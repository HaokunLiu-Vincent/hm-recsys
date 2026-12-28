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
- New text writes the new path. No old path means one of the documents that came later in stage 7.

## v2

| File | What it is | Maintained |
|---|---|---|
| [`v2/milestone_designs_v2.md`](v2/milestone_designs_v2.md) | The design of v2, milestone by milestone: the design reference for v2 work | Yes, at the end of every milestone |
| [`v2/milestone_results_v2.md`](v2/milestone_results_v2.md) | The results of v2, milestone by milestone, written from result tables | Yes, at the end of every milestone |
| [`v2/decisions_v2.md`](v2/decisions_v2.md) | The decision log of v2 | Yes, append-only |
| [`v2/status_v2.md`](v2/status_v2.md) | Where v2 stands: what is done, what is left, open questions | Yes, rewritten at the end of every milestone |
| [`v2/mlops_v2.md`](v2/mlops_v2.md) | The design of stage 6, MLOps for v2: the tick as a pipeline, releases, the service, monitoring, the runbook (§12.7), retention, the clean-up (§13.6), drills, the trial of the orchestrator | Yes, with any later work on the pipeline or the service (stage 6 was closed on 2026-12-25) |

### The documents to be read on their own

A script writes each of these: the numbers come from committed files, and the lines of the map from the code itself. **None is edited by hand**; what a person writes is in the last column.

| File | What it is | Written by | From |
|---|---|---|---|
| [`v2/final_report_v2.md`](v2/final_report_v2.md) | The final report of v2. **Start here to learn what v2 is and how good it is**; it takes about half an hour | `make report` | [`v2/final_report_v2.source.md`](v2/final_report_v2.source.md) |
| [`v2/final_report_v2.docx`](v2/final_report_v2.docx) | The same report as a Word file, to pass on or to print. The Markdown file is the original | `make report-word`, which needs pandoc | [`v2/final_report_v2.md`](v2/final_report_v2.md); its look is in [`../configs/v2/final_report_word.yaml`](../configs/v2/final_report_word.yaml), and [`v2/final_report_v2.word.csv`](v2/final_report_v2.word.csv) records what it was made from |
| [`v2/proposal_v2.md`](v2/proposal_v2.md) | The design of v2, as it was built and locked, for a reader who changes a part of it or builds it again | `make report` | [`v2/proposal_v2.source.md`](v2/proposal_v2.source.md) |
| [`code_map.md`](code_map.md) | Which file of the code does what, and where to begin reading. One code tree serves v1 and v2 | `make code-map` | [`../configs/code_map.yaml`](../configs/code_map.yaml) and the first line of each file |
| [`../README.md`](../README.md) | The front page of the repository | `make report` | [`root_readme.source.md`](root_readme.source.md) |
| [`v2/final_report_v2.numbers.csv`](v2/final_report_v2.numbers.csv) | Every number of these texts: its value, the file it comes from, and where it is shown | `make report` | [`../configs/v2/final_report.yaml`](../configs/v2/final_report.yaml) |
| [`v2/figures/`](v2/figures/) | The figures, and what each was drawn from | `make report` | the same config |

One is written by hand:

| File | What it is | Maintained |
|---|---|---|
| [`running.md`](running.md) | What can be run, what it needs, and how: the installation, the checks, what works without the data, the data, v1 from the raw files and week by week on a laptop, and where the cloud is described | Yes, when a command changes |

## v1: a closed archive

| File | What it is |
|---|---|
| [`v1/proposal_v1.md`](v1/proposal_v1.md) | The design of v1 (stages 1 and 2) |
| [`v1/mlops_v1.md`](v1/mlops_v1.md) | The design and record of stage 3 of v1; §17 the stage-3 designs, §18 the M10 calibration plan |
| [`v1/final_report_v1.md`](v1/final_report_v1.md) | The report of v1 (tag `v0.3`) |
| [`v1/decisions_v1.md`](v1/decisions_v1.md) | The decision log of v1, closed on 2026-12-01 |
