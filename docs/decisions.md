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
