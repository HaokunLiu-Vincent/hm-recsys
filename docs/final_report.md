# hm-recsys v2 — report

> **No result of v2 exists yet.** A stage's section is written when its results exist, from result tables only. The design is `docs/proposal.md`; the report of v1 is `docs/v1/final_report.md`.

---

## 1. Summary

No result exists yet.

## 2. Stage 0: documents

This stage reorganised the documents (v2-s0-m0) and produces no result.

## 3. Stage 1: Foundation

No result exists yet. v2-s1-m0 (the cloud environment and the runtime of v2, `docs/proposal.md` §7) has written its code and its documents; its measurements (the smoke test, the four benchmark settings, the BigQuery checks) are made in its second phase and are reported here when they exist.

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
