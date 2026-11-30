# Where v2 stands

> Rewritten at the end of every milestone. This is not a history: the history is `docs/decisions.md` and git.
> Last written: 2026-12-01, at the end of v2-s0-m0.

## Milestone in progress

**v2-s0-m0: v1 docs archive and v2 docs skeleton.** Finished on branch `v2-s0-m0-docs`, not merged.

## Done

- v2-s0-m0: the v1 documents are archived under `docs/v1/`, and the v1 decision log is closed; the four documents of v2 and the index `docs/README.md` exist. No code computes anything differently.

## Waits for the user

- Review of branch `v2-s0-m0-docs` and its fast-forward merge into `main`.
- The task of v2-s1-m0 (cloud environment setting), which brings the cloud rules of v2.

## Open questions

- The five points of `docs/proposal.md` §6: machine type and thread count; the cheap features of the pre-ranker; the candidate budget; CPU or GPU for DCNv2; whether the weekly pipeline and the service move to v2.
- Whether the rest of `configs/selection_rule.yaml` applies to v2 unchanged: the minimum relative improvement of 1% and the tie-breaker "prefer the simpler and cheaper candidate". `docs/proposal.md` §3 names only the primary statistic and the "3 of 4 weeks" condition.
