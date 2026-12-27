# hmrec: what H&M's customers will buy next week

**For each of {{customers}} customers, this project names the {{top_k}} articles, out of {{articles}}, that they are
most likely to buy in the coming week.** The data are those of H&M's competition on Kaggle.

It covers the whole way: rules that keep the answers out of the models, the models themselves, and a
weekly run in the cloud that publishes the lists and serves them.

[The final report](v2/final_report_v2.md) tells it in half an hour.
[Where to read on](#where-to-read-on) lists the rest.

**The state of this page**: an outline. Its table and its two figures are in place. Its claims stand
as bullets, and the text follows after a review.

## The result

**The second version, v2, recommends better than [the first](#v1) in every week it was tested on.**

| | v1 | v2 with LightGBM alone | v2 as served: a blend with DCNv2 |
|---|---|---|---|
| MAP@12, the {{test_week_count}} test weeks | {{map_v1_test}} | {{map_lightgbm_test}} | **{{map_blend_test}}** |
| against v1 | | {{gain_lightgbm_test}} | **{{gain_blend_test}}** |
| Kaggle, private score, one later week | {{kaggle_v1}} | {{kaggle_lightgbm}} | **{{kaggle_blend}}** |
| against v1 | | {{gain_lightgbm_kaggle}} | **{{gain_blend_kaggle}}** |
| where the score would stand among the {{teams}} teams of the final leaderboard | {{position_v1}} | {{position_lightgbm}} | {{position_blend}} |
| rankers trained and the buyers of one week scored, computed USD | | {{cost_lightgbm_week}} | {{cost_blend_week}} |

<sub>v1's MAP@12 is that of its locked system, measured again in v2's environment. Every Kaggle
score is that of a late submission, which has no rank: the table says where it would have
stood.</sub>

- **The measure.** MAP@12 is higher, the higher the bought articles stand in a customer's list. Its
  values are low, because a customer buys a few articles out of {{articles}}.
- **The weeks.** v2's test weeks were opened once, after its last choice, and nothing was chosen
  again afterwards. v1 had looked at them before. What was bought in the Kaggle week is known to
  Kaggle only.

## How it works

{{figure:system}}

- **Three stages.** Recall proposes articles, a small model cuts the list, and two rankers order
  what is left.
- **Each stage was chosen on weeks of its own**, as a rule by a test that was fixed before: an
  option replaces the current choice only if it is at least {{min_improvement}} better, and better in at least {{min_weeks}}
  of {{rule_weeks}} weeks. A few settings were chosen by a person who had seen the results. The report names
  them.
- **Only the past.** Everything computed for a week uses purchases before its first day. Tests hold
  this for every recall channel and every feature. Two things are as the competition's files give
  them, from the day of their export: a customer's age and the articles' descriptions.

## What we found

- **On the Kaggle week the gain is about half as large** as on the test weeks. It is the only week
  whose purchases nobody here had seen.
- **Most of the gain is there with LightGBM alone.** It comes from the cascade, and from {{recall_features}}
  features that recall channels bring to the ranker.
- **The second ranker costs much and adds little.** Against LightGBM alone, the blend stands at
  {{second_test}} on the test weeks and at {{second_kaggle}} on the Kaggle week, which we cannot tell from nothing. Two
  rankers cost {{cost_ratio}} times as much as one. A first deployment would run LightGBM alone.
- **One neural model does most of recall.** On the weeks that chose the channels, the two-tower
  model alone finds {{recall_r6_last}} of the purchases within {{k_last}} candidates. All {{channels_locked}} locked channels
  together find {{union_recall_d1500}}. The list that is served is shorter.
- **A longer candidate list did not help.** It holds many more of the purchases, and the lists of
  LightGBM, with which it was tried, are not measurably better.

## What it does not show

- **Whether customers would buy more.** Everything is measured on past purchases. There was no
  online test.
- **How sure the gain is.** The test weeks are used data, the Kaggle week is one week, and no
  interval is given for either.
- **A system that has run for months.** The weekly run made lists for every customer twice, for two
  past weeks. No customer ever saw one.
- **The same lists every time.** When the first of these weeks was computed again, {{lists_changed}} of the
  customers got another list. A part of the cause was then removed. What is left is DCNv2, whose
  training on a GPU is not repeatable bit for bit: with {{customers_small}} customers, a few lists still change.

## How it runs every week

{{figure:tick}}

- **One run closes the week that ended and opens the next.** It takes in the purchases, measures the
  lists that were served, updates the neural recall models, trains the rankers, scores every
  customer and publishes. The run in the figure was the first, so it had no week to close. It cost
  {{tick_usd}} USD. One that closes a week is planned at {{close_run_plan_usd}}.
- **A week is published whole or not at all.** A release names its lists, models and settings by
  their hash. It must pass {{release_checks}} checks, and if one fails, last week's lists stay. The two
  releases for every customer passed the {{full_release_checks}} that existed then.
- **A rollback moves one pointer.** On a copy of the system with every customer it was moved back
  and forward, and none of {{questions}} requests failed.
- **If DCNv2 fails, every customer gets LightGBM's list.** This was shown with {{customers_small}} customers, and
  so was a release that a failed check stopped.
- **It watches itself and tells a person**: the purchases that arrive, the quality of last week's
  lists, the scores that its models lean on, and its cost. An email goes out through one of {{policies}}
  alert policies, one of them v1's. A run that a person cancels raises no alert.
- **We broke it on purpose**, each time on a copy.
  [What happened](v2/final_report_v2.md#the-drills), and
  [at which scale each property was shown](v2/final_report_v2.md#at-which-scale-each-property-was-shown),
  is in the report. So is what was designed and not built, a schedule in production among it.

## What can be run today

| What | What it needs |
|---|---|
| The linters and the tests, on rows that are made up | a clone, and [uv](https://docs.astral.sh/uv/). On a Mac, LightGBM also needs Homebrew's `libomp`. Elsewhere, use the container image as ci does: with Docker, `make image-build` and `make image-test` |
| The two documents of v2 with their numbers and figures, this page, and the map of the code, written again from the committed files | a clone, uv, and `make setup-tools` for the figures |
| v1's recall on a laptop, from the raw files | the competition's files, which may not be passed on, **and vectors of the articles' pictures and texts**. Those were made outside this project, and no code here makes them |
| v1's ranker and its lists | also the two locked files of its neural recall model. They are not in this repository, and a model trained again is another file, which the lock refuses |
| The weekly runs | the prepared data, the locked models and the training rows that the earlier stages leave, none of them in this repository. v1's runs on a laptop too, v2's only in a Google Cloud project |
| The services and the alerts | a Google Cloud project, and a published release in it |

```bash
make setup          # the environment, from the lock file
make lint           # format, lint and types
make test-fast      # the unit tests, in parts side by side
make test           # the same and the integration tests, one after another
make setup-tools    # a second environment, for the figures
make report         # the documents of v2 and this page, from the result tables
make code-map       # the map of the code, from the code
```

**What cannot be run again.** The cloud was cleaned up on {{day_finished}}.

- **No further weekly run.** The data end on {{day_data_last}}, and the last run opened the week after
  that.
- **No look into a past stage** beyond its result tables, which are in this repository. Its
  candidates, features and scores are deleted. Computing them again starts from the inputs and costs
  about what it cost the first time, and a model trained on a GPU does not come out quite the same.
- **What was kept** in the cloud: the inputs, the locked models, the lists of the test weeks and of
  the Kaggle week, and both releases with their models.
- **What still answers**: the service of each version, to callers who have access. v2's can still be
  moved back to its earlier release.

## How this project was built

- The author set the goals, designed v1 and made the decisions. The decision logs hold them
  ([v2](v2/decisions_v2.md), [v1](v1/decisions_v1.md)).
- In v2, an advisor wrote some of the rules of choice and the predictions of the final test, and
  designed the weekly run. From the final test on, the advisor reviewed most plans before they ran,
  and from the weekly run on computed the numbers again afterwards.
- Most of the code was written by Claude Code, under the rules in [`AGENTS.md`](../AGENTS.md). It
  was written in small steps: a plan, a stop for a review, then the work and its report.
- Commits that Claude made carry a `Co-Authored-By` trailer: every commit of v2, and many of v1's.
  The author's own commits carry none, also where they hold code that Claude wrote.

## v1

**The first version is finished and archived**: a set of recall channels, one LightGBM ranker, and a
weekly pipeline on Cloud Run with a service.

- **Its result**: MAP@12 {{map_v1_recorded}} on the same test weeks, by its own report. A DeepFM ranker was
  tried and could not be told apart from LightGBM.
- **Its code** is the tag `v0.3`. v2 uses parts of it, and its service still answers.
- **Its documents** are a closed archive: the [report](v1/final_report_v1.md), the
  [design](v1/proposal_v1.md), the [design of its pipeline](v1/mlops_v1.md) and the
  [decision log](v1/decisions_v1.md).
- **How to run it** will stand in a document of its own, `docs/running.md`. Until then,
  [the README of the tag](https://github.com/HaokunLiu-Vincent/hm-recsys/blob/v0.3/README.md#install)
  says it.

## Where to read on

| To know | Read |
|---|---|
| what was found, and how good it is | [the final report of v2](v2/final_report_v2.md) |
| how a part works, to change or rebuild it | [the design of v2, as it was built](v2/proposal_v2.md), so far an outline |
| where the code of a part lies | [the map of the code](code_map.md), which begins with the files to read first |
| how one milestone was planned and what it measured | [the designs](v2/milestone_designs_v2.md) and [the results](v2/milestone_results_v2.md), milestone by milestone |
| how the weekly run is operated | [its runbook](v2/mlops_v2.md#127-the-runbook-m4), in the design of the weekly run, and [the set-up of the cloud](../infra/README.md) |
| what every other document is | [the index](README.md) |

Copyright (c) 2026 Haokun Liu. All rights reserved.
