<!-- Written by scripts/v2_final_report.py from docs/root_readme.source.md and
configs/v2/final_report.yaml. Do not edit it here: change the source text, then `make report`. -->

# hmrec: what H&M's customers will buy next week

**For each of 1,371,980 customers, this project names the 12 articles, out of
105,542, that they are most likely to buy in the coming week.** The data are those of H&M's
competition on Kaggle.

It covers the whole way: rules that keep the answers out of the models, the models themselves, and a
weekly run in the cloud that publishes the lists and serves them.

[The final report](docs/v2/final_report_v2.md) tells it in half an hour.
[Where to read on](#where-to-read-on) lists the rest.

**The state of this page**: an outline. Its table and its two figures are in place. Its claims stand
as bullets, and the text follows after a review.

## The result

**The second version, v2, recommends better than [the first](#v1) in every week it was tested on.**

| | v1 | v2 with LightGBM alone | v2 as served: a blend with DCNv2 |
|---|---|---|---|
| MAP@12, the four test weeks | 0.039163 | 0.040898 | **0.041464** |
| against v1 | | +4.43% | **+5.88%** |
| Kaggle, private score, one later week | 0.03600 | 0.03700 | **0.03714** |
| against v1 | | +2.78% | **+3.17%** |
| where the score would stand among the 2,954 teams of the final leaderboard | 4 | 3 | 3 |
| rankers trained and the buyers of one week scored, computed USD | | 0.065 | 0.147 |

<sub>v1's MAP@12 is that of its locked system, measured again in v2's environment. Every Kaggle score
is that of a late submission, which has no rank: the table says where it would have stood.</sub>

- **The measure.** MAP@12 is higher, the higher the bought articles stand in a customer's list. Its
  values are low, because a customer buys a few articles out of 105,542.
- **The weeks.** v2's test weeks were opened once, after its last choice. v1 had looked at them
  before. What was bought in the Kaggle week is known to Kaggle only.

## How it works

![Flow diagram. Recall: five channels give 772 candidates per customer, which hold 48.53% of the purchases of the week. A LightGBM pre-ranker keeps 300, which hold 38.11%. A LightGBM ranker and a DCNv2 score them, and the mean of their standardised scores gives 12 articles.](docs/v2/figures/system.png)

**Figure 1.** The served system, from the recall channels to the 12 articles.

- **Three stages.** Recall proposes articles, a small model cuts the list, and two rankers order what
  is left.
- **Each stage was chosen on weeks of its own**, by a rule that was fixed before: an option replaces
  the current choice only if it is at least 1% better, and better in at least
  three of four weeks.
- **Only the past.** Everything computed for a week uses purchases before its first day. Tests hold
  this for every recall channel and every feature.

## What we found

- **On unseen data the gain is about half as large** as on the test weeks.
- **Most of it is there with LightGBM alone.** The second ranker costs much and adds little. Two
  rankers cost 2.26 times as much as one, and on the Kaggle week the blend stands at
  +0.38%, which we cannot tell from nothing. A first deployment would run LightGBM alone.
- **One neural model does most of recall.** The two-tower model alone finds 56.19% of the
  purchases within 1,500 candidates. All six locked channels together find
  57.02%.
- **A longer candidate list did not help.** It holds many more of the purchases, and the final lists
  are not measurably better.

## What it does not show

- **Whether customers would buy more.** Everything is measured on past purchases. There was no online
  test.
- **How sure the gain is.** The test weeks are used data, the Kaggle week is one week, and no interval
  is given for either.
- **A system that has run for months.** The weekly run served every customer for two past weeks.
- **The same lists every time.** The training of DCNv2 on a GPU is not repeatable bit for bit, so a few
  lists change when a week is computed again.

## How it runs every week

![Gantt chart: first the tasks that close the week before, short in this first run, then the training of the models, then eighteen groups of customers, a few side by side, and last the publishing.](docs/v2/figures/tick.png)

**Figure 2.** One weekly run, task by task.

- **One run closes the week that ended and opens the next.** It takes in the purchases, measures the
  lists that were served, updates the neural recall models, trains the rankers, scores every customer
  and publishes. This one cost 4.14 USD.
- **A week is published whole or not at all.** A release names its lists, models and settings by their
  hash. It must pass fourteen checks, and if one fails, last week's lists stay.
- **A rollback moves one pointer.** It was moved back and forward on a copy of the system, and none of
  485 requests failed.
- **If DCNv2 fails, every customer gets LightGBM's list.**
- **It watches itself and tells a person**: the purchases that arrive, the quality of last week's
  lists, the scores that its models lean on, and its cost. An email goes out through ten
  alert policies.
- **We broke it on purpose**, each time on a copy.
  [What happened](docs/v2/final_report_v2.md#the-drills), and
  [at which scale each property was shown](docs/v2/final_report_v2.md#at-which-scale-each-property-was-shown),
  is in the report. So is what was designed and not built, a schedule in production among it.

## What can be run today

| What | What it needs |
|---|---|
| The linters and the tests, on rows that are made up | a clone, and [uv](https://docs.astral.sh/uv/). On a Mac, LightGBM also needs Homebrew's `libomp`. Elsewhere, use the container image, as ci does |
| The two documents of v2 with their numbers and figures, this page, and the map of the code, written again from the committed files | a clone |
| v1's steps on a laptop, from the raw files to its lists | the competition's files, which may not be passed on, **and vectors of the articles' pictures and texts**. Those were made outside this project, and no code here makes them |
| The weekly runs, the services and the alerts | a Google Cloud project, and in it what the earlier stages leave: the inputs, the locked models, the training rows |

```bash
make setup          # the environment, from the lock file
make lint           # format, lint and types
make test-fast      # the unit tests, in parts side by side
make test           # every test, one after another
make setup-tools    # a second environment, for the figures
make report         # the documents of v2 and this page, from the result tables
make code-map       # the map of the code, from the code
```

**What cannot be run again.** The cloud was cleaned up on 26 Dec 2026.

- **No further weekly run.** The data end on 22 Sep 2020, and the last run opened the week after
  that.
- **No look into a past stage** beyond its result tables, which are in this repository. Its candidates,
  features and scores are deleted. Computing them again starts from the inputs and costs about what it
  cost the first time.
- **What still answers**: the service of each version, to callers who have access. v2's can still be
  moved back to its earlier release.

## How this project was built

- The author set the goals and the rules by which the system chooses, designed v1, reviewed every
  result and made the decisions. The decision logs hold them ([v2](docs/v2/decisions_v2.md),
  [v1](docs/v1/decisions_v1.md)).
- From the middle of v2 on, an advisor also reviewed each plan before it ran, and its numbers
  afterwards.
- Most of the code was written by Claude Code, under the rules in [`AGENTS.md`](AGENTS.md). It was
  written in small steps: a plan, a stop for a review, then the work and its report.
- Commits that Claude made carry a `Co-Authored-By` trailer: every commit of v2, and many of v1's. The
  author's own commits carry none, also where they hold code that Claude wrote.

## v1

**The first version is finished and archived**: a set of recall channels, one LightGBM ranker, and a
weekly pipeline on Cloud Run with a service.

- **Its result**: MAP@12 0.039194 on the same test weeks, by its own report. A DeepFM ranker
  was tried and could not be told apart from LightGBM.
- **Its code** is the tag `v0.3`. v2 uses parts of it, and its service still answers.
- **Its documents** are a closed archive: the [report](docs/v1/final_report_v1.md), the
  [design](docs/v1/proposal_v1.md), the [design of its pipeline](docs/v1/mlops_v1.md) and the
  [decision log](docs/v1/decisions_v1.md).
- **How to run it** moves to a document of its own, `docs/running.md`.

## Where to read on

| To know | Read |
|---|---|
| what was found, and how good it is | [the final report of v2](docs/v2/final_report_v2.md) |
| how a part works, to change or rebuild it | [the design of v2, as it was built](docs/v2/proposal_v2.md) |
| where the code of a part lies | [the map of the code](docs/code_map.md), which begins with the files to read first |
| how one milestone was planned and what it measured | [the designs](docs/v2/milestone_designs_v2.md) and [the results](docs/v2/milestone_results_v2.md), milestone by milestone |
| how the weekly run is operated | [its runbook](docs/v2/mlops_v2.md#127-the-runbook-m4), in the design of the weekly run, and [the set-up of the cloud](infra/README.md) |
| what every other document is | [the index](docs/README.md) |

Copyright (c) 2026 Haokun Liu. All rights reserved.
