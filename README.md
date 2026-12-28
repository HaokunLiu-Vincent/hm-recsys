<!-- Written by scripts/v2_final_report.py from docs/root_readme.source.md and
configs/v2/final_report.yaml. Do not edit it here: change the source text, then `make report`. -->

# hmrec: what H&M's customers will buy next week

**For each of 1,371,980 customers, this project names the 12 articles, out of 105,542, that they are
most likely to buy in the coming week.** The data are those of H&M's competition on Kaggle.

It covers the whole way: rules that keep the answers out of the models, the models themselves, a
weekly run in the cloud that publishes the lists, and a service that answers with them.
[The final report](docs/v2/final_report_v2.md) tells it in half an hour, and
[the end of this page](#where-to-read-on) says what else there is to read.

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

<sub>v1's MAP@12 is that of its final, locked system, measured again in v2's environment. Every
Kaggle score is that of a late submission, which has no rank: the table says where it would have
stood. The costs on this page are our own count, from run times and list prices, and not a
bill.</sub>

- **MAP@12** is higher, the higher the bought articles stand in a customer's list. Its values are
  low, because a customer buys a few articles out of 105,542.
- **The test weeks were opened once to judge v2**, after its last choice, and nothing was chosen
  again afterwards. But v1 had been measured on them before, and some choices of v2's design come
  from that. What was bought in the Kaggle week, only Kaggle knows.

## How it works

![Flow diagram. Recall: five channels give 772 candidates per customer, which hold 48.53% of the purchases of the week. A LightGBM pre-ranker keeps 300, which hold 38.11%. A LightGBM ranker and a DCNv2 score them, and the mean of their standardised scores gives 12 articles.](docs/v2/figures/system.png)

**Figure 1.** The served system, from the recall channels to the 12 articles.

Recall proposes articles, a small model cuts the list, and two rankers order what is left. Three
rules guard the numbers:

- **Only the past counts.** Everything computed for a week uses purchases before its first day, and
  tests hold this for every recall channel and every feature. Some things are known only as they
  were on the day when the competition's files were made, a customer's age and the articles'
  descriptions among them.
- **The rule of choice comes before the result.** Each stage was chosen on weeks of its own. As a
  rule, an option replaced the current choice only if it was at least 1% better, and better in at
  least three of four weeks. Some choices were made by a person who had seen the results, the small
  model and the DCNv2 of the served system among them. The report names them all.
- **What is chosen is locked.** Each stage ended with one file, its lock, which holds what was
  chosen and the hash of every model. No lock was changed afterwards.

## What we found

- **On data that nobody here had seen, about half of the gain is left.** That is the Kaggle week.
- **Most of the gain is there with LightGBM alone.** It comes from the cascade of stages, and from
  five features that recall channels bring to the ranker.
- **The second ranker costs much and adds little.** Against LightGBM alone, the blend stands at
  +1.39% on the test weeks. On the Kaggle week it is +0.38%, which we cannot tell from nothing. Two
  rankers cost 2.26 times as much as one, so a first deployment would run LightGBM alone.
- **One neural model does most of recall.** On the weeks that chose the channels, the two-tower
  model alone finds 56.19% of the purchases within 1,500 candidates. All six locked channels
  together find 57.02%. The list that is served is shorter, and popularity has no place in it.
- **A longer candidate list did not help.** It holds many more of the purchases, but the lists of
  LightGBM, with which it was tried, are not measurably better. This was asked after the test weeks
  were opened, and the answer was only reported.

## What it does not show

- **Whether customers would buy more.** Everything was measured on past purchases, without an online
  test.
- **How sure the gain is.** The test weeks are used data, the Kaggle week is one week, and no
  interval is given for either.
- **A system that has run for months.** The weekly run made lists for every customer twice, for two
  past weeks. No customer ever saw one.
- **The same lists every time.** A week that is trained twice can differ in a few lists out of
  68,984, because DCNv2's training on a GPU is not repeatable bit for bit. The two releases for
  every customer were made before another cause was removed, and there it was 4.3% of the lists.

## How it runs every week

![Gantt chart: first the tasks that close the week before, short in this first run, then the training of the models, then eighteen groups of customers, a few side by side, and last the publishing.](docs/v2/figures/tick.png)

**Figure 2.** One weekly run, task by task.

**One run closes the week that ended and opens the next.** It takes in the purchases, measures the
lists that were served, updates the neural recall models, trains the rankers, scores every customer
and publishes. The run in the figure was the first for every customer, so it had no week to close.
It cost 4.14 USD. The second one closed a week. It was stopped once and resumed, and cost 4.96 in
all; without a stop it is planned at 4.31.

- **A week is published whole or not at all.** A release names its lists, models and settings by
  their hash, and it must pass fourteen checks. If one fails, last week's lists stay. The two
  releases for every customer passed the thirteen that existed then.
- **Going back moves one pointer.** On a copy of the system with every customer it moved back and
  forward, and none of 485 requests failed.
- **If DCNv2 fails, every customer gets LightGBM's list.** This was shown with 68,984 customers, and
  so was a release that a failed check stopped.
- **It watches itself**: the purchases that arrive, the quality of last week's lists, the scores
  that its models lean on, and its cost. An email goes to a person when a run stops, when a release
  is refused, or when a stage finds clearly fewer purchases for three weeks, among others. A
  cancelled run raises no alert.
- **We broke it on purpose**, each time on a copy. The report says
  [what happened](docs/v2/final_report_v2.md#the-drills), and
  [at which scale each property was shown](docs/v2/final_report_v2.md#at-which-scale-each-property-was-shown).
  It also says what was designed and not built, such as a schedule in production.

## What can be run today

**From a clone alone: the tests, the documents and the decisions. The data and the locked models are
not in this repository.**

| With | You can run |
|---|---|
| a clone and [uv](https://docs.astral.sh/uv/) | the linters and the tests, on rows that are made up. The searches of v2's pre-ranker and rankers, decided again from the result tables. The report, the design, this page and the map of the code, written again |
| the competition's files, which may not be passed on, **and vectors of the articles' pictures and texts**, which were made outside this project | v1's data preparation and its simple recall channels. It stops at the neural channel, whose model files are not here, and the ranker needs that channel |
| access to this project's private storage | v1's weekly run and its service, on a laptop |
| that, and a Google Cloud project | v2's stages, computed again from the inputs, and only after them its weekly run, which starts from their files; the services and the alerts of both versions |

[Running the code](docs/running.md) has the commands, and says what each part needs and where it stops.
To begin:

```bash
make setup          # the environment, from the lock file
make lint           # format, lint and types
make test-fast      # the unit tests
make setup-tools    # a second environment, for the figures
make report         # the report, the design and this page, from the result tables
```

On a Mac, LightGBM also needs `brew install libomp`. Elsewhere, use the container image, as ci does:
with Docker, `make image-build` and `make image-test`.

**What cannot be run again.** The cloud was cleaned up on 26 Dec 2026.

- **No weekly run for a later week.** The data end on 22 Sep 2020, and the last run opened the week
  after that. To make one of its past weeks again, deleted files have to be computed first.
- **No look into a past stage** beyond its result tables, which are in this repository. Nearly all
  of its candidates, features and scores are deleted. They can be computed again from the inputs, at
  about the first cost, but a model trained on a GPU does not come out quite the same.
- **What is left** in the cloud, among other files: the inputs, the locked models, both releases
  with their models, and the lists of the test weeks and of the Kaggle week. The service of each
  version is still there for callers who have access, and v2's can still go back to its earlier
  release.

## How this project was built

The author worked with two AI assistants, both of them Claude: an advisor and a coding agent.

- **The author** set the goals and the constraints, made every decision, and ran the cloud project.
  The decision logs hold the decisions ([v2](docs/v2/decisions_v2.md), [v1](docs/v1/decisions_v1.md)).
- **The advisor** is an AI too: Claude, in a chat of its own, apart from the coding agent. The
  author and the advisor worked out the designs and the rules of choice together. The advisor wrote
  the task texts for the coding agent and reviewed its reports. The author accepted, changed or
  rejected what it proposed. All of this holds for v1 as well. In v2, from the final test on, the
  advisor reviewed most plans before they ran, and from the weekly run on it computed the reported
  numbers again.
- **The coding agent**, Claude Code, wrote most of the code under the rules in
  [`AGENTS.md`](AGENTS.md). It worked in small steps: a plan, a stop for a review, then the work
  and its report.

Commits that Claude made carry a `Co-Authored-By` trailer: every commit of v2, and many of v1's. The
author's own commits carry none, also where they hold code that Claude wrote.

## v1

**The first version is finished and archived.** Its recall channels feed one LightGBM ranker, and a
weekly pipeline on Cloud Run published the lists of past weeks to a service.

- **Its result**: MAP@12 0.039194 on the same test weeks, by its own report. A DeepFM ranker was
  tried and could not be told apart from LightGBM.
- **Its code** is the tag `v0.3`. v2 uses parts of it, and its service is still there.
- **Its documents** are a closed archive: the [report](docs/v1/final_report_v1.md), the
  [design](docs/v1/proposal_v1.md), the [design of its pipeline](docs/v1/mlops_v1.md) and the
  [decision log](docs/v1/decisions_v1.md).
- **How to run it**: [from the raw files](docs/running.md#7-v1-from-the-raw-files), or
  [week by week on a laptop](docs/running.md#8-v1s-weekly-run-and-its-service-on-a-laptop).

## Where to read on

| To know | Read |
|---|---|
| what was found, and how good it is | [the final report of v2](docs/v2/final_report_v2.md) |
| how a part works, to change it or build it again | [the design of v2, as it was built](docs/v2/proposal_v2.md) |
| where the code of a part lies | [the map of the code](docs/code_map.md), which begins with the files to read first |
| how to run what can be run | [running the code](docs/running.md) |
| how one milestone was planned and what it measured | [the designs](docs/v2/milestone_designs_v2.md) and [the results](docs/v2/milestone_results_v2.md), milestone by milestone |
| how the weekly run is operated | [its runbook](docs/v2/mlops_v2.md#127-the-runbook-m4), in the design of the weekly run, and [the set-up of the cloud](infra/README.md) |
| what every other document is | [the index](docs/README.md) |

Copyright (c) 2026 Haokun Liu. All rights reserved.
