<!-- Written by scripts/v2_final_report.py from docs/v2/proposal_v2.source.md and
configs/v2/final_report.yaml. Do not edit it here: change the source text, then `make report`. -->

# v2 of a fashion recommender: the design, as it was built

This document is for a reader who wants to change or rebuild a part of v2, or to know exactly how
one part works. It assumes only the [summary of the final report](final_report_v2.md#1-summary).

- **What it describes**: the system as it was built and locked, in the present tense.
- **What it is not**: results. They are in the [final report](final_report_v2.md). Where a choice
  needs its reason, one number and a link stand here.
- **What it sums up**: [`milestone_designs_v2.md`](milestone_designs_v2.md), the design milestone by
  milestone with what was tried, and [`mlops_v2.md`](mlops_v2.md), the design of the weekly run.
- **How to check it**: each section ends with the code, the configs and the locks that it describes.
  A script takes every number from those files, or from a committed result table.

Contents: [what v2 is for](#1-what-v2-is-for) · [the protocol](#2-the-protocol) ·
[the data and the state](#3-the-data-and-the-state) · [recall](#4-recall) ·
[pre-ranking](#5-pre-ranking) · [ranking](#6-ranking) · [evaluation](#7-evaluation) ·
[the weekly run](#8-the-weekly-run) · [releases and the service](#9-releases-and-the-service) ·
[versions](#10-versions) · [monitoring and alerts](#11-monitoring-and-alerts) ·
[compute and cost](#12-compute-and-cost) · [the code](#13-the-code) ·
[not built, and what we would change](#14-designed-and-not-built-and-what-we-would-change)

## 1. What v2 is for

**v2 makes one list of 12 articles for every customer, once a week. Each weekly run can be checked,
made again and undone.**

![Flow diagram. Recall: five channels give 772 candidates per customer, which hold 48.53% of the purchases of the week. A LightGBM pre-ranker keeps 300, which hold 38.11%. A LightGBM ranker and a DCNv2 score them, and the mean of their standardised scores gives 12 articles.](figures/system.png)

**Figure 1.** The served system, from the recall channels to the 12 articles.

### The goals

- A better weekly list than v1's, measured by MAP@12 on weeks on which v2 chose nothing.
- A cascade in place of one ranker behind a short list. Recall is wide and cheap. Each later stage
  sees fewer articles and spends more on each.
- The data choose the final ranker, without a favourite: LightGBM, DCNv2, or a blend of the two.
- One weekly run for every customer. It trains, scores, publishes, and measures the week that just
  closed. What it makes is published, rolled back or withdrawn as a whole.

### What it does not try to do

- It runs no model when a customer arrives. The service looks a finished list up.
- The data hold purchases, but no page views, no stock, and nothing a customer was shown.
- It runs no experiment on customers. Every result is measured on past weeks.
- It does not choose its settings again by itself. A new setting needs a new lock.

### The constraints

- **The data end on 22 Sep 2020.** The weekly run is shown on past weeks that it plays again.
- **v1 stays as it was.** Its locks and records are not changed. Its code got a few additions, which
  do nothing without v2's settings. As a rule, v2 imports v1's functions where they do the same.
- **The heavy work runs on rented machines, by the minute.** Every job has a machine type and a time
  limit, and its cost is computed from its time (section 12).
- **The repository is public.** No file holds a customer's purchases, a bucket's name or a key.
- **A locked choice is not made again.** Each stage builds on the locked output of the one before.

| Locks that this section describes |
|---|
| [`configs/v2/recall.lock.yaml`](../../configs/v2/recall.lock.yaml), [`configs/v2/prerank.lock.yaml`](../../configs/v2/prerank.lock.yaml), [`configs/v2/rank.lock.yaml`](../../configs/v2/rank.lock.yaml) |

## 2. The protocol

**Each stage is chosen on weeks of its own. Its options and the rule that selects were fixed before
its results. Where a person decided after seeing them, this section says so.**

![Strip of weeks from 3 Jun 2020 to 29 Sep 2020: recall weeks, pre-ranking weeks, validation weeks, test weeks and the Kaggle week.](figures/weeks.png)

**Figure 2.** The weeks at the end of the data, and what each was used for.

### The weeks

- **Each stage has weeks of its own, later than those of the stage before.** A choice looks better
  than it is on the weeks that made it. Later weeks show what it is worth.
- A week starts on a Wednesday, because the data end on a Tuesday and Kaggle's week starts the day
  after. Its first day is the cut: what lies before it is history, the week itself the answers.
- One customer in one week is one question to the system. The code calls it a query. On past weeks
  these are the customers who bought something, in the weekly run all customers.
- To predict a week, the pre-ranker and both rankers learn from the four weeks before it. So the
  first pre-ranker learns from the recall weeks, and the first ranker from the pre-ranking weeks.

| Weeks | In the code | Days | What is chosen on them | By which measure |
|---|---|---|---|---|
| Recall weeks | D1–D4 | 3 Jun 2020 to 30 Jun 2020 | the channels, their settings, their places | the share of a customer's purchases that the channels find together |
| Pre-ranking weeks | F1–F4 | 1 Jul 2020 to 28 Jul 2020 | the pre-ranker, its features, the length of its list | the share of a customer's purchases that are among the 300 it keeps |
| Validation weeks | V1–V4 | 29 Jul 2020 to 25 Aug 2020 | the two rankers and the blend | MAP@12 |
| Test weeks | T1–T4 | 26 Aug 2020 to 22 Sep 2020 | nothing | MAP@12 of the locked system |
| Kaggle week | K | 23 Sep 2020 to 29 Sep 2020 | nothing | Kaggle's private score |

**The test weeks are used data.** v1 was measured on them, and some choices of v2 come from what v1
showed there. v2 opened them after its locks and chose nothing on them.

### What keeps the answers out

If one purchase of the week itself slips into a feature, every result built on it looks too good,
and nothing in the result shows why. So code holds most of these rules:

| Rule | What enforces it |
|---|---|
| Only purchases before the week's first day are used | Every stage takes its purchases through one module that filters by date. It checks the dates of what it returns, and raises an error on a later one. (One table, which only describes lists, cuts by date itself) |
| No channel and no feature sees a later purchase | Tests add purchases on the first day and after it. The result has to stay the same |
| The answers of a week are read in few places | One function returns them. Each stage has a door in front of it, which refuses every other week and writes a read down before it happens. A test finds any other reader (section 7) |
| Options are fixed before their results | The options of a search stand in a config that is committed before its first job. From pre-ranking on, a job runs only a part that the search's plan allows at that moment |
| A purchase that recall missed stays missed | It is added to no training set, and its customer stays in the mean |

### The rule that selects

- A new option replaces the current one only if it is at least 1% better over all queries of the
  four weeks together, and better in at least three of them.
- **Several options may pass.** Recall then takes the best one; of its two neural models, only the
  best option is tested at all. The later stages prefer what is simpler or cheaper: among the
  options within 1% of the best, the first in the order of the config. For trees, epochs and list
  length, and for the pre-ranker's learning rate, leaves and negatives, they take the cheapest value
  that is close enough to the best.
- **Where training is random, its noise is measured first.** An option of the two neural recall
  models also has to win by more than the spread of their seeds. The LightGBM ranker's search used
  the larger of 1% and the spread of three seeds. DCNv2's options are judged by the mean of three.
- The weekly updates of those recall models have only three such weeks, because none comes before
  the first one. Two of the three have to be better.
- **A person still decided some things after seeing results of the selection weeks:**
  - **in recall**, how the channels share the places was planned anew after a first result, and the
    settings of the trending channel were picked by hand;
  - **in pre-ranking**, the locked model is a combination that was added after the search, and the
    small neural network was not tuned after its first result;
  - **in ranking**, the number of trees, and the DCNv2 of the blend, which was picked among eight
    whose blends had been reported.

### The locks

- A lock is one file for one stage. It holds what was chosen, the settings in force or the file that
  holds them, the hashes of its models and of the tables behind it, and what was measured.
- A script writes it once, from committed tables and configs. No lock is edited or replaced.
- A job then applies the lock to the same weeks again, with the lists or the models that exist, and
  compares the result with the tables. It trains nothing.
- Later code takes what was chosen from the lock, and settings that nobody chose from the stage's
  config. **The LightGBM ranker is an exception.** Its learning rate, the number and size of its
  leaves and its negatives stand in the lock, but the code reads them from the record of its search
  (`search_parts_S2-f1.csv`) and compares only its trees, its seed and its features.
- The weekly run first compares the hashes of the locks and of the configs on its list. Not on it
  are v1's locks, and the search configs that say what the name of a neural recall model stands for.
- Three of v1's locks still give settings: of v1's channels, most of those of its two-tower model,
  and parameters of its LightGBM ranker. The lock of its features only has to be unchanged.

### The one evaluation

- What we expected of the test weeks stood in a config before any prediction was made and frozen.
- A gate opens the answers only if the whole path was rehearsed on the last validation week and
  neither code nor configs changed since. Every frozen file must have its recorded hash, no result
  may exist yet, and the read is written down first.

| Code that this section describes | Configs | Locks |
|---|---|---|
| [`src/hmrec/data/asof.py`](../../src/hmrec/data/asof.py), [`src/hmrec/data/queries.py`](../../src/hmrec/data/queries.py), [`src/hmrec/data/folds.py`](../../src/hmrec/data/folds.py), [`src/hmrec/locks.py`](../../src/hmrec/locks.py), [`src/hmrec/recall_search/select.py`](../../src/hmrec/recall_search/select.py), [`src/hmrec/r6_search/select.py`](../../src/hmrec/r6_search/select.py), [`src/hmrec/preranking/search_rule.py`](../../src/hmrec/preranking/search_rule.py), [`src/hmrec/ranking/search_rule.py`](../../src/hmrec/ranking/search_rule.py), [`src/hmrec/ranking/dcn_search_rule.py`](../../src/hmrec/ranking/dcn_search_rule.py), [`src/hmrec/frozen_candidates/lock.py`](../../src/hmrec/frozen_candidates/lock.py), [`src/hmrec/union_search/lock_check.py`](../../src/hmrec/union_search/lock_check.py), [`src/hmrec/preranking/prerank_lock.py`](../../src/hmrec/preranking/prerank_lock.py), [`src/hmrec/ranking/final_lock.py`](../../src/hmrec/ranking/final_lock.py), [`src/hmrec/final_test/gate.py`](../../src/hmrec/final_test/gate.py) | [`configs/fold_manifest.yaml`](../../configs/fold_manifest.yaml), [`configs/selection_rule.yaml`](../../configs/selection_rule.yaml), [`configs/v2/final_eval.yaml`](../../configs/v2/final_eval.yaml) | [`configs/v2/recall.lock.yaml`](../../configs/v2/recall.lock.yaml), [`configs/v2/prerank.lock.yaml`](../../configs/v2/prerank.lock.yaml), [`configs/v2/rank.lock.yaml`](../../configs/v2/rank.lock.yaml), [`configs/locks/channels.lock.yaml`](../../configs/locks/channels.lock.yaml), [`configs/locks/twotower.lock.yaml`](../../configs/locks/twotower.lock.yaml), [`configs/locks/ranker.lock.yaml`](../../configs/locks/ranker.lock.yaml), [`configs/locks/features.lock.yaml`](../../configs/locks/features.lock.yaml) |

## 3. The data and the state

**Every table, model and list has a record that holds the hash of each of its files. A later step
reads it only through that record.**

### The inputs

| Input | What it holds |
|---|---|
| Purchases | 31,788,324 lines from 20 Sep 2018 to 22 Sep 2020: a customer, an article, a day, a price and the kind of sale |
| Articles | 105,542 articles: product code, type, three kinds of group, section and colour. v2 added a small table with their departments |
| Customers | 1,371,980 customers with their age on the day of the export. Membership and newsletter settings are from that day too, and v2 leaves them out |
| Pictures and texts | one vector of 512 numbers for an article's picture (`CLIP ViT-B/32`) and one of 384 for its description (`all-MiniLM-L6-v2`), made outside this project |

- The tables are prepared once. Long ids become small numbers, and dates the days since the first.
- The prepared tables carry the hash of their settings. A reader with other settings is refused.
- An age counts as one of five ranges. A missing and an impossible age have ranges of their own.
- Most channels offer only **active** articles: those sold at least three times in the last 28 days.

### How a week and a query are named

- The code calls a week's first day its anchor. Everything is computed as of an anchor.
- A query's number holds its week, so no two weeks share one. The rest of it is the customer's place
  among the buyers on past weeks, and the customer's own number in the weekly run.
- The calendar file ends with the last test week. Code for the Kaggle week adds it to its own view.

### The folders of one weekly run

A **state** is one folder of the bucket. v2's code never writes a state of an earlier stage. This is
the work state of one weekly run: `{week}` is the week it predicts, `{closed}` the week that just
ended, `{group}` one group of customers. On the right is the task that writes it (section 8).

```
inputs/                           the run's own purchases, all before the anchor     c1-ingest
recall/{group}/queries.parquet    the customers of the group                         o1-base
chains/r6/{closed}                the two-tower model after its update               c4-chain-r6
chains/r12/{closed}               the sequence model after its update                c4-chain-r12
search/{week}/r5_factors          the one matrix factorisation of the week           o1-base
search/{group}/r5_factors         the group's part of it                             o1-base
search/{group}/                   one ranked list per channel, and its vectors       o5-shard
prerank/{group}/{source}          what the features are looked up in                 o5-shard
prerank/{group}/table             one row per candidate, with its features           o5-shard
prerank_search/m0-models/{week}   the pre-ranker                                     o2-prerank
prerank_search/m0-panels/{group}  the articles it keeps                              o5-shard
ranking/{group}/wide              one row per kept article, with the features        o5-shard
final_test/lgb_model/{week}       the LightGBM ranker                                o3-lgb
final_test/lgb_scores/{group}     its score of each kept article                     o5-shard
final_test/dcn_model/{week}       DCNv2                                              o4-dcn
final_test/dcn_scores/{group}     its score of each kept article                     o6-dcn
final_test/top12-{order}/{group}  one list per customer, for each order              o5-shard, o6-dcn
.../{closed}/...                  the buyers' rows, moved out of last week's groups  c3-samples
prerank/{closed}/samples          the closed week as training rows                   c3-samples
ranking/{closed}/samples          the same for the two rankers                       c3-samples
```

- Once a week is closed and the run that closed it has published, only its models, its lists and its
  training rows are still needed. The rows of the rankers are `ranking/{closed}/samples` together
  with `ranking/{closed}/wide`, which holds their features.

### Records and hashes

- A step writes its files aside, moves them to where they belong, and writes the record last. The
  bucket moves files, not folders, so a step can end halfway, and only the record says that all are
  there. As a rule, files without their record stop the next run, and a person looks at them.
- A finished output is never written again. Only result tables grow by rows, without a record.
- A record names a file by its place in its state, or in the bucket if another state holds it. It
  never names the bucket.
- A job copies the inputs to its own disk and compares each file with a committed list of hashes.
  The purchases of a weekly run are the run's own file, and are compared with its record. The full
  table from which the run cuts this file is compared with no hash.
- Every step writes down its commit, its container image, its machine type and its thread setting.
- An image holds the hash of its code. A job compares it when it writes its commit down, and stops
  if a file was changed. The image of the service holds none.

| Code that this section describes | Configs |
|---|---|
| [`src/hmrec/data/preprocess.py`](../../src/hmrec/data/preprocess.py), [`src/hmrec/data/metadata.py`](../../src/hmrec/data/metadata.py), [`src/hmrec/data/catalog.py`](../../src/hmrec/data/catalog.py), [`src/hmrec/data/histories.py`](../../src/hmrec/data/histories.py), [`src/hmrec/data/day_index.py`](../../src/hmrec/data/day_index.py), [`src/hmrec/data/id_maps.py`](../../src/hmrec/data/id_maps.py), [`src/hmrec/paths.py`](../../src/hmrec/paths.py), [`src/hmrec/local_inputs.py`](../../src/hmrec/local_inputs.py), [`src/hmrec/data_manifest.py`](../../src/hmrec/data_manifest.py), [`src/hmrec/code_tree.py`](../../src/hmrec/code_tree.py), [`src/hmrec/git_state.py`](../../src/hmrec/git_state.py), [`src/hmrec/r6_search/records.py`](../../src/hmrec/r6_search/records.py), [`src/hmrec/tick_v2/layout.py`](../../src/hmrec/tick_v2/layout.py), [`src/hmrec/tick_v2/inputs.py`](../../src/hmrec/tick_v2/inputs.py), [`src/hmrec/tick_v2/shards.py`](../../src/hmrec/tick_v2/shards.py), [`src/hmrec/tick_v2/retention.py`](../../src/hmrec/tick_v2/retention.py) | [`configs/preprocess.yaml`](../../configs/preprocess.yaml), [`configs/catalog.yaml`](../../configs/catalog.yaml), [`configs/queries.yaml`](../../configs/queries.yaml), [`configs/data_manifest.json`](../../configs/data_manifest.json), [`configs/v2/article_departments_manifest.json`](../../configs/v2/article_departments_manifest.json) |

## 4. Recall

**The lock holds six channels, and five of them name candidates at the length that is served. Most
places belong to one neural model.**

### What every channel does

No later stage can bring back what recall misses. So what it finds counts here, not the order.

- A channel gets the queries of a week and the history before it. It returns a ranked list of
  articles for each customer, with a rank and a score.
- One function checks each list before it is written: no article twice for one customer, no gap in
  the ranks, a tie broken by the smaller article number.
- The age of a purchase is counted in days, and a purchase of yesterday is one day old.
- The scores of the two-tower model and of matrix factorisation come from the function that also
  computes the features from the same vectors. So recall and features agree.

### The locked channels

| Channel | In the code | An article's score for a customer | Which articles | Places at 800 | Places at 1,500 |
|---|---|---|---|---|---|
| Two-tower model | R6 | the dot product of two learned vectors | active ones | 700 | 1,350 |
| Repurchase | R2 | the customer's purchases of it in 365 days, each worth exp(−age / 30) | those the customer bought, active or not | 100 | 100 |
| Same product in another colour | R3 | the customer's purchases of the product in 180 days, each worth exp(−age / 30), times one plus the article's sales in 7 days | active ones that the customer did not buy in that time | 100 | 100 |
| Matrix factorisation (WALS) | R5 | the dot product of two fitted vectors | active ones | 50 | 100 |
| New articles | R7 | the two-tower model's dot product | those first sold in the last 14 days | 50 | 100 |
| Popularity | R1 | the sales in the customer's age range in 7 days, each worth exp(−age / 3) | active ones, filled up from the sales to everyone | none | 100 |

- The length of a list is a budget: the mean number of articles per customer stays below it, each
  article counted once. At the served length the mean was 784 on the recall weeks.
- **Matrix factorisation** is fitted again every week, on 180 days. Each purchase is worth
  exp(−age / 60). The confidence in a pair is one plus 60 times its sum. It takes 15 rounds, with a
  penalty of 0.1, to vectors of 128 numbers. Without a purchase in these days there is no list.

### The two-tower model

- **The article's side** puts these next to each other:
  - the picture projected to 128 numbers (zeros if there is none), and the text to 128;
  - embeddings of the article's ID (64) and of its product code (32). Both start at zero, so the
    rest places a new article;
  - embeddings of product type, garment group, section and colour (16 each). Product group and index
    group have at most 20 values, and are written out as zeros and ones.

  One hidden layer of 256 units leads to a vector of 128 numbers with length one.
- **The customer's side** sends the last 50 purchases, the same article on one day counted once,
  through the article's side and averages them with a learned weight for each position. The age
  range stands beside the result as zeros and ones, and the same kind of layers follow. No other
  customer field is read. A customer without a purchase gets a vector from the age range alone.
- **A training row** is a customer, a day, one article bought on it, and the purchases before it.
- **The loss** asks each row of a batch of 512 to pick its own article among those of the batch
  (softmax, temperature 0.05). Articles that sell more are in more batches, so the logarithm of an
  article's share is taken off. Other purchases of the same customer and day do not count as wrong.
- **The base model** learned from the 182 days before 3 Jun 2020: two epochs of Adam at 0.001. 1% of
  the customers are held out. The loss on them is watched and decides nothing.
- **The weekly update** trains two more epochs at 0.0003. Its rows are those of the week that closed
  and older ones drawn from the 28 days before it, which make up 50% of them. Adam and the articles'
  shares start anew. The updated model predicts the next week, and the next update starts from it.

### The sequence model

- It is a GRU4Rec: a recurrent layer reads only the last 50 purchases, in order. Its last state is
  the customer's vector. Without a purchase there is none, and a first purchase is no training row.
- Its article's side has the design of the two-tower model's, with weights of its own. The loss is
  the same, with batches of 1,024 rows and temperature 0.05.
- Its base model took five epochs at 0.001 on the same days. Its weekly update takes one epoch at
  0.0001, also with 50% older rows. The rate is constant, and no customer is held out.
- **It names no candidate.** Its first 50 places would add only 0.27 articles per customer to the
  longest list. Its dot product is a feature of the pre-ranker and of both rankers.

### How the union is put together

- **Who takes part.** A channel that v1 did not have stayed only if the union with it passed the
  rule of section 2 against the union without it. The channel of new articles only had to pass on
  purchases of new articles, the trending channel on customers without an earlier purchase. The
  first did, the second did not.
- **Who gets places.** Repurchase and the same-product channel start with 100 places each, which
  hold most of what they can find. Then 50 places at a time go to the channel that raises the
  union's recall most for each article added, over the recall weeks together. No step is undone.
- **One computation for every length.** The lock holds the lengths 800, 1,000, 1,200 and 1,500. No
  channel has more places in a shorter list than in a longer one. So the lists are made once, with
  the places of the longest, joined, and then cut. A person took the longest from the curve of
  recall against length, as planned; the rule chose the served one (section 5).
- **The limit of this stage**: the channels and their places were chosen on the recall weeks only,
  by the share of purchases that the union finds under the same limit of candidates. Whether a
  channel's candidates end up in the final list was not part of the choice.

### The channels without places

| Channel | In the code | What the later stages get from it |
|---|---|---|
| Popularity | R1 | rank and score from its places in the longest list, and an article's sales in the customer's age range |
| Co-purchase | R4 | for a candidate, how often others bought it together with what this customer bought |
| Sequence model | R12 | the dot product of its two vectors |
| Trending | R11 | the growth of an article's sales, the last three days against 28, times the logarithm of one plus the three days' sales |
| Popularity by department, next purchases | R8, R10 | two scores that are computed for the rankers' table and not used |
| Picture and text | R9 | nothing |

- **The co-purchase score** starts from pairs. `count(i, j)` is the number of customers who bought
  both articles in 365 days. A customer with many articles counts less: one divided by the logarithm
  of one plus their number. `count(i)` counts the buyers of `i` in the same way. For a bought
  article `i`, a partner `j` is as strong as
  `count(i, j) / (count(i)^alpha * count(j)^(1 - alpha))`, with alpha at 0.7.
  - Each article keeps its 100 strongest partners among the active ones.
  - A candidate gets the sum over the different articles that the customer bought in those days,
    each worth exp(−age / 30) by its last purchase. Without a kept partner it has no score.
- What each channel finds alone, and why five are served:
  [the final report, section 4](final_report_v2.md#4-recall).

| Code that this section describes | Configs | Locks |
|---|---|---|
| [`src/hmrec/recall/`](../../src/hmrec/recall/), [`src/hmrec/recall/twotower/`](../../src/hmrec/recall/twotower/), [`src/hmrec/recall_v2/`](../../src/hmrec/recall_v2/), [`src/hmrec/recall_v2/sequential/`](../../src/hmrec/recall_v2/sequential/), [`src/hmrec/r6_search/`](../../src/hmrec/r6_search/), [`src/hmrec/r12_search/`](../../src/hmrec/r12_search/), [`src/hmrec/frozen_candidates/`](../../src/hmrec/frozen_candidates/), [`src/hmrec/union_search/inclusion.py`](../../src/hmrec/union_search/inclusion.py), [`src/hmrec/union_search/allocate.py`](../../src/hmrec/union_search/allocate.py), [`src/hmrec/gpu_compute/scoring.py`](../../src/hmrec/gpu_compute/scoring.py), [`src/hmrec/vectors.py`](../../src/hmrec/vectors.py), [`src/hmrec/preranking/r4_source.py`](../../src/hmrec/preranking/r4_source.py) | [`configs/v2/r6_search.yaml`](../../configs/v2/r6_search.yaml), [`configs/v2/r12_search.yaml`](../../configs/v2/r12_search.yaml), [`configs/v2/recall_search.yaml`](../../configs/v2/recall_search.yaml), [`configs/v2/union_search.yaml`](../../configs/v2/union_search.yaml), [`configs/v2/union_ceiling.yaml`](../../configs/v2/union_ceiling.yaml), [`configs/v2/frozen_candidates.yaml`](../../configs/v2/frozen_candidates.yaml) | [`configs/v2/recall.lock.yaml`](../../configs/v2/recall.lock.yaml), [`configs/locks/channels.lock.yaml`](../../configs/locks/channels.lock.yaml), [`configs/locks/twotower.lock.yaml`](../../configs/locks/twotower.lock.yaml) |

## 5. Pre-ranking

**A small LightGBM reads 38 cheap features of every candidate and keeps each customer's best 300.**

It cuts the list before the features get expensive: those of the rankers are computed only for the
articles that it keeps. The number 300 was fixed in the plan and is not the result of a search.

### Its table

- One row is one candidate: a customer, a week and an article.
- Each feature is a lookup, a sum of looked-up values, or a dot product of vectors that exist
  already. No model runs on a pair, so the table can hold every candidate.

| Features | What they are |
|---|---|
| What recall said | the rank and the score from each of the six locked channels, how many of them named the article, its best rank, and the sum over them of `1 / (k + rank)`, with k at 60 |
| The article | sales in the last week, the week before and the last month, the days since its first and its last sale, price, discount, growth, and the codes of type, section and colour |
| The customer | age, purchases in the last month and the last year, days since the last one |
| Closeness | the dot products of the two-tower model, of matrix factorisation and of the sequence model, and the co-purchase score |
| Taste | the share of the customer's purchases in this type and in this section, and a count that fades with time |

- **What recall said is read from the longest list**, 1,500. So popularity speaks here too.
- A channel's score exists only for the articles that it named. The dot products are computed for
  every candidate whose customer and article both have a vector.
- 30 features formed the first version. The last two rows of the table are eight more. Of these the
  rule kept one, the co-purchase score. The rest came with settings taken after the results.

### Its training rows

- They come from the four weeks before the predicted one, and from the longest list of each, 1,500.
- Every purchase on that list is a row. For each, 40 articles of the list that the customer did not
  buy are drawn. **Then only the rows inside the served 800 stay**, about half of all. So one draw
  served every length that was compared, and it is still made this way.
- A customer of whose purchases the longest list holds none gives no row.
- The draw goes on to 160 in a fixed order, so a smaller number is the beginning of the same draw.
  It depends only on the candidates, the query's number and one seed.

### The model and the cut

- LightGBM, trained anew every week with a ranking loss over all rows of a customer (lambdarank): 50
  trees of 63 leaves, learning rate 0.1, at least 500 rows in a leaf.
- We took these settings after the results were seen. The rule had chosen others, which kept fewer
  purchases ([final report](final_report_v2.md#where-our-rule-chose-wrongly)).
- It scores the list of length 800 and keeps the first 300. Ties are broken as in recall.
- 800 is the shortest length that no longer one beat by the rule. For new articles, and for
  customers without an earlier purchase, the share kept had to reach 0.8 times the overall share.

| Code that this section describes | Configs | Locks |
|---|---|---|
| [`src/hmrec/preranking/`](../../src/hmrec/preranking/), [`src/hmrec/ranking/vpath.py`](../../src/hmrec/ranking/vpath.py), [`src/hmrec/final_test/week.py`](../../src/hmrec/final_test/week.py), [`src/hmrec/final_test/prerank.py`](../../src/hmrec/final_test/prerank.py) | [`configs/v2/preranking.yaml`](../../configs/v2/preranking.yaml), [`configs/v2/preranking_columns.yaml`](../../configs/v2/preranking_columns.yaml), [`configs/v2/preranking_search.yaml`](../../configs/v2/preranking_search.yaml), [`configs/v2/prerank_panels.yaml`](../../configs/v2/prerank_panels.yaml) | [`configs/v2/prerank.lock.yaml`](../../configs/v2/prerank.lock.yaml) |

## 6. Ranking

**Two rankers read the same 69 features of the 300 kept articles. The served order is the plain mean
of their standardised scores.**

### The table and its groups of features

- It holds exactly the rows that the pre-ranker kept. 73 features are computed, and 69 are used.

| Group in the config | Features | What they are | Used |
|---|---|---|---|
| `f0` | 64 | v1's features on v2's candidates, without the membership and newsletter fields and three that say nothing in v2: ranks and scores of recall (from the longest list, as in section 5), closeness by vectors, likeness of picture and text to the last 50 purchases, sales and prices of the article, the customer's age and habits, and how the two fit | yes |
| `f1` | 5 | what recall channels add that v1 did not have: rank and score from the channel for new articles, growth, the sequence model's dot product, and the co-purchase score for every candidate (v1 had it only for the articles that this channel named) | yes |
| `f2` | 2 | the score and the rank of the pre-ranker | no |
| `f3` | 2 | the scores of two channels without places | no |

- The columns were fixed before the first result. The four unused ones did not pass the rule.

### The training rows

- The kept articles of the four weeks before the predicted one. Every purchase among them is a row,
  with up to 40 others of the same customer drawn for each.
- A customer without a purchase among the 300 gives no row.
- Both rankers learn from the same rows, so a difference between them does not come from the data.

### LightGBM

- Its parameters are v1's, because no other setting that was tried passed the rule: lambdarank over
  the first 30 places, learning rate 0.05, 31 leaves with at least 500 rows. Each tree sees 80% of
  the features and 80% of the rows. Where the code reads them is in section 2.
- It is trained to 1,000 trees and read at 600, chosen after the results. The rule read 400.

### DCNv2, as built

| Part | What it is |
|---|---|
| Numbers | 63 features, standardised with the mean and the spread of the training rows and clipped at ±10. A missing value becomes zero and sets a flag of its own |
| Codes | six categories, each an embedding of width 8. A missing or unknown code is a row of zeros. All together the input has 174 numbers |
| Cross layers | three. Each multiplies the input with a projection of the layer before, through two matrices of rank 32, adds that layer, and normalises the result (layer normalisation) |
| Deep branch | beside them, from the same input: two blocks of 256 and 128 units, each linear, normalised in the same way, SiLU, dropout 0.15 |
| Output | one linear layer over both |
| Loss | 0.7 times a loss over the customer's rows, plus 0.3 times a yes-or-no loss for each row. The first is the logarithm of the sum of exp(score) over the rows, less the mean score of the bought ones |
| Training | three epochs of AdamW, weight decay 0.0001, on one GPU. The rate starts at 0.0005 and falls along a cosine, once an epoch. Before each epoch the customers of all four weeks are shuffled together, and a batch holds whole customers, up to 4,096 rows. The weights after the last epoch are used |

- It has 116,061 parameters. One seed sets first weights, dropout and the order of the customers.
- An embedding of the article's ID and attention over past purchases were tried. Both exist in the
  code and are off ([final report](final_report_v2.md#lightgbm-against-dcnv2)).
- We chose this DCNv2 after the results. The rule had chosen one epoch, at twice the rate.

![Diagram. 63 numbers and six codes become one input of 174 numbers. It goes through three cross layers, and into each of them again, and beside them through a deep branch of 256 and 128 units. One linear layer over both gives one score.](figures/dcnv2_built.png)

**Figure 3.** DCNv2 as it was built, from the features to one score.

### The blend

- The raw scores of the two lie on different scales. So within one customer's 300 articles, each
  ranker's scores lose their mean and are divided by their standard deviation, that of these
  articles and not an estimate for more. If they are all the same, they count as zero.
- The two are added with weight 0.5 each. The first 12 are served, ties broken as before.
- The choice was made on three seeds of DCNv2, and one of them serves.
- The lock names LightGBM alone as the alternative, for a week without DCNv2 (section 9).

| Code that this section describes | Configs | Locks |
|---|---|---|
| [`src/hmrec/ranking/`](../../src/hmrec/ranking/), [`src/hmrec/features/`](../../src/hmrec/features/), [`src/hmrec/ranker/sampling.py`](../../src/hmrec/ranker/sampling.py), [`src/hmrec/ranker/v2_entry.py`](../../src/hmrec/ranker/v2_entry.py), [`src/hmrec/ranker/train.py`](../../src/hmrec/ranker/train.py), [`src/hmrec/ranker/predict.py`](../../src/hmrec/ranker/predict.py), [`src/hmrec/preranking/cold_mlp.py`](../../src/hmrec/preranking/cold_mlp.py), [`src/hmrec/preranking/cold_timing.py`](../../src/hmrec/preranking/cold_timing.py), [`src/hmrec/final_test/lgb.py`](../../src/hmrec/final_test/lgb.py), [`src/hmrec/final_test/dcn.py`](../../src/hmrec/final_test/dcn.py), [`src/hmrec/final_test/predictions.py`](../../src/hmrec/final_test/predictions.py) | [`configs/v2/ranking.yaml`](../../configs/v2/ranking.yaml), [`configs/v2/ranking_columns.yaml`](../../configs/v2/ranking_columns.yaml), [`configs/v2/ranking_search.yaml`](../../configs/v2/ranking_search.yaml), [`configs/v2/ranking_dcnv2.yaml`](../../configs/v2/ranking_dcnv2.yaml), [`configs/v2/ranking_dcnv2_search.yaml`](../../configs/v2/ranking_dcnv2_search.yaml), [`configs/v2/ranking_final.yaml`](../../configs/v2/ranking_final.yaml) | [`configs/v2/rank.lock.yaml`](../../configs/v2/rank.lock.yaml), [`configs/locks/ranker.lock.yaml`](../../configs/locks/ranker.lock.yaml) |

## 7. Evaluation

**A customer who bought something counts, whatever the system gave them. A week's answers are read
through a few doors, and each writes the read down first.**

### MAP@12, as it is computed

- For one customer and one week, go down the list. At each article that was bought, note the share
  of bought ones up to there. Add these and divide by the number of articles bought, at most 12.
- An article bought twice counts once. A customer without a list scores zero and stays in the mean.
- The mean runs over all customers of all weeks together, so a week with more buyers weighs more.
  For one week this is Kaggle's definition.

### Recall

- The share of a customer's bought articles that are in the list, averaged over all customers.
- The first two stages are judged by it, because they only have to keep what the last one can order.

### Two groups that are shown beside the whole

- **New articles**, first sold in the 28 days before the week, not in the week itself. The lists
  stay as they are, and only purchases of these articles count. MAP@12 is then the mean over the
  customers who bought one, and recall the share of all these purchases together.
- **Customers without an earlier purchase**: the same measures over these customers only.

### What was fixed before a result

- For the test weeks, for Kaggle and for the later question about a longer list, a config held the
  ranges we expected and the sentences the results may lead to. A script applied it.

### Where answers are read

| Door | Weeks | For |
|---|---|---|
| `d_week_labels`, `df_week_labels`, `fv_week_labels` | the weeks of a stage, and those that it learns from | training and choosing, and later checks on these weeks |
| `t_train_labels`, `k_train_labels` | test weeks | training rows of later weeks, the Kaggle week among them |
| `t_final_labels` | test weeks | the one evaluation, with the gate's permit |
| `depth_t_labels` | test weeks | the later question about a longer list |
| `s6_close_labels` | the last test week | closing a week inside the weekly run |

- **The last door opens for one week, in one test state.** To close another, its file has to change.
- v1's lists of the test weeks were measured with v2's, through the same door. v1's own pipeline had
  measured them through a door of its own, `pipeline_labels`, and the values are equal.
- Two reads are written down and pass no door: who buys in a week, so that lists can be made for
  them, and the purchases that a weekly update learns from.

| Code that this section describes | Configs |
|---|---|
| [`src/hmrec/eval/`](../../src/hmrec/eval/), [`src/hmrec/recall_search/measure.py`](../../src/hmrec/recall_search/measure.py), [`src/hmrec/preranking/measure.py`](../../src/hmrec/preranking/measure.py), [`src/hmrec/ranking/baselines.py`](../../src/hmrec/ranking/baselines.py), [`src/hmrec/final_test/evaluate.py`](../../src/hmrec/final_test/evaluate.py), [`src/hmrec/kaggle/verdict.py`](../../src/hmrec/kaggle/verdict.py), [`src/hmrec/depth_followup/readings.py`](../../src/hmrec/depth_followup/readings.py) | [`configs/v2/final_eval.yaml`](../../configs/v2/final_eval.yaml), [`configs/v2/kaggle.yaml`](../../configs/v2/kaggle.yaml), [`configs/v2/depth_followup.yaml`](../../configs/v2/depth_followup.yaml) |

## 8. The weekly run

**One run closes the week that just ended and opens the next. The functions of the final test
compute models, features and scores. New code puts them in order and decides what to publish.**

![Gantt chart: first the tasks that close the week before, short in this first run, then the training of the models, then eighteen groups of customers, a few side by side, and last the publishing.](figures/tick.png)

**Figure 4.** One weekly run, task by task.

### The tasks

A run for every customer has 49 tasks of fifteen kinds today. **The two that were made had 48**,
because `o4-ready` came after them, and the second was stopped once and resumed. What else came
later: a faster `c3-samples`, the repeatable update of the sequence model, the check `trace`, the
question to a model's file (section 10) and the limits of section 11. All of it ran with 68,984
customers. The final report lists
[what was shown at which scale](final_report_v2.md#at-which-scale-each-property-was-shown).

| Task | What it does | Waits for | Machine | Limit, minutes |
|---|---|---|---|---|
| `guard` | names the week from the state, finds an open attempt, refuses a changed lock, config or image | | CPU | 15 |
| `c1-ingest` | checks the new week's purchases and writes the run's own copy of all purchases before the anchor | `guard` | CPU | 20 |
| `c3-samples` | collects the closed week's buyers from the groups and draws the training rows | `c1-ingest` | CPU | 29 |
| `c2-evaluate` | measures the lists that the closed week was served | `c3-samples` | CPU | 30 |
| `c4-chain-r6` | updates the two-tower model | `c1-ingest` | GPU | 30 |
| `c4-chain-r12` | updates the sequence model | `c1-ingest` | GPU | 30 |
| `o1-base` | cuts the customers into groups and fits matrix factorisation once | the closing half (its own inputs need only `c1-ingest`) | CPU | 30 |
| `o2-prerank` | trains the pre-ranker | the closing half | CPU | 30 |
| `o3-lgb` | trains the LightGBM ranker | the closing half | CPU | 45 |
| `o4-dcn` | trains DCNv2 | the closing half | GPU | 45 |
| `o4-ready` | says whether DCNv2 is there | `o4-dcn`, also after its failure | CPU | 15 |
| `o5-shard` | for one group: candidates, table, kept articles, features, LightGBM's lists | `o1-base`, `o2-prerank`, `o3-lgb`, `o4-ready` | CPU | 45 |
| `o6-dcn` | for one group: DCNv2's scores and the blend | its group's `o5-shard`, if `o4-ready` says yes | GPU | 30 |
| `o7-decide` | says which order can be served to everyone, or that none can | all groups, also after a failure | CPU | 15 |
| `o8-publish` | checks the release, publishes it, writes the monitoring | `o7-decide` | CPU | 60 |

- The tasks that begin with "c" close the week that ended. Those that begin with "o" open the next
  one. Most need the closed week's training rows or the updated models, and the orchestrator lets
  none of them start before all of the first have ended well.
- Each task is a container on a machine of its own. The orchestrator is Vertex AI Pipelines. It
  decides the order, and the project's own records decide what is finished.
- **The first run of a state** has no week to close and nothing to update. It starts from models,
  training rows and tables that are copied once from the earlier stages.

### The groups of customers

- The customers are cut into eighteen groups of at most 76,222. That is about one week's buyers, the
  size at which the time and the memory of every step had been measured. At most four groups are in
  work at a time: the region allows three of the CPU machines at once, and a further one waits.
- For the code a group is a week of its own, so the final test's functions run on it unchanged.
- When a week closes, its buyers are spread over all groups. `c3-samples` moves their rows and lists
  together, and computes no feature again. `c2-evaluate` measures those lists, so it comes second.

### The clock

- **Today the weeks are a fixed list of two**, because the data end there. A run takes the first
  week of the list that has no release, or only withdrawn ones.
- **A further week needs new code as well as a longer list.** The calendar adds one week after the
  last test week, and the door to the answers opens for one week (section 7).
- No task asks for today's date. The scheduler only starts a run.
- The second task writes a copy of the purchases that ends the day before the anchor. The later
  tasks read this copy, so a later purchase is not there to be read.

### A resume

- Nothing is retried by itself. A new run finds the open attempt and goes on: a task with a record
  is skipped, and inside a group a finished step is skipped. An updated model is asked for its week
  first (section 10). Only the tasks that decide something run every time.
- An attempt goes on only with the code and the images that opened it. With new code the week starts
  again as a new attempt, and closing the old one is a person's decision.
- No two tasks that can run at the same time write the same file.
- Every try writes a record when it starts, except those of the tasks that decide. So the next run
  finds a killed try and writes it down.
- **One more stop needs a person.** `o8-publish` writes the release, then moves the pointer. If it
  ends in between, the week counts as made, no later run repairs it, and the service keeps the old
  lists. A person then moves the pointer. This was read in the code; it never happened.
- If the platform starts a container twice, the second one leaves without doing anything.

### What makes two runs of one week equal

- Both weekly updates use deterministic algorithms and a seed of their week. Run twice, they gave
  the same weights to the last bit.
- LightGBM gives the same model on the same machine type with the same number of threads.
- Two fits of matrix factorisation can differ in the last digits. So a run fits once for all groups.
- DCNv2's training on a GPU does not repeat to the last bit, so a few served lists can change. What
  made the updates repeatable was not tried on it.

| Code that this section describes | Configs |
|---|---|
| [`orchestration/tick.py`](../../orchestration/tick.py), [`orchestration/compile_request.py`](../../orchestration/compile_request.py), [`infra/operate.sh`](../../infra/operate.sh), [`src/hmrec/tick_v2/`](../../src/hmrec/tick_v2/), [`src/hmrec/final_test/`](../../src/hmrec/final_test/), [`src/hmrec/frozen_candidates/chains.py`](../../src/hmrec/frozen_candidates/chains.py), [`src/hmrec/job_once.py`](../../src/hmrec/job_once.py), [`scripts/v2_tick.py`](../../scripts/v2_tick.py) | [`configs/v2/tick.yaml`](../../configs/v2/tick.yaml), [`configs/v2/runtime.yaml`](../../configs/v2/runtime.yaml) |

## 9. Releases and the service

**A week's models, lists and serving files are one release. It is published or undone as a whole.**

### What a release names

- One file, the manifest, is written once. It names, each with a hash:
  - the three trained models, and for every group the served lists and LightGBM's alone: 618 files;
  - the two updated models, each with the model it came from;
  - the one fit of matrix factorisation, the training rows and the serving files.
- It also names the commit, the images, the locks and the frozen configs. The candidates and the
  feature tables are not in it. They can be made again from what is, and from earlier purchases.
- A release is **published**, **degraded** (without DCNv2: two trained models and LightGBM's lists)
  or a **rehearsal** (from a test state, never served). A withdrawal is a second file beside it.

### The checks before it is published

There are fourteen, and every one has to hold.

| Check | What has to hold |
|---|---|
| `one_tick` | every task belongs to this attempt, one commit and the same two images |
| `one_configuration` | the locks and the frozen configs are those that the run's config names |
| `chains` | each updated model names the right week in its own file, and it came from the model of the release before |
| `trace` | every table names the models of this release as the source of its vectors, and the closed week's training rows name those of the release before |
| `r5` | every group used the one fit of matrix factorisation |
| `partition` | the groups hold every customer once |
| `models` | the pre-ranker and both rankers learned from the right weeks, and every group was scored by them |
| `shards` | there is one list for every customer, and no other |
| `rows` | every list holds 12 different articles that exist |
| `ranker` | the served order is the lock's, or its alternative |
| `files` | every file that the manifest names, read once more, has the hash that the manifest gives |
| `next_week` | the state holds no later release, and none of this attempt |
| `week_after` | the release before is one week older |
| `serving` | the serving files were built from these lists, and they load with the service's own loader |

If one fails, nothing is published, the service keeps what it has, and the attempt is closed.

### The pointer

- The service follows one small file, the pointer. It names a release and the hash of its manifest.
- Three things may move it: publishing, a rollback and a withdrawal. Each move is written down.
- A **rollback** goes to an earlier release, or forward again. It refuses a release that is missing,
  withdrawn or a rehearsal, one with a changed file among the 618, and one that the service could
  not load. It changes what is served and nothing else.
- A **withdrawal** marks a release as never to be served again. If it is the one in force, the
  pointer goes back first. Without an earlier release that can be served, the withdrawal is refused.
- **The next updates start from the latest release that was not withdrawn.** So after the latest
  release was withdrawn, a new run makes its week again. An open attempt of the week after it has to
  be ended first.
- **Only the latest week can be made again so.** For an older one the check `next_week` refuses the
  new release at the end of the run, and the next run begins with the same week again.

### A week without DCNv2

- If DCNv2 fails, every customer gets LightGBM's list, so the week still has one order to measure.
- The files decide, not the orchestrator: a task looks which lists are complete for every group. If
  LightGBM's are not complete either, nothing is published.
- The release is marked as degraded, an alert is sent, and the run still counts as failed.

### The service

- It looks a customer up in the release's serving files. A customer it does not know gets the most
  popular articles among customers without an age.
- Every 60 seconds each running copy reads the pointer. It loads a new release completely beside the
  old one before it exchanges the two. If it does not load, the old one stays and an alert is sent.
- It refuses a withdrawn release, a rehearsal, and files that differ from the manifest. As long as
  it has no release, it answers that it is not available.
- It has two addresses, one for a customer's list and one for its health. It answers only calls with
  credentials, can only read the state, and stops when nobody calls.
- Its log holds no customer's number. The platform's own log does, as a part of the address.

| Code that this section describes | Configs | Locks |
|---|---|---|
| [`src/hmrec/tick_v2/release.py`](../../src/hmrec/tick_v2/release.py), [`src/hmrec/tick_v2/release_trace.py`](../../src/hmrec/tick_v2/release_trace.py), [`src/hmrec/tick_v2/publish.py`](../../src/hmrec/tick_v2/publish.py), [`src/hmrec/tick_v2/publish_full.py`](../../src/hmrec/tick_v2/publish_full.py), [`src/hmrec/tick_v2/pointer.py`](../../src/hmrec/tick_v2/pointer.py), [`src/hmrec/tick_v2/steps_plain.py`](../../src/hmrec/tick_v2/steps_plain.py), [`src/hmrec/tick_v2/serving_form.py`](../../src/hmrec/tick_v2/serving_form.py), [`src/hmrec/serving_release.py`](../../src/hmrec/serving_release.py), [`src/hmrec/serving_set.py`](../../src/hmrec/serving_set.py), [`src/hmrec/serving_v2/`](../../src/hmrec/serving_v2/), [`Dockerfile.serving-v2`](../../Dockerfile.serving-v2), [`infra/operate.sh`](../../infra/operate.sh), [`scripts/v2_release.py`](../../scripts/v2_release.py) | [`configs/v2/tick.yaml`](../../configs/v2/tick.yaml) | [`configs/v2/rank.lock.yaml`](../../configs/v2/rank.lock.yaml) |

## 10. Versions

**One week has six models. Its release binds them by their hashes, and the two that carry on from
week to week are also asked what they are.**

- **The question**: each week some models are trained again, some are updated, and all feed one
  list. How do we know that a list came from models that belong together?

| Model | It learned from | How a release names it | What catches a wrong one |
|---|---|---|---|
| Two-tower | a base from 182 days, then one update a week, on the closed week's purchases and as many older ones | the file's hash, the hash of the model it came from, and the release of that model | the file itself names the week it was trained on, and every task that opens it asks |
| Sequence model | the same | the same | the same |
| Matrix factorisation | the 180 days before the anchor | the hash of the one fit | every group names the fit it read |
| Pre-ranker | the candidates of the four weeks before | the file's hash, and the weeks with their training rows | every group names the model that cut its list |
| LightGBM ranker | the kept articles of those weeks | the same | every group names the model that scored it |
| DCNv2 | the same rows | the same | the same |

- Every week three of them are trained from nothing, and matrix factorisation is fitted again. The
  other two are updated, so a wrong update would live on in every later week.
- **A release moves as one**: a rollback moves the pointer, and no model leaves its release.
- **A feature leads back to its model.** The record of each table that a run makes names the vectors
  it was computed from and the models behind them; for the co-purchase score, the lists of partners.
- **A record can be wrong together with its file.** In a drill, an old sequence model stood under
  the new one's name, and every record agreed. All checks passed, and the rehearsal release was
  published. Only the monitoring flagged it. It misses a model that is one to three updates old.
- **Since then the file is asked for its week**, and an update that changed no weight stops the run.
- **What the two do not see**: an update on the wrong rows that saves the right week, and a file
  whose own words were changed. Neither says that an update was a good one.
- **The earlier, the cheaper.** With every customer, a wrong update costs about 0.25 USD if the
  updating task finds it, 0.54 if the first group does, and 4.22 if the checks of the release do.
  These are computed from the times of earlier runs.

![Timeline. The two-tower model and the sequence model have a base from 182 days and sixteen weekly updates after it. Matrix factorisation covers 180 days. The pre-ranker, LightGBM and DCNv2 learned from the last 28 days. The release beside them names all six.](figures/week_models.png)

**Figure 5.** The six models of one week, what each learned from, and their release.

| Code that this section describes |
|---|
| [`src/hmrec/frozen_candidates/chains.py`](../../src/hmrec/frozen_candidates/chains.py), [`src/hmrec/checkpoint_metadata.py`](../../src/hmrec/checkpoint_metadata.py), [`src/hmrec/tick_v2/chain_weeks.py`](../../src/hmrec/tick_v2/chain_weeks.py), [`src/hmrec/tick_v2/release.py`](../../src/hmrec/tick_v2/release.py), [`src/hmrec/tick_v2/release_trace.py`](../../src/hmrec/tick_v2/release_trace.py), [`src/hmrec/tick_v2/publish.py`](../../src/hmrec/tick_v2/publish.py), [`src/hmrec/tick_v2/publish_full.py`](../../src/hmrec/tick_v2/publish_full.py), [`src/hmrec/ranking/trace.py`](../../src/hmrec/ranking/trace.py) |

## 11. Monitoring and alerts

**A run measures the week it makes and the week that closed. A value outside its limit is written
down, and some of them send an email. Only a failed check or a failed task stops a run.**

The checks of section 9 ask whether a release is complete and belongs together. The signals here ask
whether it behaves like the weeks before it.

### The scores that feed the rankers, in layers

- The run watches four columns: the dot products of the two-tower model, the sequence model and
  matrix factorisation, and the co-purchase score. The channels behind two of them have no places,
  so no channel's recall would show that they broke.

| Layer | What is measured | When | The limit |
|---|---|---|---|
| The update | the loss of the two updated models; broken vectors, of all articles and of the first group's customers; and for the 1,000 articles that sold most in a month, how far the vector turned and how many of its 20 nearest neighbours stayed | the same week | four standard deviations from the mean of past weeks, on the side that is worse |
| The distribution | how the column's values are spread, against the week before (PSI) | the same week | the same, and at least 0.1 |
| The strength | recall of the first 300 of the 800 candidates, in the order of this score alone | a week later | 10% below the mean of the last four weeks that have a value |
| The gain | the column's share in what the trees gained | the same week | none, it is only recorded |

- For matrix factorisation the length of the vectors is watched as well, and both sides count.
- The limits of the first two layers were computed once, from fourteen and ten past weeks. A signal
  needs at least eight to have one. They were committed before the first run that they judged.
- **They fit customers who were not chosen by a purchase.** Those of the smaller runs had all bought
  in one week. In the week after it their co-purchase score is flagged, though nothing is broken.

### The other signals

- **The same week**: missing values in a feature (more than 5 points away), the mean of a feature or
  of a ranker's scores (50%), and the output (25%): candidates per customer, in all and by channel;
  how many different, popular and new articles are served; how many customers have no earlier
  purchase; and how far the two rankers agree.
- **A week later**: the recall of each channel, of the 800 candidates and of the kept articles, each
  more than 10% below. **MAP@12 is recorded, and no limit watches it fall.**
- Each is compared with the mean of the four weeks before it, of runs of its own kind. A signal
  without them is recorded and judged by nobody. **No run has had them yet.** A drill judged one
  signal, the recall of one channel, on made-up weeks.
- Two comparisons need no earlier week. The served order has to beat a plain combination of the
  channels' ranks, and the blend has to beat LightGBM alone.

### What an alert stops, and what it does not

| What happens | What the run does | The line it writes |
|---|---|---|
| The new week has less than 50% or more than 200% of the mean purchases of the weeks before, or none on its first or last day | stops before anything is computed | `input_check_failed` |
| A task fails, or reaches its time limit | the tasks that wait for it do not start; a later run goes on from there | `step_failed` |
| A check of the release fails | publishes nothing | `publish_refused` |
| DCNv2 fails | serves LightGBM alone | `release_degraded` |
| The update or the distribution of a watched score leaves its limit | goes on | `score_source_flag` |
| A flag about the closed week comes back three weeks in a row, the strength of a score among them | goes on | `quality_alert` |
| When it publishes, a run has cost more than the worst case of its plan | goes on | `tick_cost` |
| The service cannot load a release | the service keeps the old one | `prediction_set_load_failed` |

- The failed task behind the first, third and fourth row writes `step_failed` as well.
- **All other flags stay rows of a table.** That holds for missing values, means and outputs, and
  for one task that takes longer than its worst case.
- **How a line becomes an email.** There are ten policies: one for each kind of line above, one for
  a pipeline run that failed, and one that watches v1's job. A policy sends at most one email every
  few minutes, and further lines join an incident that is still open.
- **A cancelled run tells nobody.** Only a task that was at work and is asked to stop writes a line.
- No alert changes a setting.

| Code that this section describes | Configs |
|---|---|
| [`src/hmrec/tick_v2/inputs.py`](../../src/hmrec/tick_v2/inputs.py), [`src/hmrec/tick_v2/monitoring.py`](../../src/hmrec/tick_v2/monitoring.py), [`src/hmrec/tick_v2/rules.py`](../../src/hmrec/tick_v2/rules.py), [`src/hmrec/tick_v2/signals.py`](../../src/hmrec/tick_v2/signals.py), [`src/hmrec/tick_v2/job_signals.py`](../../src/hmrec/tick_v2/job_signals.py), [`src/hmrec/tick_v2/score_sources.py`](../../src/hmrec/tick_v2/score_sources.py), [`src/hmrec/tick_v2/score_signals.py`](../../src/hmrec/tick_v2/score_signals.py), [`src/hmrec/tick_v2/score_limits.py`](../../src/hmrec/tick_v2/score_limits.py), [`src/hmrec/tick_v2/stop_signal.py`](../../src/hmrec/tick_v2/stop_signal.py), [`src/hmrec/tick_v2/alerts.py`](../../src/hmrec/tick_v2/alerts.py), [`src/hmrec/kept_weeks/`](../../src/hmrec/kept_weeks/), [`src/hmrec/serving_v2/store.py`](../../src/hmrec/serving_v2/store.py), [`src/hmrec/structured_logs.py`](../../src/hmrec/structured_logs.py), [`infra/setup.sh`](../../infra/setup.sh) | [`configs/v2/tick.yaml`](../../configs/v2/tick.yaml), [`configs/v2/tick_monitoring.yaml`](../../configs/v2/tick_monitoring.yaml), [`configs/v2/score_sources.yaml`](../../configs/v2/score_sources.yaml), [`configs/v2/score_source_limits.yaml`](../../configs/v2/score_source_limits.yaml) |

## 12. Compute and cost

**Everything runs on a CPU machine, except training the neural networks and scoring with DCNv2.**

| Step | Machine | Why |
|---|---|---|
| Counts, tables, LightGBM | CPU | no GPU version was tried |
| Scoring vectors against all articles | CPU | the lists were the same, and the GPU took longer |
| Matrix factorisation | CPU | its GPU version does not run on this GPU |
| Training and updating the two-tower model | GPU | for the update, almost the same recall, in less time and for less money |
| Training the sequence model and DCNv2 | GPU | an epoch takes less time and costs less |
| Scoring with DCNv2 | GPU | decided together with its training |

- **The rule**: a step moves to the GPU if its recall stays within 1% and it costs no more. It may
  also cost up to 1.5 times as much if it takes at most 50% of the time.
- **How far it was applied**: in full to scoring and to one update of v1's two-tower model. v2's was
  trained on the GPU without a comparison. Of the sequence model and DCNv2 one epoch was timed on
  both machines, and the results were not compared.

| Machine | Virtual cores | A container may use | Memory | Limit for one process | List price an hour |
|---|---|---|---|---|---|
| CPU (`c4-highcpu-16`) | 16 | 13 | 32 GB | 25 GB | 0.7825 USD |
| GPU (`n1-standard-8` with one NVIDIA T4) | 8 | 5 | 30 GB | 24 GB | 0.4370 USD, and 0.4025 for the T4 |

- Many jobs compare their highest use of memory with the limit, and stop above it for a person.
  Pre-ranking, the rankers' tables, the two-tower model's training and most weekly tasks do not.
- All runs of one kind of model use the same machine type and number of threads, because the last
  digits of a result can depend on both. LightGBM and the neural networks ran on different machines.

### How a cost is computed

- A job's run time, from start to end, times its machine's list price. A pipeline run adds 0.03 USD.
- Google's price list for training does not name the CPU machine. Its price is the one for
  predictions, and the bills agreed with it. The GPU stands on no bill, so its price is unchecked.
- From the search of the sequence model on, the plan of every milestone was committed before its
  first job, and the computed cost was set beside it after the last.
- This count leaves out storage, reads and writes, disks and the image registry
  ([final report](final_report_v2.md#the-bills)).

| Code that this section describes | Configs |
|---|---|
| [`src/hmrec/v2_runtime.py`](../../src/hmrec/v2_runtime.py), [`src/hmrec/gpu_compute/`](../../src/hmrec/gpu_compute/), [`src/hmrec/threads.py`](../../src/hmrec/threads.py), [`src/hmrec/memory.py`](../../src/hmrec/memory.py), [`src/hmrec/cloud_costs.py`](../../src/hmrec/cloud_costs.py), [`scripts/v2_record_job.py`](../../scripts/v2_record_job.py), [`Dockerfile`](../../Dockerfile) | [`configs/v2/runtime.yaml`](../../configs/v2/runtime.yaml), [`configs/v2/cloud.yaml`](../../configs/v2/cloud.yaml), [`configs/v2/gpu_compute.yaml`](../../configs/v2/gpu_compute.yaml) |

## 13. The code

**One code tree serves v1 and v2. A stage imports the code of the stages before it and never that of
a later one.** [The code map](../code_map.md) says what every file does, and with which to begin.

- **The layers**, from the top: scripts that read arguments, call a function and write its result;
  the packages of the stages and tasks; shared functions for dates, metrics, vectors, locks and
  records; and configs. A lower layer imports nothing from a higher one. Only the independent checks
  compute something themselves, so that they do not repeat a mistake of the code they check.
- **The order of the stages**: recall, then the union and its lock, pre-ranking, ranking, the final
  test. The Kaggle run and the weekly run stand on the final test.
- **One loop is left, inside recall**: the packages `union_search` (the places) and
  `frozen_candidates` (the lock and the frozen lists) import each other.
- **Two sides**: a module loads PyTorch or LightGBM or neither, never both. Each brings its own
  threading library, and a process with both can hang or crash.
- **The service** imports only the standard library, numpy, FastAPI and three project modules.
- **The orchestration** is a project of its own: its packages would change the system's versions.
- Tests hold these rules. A new module has to be entered in their lists.

| Code that this section describes |
|---|
| [`src/hmrec/`](../../src/hmrec/), [`scripts/`](../../scripts/), [`scripts/checks/`](../../scripts/checks/), [`orchestration/`](../../orchestration/), [`infra/`](../../infra/), [`tests/suite_sides.py`](../../tests/suite_sides.py), [`tests/unit/test_tick_v2_code_rules.py`](../../tests/unit/test_tick_v2_code_rules.py), [`tests/unit/test_ranking_code_rules.py`](../../tests/unit/test_ranking_code_rules.py), [`tests/unit/test_final_test_code_rules.py`](../../tests/unit/test_final_test_code_rules.py), [`tests/unit/test_serving_v2_code_rules.py`](../../tests/unit/test_serving_v2_code_rules.py) |

## 14. Designed and not built, and what we would change

**Some of what is missing needs a shop with live traffic. The rest is code that nobody wrote.**

### Designed and not built

- Going on after the two weeks of the list, on a schedule. The scheduler only started single runs.
- Catching up when more than one week was missed.
- A check that a weekly update was trained on the right rows.
- A first task that refuses to continue an attempt whose finished tasks read a release that was
  withdrawn since. Today a person has to end the attempt first.
- Alerts on the errors and the response times of the service.
- Not even designed: an alert when a run is cancelled, and a test of the service under load.
- An experiment on customers, and measures of what they do with a list.
- Limits for the watched scores from weeks with every customer. Today's come from buyers alone.
- A rule for when to choose the settings again.
- A regular test of what each watched score is worth to the rankers.

### What we would change

- **Serve LightGBM alone first.** Two rankers cost 2.26 times as much as one, to train and to score
  one week's buyers, and the second adds little. For every customer DCNv2 was 22.9% of a run's cost.
- **Read every setting of the LightGBM ranker from the lock.** Its learning rate, leaves and
  negatives come from the record of its search (section 2). A new lock would not change them, and
  nothing would say so.
- **Let the choice of places take a step back.** Ours only adds, and another division may find more.
- **Try small gains together.** Several options of the pre-ranker each stayed below the rule's 1%
  and were dropped. Together they gave +3.41% on the same weeks, in a run added after the results.
- **Choose the settings of v1's other channels again.** They were chosen at other numbers of places.
- **Train the base models again now and then.** We followed their updates for a few months only.
- **Let "no update" win.** Never updated, the sequence model added more to the other channels, and
  our rule could not choose that. What the update does to the feature it became was not measured.
- **Do not let a tie always go to the cheaper option.** Three times it saved almost nothing and
  chose the one with the lower score
  ([final report](final_report_v2.md#the-noise-and-where-our-rules-chose-wrongly)).
- **Standardise the scores that the pre-ranker reads, within each customer's list.** Their scale
  drifts from week to week. In the ranker it gave +0.38% and was not adopted; here nobody tried it.

| Code that this section describes | Configs | Locks |
|---|---|---|
| [`src/hmrec/tick_v2/guard.py`](../../src/hmrec/tick_v2/guard.py), [`src/hmrec/union_search/allocate.py`](../../src/hmrec/union_search/allocate.py), [`src/hmrec/tick_v2/score_sources.py`](../../src/hmrec/tick_v2/score_sources.py) | [`configs/selection_rule.yaml`](../../configs/selection_rule.yaml), [`configs/v2/tick.yaml`](../../configs/v2/tick.yaml), [`configs/v2/score_source_limits.yaml`](../../configs/v2/score_source_limits.yaml) | [`configs/v2/recall.lock.yaml`](../../configs/v2/recall.lock.yaml), [`configs/v2/prerank.lock.yaml`](../../configs/v2/prerank.lock.yaml), [`configs/v2/rank.lock.yaml`](../../configs/v2/rank.lock.yaml) |
