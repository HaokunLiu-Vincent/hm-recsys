<!-- Written by scripts/v2_final_report.py from docs/v2/proposal_v2.source.md and
configs/v2/final_report.yaml. Do not edit it here: change the source text, then `make report`. -->

# v2 of a fashion recommender: the design, as it was built

This document is for a reader who wants to change or rebuild a part of v2, or to know exactly how
one part works. It assumes the [summary of the final report](final_report_v2.md#1-summary), and no
more.

- **What it describes**: the system as it was built and locked, in the present tense.
- **What it is not**: results. They are in the [final report](final_report_v2.md). Where a choice
  needs its reason, one number and a link stand here.
- **Where more detail lies**: [`milestone_designs_v2.md`](milestone_designs_v2.md) is the design
  milestone by milestone, with what was tried. [`mlops_v2.md`](mlops_v2.md) is the detailed design of
  the weekly run. This document sums both up.
- **How to check it**: each section ends with the code, the configs and the locks that it describes.
  A script takes every number from those files, or from a committed result table.
- **Its state**: an outline. The claims stand as bullets and tables, and the text follows after a
  review.

Contents: [what v2 is for](#1-what-v2-is-for) · [the protocol](#2-the-protocol) ·
[the data and the state](#3-the-data-and-the-state) · [recall](#4-recall) ·
[pre-ranking](#5-pre-ranking) · [ranking](#6-ranking) · [evaluation](#7-evaluation) ·
[the weekly run](#8-the-weekly-run) · [releases and the service](#9-releases-and-the-service) ·
[versions](#10-versions) · [monitoring and alerts](#11-monitoring-and-alerts) ·
[compute and cost](#12-compute-and-cost) · [the code](#13-the-code) ·
[not built, and what we would change](#14-designed-and-not-built-and-what-we-would-change)

## 1. What v2 is for

**v2 makes one list of 12 articles for every customer, once a week. Each weekly run can be
checked, repeated and undone.**

![Flow diagram. Recall: five channels give 772 candidates per customer, which hold 48.53% of the purchases of the week. A LightGBM pre-ranker keeps 300, which hold 38.11%. A LightGBM ranker and a DCNv2 score them, and the mean of their standardised scores gives 12 articles.](figures/system.png)

**Figure 1.** The served system, from the recall channels to the 12 articles.

### The goals

- A better weekly list than v1's, measured by MAP@12 on weeks that had no part in choosing it.
- A cascade in place of one ranker behind a short list. Recall is wide and cheap. Each later stage
  sees fewer articles and spends more on each.
- The data choose the final ranker: LightGBM, DCNv2, or a blend of the two. None was the favourite.
- One weekly run for every customer. It trains, scores, publishes, and measures the week that just
  closed.
- One week's models and lists are published, rolled back or withdrawn as a whole.

### What it does not try to do

- It runs no model when a customer arrives. The service looks a finished list up.
- It knows only purchases. The data hold no stock, no page views, and nothing of what a customer was
  shown.
- It runs no experiment on customers. Every result is measured on past weeks.
- It does not choose its settings again by itself. The weekly run trains models. A new setting needs
  a new lock.

### The constraints

- **The data end on 22 Sep 2020.** The weekly run is shown on past weeks that it plays again.
- **v1 stays as it is.** Its code, locks and records are not changed. v2 imports v1's functions where
  they compute the same thing.
- **The heavy work runs on rented machines, by the minute.** Every job has a machine type, a time
  limit, and a cost estimate that is committed before it starts.
- **The repository is public, and the data are not in it.** No file holds a customer's purchases, a
  bucket's name or a key.
- **A locked choice is not made again.** Each stage builds on the locked output of the one before.

**The files that this section describes**

- Locks: [`configs/v2/recall.lock.yaml`](../../configs/v2/recall.lock.yaml), [`configs/v2/prerank.lock.yaml`](../../configs/v2/prerank.lock.yaml), [`configs/v2/rank.lock.yaml`](../../configs/v2/rank.lock.yaml)

## 2. The protocol

**Each stage is chosen on weeks of its own, by a rule that was fixed before any result. The code
refuses a read of answers that a stage is not allowed.**

![Strip of weeks from 3 Jun 2020 to 29 Sep 2020: recall weeks, pre-ranking weeks, validation weeks, test weeks and the Kaggle week.](figures/weeks.png)

**Figure 2.** The weeks at the end of the data, and what each was used for.

### The weeks

- A week starts on a Wednesday. Its first day is the cut: what lies before it is history, and the
  purchases of the week itself are the answers.
- One customer who buys in a week is one question to the system. The code calls it a query.
- To predict a week, the pre-ranker and both rankers learn from the four weeks before it.

| Weeks | In the code | Days | What is chosen on them | By which measure |
|---|---|---|---|---|
| Recall weeks | D1–D4 | 3 Jun 2020 to 30 Jun 2020 | the channels, their settings, their places | the share of a customer's purchases that the channels find together |
| Pre-ranking weeks | F1–F4 | 1 Jul 2020 to 28 Jul 2020 | the pre-ranker, its features, the length of its list | the share of those purchases among the 300 it keeps |
| Validation weeks | V1–V4 | 29 Jul 2020 to 25 Aug 2020 | the two rankers and the blend | MAP@12 |
| Test weeks | T1–T4 | 26 Aug 2020 to 22 Sep 2020 | nothing | MAP@12, read once |
| Kaggle week | K | 23 Sep 2020 to 29 Sep 2020 | nothing | Kaggle's private score |

- The windows overlap, and we accept it. The pre-ranker that predicts the first pre-ranking week
  learns from the recall weeks. The ranker that predicts the first validation week learns from the
  pre-ranking weeks.

### What keeps the answers out

| Rule | What enforces it |
|---|---|
| Only purchases before the week's first day are used | One module filters by date. It checks the dates of what it returns, and raises an error on a later one |
| No channel and no feature sees a later purchase | A test adds purchases on the first day and after it. The result has to stay the same |
| The answers of a week are read in few places | One function returns them. Each stage has a door in front of it, which refuses every other week and writes a read down before it happens. A test finds any other reader |
| Options are fixed before their results | The options of a search stand in a config that is committed before its first job. A job runs only a part that the search's plan allows at that moment |
| A purchase that recall missed stays missed | It is added to no training set, and its customer stays in the mean |
| A result belongs to one commit | A job refuses code that differs from its commit |

### The rule that selects

- A new option replaces the current one only if it is at least 1% better over all
  queries of the four weeks together, and better in at least three of them.
- Several options may pass. Those within 1% of the best count as equal, and the first
  of them in the order of the config is taken. That order puts the simpler or cheaper option first.
- Where training is random, its noise is measured first. The search of the LightGBM ranker used the
  larger of 1% and the spread of its seeds. Each option of DCNv2 is judged by the mean
  of three seeds.
- The weekly updates of the two neural recall models are judged on three weeks, because no update
  comes before the first one. Two of the three have to be better.

### The locks

- A lock is one file for one stage. It holds what was chosen, the settings in force or the file that
  holds them, the hash of each file it rests on, and what was measured when it was written.
- A script writes it once, from committed tables and configs. No lock is edited or replaced.
- A job then computes the locked configuration again on the same weeks and compares it with the
  tables.
- Later code reads a setting from the lock and from nowhere else. Every hash is checked first.
- Three of v1's locks still count. They hold the settings of v1's channels, most settings of its
  two-tower model, and the parameters of its LightGBM ranker.

### The one evaluation

- The predictions of the test weeks were computed and frozen first. What we expected of them was
  written into a config.
- A gate then opens the answers only if all of these hold:
  - the job says that it is the evaluation;
  - the whole path was rehearsed on the last validation week, and neither code nor configs changed
    since;
  - every frozen file has its recorded hash;
  - no result exists yet;
  - the read is written down first.

**The files that this section describes**

- Code: [`src/hmrec/data/asof.py`](../../src/hmrec/data/asof.py), [`src/hmrec/data/queries.py`](../../src/hmrec/data/queries.py), [`src/hmrec/data/folds.py`](../../src/hmrec/data/folds.py), [`src/hmrec/ranking/search_rule.py`](../../src/hmrec/ranking/search_rule.py), [`src/hmrec/ranking/final_lock.py`](../../src/hmrec/ranking/final_lock.py), [`src/hmrec/final_test/gate.py`](../../src/hmrec/final_test/gate.py)
- Configs: [`configs/fold_manifest.yaml`](../../configs/fold_manifest.yaml), [`configs/selection_rule.yaml`](../../configs/selection_rule.yaml), [`configs/v2/final_eval.yaml`](../../configs/v2/final_eval.yaml)
- Locks: [`configs/v2/recall.lock.yaml`](../../configs/v2/recall.lock.yaml), [`configs/v2/prerank.lock.yaml`](../../configs/v2/prerank.lock.yaml), [`configs/v2/rank.lock.yaml`](../../configs/v2/rank.lock.yaml), [`configs/locks/channels.lock.yaml`](../../configs/locks/channels.lock.yaml), [`configs/locks/ranker.lock.yaml`](../../configs/locks/ranker.lock.yaml)

## 3. The data and the state

**Every output is a folder with a record that lists the hash of each of its files. A later step reads
a folder only through its record.**

### The inputs

| Input | What it holds |
|---|---|
| Purchases | 31,788,324 lines from 20 Sep 2018 to 22 Sep 2020: a customer, an article, a day, a price and the kind of sale |
| Articles | 105,542 articles: product code, type, group, section, colour, department |
| Customers | 1,371,980 customers with their age. The other fields are values from the day of the export, so v2 leaves them out |
| Pictures and texts | one vector of 512 numbers for an article's picture and one of 384 for its description, made outside this project by two pretrained models |

- The tables are prepared once. Long ids become small numbers, and days are counted from the first day
  of the data.
- The prepared tables carry the hash of their settings. A reader with other settings is refused.
- An age counts as one of five ranges. A missing age and an impossible one each have a range
  of their own.
- An article is **active** in a week if it sold at least three times in the
  28 days before. Most channels offer active articles only.

### How a week and a query are named

- The code calls a week's first day its anchor. Everything is computed as of an anchor.
- A query's number is made of its week and of the customer's place in it. No two weeks share one, so
  tables of several weeks can be joined without mixing them.
- The Kaggle week has no answers here, so the calendar file does not hold it. Code that needs it adds
  it to its own view of the calendar.

### The folders of one weekly run

A **state** is one folder of the bucket. States of earlier stages are read, never written. This is the
work state of one weekly run: `{week}` is the week it predicts, `{closed}` the week that just ended,
`{group}` one group of customers.

```
inputs/                           the run's own purchases, all before the anchor     c1-ingest
chains/r6/{closed}                the two-tower model after its update               c4-chain-r6
chains/r12/{closed}               the sequence model after its update                c4-chain-r12
search/{week}/r5_factors          the one matrix factorisation of the week           o1-base
search/{group}/                   one ranked list per channel, and its vectors       o5-shard
prerank/{group}/table             one row per candidate, with its features           o5-shard
prerank_search/m0-models/{week}   the pre-ranker                                     o2-prerank
prerank_search/m0-panels/{group}  the articles it keeps                              o5-shard
ranking/{group}/wide              one row per kept article, with the features        o5-shard
final_test/lgb_model/{week}       the LightGBM ranker                                o3-lgb
final_test/dcn_model/{week}       DCNv2                                              o4-dcn
final_test/top12-{order}/{group}  one list per customer, for each order              o5-shard, o6-dcn
prerank/{closed}/samples          the closed week as training rows                   c3-samples
ranking/{closed}/samples          the same for the two rankers
```

- Once a week is closed, the folders of its groups are no longer needed. Its models, its training rows
  and its lists are kept.

### Records and hashes

- A step writes its files in a place of its own, moves them to where they belong, and writes the
  record last. Without its record an output does not exist for the next step.
- A finished output is never written again. A second run finds the record and goes on.
- A record names other places inside the state only, never the address of the bucket.
- A job copies the inputs to its own disk and compares each file with a committed list of hashes.
- Every step writes down its commit, its container image, its machine type and its number of threads.
- A container computes the hash of its own code when it starts. It refuses to run if a file changed.

**The files that this section describes**

- Code: [`src/hmrec/data/preprocess.py`](../../src/hmrec/data/preprocess.py), [`src/hmrec/data/metadata.py`](../../src/hmrec/data/metadata.py), [`src/hmrec/data/catalog.py`](../../src/hmrec/data/catalog.py), [`src/hmrec/data/histories.py`](../../src/hmrec/data/histories.py), [`src/hmrec/local_inputs.py`](../../src/hmrec/local_inputs.py), [`src/hmrec/data_manifest.py`](../../src/hmrec/data_manifest.py), [`src/hmrec/code_tree.py`](../../src/hmrec/code_tree.py), [`src/hmrec/git_state.py`](../../src/hmrec/git_state.py), [`src/hmrec/r6_search/records.py`](../../src/hmrec/r6_search/records.py), [`src/hmrec/tick_v2/layout.py`](../../src/hmrec/tick_v2/layout.py)
- Configs: [`configs/preprocess.yaml`](../../configs/preprocess.yaml), [`configs/catalog.yaml`](../../configs/catalog.yaml), [`configs/queries.yaml`](../../configs/queries.yaml), [`configs/data_manifest.json`](../../configs/data_manifest.json)

## 4. Recall

**The lock holds six channels, and five of them name candidates at the
length that is served. Most places belong to one neural model.**

### What every channel does

- A channel gets the queries of a week and the history before it. It returns a ranked list of articles
  for each customer, with a rank and a score.
- One function checks each list before it is written: no article twice for one customer, no gap in the
  ranks, a tie broken by the smaller article number.
- The age of a purchase is counted in days, and a purchase of yesterday is one day old.
- One function computes every dot product, for recall and for the features. The two agree by
  construction.

### The locked channels

| Channel | In the code | An article's score for a customer | Which articles | Places at 800 | Places at 1,500 |
|---|---|---|---|---|---|
| Two-tower model | R6 | the dot product of two learned vectors | active ones | 700 | 1,350 |
| Repurchase | R2 | the customer's purchases of it in 365 days, each worth exp(−age / 30) | those the customer bought, active or not | 100 | 100 |
| Same product in another colour | R3 | the customer's purchases of the product in 180 days, each worth exp(−age / 30), times one plus the article's sales in 7 days | active ones that the customer did not buy in that time | 100 | 100 |
| Matrix factorisation (WALS) | R5 | the dot product of two fitted vectors | active ones | 50 | 100 |
| New articles | R7 | the two-tower model's dot product | those first sold in the last 14 days | 50 | 100 |
| Popularity | R1 | the sales in the customer's age range in 7 days, each worth exp(−age / 3) | active ones, filled up from the sales to everyone | none | 100 |

- The length of a list is a budget: the mean number of different articles per customer stays below it.
  An article that several channels name counts once, and a channel often fills fewer places than it
  has. The served length of 800 holds 784 articles on average.
- **Matrix factorisation** is fitted again every week, on 180 days. Each purchase is worth
  exp(−age / 60). The confidence in a pair is one plus 60 times its sum.
  The vectors have 128 numbers, the penalty is 0.1, and the fit takes
  15 rounds. A customer without a purchase in the window gets no list from it.

### The two-tower model

- **What it learns**: one vector for each article and one for each customer. Their dot product is high
  for what the customer buys next.
- **The article's side** puts these next to each other:
  - the picture projected to 128 numbers, and the text to 128;
  - an embedding of the article's own ID (64) and of its product code
    (32). Both start at zero, so a new article is placed by the rest;
  - embeddings of product type, garment group, section and colour (16 each). A
    field with at most 20 values is written out as zeros and ones.

  One hidden layer of 256 units leads to a vector of 128 numbers
  with length one.
- **The customer's side** sends the last 50 purchases through the article's side and
  averages them with a learned weight for each position. The age range is added, and the same kind of
  layers follow. No other field of the customer is read.
- **A training row** is a customer, a day and one article bought on it. Its history is what the
  customer bought before that day.
- **The loss** asks each row of a batch of 512 to pick its own article among those of the
  batch (softmax, temperature 0.05). Articles that sell more are in more batches, so
  the logarithm of an article's share is taken off. Other purchases of the same customer and day do not
  count as wrong.
- **The base model** learned from the 182 days before 3 Jun 2020:
  two epochs of Adam at 0.001. The loss on 1% of the customers
  is watched and decides nothing.
- **The weekly update** trains two more epochs at 0.0003. Its rows are
  those of the week that closed and older ones drawn from the 28 days before it, which
  make up 50% of them. The updated model predicts the next week and is where the next
  update starts.

### The sequence model

- It is a GRU4Rec: a recurrent layer reads the last 50 purchases in their order, and
  its last state is the customer's vector. It knows nothing else of the customer.
- Its article's side has the design of the two-tower model's, with weights of its own. The loss is the
  same, with batches of 1,024 rows and temperature 0.05.
- Its base model took five epochs at 0.001 on the same days. Its weekly
  update takes one epoch at 0.0001, also with
  50% older rows.
- **It names no candidate.** Its first 50 places would add only 0.27
  articles per customer to the longest list. Its dot product is a feature of the pre-ranker and of both
  rankers.

### How the union is put together

- Repurchase and the same-product channel are taken whole. Then 50 places at a time go to
  the channel that adds the most purchases found for each article added, over the recall weeks
  together.
- The lock holds four lengths: 800, 1,000, 1,200 and
  1,500. A shorter list is a longer one with fewer places for each channel, so one computation
  gives them all. The pre-ranking stage chose among them (section 5).

### The channels without places

| Channel | In the code | What the later stages get from it |
|---|---|---|
| Co-purchase | R4 | for a candidate, how often others bought it together with what this customer bought |
| Sequence model | R12 | the dot product of its two vectors |
| Trending | R11 | the growth of an article's sales: the last three days against 28 |
| Popularity by department, next purchases | R8, R10 | two scores that are computed for the rankers' table and not used |
| Picture and text | R9 | nothing |

- **The co-purchase score** starts from pairs. `count(i, j)` is the number of customers who bought both
  articles in 365 days, and a customer with many articles counts less. The strength of a
  pair is `count(i, j) / (count(i)^alpha * count(j)^(1 - alpha))`, with alpha at 0.7.
  Each article keeps its 100 strongest partners. A candidate gets the sum over the
  customer's own articles, each worth exp(−age / 30).
- What each channel finds alone, and why five are served:
  [the final report, section 4](final_report_v2.md#4-recall).

**The files that this section describes**

- Code: [`src/hmrec/recall/`](../../src/hmrec/recall/), [`src/hmrec/recall/twotower/`](../../src/hmrec/recall/twotower/), [`src/hmrec/recall_v2/`](../../src/hmrec/recall_v2/), [`src/hmrec/recall_v2/sequential/`](../../src/hmrec/recall_v2/sequential/), [`src/hmrec/frozen_candidates/`](../../src/hmrec/frozen_candidates/), [`src/hmrec/union_search/allocate.py`](../../src/hmrec/union_search/allocate.py), [`src/hmrec/vectors.py`](../../src/hmrec/vectors.py)
- Configs: [`configs/v2/r6_search.yaml`](../../configs/v2/r6_search.yaml), [`configs/v2/r12_search.yaml`](../../configs/v2/r12_search.yaml), [`configs/v2/recall_search.yaml`](../../configs/v2/recall_search.yaml), [`configs/v2/union_ceiling.yaml`](../../configs/v2/union_ceiling.yaml), [`configs/v2/frozen_candidates.yaml`](../../configs/v2/frozen_candidates.yaml)
- Locks: [`configs/v2/recall.lock.yaml`](../../configs/v2/recall.lock.yaml), [`configs/locks/channels.lock.yaml`](../../configs/locks/channels.lock.yaml), [`configs/locks/twotower.lock.yaml`](../../configs/locks/twotower.lock.yaml)

## 5. Pre-ranking

**A small LightGBM reads 38 cheap features of every candidate and keeps the best
300 for each customer.**

### Its table

- One row is one candidate: a customer, a week and an article.
- Each feature is a lookup or a dot product of vectors that exist already. No model runs on a pair, so
  the table can hold every candidate.

| Features | What they are |
|---|---|
| What recall said | the rank and the score from each locked channel, how many channels named the article, its best rank, and the sum over these channels of `1 / (k + rank)`, with k at 60 |
| The article | sales in the last week, the week before and the last month, the days since its first and its last sale, price, discount, growth, and the codes of type, section and colour |
| The customer | age, purchases in the last month and the last year, days since the last one |
| Closeness | the dot products of the two-tower model, of matrix factorisation and of the sequence model, and the co-purchase score |
| Taste | the share of the customer's purchases in this type and in this section, and a count that fades with time |

- 30 features formed the first version. The last two rows of the table are the
  eight that the search added.
- A channel's score exists only for the articles that it named. The dot products are computed for every
  candidate.

### Its training rows

- They come from the candidates of the four weeks before the predicted one.
- Every candidate that was bought is a row. For each of them, 40 candidates of the
  same customer that were not bought are drawn. 160 are stored in the order of
  the draw, so a smaller number is the beginning of the same draw.
- A customer of whose purchases recall found none gives no row.
- The draw depends on the query's number and one seed. It is the same in every run.

### The model and the cut

- LightGBM with a ranking loss over each customer's list (lambdarank): 50 trees of
  63 leaves, learning rate 0.1, at least 500 rows in a
  leaf. It is trained from nothing every week.
- We took these settings after the results were seen. The rule had chosen others, which kept fewer
  purchases ([final report](final_report_v2.md#where-our-rule-chose-wrongly)).
- The model scores the list of length 800 and keeps the first 300. A tie goes to
  the smaller article number.
- 800 is the shortest length that no longer one beat by the rule.
- Two gates guarded the choice. The share kept of new articles, and the share kept for customers without
  an earlier purchase, each had to reach 0.8 times the overall share.

**The files that this section describes**

- Code: [`src/hmrec/preranking/`](../../src/hmrec/preranking/), [`src/hmrec/ranker/sampling.py`](../../src/hmrec/ranker/sampling.py), [`src/hmrec/final_test/prerank.py`](../../src/hmrec/final_test/prerank.py)
- Configs: [`configs/v2/preranking.yaml`](../../configs/v2/preranking.yaml), [`configs/v2/preranking_columns.yaml`](../../configs/v2/preranking_columns.yaml), [`configs/v2/preranking_search.yaml`](../../configs/v2/preranking_search.yaml), [`configs/v2/prerank_panels.yaml`](../../configs/v2/prerank_panels.yaml)
- Locks: [`configs/v2/prerank.lock.yaml`](../../configs/v2/prerank.lock.yaml)

## 6. Ranking

**Two rankers read the same 69 features of the 300 kept articles. The served
order is the plain mean of their standardised scores.**

### The table and its groups of features

- It holds exactly the rows that the pre-ranker kept. 73 features are computed, and
  69 are used.

| Group in the config | Features | What they are | Used |
|---|---|---|---|
| `f0` | 64 | v1's features on v2's candidates: ranks and scores of recall, closeness by vectors, likeness of picture and text to the last 50 purchases, sales and prices of the article, the customer's habits, and how the two fit | yes |
| `f1` | 5 | what recall channels add that v1 did not have: rank and score from the channel for new articles, growth, the co-purchase score, the sequence model's dot product | yes |
| `f2` | 2 | the score and the rank of the pre-ranker | no |
| `f3` | 2 | the scores of two channels without places | no |

- The columns were fixed before the first result. The four unused ones are options that did
  not pass the rule.

### The training rows

- The kept articles of the four weeks before the predicted one. Every purchase among them is
  a row, with 40 others of the same customer drawn for each.
- Both rankers learn from the same rows.

### LightGBM

- Its parameters are v1's, read from v1's lock: lambdarank over the first 30 places,
  learning rate 0.05, 31 leaves with at least 500 rows. Each
  tree sees 80% of the features and 80% of the rows.
- It is trained to 1,000 trees and read at 600. We chose that number
  after the results; the rule had read 400.

### DCNv2, as built

| Part | What it is |
|---|---|
| Numbers | 63 features, standardised with the mean and the spread of the training rows and clipped at ±10. A missing value becomes zero and sets a flag of its own |
| Codes | six categories, each an embedding of width 8. All together the input has 174 numbers |
| Cross layers | three. Each multiplies the input with a projection of the layer before, through two matrices of rank 32, adds that layer, and normalises |
| Deep branch | beside them, from the same input: two blocks of 256 and 128 units, each linear, normalised, SiLU, dropout 0.15 |
| Output | one linear layer over both |
| Loss | 0.7 times a loss over the customer's list, plus 0.3 times a yes-or-no loss for each row |
| Training | three epochs of AdamW from 0.0005 downwards along a cosine, weight decay 0.0001, batches of whole customers up to 4,096 rows, on one GPU |

- It has 116,061 parameters.
- An embedding of the article's ID and attention over past purchases were tried. Both exist in the code
  and are off ([final report](final_report_v2.md#lightgbm-against-dcnv2)).
- We chose this DCNv2 after the results. The rule had chosen one epoch.

*Planned figure*: DCNv2 as built, from its 63 numbers and six codes to one score.

### The blend

- Within one customer's 300 articles, each ranker's scores lose their mean and are divided by
  their standard deviation. The raw scores of the two lie on different scales.
- The two are added with weight 0.5 each. The first 12 are served, and a tie goes to
  the smaller article number.
- The choice was made on three seeds of DCNv2, and one of them serves.
- The lock names LightGBM alone as the alternative. It is served when DCNv2 is not there (section 9).

**The files that this section describes**

- Code: [`src/hmrec/ranking/`](../../src/hmrec/ranking/), [`src/hmrec/features/`](../../src/hmrec/features/), [`src/hmrec/ranker/v2_entry.py`](../../src/hmrec/ranker/v2_entry.py), [`src/hmrec/final_test/lgb.py`](../../src/hmrec/final_test/lgb.py), [`src/hmrec/final_test/dcn.py`](../../src/hmrec/final_test/dcn.py), [`src/hmrec/final_test/predictions.py`](../../src/hmrec/final_test/predictions.py)
- Configs: [`configs/v2/ranking.yaml`](../../configs/v2/ranking.yaml), [`configs/v2/ranking_columns.yaml`](../../configs/v2/ranking_columns.yaml), [`configs/v2/ranking_search.yaml`](../../configs/v2/ranking_search.yaml), [`configs/v2/ranking_dcnv2.yaml`](../../configs/v2/ranking_dcnv2.yaml), [`configs/v2/ranking_dcnv2_search.yaml`](../../configs/v2/ranking_dcnv2_search.yaml), [`configs/v2/ranking_final.yaml`](../../configs/v2/ranking_final.yaml)
- Locks: [`configs/v2/rank.lock.yaml`](../../configs/v2/rank.lock.yaml), [`configs/locks/ranker.lock.yaml`](../../configs/locks/ranker.lock.yaml)

## 7. Evaluation

**A customer who bought something counts, whatever the system gave them. Whoever reads a week's answers
passes a door that writes the read down.**

### MAP@12, as it is computed

- For one customer and one week, go down the list. At each article that was bought, note the share of
  bought ones up to there. Add these notes and divide by the number of different articles bought, or by
  12 if it is smaller.
- An article bought twice in the week counts once.
- A customer without a list scores zero and stays in the mean.
- The mean runs over all customers of all weeks together, so a week with more buyers weighs more.
- This is Kaggle's definition.

### Recall

- For each customer, the share of the articles bought in the week that are in the list. Then the mean
  over the customers of all weeks.
- The first two stages are judged by it, because they only have to keep what the last one can order.

### Two groups that are always shown

- **New articles**: the same lists, judged only against bought articles that were first sold in the
  last 28 days.
- **Customers without an earlier purchase**: the same measure over these customers only.

### What was fixed before a result

- For the test weeks, for Kaggle and for the later question about a longer list, a config held the
  ranges we expected and the sentences the results may lead to. A script applied it.

### Where answers are read

| Door | Weeks | For |
|---|---|---|
| `d_week_labels` | recall weeks | measuring the channels |
| `df_week_labels` | recall and pre-ranking weeks | training and choosing the pre-ranker |
| `fv_week_labels` | pre-ranking and validation weeks | training and choosing the rankers |
| `t_train_labels` | the test weeks but the last | training rows of later weeks |
| `t_final_labels` | test weeks | the one evaluation, with the gate's permit |
| `k_train_labels` | the last test week | training rows for the Kaggle week |
| `depth_t_labels` | test weeks | the later question about a longer list |
| `s6_close_labels` | the last test week | closing a week inside the weekly run |

**The files that this section describes**

- Code: [`src/hmrec/eval/`](../../src/hmrec/eval/), [`src/hmrec/ranking/baselines.py`](../../src/hmrec/ranking/baselines.py), [`src/hmrec/final_test/evaluate.py`](../../src/hmrec/final_test/evaluate.py)
- Configs: [`configs/v2/final_eval.yaml`](../../configs/v2/final_eval.yaml), [`configs/v2/kaggle.yaml`](../../configs/v2/kaggle.yaml), [`configs/v2/depth_followup.yaml`](../../configs/v2/depth_followup.yaml)

## 8. The weekly run

**One run closes the week that just ended and opens the next, in 49 tasks of fifteen
kinds. Every value of the system comes from the code of the final test. What is new only moves files,
checks them, records them and decides what to publish.**

![Gantt chart: first the tasks that close the week before, short in this first run, then the training of the models, then eighteen groups of customers, a few side by side, and last the publishing.](figures/tick.png)

**Figure 3.** One weekly run, task by task.

### The tasks

| Task | What it does | Waits for | Machine | Limit, minutes |
|---|---|---|---|---|
| `guard` | names the week from the state, finds an open attempt, refuses a changed lock, config or image | | CPU | 15 |
| `c1-ingest` | checks the new week's purchases and writes the run's own copy of all purchases before the anchor | `guard` | CPU | 20 |
| `c3-samples` | collects the closed week's buyers from the groups and draws the training rows | `c1-ingest` | CPU | 29 |
| `c2-evaluate` | measures the lists that the closed week was served | `c3-samples` | CPU | 30 |
| `c4-chain-r6` | updates the two-tower model | `c1-ingest` | GPU | 30 |
| `c4-chain-r12` | updates the sequence model | `c1-ingest` | GPU | 30 |
| `o1-base` | cuts the customers into groups and fits matrix factorisation once | `c1-ingest` | CPU | 30 |
| `o2-prerank` | trains the pre-ranker | `c3-samples` | CPU | 30 |
| `o3-lgb` | trains the LightGBM ranker | `c3-samples` | CPU | 45 |
| `o4-dcn` | trains DCNv2 | `c3-samples` | GPU | 45 |
| `o4-ready` | says whether DCNv2 is there | `o4-dcn`, also after its failure | CPU | 15 |
| `o5-shard` | for one group: candidates, table, kept articles, features, LightGBM's lists | `o1-base`, `o2-prerank`, `o3-lgb`, both updates | CPU | 45 |
| `o6-dcn` | for one group: DCNv2's scores and the blend | `o5-shard`, if `o4-ready` says yes | GPU | 30 |
| `o7-decide` | says which order can be served to everyone | all groups, also after a failure | CPU | 15 |
| `o8-publish` | checks the release, publishes it, writes the monitoring | `o7-decide`, `c2-evaluate` | CPU | 60 |

- The tasks that begin with "c" close the week that ended. Those that begin with "o" open the next one.
- Each task is a container on a machine of its own. The orchestrator is Vertex AI Pipelines. It decides
  the order, and the project's own records decide what is finished.

### The groups of customers

- The customers are cut into eighteen groups of at most 76,222, and four groups
  are in work at a time. The region allows three of the CPU machines at once, so a further one
  waits.
- For the code a group is a week of its own, with all its folders. So the code of the final test runs on
  it unchanged.
- When a week closes, its buyers are spread over all groups. Their rows are moved into one table, and
  nothing is computed again.

### The clock

- The week comes from the state: one week after the last published release. No task asks for today's
  date. The scheduler only starts a run.
- The first task of a run writes a copy of the purchases that ends the day before the anchor. The other
  tasks read this copy, so a later purchase is not there to be read.

### A resume

- Nothing is retried by itself. A new run finds the open attempt and goes on: a task with a record is
  skipped, and inside a group a finished step is skipped.
- An attempt goes on only with the code and the images that opened it. With new code the week starts
  again as a new attempt, and closing the old one is a person's decision.
- No two tasks that can run at the same time write the same file.

### What makes two runs of one week equal

- Both weekly updates use deterministic algorithms and a seed of their week. Run twice, they give the
  same weights to the last bit.
- LightGBM gives the same model on the same machine type with the same number of threads.
- Two fits of matrix factorisation differ in the last digits. So a run fits once, and every group reads
  that fit.
- DCNv2 is trained on a GPU and cannot be repeated to the last bit. In two repeats the blend's list
  differed for three customers of 68,984 and for one
  ([final report](final_report_v2.md#the-same-week-trained-twice)).

**The files that this section describes**

- Code: [`orchestration/tick.py`](../../orchestration/tick.py), [`src/hmrec/tick_v2/`](../../src/hmrec/tick_v2/), [`src/hmrec/job_once.py`](../../src/hmrec/job_once.py), [`scripts/v2_tick.py`](../../scripts/v2_tick.py)
- Configs: [`configs/v2/tick.yaml`](../../configs/v2/tick.yaml), [`configs/v2/runtime.yaml`](../../configs/v2/runtime.yaml)

## 9. Releases and the service

**One week's models, lists and serving files are one release. It is published, rolled back or withdrawn
as a whole.**

### What a release names

- One file, the manifest, is written once. It names every model, table and list of the week with its
  hash (618 files), the commit, the images, the locks, and the parents of the two updated
  models.
- A release is **published**, **degraded** (without DCNv2) or a **rehearsal** (made in a test state, and
  never served). A withdrawal is a second file beside the manifest.

### The checks before it is published

There are fourteen, and every one has to hold.

| Check | What has to hold |
|---|---|
| `one_tick` | every task belongs to this attempt, one commit and the same two images |
| `one_configuration` | the locks and the frozen configs are those that the run's config names |
| `chains` | each updated model names the right week in its own file, and its parent is the model of the release before |
| `trace` | every table names the models of this release as the source of its vectors |
| `r5` | every group used the one fit of matrix factorisation |
| `partition` | the groups hold every customer once |
| `models` | the pre-ranker and both rankers learned from the right weeks, and every group was scored by them |
| `shards` | there is one list for every customer, and no other |
| `rows` | every list holds 12 different articles that exist |
| `ranker` | the served order is the lock's, or its alternative |
| `files` | every file has the hash that its record gives |
| `next_week` | no release of this week or a later one exists |
| `week_after` | the release before is one week older |
| `serving` | the serving files were built from these lists, and they load with the service's own loader |

- If one fails, nothing is published, the service keeps what it has, and the attempt is closed.

### The pointer

- The service follows one small file, the pointer. It names a release and the hash of its manifest.
- Three things may move it: publishing, a rollback and a withdrawal. Each move is written down.
- A **rollback** goes to an earlier release, or forward again. It refuses a release that is missing,
  withdrawn, a rehearsal or changed, and one that the service could not load.
- A **withdrawal** marks a release as never to be served again. If it is the one in force, the pointer
  goes back first. The week is then made again, and its two updates start from the last good release.

### A week without DCNv2

- If DCNv2 fails, every customer gets LightGBM's list. No release mixes the two.
- The files decide, not the orchestrator: a task looks which lists are complete for every group.
- The release is marked as degraded, an alert is sent, and the run still counts as failed.

### The service

- It looks a customer up in the release's serving files. A customer it does not know gets the most
  popular articles among customers without an age.
- Every 60 seconds it reads the pointer. A new release is loaded completely beside the old
  one before the two are exchanged. If it does not load, the old one stays and an alert is sent.
- It has two addresses, one for a customer's list and one for its health. It answers only calls with
  credentials, writes no customer's number into a log, and stops when nobody calls.

**The files that this section describes**

- Code: [`src/hmrec/tick_v2/release.py`](../../src/hmrec/tick_v2/release.py), [`src/hmrec/tick_v2/release_trace.py`](../../src/hmrec/tick_v2/release_trace.py), [`src/hmrec/tick_v2/publish.py`](../../src/hmrec/tick_v2/publish.py), [`src/hmrec/tick_v2/publish_full.py`](../../src/hmrec/tick_v2/publish_full.py), [`src/hmrec/tick_v2/pointer.py`](../../src/hmrec/tick_v2/pointer.py), [`src/hmrec/tick_v2/serving_form.py`](../../src/hmrec/tick_v2/serving_form.py), [`src/hmrec/serving_release.py`](../../src/hmrec/serving_release.py), [`src/hmrec/serving_set.py`](../../src/hmrec/serving_set.py), [`src/hmrec/serving_v2/`](../../src/hmrec/serving_v2/), [`scripts/v2_release.py`](../../scripts/v2_release.py)
- Configs: [`configs/v2/tick.yaml`](../../configs/v2/tick.yaml)
- Locks: [`configs/v2/rank.lock.yaml`](../../configs/v2/rank.lock.yaml)

## 10. Versions

**One week has six models. Its release binds them by their hashes, and the two that carry
on from week to week are also asked what they are.**

- **The question**: each week some models are trained again, some are updated, and all feed one list. How
  do we know that a list came from models that belong together?

| Model | It learned from | How a release names it | What catches a wrong one |
|---|---|---|---|
| Two-tower | every week up to the one that closed, by one update after another | the file's hash, its parent's hash, the release of the parent | the file itself names the week it was trained on, and every task that opens it asks |
| Sequence model | the same | the same | the same |
| Matrix factorisation | the 180 days before the anchor | the hash of the one fit | every group names the fit it read |
| Pre-ranker | the candidates of the four weeks before | the file's hash, and the weeks with their training rows | every group names the model that cut its list |
| LightGBM ranker | the kept articles of those weeks | the same | every group names the model that scored it |
| DCNv2 | the same rows | the same | the same |

- Every week three of them are trained from nothing, and matrix factorisation is fitted
  again. The other two are updated, so a wrong update would live on in every later week.
- **A release moves as one.** A rollback brings back the models, the lists and the serving files
  together, and the next updates start from a release that was not withdrawn.
- **A feature leads back to its model.** The record of each table names the vectors it was computed from
  and the models behind them.
- **A record can be wrong together with its file.** A drill showed it: an old model stood under the new
  one's name, every record agreed, and the release was published. Since then the file is asked for its
  own week, and an update that changed no weight stops the run.
- **What this does not see** is an update on the wrong rows that saves the right week.
- **The earlier, the cheaper.** With all customers, a wrong model costs about 0.25 USD if the
  updating task finds it, and 4.22 USD if the release's checks do.

*Planned figure*: one week's six models, the weeks that each learned from, and the release
that binds them.

**The files that this section describes**

- Code: [`src/hmrec/frozen_candidates/chains.py`](../../src/hmrec/frozen_candidates/chains.py), [`src/hmrec/checkpoint_metadata.py`](../../src/hmrec/checkpoint_metadata.py), [`src/hmrec/tick_v2/chain_weeks.py`](../../src/hmrec/tick_v2/chain_weeks.py), [`src/hmrec/tick_v2/release_trace.py`](../../src/hmrec/tick_v2/release_trace.py), [`src/hmrec/ranking/trace.py`](../../src/hmrec/ranking/trace.py)

## 11. Monitoring and alerts

**A run measures the week it makes and the week that closed. A value outside its limit is written down
and may send an email. Only a failed check stops a run.**

### The scores that feed the rankers, in layers

- The run watches four columns: the dot products of the two-tower model, the sequence model
  and matrix factorisation, and the co-purchase score. The channels behind two of them have no places, so
  no recall figure would show that they broke.

| Layer | What is measured | When | The limit |
|---|---|---|---|
| The update | the loss, broken vectors, the length of the article vectors, how far they turned, and how many of an article's 20 nearest neighbours stayed, for 1,000 articles | the same week | the mean ± four standard deviations of past weeks |
| The distribution | how the column's values are spread, against the week before (PSI) | the same week | the same formula, and at least 0.1 |
| The strength | recall of the list ordered by this score alone | a week later | 10% below the mean of the four weeks before |
| The gain | the column's share in what the trees gained | the same week | none, it is only recorded |

- The limits were computed once, from up to fourteen past weeks and at least
  eight. They were committed before the first run they judged.

### The other signals

- **The same week**: missing values in a feature (more than 5 points away), a feature's mean
  (50%), and the output (25%): candidates per customer, different articles
  served, and how far the two rankers agree. Each is compared with the four weeks before.
- **A week later**: the recall of each channel, of the list and of the kept articles, each more than
  10% below those weeks. The served order has to beat a plain combination of the channels'
  ranks, and the blend has to beat LightGBM alone.
- A signal without four earlier weeks of its kind is recorded and judged by nobody.

### What an alert stops, and what it does not

| What happens | What the run does | The alert |
|---|---|---|
| The new week has less than 50% or more than 200% of the usual purchases, or none on its first or last day | stops before anything is computed | `input_check_failed` |
| A task fails, or reaches its time limit | stops; a later run goes on from there | `step_failed` |
| A check of the release fails | publishes nothing | `publish_refused` |
| DCNv2 fails | serves LightGBM alone | `release_degraded` |
| A watched score leaves its limit | goes on | `score_source_flag` |
| The same quality signal is flagged in three weeks in a row | goes on | `quality_alert` |
| The run costs more than the worst case of its plan | goes on | `tick_cost` |
| The service cannot load a release | the service keeps the old one | `prediction_set_load_failed` |

- Such a line becomes an email through one of ten policies. One policy watches for a failed
  pipeline run.
- No alert changes a setting. A run that a person cancels sends none.

**The files that this section describes**

- Code: [`src/hmrec/tick_v2/monitoring.py`](../../src/hmrec/tick_v2/monitoring.py), [`src/hmrec/tick_v2/rules.py`](../../src/hmrec/tick_v2/rules.py), [`src/hmrec/tick_v2/score_sources.py`](../../src/hmrec/tick_v2/score_sources.py), [`src/hmrec/tick_v2/score_signals.py`](../../src/hmrec/tick_v2/score_signals.py), [`src/hmrec/kept_weeks/`](../../src/hmrec/kept_weeks/), [`src/hmrec/structured_logs.py`](../../src/hmrec/structured_logs.py), [`infra/setup.sh`](../../infra/setup.sh)
- Configs: [`configs/v2/tick_monitoring.yaml`](../../configs/v2/tick_monitoring.yaml), [`configs/v2/score_sources.yaml`](../../configs/v2/score_sources.yaml), [`configs/v2/score_source_limits.yaml`](../../configs/v2/score_source_limits.yaml)

## 12. Compute and cost

**Everything runs on a machine without a GPU, except the training of neural networks and the scores of
DCNv2. Each kind of training was timed on both machines.**

| Step | Machine | Why |
|---|---|---|
| Counts, tables, LightGBM | CPU | no GPU version was tried |
| Scoring vectors against all articles | CPU | the lists were the same, and the GPU took longer |
| Matrix factorisation | CPU | its GPU version does not run on this GPU |
| Updating the two-tower model | GPU | the same recall, in less time and for less money |
| Training the sequence model and DCNv2 | GPU | an epoch takes less time and costs less |
| Scoring with DCNv2 | GPU | it stays on the kind of machine that trained it |

- **The rule**: a step moves to the GPU if its recall stays within 1% and it costs no
  more. It may also cost up to 1.5 times as much if it takes at most 50% of the
  time.
- **The CPU machine** has 16 virtual cores, of which a container may use 13, and
  32 GB of memory. A step stops when it passes 25 GB.
- **The GPU machine** has 8 virtual cores, 30 GB of memory and one NVIDIA T4.
- All runs of one comparison use the same machine type and number of threads, because the last digits of
  a result can depend on both.
- PyTorch and LightGBM never run in one process. Each brings its own threading library, and a process
  with both can hang or crash.

### How a cost is computed

- The run time of a job, from its start to its end, times the list price of its machine: 0.7825
  USD an hour for the CPU machine, 0.4370 for the GPU machine and 0.4025 for its
  GPU. A pipeline run adds 0.03 USD.
- The plan of a milestone is committed before its first job, and the real cost is set beside it after
  the last.
- This count leaves out storage, disks and the image registry
  ([final report](final_report_v2.md#the-bills)).

**The files that this section describes**

- Code: [`src/hmrec/v2_runtime.py`](../../src/hmrec/v2_runtime.py), [`src/hmrec/gpu_compute/`](../../src/hmrec/gpu_compute/), [`src/hmrec/threads.py`](../../src/hmrec/threads.py), [`Dockerfile`](../../Dockerfile)
- Configs: [`configs/v2/runtime.yaml`](../../configs/v2/runtime.yaml), [`configs/v2/cloud.yaml`](../../configs/v2/cloud.yaml), [`configs/v2/gpu_compute.yaml`](../../configs/v2/gpu_compute.yaml)

## 13. The code

**One code tree serves v1 and v2. A stage imports the code of the stages before it and never that of a
later one.** [The code map](../code_map.md) says of every file what it does, and with which files to
begin.

- **The layers**, from the top: scripts that only read arguments and call a function; the packages of the
  stages and tasks; shared functions for dates, metrics, vectors, locks and records; and configs. A lower
  layer imports nothing from a higher one.
- **The order of the stages**: recall, then the union and its lock, pre-ranking, ranking, the final test.
  The Kaggle run and the weekly run stand on the final test.
- **One loop is left, inside recall**: the package that shared out the places of the union
  (`union_search`) and the package of the lock and the frozen lists (`frozen_candidates`) import each
  other.
- **Two sides**: a module loads PyTorch or LightGBM or neither, never both.
- **The service** is a small world of its own. It imports the standard library, numpy, FastAPI and three
  modules of the project.
- **The orchestration** is a project of its own with its own lock file, because its packages would change
  the versions of the system's.
- Tests hold these rules. A new module has to be entered in their lists.

**The files that this section describes**

- Code: [`src/hmrec/`](../../src/hmrec/), [`scripts/`](../../scripts/), [`orchestration/`](../../orchestration/), [`infra/`](../../infra/)

## 14. Designed and not built, and what we would change

**Some of what is missing needs a running shop: live traffic and real experiments. The rest is code
that we designed and did not write.**

### Designed and not built

- Catching up when more than one week was missed.
- A check that a weekly update was trained on the right rows.
- A first task that refuses to continue an attempt whose finished tasks read a release that was withdrawn
  since. Today a person has to end the attempt first.
- A regular schedule. The scheduler was only used to start single runs.
- Alerts on the errors and the response times of the service, and a test under load.
- An experiment on customers, and measures of what they do with a list.
- Limits for the watched scores that come from weeks with every customer. Today's come from weeks with
  buyers only.
- A rule for when to choose the settings again.
- A regular test of what each watched score is worth to the rankers.

### What we would change

- **Serve LightGBM alone first.** The second ranker costs 2.26 times as much and adds little.
- **Let the choice of places take a step back.** Ours only adds, so another division of the places may
  find more. We searched none.
- **Try small gains together.** Several options of the pre-ranker each stayed below the rule's
  1% and were dropped. Together they gave +3.41%.
- **Choose the settings of v1's channels again.** They were chosen for v1's shorter lists.
- **Train the two base models again from time to time.** Our updates start from one base model and were
  followed for only a few months.
- **Let "no update" win.** Never updated, the sequence model added more to the other channels, and our
  rule had no way to choose that.
- **Do not let a tie always go to the cheaper option.** Three times it saved almost nothing and chose the
  worse one ([final report](final_report_v2.md#the-noise-and-where-our-rules-chose-wrongly)).
- **Standardise the scores that the pre-ranker reads.** Their scale drifts from week to week.

**The files that this section describes**

- Code: [`src/hmrec/tick_v2/guard.py`](../../src/hmrec/tick_v2/guard.py), [`src/hmrec/union_search/allocate.py`](../../src/hmrec/union_search/allocate.py)
- Configs: [`configs/selection_rule.yaml`](../../configs/selection_rule.yaml), [`configs/v2/score_source_limits.yaml`](../../configs/v2/score_source_limits.yaml)
