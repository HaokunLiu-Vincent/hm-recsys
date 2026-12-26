<!-- Written by scripts/v2_final_report.py from docs/v2/final_report_v2.source.md and
configs/v2/final_report.yaml. Do not edit it here: change the source text, then `make report`. -->

# v2 of a fashion recommender: the final report

> **This is an outline, for review.** Every claim of the report stands here as a bullet, with its
> numbers in their places. The small print below a claim names the files its numbers come from;
> a name without a folder in front is below `results/`. The text is written after the review.

- **For whom**: a reader who builds recommender systems and has seen nothing else of this
  repository. It takes about half an hour.
- **What it is**: a report, not the record. The record is
  [`milestone_results_v2.md`](milestone_results_v2.md); every section here ends with where its
  detail lies.
- **Its numbers**: none is typed by hand. Section 11 says where each one comes from, and how each
  kind of number is written.
- **When**: the cloud work ran from 1 Dec 2026 to 25 Dec 2026.\
  <sub>`v2_s1_m*/jobs.csv`, `v2_s7_m*/jobs.csv`</sub>

## 1. Summary

**v2 recommends better than v1 in every week it was tested on, and it runs as one weekly pipeline
for every customer.**

- **The task**: for each of H&M's 1,371,980 customers, name the 12 articles, of
  105,542, that they will most likely buy in the coming week.\
  <sub>`v2_s1_m0/bigquery_checks.csv`, `configs/v2/final_eval.yaml`</sub>
- **v1** is the first version of this project: recall channels and one LightGBM ranker. **v2** is
  a cascade of three stages, each chosen on weeks of its own.

![Flow diagram. Recall: five channels give 772 candidates per customer, which hold 48.53% of the purchases of the week. A LightGBM pre-ranker keeps 300, which hold 38.11%. A LightGBM ranker and a DCNv2 score them, and the mean of their standardised scores gives 12 articles.](figures/system.png)

**Figure 1.** The served system, week by week. The numbers of candidates and the shares of purchases are those of the four test weeks.

| | v1 | v2 with LightGBM alone | v2 as served: a blend with DCNv2 |
|---|---|---|---|
| MAP@12, the four test weeks | 0.039163 | 0.040898 | **0.041464** |
| against v1 | | +4.43% | **+5.88%** |
| Kaggle, private score, one later week | 0.03600 | 0.03700 | **0.03714** |
| against v1 | | +2.78% | **+3.17%** |
| where the score would stand among 2,954 recorded final scores | 4 | 3 | 3 |
| rankers trained and one week scored, computed USD | | 0.065 | 0.147 |

<sub>`configs/fold_manifest.yaml`, `v2_s5_m1/s5m1-eval/final_eval_t.csv`, `v2_s5_m4/kaggle_verdict.csv`, `v2_s5_m4/kaggle_position.csv`, `configs/v2/rank.lock.yaml`</sub>

What we found:

- **v2 is ahead of v1 in every test week and on the Kaggle week.** On the Kaggle week, which
  nobody had looked at, the gain is about half of that on the test weeks:
  +3.17% against +5.88%.\
  <sub>`v2_s5_m4/kaggle_verdict.csv`, `v2_s5_m1/s5m1-eval/final_eval_t.csv`</sub>
- **Most of the gain is there with LightGBM alone** (+4.43% on the test weeks,
  +2.78% on Kaggle). It comes from the cascade and from five
  features that recall channels bring.\
  <sub>`v2_s5_m1/s5m1-eval/final_eval_t.csv`, `v2_s5_m4/kaggle_verdict.csv`, `configs/v2/ranking_columns.yaml`</sub>
- **The second ranker adds little and costs much**: +1.39% on the test weeks and
  +0.38% on Kaggle, at 2.26 times the rankers' cost. A first deployment would
  run LightGBM alone.\
  <sub>`v2_s5_m1/s5m1-eval/final_eval_t.csv`, `v2_s5_m4/kaggle_verdict.csv`, `configs/v2/rank.lock.yaml`</sub>
- **One neural model does most of recall.** The two-tower model alone finds 56.19% of
  the purchases within 1,500 candidates; all six locked channels together find
  57.02%.\
  <sub>`v2_s2_m3/channel_recall_at_k.csv`, `configs/v2/recall.lock.yaml`</sub>
- **A longer candidate list did not help.** From 800 to 1,500 candidates, the
  share of the purchases in the list changes by +12.22 points and MAP@12 by
  +0.28%.\
  <sub>`configs/v2/prerank.lock.yaml`, `configs/v2/recall.lock.yaml`, `v2_s5_m3/s5m3-depth/depth_values_eval-T.csv`, `v2_s5_m1/s5m1-eval/final_eval_t.csv`, `v2_s5_m0/t_table.csv`, `v2_s5_m3/s5m3-depth/depth_readings_eval-T.csv`</sub>
- **One weekly run serves every customer** in 2 h 9 min for 4.14 USD. A week that
  fails a check is not published. While a release was rolled back, none of 485 requests
  failed.\
  <sub>`v2_s6_m2/jobs.csv`, `v2_s6_m4/reached_s6m4-drill-5-r3.csv`</sub>
- **What all of it cost**: 916 cloud jobs and 86.23 USD of computed machine time.
  The bills of the same days differ from their computed cost by +7.74%.\
  <sub>`v2_s7_m*/jobs.csv`, `v2_s6_m*/jobs.csv`, `v2_s5_m*/jobs.csv`, `v2_s4_m*/jobs.csv`, `v2_s3_m*/jobs.csv`, `v2_s1_m*/jobs.csv`, `v2_s2_m*/jobs.csv`, `v2_s5_m4/billing_compare.csv`, `v2_s6_m5/billing_compare.csv`</sub>
- **What it does not show**: whether customers buy more. Everything here is measured on past
  purchases.

Detail: [the record's summary](milestone_results_v2.md#1-summary).

## 2. The problem and the protocol

**Every choice was made on weeks before the test weeks. The test weeks were opened once, after
everything was locked.**

- **The data**: 31,788,324 purchase lines of 1,371,980 customers, from 20 Sep 2018 to
  22 Sep 2020, with a picture and a description of most of the 105,542 articles.\
  <sub>`v2_s1_m0/bigquery_checks.csv`, `configs/preprocess.yaml`, `configs/fold_manifest.yaml`</sub>
- **The measure is MAP@12.** A list scores more, the higher the bought articles stand in it. The
  mean is over customer-weeks: every customer who buys in a week counts once, also with no hit.
- **How high it can go**: a perfect order of the served candidates would reach
  0.382879 on the test weeks; the served system reaches 0.041464. The
  level is low because a customer buys a few articles out of 105,542, so this report compares
  systems by their relative change.\
  <sub>`v2_s5_m1/s5m1-eval/final_eval_t.csv`, `v2_s1_m0/bigquery_checks.csv`</sub>

> **Figure 2, to be drawn: Each stage was chosen on four weeks of its own, and the test weeks come after all of them**\
> A strip with one box per week, coloured by what the week was used for. The last weeks of the data, with the number of customers who bought in each. A model that predicts a week learns from the four weeks before it.\
> <sub>`configs/fold_manifest.yaml`, `configs/v2/kaggle.yaml`, `v2_s2_m3/outside_lock.csv`, `v2_s3_m0/baselines.csv`, `v2_s5_m0/t_table.csv`</sub>

| Weeks | From | To | Customer-weeks | What they were used for |
|---|---|---|---|---|
| Recall weeks | 3 Jun 2020 | 30 Jun 2020 | 391,681 | choosing the recall channels |
| Pre-ranking weeks | 1 Jul 2020 | 28 Jul 2020 | 319,512 | choosing the pre-ranker and the length of its list |
| Validation weeks | 29 Jul 2020 | 25 Aug 2020 | 300,764 | choosing the two rankers and their blend |
| Test weeks | 26 Aug 2020 | 22 Sep 2020 | 297,078 | one evaluation, at the end |
| The Kaggle week | 23 Sep 2020 | 29 Sep 2020 | known to Kaggle only | two late submissions |

<sub>`configs/fold_manifest.yaml`, `v2_s2_m3/outside_lock.csv`, `v2_s3_m0/baselines.csv`, `v2_s4_m0/baselines_labels.csv`, `v2_s5_m0/t_table.csv`, `configs/v2/kaggle.yaml`</sub>

- **What keeps the answers out**:
  - Everything computed for a week uses purchases before its first day only. A test adds poisoned
    purchases on and after that day to every channel and every feature, and nothing may change.
  - A model that predicts a week learns from the four weeks before it. Their candidates
    are the ones made at the time, never made again with a newer model.\
    <sub>`configs/v2/prerank.lock.yaml`</sub>
  - A few modules can read a week's answers. Each refuses the weeks it is not for, and writes down
    the read before it happens.
  - Customer fields that hold a value of the day of the export are not used.
- **The rule that selects**: an option replaces the current choice only if it is at least
  1% better over the four weeks together and better in at least
  three of them. Where training seeds matter, the margin is at least their spread. The rule
  and the options were committed before the first result.\
  <sub>`configs/selection_rule.yaml`</sub>
- **Where a person chose after seeing results of the selection weeks**: the pre-ranker, the number
  of trees of the LightGBM ranker, and the DCNv2 of the blend, among eight whose
  blends had been reported. This report says so at each place.\
  <sub>`configs/v2/rank.lock.yaml`</sub>
- **Three locks**: one file each for recall, the pre-ranker and the rankers, with every setting and
  the hash of every model. Each was written once, and everything after it reads the lock.
- **The test weeks were opened once.** Before that, the predictions were frozen by their hashes,
  and what we expected and how each result would be read were written down. Nothing was selected
  again afterwards.
- **Their purchases were used again later, and nothing was chosen by it**: to train the models for
  the Kaggle week, for one added question (section 7), and to check the weekly run (section 8).
- **They are used data all the same.** v1 had been measured on them, and some ideas of v2 come from
  that. Only the Kaggle week had never been looked at.

Detail: [the rules of the design](milestone_designs_v2.md#4-the-rules),
[the one evaluation](milestone_results_v2.md#72-v2-s5-m1-the-one-evaluation-of-t1t4).

## 3. The system

**Each stage sees fewer articles than the one before it, and looks at each more closely.**

| Stage | Model | Articles left per customer | Share of the week's purchases still among them |
|---|---|---|---|
| Recall | five channels | 772 | 48.53% |
| Pre-ranking | LightGBM, 38 features, 50 trees | 300 | 38.11% |
| Ranking | LightGBM, 69 features, 600 trees, blended with DCNv2, 116,061 parameters | 12 | |

<sub>`configs/v2/recall.lock.yaml`, `v2_s5_m0/t_table.csv`, `v2_s5_m1/s5m1-eval/final_eval_t.csv`, `configs/v2/prerank.lock.yaml`, `configs/v2/rank.lock.yaml`, `configs/v2/final_eval.yaml`</sub>

- **Recall proposes.** Each channel names articles for the customer, and an article that several
  name counts once. The two-tower model has up to 700 places, repurchase and the same
  product in another colour 100 each, matrix factorisation and new articles
  50 each.\
  <sub>`configs/v2/recall.lock.yaml`</sub>
- **The pre-ranker cuts.** It is a small LightGBM with a ranking loss on features that are cheap
  for every candidate: lookups and dot products.
- **Two rankers order what is left**, on the same 69 features: LightGBM with a
  ranking loss, and DCNv2, a neural network with three cross layers and a deep
  branch. Each model's scores are standardised per customer, and the blend is their plain mean.\
  <sub>`configs/v2/rank.lock.yaml`</sub>
- **What the features say**:
  - what the channels said: the rank and score each gave, and how many named the article;
  - how close customer and article are: dot products of learned vectors, purchases by the same
    people, likeness of picture and text;
  - the article: its sales in the last weeks, its growth, its price and discount, its age;
  - the customer: how much, how recently and how dearly they buy, and their age;
  - the two together: how much the customer buys of this type, section and colour, and how the
    price and the age of the usual buyer fit.
- **What happens to each part every week**:

| Part | Every week |
|---|---|
| Two-tower model | updated for two epochs on the week that just closed |
| Sequence model, for one feature | updated for one epoch on that week |
| Matrix factorisation, co-purchase counts | fitted again on recent purchases |
| Repurchase, same product, new articles, popularity, trending | computed again |
| Pre-ranker, LightGBM ranker, DCNv2 | trained again from nothing on the last four weeks |
| Settings, features, places | fixed by the locks |

<sub>`configs/v2/recall.lock.yaml`, `configs/v2/prerank.lock.yaml`</sub>

Detail: the locks [of recall](../../configs/v2/recall.lock.yaml),
[of the pre-ranker](../../configs/v2/prerank.lock.yaml) and
[of the rankers](../../configs/v2/rank.lock.yaml).

## 4. Recall

**One neural model finds most of what can be found. The other channels add little to it, except on
new articles.**

- **We tried twelve channels.** Each is one way to name articles for a customer:\
  <sub>`v2_s2_m3/channel_recall_at_k.csv`</sub>

| Channel | What it proposes | Its part in v2 | In the records |
|---|---|---|---|
| Two-tower model | the articles whose vector is closest to the customer's; the customer's comes from their last 50 purchases and their age group | candidates | R6 |
| Repurchase | what the customer bought before | candidates | R2 |
| Same product, other colour | the other colours of a product the customer bought | candidates | R3 |
| Matrix factorisation (WALS) | the articles closest to the customer in a space fitted on who bought what | candidates | R5 |
| New articles | articles first sold in the last 14 days, in the order of the two-tower model | candidates | R7 |
| Popularity | the best sellers of the customer's age group | candidates in a longer list only; its rank and scores are features | R1 |
| Co-purchase | what the buyers of the customer's articles also bought | no candidates; its score is a feature | R4 |
| Sequence model (GRU4Rec) | what a recurrent network expects next after the customer's last 50 purchases | no candidates; its score is a feature | R12 |
| Trending | the articles whose sales grew most in three days | no candidates; the growth is a feature | R11 |
| Popularity by department | the best sellers of the departments the customer buys from | left out | R8 |
| Next purchases | what others bought within seven days after an article of the customer | left out | R10 |
| Picture and text | articles that look and read like the customer's purchases | left out | R9 |

<sub>`configs/v2/r6_search.yaml`, `configs/v2/recall.lock.yaml`</sub>

![Dot plot of twelve recall channels. The two-tower model finds 56.19%, the sequence model 51.69% and the popular articles 43.79% of the purchases with 1,500 candidates.](figures/channels_alone.png)

**Figure 3.** Each channel alone on the four recall weeks: the share of a customer's purchases of the week that are among its first 100, 300 and 1,500 articles.

- **Alone**, the two-tower model finds 56.19% of the purchases with 1,500
  candidates, the sequence model 51.69%, popularity 43.79%. With
  100 candidates it is 15.20%, 14.35% and
  7.39%.\
  <sub>`v2_s2_m3/channel_recall_at_k.csv`</sub>
- **How the places were given**: 50 at a time, each time to the channel that finds
  most new purchases per new candidate. An article that another channel already names costs
  nothing.\
  <sub>`v2_s2_m3/outside_lock.csv`</sub>
- **Together**, the six locked channels find 57.02% with
  1,493 candidates, and 44.28% with 784,
  the length that is served. v1's channels found 25.24% with 307.\
  <sub>`configs/v2/recall.lock.yaml`, `v2_s2_m3/ceiling_reference.csv`</sub>
- **All twelve together would find hardly more**: 57.27% in the longest
  list. Without the two-tower model, all the others find 55.51%, less than it
  finds alone.\
  <sub>`v2_s2_m3/channel_recall_at_k.csv`, `v2_s2_m3/single_vs_union.csv`</sub>

> **Figure 4, to be drawn: Only the two-tower model is worth more than 1% of the union; the channel for new articles pays on new articles**\
> Bars from zero, one row per channel that ever won a place, at the served and at the longest list. What the union finds more with a channel than without it, at an equal number of candidates. A bar to the left says that the union would find more without the channel.\
> <sub>`v2_s2_m3/ceiling_leave_one_out.csv`</sub>

- **What each is worth, at an equal number of candidates**: the two-tower model changes what the
  union finds by +4.06% in the served list and by +3.17% in the longest. No
  other channel reaches the 1% of the rule on all purchases. The channel for new
  articles does on purchases of new articles: +24.65% and +4.29%.\
  <sub>`v2_s2_m3/ceiling_leave_one_out.csv`, `configs/selection_rule.yaml`</sub>
- **The places are not the best possible ones**: they were given step by step, for the longest
  list. In the served one, matrix factorisation (−1.61%), repurchase
  (−1.01%) and new articles (−1.01%) cost the union a little on all purchases.\
  <sub>`v2_s2_m3/ceiling_leave_one_out.csv`</sub>
- **Why several channels at all**: in the served list, together they find hardly more than the
  two-tower model alone with as many candidates (+0.58 points). On new articles they
  find 42.25% against its 33.38%.\
  <sub>`configs/v2/recall.lock.yaml`, `v2_s2_m3/channel_recall_at_k.csv`</sub>
- **Why six were locked**: a channel is left out when the others already find what
  it finds, not because it is weak. Popularity by department, next purchases, picture and text, and
  trending never won a place: each adds less per hundred new candidates (+1.30 points,
  +0.72 points, +0.71 points, +1.16 points) than the last places of the
  two-tower model (+1.43 points). The same holds for co-purchase (+1.32 points).\
  <sub>`configs/v2/recall.lock.yaml`, `v2_s2_m3/outside_lock.csv`</sub>
- **Why two became sources of features**: of the sequence model's first 50
  articles, only 0.27 per customer are new to the union. They are good ones
  (+2.74 points per hundred), but too few to add candidates. Its score still says something
  about the candidates that others name, and so does the co-purchase score. The lock decides which
  pairs are candidates, not which scores describe them.\
  <sub>`v2_s2_m3/outside_lock.csv`</sub>
- **What made the two-tower model better than v1's** (+7.98% on what it adds to
  the other channels): 50 past purchases instead of 20
  (+9.22%), and a weekly update with a higher learning rate (+1.05%).
  It needs the update: without any, −29.08%.\
  <sub>`v2_s2_m1/r6_chain_selection.csv`, `configs/v2/r6_search.yaml`, `configs/recall/r6_twotower.yaml`, `v2_s2_m1/r6_base_qualify.csv`, `v2_s2_m1/r6_update_values.csv`</sub>
- **What did not help it**: another temperature in its loss, longer vectors, larger batches and a
  whole year of training purchases each changed it by −0.17% to
  −2.67%.\
  <sub>`v2_s2_m1/r6_base_qualify.csv`</sub>
- **Where our rule chose wrongly**: the sequence model was better without its weekly update
  (+15.50% against +4.72%, both compared with the first update we
  tried). The plan, written before, let "no update" select nothing. So the system runs an updated
  model, and what it adds to the other channels is −7.67% against the one never updated.\
  <sub>`v2_s2_m2/r12_update_values.csv`, `v2_s2_m2/r12_chain_values.csv`</sub>
- **The limits of this stage**: the channels were selected on their own weeks only, by what each
  adds to the union at an equal number of candidates. That is a share of purchases found, not
  MAP@12. And a long list is partly best sellers: popularity alone finds 43.79%.\
  <sub>`v2_s2_m3/channel_recall_at_k.csv`</sub>

Detail: [recall in the record](milestone_results_v2.md#4-stage-2-recall).

## 5. Pre-ranking

**A small LightGBM is as good as a neural network here, at a fraction of the cost. A longer list
gives it more to find, and it finds hardly any of it.**

- **Its job**: cut the list to 300 before the features get expensive. It is measured by
  the share of the purchases that are still among them (Recall@300).\
  <sub>`configs/v2/prerank.lock.yaml`</sub>
- **The orders we compared**, on the longest list except where it says otherwise:

| Order | Recall@300 | Computed USD a week |
|---|---|---|
| The channels' ranks combined (RRF), untrained | 26.31% | |
| The two-tower score alone, untrained | 27.77% | |
| A linear model | 30.31% | 0.090 |
| A small neural network (COLD), the mean of three seeds | 31.28% | 0.101 |
| LightGBM as the fixed rule chose it | 31.24% | 0.021 |
| **LightGBM as it was locked** | **32.31%** | 0.040 |
| the same, on the served list of 800 | 32.06% | 0.033 |

<sub>`v2_s3_m0/baselines.csv`, `v2_s3_m1/search_sums_L7-linear.csv`, `v2_s3_m1/search_timing_L7-linear.csv`, `v2_s3_m1/search_sums_C1-seed4*.csv`, `v2_s3_m1/search_timing_C1-seed42.csv`, `v2_s3_m1/search_sums_final-lightgbm.csv`, `v2_s3_m1/search_timing_L7-final.csv`, `v2_s3_m1/search_sums_added-A.csv`, `v2_s3_m1/search_timing_added-A.csv`, `configs/v2/prerank.lock.yaml`</sub>

- **The neural network and the first LightGBM tie**: they differ by less than the network's own
  seeds do (1.58%). The network costs 4.87 times as much. It ran
  at its reference settings and was not tuned.\
  <sub>`v2_s3_m1/search_sums_C1-seed4*.csv`, `v2_s3_m1/search_timing_C1-seed42.csv`, `v2_s3_m1/search_timing_L7-final.csv`</sub>

> **Figure 5, to be drawn: From 800 to 1,500 candidates the list gains purchases (+12.96 points), but the 300 that are kept hardly do (+0.21 points)**\
> Two lines over the length of the list, with the computed cost of each length below. The share of the purchases in the list, and in the 300 articles that the pre-ranker keeps of it, on the pre-ranking weeks.\
> <sub>`configs/v2/prerank.lock.yaml`</sub>

- **The length of the list**: we compared four. From 800 to
  1,500 candidates, the share of the purchases changes by +12.96 points in the list and by
  +0.21 points in the 300 that are kept. The second is +0.64% in relative terms,
  below the 1% of the rule, so the shorter list was locked.\
  <sub>`configs/v2/recall.lock.yaml`, `configs/v2/prerank.lock.yaml`, `configs/selection_rule.yaml`</sub>
- **Two gates**: the pre-ranker must keep at least 0.8 of its overall share on new articles
  and on customers without a purchase before. It keeps 1.04 and 0.87.\
  <sub>`configs/v2/prerank.lock.yaml`</sub>
- **On later weeks it holds**: of the purchases in its list it keeps 71.4% on the
  weeks it was chosen on, 73.2% on the validation weeks and 78.5% on the
  test weeks.\
  <sub>`configs/v2/prerank.lock.yaml`, `v2_s4_m0/panel_report_m0-panels.csv`, `v2_s5_m1/s5m1-eval/final_eval_t.csv`</sub>
- **Where our rule chose wrongly**: it rejected several options one by one, each better by less
  than 1%. Together they gave +3.41%. That run was added after
  the results, and a person chose it, so its value on these weeks is a little too good.\
  <sub>`configs/selection_rule.yaml`, `v2_s3_m1/search_sums_added-A.csv`, `v2_s3_m1/search_sums_final-lightgbm.csv`</sub>

Detail: [pre-ranking in the record](milestone_results_v2.md#5-stage-3-pre-ranking).

## 6. Ranking

**A few small steps made the gain. Most ideas did not help, and DCNv2 stayed below LightGBM in
every form we trained.**

> **Figure 6, to be drawn: From v1 to v2 in small steps, +6.13% on the validation weeks; the largest one is the features from recall channels**\
> A ladder of dots, one per step, each with its score and its change against the step before. MAP@12 on the validation weeks. The last two steps rest on choices that a person made after the results: the number of trees, and which DCNv2 goes into the blend.\
> <sub>`v2_s4_m1/final_comparison_final.csv`, `v2_s4_m1/search_decisions_final.csv`, `configs/v2/rank.lock.yaml`</sub>

| Step | MAP@12, validation weeks | Change |
|---|---|---|
| v1 | 0.032724 | |
| v2's candidates, with v1's settings and kinds of features | 0.033040 | +0.96% |
| five features from recall channels | 0.033916 | +2.65% |
| 600 trees instead of 400 | 0.034208 | +0.86% |
| the blend with DCNv2 (the mean of three seeds) | 0.034729 | +1.52% |
| all steps | | **+6.13%** |

<sub>`v2_s4_m1/final_comparison_final.csv`, `configs/v2/ranking_columns.yaml`, `configs/v2/rank.lock.yaml`, `v2_s4_m1/search_decisions_final.csv`</sub>

- **The five features** are the largest step: the sequence score, the co-purchase
  score, the growth of the last three days, and the rank and score of the channel for new
  articles.\
  <sub>`configs/v2/ranking_columns.yaml`, `configs/v2/recall.lock.yaml`</sub>
- **Up to there the fixed rules chose** (+3.64% against v1). The last two steps rest on
  two choices that a person made after the results: the number of trees, and which DCNv2 goes into
  the blend.\
  <sub>`v2_s4_m1/final_comparison_final.csv`</sub>

> **Figure 7, to be drawn: Of fifteen options for the LightGBM ranker, one passed the rule**\
> One dot per option on the change of MAP@12, with the rule's margin as a line. Each option against the choice before it, on the validation weeks. An option must be at least 1% better, and better in at least three of four weeks.\
> <sub>`v2_s4_m1/search_decisions_final.csv`</sub>

- **Of fifteen options for LightGBM, one passed the rule**: those
  features.\
  <sub>`v2_s4_m1/search_decisions_final.csv`</sub>
  - All new features together, with the pre-ranker's score and two more pair scores, gave less
    (+1.44%) and were better in only two of
    four weeks.\
    <sub>`v2_s4_m1/search_decisions_final.csv`, `configs/selection_rule.yaml`</sub>
  - Learning rate, leaves, leaf size and the number of negatives moved it by less than
    1% each, except two that lowered it: a fast learning rate
    (−1.17%) and every candidate as a negative (−1.40%).\
    <sub>`configs/selection_rule.yaml`, `v2_s4_m1/search_decisions_final.csv`</sub>
  - The small gains put together gave +0.20%.\
    <sub>`v2_s4_m1/search_decisions_final.csv`</sub>
- **The pre-ranker's score is no good feature**: alone it changes nothing
  (+0.08%), and on top of the locked features it lowers the value
  (−1.70%). Our runs do not say why.\
  <sub>`v2_s4_m1/search_decisions_final.csv`, `v2_s4_m3/search_sums_diag-f012.csv`, `configs/v2/rank.lock.yaml`</sub>

> **Figure 8, to be drawn: DCNv2 stays below LightGBM in every form and with every seed that we trained**\
> One dot per training seed, one row per form of DCNv2, with the range of LightGBM's seeds as a band. MAP@12 on the validation weeks. Both rankers see the same features; the last two rows add an embedding of the article and attention over past purchases.\
> <sub>`configs/v2/rank.lock.yaml`, `v2_s4_m2/dcn_sums_ref-V*.csv`, `v2_s4_m2/dcn_search_sums_*-*.csv`, `v2_s4_m3/dcn_search_sums_*-*.csv`</sub>

- **LightGBM against DCNv2**: with the same features and the settings we chose, LightGBM is slightly
  ahead. DCNv2 against it is −1.39%, the mean of three seeds each. Neither
  was tuned exhaustively.\
  <sub>`configs/v2/rank.lock.yaml`</sub>
- **What we tried on DCNv2** (each value the mean of three seeds):

| DCNv2 | MAP@12, validation weeks | Change | Against |
|---|---|---|---|
| at its first settings | 0.032877 | | |
| one epoch instead of five | 0.033310 | +1.32% | the first settings |
| three epochs instead of five | 0.033425 | +1.67% | the first settings |
| half the learning rate | 0.033369 | +0.18% | one epoch |
| without its cross layers | 0.032936 | −1.12% | one epoch |
| with an embedding of the article's ID | 0.033152 | −0.48% | one epoch |
| with that and attention over past purchases | 0.033196 | −0.34% | one epoch |
| **three epochs at half the rate: locked** | **0.033634** | +0.97% | one epoch |
| the locked one with the ID embedding | 0.033295 | −1.01% | the locked one |
| the locked one with ID and attention | 0.033321 | −0.93% | the locked one |

<sub>`v2_s4_m2/dcn_sums_ref-V*.csv`, `v2_s4_m2/dcn_search_decisions_blends.csv`, `configs/v2/ranking_dcnv2.yaml`, `configs/v2/rank.lock.yaml`</sub>

- **Item embeddings and attention did not change that**: the best DCNv2 we trained has neither, and
  it still trails. This says something about the one form of each that we tried, not about DCNv2.
- **The blend passed the rule fixed before**: +1.52% against LightGBM alone, and higher in
  all four validation weeks. We do not call it significant.\
  <sub>`configs/v2/rank.lock.yaml`</sub>
- **It can help because the two rankers differ**: their lists share 8.29 of
  12 articles on average.\
  <sub>`v2_s4_m3/final_overlap_arms.csv`, `configs/v2/final_eval.yaml`</sub>
- **The noise between training seeds** is 0.48% for LightGBM and 1.11% for
  DCNv2 (1.83% at its first settings). Two single trainings of DCNv2 cannot settle a
  smaller difference.\
  <sub>`configs/v2/rank.lock.yaml`, `v2_s4_m2/dcn_sums_ref-V*.csv`</sub>
- **Where our rules chose wrongly**: they let the cheaper of two close options win. Three times that
  was the one with the lower score, for almost no money saved: the shorter list, fewer trees, one
  epoch. A person overrode the last two. For the list, a later test found no difference in MAP@12
  (section 7).

Detail: [ranking in the record](milestone_results_v2.md#6-stage-4-ranking).

## 7. The test weeks and Kaggle

**v2 beat v1 in every test week and on the Kaggle week. What the second ranker adds became smaller
each time: +1.52% on the validation weeks, +1.39% on the test weeks,
+0.38% on Kaggle.**

![Bar chart of the change against v1. On the four test weeks together: LightGBM alone +4.43%, DCNv2 alone +1.86%, the blend +5.88%. On the Kaggle week: LightGBM alone +2.78%, the blend +3.17%.](figures/test_weeks.png)

**Figure 9.** The change of MAP@12 against v1. On the validation weeks, DCNv2 and the blend are the means of three training seeds; everywhere else the one seed that serves.

| MAP@12 | 26 Aug 2020 | 2 Sep 2020 | 9 Sep 2020 | 16 Sep 2020 | All test weeks | Against v1 |
|---|---|---|---|---|---|---|
| v1 | 0.035139 | 0.040376 | 0.039470 | 0.042192 | 0.039163 | |
| DCNv2 alone | 0.035815 | 0.040779 | 0.040096 | 0.043444 | 0.039891 | +1.86% |
| LightGBM alone | 0.036894 | 0.041802 | 0.041478 | 0.043956 | 0.040898 | +4.43% |
| **The blend, served** | 0.037842 | 0.042315 | 0.041786 | 0.044409 | **0.041464** | **+5.88%** |
| the blend against LightGBM alone | +2.57% | +1.23% | +0.74% | +1.03% | +1.39% | |

<sub>`configs/fold_manifest.yaml`, `v2_s5_m1/s5m1-eval/final_eval_t.csv`</sub>

- **The test weeks are easier than the validation weeks**: v1's own score changes by
  +19.68% between them. So only systems on the same weeks are compared.\
  <sub>`v2_s5_m1/s5m1-eval/final_eval_t.csv`, `v2_s4_m1/final_comparison_final.csv`</sub>
- **Most of the gain is LightGBM's** (+4.43% of +5.88%). DCNv2 alone
  against it: −2.46%.\
  <sub>`v2_s5_m1/s5m1-eval/final_eval_t.csv`</sub>
- **Where v2 gains most: new articles.** 53.4% of the customer-weeks buy an article
  first sold at most 28 days before. On these purchases the change against v1 is
  +15.60% for the blend and +15.03% for LightGBM alone.\
  <sub>`v2_s5_m1/s5m1-eval/final_eval_t.csv`, `v2_s5_m0/t_table.csv`, `configs/v2/depth_followup.yaml`</sub>
- **Customers without a purchase before** are 7.6% of the customer-weeks. There it is
  +6.88% for the blend and +2.72% for LightGBM alone.\
  <sub>`v2_s5_m1/s5m1-eval/final_eval_t.csv`, `v2_s5_m0/t_table.csv`</sub>
- **The rankers are needed**: the pre-ranker's own order scores 0.036718 on the test
  weeks, less than v1.\
  <sub>`v2_s5_m1/s5m1-eval/final_eval_t.csv`</sub>

> **Figure 10, to be drawn: Of eight ranges written down before the results, five came true**\
> One row per expectation, the range as a bar and what came out as a dot. The changes of MAP@12 that we expected before a result was seen, and the changes that were measured.\
> <sub>`configs/v2/final_eval.yaml`, `configs/v2/kaggle.yaml`, `configs/v2/depth_followup.yaml`, `v2_s5_m1/s5m1-eval/final_eval_t.csv`, `v2_s5_m4/kaggle_verdict.csv`, `v2_s5_m3/s5m3-depth/depth_readings_eval-V.csv`, `v2_s5_m3/s5m3-depth/depth_readings_eval-T.csv`</sub>

- **What we expected**: eight ranges were written down before the results, and
  five came true. LightGBM did better against v1 than expected
  (+4.43%, expected 2% to 4%). The
  longer list did not help on new articles, where we expected 1% to
  3%.\
  <sub>`v2_s5_m3/s5m3-depth/depth_readings_eval-T.csv`, `v2_s5_m3/s5m3-depth/depth_readings_eval-V.csv`, `v2_s5_m1/s5m1-eval/final_eval_t_verdicts.csv`, `v2_s5_m4/kaggle_verdict.csv`, `v2_s5_m1/s5m1-eval/final_eval_t.csv`, `configs/v2/final_eval.yaml`, `configs/v2/kaggle.yaml`, `configs/v2/depth_followup.yaml`</sub>
- **Two late submissions to Kaggle**, both declared before the run: the blend and LightGBM alone.
  - The blend scores 0.03714, +3.17% against v1's 0.03600.\
    <sub>`v2_s5_m4/kaggle_verdict.csv`</sub>
  - LightGBM alone scores 0.03700. The blend against it is +0.38%, and the
    plan had said that less than 1% cannot be told apart.\
    <sub>`v2_s5_m4/kaggle_verdict.csv`, `configs/v2/kaggle.yaml`</sub>
  - It is one week, with no interval around it. A late submission has no rank: the score would
    have stood at position 3 of the 2,954 recorded final scores.\
    <sub>`v2_s5_m4/kaggle_position.csv`</sub>
- **One more question, asked after the test weeks were opened** and only reported: would the longer
  list have been better for LightGBM?
  - The share of the purchases changes by +12.22 points in the list and by
    +0.70 points in what the pre-ranker keeps of it.\
    <sub>`v2_s5_m3/s5m3-depth/depth_values_eval-T.csv`, `v2_s5_m1/s5m1-eval/final_eval_t.csv`, `v2_s5_m0/t_table.csv`</sub>
  - MAP@12 moves by +0.14% on the validation weeks and +0.28% on the
    test weeks, less than the spread between seeds (0.48%): no effect we can see.\
    <sub>`v2_s5_m3/s5m3-depth/depth_readings_eval-V.csv`, `v2_s5_m3/s5m3-depth/depth_readings_eval-T.csv`, `configs/v2/rank.lock.yaml`</sub>
  - 0.9% of the final articles come from the added candidates. The pre-ranking steps
    cost 1.64 times as much.\
    <sub>`v2_s5_m3/s5m3-depth/depth_values_eval-T.csv`, `v2_s5_m3/depth_costs.csv`</sub>

Detail: [the final test in the record](milestone_results_v2.md#7-stage-5-final-test-full-customer-run-and-kaggle-late-submission).

## 8. MLOps

**The locked system runs as one weekly pipeline for every customer. A week is published whole or
not at all. When we broke something on purpose, 99 of 99 rules
held.**

> **Figure 11, to be drawn: A weekly run for every customer takes 2 h 9 min, and 90.5% of its machine time scores the customers**\
> A Gantt chart of the run's 48 tasks, from the start of the run in minutes. The first run for all 1,371,980 customers. Each bar is one task from its creation to its end; the pale part is the wait for a machine.\
> <sub>`v2_s6_m2/jobs.csv`</sub>

- **One run has two halves.** The first closes the week that just ended: it takes in the purchases,
  measures the lists that were served, updates the two neural recall models and keeps the training
  samples. The second opens the next week: it trains the pre-ranker and the two rankers, scores
  every customer, decides and publishes.
- **Its size**: 48 tasks. The customers are cut into eighteen groups of
  76,222, computed four at a time. It took 2 h 9 min and
  4.14 USD; the plan had said 2 h 20 min and 4.15 USD.\
  <sub>`v2_s6_m2/jobs.csv`, `configs/v2/tick.yaml`</sub>
- **It gives the same lists as the final test.** The first run for every customer computed one of
  the test weeks again, from the purchases on. Of the 68,984 customers who bought in it,
  LightGBM's list is the same for 68,984 and the blend's for 68,983.\
  <sub>`v2_s5_m0/t_table.csv`, `v2_s6_m2/state_records/s6m2-pipeline/results/acceptance_full-t4.csv`</sub>
- **A release is one unit.** It names every file of a week by its hash, 618 of them:
  the models, what each was updated from, the settings, the lists. It must pass
  fourteen checks; if one fails, nothing is published and last week's lists stay.\
  <sub>`v2_s6_m2/state_records/s6m2-pipeline/releases/2020-09-23-a1/manifest.json`, `v2_s6_m5/state_records/s6m5-smoke/results/release_checks.csv`</sub>
- **Rollback moves one pointer**, and every part follows at once. While it was moved back and
  forward, 485 questions were asked and none failed. The service followed after
  42.2 and 44.5 seconds; it looks for a new release every
  60.\
  <sub>`v2_s6_m4/reached_s6m4-drill-5-r3.csv`, `v2_s6_m*/acceptance_s6m*-drill-*.csv`, `configs/v2/drills.yaml`</sub>
- **If DCNv2 fails, every customer gets LightGBM's list**, never some one and some the other.
- **The service only looks up lists.** 105 of its answers were compared with the
  release and are equal. Load was not tested.\
  <sub>`v2_s6_m5/service_check.csv`</sub>
- **The same week trained twice now gives the same lists.** Before, 4.3% of the
  customers got another list, because the sequence model's update on a GPU came out differently.
  A repeatable update takes 1.07 times as long, and 68,984 of
  68,984 lists are the same. The noise had moved MAP@12 by 0.01% only.\
  <sub>`v2_s6_m2/state_records/s6m2-pipeline/results/acceptance_full-k2.csv`, `v2_s1_m0/bigquery_checks.csv`, `v2_s6_m3/state_records/s6m3-r12/results/repeats_decision.csv`, `v2_s6_m3/state_records/s6m3-smoke2/results/acceptance_repeat-k.csv`, `configs/v2/tick.yaml`, `v2_s6_m3/state_records/s6m3-r12/results/repeats_spread.csv`</sub>
- **Monitoring in layers**, for the scores that the rankers lean on but no channel's recall
  watches:
  - the update: did its loss, its vectors and their neighbours move as in earlier weeks;
  - the distribution: does the score look like last week's;
  - the strength, a week later: how well this score alone orders what was then bought;
  - the share of the rankers' gain: the sequence score makes 8.3% to
    12.4% of the pre-ranker's.\
    <sub>`v2_s6_m3/state_records/s6m3-history/results/history_gains.csv`</sub>
- **Its limits** for fifteen signals were computed once from up to fourteen past weeks,
  by a formula fixed before. A raised signal writes an alert and stops nothing.\
  <sub>`configs/v2/score_source_limits.yaml`</sub>
- **Alerts**: ten policies. In the drills 33 alert lines opened 25
  incidents, 10.0 to 52.0 seconds after the line; the others came
  while one was open or closed.\
  <sub>`v2_s6_m4/policies_2026-12-23.csv`, `v2_s6_m4/alerts_*.csv`</sub>
- **The drills**: something was broken on purpose, each time in a copy, and judged by rules
  committed before the run.

| What we broke | What had to happen | What happened | Rules held |
|---|---|---|---|
| The new purchases arrive cut short | the run refuses the week | 81,887 lines, 30.6% of a usual week: refused, nothing kept | 7 of 7 |
| DCNv2's training fails | LightGBM's list for everyone, and a release that says so | all 105 answers checked came from LightGBM | 9 of 9 |
| DCNv2 fails for one group of customers | the same, never a mixture | the finished blends of the other groups were not served | 9 of 9 |
| One customer's list is one article short | the release is refused | refused by the one check made for it | 8 of 8 |
| One group was scored by last week's pre-ranker | the release is refused | refused by the one check made for it | 8 of 8 |
| One group's features come from another model than the release names | the release is refused | refused by the one check made for it | 8 of 8 |
| The release is moved back and forward under questions | no question fails | 485 questions, none failed | 11 of 11 |
| One channel's recall is low for the third week | one alert, and nothing else | one alert | 7 of 7 |
| A published week is withdrawn | its models are made again, and are equal | equal in every tensor | 8 of 8 |
| A task is killed at its time limit | the next run does only what is missing | 180 files equal the final test's | 6 of 6 |
| A run costs more than its worst case (made up) | one alert; the week is published | 1.99 USD against 1.45: one alert | 4 of 4 |
| A sequence model that is a month old, and every record names it | a signal is raised | raised; 99.7% of the lists were other ones | 7 of 7 |
| The same model, one week old | the run stops | stopped after 7.1 minutes | 7 of 7 |

<sub>`v2_s6_m*/acceptance_s6m*-drill-*.csv`, `v2_s6_m4/reached_s6m4-drill-5-r3.csv`, `configs/v2/tick.yaml`</sub>

- **Two drills had to be made again**: the rollback passed on try three, DCNv2's
  failure for one group on try two. The fault lay in the drill's own set-up each
  time.\
  <sub>`v2_s6_m*/acceptance_s6m*-drill-*.csv`</sub>
- **What the stage found that we had not planned for**:
  - Tasks that ran side by side appended to one table, and one of them failed on it. Now every
    task writes a file of its own.
  - A time limit set from a small run was too short at full size. The step that collects training
    rows was planned at 20 minutes and was stopped after 1 h 1 min. One resume
    of 2 h 21 min finished the week without computing a finished task again. Rewritten, the
    step reads its 73.7 GiB in 7 min.\
    <sub>`v2_s6_m2/job_plan.csv`, `v2_s6_m2/jobs.csv`, `v2_s6_m3/state_records/s6m3-move/results/move_timing.csv`</sub>
  - The monitoring rules that need earlier weeks were not applied at all by the first code. Reading
    it showed that; the runs could not, because there were too few weeks.
  - A sequence model one to three weeks old raised no signal. Now every task asks a model file for
    the week it was trained on. Found by the task that updates it, a wrong file costs
    0.24 USD at full size; found by the last check, 4.22.\
    <sub>`v2_s6_m5/stop_costs.csv`</sub>
  - Two acceptance rules had to be corrected after a result. The rows that failed first stay
    recorded as failed.
- **At which scale each property was shown**:

| Shown for all 1,371,980 customers | Shown on 68,984 customers | Held by tests only |
|---|---|---|
| two weekly runs, from their schedule to a published release | a refused release; a release without DCNv2 | an update that learned nothing is not kept |
| a stopped week finished by one resume | a withdrawn week made again | a wrong file of the two-tower model stops the run |
| the checks of a release | the repeatable update; the same week trained twice | two attempts are never mixed in one release |
| a rollback under questions, on a copy | the signals that catch an old model; the check of its week | closing a week that was served without DCNv2 |
| the service's answers | the rewritten step inside a run; at full size it ran as a job of its own | |

<sub>`v2_s1_m0/bigquery_checks.csv`, `configs/v2/tick.yaml`</sub>

- **The code changed after the two full runs**, and they were not run again: the later fixes were
  shown on 68,984 customers only.\
  <sub>`configs/v2/tick.yaml`</sub>
- **Designed and not built**: a weekly schedule in production, catching up after more than one
  missed week, a check that an update learned from the right week's rows, alerts on the service's
  errors and speed, a load test, online experiments.
- **The clean-up**: 54,596 files and 108 images were deleted by lists
  agreed before, 5,789 files and 15 images stay. The bucket went from
  707.1 to 13.3 GiB. What stays: both releases with their models, a
  service that answers from the later one, the test weeks' predictions, the locked models, the
  inputs.\
  <sub>`v2_s7_m0/lists.csv`, `v2_s7_m0/image_lists.csv`, `v2_s6_m5/bucket_states.csv`, `v2_s7_m0/storage_after.csv`</sub>

Detail: [MLOps in the record](milestone_results_v2.md#10-stage-6-mlops-for-v2),
[the design of the weekly run](mlops_v2.md#4-the-tick),
[what is designed and not built](mlops_v2.md#16-what-is-designed-and-not-built).

## 9. Cost

**All of v2 took 86.23 USD of machine time. A weekly run for every customer costs
4.14 USD.**

> **Figure 12, to be drawn: All of v2 took 86.23 USD of machine time; the bills of the same days come out at +7.74% against it**\
> Bars from zero, one per stage, with the two bills beside what they cover. Computed cost is run time at list price. The first bill covers every stage before MLOps, the second covers MLOps.\
> <sub>`v2_s1_m*/jobs.csv`, `v2_s2_m*/jobs.csv`, `v2_s3_m*/jobs.csv`, `v2_s4_m*/jobs.csv`, `v2_s5_m*/jobs.csv`, `v2_s6_m*/jobs.csv`, `v2_s7_m*/jobs.csv`, `v2_s5_m4/billing_compare.csv`, `v2_s6_m5/billing_compare.csv`</sub>

| Stage | Jobs | Hours without GPU | Hours with GPU | Computed USD |
|---|---|---|---|---|
| Cloud set-up, v1 measured again | 20 | 3.1 | 0.2 | 2.62 |
| Recall | 91 | 16.1 | 7.8 | 19.15 |
| Pre-ranking | 50 | 9.4 | 5.1 | 11.67 |
| Ranking | 84 | 17.2 | 6.9 | 19.28 |
| Final test and Kaggle | 136 | 13.7 | 2.1 | 12.43 |
| MLOps, 33 pipeline runs among it | 533 | 19.9 | 5.3 | 21.02 |
| Clean-up | 2 | 0.1 | | 0.07 |
| **All** | **916** | **79.5** | **27.4** | **86.23** |

<sub>`v2_s1_m*/jobs.csv`, `v2_s2_m*/jobs.csv`, `v2_s3_m*/jobs.csv`, `v2_s4_m*/jobs.csv`, `v2_s5_m*/jobs.csv`, `v2_s6_m*/jobs.csv`, `v2_s7_m*/jobs.csv`</sub>

- **A computed cost** is a job's run time at the list price of its machine. **A bill** is what was
  charged. The two bills:

| Bill | Computed USD | Billed USD | Of it never computed | Computed for GPUs, not billed |
|---|---|---|---|---|
| All stages before MLOps | 65.15 | 65.80 | 9.57 | 8.91 |
| MLOps | 21.02 | 27.04 | 8.24 | 2.13 |
| **Both** | **86.17** | **92.84** | **17.80** | **11.04** |

<sub>`v2_s5_m4/billing_compare.csv`, `v2_s6_m5/billing_compare.csv`</sub>

- **What we never computed**: 17.80 USD, most of it storage of images
  (6.87) and files (4.54), reads and writes (3.13) and
  the jobs' disks (1.71).\
  <sub>`v2_s5_m4/billing_compare.csv`, `v2_s6_m5/billing_compare.csv`</sub>
- **What the bills never showed**: a row for the GPUs. Their computed 11.04 USD could not
  be checked.\
  <sub>`v2_s5_m4/billing_compare.csv`, `v2_s6_m5/billing_compare.csv`</sub>
- **What the estimates got wrong**: where a plan was written before the first job, it was too high.
  Ranking cost 0.77 of its plan, the final test 0.90, MLOps
  0.94. The one estimate that was far too low was of time, not money: the step
  planned at 20 minutes.\
  <sub>`v2_s4_m*/jobs.csv`, `v2_s4_m*/job_plan*.csv`, `v2_s5_m*/jobs.csv`, `v2_s5_m*/job_plan*.csv`, `v2_s6_m*/jobs.csv`, `v2_s6_m*/job_plan*.csv`, `v2_s6_m2/job_plan.csv`</sub>
- **At rest**: the files cost 14.14 USD a month before the clean-up and
  0.27 after it. The images went from 173.0 to
  12.9 GiB.\
  <sub>`v2_s6_m5/bucket_states.csv`, `v2_s7_m0/storage_after.csv`, `v2_s7_m0/registry_stored_size.csv`</sub>

Detail: [compute and cost in the record](milestone_results_v2.md#9-compute-and-cost).

## 10. Limits, and what would come next

**The report shows that v2 orders past purchases better than v1. It does not show what customers
would do.**

- **No online test.** Every number is measured on purchases that v2 did not influence.
- **The test weeks are used data**, and Kaggle is one week. No interval is given for either.
- **The gains on the validation weeks are too good**: the winners were chosen on them.
- **One training seed served** on the test weeks and on Kaggle, so the seed noise there is unknown.
- **Recall was judged by the share of purchases found**, on its own weeks, never by the final list.
- **DCNv2 was tried in a narrow range**: one form of the item embedding and of the attention, few
  learning rates, no larger network.
- **The pipeline ran two weeks for every customer.** Months of weekly updates, a real loss of
  quality and a machine that fails by itself were not seen.
- **What would come next**, in this order:
  - serve LightGBM alone, and keep the blend for an experiment;
  - run v2 against what customers see today, and measure what they buy;
  - put the weekly run on a schedule, with the checks that are designed and not built;
  - decide by rule when the settings are searched again.

Detail: [the record's limitations](milestone_results_v2.md#8-limitations).

## 11. Where every number comes from

**Every number of this report is computed by a script from a committed file.**

- **The script** is `scripts/v2_final_report.py`. The text it fills is
  [`final_report_v2.source.md`](final_report_v2.source.md), and
  [`configs/v2/final_report.yaml`](../../configs/v2/final_report.yaml) says for each number the
  file, the row and the column, or the formula.
- **Every number, one by one**: [`final_report_v2.numbers.csv`](final_report_v2.numbers.csv) holds
  its value at full precision, where it was taken from and where it is shown.
- **What a figure was drawn from**: [`figures/figure_inputs.csv`](figures/figure_inputs.csv).
- **A test computes all of them again** and fails when a table and the report disagree, when a
  number is typed by hand, or when a figure is older than its numbers.
- **The files**:

| File | What it holds | Numbers | Shown in |
|---|---|---|---|
| `results/v2_s1_m0/bigquery_checks.csv` | the number of articles, customers and purchase lines | 4 | section 1, section 2, section 8, figure 1, figure 11 |
| `configs/preprocess.yaml` | the first day of the data | 1 | section 2 |
| `configs/fold_manifest.yaml` | the first and last day of every week | 14 | section 1, section 2, section 7, figure 1, figure 2, figure 9 |
| `configs/selection_rule.yaml` | the rule that every choice between two options follows | 3 | section 2, section 4, section 5, section 6, figure 2, figure 3, figure 4, figure 7, figure 9 |
| `configs/v2/final_eval.yaml` | the metric, the readings and the predictions of the test weeks, fixed before them | 6 | section 1, section 3, section 6, section 7, figure 1, figure 10 |
| `configs/v2/kaggle.yaml` | the Kaggle week, its two submissions, the readings and predictions fixed before them | 8 | section 2, section 7, figure 2, figure 9, figure 10 |
| `configs/v2/recall.lock.yaml` | the locked channels, and how many candidates each gives at each length of the list | 21 | section 1, section 3, section 4, section 5, section 6, figure 1, figure 3, figure 5 |
| `configs/v2/prerank.lock.yaml` | the locked pre-ranker, its features, its depth and its cost | 22 | section 1, section 2, section 3, section 5, figure 1, figure 2, figure 5 |
| `configs/v2/rank.lock.yaml` | the locked rankers, their settings, their seeds on the validation weeks, their cost | 32 | section 1, section 2, section 3, section 6, section 7, figure 1, figure 6, figure 8, figure 9 |
| `configs/v2/ranking_columns.yaml` | every feature of the rankers with its group and definition | 1 | section 1, section 6 |
| `results/v2_s2_m3/channel_recall_at_k.csv` | each channel alone, by the number of candidates | 43 | section 1, section 4, figure 3 |
| `results/v2_s2_m3/ceiling_leave_one_out.csv` | the union with and without each channel, at an equal number of candidates | 16 | section 4, figure 4 |
| `results/v2_s2_m3/outside_lock.csv` | what each channel outside the union would add to it | 10 | section 2, section 4, figure 2 |
| `results/v2_s2_m3/single_vs_union.csv` | one channel, all but one, and all of them, at an equal number of candidates | 2 | section 4 |
| `results/v2_s2_m3/ceiling_reference.csv` | the union of v1's channels at v1's numbers of candidates | 2 | section 4 |
| `results/v2_s2_m1/r6_base_qualify.csv` | the options tried on the two-tower model's training | 3 | section 4 |
| `results/v2_s2_m1/r6_update_values.csv` | the options of its weekly update | 2 | section 4 |
| `results/v2_s2_m1/r6_chain_selection.csv` | v2's two-tower model against v1's | 1 | section 4 |
| `configs/v2/r6_search.yaml` | the settings of that search | 1 | section 4 |
| `configs/recall/r6_twotower.yaml` | the settings of v1's two-tower model | 1 | section 4 |
| `results/v2_s2_m2/r12_update_values.csv` | the options of the sequence model's weekly update | 2 | section 4 |
| `results/v2_s2_m2/r12_chain_values.csv` | the sequence model with its weekly update against the one never updated | 1 | section 4 |
| `results/v2_s3_m0/baselines.csv` | the untrained orders on the pre-ranking weeks | 3 | section 2, section 5, figure 2 |
| `results/v2_s3_m1/search_sums_final-lightgbm.csv` | the LightGBM pre-ranker that the rule chose | 2 | section 5 |
| `results/v2_s3_m1/search_sums_L7-linear.csv` | the linear model | 1 | section 5 |
| `results/v2_s3_m1/search_sums_C1-seed4*.csv` | the small neural network, three training seeds | 5 | section 5 |
| `results/v2_s3_m1/search_sums_added-A.csv` | the LightGBM pre-ranker that was locked | 2 | section 5 |
| `results/v2_s3_m1/search_timing_L7-final.csv` | the computed cost of the rule's pre-ranker | 2 | section 5 |
| `results/v2_s3_m1/search_timing_L7-linear.csv` | the computed cost of the linear model | 1 | section 5 |
| `results/v2_s3_m1/search_timing_C1-seed42.csv` | the computed cost of the small neural network | 2 | section 5 |
| `results/v2_s3_m1/search_timing_added-A.csv` | the computed cost of the locked pre-ranker at the deepest list | 1 | section 5 |
| `results/v2_s4_m1/final_comparison_final.csv` | v1 and v2's first LightGBM rankers on the validation weeks | 11 | section 6, section 7, figure 6, figure 7, figure 9 |
| `results/v2_s4_m0/baselines_labels.csv` | the untrained orders and the upper bound on the validation weeks | 1 | section 2 |
| `results/v2_s4_m0/panel_report_m0-panels.csv` | how many purchases the candidates and the kept ones hold, validation weeks | 1 | section 5 |
| `results/v2_s4_m1/search_decisions_final.csv` | the options tried on the LightGBM ranker, each with its decision | 19 | section 6, figure 6, figure 7 |
| `results/v2_s4_m3/search_sums_diag-f012.csv` | the LightGBM ranker with the pre-ranker's score as a feature | 2 | section 6 |
| `configs/v2/ranking_dcnv2.yaml` | the first settings of DCNv2 | 1 | section 6 |
| `results/v2_s4_m2/dcn_search_decisions_blends.csv` | the options tried on DCNv2, each the mean of three training seeds | 15 | section 6 |
| `results/v2_s4_m2/dcn_search_sums_*-*.csv` | every training of those options, one seed at a time | 0 | figure 8 |
| `results/v2_s4_m3/dcn_search_sums_*-*.csv` | the locked DCNv2 with item embeddings and with attention, one seed at a time | 0 | figure 8 |
| `results/v2_s4_m2/dcn_sums_ref-V*.csv` | DCNv2 at its first settings, three training seeds | 5 | section 6, figure 8 |
| `results/v2_s4_m3/final_overlap_arms.csv` | how many articles the lists of two rankers share | 4 | section 6 |
| `results/v2_s5_m0/t_table.csv` | the test weeks without any label, customers and candidates per week | 16 | section 1, section 2, section 3, section 7, section 8, figure 1, figure 2 |
| `results/v2_s5_m1/s5m1-eval/final_eval_t.csv` | the one evaluation of the test weeks, every order and stage by week | 66 | section 1, section 2, section 3, section 5, section 7, figure 1, figure 9, figure 10 |
| `results/v2_s5_m1/s5m1-eval/final_eval_t_verdicts.csv` | the readings of that evaluation, made by the plan fixed before | 2 | section 7, figure 10 |
| `results/v2_s5_m4/kaggle_verdict.csv` | the Kaggle scores and the readings fixed before them | 9 | section 1, section 7, figure 9, figure 10 |
| `results/v2_s5_m4/kaggle_position.csv` | where each Private score would stand on the recorded final leaderboard | 4 | section 1, section 7 |
| `configs/v2/depth_followup.yaml` | the plan of the deeper list and what was expected of it, fixed before | 10 | section 7, figure 10 |
| `results/v2_s5_m3/s5m3-depth/depth_readings_eval-V.csv` | the deeper candidate list on the validation weeks | 5 | section 7, figure 10 |
| `results/v2_s5_m3/s5m3-depth/depth_readings_eval-T.csv` | the deeper candidate list on the test weeks | 5 | section 1, section 7, figure 10 |
| `results/v2_s5_m3/s5m3-depth/depth_values_eval-T.csv` | every measure of the deeper list on the test weeks | 5 | section 1, section 7 |
| `results/v2_s5_m3/depth_costs.csv` | the computed cost of the deeper list | 3 | section 7 |
| `configs/v2/tick.yaml` | the weekly pipeline, its shards, its limits | 8 | section 8, figure 11 |
| `results/v2_s6_m2/jobs.csv` | every task of the two ticks for all customers, with its times and computed cost | 9 | section 1, section 8, section 9, figure 11 |
| `results/v2_s6_m2/job_plan.csv` | what the two ticks were planned to take and cost | 1 | section 8, section 9 |
| `results/v2_s6_m2/state_records/s6m2-pipeline/results/acceptance_full-t4.csv` | the first weekly run for all customers against the final test | 2 | section 8 |
| `results/v2_s6_m2/state_records/s6m2-pipeline/results/acceptance_full-k2.csv` | the second tick against the run behind the Kaggle files | 2 | section 8 |
| `results/v2_s6_m2/state_records/s6m2-pipeline/releases/2020-09-23-a1/manifest.json` | the manifest of the release that serves now | 1 | section 8 |
| `results/v2_s6_m5/state_records/s6m5-smoke/results/release_checks.csv` | the checks a release must pass, as the last code makes them | 1 | section 8 |
| `results/v2_s6_m3/state_records/s6m3-move/results/move_timing.csv` | the step that did not fit, timed again at full size after its rewrite | 3 | section 8 |
| `results/v2_s6_m3/state_records/s6m3-r12/results/repeats_spread.csv` | three trainings of the sequence model's update, scored on one validation week | 1 | section 8 |
| `results/v2_s6_m3/state_records/s6m3-r12/results/repeats_decision.csv` | the update made repeatable, and what that costs | 1 | section 8 |
| `results/v2_s6_m3/state_records/s6m3-smoke2/results/acceptance_repeat-k.csv` | one week trained twice after that change | 1 | section 8 |
| `configs/v2/score_source_limits.yaml` | the limits of the score sources' signals | 2 | section 8 |
| `results/v2_s6_m3/state_records/s6m3-history/results/history_gains.csv` | the share of each score source in the gain of the models | 2 | section 8 |
| `results/v2_s6_m5/service_check.csv` | the live service's answers against the release | 1 | section 8 |
| `results/v2_s6_m4/policies_2026-12-23.csv` | the alert policies | 1 | section 8 |
| `results/v2_s6_m4/alerts_*.csv` | every alert line of the drills and the incident it opened | 4 | section 8 |
| `results/v2_s6_m*/acceptance_s6m*-drill-*.csv` | what each drill had to show, and what it showed | 41 | section 8 |
| `results/v2_s6_m4/reached_s6m4-drill-5-r3.csv` | the questions to the service while the release was changed | 1 | section 1, section 8 |
| `configs/v2/drills.yaml` | the drills and their rules, fixed before they ran | 1 | section 8 |
| `results/v2_s6_m5/stop_costs.csv` | what a wrong checkpoint costs, by where it is found | 2 | section 8 |
| `results/v2_s7_m0/lists.csv` | how many objects were kept and deleted | 2 | section 8 |
| `results/v2_s7_m0/image_lists.csv` | how many images were kept and deleted | 2 | section 8 |
| `results/v2_s6_m5/bucket_states.csv` | the bucket before the clean-up | 2 | section 8, section 9 |
| `results/v2_s7_m0/storage_after.csv` | the storage after the clean-up | 2 | section 8, section 9 |
| `results/v2_s7_m0/registry_stored_size.csv` | the image registry's stored size, each time it was read | 2 | section 9 |
| `results/v2_s1_m*/jobs.csv` | every job of the set-up | 11 | section 1, section 9, figure 12, head |
| `results/v2_s2_m*/jobs.csv` | every job of recall | 10 | section 1, section 9, figure 12 |
| `results/v2_s3_m*/jobs.csv` | every job of pre-ranking | 10 | section 1, section 9, figure 12 |
| `results/v2_s4_m*/jobs.csv` | every job of ranking | 11 | section 1, section 9, figure 12 |
| `results/v2_s5_m*/jobs.csv` | every job of the final test and Kaggle | 11 | section 1, section 9, figure 12 |
| `results/v2_s6_m*/jobs.csv` | every job of MLOps | 12 | section 1, section 9, figure 12 |
| `results/v2_s7_m*/jobs.csv` | every job of the clean-up | 8 | section 1, section 9, figure 12, head |
| `results/v2_s4_m*/job_plan*.csv` | the job plans of ranking, each written before its first job | 2 | section 9 |
| `results/v2_s5_m*/job_plan*.csv` | the job plans of the final test and Kaggle | 6 | section 9 |
| `results/v2_s6_m*/job_plan*.csv` | the job plans of MLOps | 4 | section 9 |
| `results/v2_s5_m4/billing_compare.csv` | the bill of every stage before MLOps, against the computed cost | 17 | section 1, section 9, figure 12 |
| `results/v2_s6_m5/billing_compare.csv` | the bill of MLOps, against the computed cost | 17 | section 1, section 9, figure 12 |

- **How each kind of number is written**:

| What is written | Its form | For example |
|---|---|---|
| MAP@12 | six decimals | 0.032724 |
| a Kaggle score | five decimals, as Kaggle gives it | 0.03714 |
| a relative change | percent, two decimals, with its sign | +4.06% |
| a spread | percent, two decimals, no sign | 1.58% |
| a share of the purchases found (recall) | percent, two decimals, no sign | 15.20% |
| a difference of two such shares | points, two decimals, with its sign | +1.32 points |
| a limit or a setting in percent | as short as its config writes it | 1% |
| any other share | percent, one decimal | 71.4% |
| a count | whole, with separators | 105,542 |
| a small count in a sentence | a word | three |
| candidates per customer | whole | 784 |
| a ratio, or an average count | two decimals | 0.27 |
| a cost of a stage, a run or a bill | USD, two decimals | 4.14 |
| a cost of one job or of one model a week | USD, three decimals | 0.090 |
| a size | GiB, one decimal | 73.7 |
| machine time | hours, one decimal | 3.1 |
| a wait | seconds, one decimal | 42.2 |
| a run time under an hour | minutes, one decimal | 7.1 |
| a longer run time | hours and minutes | 2 h 9 min |
| a setting | as its config writes it | 0.8 |

- **The names in the records**, for a reader who looks something up there:

| This report says | The records say |
|---|---|
| recall, pre-ranking, validation and test weeks | D1 to D4, F1 to F4, V1 to V4, T1 to T4 |
| the Kaggle week | K |
| the locked pre-ranker | run A, `m2-depth800-A` |
| the LightGBM ranker | `S2-f1` at its locked number of trees |
| DCNv2 as it was locked | C, `C-combined` |
| the features from recall channels | the group F1 (`f1`) |
| a weekly run; its two halves | a tick; close and open |
| a group of customers | a shard |
| set-up, recall, pre-ranking, ranking, final test, MLOps, clean-up | the project's stages, in this order |

## For the review: the list of the figures

| Figure | Its finding | Its chart | Its tables | State |
|---|---|---|---|---|
| 1 | Three stages cut 105,542 articles to 12 for each customer, and the first one loses about half of next week's purchases | A flow diagram with the length of the list and the share of purchases it still holds. | `configs/v2/recall.lock.yaml`, `configs/v2/prerank.lock.yaml`, `configs/v2/rank.lock.yaml`, `v2_s1_m0/bigquery_checks.csv`, `v2_s5_m0/t_table.csv`, `configs/v2/final_eval.yaml`, `v2_s5_m1/s5m1-eval/final_eval_t.csv` | drawn: `figures/system.png` |
| 2 | Each stage was chosen on four weeks of its own, and the test weeks come after all of them | A strip with one box per week, coloured by what the week was used for. | `configs/fold_manifest.yaml`, `configs/v2/kaggle.yaml`, `v2_s2_m3/outside_lock.csv`, `v2_s3_m0/baselines.csv`, `v2_s5_m0/t_table.csv` | planned |
| 3 | Alone, the two neural models find more than half of next week's purchases within 1,500 candidates; no other channel does | A dot plot, one row per channel, with a dot for each length of the list. | `v2_s2_m3/channel_recall_at_k.csv`, `configs/v2/recall.lock.yaml` | drawn: `figures/channels_alone.png` |
| 4 | Only the two-tower model is worth more than 1% of the union; the channel for new articles pays on new articles | Bars from zero, one row per channel that ever won a place, at the served and at the longest list. | `v2_s2_m3/ceiling_leave_one_out.csv` | planned |
| 5 | From 800 to 1,500 candidates the list gains purchases (+12.96 points), but the 300 that are kept hardly do (+0.21 points) | Two lines over the length of the list, with the computed cost of each length below. | `configs/v2/prerank.lock.yaml` | planned |
| 6 | From v1 to v2 in small steps, +6.13% on the validation weeks; the largest one is the features from recall channels | A ladder of dots, one per step, each with its score and its change against the step before. | `v2_s4_m1/final_comparison_final.csv`, `v2_s4_m1/search_decisions_final.csv`, `configs/v2/rank.lock.yaml` | planned |
| 7 | Of fifteen options for the LightGBM ranker, one passed the rule | One dot per option on the change of MAP@12, with the rule's margin as a line. | `v2_s4_m1/search_decisions_final.csv` | planned |
| 8 | DCNv2 stays below LightGBM in every form and with every seed that we trained | One dot per training seed, one row per form of DCNv2, with the range of LightGBM's seeds as a band. | `configs/v2/rank.lock.yaml`, `v2_s4_m2/dcn_sums_ref-V*.csv`, `v2_s4_m2/dcn_search_sums_*-*.csv`, `v2_s4_m3/dcn_search_sums_*-*.csv` | planned |
| 9 | v2 is ahead of v1 in every test week, and most of the gain is there with LightGBM alone | Bars from zero, the relative change against v1, with the scores in a table below. | `configs/v2/rank.lock.yaml`, `v2_s4_m1/final_comparison_final.csv`, `v2_s5_m1/s5m1-eval/final_eval_t.csv`, `v2_s5_m4/kaggle_verdict.csv`, `configs/selection_rule.yaml`, `configs/fold_manifest.yaml`, `configs/v2/kaggle.yaml` | drawn: `figures/test_weeks.png` |
| 10 | Of eight ranges written down before the results, five came true | One row per expectation, the range as a bar and what came out as a dot. | `configs/v2/final_eval.yaml`, `configs/v2/kaggle.yaml`, `configs/v2/depth_followup.yaml`, `v2_s5_m1/s5m1-eval/final_eval_t.csv`, `v2_s5_m4/kaggle_verdict.csv`, `v2_s5_m3/s5m3-depth/depth_readings_eval-V.csv`, `v2_s5_m3/s5m3-depth/depth_readings_eval-T.csv` | planned |
| 11 | A weekly run for every customer takes 2 h 9 min, and 90.5% of its machine time scores the customers | A Gantt chart of the run's 48 tasks, from the start of the run in minutes. | `v2_s6_m2/jobs.csv` | planned |
| 12 | All of v2 took 86.23 USD of machine time; the bills of the same days come out at +7.74% against it | Bars from zero, one per stage, with the two bills beside what they cover. | `v2_s1_m*/jobs.csv`, `v2_s2_m*/jobs.csv`, `v2_s3_m*/jobs.csv`, `v2_s4_m*/jobs.csv`, `v2_s5_m*/jobs.csv`, `v2_s6_m*/jobs.csv`, `v2_s7_m*/jobs.csv`, `v2_s5_m4/billing_compare.csv`, `v2_s6_m5/billing_compare.csv` | planned |
