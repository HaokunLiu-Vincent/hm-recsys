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
- **When**: the cloud work ran from {{day_started}} to {{day_finished}}.

## 1. Summary

**v2 recommends better than v1 in every week it was tested on, and it runs as one weekly pipeline
for every customer.**

- **The task**: for each of H&M's {{customers}} customers, name the {{top_k}} articles, of
  {{articles}}, that they will most likely buy in the coming week.
- **v1** is the first version of this project: recall channels and one LightGBM ranker. **v2** is
  a cascade of three stages, each chosen on weeks of its own.

{{figure:system}}

| | v1 | v2 with LightGBM alone | v2 as served: a blend with DCNv2 |
|---|---|---|---|
| MAP@12, the {{test_week_count}} test weeks | {{map_v1_test}} | {{map_lightgbm_test}} | **{{map_blend_test}}** |
| against v1 | | {{gain_lightgbm_test}} | **{{gain_blend_test}}** |
| Kaggle, private score, one later week | {{kaggle_v1}} | {{kaggle_lightgbm}} | **{{kaggle_blend}}** |
| against v1 | | {{gain_lightgbm_kaggle}} | **{{gain_blend_kaggle}}** |
| where the score would stand among {{teams}} recorded final scores | {{position_v1}} | {{position_lightgbm}} | {{position_blend}} |
| rankers trained and one week scored, computed USD | | {{cost_lightgbm_week}} | {{cost_blend_week}} |

What we found:

- **v2 is ahead of v1 in every test week and on the Kaggle week.** On the Kaggle week, which
  nobody had looked at, the gain is about half of that on the test weeks:
  {{gain_blend_kaggle}} against {{gain_blend_test}}.
- **Most of the gain is there with LightGBM alone** ({{gain_lightgbm_test}} on the test weeks,
  {{gain_lightgbm_kaggle}} on Kaggle). It comes from the cascade and from {{recall_features}}
  features that recall channels bring.
- **The second ranker adds little and costs much**: {{second_test}} on the test weeks and
  {{second_kaggle}} on Kaggle, at {{cost_ratio}} times the rankers' cost. A first deployment would
  run LightGBM alone.
- **One neural model does most of recall.** The two-tower model alone finds {{recall_r6_last}} of
  the purchases within {{k_last}} candidates; all {{channels_locked}} locked channels together find
  {{union_recall_d1500}}.
- **A longer candidate list did not help.** From {{depth_served}} to {{depth_deep}} candidates, the
  share of the purchases in the list changes by {{union_more_test}} and MAP@12 by
  {{depth_change_test}}.
- **One weekly run serves every customer** in {{tick_seconds}} for {{tick_usd}} USD. A week that
  fails a check is not published. While a release was rolled back, none of {{questions}} requests
  failed.
- **What all of it cost**: {{jobs_all}} cloud jobs and {{usd_all}} USD of computed machine time.
  The bills of the same days differ from their computed cost by {{billed_more}}.
- **What it does not show**: whether customers buy more. Everything here is measured on past
  purchases.

Detail: [the record's summary](milestone_results_v2.md#1-summary).

## 2. The problem and the protocol

**Every choice was made on weeks before the test weeks. The test weeks were opened once, after
everything was locked.**

- **The data**: {{purchases}} purchase lines of {{customers}} customers, from {{day_data_first}} to
  {{day_data_last}}, with a picture and a description of most of the {{articles}} articles.
- **The measure is MAP@12.** A list scores more, the higher the bought articles stand in it. The
  mean is over customer-weeks: every customer who buys in a week counts once, also with no hit.
- **How high it can go**: a perfect order of the served candidates would reach
  {{map_upper_bound_test}} on the test weeks; the served system reaches {{map_blend_test}}. The
  level is low because a customer buys a few articles out of {{articles}}, so this report compares
  systems by their relative change.

{{figure:weeks}}

| Weeks | From | To | Customer-weeks | What they were used for |
|---|---|---|---|---|
| Recall weeks | {{day_recall_first}} | {{day_recall_last}} | {{customers_recall}} | choosing the recall channels |
| Pre-ranking weeks | {{day_prerank_first}} | {{day_prerank_last}} | {{customers_prerank}} | choosing the pre-ranker and the length of its list |
| Validation weeks | {{day_val_first}} | {{day_val_last}} | {{customers_val}} | choosing the two rankers and their blend |
| Test weeks | {{day_test_first}} | {{day_test_last}} | {{customers_test}} | one evaluation, at the end |
| The Kaggle week | {{day_kaggle}} | {{day_kaggle_last}} | known to Kaggle only | two late submissions |

- **What keeps the answers out**:
  - Everything computed for a week uses purchases before its first day only. A test adds poisoned
    purchases on and after that day to every channel and every feature, and nothing may change.
  - A model that predicts a week learns from the {{window_weeks}} weeks before it. Their candidates
    are the ones made at the time, never made again with a newer model.
  - A few modules can read a week's answers. Each refuses the weeks it is not for, and writes down
    the read before it happens.
  - Customer fields that hold a value of the day of the export are not used.
- **The rule that selects**: an option replaces the current choice only if it is at least
  {{min_improvement}} better over the {{rule_weeks}} weeks together and better in at least
  {{min_weeks}} of them. Where training seeds matter, the margin is at least their spread. The rule
  and the options were committed before the first result.
- **Where a person chose after seeing results of the selection weeks**: the pre-ranker, the number
  of trees of the LightGBM ranker, and the DCNv2 of the blend, among {{blend_candidates}} whose
  blends had been reported. This report says so at each place.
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
| Recall | {{channels_served}} channels | {{candidates_test}} | {{recall_union_test}} |
| Pre-ranking | LightGBM, {{prerank_features}} features, {{prerank_trees}} trees | {{cut_served}} | {{recall_panel_test}} |
| Ranking | LightGBM, {{ranker_features}} features, {{ranker_trees}} trees, blended with DCNv2, {{dcn_parameters}} parameters | {{top_k}} | |

- **Recall proposes.** Each channel names articles for the customer, and an article that several
  name counts once. The two-tower model has up to {{places_r6}} places, repurchase and the same
  product in another colour {{places_r2}} each, matrix factorisation and new articles
  {{places_r5}} each.
- **The pre-ranker cuts.** It is a small LightGBM with a ranking loss on features that are cheap
  for every candidate: lookups and dot products.
- **Two rankers order what is left**, on the same {{ranker_features}} features: LightGBM with a
  ranking loss, and DCNv2, a neural network with {{dcn_cross_layers}} cross layers and a deep
  branch. Each model's scores are standardised per customer, and the blend is their plain mean.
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
| Two-tower model | updated for {{epochs_two_tower}} epochs on the week that just closed |
| Sequence model, for one feature | updated for {{epochs_sequence}} epoch on that week |
| Matrix factorisation, co-purchase counts | fitted again on recent purchases |
| Repurchase, same product, new articles, popularity, trending | computed again |
| Pre-ranker, LightGBM ranker, DCNv2 | trained again from nothing on the last {{window_weeks}} weeks |
| Settings, features, places | fixed by the locks |

Detail: the locks [of recall](../../configs/v2/recall.lock.yaml),
[of the pre-ranker](../../configs/v2/prerank.lock.yaml) and
[of the rankers](../../configs/v2/rank.lock.yaml).

## 4. Recall

**One neural model finds most of what can be found. The other channels add little to it, except on
new articles.**

- **We tried {{channels_tried}} channels.** Each is one way to name articles for a customer:

| Channel | What it proposes | Its part in v2 | In the records |
|---|---|---|---|
| Two-tower model | the articles whose vector is closest to the customer's; the customer's comes from their last {{history_two_tower}} purchases and their age group | candidates | R6 |
| Repurchase | what the customer bought before | candidates | R2 |
| Same product, other colour | the other colours of a product the customer bought | candidates | R3 |
| Matrix factorisation (WALS) | the articles closest to the customer in a space fitted on who bought what | candidates | R5 |
| New articles | articles first sold in the last {{new_days}} days, in the order of the two-tower model | candidates | R7 |
| Popularity | the best sellers of the customer's age group | candidates in a longer list only; its rank and scores are features | R1 |
| Co-purchase | what the buyers of the customer's articles also bought | no candidates; its score is a feature | R4 |
| Sequence model (GRU4Rec) | what a recurrent network expects next after the customer's last {{history_sequence}} purchases | no candidates; its score is a feature | R12 |
| Trending | the articles whose sales grew most in {{momentum_days}} days | no candidates; the growth is a feature | R11 |
| Popularity by department | the best sellers of the departments the customer buys from | left out | R8 |
| Next purchases | what others bought within {{transition_days}} days after an article of the customer | left out | R10 |
| Picture and text | articles that look and read like the customer's purchases | left out | R9 |

{{figure:channels_alone}}

- **Alone**, the two-tower model finds {{recall_r6_last}} of the purchases with {{k_last}}
  candidates, the sequence model {{recall_r12_last}}, popularity {{recall_r1_last}}. With
  {{k_first}} candidates it is {{recall_r6_at100}}, {{recall_r12_at100}} and
  {{recall_r1_at100}}.
- **How the places were given**: {{outside_places}} at a time, each time to the channel that finds
  most new purchases per new candidate. An article that another channel already names costs
  nothing.
- **Together**, the {{channels_locked}} locked channels find {{union_recall_d1500}} with
  {{union_candidates_d1500}} candidates, and {{union_recall_d800}} with {{union_candidates_d800}},
  the length that is served. v1's channels found {{v1_union_recall}} with {{v1_union_candidates}}.
- **All {{channels_tried}} together would find hardly more**: {{union_all_recall}} in the longest
  list. Without the two-tower model, all the others find {{union_without_two_tower}}, less than it
  finds alone.

{{figure:union_gain}}

- **What each is worth, at an equal number of candidates**: the two-tower model changes what the
  union finds by {{worth_r6_d800}} in the served list and by {{worth_r6_d1500}} in the longest. No
  other channel reaches the {{min_improvement}} of the rule on all purchases. The channel for new
  articles does on purchases of new articles: {{worth_new_d800}} and {{worth_new_d1500}}.
- **The places are not the best possible ones**: they were given step by step, for the longest
  list. In the served one, matrix factorisation ({{worth_r5_d800}}), repurchase
  ({{worth_r2_d800}}) and new articles ({{worth_r7_d800}}) cost the union a little on all purchases.
- **Why several channels at all**: in the served list, together they find hardly more than the
  two-tower model alone with as many candidates ({{union_over_two_tower}}). On new articles they
  find {{union_new}} against its {{two_tower_new}}.
- **Why {{channels_locked}} were locked**: a channel is left out when the others already find what
  it finds, not because it is weak. Popularity by department, next purchases, picture and text, and
  trending never won a place: each adds less per hundred new candidates ({{outside_r8_gain}},
  {{outside_r10_gain}}, {{outside_r9_gain}}, {{outside_r11_gain}}) than the last places of the
  two-tower model ({{two_tower_last_gain}}). The same holds for co-purchase ({{outside_r4_gain}}).
- **Why two became sources of features**: of the sequence model's first {{outside_places}}
  articles, only {{outside_r12_rows}} per customer are new to the union. They are good ones
  ({{outside_r12_gain}} per hundred), but too few to add candidates. Its score still says something
  about the candidates that others name, and so does the co-purchase score. The lock decides which
  pairs are candidates, not which scores describe them.
- **What made the two-tower model better than v1's** ({{two_tower_against_v1}} on what it adds to
  the other channels): {{history_two_tower}} past purchases instead of {{history_two_tower_v1}}
  ({{two_tower_history}}), and a weekly update with a higher learning rate ({{two_tower_update}}).
  It needs the update: without any, {{two_tower_no_update}}.
- **What did not help it**: another temperature in its loss, longer vectors, larger batches and a
  whole year of training purchases each changed it by {{two_tower_other_best}} to
  {{two_tower_other_worst}}.
- **Where our rule chose wrongly**: the sequence model was better without its weekly update
  ({{sequence_no_update}} against {{sequence_update}}, both compared with the first update we
  tried). The plan, written before, let "no update" select nothing. So the system runs an updated
  model, and what it adds to the other channels is {{sequence_chain}} against the one never updated.
- **The limits of this stage**: the channels were selected on their own weeks only, by what each
  adds to the union at an equal number of candidates. That is a share of purchases found, not
  MAP@12. And a long list is partly best sellers: popularity alone finds {{recall_r1_last}}.

Detail: [recall in the record](milestone_results_v2.md#4-stage-2-recall).

## 5. Pre-ranking

**A small LightGBM is as good as a neural network here, at a fraction of the cost. A longer list
gives it more to find, and it finds hardly any of it.**

- **Its job**: cut the list to {{cut_served}} before the features get expensive. It is measured by
  the share of the purchases that are still among them (Recall@300).
- **The orders we compared**, on the longest list except where it says otherwise:

| Order | Recall@300 | Computed USD a week |
|---|---|---|
| The channels' ranks combined (RRF), untrained | {{prerank_rrf}} | |
| The two-tower score alone, untrained | {{prerank_two_tower}} | |
| A linear model | {{prerank_linear}} | {{cost_prerank_linear}} |
| A small neural network (COLD), the mean of three seeds | {{prerank_mlp}} | {{cost_prerank_mlp}} |
| LightGBM as the fixed rule chose it | {{prerank_rule}} | {{cost_prerank_rule}} |
| **LightGBM as it was locked** | **{{prerank_locked}}** | {{cost_prerank_locked_deep}} |
| the same, on the served list of {{depth_served}} | {{prerank_served}} | {{cost_prerank_locked}} |

- **The neural network and the first LightGBM tie**: they differ by less than the network's own
  seeds do ({{prerank_mlp_spread}}). The network costs {{cost_prerank_ratio}} times as much. It ran
  at its reference settings and was not tuned.

{{figure:depth}}

- **The length of the list**: we compared {{depths_compared}}. From {{depth_served}} to
  {{depth_deep}} candidates, the share of the purchases changes by {{held_more}} in the list and by
  {{kept_more}} in the {{cut_served}} that are kept. The second is {{kept_change}} in relative terms,
  below the {{min_improvement}} of the rule, so the shorter list was locked.
- **Two gates**: the pre-ranker must keep at least {{gate}} of its overall share on new articles
  and on customers without a purchase before. It keeps {{gate_new}} and {{gate_no_history}}.
- **On later weeks it holds**: of the purchases in its list it keeps {{prerank_retention}} on the
  weeks it was chosen on, {{retention_val}} on the validation weeks and {{retention_test}} on the
  test weeks.
- **Where our rule chose wrongly**: it rejected several options one by one, each better by less
  than {{min_improvement}}. Together they gave {{prerank_locked_gain}}. That run was added after
  the results, and a person chose it, so its value on these weeks is a little too good.

Detail: [pre-ranking in the record](milestone_results_v2.md#5-stage-3-pre-ranking).

## 6. Ranking

**A few small steps made the gain. Most ideas did not help, and DCNv2 stayed below LightGBM in
every form we trained.**

{{figure:steps}}

| Step | MAP@12, validation weeks | Change |
|---|---|---|
| v1 | {{map_v1_val}} | |
| v2's candidates, with v1's settings and kinds of features | {{map_first_val}} | {{step_candidates}} |
| {{recall_features}} features from recall channels | {{map_features_val}} | {{step_features}} |
| {{ranker_trees}} trees instead of {{trees_by_rule}} | {{map_lightgbm_val}} | {{step_trees}} |
| the blend with DCNv2 (the mean of three seeds) | {{map_blend_val}} | {{step_blend}} |
| all steps | | **{{gain_blend_val}}** |

- **The {{recall_features}} features** are the largest step: the sequence score, the co-purchase
  score, the growth of the last {{momentum_days}} days, and the rank and score of the channel for new
  articles.
- **Up to there the fixed rules chose** ({{gain_by_rule_val}} against v1). The last two steps rest on
  two choices that a person made after the results: the number of trees, and which DCNv2 goes into
  the blend.

{{figure:options}}

- **Of {{options_tried}} options for LightGBM, {{options_passed}} passed the rule**: those
  features.
  - All new features together, with the pre-ranker's score and two more pair scores, gave less
    ({{option_all_features}}) and were better in only {{option_all_features_weeks}} of
    {{rule_weeks}} weeks.
  - Learning rate, leaves, leaf size and the number of negatives moved it by less than
    {{min_improvement}} each, except two that lowered it: a fast learning rate
    ({{option_rate02}}) and every candidate as a negative ({{option_all_negatives}}).
  - The small gains put together gave {{option_combined}}.
- **The pre-ranker's score is no good feature**: alone it changes nothing
  ({{option_prerank_score}}), and on top of the locked features it lowers the value
  ({{prerank_score_change}}). Our runs do not say why.

{{figure:dcnv2}}

- **LightGBM against DCNv2**: with the same features and the settings we chose, LightGBM is slightly
  ahead. DCNv2 against it is {{dcnv2_against_lightgbm_val}}, the mean of three seeds each. Neither
  was tuned exhaustively.
- **What we tried on DCNv2** (each value the mean of three seeds):

| DCNv2 | MAP@12, validation weeks | Change | Against |
|---|---|---|---|
| at its first settings | {{map_dcn_first}} | | |
| {{dcn_epoch1_epochs}} epoch instead of {{dcn_first_epochs}} | {{dcn_epoch1}} | {{dcn_epoch1_change}} | the first settings |
| {{dcn_epoch3_epochs}} epochs instead of {{dcn_first_epochs}} | {{dcn_epoch3}} | {{dcn_epoch3_change}} | the first settings |
| half the learning rate | {{dcn_rate}} | {{dcn_rate_change}} | one epoch |
| without its cross layers | {{dcn_deep_only}} | {{dcn_deep_only_change}} | one epoch |
| with an embedding of the article's ID | {{dcn_item_id}} | {{dcn_item_id_change}} | one epoch |
| with that and attention over past purchases | {{dcn_attention}} | {{dcn_attention_change}} | one epoch |
| **{{dcn_epochs}} epochs at half the rate: locked** | **{{map_dcnv2_val}}** | {{dcn_final_change}} | one epoch |
| the locked one with the ID embedding | {{dcn_added_id}} | {{dcn_added_id_change}} | the locked one |
| the locked one with ID and attention | {{dcn_added_attention}} | {{dcn_added_attention_change}} | the locked one |

- **Item embeddings and attention did not change that**: the best DCNv2 we trained has neither, and
  it still trails. This says something about the one form of each that we tried, not about DCNv2.
- **The blend passed the rule fixed before**: {{step_blend}} against LightGBM alone, and higher in
  all {{blend_weeks}} validation weeks. We do not call it significant.
- **It can help because the two rankers differ**: their lists share {{shared_articles}} of
  {{top_k}} articles on average.
- **The noise between training seeds** is {{spread_lightgbm}} for LightGBM and {{spread_dcnv2}} for
  DCNv2 ({{spread_dcn_first}} at its first settings). Two single trainings of DCNv2 cannot settle a
  smaller difference.
- **Where our rules chose wrongly**: they let the cheaper of two close options win. Three times that
  was the one with the lower score, for almost no money saved: the shorter list, fewer trees, one
  epoch. A person overrode the last two. For the list, a later test found no difference in MAP@12
  (section 7).

Detail: [ranking in the record](milestone_results_v2.md#6-stage-4-ranking).

## 7. The test weeks and Kaggle

**v2 beat v1 in every test week and on the Kaggle week. What the second ranker adds became smaller
each time: {{step_blend}} on the validation weeks, {{second_test}} on the test weeks,
{{second_kaggle}} on Kaggle.**

{{figure:test_weeks}}

| MAP@12 | {{day_t1}} | {{day_t2}} | {{day_t3}} | {{day_t4}} | All test weeks | Against v1 |
|---|---|---|---|---|---|---|
| v1 | {{map_v1_t1}} | {{map_v1_t2}} | {{map_v1_t3}} | {{map_v1_t4}} | {{map_v1_test}} | |
| DCNv2 alone | {{map_dcnv2_t1}} | {{map_dcnv2_t2}} | {{map_dcnv2_t3}} | {{map_dcnv2_t4}} | {{map_dcnv2_test}} | {{gain_dcnv2_test}} |
| LightGBM alone | {{map_lightgbm_t1}} | {{map_lightgbm_t2}} | {{map_lightgbm_t3}} | {{map_lightgbm_t4}} | {{map_lightgbm_test}} | {{gain_lightgbm_test}} |
| **The blend, served** | {{map_blend_t1}} | {{map_blend_t2}} | {{map_blend_t3}} | {{map_blend_t4}} | **{{map_blend_test}}** | **{{gain_blend_test}}** |
| the blend against LightGBM alone | {{second_t1}} | {{second_t2}} | {{second_t3}} | {{second_t4}} | {{second_test}} | |

- **The test weeks are easier than the validation weeks**: v1's own score changes by
  {{v1_test_over_val}} between them. So only systems on the same weeks are compared.
- **Most of the gain is LightGBM's** ({{gain_lightgbm_test}} of {{gain_blend_test}}). DCNv2 alone
  against it: {{dcnv2_against_lightgbm_test}}.
- **Where v2 gains most: new articles.** {{share_new_test}} of the customer-weeks buy an article
  first sold at most {{new_article_days}} days before. On these purchases the change against v1 is
  {{gain_blend_test_new}} for the blend and {{gain_lightgbm_test_new}} for LightGBM alone.
- **Customers without a purchase before** are {{share_none_test}} of the customer-weeks. There it is
  {{gain_blend_test_none}} for the blend and {{gain_lightgbm_test_none}} for LightGBM alone.
- **The rankers are needed**: the pre-ranker's own order scores {{map_prerank_test}} on the test
  weeks, less than v1.

{{figure:predictions}}

- **What we expected**: {{expectations}} ranges were written down before the results, and
  {{expectations_held}} came true. LightGBM did better against v1 than expected
  ({{gain_lightgbm_test}}, expected {{expected_lightgbm_low}} to {{expected_lightgbm_high}}). The
  longer list did not help on new articles, where we expected {{expected_depth_test_new_low}} to
  {{expected_depth_test_new_high}}.
- **Two late submissions to Kaggle**, both declared before the run: the blend and LightGBM alone.
  - The blend scores {{kaggle_blend}}, {{gain_blend_kaggle}} against v1's {{kaggle_v1}}.
  - LightGBM alone scores {{kaggle_lightgbm}}. The blend against it is {{second_kaggle}}, and the
    plan had said that less than {{kaggle_apart}} cannot be told apart.
  - It is one week, with no interval around it. A late submission has no rank: the score would
    have stood at position {{position_blend}} of the {{teams}} recorded final scores.
- **One more question, asked after the test weeks were opened** and only reported: would the longer
  list have been better for LightGBM?
  - The share of the purchases changes by {{union_more_test}} in the list and by
    {{panel_more_test}} in what the pre-ranker keeps of it.
  - MAP@12 moves by {{depth_change_val}} on the validation weeks and {{depth_change_test}} on the
    test weeks, less than the spread between seeds ({{spread_lightgbm}}): no effect we can see.
  - {{beyond_test}} of the final articles come from the added candidates. The pre-ranking steps
    cost {{depth_usd_ratio}} times as much.

Detail: [the final test in the record](milestone_results_v2.md#7-stage-5-final-test-full-customer-run-and-kaggle-late-submission).

## 8. MLOps

**The locked system runs as one weekly pipeline for every customer. A week is published whole or
not at all. When we broke something on purpose, {{drill_rules_held}} of {{drill_rules_all}} rules
held.**

{{figure:tick}}

- **One run has two halves.** The first closes the week that just ended: it takes in the purchases,
  measures the lists that were served, updates the two neural recall models and keeps the training
  samples. The second opens the next week: it trains the pre-ranker and the two rankers, scores
  every customer, decides and publishes.
- **Its size**: {{tick_tasks}} tasks. The customers are cut into {{shards}} groups of
  {{shard_size}}, computed {{parallel_shards}} at a time. It took {{tick_seconds}} and
  {{tick_usd}} USD; the plan had said {{tick_plan_seconds}} and {{tick_plan_usd}} USD.
- **It gives the same lists as the final test.** The first run for every customer computed one of
  the test weeks again, from the purchases on. Of the {{customers_t4}} customers who bought in it,
  LightGBM's list is the same for {{same_lists_lightgbm}} and the blend's for {{same_lists_blend}}.
- **A release is one unit.** It names every file of a week by its hash, {{release_files}} of them:
  the models, what each was updated from, the settings, the lists. It must pass
  {{release_checks}} checks; if one fails, nothing is published and last week's lists stay.
- **Rollback moves one pointer**, and every part follows at once. While it was moved back and
  forward, {{questions}} questions were asked and none failed. The service followed after
  {{switch_first}} and {{switch_second}} seconds; it looks for a new release every
  {{poll_seconds}}.
- **If DCNv2 fails, every customer gets LightGBM's list**, never some one and some the other.
- **The service only looks up lists.** {{service_answers}} of its answers were compared with the
  release and are equal. Load was not tested.
- **The same week trained twice now gives the same lists.** Before, {{lists_changed}} of the
  customers got another list, because the sequence model's update on a GPU came out differently.
  A repeatable update takes {{update_time_ratio}} times as long, and {{repeat_same}} of
  {{customers_small}} lists are the same. The noise had moved MAP@12 by {{update_noise}} only.
- **Monitoring in layers**, for the scores that the rankers lean on but no channel's recall
  watches:
  - the update: did its loss, its vectors and their neighbours move as in earlier weeks;
  - the distribution: does the score look like last week's;
  - the strength, a week later: how well this score alone orders what was then bought;
  - the share of the rankers' gain: the sequence score makes {{sequence_gain_low}} to
    {{sequence_gain_high}} of the pre-ranker's.
- **Its limits** for {{signals}} signals were computed once from up to {{signal_weeks}} past weeks,
  by a formula fixed before. A raised signal writes an alert and stops nothing.
- **Alerts**: {{policies}} policies. In the drills {{alert_lines}} alert lines opened {{incidents}}
  incidents, {{incident_fastest}} to {{incident_slowest}} seconds after the line; the others came
  while one was open or closed.
- **The drills**: something was broken on purpose, each time in a copy, and judged by rules
  committed before the run.

| What we broke | What had to happen | What happened | Rules held |
|---|---|---|---|
| The new purchases arrive cut short | the run refuses the week | {{cut_lines}} lines, {{cut_share}} of a usual week: refused, nothing kept | {{drill_cut_input_held}} of {{drill_cut_input_all}} |
| DCNv2's training fails | LightGBM's list for everyone, and a release that says so | all {{degraded_answers}} answers checked came from LightGBM | {{drill_dcn_lost_held}} of {{drill_dcn_lost_all}} |
| DCNv2 fails for one group of customers | the same, never a mixture | the finished blends of the other groups were not served | {{drill_dcn_lost_one_shard_held}} of {{drill_dcn_lost_one_shard_all}} |
| One customer's list is one article short | the release is refused | refused by the one check made for it | {{drill_short_list_held}} of {{drill_short_list_all}} |
| One group was scored by last week's pre-ranker | the release is refused | refused by the one check made for it | {{drill_wrong_model_held}} of {{drill_wrong_model_all}} |
| One group's features come from another model than the release names | the release is refused | refused by the one check made for it | {{drill_wrong_vectors_held}} of {{drill_wrong_vectors_all}} |
| The release is moved back and forward under questions | no question fails | {{questions}} questions, none failed | {{drill_rollback_held}} of {{drill_rollback_all}} |
| One channel's recall is low for the third week | one alert, and nothing else | one alert | {{drill_quality_held}} of {{drill_quality_all}} |
| A published week is withdrawn | its models are made again, and are equal | equal in every tensor | {{drill_withdrawn_held}} of {{drill_withdrawn_all}} |
| A task is killed at its time limit | the next run does only what is missing | {{killed_files}} files equal the final test's | {{drill_killed_held}} of {{drill_killed_all}} |
| A run costs more than its worst case (made up) | one alert; the week is published | {{dear_usd}} USD against {{dear_worst}}: one alert | {{drill_dear_tick_held}} of {{drill_dear_tick_all}} |
| A sequence model that is a month old, and every record names it | a signal is raised | raised; {{stale_share}} of the lists were other ones | {{drill_stale_held}} of {{drill_stale_all}} |
| The same model, one week old | the run stops | stopped after {{behind_minutes}} minutes | {{drill_one_behind_held}} of {{drill_one_behind_all}} |

- **Two drills had to be made again**: the rollback passed on try {{tries_rollback}}, DCNv2's
  failure for one group on try {{tries_one_shard}}. The fault lay in the drill's own set-up each
  time.
- **What the stage found that we had not planned for**:
  - Tasks that ran side by side appended to one table, and one of them failed on it. Now every
    task writes a file of its own.
  - A time limit set from a small run was too short at full size. The step that collects training
    rows was planned at {{slow_planned}} minutes and was stopped after {{slow_killed}}. One resume
    of {{resume_seconds}} finished the week without computing a finished task again. Rewritten, the
    step reads its {{slow_gib}} GiB in {{slow_fixed}}.
  - The monitoring rules that need earlier weeks were not applied at all by the first code. Reading
    it showed that; the runs could not, because there were too few weeks.
  - A sequence model one to three weeks old raised no signal. Now every task asks a model file for
    the week it was trained on. Found by the task that updates it, a wrong file costs
    {{stop_early_usd}} USD at full size; found by the last check, {{stop_late_usd}}.
  - Two acceptance rules had to be corrected after a result. The rows that failed first stay
    recorded as failed.
- **At which scale each property was shown**:

| Shown for all {{customers}} customers | Shown on {{customers_small}} customers | Held by tests only |
|---|---|---|
| two weekly runs, from their schedule to a published release | a refused release; a release without DCNv2 | an update that learned nothing is not kept |
| a stopped week finished by one resume | a withdrawn week made again | a wrong file of the two-tower model stops the run |
| the checks of a release | the repeatable update; the same week trained twice | two attempts are never mixed in one release |
| a rollback under questions, on a copy | the signals that catch an old model; the check of its week | closing a week that was served without DCNv2 |
| the service's answers | the rewritten step inside a run; at full size it ran as a job of its own | |

- **The code changed after the two full runs**, and they were not run again: the later fixes were
  shown on {{customers_small}} customers only.
- **Designed and not built**: a weekly schedule in production, catching up after more than one
  missed week, a check that an update learned from the right week's rows, alerts on the service's
  errors and speed, a load test, online experiments.
- **The clean-up**: {{objects_deleted}} files and {{images_deleted}} images were deleted by lists
  agreed before, {{objects_kept}} files and {{images_kept}} images stay. The bucket went from
  {{bucket_before_gib}} to {{bucket_after_gib}} GiB. What stays: both releases with their models, a
  service that answers from the later one, the test weeks' predictions, the locked models, the
  inputs.

Detail: [MLOps in the record](milestone_results_v2.md#10-stage-6-mlops-for-v2),
[the design of the weekly run](mlops_v2.md#4-the-tick),
[what is designed and not built](mlops_v2.md#16-what-is-designed-and-not-built).

## 9. Cost

**All of v2 took {{usd_all}} USD of machine time. A weekly run for every customer costs
{{tick_usd}} USD.**

{{figure:cost}}

| Stage | Jobs | Hours without GPU | Hours with GPU | Computed USD |
|---|---|---|---|---|
| Cloud set-up, v1 measured again | {{jobs_s1}} | {{cpu_hours_s1}} | {{gpu_hours_s1}} | {{usd_s1}} |
| Recall | {{jobs_s2}} | {{cpu_hours_s2}} | {{gpu_hours_s2}} | {{usd_s2}} |
| Pre-ranking | {{jobs_s3}} | {{cpu_hours_s3}} | {{gpu_hours_s3}} | {{usd_s3}} |
| Ranking | {{jobs_s4}} | {{cpu_hours_s4}} | {{gpu_hours_s4}} | {{usd_s4}} |
| Final test and Kaggle | {{jobs_s5}} | {{cpu_hours_s5}} | {{gpu_hours_s5}} | {{usd_s5}} |
| MLOps, {{runs_s6}} pipeline runs among it | {{jobs_s6}} | {{cpu_hours_s6}} | {{gpu_hours_s6}} | {{usd_s6}} |
| Clean-up | {{jobs_s7}} | {{cpu_hours_s7}} | | {{usd_s7}} |
| **All** | **{{jobs_all}}** | **{{cpu_hours_all}}** | **{{gpu_hours_all}}** | **{{usd_all}}** |

- **A computed cost** is a job's run time at the list price of its machine. **A bill** is what was
  charged. The two bills:

| Bill | Computed USD | Billed USD | Of it never computed | Computed for GPUs, not billed |
|---|---|---|---|---|
| All stages before MLOps | {{computed_first}} | {{billed_first}} | {{billed_never_first}} | {{gpu_computed_first}} |
| MLOps | {{computed_second}} | {{billed_second}} | {{billed_never_second}} | {{gpu_computed_second}} |
| **Both** | **{{computed_all}}** | **{{billed_all}}** | **{{billed_never}}** | **{{gpu_computed}}** |

- **What we never computed**: {{billed_never}} USD, most of it storage of images
  ({{extra_registry}}) and files ({{extra_storage}}), reads and writes ({{extra_operations}}) and
  the jobs' disks ({{extra_disks}}).
- **What the bills never showed**: a row for the GPUs. Their computed {{gpu_computed}} USD could not
  be checked.
- **What the estimates got wrong**: where a plan was written before the first job, it was too high.
  Ranking cost {{against_plan_s4}} of its plan, the final test {{against_plan_s5}}, MLOps
  {{against_plan_s6}}. The one estimate that was far too low was of time, not money: the step
  planned at {{slow_planned}} minutes.
- **At rest**: the files cost {{bucket_before_usd}} USD a month before the clean-up and
  {{bucket_after_usd}} after it. The images went from {{registry_before_gib}} to
  {{registry_after_gib}} GiB.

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

{{sources}}

- **How each kind of number is written**:

{{forms}}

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

{{figures}}
