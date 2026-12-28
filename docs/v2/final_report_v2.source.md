# v2 of a fashion recommender: the final report

This report is for a reader who builds recommender systems and has seen nothing else of this
repository. It takes about half an hour.

- **What it covers**: the second version of the system, called v2. How each part of it was chosen,
  how good it is on weeks it was not chosen on, how it runs every week, and what it cost.
- **What it is not**: the record. That is [`milestone_results_v2.md`](milestone_results_v2.md).
  Every section here ends with the place where its detail lies.
- **Its numbers**: a script takes every one of them from a committed file. Section 11 says how, and
  shows how each kind of number is written.
- **When**: the jobs and the clean-up in the cloud ran from {{day_started}} to {{day_finished}}.

Contents: [summary](#1-summary) · [problem and protocol](#2-the-problem-and-the-protocol) ·
[the system](#3-the-system) · [recall](#4-recall) · [pre-ranking](#5-pre-ranking) ·
[ranking](#6-ranking) · [the test weeks and Kaggle](#7-the-test-weeks-and-kaggle) ·
[MLOps](#8-mlops) · [cost](#9-cost) · [limits and next steps](#10-limits-and-what-would-come-next) ·
[where every number comes from](#11-where-every-number-comes-from)

## 1. Summary

**v2 recommends better than v1 in every week it was tested on, and it has run as one weekly pipeline
for every customer, for two past weeks.**

The task comes from H&M's competition on Kaggle. For each of {{customers}} customers, name the
{{top_k}} articles, out of {{articles}}, that they are most likely to buy in the coming week.

v1 is the first version of this project: a set of recall channels with one LightGBM ranker behind
them. v2 is a cascade of three stages. Recall proposes articles, a small model cuts the list, and
two rankers order what is left. Each stage was chosen on weeks of its own.

{{figure:system}}

| | v1 | v2 with LightGBM alone | v2 as served: a blend with DCNv2 |
|---|---|---|---|
| MAP@12, the {{test_week_count}} test weeks | {{map_v1_test}} | {{map_lightgbm_test}} | **{{map_blend_test}}** |
| against v1 | | {{gain_lightgbm_test}} | **{{gain_blend_test}}** |
| Kaggle, private score, one later week | {{kaggle_v1}} | {{kaggle_lightgbm}} | **{{kaggle_blend}}** |
| against v1 | | {{gain_lightgbm_kaggle}} | **{{gain_blend_kaggle}}** |
| where the score would stand among the {{teams}} teams of the final leaderboard | {{position_v1}} | {{position_lightgbm}} | {{position_blend}} |
| rankers trained and the buyers of one week scored, computed USD | | {{cost_lightgbm_week}} | {{cost_blend_week}} |

<sub>v1's MAP@12 in this report is that of v1's locked system, measured again in v2's environment.
v1's own report has {{map_v1_recorded}} on the test weeks. Its Kaggle score is that of its own
submission. Every Kaggle score here is that of a late submission, which has no rank: the table says
where it would have stood.</sub>

What we found:

- **v2 is ahead of v1 in every test week and on the Kaggle week.** The test weeks had been looked at
  before, by v1. The purchases of the Kaggle week had never been seen, and there the gain is about
  half as large.
- **Most of the gain is there with LightGBM alone.** It comes from the cascade, and from
  {{recall_features}} features that recall channels bring to the ranker.
- **The second ranker costs much and adds little.** Against LightGBM alone, the blend stands at
  {{second_test}} on the test weeks. On the Kaggle week it is {{second_kaggle}}, which we cannot tell
  from nothing. Two rankers cost {{cost_ratio}} times as much as one, so a first deployment would run
  LightGBM alone.
- **One neural model does most of recall.** On the weeks that chose the channels, the two-tower model
  alone finds {{recall_r6_last}} of the purchases within {{k_last}} candidates. All
  {{channels_locked}} locked channels together find {{union_recall_d1500}}.
- **A longer candidate list did not help.** This was asked after the test weeks were opened, and the
  answer was only reported. On the test weeks, a list of {{depth_deep}} candidates instead of
  {{depth_served}} holds many more of the purchases ({{union_more_test}}). LightGBM's MAP@12 moves by
  {{depth_change_test}}, less than another training seed moved it on the validation weeks.
- **One weekly run serves every customer.** The first took {{tick_seconds}} and {{tick_usd}} USD. A
  week that fails a check is not published. When a release was rolled back, on a copy, none of
  {{questions}} requests failed.

**What it cost**: {{jobs_all}} jobs on Google Cloud cost {{usd_all}} USD by our own count, from run
times and list prices. Machine time was billed as computed. The bills also hold {{billed_never}} USD
that we never computed, most of it for storage. They show nothing for the GPUs, for which we had
computed {{gpu_computed}} USD.

**What it does not show**: whether customers would buy more. Everything here is measured on past
purchases.

Detail: [the record's summary](milestone_results_v2.md#1-summary).

## 2. The problem and the protocol

**Every selection was made on weeks before the test weeks. The test weeks were opened once, after
everything was locked.**

### The data and the measure

The data hold {{purchases}} purchase lines, from {{day_data_first}} to {{day_data_last}}. Every
article has a text that describes it, and almost every one a picture. About a customer, the system
uses the purchases and the age.

The measure is the competition's, MAP@12. A list scores more, the higher the bought articles stand
in it. Every customer who buys in a week counts once for that week, also when the list hits nothing.

The values are low, because a customer buys a few articles out of {{articles}}. Even a perfect order
of the {{cut_served}} articles that reach the rankers would score only {{map_upper_bound_test}} on
the test weeks, and the served system scores {{map_blend_test}}. So this report compares systems on
the same weeks, by their relative change.

### The weeks

{{figure:weeks}}

This report calls the weeks by what they were used for:

| Weeks | From | To | Customer-weeks | What they were used for |
|---|---|---|---|---|
| Recall weeks | {{day_recall_first}} | {{day_recall_last}} | {{customers_recall}} | choosing the recall channels |
| Pre-ranking weeks | {{day_prerank_first}} | {{day_prerank_last}} | {{customers_prerank}} | choosing the pre-ranker and the length of its list |
| Validation weeks | {{day_val_first}} | {{day_val_last}} | {{customers_val}} | choosing the two rankers and their blend |
| Test weeks | {{day_test_first}} | {{day_test_last}} | {{customers_test}} | one evaluation, at the end |
| The Kaggle week | {{day_kaggle}} | {{day_kaggle_last}} | known to Kaggle only | two late submissions |

### What keeps the answers out

A system that sees the week it predicts looks better than it is. This is how v2 keeps the answers
out:

- **Only the past.** Everything computed for a week uses purchases before its first day. A test adds
  false purchases on that day and after it, for every channel and every feature, and nothing may
  change.
- **Training rows as they were at the time.** The pre-ranker and the rankers learn from the
  {{window_weeks}} weeks before the week they predict. The candidates of those weeks are the ones made
  back then. They are never made again with a newer model.
- **Few doors to the answers.** Only a few modules can read what was bought in a week. Each refuses
  the weeks it is not for, and writes down every read before it happens.
- **Almost no fields from the future.** Some customer fields hold their value on the day of the
  export. The membership and newsletter fields are not used. The age is, and it can be off by a year
  or two. The descriptions of the articles are those of that day, too.

### The rule that selects

As a rule, an option replaces the current choice only if it is at least {{min_improvement}} better
over the {{rule_weeks}} weeks together, and better in at least {{min_weeks}} of them. The weekly
updates of the two neural recall models were judged on three weeks, and two of them had to be better.
The rule and the options were committed before the first result.

Where a training seed matters, more than one was trained. Then either the margin covers what the
seeds differ by, or the means of three seeds are compared. The LightGBM pre-rankers are the
exception: all of them learned from one draw of their training rows.

A person still decided some things after seeing results of the selection weeks:

- **in recall**, how the channels share the places was planned anew after a first result, and the
  settings of the trending channel were picked by hand;
- **in pre-ranking**, the locked model is a combination that was added after the search, and the
  small neural network was not tuned after its first result;
- **in ranking**, the number of trees, and the DCNv2 of the blend, which was picked among
  {{blend_candidates}} whose blends had been reported.

What was picked this way scores too well on its own weeks, by an unknown amount. The later weeks are
there to correct that.

### The locks and the one evaluation

Each of the three stages ended with a lock: one file with what was chosen and the hash of every
model. It was written once. Whatever comes after a lock reads it and changes nothing in it.

The test weeks were opened once, after the third lock. By then their predictions were computed and
frozen by their hashes. We had also written down what we expected, and how each result would be read.
Nothing was selected again afterwards.

Before that, the purchases of the first three test weeks were used only as history and to train the
models of the later ones. No result was computed from them.

The purchases of the test weeks were used again later, and nothing was chosen by them: to train the
models for the Kaggle week, for one added question (section 7), and to check the weekly run
(section 8).

**The test weeks are used data all the same.** v1 had been measured on them, and some design choices
of v2 come from that. Only the purchases of the Kaggle week had never been seen.

Detail: [the rules of the design](milestone_designs_v2.md#4-the-rules),
[the one evaluation](milestone_results_v2.md#72-v2-s5-m1-the-one-evaluation-of-t1t4).

## 3. The system

**Each stage sees fewer articles than the one before it, and looks at each more closely.**

| Stage | Model | Articles left per customer | Share of the week's purchases still among them |
|---|---|---|---|
| Recall | {{channels_served}} channels | {{candidates_test}} | {{recall_union_test}} |
| Pre-ranking | LightGBM, {{prerank_features}} features, {{prerank_trees}} trees | {{cut_served}} | {{recall_panel_test}} |
| Ranking | LightGBM, {{ranker_features}} features, {{ranker_trees}} trees, blended with DCNv2, {{dcn_parameters}} parameters | {{top_k}} | |

The last column is recall: for each customer, the share of the articles bought in the week that are
in the list, then the mean over the customers. The values are those of the test weeks.

### The stages

**Recall proposes.** Each channel is one way to name articles for a customer. An article that several
channels name counts once. The two-tower model has most of the places ({{see:system}}). The others go
to repurchase, the same product in another colour, matrix factorisation and new articles.

**The pre-ranker cuts.** It is a small LightGBM with a ranking loss. Its features are lookups and dot
products, cheap enough for every candidate.

**Two rankers order what is left.** Both read the same features. One is LightGBM with a ranking loss.
The other is DCNv2, a neural network: {{dcn_cross_layers}} cross layers multiply features with one
another, and a deep branch of ordinary layers runs beside them.

**The blend is a plain mean.** Each ranker's scores are first standardised over one customer's
articles. The {{top_k}} articles with the highest mean are served.

### What the features say

- **What the channels said**: the rank and the score that each gave, and how many named the article.
- **How close customer and article are**: dot products of learned vectors, purchases by the same
  people, likeness of picture and text.
- **The article**: its sales in the last weeks, its growth, its price and discount, its age.
- **The customer**: how much, how recently and at what prices they buy, and their age.
- **The two together**: how much the customer buys of this type, section and colour, and how well the
  price and the age of the usual buyer fit.

### What happens every week

| Part | Every week |
|---|---|
| Two-tower model | updated for {{epochs_two_tower}} epochs on the purchases of the week that just closed and as many older ones |
| Sequence model, for one feature | updated for {{epochs_sequence}} epoch, on rows chosen the same way |
| Matrix factorisation, co-purchase counts | fitted again on recent purchases |
| Repurchase, same product, new articles, popularity, trending | computed again |
| Pre-ranker, LightGBM ranker, DCNv2 | trained again from nothing on the last {{window_weeks}} weeks |
| Settings, features, places | fixed by the locks |

Detail: the locks [of recall](../../configs/v2/recall.lock.yaml),
[of the pre-ranker](../../configs/v2/prerank.lock.yaml) and
[of the rankers](../../configs/v2/rank.lock.yaml).

## 4. Recall

**One neural model finds most of what any of our channels finds. The others add little to it, except
on new articles.**

### The channels

We tried {{channels_tried}} channels:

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

### Each channel alone

Every value of this section was measured on the recall weeks.

{{figure:channels_alone}}

**Two neural models stand out.** Among their first {{k_first}} articles they find about twice as much
as popularity does ({{recall_r6_at100}} and {{recall_r12_at100}} against {{recall_r1_at100}}). Only in
the very shortest lists is matrix factorisation level with them.

In a long list popularity comes closer. So part of what any long list finds is simply best sellers.

### The channels together

Repurchase and same product got {{places_r2}} places each at the start, more than most customers
need. The other places were given out {{places_step}} at a time, each time to the channel that, for
each new candidate, raises the share of purchases found the most. An article that another channel
already names costs nothing.

{{figure:union_gain}}

**At these two lengths, only the two-tower model is worth more than the {{min_improvement}} of the
rule.** Without it, all the other channels together find {{union_without_two_tower}} in the longest
list, less than it finds alone ({{recall_r6_last}}). The rule was applied to the new channels only.
The one for new articles stayed because it pays on new articles.

**More of these channels would hardly help.** All {{channels_tried}} together find
{{union_all_recall}} in the longest list, and the {{channels_locked}} locked ones
{{union_recall_d1500}}, with {{union_candidates_d1500}} candidates per customer.

**Against v1 the gain is large, and part of it is the longer list.** v1's channels found
{{v1_union_recall}} of the purchases with {{v1_union_candidates}} candidates, and cut deeper, with
{{v1_deeper_candidates}}, they find {{v1_deeper_recall}}. v2's find {{union_recall_d800}} with
{{union_candidates_d800}}.

**Why several channels at all?** In the served list they find hardly more together than the two-tower
model would find alone with {{depth_served}} candidates ({{union_over_two_tower}}). Their use is
elsewhere:

- On new articles, first sold in the {{new_article_days}} days before the week, they find
  {{union_new}} of the purchases, against its {{two_tower_new}}.
- Repurchases are few but precise. Their own order scores {{own_map_r2}} MAP@12 on the recall weeks,
  the best of all channels. The two-tower model's own order scores {{own_map_r6}}.

**No channel with places does harm, but most of them add little.** Take one out, give its places to
the others, and a list of the same length finds less ({{see:union_gain}}). For matrix factorisation
the difference is next to nothing: {{worth_r5_d800}} at about the length of the served list. The
places were given step by step, and a step is never taken back, so another division may find a little
more.

### What was locked, and why

The lock holds {{depths_compared}} lengths of one list, each inside the next. In the shortest, which
is served, popularity has no place.

A channel is left out when its next places would find less per new candidate than another channel's,
not because it is weak alone.

- **Won no place in the run we used**: popularity by department, next purchases, picture and text,
  trending and co-purchase. On top of the longest list, their first places would add between
  {{outside_least}} and {{outside_most}} per hundred new candidates. The last places of the two-tower
  model add {{two_tower_last_gain}}, so the places went there. The margins are small.
- **Good, but little new**: the sequence model. It won places early, but at an equal number of
  candidates it adds less than the rule asks ({{see:union_gain}}). Of its first {{outside_places}}
  articles only {{outside_r12_rows}} per customer are new to the longest list.

**A channel without places can still bring a feature.** The lock decides which articles are
candidates, not which scores describe them. The scores of the sequence model and of co-purchase say
something about the candidates that other channels name. Section 6 shows what they are worth, together
with three other features.

### The two neural models

**The two-tower model is v1's, improved in two ways.** What it adds to the other channels is
{{two_tower_against_v1}} against v1's. It reads {{history_two_tower}} past purchases instead of
{{history_two_tower_v1}} ({{two_tower_history}}), and its weekly update learns faster
({{two_tower_update}}). It needs a weekly update: without any, what it adds is {{two_tower_no_update}}
against v1's update.

**What did not help it**: another temperature in its loss, longer vectors, larger batches and a whole
year of training purchases ({{two_tower_other_best}} to {{two_tower_other_worst}}).

**Where our rule may have chosen wrongly.** Never updated, the sequence model adds more to the other
channels, though alone it finds less. The plan, written before, had said that "no update" is reported
and cannot be chosen. So the system runs an updated model, which adds {{sequence_chain}} against the
one never updated. In the end this model only brings a feature, and what the update costs there was
not measured.

### The limits of this stage

The channels were selected on their own weeks only, by what each adds to the union under the same
limit of candidates. That is a share of purchases found. Whether a channel's candidates end up in
the final list was never part of the choice.

Detail: [recall in the record](milestone_results_v2.md#4-stage-2-recall).

## 5. Pre-ranking

**A small LightGBM is as good as a neural network here, at a fraction of the cost. A longer list
gives it more to find, and it finds hardly any of it, except on new articles.**

Every value of this section was measured on the pre-ranking weeks, unless the text names others.

The pre-ranker cuts the list to {{cut_served}} articles before the features get expensive. It is
measured by the share of the purchases that are still among them (Recall@300).

### The models we compared

All of them cut the longest list, except where the table says otherwise:

| Order | Recall@300 | Computed USD a week |
|---|---|---|
| The channels' ranks combined (RRF), untrained | {{prerank_rrf}} | |
| The two-tower score alone, untrained | {{prerank_two_tower}} | |
| A linear model | {{prerank_linear}} | {{cost_prerank_linear}} |
| A small neural network (COLD), the mean of three seeds | {{prerank_mlp}} | {{cost_prerank_mlp}} |
| LightGBM as the fixed rule chose it | {{prerank_rule}} | {{cost_prerank_rule}} |
| LightGBM with the settings that were locked | {{prerank_locked}} | {{cost_prerank_locked_deep}} |
| **the same, trained on the served list of {{depth_served}}: the locked model** | **{{prerank_served}}** | {{cost_prerank_locked}} |

**The neural network and the LightGBM that the rule chose tie.** They differ by less than the
network's own seeds do
({{prerank_mlp_spread}}), and the network costs {{cost_prerank_ratio}} times as much. It ran at its
reference settings and was not tuned.

### The length of the list

{{figure:depth}}

We compared {{depths_compared}} lengths. The longest list holds far more of the purchases than the
shortest, but the pre-ranker picks out hardly any of them. What it keeps grows by {{kept_change}},
below the {{min_improvement}} of the rule. So the shortest was locked. On new articles what it keeps
grows by {{kept_change_new}}.

Two gates had to be passed as well. On new articles, and for customers without a purchase before, the
pre-ranker must keep at least {{gate}} times its overall share. It keeps {{gate_new}} and
{{gate_no_history}} times.

**It holds on later weeks.** Of the purchases in its list, it keeps {{prerank_retention}} on the weeks
it was chosen on, {{retention_val}} on the validation weeks and {{retention_test}} on the test weeks.

### Where our rule chose wrongly

The rule looks at one option at a time. It rejected several that were each better by less than
{{min_improvement}}. Put together, they gave {{prerank_locked_gain}}. That run was added after the
results, and a person chose it. So its value on these weeks is too good, by an unknown amount.

Detail: [pre-ranking in the record](milestone_results_v2.md#5-stage-3-pre-ranking).

## 6. Ranking

**A few small steps made the gain. Most ideas did not help, and DCNv2 stayed below LightGBM in
every form we trained.**

Every value of this section was measured on the validation weeks, unless the text names others.

### From v1's ranker to v2's

{{figure:steps}}

**The largest step is {{recall_features}} features that recall channels bring**: the score of the
sequence model, the score of co-purchase, the growth of sales in {{momentum_days}} days, and the rank
and the score of the channel for new articles.

Up to there, within this stage, the fixed rule chose, and v2 stood at {{gain_by_rule_val}} against
v1. The last two steps rest on choices that a person made after the results: {{ranker_trees}} trees,
where the rule had chosen {{trees_by_rule}}, and which DCNv2 goes into the blend.

### What we tried on LightGBM

{{figure:options}}

- **More features were not better.** All new features together gave less than the recall channels'
  alone, and helped in only {{option_all_features_weeks}} of {{rule_weeks}} weeks.
- **The settings hardly matter.** Two choices lowered the value by more than {{min_improvement}}: the
  fastest learning rate, and every candidate as a negative. All other values of learning rate, leaves,
  leaf size and negatives moved it by less.
- **The small gains did not add up.** Put together, they gave {{option_combined}}. In pre-ranking they
  had added up (section 5).
- **The pre-ranker's score is not a good feature.** Added by itself to the first features, it changes
  nothing. On top of the locked ones it changes the value by {{prerank_score_change}}. Our runs do not
  say why.

### LightGBM against DCNv2

{{figure:dcnv2}}

**With the same features and the settings we chose, LightGBM is slightly ahead.** DCNv2 stands at
{{against_lightgbm_locked}} against it, the mean of three training seeds each. Neither was tuned
exhaustively.

<sub>The record also gives {{dcnv2_against_served_val}}. That compares the mean of DCNv2's three seeds
with the one LightGBM seed that serves, which is the best of its three.</sub>

What we tried on DCNv2, each value the mean of three seeds:

- **Fewer epochs helped.** Against {{dcn_first_epochs}} epochs, {{dcn_epoch3_epochs}} gave
  {{dcn_epoch3_change}} and {{dcn_epoch1_epochs}} gave {{dcn_epoch1_change}}. The rule chose the
  shortest training.
- **Half the learning rate may have helped a little.** Against one epoch at the full rate, one epoch
  gave {{dcn_rate_change}} and {{dcn_epochs}} gave {{dcn_final_change}}, of which a part comes from the
  longer training. Both are within what the seeds differ by. The last is the form that was locked.
- **The cross layers do something.** Without them, one epoch gave {{dcn_deep_only_change}}.
- **An embedding of the article's ID did not help**, and neither did attention over the past
  purchases on top of it. After one epoch the ID alone gave {{dcn_item_id_change}}, and the ID with
  attention {{dcn_attention_change}}. On the locked form they gave {{dcn_added_id_change}} and
  {{dcn_added_attention_change}}.

So the best DCNv2 we trained has neither, and it still trails LightGBM. That is a statement about the
one form of each that we tried, not about DCNv2.

### The blend

The blend passed the rule that was fixed before. On the validation weeks it stands at {{step_blend}}
against LightGBM alone, and is higher in all {{blend_weeks}} weeks. We do not call that significant.

It can help because the two rankers differ. On average their lists share {{shared_articles}} of
{{top_k}} articles.

### The noise, and where our rules chose wrongly

**Another training seed** moves LightGBM by up to {{spread_lightgbm}} and the locked DCNv2 by up to
{{spread_dcnv2}}. At its first settings DCNv2 moved by {{spread_dcn_first}}. Two single trainings of
DCNv2 cannot settle a smaller difference.

**Our rules let the cheaper of two close options win.** Three times that was the one with the lower
score, to save cents a week: the shorter candidate list, fewer trees, a single epoch. A person
overrode the last two. For the list, a later test found no difference that another seed could not
explain (section 7).

Detail: [ranking in the record](milestone_results_v2.md#6-stage-4-ranking).

## 7. The test weeks and Kaggle

**v2 beat v1 in every test week and on the Kaggle week. What the second ranker adds became smaller
each time: {{step_blend}} on the validation weeks, {{second_test}} on the test weeks,
{{second_kaggle}} on Kaggle.**

### The test weeks

{{figure:test_weeks}}

| MAP@12 | {{day_t1}} | {{day_t2}} | {{day_t3}} | {{day_t4}} | All test weeks |
|---|---|---|---|---|---|
| v1 | {{map_v1_t1}} | {{map_v1_t2}} | {{map_v1_t3}} | {{map_v1_t4}} | {{map_v1_test}} |
| DCNv2 alone | {{map_dcnv2_t1}} | {{map_dcnv2_t2}} | {{map_dcnv2_t3}} | {{map_dcnv2_t4}} | {{map_dcnv2_test}} |
| LightGBM alone | {{map_lightgbm_t1}} | {{map_lightgbm_t2}} | {{map_lightgbm_t3}} | {{map_lightgbm_t4}} | {{map_lightgbm_test}} |
| **The blend, served** | {{map_blend_t1}} | {{map_blend_t2}} | {{map_blend_t3}} | {{map_blend_t4}} | **{{map_blend_test}}** |
| the blend against LightGBM alone | {{second_t1}} | {{second_t2}} | {{second_t3}} | {{second_t4}} | {{second_test}} |

**Most of the gain is LightGBM's**: {{gain_lightgbm_test}} of {{gain_blend_test}}. DCNv2 alone is
{{dcnv2_against_lightgbm_test}} against it.

**New articles gain most.** {{share_new_test}} of the customer-weeks buy an article first sold at most
{{new_article_days}} days before. Counting only those articles, the change against v1 is
{{gain_blend_test_new}} for the blend and {{gain_lightgbm_test_new}} for LightGBM alone.

**Customers without a purchase before** are {{share_none_test}} of the customer-weeks. For them the
change is {{gain_blend_test_none}} for the blend and {{gain_lightgbm_test_none}} for LightGBM alone.
The group is small and its weeks differ widely, so we report these values and read nothing into
them.

**The rankers are needed.** The pre-ranker's own order scores {{map_prerank_test}} on the test weeks,
less than v1.

**These weeks are easier than the validation weeks.** v1's own score differs by {{v1_test_over_val}}
between the two. So only systems on the same weeks can be compared.

### What we expected

{{figure:predictions}}

Before the results we wrote down {{expectations}} ranges. LightGBM did better against v1 than we had
expected. The longer candidate list did not help on new articles, where we had expected it to help
most.

### Kaggle

We sent two late submissions, both declared before the run: the blend, and LightGBM alone. Their
scores are in section 1.

- **Against v1 the blend gains {{gain_blend_kaggle}}**, about half of its gain on the test weeks.
- **The second ranker has no measurable part in it.** The blend stands at {{second_kaggle}} against
  LightGBM alone. The plan had said that two scores less than {{kaggle_apart}} apart cannot be told
  apart.
- **It is one week, and there is no interval around it.** A late submission has no rank either. Among
  the {{teams}} teams of the final leaderboard, the score would have stood at position
  {{position_blend}}.

### One more question: a longer candidate list

After the test weeks were opened, one more question was asked, and its answer was only reported. Would
LightGBM have done better with {{depth_deep}} candidates per customer than with {{depth_served}}?

- **The list holds more** of the purchases on the test weeks: {{union_more_test}}. What is left of
  that in the {{cut_served}} articles of the pre-ranker is {{panel_more_test}}.
- **The final lists are not measurably better.** MAP@12 moves by {{depth_change_val}} on the
  validation weeks and {{depth_change_test}} on the test weeks. Both are below our rule's
  {{min_improvement}}, and below what another training seed moved it on the validation weeks.
- **The longer list costs more.** On the validation weeks its pre-ranking steps cost
  {{depth_usd_ratio}} times as much. On the test weeks only {{beyond_test}} of the final articles come
  from the added candidates.

Detail: [the final test in the record](milestone_results_v2.md#7-stage-5-final-test-full-customer-run-and-kaggle-late-submission).

## 8. MLOps

**The locked system runs as one weekly pipeline for every customer. A week is published whole or not
at all. When we broke something on purpose, every rule held on the try that counts, and two drills
had needed another try.**

### One weekly run

{{figure:tick}}

**It runs on Google Cloud.** A Vertex AI pipeline starts every task as a job of its own, from a
container image. The files lie in Cloud Storage, and the service runs on Cloud Run.

A run has two halves. The first closes the week that just ended. It takes in the purchases, measures
the lists that were served, updates the two neural recall models and keeps the training rows.

The second opens the next week. It trains the pre-ranker and the two rankers, scores every customer,
decides what to serve and publishes it. The customers are cut into {{shards}} groups of up to
{{shard_size}}. Up to {{parallel_shards}} groups are computed side by side, if enough machines are
free.

**The first run for every customer cost what was planned, but took longer.** It cost {{tick_usd}}
USD, against {{tick_plan_usd}} USD planned, and took {{tick_seconds}}. DCNv2 was
{{tick_dcnv2_share}} of that cost. The plan had counted on {{parallel_shards}} groups side by side,
but only three ran at once, and machines came late. This run had no served week to close. It copied
the two neural recall models and the training rows that the final test had used.

**It gives the lists of the final test.** The week was one of the test weeks. LightGBM's list is the
same for all {{same_lists_lightgbm}} customers who bought in it, and the blend's for
{{same_lists_blend}}.

**The next run also closed the week that the first had served.** It was stopped once and finished by
a resume: {{close_run_first}} and {{resume_seconds}}, {{close_run_usd}} USD together. A run that
closes a week and is not stopped is planned at {{close_run_plan_usd}} USD.

### A release, its rollback, and the service

**A release is one unit.** It names the week's lists and rankers by their hash, {{release_files}}
files of them. It also names the recall models, what the neural ones were updated from, and every
lock and setting. It must pass {{release_checks}} checks; the two releases for every customer passed
the {{full_release_checks}} that existed then. If one fails, nothing is published, and last week's
lists stay.

**A rollback moves one pointer**, and all parts of a release move together. On a copy of the system we
moved it back and forward while {{questions}} requests arrived, and none failed. The service served
the other release after {{switch_first}} and {{switch_second}} seconds. It looks for a new one every
{{poll_seconds}} seconds.

**If DCNv2 fails, every customer gets LightGBM's list.** No week gives some customers one and some the
other.

**The service only looks lists up.** {{service_answers}} of its answers were compared with the
release, and all are equal. Load was not tested.

### The same week trained twice

If the same week is trained twice, the lists should be the same. Otherwise nobody can check a release
by making it again.

**At first they were not.** {{lists_changed}} of all customers got another list. For most of them only
the order changed; {{lists_other_article}} got another article. The sequence model's weekly update on a
GPU came out differently each time. The update was made repeatable, which costs almost no time: its
training takes {{update_training_ratio}} times as long. On one validation week its noise had moved
MAP@12 by {{update_noise}} only.

**Now they are, except for a few.** Both repeats after that ran on {{customers_small}} customers:

- In the first, one week was trained twice. All {{repeat_same}} lists came out the same.
- In the second, two weeks were trained again by later code. The blend's list differed for
  {{again_changed_t4}} customers in one week and for {{again_changed_k}} in the other.
- LightGBM's lists were the same for all {{repeats_same_lightgbm}} each time.

What is left is DCNv2. Its training on a GPU is not repeatable bit for bit, so two articles with
nearly equal scores can change places.

### Monitoring and alerts

**The weekly run watches itself**: the purchases that arrive, what each channel finds, the quality of
last week's lists, and its own cost. If a channel or a stage finds clearly fewer purchases three
weeks in a row, an alert is raised. MAP@12 is recorded, and no limit watches it.

**Some scores need more than that.** The rankers lean on the scores of the sequence model and of
co-purchase, but no channel's recall watches these. So they are watched in layers, together with the
scores of the two-tower model and of matrix factorisation:

- **the update**: did its loss, its vectors and their neighbours move as in earlier weeks;
- **the distribution**: does the score look like last week's;
- **the strength, a week later**: how well this score alone orders what was then bought;
- **the share of the rankers' gain**: the sequence model's score makes {{sequence_gain_low}} to
  {{sequence_gain_high}} of the pre-ranker's.

The limits for {{signals}} such signals were computed once, from up to {{signal_weeks}} past weeks, by
a formula that was fixed before. A signal beyond its limit writes an alert and stops nothing.

**Alerts reach a person.** The logs are watched by {{policies}} policies, for alert lines and for runs
that failed. One of them watches v1's job, and the drills provoked all the others. Each opens an
incident and sends an email. In the drills, {{alert_lines}} such lines opened {{incidents}} incidents,
each {{incident_fastest}} to {{incident_slowest}} seconds after its line. The other lines came while
an incident was open or just closed.

**A cancelled run raises no alert.** Its end is not logged as an error, so nobody is told that the
week is missing.

### The drills

We broke something on purpose, each time in a copy, and judged what happened by rules that were
committed before the run.

| What we broke | What had to happen | What happened | Rules held |
|---|---|---|---|
| The new purchases arrive cut short | the run refuses the week | {{cut_lines}} lines, {{cut_share}} of a usual week: refused, nothing kept | {{drill_cut_input_held}} of {{drill_cut_input_all}} |
| DCNv2's training fails | LightGBM's list for everyone, and a release that says so | all {{degraded_answers}} answers checked came from LightGBM | {{drill_dcn_lost_held}} of {{drill_dcn_lost_all}} |
| DCNv2 fails for one group of customers | the same, never a mixture | the finished blends of the other groups were not served | {{drill_dcn_lost_one_shard_held}} of {{drill_dcn_lost_one_shard_all}} |
| One customer's list is one article short | the release is refused | refused by the one check made for it | {{drill_short_list_held}} of {{drill_short_list_all}} |
| One group's record names last week's pre-ranker | the release is refused | refused by the one check made for it | {{drill_wrong_model_held}} of {{drill_wrong_model_all}} |
| One group's record names another sequence model than the release does | the release is refused | refused by the one check made for it | {{drill_wrong_vectors_held}} of {{drill_wrong_vectors_all}} |
| The release is moved back and forward while requests arrive | no request fails | {{questions}} requests, none failed | {{drill_rollback_held}} of {{drill_rollback_all}} |
| One channel's recall is low for the third week, after weeks that were made up | one alert, and nothing else | one alert | {{drill_quality_held}} of {{drill_quality_all}} |
| A published week is withdrawn | its two neural recall models are made again, and are equal | equal in every tensor | {{drill_withdrawn_held}} of {{drill_withdrawn_all}} |
| A task is killed at its time limit | the next run does only what is missing | {{killed_files}} files equal the final test's | {{drill_killed_held}} of {{drill_killed_all}} |
| A run costs more than its worst case (its cost was made up) | one alert; the week is published | {{dear_usd}} USD against {{dear_worst}}: one alert | {{drill_dear_tick_held}} of {{drill_dear_tick_all}} |
| A sequence model that is a month old, and every record names it | a signal is raised | raised, but the week was published: {{stale_share}} of its lists were other ones | {{drill_stale_held}} of {{drill_stale_all}} |
| The same model, one week old | the run stops | stopped after {{behind_minutes}} minutes | {{drill_one_behind_held}} of {{drill_one_behind_all}} |

The last column is that of the try that counts: {{drill_rules_held}} of {{drill_rules_all}} rules in
all. Two drills had needed more than one. The rollback passed on try {{tries_rollback}}, and DCNv2's
failure for one group on try {{tries_one_shard}}. The fault lay in the drill's own set-up each time.

### What we had not planned for

- **Tasks side by side wrote into one table**, and one of them failed on it. Now every task writes a
  file of its own.
- **A time limit was too short at full size.** It rested on an estimate, and the small run before
  had not shown the problem. The step that collects training rows was planned at {{slow_planned}}
  minutes and was stopped after {{slow_killed}}. One resume of {{resume_seconds}} finished the week,
  and computed no finished task again. Rewritten, the step reads its {{slow_gib}} GiB in
  {{slow_fixed}}.
- **Some monitoring rules were not applied.** The first code did not run the rules that need earlier
  weeks. Reading the code showed it, and it was corrected. The runs could not show it, because there
  were too few weeks.
- **A sequence model one to three weekly updates old raised no signal.** Now every task that opens
  one of the two neural recall models asks its file for the week it was trained on. At full size, a
  wrong file found by the task that updates it would cost about {{stop_early_usd}} USD, and one
  found only by the last check about {{stop_late_usd}} USD.
- **A stop at the wrong moment would need a person.** The last task writes the release and then
  moves the pointer to it. If it ends in between, the week counts as made, and no later run repairs
  it. This was found by reading the code; it never happened.
- **Two acceptance rules were wrong** and had to be corrected after a result. The rows that failed
  first stay recorded as failed.

### At which scale each property was shown

| Shown for all {{customers}} customers | Shown on {{customers_small}} customers | Held by tests only |
|---|---|---|
| two weekly runs, each started by its schedule and each published | a release refused by three of its checks, in its last task alone; a release without DCNv2 | refusal by the other checks of a release |
| a stopped week finished by one resume | a week refused because its purchases arrive cut short; a task killed at its limit | an update that learned nothing is not kept |
| {{full_release_checks}} of the {{release_checks}} checks of a release, passed by both | a withdrawn week's two neural recall models made again | a wrong file of the two-tower model stops the run |
| a rollback while requests arrive, on a copy | the repeatable update; weeks trained twice, with the same lists for all but a few | two attempts are never mixed in one release |
| the service's answers | the signals that catch an old model; the check of its week; the alerts | closing a week that was served without DCNv2 |
| | the rewritten step inside a run; at full size it ran as a job of its own | |

**The code changed after the two full runs**, and they were not run again. Inside a weekly run, the
later fixes were shown on {{customers_small}} customers only.

**Designed and not built**: a weekly schedule in production; catching up after more than one missed
week; a check that an update learned from the right week's rows; refusing to go on with a run that
read a release withdrawn since; limits of the signals from weeks of every customer; alerts on the
service's errors and speed; online experiments.

### What is left in the cloud

At the end the cloud was cleaned up, by lists that were agreed before: {{objects_deleted}} files and
{{images_deleted}} images were deleted. {{objects_kept}} files and {{images_kept}} images stay,
{{images_kept_v1}} of the images for v1's demo. Among the files are both releases with their models,
the training rows and models that a next weekly run would start from, the predictions of the test
weeks and of the Kaggle week, the locked models and the inputs. The service answers from the later
release.

One small table that such a run also reads had been overlooked: it was deleted on
{{day_table_deleted}}, found on {{day_table_found}} by an independent reading, and brought back the
same day, within the {{table_days_kept}} days for which the bucket keeps a deleted file.
[A committed table](../../results/v2_s7_m4/what_a_run_reads.csv) lists what such a run reads and
does not make itself, and what of it is still there. Not kept, by decision, are the last week's
candidates and features of every customer: a further run learns from that week, and would need them
computed again.

Detail: [MLOps in the record](milestone_results_v2.md#10-stage-6-mlops-for-v2),
[the design of the weekly run](mlops_v2.md#4-the-tick),
[what is designed and not built](mlops_v2.md#16-what-is-designed-and-not-built).

## 9. Cost

**By our own count, all of v2 cost {{usd_all}} USD. Machine time was billed as computed. What we had
left out was mostly storage.**

A computed cost is a job's run time at the list price of its machine, and a small fee for each
pipeline run. Jobs without a GPU ran on a `c4-highcpu-16`, jobs with one on an `n1-standard-8` with an
NVIDIA T4. A bill is what the cloud project used, at its prices. It covers v1's demo too.

{{figure:cost}}

| Stage | Jobs | Hours without GPU | Hours with GPU | Computed USD |
|---|---|---|---|---|
| Cloud set-up, v1 measured again | {{jobs_s1}} | {{cpu_hours_s1}} | {{gpu_hours_s1}} | {{usd_s1}} |
| Recall | {{jobs_s2}} | {{cpu_hours_s2}} | {{gpu_hours_s2}} | {{usd_s2}} |
| Pre-ranking | {{jobs_s3}} | {{cpu_hours_s3}} | {{gpu_hours_s3}} | {{usd_s3}} |
| Ranking | {{jobs_s4}} | {{cpu_hours_s4}} | {{gpu_hours_s4}} | {{usd_s4}} |
| Final test and Kaggle | {{jobs_s5}} | {{cpu_hours_s5}} | {{gpu_hours_s5}} | {{usd_s5}} |
| MLOps, with {{runs_s6}} pipeline runs | {{jobs_s6}} | {{cpu_hours_s6}} | {{gpu_hours_s6}} | {{usd_s6}} |
| Clean-up | {{jobs_s7}} | {{cpu_hours_s7}} | | {{usd_s7}} |
| **All** | **{{jobs_all}}** | **{{cpu_hours_all}}** | **{{gpu_hours_all}}** | **{{usd_all}}** |

### The bills

**Machine time was billed as computed**: {{machines_billed}} USD against {{machines_computed}}, a
difference of {{machines_more}}. The bills are in another currency, and we read its rate from the price
of one machine on the bill itself. So the hours are the safer check. The billed core hours differ from
the jobs' own by {{core_hours_more}}. The fees of the runs were billed too: {{fees_billed}} USD
against {{fees_computed}}.

Over the days of both bills we had computed {{computed_all}} USD, and {{billed_all}} USD were billed.
The exports also show savings, which they do not name; after them, {{billed_after}} USD were left. Two
gaps lie between what we computed and what was billed, and they have nothing to do with each other:

- **{{billed_never}} USD that we never computed**, part of it for v1's demo. It is storage of images
  ({{extra_registry}}) and files ({{extra_storage}}), reads and writes ({{extra_operations}}), the
  jobs' disks ({{extra_disks}}), and small items, most of them a notebook that is no job of v2.
- **{{gpu_computed}} USD that no bill shows.** We had computed them for the GPUs at the list price. The
  bills have no row for a GPU, so this part could not be checked.

### What the estimates got wrong

**Whole stages cost less than planned.** Ranking cost {{against_plan_s4}} times its plan, the final
test {{against_plan_s5}} and MLOps {{against_plan_s6}}.

**Some parts went above their highest estimate.** Nobody had done the same work before, so each
estimate was derived from other or smaller jobs.

- The last job of a recall search ran {{search_job_times}} times as long as that, and the search passed
  its cost limit.
- The trainings of the sequence models cost {{sequence_usd}} USD, against {{sequence_plan}} at most. One
  epoch on a CPU, run for comparison, took {{sequence_cpu_times}} times its estimate.
- One step of the weekly run was planned at {{slow_planned}} minutes and was stopped after
  {{slow_killed}} (section 8).

### At rest

What v2 leaves in the cloud costs money every month, also when nothing runs. The clean-up took most of
it away:

| | Before the clean-up | After it |
|---|---|---|
| Files, GiB | {{bucket_before_gib}} | {{bucket_after_gib}} |
| Container images, GiB | {{registry_before_gib}} | {{registry_after_gib}} |
| Files, USD a month at list prices | {{bucket_before_usd}} | {{bucket_after_usd}} |
| Container images, USD a month | {{registry_before_usd}} | {{registry_after_usd}} |

The deleted files are kept for one more week, so that they can be brought back. That costs
{{soft_deleted_usd}} USD once.

Detail: [compute and cost in the record](milestone_results_v2.md#9-compute-and-cost).

## 10. Limits, and what would come next

**This report shows that v2 orders past purchases better than v1. It does not show what customers
would do.**

- **No online test.** Every number is measured on purchases that v2 did not influence.
- **The test weeks are used data, and Kaggle is one week.** No interval is given for either.
- **The gains on the selection weeks are too good, by an unknown amount.** The winners were chosen on
  them.
- **One training seed served** on the test weeks and on Kaggle, so the noise of the seed there is
  unknown.
- **Recall was judged by the share of purchases found**, on its own weeks, and never by the final
  list.
- **DCNv2 was tried in a narrow range**: one form of the item embedding and of the attention, few
  learning rates, no larger network.
- **DCNv2's training is not repeatable bit for bit.** Made again by today's code, a release would
  differ in a few lists. The two releases for every customer were made by earlier code; there, a
  second training of the same week had changed {{lists_changed}} of the lists.
- **The pipeline ran two weeks for every customer.** Nobody has seen months of weekly updates, a real
  loss of quality, or a machine that fails by itself.
- **The GPUs' charge could not be checked**, because no bill shows it.

What would come next, in this order:

- serve LightGBM alone, and keep the blend for an experiment;
- run v2 against what customers see today, and measure what they buy;
- put the weekly run on a schedule, with the checks that are designed and not built;
- write a rule that says when the settings are searched again.

Detail: [the record's limitations](milestone_results_v2.md#8-limitations).

## 11. Where every number comes from

**Every number of this report is computed by a script from a committed file.**

- **The script** is `scripts/v2_final_report.py`. The text that it fills is
  [`final_report_v2.source.md`](final_report_v2.source.md).
  [`configs/v2/final_report.yaml`](../../configs/v2/final_report.yaml) says for each number the
  file, the row and the column, or the formula. A few are read between two rows of a curve, on a
  straight line.
- **Every number, one by one**, is in [`final_report_v2.numbers.csv`](final_report_v2.numbers.csv):
  its value at full precision, where it was taken from and where it is shown.
- **What each figure was drawn from** is in
  [`figures/figure_inputs.csv`](figures/figure_inputs.csv).
- **A last digit can differ from the record's.** This report computes from the unrounded values of
  the files, and the record sometimes from rounded ones.
- **A test computes everything again.** It fails when a table and the report disagree, when a number
  is typed by hand, or when a figure is older than its numbers.

The files:

{{sources}}

How each kind of number is written:

{{forms}}

The names in the records, for a reader who looks something up there:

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
