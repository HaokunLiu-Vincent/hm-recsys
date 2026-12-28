<!-- Written by scripts/v2_final_report.py from docs/v2/final_report_v2.source.md and
configs/v2/final_report.yaml. Do not edit it here: change the source text, then `make report`. -->

# v2 of a fashion recommender: the final report

This report is for a reader who builds recommender systems and has seen nothing else of this
repository. It takes about half an hour.

- **What it covers**: the second version of the system, called v2. How each part of it was chosen,
  how good it is on weeks it was not chosen on, how it runs every week, and what it cost.
- **What it is not**: the record. That is [`milestone_results_v2.md`](milestone_results_v2.md).
  Every section here ends with the place where its detail lies.
- **Its numbers**: a script takes every one of them from a committed file. Section 11 says how, and
  shows how each kind of number is written.
- **When**: the jobs and the clean-up in the cloud ran from 1 Dec 2026 to 26 Dec 2026.

Contents: [summary](#1-summary) · [problem and protocol](#2-the-problem-and-the-protocol) ·
[the system](#3-the-system) · [recall](#4-recall) · [pre-ranking](#5-pre-ranking) ·
[ranking](#6-ranking) · [the test weeks and Kaggle](#7-the-test-weeks-and-kaggle) ·
[MLOps](#8-mlops) · [cost](#9-cost) · [limits and next steps](#10-limits-and-what-would-come-next) ·
[where every number comes from](#11-where-every-number-comes-from)

## 1. Summary

**v2 recommends better than v1 in every week it was tested on, and it has run as one weekly pipeline
for every customer, for two past weeks.**

The task comes from H&M's competition on Kaggle. For each of 1,371,980 customers, name the
12 articles, out of 105,542, that they are most likely to buy in the coming week.

v1 is the first version of this project: a set of recall channels with one LightGBM ranker behind
them. v2 is a cascade of three stages. Recall proposes articles, a small model cuts the list, and
two rankers order what is left. Each stage was chosen on weeks of its own.

![Flow diagram. Recall: five channels give 772 candidates per customer, which hold 48.53% of the purchases of the week. A LightGBM pre-ranker keeps 300, which hold 38.11%. A LightGBM ranker and a DCNv2 score them, and the mean of their standardised scores gives 12 articles.](figures/system.png)

**Figure 1.** The served system, from the recall channels to the 12 articles.

| | v1 | v2 with LightGBM alone | v2 as served: a blend with DCNv2 |
|---|---|---|---|
| MAP@12, the four test weeks | 0.039163 | 0.040898 | **0.041464** |
| against v1 | | +4.43% | **+5.88%** |
| Kaggle, private score, one later week | 0.03600 | 0.03700 | **0.03714** |
| against v1 | | +2.78% | **+3.17%** |
| where the score would stand among the 2,954 teams of the final leaderboard | 4 | 3 | 3 |
| rankers trained and the buyers of one week scored, computed USD | | 0.065 | 0.147 |

<sub>v1's MAP@12 in this report is that of v1's locked system, measured again in v2's environment.
v1's own report has 0.039194 on the test weeks. Its Kaggle score is that of its own
submission. Every Kaggle score here is that of a late submission, which has no rank: the table says
where it would have stood.</sub>

What we found:

- **v2 is ahead of v1 in every test week and on the Kaggle week.** The test weeks had been looked at
  before, by v1. The purchases of the Kaggle week had never been seen, and there the gain is about
  half as large.
- **Most of the gain is there with LightGBM alone.** It comes from the cascade, and from
  five features that recall channels bring to the ranker.
- **The second ranker costs much and adds little.** Against LightGBM alone, the blend stands at
  +1.39% on the test weeks. On the Kaggle week it is +0.38%, which we cannot tell
  from nothing. Two rankers cost 2.26 times as much as one, so a first deployment would run
  LightGBM alone.
- **One neural model does most of recall.** On the weeks that chose the channels, the two-tower model
  alone finds 56.19% of the purchases within 1,500 candidates. All
  six locked channels together find 57.02%.
- **A longer candidate list did not help.** This was asked after the test weeks were opened, and the
  answer was only reported. On the test weeks, a list of 1,500 candidates instead of
  800 holds many more of the purchases (+12.22 points). LightGBM's MAP@12 moves by
  +0.28%, less than another training seed moved it on the validation weeks.
- **One weekly run serves every customer.** The first took 2 h 9 min and 4.14 USD. A
  week that fails a check is not published. When a release was rolled back, on a copy, none of
  485 requests failed.

**What it cost**: 916 jobs on Google Cloud cost 86.23 USD by our own count, from run
times and list prices. Machine time was billed as computed. The bills also hold 17.80 USD
that we never computed, most of it for storage. They show nothing for the GPUs, for which we had
computed 11.04 USD.

**What it does not show**: whether customers would buy more. Everything here is measured on past
purchases.

Detail: [the record's summary](milestone_results_v2.md#1-summary).

## 2. The problem and the protocol

**Every selection was made on weeks before the test weeks. The test weeks were opened once, after
everything was locked.**

### The data and the measure

The data hold 31,788,324 purchase lines, from 20 Sep 2018 to 22 Sep 2020. Every
article has a text that describes it, and almost every one a picture. About a customer, the system
uses the purchases and the age.

The measure is the competition's, MAP@12. A list scores more, the higher the bought articles stand
in it. Every customer who buys in a week counts once for that week, also when the list hits nothing.

The values are low, because a customer buys a few articles out of 105,542. Even a perfect order
of the 300 articles that reach the rankers would score only 0.382879 on
the test weeks, and the served system scores 0.041464. So this report compares systems on
the same weeks, by their relative change.

### The weeks

![Strip of weeks from 3 Jun 2020 to 29 Sep 2020: recall weeks, pre-ranking weeks, validation weeks, test weeks and the Kaggle week.](figures/weeks.png)

**Figure 2.** The weeks at the end of the data, and what each was used for.

This report calls the weeks by what they were used for:

| Weeks | From | To | Customer-weeks | What they were used for |
|---|---|---|---|---|
| Recall weeks | 3 Jun 2020 | 30 Jun 2020 | 391,681 | choosing the recall channels |
| Pre-ranking weeks | 1 Jul 2020 | 28 Jul 2020 | 319,512 | choosing the pre-ranker and the length of its list |
| Validation weeks | 29 Jul 2020 | 25 Aug 2020 | 300,764 | choosing the two rankers and their blend |
| Test weeks | 26 Aug 2020 | 22 Sep 2020 | 297,078 | one evaluation, at the end |
| The Kaggle week | 23 Sep 2020 | 29 Sep 2020 | known to Kaggle only | two late submissions |

### What keeps the answers out

A system that sees the week it predicts looks better than it is. This is how v2 keeps the answers
out:

- **Only the past.** Everything computed for a week uses purchases before its first day. A test adds
  false purchases on that day and after it, for every channel and every feature, and nothing may
  change.
- **Training rows as they were at the time.** The pre-ranker and the rankers learn from the
  four weeks before the week they predict. The candidates of those weeks are the ones made
  back then. They are never made again with a newer model.
- **Few doors to the answers.** Only a few modules can read what was bought in a week. Each refuses
  the weeks it is not for, and writes down every read before it happens.
- **Almost no fields from the future.** Some customer fields hold their value on the day of the
  export. The membership and newsletter fields are not used. The age is, and it can be off by a year
  or two. The descriptions of the articles are those of that day, too.

### The rule that selects

As a rule, an option replaces the current choice only if it is at least 1% better
over the four weeks together, and better in at least three of them. The weekly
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
  eight whose blends had been reported.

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
| Recall | five channels | 772 | 48.53% |
| Pre-ranking | LightGBM, 38 features, 50 trees | 300 | 38.11% |
| Ranking | LightGBM, 69 features, 600 trees, blended with DCNv2, 116,061 parameters | 12 | |

The last column is recall: for each customer, the share of the articles bought in the week that are
in the list, then the mean over the customers. The values are those of the test weeks.

### The stages

**Recall proposes.** Each channel is one way to name articles for a customer. An article that several
channels name counts once. The two-tower model has most of the places (Figure 1). The others go
to repurchase, the same product in another colour, matrix factorisation and new articles.

**The pre-ranker cuts.** It is a small LightGBM with a ranking loss. Its features are lookups and dot
products, cheap enough for every candidate.

**Two rankers order what is left.** Both read the same features. One is LightGBM with a ranking loss.
The other is DCNv2, a neural network: three cross layers multiply features with one
another, and a deep branch of ordinary layers runs beside them.

**The blend is a plain mean.** Each ranker's scores are first standardised over one customer's
articles. The 12 articles with the highest mean are served.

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
| Two-tower model | updated for two epochs on the purchases of the week that just closed and as many older ones |
| Sequence model, for one feature | updated for one epoch, on rows chosen the same way |
| Matrix factorisation, co-purchase counts | fitted again on recent purchases |
| Repurchase, same product, new articles, popularity, trending | computed again |
| Pre-ranker, LightGBM ranker, DCNv2 | trained again from nothing on the last four weeks |
| Settings, features, places | fixed by the locks |

Detail: the locks [of recall](../../configs/v2/recall.lock.yaml),
[of the pre-ranker](../../configs/v2/prerank.lock.yaml) and
[of the rankers](../../configs/v2/rank.lock.yaml).

## 4. Recall

**One neural model finds most of what any of our channels finds. The others add little to it, except
on new articles.**

### The channels

We tried twelve channels:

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

### Each channel alone

Every value of this section was measured on the recall weeks.

![Dot plot of twelve recall channels. The two-tower model finds 56.19%, the sequence model 51.69% and the popular articles 43.79% of the purchases with 1,500 candidates.](figures/channels_alone.png)

**Figure 3.** What each of the twelve recall channels finds by itself.

**Two neural models stand out.** Among their first 100 articles they find about twice as much
as popularity does (15.20% and 14.35% against 7.39%). Only in
the very shortest lists is matrix factorisation level with them.

In a long list popularity comes closer. So part of what any long list finds is simply best sellers.

### The channels together

Repurchase and same product got 100 places each at the start, more than most customers
need. The other places were given out 50 at a time, each time to the channel that, for
each new candidate, raises the share of purchases found the most. An article that another channel
already names costs nothing.

![Bar chart. The two-tower model changes what the union finds by +3.87% at the length of the served list and by +3.17% at that of the longest. Every other channel stays below 1%.](figures/union_gain.png)

**Figure 4.** The worth of each channel that won a place in the union of all twelve channels, at an equal number of candidates.

**At these two lengths, only the two-tower model is worth more than the 1% of the
rule.** Without it, all the other channels together find 55.51% in the longest
list, less than it finds alone (56.19%). The rule was applied to the new channels only.
The one for new articles stayed because it pays on new articles.

**More of these channels would hardly help.** All twelve together find
57.27% in the longest list, and the six locked ones
57.02%, with 1,493 candidates per customer.

**Against v1 the gain is large, and part of it is the longer list.** v1's channels found
25.24% of the purchases with 307 candidates, and cut deeper, with
764, they find 38.53%. v2's find 44.28% with
784.

**Why several channels at all?** In the served list they find hardly more together than the two-tower
model would find alone with 800 candidates (+0.58 points). Their use is
elsewhere:

- On new articles, first sold in the 28 days before the week, they find
  42.25% of the purchases, against its 33.38%.
- Repurchases are few but precise. Their own order scores 0.020214 MAP@12 on the recall weeks,
  the best of all channels. The two-tower model's own order scores 0.015000.

**No channel with places does harm, but most of them add little.** Take one out, give its places to
the others, and a list of the same length finds less (Figure 4). For matrix factorisation
the difference is next to nothing: +0.04% at about the length of the served list. The
places were given step by step, and a step is never taken back, so another division may find a little
more.

### What was locked, and why

The lock holds four lengths of one list, each inside the next. In the shortest, which
is served, popularity has no place.

A channel is left out when its next places would find less per new candidate than another channel's,
not because it is weak alone.

- **Won no place in the run we used**: popularity by department, next purchases, picture and text,
  trending and co-purchase. On top of the longest list, their first places would add between
  +0.71 points and +1.32 points per hundred new candidates. The last places of the two-tower
  model add +1.43 points, so the places went there. The margins are small.
- **Good, but little new**: the sequence model. It won places early, but at an equal number of
  candidates it adds less than the rule asks (Figure 4). Of its first 50
  articles only 0.27 per customer are new to the longest list.

**A channel without places can still bring a feature.** The lock decides which articles are
candidates, not which scores describe them. The scores of the sequence model and of co-purchase say
something about the candidates that other channels name. Section 6 shows what they are worth, together
with three other features.

### The two neural models

**The two-tower model is v1's, improved in two ways.** What it adds to the other channels is
+7.98% against v1's. It reads 50 past purchases instead of
20 (+9.22%), and its weekly update learns faster
(+1.05%). It needs a weekly update: without any, what it adds is −29.08%
against v1's update.

**What did not help it**: another temperature in its loss, longer vectors, larger batches and a whole
year of training purchases (−0.17% to −2.67%).

**Where our rule may have chosen wrongly.** Never updated, the sequence model adds more to the other
channels, though alone it finds less. The plan, written before, had said that "no update" is reported
and cannot be chosen. So the system runs an updated model, which adds −7.67% against the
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

The pre-ranker cuts the list to 300 articles before the features get expensive. It is
measured by the share of the purchases that are still among them (Recall@300).

### The models we compared

All of them cut the longest list, except where the table says otherwise:

| Order | Recall@300 | Computed USD a week |
|---|---|---|
| The channels' ranks combined (RRF), untrained | 26.31% | |
| The two-tower score alone, untrained | 27.77% | |
| A linear model | 30.31% | 0.090 |
| A small neural network (COLD), the mean of three seeds | 31.28% | 0.101 |
| LightGBM as the fixed rule chose it | 31.24% | 0.021 |
| LightGBM with the settings that were locked | 32.31% | 0.040 |
| **the same, trained on the served list of 800: the locked model** | **32.06%** | 0.033 |

**The neural network and the LightGBM that the rule chose tie.** They differ by less than the
network's own seeds do
(1.58%), and the network costs 4.87 times as much. It ran at its
reference settings and was not tuned.

### The length of the list

![Line chart. From 800 to 1,500 candidates the list holds 44.87% to 57.84% of the purchases, the kept articles 32.10% to 32.31%.](figures/depth.png)

**Figure 5.** What a longer candidate list holds, and what the pre-ranker makes of it.

We compared four lengths. The longest list holds far more of the purchases than the
shortest, but the pre-ranker picks out hardly any of them. What it keeps grows by +0.64%,
below the 1% of the rule. So the shortest was locked. On new articles what it keeps
grows by +6.12%.

Two gates had to be passed as well. On new articles, and for customers without a purchase before, the
pre-ranker must keep at least 0.8 times its overall share. It keeps 1.04 and
0.87 times.

**It holds on later weeks.** Of the purchases in its list, it keeps 71.4% on the weeks
it was chosen on, 73.2% on the validation weeks and 78.5% on the test weeks.

### Where our rule chose wrongly

The rule looks at one option at a time. It rejected several that were each better by less than
1%. Put together, they gave +3.41%. That run was added after the
results, and a person chose it. So its value on these weeks is too good, by an unknown amount.

Detail: [pre-ranking in the record](milestone_results_v2.md#5-stage-3-pre-ranking).

## 6. Ranking

**A few small steps made the gain. Most ideas did not help, and DCNv2 stayed below LightGBM in
every form we trained.**

Every value of this section was measured on the validation weeks, unless the text names others.

### From v1's ranker to v2's

![Ladder from v1 (0.032724) over v2's candidates with the rest like v1 (0.033040), the features of recall channels (0.033916) and more trees (0.034208) to the blend (0.034729).](figures/steps.png)

**Figure 6.** The way from v1's ranker to the locked one, step by step.

**The largest step is five features that recall channels bring**: the score of the
sequence model, the score of co-purchase, the growth of sales in three days, and the rank
and the score of the channel for new articles.

Up to there, within this stage, the fixed rule chose, and v2 stood at +3.64% against
v1. The last two steps rest on choices that a person made after the results: 600 trees,
where the rule had chosen 400, and which DCNv2 goes into the blend.

### What we tried on LightGBM

![Dot plot of the options. The features from recall channels change MAP@12 by +2.65%. All new features together change it by +1.44%, but are better in only two weeks. Every other option stays below 1%, and every candidate as a negative changes it by −1.40%.](figures/options.png)

**Figure 7.** Every option of the LightGBM search, against the choice before it.

- **More features were not better.** All new features together gave less than the recall channels'
  alone, and helped in only two of four weeks.
- **The settings hardly matter.** Two choices lowered the value by more than 1%: the
  fastest learning rate, and every candidate as a negative. All other values of learning rate, leaves,
  leaf size and negatives moved it by less.
- **The small gains did not add up.** Put together, they gave +0.20%. In pre-ranking they
  had added up (section 5).
- **The pre-ranker's score is not a good feature.** Added by itself to the first features, it changes
  nothing. On top of the locked ones it changes the value by −1.70%. Our runs do not
  say why.

### LightGBM against DCNv2

![Dot plot. The best single DCNv2 is at 0.033844, the lowest LightGBM at 0.034043.](figures/dcnv2.png)

**Figure 8.** Every form of DCNv2 that was trained, against the LightGBM ranker.

**With the same features and the settings we chose, LightGBM is slightly ahead.** DCNv2 stands at
−1.39% against it, the mean of three training seeds each. Neither was tuned
exhaustively.

<sub>The record also gives −1.68%. That compares the mean of DCNv2's three seeds
with the one LightGBM seed that serves, which is the best of its three.</sub>

What we tried on DCNv2, each value the mean of three seeds:

- **Fewer epochs helped.** Against five epochs, three gave
  +1.67% and one gave +1.32%. The rule chose the
  shortest training.
- **Half the learning rate may have helped a little.** Against one epoch at the full rate, one epoch
  gave +0.18% and three gave +0.97%, of which a part comes from the
  longer training. Both are within what the seeds differ by. The last is the form that was locked.
- **The cross layers do something.** Without them, one epoch gave −1.12%.
- **An embedding of the article's ID did not help**, and neither did attention over the past
  purchases on top of it. After one epoch the ID alone gave −0.48%, and the ID with
  attention −0.34%. On the locked form they gave −1.01% and
  −0.93%.

So the best DCNv2 we trained has neither, and it still trails LightGBM. That is a statement about the
one form of each that we tried, not about DCNv2.

### The blend

The blend passed the rule that was fixed before. On the validation weeks it stands at +1.52%
against LightGBM alone, and is higher in all four weeks. We do not call that significant.

It can help because the two rankers differ. On average their lists share 8.29 of
12 articles.

### The noise, and where our rules chose wrongly

**Another training seed** moves LightGBM by up to 0.48% and the locked DCNv2 by up to
1.11%. At its first settings DCNv2 moved by 1.83%. Two single trainings of
DCNv2 cannot settle a smaller difference.

**Our rules let the cheaper of two close options win.** Three times that was the one with the lower
score, to save cents a week: the shorter candidate list, fewer trees, a single epoch. A person
overrode the last two. For the list, a later test found no difference that another seed could not
explain (section 7).

Detail: [ranking in the record](milestone_results_v2.md#6-stage-4-ranking).

## 7. The test weeks and Kaggle

**v2 beat v1 in every test week and on the Kaggle week. What the second ranker adds became smaller
each time: +1.52% on the validation weeks, +1.39% on the test weeks,
+0.38% on Kaggle.**

### The test weeks

![Bar chart of the change against v1. On the four test weeks together: LightGBM alone +4.43%, DCNv2 alone +1.86%, the blend +5.88%. On the Kaggle week: LightGBM alone +2.78%, the blend +3.17%.](figures/test_weeks.png)

**Figure 9.** v2 against v1, week by week.

| MAP@12 | 26 Aug 2020 | 2 Sep 2020 | 9 Sep 2020 | 16 Sep 2020 | All test weeks |
|---|---|---|---|---|---|
| v1 | 0.035139 | 0.040376 | 0.039470 | 0.042192 | 0.039163 |
| DCNv2 alone | 0.035815 | 0.040779 | 0.040096 | 0.043444 | 0.039891 |
| LightGBM alone | 0.036894 | 0.041802 | 0.041478 | 0.043956 | 0.040898 |
| **The blend, served** | 0.037842 | 0.042315 | 0.041786 | 0.044409 | **0.041464** |
| the blend against LightGBM alone | +2.57% | +1.23% | +0.74% | +1.03% | +1.39% |

**Most of the gain is LightGBM's**: +4.43% of +5.88%. DCNv2 alone is
−2.46% against it.

**New articles gain most.** 53.4% of the customer-weeks buy an article first sold at most
28 days before. Counting only those articles, the change against v1 is
+15.60% for the blend and +15.03% for LightGBM alone.

**Customers without a purchase before** are 7.6% of the customer-weeks. For them the
change is +6.88% for the blend and +2.72% for LightGBM alone.
The group is small and its weeks differ widely, so we report these values and read nothing into
them.

**The rankers are needed.** The pre-ranker's own order scores 0.036718 on the test weeks,
less than v1.

**These weeks are easier than the validation weeks.** v1's own score differs by +19.68%
between the two. So only systems on the same weeks can be compared.

### What we expected

![Range plot. LightGBM against v1 came out at +4.43%, above its range; the longer list on new articles stayed below its range twice; the others are inside.](figures/predictions.png)

**Figure 10.** What we expected, and what came out.

Before the results we wrote down eight ranges. LightGBM did better against v1 than we had
expected. The longer candidate list did not help on new articles, where we had expected it to help
most.

### Kaggle

We sent two late submissions, both declared before the run: the blend, and LightGBM alone. Their
scores are in section 1.

- **Against v1 the blend gains +3.17%**, about half of its gain on the test weeks.
- **The second ranker has no measurable part in it.** The blend stands at +0.38% against
  LightGBM alone. The plan had said that two scores less than 1% apart cannot be told
  apart.
- **It is one week, and there is no interval around it.** A late submission has no rank either. Among
  the 2,954 teams of the final leaderboard, the score would have stood at position
  3.

### One more question: a longer candidate list

After the test weeks were opened, one more question was asked, and its answer was only reported. Would
LightGBM have done better with 1,500 candidates per customer than with 800?

- **The list holds more** of the purchases on the test weeks: +12.22 points. What is left of
  that in the 300 articles of the pre-ranker is +0.70 points.
- **The final lists are not measurably better.** MAP@12 moves by +0.14% on the
  validation weeks and +0.28% on the test weeks. Both are below our rule's
  1%, and below what another training seed moved it on the validation weeks.
- **The longer list costs more.** On the validation weeks its pre-ranking steps cost
  1.64 times as much. On the test weeks only 0.9% of the final articles come
  from the added candidates.

Detail: [the final test in the record](milestone_results_v2.md#7-stage-5-final-test-full-customer-run-and-kaggle-late-submission).

## 8. MLOps

**The locked system runs as one weekly pipeline for every customer. A week is published whole or not
at all. When we broke something on purpose, every rule held on the try that counts, and two drills
had needed another try.**

### One weekly run

![Gantt chart: first the tasks that close the week before, short in this first run, then the training of the models, then eighteen groups of customers, a few side by side, and last the publishing.](figures/tick.png)

**Figure 11.** One weekly run, task by task.

**It runs on Google Cloud.** A Vertex AI pipeline starts every task as a job of its own, from a
container image. The files lie in Cloud Storage, and the service runs on Cloud Run.

A run has two halves. The first closes the week that just ended. It takes in the purchases, measures
the lists that were served, updates the two neural recall models and keeps the training rows.

The second opens the next week. It trains the pre-ranker and the two rankers, scores every customer,
decides what to serve and publishes it. The customers are cut into eighteen groups of up to
76,222. Up to four groups are computed side by side, if enough machines are
free.

**The first run for every customer cost what was planned, but took longer.** It cost 4.14
USD, against 4.12 USD planned, and took 2 h 9 min. DCNv2 was
22.9% of that cost. The plan had counted on four groups side by side,
but only three ran at once, and machines came late. This run had no served week to close. It copied
the two neural recall models and the training rows that the final test had used.

**It gives the lists of the final test.** The week was one of the test weeks. LightGBM's list is the
same for all 68,984 customers who bought in it, and the blend's for
68,983.

**The next run also closed the week that the first had served.** It was stopped once and finished by
a resume: 1 h 7 min and 2 h 21 min, 4.96 USD together. A run that
closes a week and is not stopped is planned at 4.31 USD.

### A release, its rollback, and the service

**A release is one unit.** It names the week's lists and rankers by their hash, 618
files of them. It also names the recall models, what the neural ones were updated from, and every
lock and setting. It must pass fourteen checks; the two releases for every customer passed
the thirteen that existed then. If one fails, nothing is published, and last week's
lists stay.

**A rollback moves one pointer**, and all parts of a release move together. On a copy of the system we
moved it back and forward while 485 requests arrived, and none failed. The service served
the other release after 42.2 and 44.5 seconds. It looks for a new one every
60 seconds.

**If DCNv2 fails, every customer gets LightGBM's list.** No week gives some customers one and some the
other.

**The service only looks lists up.** 105 of its answers were compared with the
release, and all are equal. Load was not tested.

### The same week trained twice

If the same week is trained twice, the lists should be the same. Otherwise nobody can check a release
by making it again.

**At first they were not.** 4.3% of all customers got another list. For most of them only
the order changed; 0.7% got another article. The sequence model's weekly update on a
GPU came out differently each time. The update was made repeatable, which costs almost no time: its
training takes 1.07 times as long. On one validation week its noise had moved
MAP@12 by 0.01% only.

**Now they are, except for a few.** Both repeats after that ran on 68,984 customers:

- In the first, one week was trained twice. All 68,984 lists came out the same.
- In the second, two weeks were trained again by later code. The blend's list differed for
  three customers in one week and for one in the other.
- LightGBM's lists were the same for all 68,984 each time.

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
- **the share of the rankers' gain**: the sequence model's score makes 8.3% to
  12.4% of the pre-ranker's.

The limits for fifteen such signals were computed once, from up to fourteen past weeks, by
a formula that was fixed before. A signal beyond its limit writes an alert and stops nothing.

**Alerts reach a person.** The logs are watched by ten policies, for alert lines and for runs
that failed. One of them watches v1's job, and the drills provoked all the others. Each opens an
incident and sends an email. In the drills, 33 such lines opened 25 incidents,
each 10.0 to 52.0 seconds after its line. The other lines came while
an incident was open or just closed.

**A cancelled run raises no alert.** Its end is not logged as an error, so nobody is told that the
week is missing.

### The drills

We broke something on purpose, each time in a copy, and judged what happened by rules that were
committed before the run.

| What we broke | What had to happen | What happened | Rules held |
|---|---|---|---|
| The new purchases arrive cut short | the run refuses the week | 81,887 lines, 30.6% of a usual week: refused, nothing kept | 7 of 7 |
| DCNv2's training fails | LightGBM's list for everyone, and a release that says so | all 105 answers checked came from LightGBM | 9 of 9 |
| DCNv2 fails for one group of customers | the same, never a mixture | the finished blends of the other groups were not served | 9 of 9 |
| One customer's list is one article short | the release is refused | refused by the one check made for it | 8 of 8 |
| One group's record names last week's pre-ranker | the release is refused | refused by the one check made for it | 8 of 8 |
| One group's record names another sequence model than the release does | the release is refused | refused by the one check made for it | 8 of 8 |
| The release is moved back and forward while requests arrive | no request fails | 485 requests, none failed | 11 of 11 |
| One channel's recall is low for the third week, after weeks that were made up | one alert, and nothing else | one alert | 7 of 7 |
| A published week is withdrawn | its two neural recall models are made again, and are equal | equal in every tensor | 8 of 8 |
| A task is killed at its time limit | the next run does only what is missing | 180 files equal the final test's | 6 of 6 |
| A run costs more than its worst case (its cost was made up) | one alert; the week is published | 1.99 USD against 1.45: one alert | 4 of 4 |
| A sequence model that is a month old, and every record names it | a signal is raised | raised, but the week was published: 99.7% of its lists were other ones | 7 of 7 |
| The same model, one week old | the run stops | stopped after 7.1 minutes | 7 of 7 |

The last column is that of the try that counts: 99 of 99 rules in
all. Two drills had needed more than one. The rollback passed on try three, and DCNv2's
failure for one group on try two. The fault lay in the drill's own set-up each time.

### What we had not planned for

- **Tasks side by side wrote into one table**, and one of them failed on it. Now every task writes a
  file of its own.
- **A time limit was too short at full size.** It rested on an estimate, and the small run before
  had not shown the problem. The step that collects training rows was planned at 20
  minutes and was stopped after 1 h 1 min. One resume of 2 h 21 min finished the week,
  and computed no finished task again. Rewritten, the step reads its 73.7 GiB in
  7 min.
- **Some monitoring rules were not applied.** The first code did not run the rules that need earlier
  weeks. Reading the code showed it, and it was corrected. The runs could not show it, because there
  were too few weeks.
- **A sequence model one to three weekly updates old raised no signal.** Now every task that opens
  one of the two neural recall models asks its file for the week it was trained on. At full size, a
  wrong file found by the task that updates it would cost about 0.25 USD, and one
  found only by the last check about 4.22 USD.
- **A stop at the wrong moment would need a person.** The last task writes the release and then
  moves the pointer to it. If it ends in between, the week counts as made, and no later run repairs
  it. This was found by reading the code; it never happened.
- **Two acceptance rules were wrong** and had to be corrected after a result. The rows that failed
  first stay recorded as failed.

### At which scale each property was shown

| Shown for all 1,371,980 customers | Shown on 68,984 customers | Held by tests only |
|---|---|---|
| two weekly runs, each started by its schedule and each published | a release refused by three of its checks, in its last task alone; a release without DCNv2 | refusal by the other checks of a release |
| a stopped week finished by one resume | a week refused because its purchases arrive cut short; a task killed at its limit | an update that learned nothing is not kept |
| thirteen of the fourteen checks of a release, passed by both | a withdrawn week's two neural recall models made again | a wrong file of the two-tower model stops the run |
| a rollback while requests arrive, on a copy | the repeatable update; weeks trained twice, with the same lists for all but a few | two attempts are never mixed in one release |
| the service's answers | the signals that catch an old model; the check of its week; the alerts | closing a week that was served without DCNv2 |
| | the rewritten step inside a run; at full size it ran as a job of its own | |

**The code changed after the two full runs**, and they were not run again. Inside a weekly run, the
later fixes were shown on 68,984 customers only.

**Designed and not built**: a weekly schedule in production; catching up after more than one missed
week; a check that an update learned from the right week's rows; refusing to go on with a run that
read a release withdrawn since; limits of the signals from weeks of every customer; alerts on the
service's errors and speed; online experiments.

### What is left in the cloud

At the end the cloud was cleaned up, by lists that were agreed before: 54,596 files and
108 images were deleted. 5,789 files and 15 images stay,
nine of the images for v1's demo. Among the files are both releases with their models,
the training rows and models that a next weekly run would start from, the predictions of the test
weeks and of the Kaggle week, the locked models and the inputs. The service answers from the later
release.

One small table that such a run also reads had been overlooked: it was deleted on
25 Dec 2026, found on 28 Dec 2026 by an independent reading, and brought back the
same day, within the seven days for which the bucket keeps a deleted file.
[A committed table](../../results/v2_s7_m4/what_a_run_reads.csv) lists what such a run reads and
does not make itself, and what of it is still there. Not kept, by decision, are the last week's
candidates and features of every customer: a further run learns from that week, and would need them
computed again.

Detail: [MLOps in the record](milestone_results_v2.md#10-stage-6-mlops-for-v2),
[the design of the weekly run](mlops_v2.md#4-the-tick),
[what is designed and not built](mlops_v2.md#16-what-is-designed-and-not-built).

## 9. Cost

**By our own count, all of v2 cost 86.23 USD. Machine time was billed as computed. What we had
left out was mostly storage.**

A computed cost is a job's run time at the list price of its machine, and a small fee for each
pipeline run. Jobs without a GPU ran on a `c4-highcpu-16`, jobs with one on an `n1-standard-8` with an
NVIDIA T4. A bill is what the cloud project used, at its prices. It covers v1's demo too.

![Bar chart of the computed cost by stage: MLOps 21.02, ranking 19.28, recall 19.15, final test and Kaggle 12.43, pre-ranking 11.67 USD. Below it the two bills: machine time as computed, storage and the like on top, the GPUs missing.](figures/cost.png)

**Figure 12.** The computed cost by stage, and the two bills against it.

| Stage | Jobs | Hours without GPU | Hours with GPU | Computed USD |
|---|---|---|---|---|
| Cloud set-up, v1 measured again | 20 | 3.1 | 0.2 | 2.62 |
| Recall | 91 | 16.1 | 7.8 | 19.15 |
| Pre-ranking | 50 | 9.4 | 5.1 | 11.67 |
| Ranking | 84 | 17.2 | 6.9 | 19.28 |
| Final test and Kaggle | 136 | 13.7 | 2.1 | 12.43 |
| MLOps, with 33 pipeline runs | 533 | 19.9 | 5.3 | 21.02 |
| Clean-up | 2 | 0.1 | | 0.07 |
| **All** | **916** | **79.5** | **27.4** | **86.23** |

### The bills

**Machine time was billed as computed**: 74.07 USD against 74.14, a
difference of −0.09%. The bills are in another currency, and we read its rate from the price
of one machine on the bill itself. So the hours are the safer check. The billed core hours differ from
the jobs' own by −0.09%. The fees of the runs were billed too: 0.96 USD
against 0.99.

Over the days of both bills we had computed 86.17 USD, and 92.84 USD were billed.
The exports also show savings, which they do not name; after them, 36.54 USD were left. Two
gaps lie between what we computed and what was billed, and they have nothing to do with each other:

- **17.80 USD that we never computed**, part of it for v1's demo. It is storage of images
  (6.87) and files (4.54), reads and writes (3.13), the
  jobs' disks (1.71), and small items, most of them a notebook that is no job of v2.
- **11.04 USD that no bill shows.** We had computed them for the GPUs at the list price. The
  bills have no row for a GPU, so this part could not be checked.

### What the estimates got wrong

**Whole stages cost less than planned.** Ranking cost 0.77 times its plan, the final
test 0.90 and MLOps 0.94.

**Some parts went above their highest estimate.** Nobody had done the same work before, so each
estimate was derived from other or smaller jobs.

- The last job of a recall search ran 1.90 times as long as that, and the search passed
  its cost limit.
- The trainings of the sequence models cost 3.08 USD, against 2.84 at most. One
  epoch on a CPU, run for comparison, took 1.88 times its estimate.
- One step of the weekly run was planned at 20 minutes and was stopped after
  1 h 1 min (section 8).

### At rest

What v2 leaves in the cloud costs money every month, also when nothing runs. The clean-up took most of
it away:

| | Before the clean-up | After it |
|---|---|---|
| Files, GiB | 707.1 | 13.3 |
| Container images, GiB | 173.0 | 12.9 |
| Files, USD a month at list prices | 14.14 | 0.27 |
| Container images, USD a month | 17.25 | 1.24 |

The deleted files are kept for one more week, so that they can be brought back. That costs
3.19 USD once.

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
  second training of the same week had changed 4.3% of the lists.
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

| File | What it holds | Numbers | Shown in |
|---|---|---|---|
| `results/v2_s1_m0/bigquery_checks.csv` | the number of articles, customers and purchase lines | 5 | section 1, section 2, section 8, section 10, figure 1, figure 11 |
| `configs/preprocess.yaml` | the first day of the data | 1 | section 2, figure 2 |
| `configs/fold_manifest.yaml` | the first and last day of every week | 26 | section 1, section 2, section 7, figure 1, figure 2, figure 9 |
| `configs/selection_rule.yaml` | the rule that every choice between two options follows | 3 | section 2, section 4, section 5, section 6, section 7, figure 2, figure 3, figure 4, figure 5, figure 6, figure 7, figure 8, figure 9 |
| `configs/v2/final_eval.yaml` | the metric, the readings and the predictions of the test weeks, fixed before them | 6 | section 1, section 3, section 6, figure 1, figure 10 |
| `configs/v2/kaggle.yaml` | the Kaggle week, its two submissions, the readings and predictions fixed before them | 8 | section 2, section 7, figure 2, figure 9, figure 10 |
| `configs/v2/recall.lock.yaml` | the locked channels, and how many candidates each gives at each length of the list | 21 | section 1, section 3, section 4, section 5, section 6, section 7, figure 1, figure 3, figure 4, figure 5, figure 10 |
| `configs/v2/prerank.lock.yaml` | the locked pre-ranker, its features, its depth and its cost | 25 | section 1, section 2, section 3, section 4, section 5, section 7, figure 1, figure 2, figure 4, figure 5, figure 10 |
| `configs/v2/rank.lock.yaml` | the locked rankers, their settings, their seeds on the validation weeks, their cost | 42 | section 1, section 2, section 3, section 6, section 7, figure 1, figure 6, figure 8, figure 9 |
| `configs/v2/ranking_columns.yaml` | every feature of the rankers with its group and definition | 1 | section 1, section 6 |
| `results/v2_s2_m3/channel_recall_at_k.csv` | each channel alone, by the number of candidates | 43 | section 1, section 4, figure 3, figure 4 |
| `results/v2_s2_m3/channel_coverage.csv` | MAP@12 of each channel's own order | 2 | section 4 |
| `results/v2_s2_m3/ceiling_leave_one_out.csv` | the union without each channel, at its last step below each limit of candidates | 62 | section 4, figure 4 |
| `results/v2_s2_m3/ceiling_curve.csv` | the union of all channels that were tried, step by step as its places were given out | 32 | section 4, figure 4 |
| `results/v2_s2_m3/outside_lock.csv` | what each channel outside the union would add to it | 10 | section 2, section 4, figure 2 |
| `results/v2_s2_m3/single_vs_union.csv` | one channel, all but one, and all of them, under the same limit of candidates | 2 | section 4 |
| `results/v2_s2_m3/ceiling_reference.csv` | the union of v1's channels at v1's numbers of candidates | 2 | section 4 |
| `results/v2_s1_m1/s1m1-d-recall/recall_profiles.csv` | the union of v1's channels, cut deeper in three steps | 2 | section 4 |
| `results/v2_s2_m1/r6_base_qualify.csv` | the options tried on the two-tower model's training | 3 | section 4 |
| `results/v2_s2_m1/r6_update_values.csv` | the options of its weekly update | 2 | section 4 |
| `results/v2_s2_m1/r6_chain_selection.csv` | v2's two-tower model against v1's | 1 | section 4 |
| `configs/v2/r6_search.yaml` | the settings of that search | 1 | section 4 |
| `configs/recall/r6_twotower.yaml` | the settings of v1's two-tower model | 1 | section 4 |
| `results/v2_s2_m2/r12_chain_values.csv` | the sequence model with its weekly update against the one never updated | 1 | section 4 |
| `results/v2_s3_m0/baselines.csv` | the untrained orders on the pre-ranking weeks | 7 | section 2, section 5, figure 2 |
| `results/v2_s3_m1/search_sums_final-lightgbm.csv` | the LightGBM pre-ranker that the rule chose | 2 | section 5 |
| `results/v2_s3_m1/search_sums_L7-linear.csv` | the linear model | 1 | section 5 |
| `results/v2_s3_m1/search_sums_C1-seed4*.csv` | the small neural network, three training seeds | 5 | section 5 |
| `results/v2_s3_m1/search_sums_added-A.csv` | the LightGBM pre-ranker with the settings that were locked, on the longest list | 2 | section 5 |
| `results/v2_s3_m1/search_timing_L7-final.csv` | the computed cost of the rule's pre-ranker | 2 | section 5 |
| `results/v2_s3_m1/search_timing_L7-linear.csv` | the computed cost of the linear model | 1 | section 5 |
| `results/v2_s3_m1/search_timing_C1-seed42.csv` | the computed cost of the small neural network | 2 | section 5 |
| `results/v2_s3_m1/search_timing_added-A.csv` | the computed cost of the same LightGBM, on the longest list | 1 | section 5 |
| `results/t_phase_goals.csv` | v1's own evaluation of the test weeks, in v1's environment | 1 | section 1 |
| `results/v2_s4_m1/final_comparison_final.csv` | v1 and v2's first LightGBM rankers on the validation weeks | 12 | section 6, section 7, figure 6, figure 7, figure 9 |
| `results/v2_s4_m0/baselines_labels.csv` | the untrained orders and the upper bound on the validation weeks | 5 | section 2, figure 2 |
| `results/v2_s4_m0/panel_report_m0-panels.csv` | how many purchases the candidates and the kept ones hold, validation weeks | 1 | section 5 |
| `results/v2_s4_m1/search_decisions_final.csv` | the options tried on the LightGBM ranker, each with its decision | 33 | section 6, figure 7 |
| `results/v2_s4_m3/search_sums_diag-f012.csv` | the LightGBM ranker with the pre-ranker's score as a feature | 2 | section 6 |
| `configs/v2/ranking_dcnv2.yaml` | the first settings of DCNv2 | 1 | section 6 |
| `results/v2_s4_m2/dcn_search_decisions_blends.csv` | the options tried on DCNv2, each the mean of three training seeds | 21 | section 6, figure 8 |
| `results/v2_s4_m2/dcn_search_sums_*-*.csv` | every training of those options, one seed at a time | 18 | figure 8 |
| `results/v2_s4_m3/dcn_search_sums_*-*.csv` | the locked DCNv2 with item embeddings and with attention, one seed at a time | 6 | figure 8 |
| `results/v2_s4_m2/dcn_sums_ref-V*.csv` | DCNv2 at its first settings, three training seeds | 6 | section 6, figure 8 |
| `results/v2_s4_m3/final_overlap_arms.csv` | how many articles the lists of two rankers share | 4 | section 6 |
| `results/v2_s5_m0/t_table.csv` | the test weeks without any label, customers and candidates per week | 16 | section 1, section 2, section 3, section 7, figure 1, figure 2 |
| `results/v2_s5_m1/s5m1-eval/final_eval_t.csv` | the one evaluation of the test weeks, every order and stage by week | 66 | section 1, section 2, section 3, section 5, section 7, figure 1, figure 9, figure 10 |
| `results/v2_s5_m1/s5m1-eval/final_eval_t_verdicts.csv` | the readings of that evaluation, made by the plan fixed before | 2 | section 7, figure 10 |
| `results/v2_s5_m4/kaggle_verdict.csv` | the Kaggle scores and the readings fixed before them | 9 | section 1, section 7, figure 9, figure 10 |
| `results/v2_s5_m4/kaggle_position.csv` | where each Private score would stand on the recorded final leaderboard | 4 | section 1, section 7 |
| `configs/v2/depth_followup.yaml` | the plan of the deeper list and what was expected of it, fixed before | 10 | section 4, section 7, figure 10 |
| `results/v2_s5_m3/s5m3-depth/depth_readings_eval-V.csv` | the deeper candidate list on the validation weeks | 5 | section 7, figure 10 |
| `results/v2_s5_m3/s5m3-depth/depth_readings_eval-T.csv` | the deeper candidate list on the test weeks | 5 | section 1, section 7, figure 10 |
| `results/v2_s5_m3/s5m3-depth/depth_values_eval-T.csv` | every measure of the deeper list on the test weeks | 5 | section 1, section 7 |
| `results/v2_s5_m3/depth_costs.csv` | the computed cost of the deeper list | 3 | section 7, figure 5 |
| `configs/v2/tick.yaml` | the weekly pipeline, its shards, its limits | 8 | section 8, figure 11 |
| `results/v2_s6_m2/jobs.csv` | every task of the two ticks for all customers, with its times and computed cost | 13 | section 1, section 8, section 9, figure 11 |
| `results/v2_s6_m2/job_plan.csv` | what the two ticks were planned to take and cost | 2 | section 8, section 9 |
| `results/v2_s6_m2/state_records/s6m2-pipeline/results/acceptance_full-t4.csv` | the first weekly run for all customers against the final test | 2 | section 8 |
| `results/v2_s6_m2/state_records/s6m2-pipeline/results/acceptance_full-k2.csv` | the second tick against the run behind the Kaggle files | 4 | section 8, section 10 |
| `results/v2_s6_m2/state_records/s6m2-pipeline/releases/2020-09-23-a1/manifest.json` | the manifest of the release that serves now | 1 | section 8 |
| `results/v2_s6_m5/state_records/s6m5-smoke/results/release_checks.csv` | the checks a release must pass, as the last code makes them | 1 | section 8 |
| `results/v2_s6_m2/state_records/s6m2-pipeline/results/release_checks.csv` | the checks that the two releases for every customer passed | 1 | section 8 |
| `results/v2_s6_m3/state_records/s6m3-move/results/move_timing.csv` | the step that did not fit, timed again at full size after its rewrite | 3 | section 8 |
| `results/v2_s6_m3/state_records/s6m3-r12/results/repeats_spread.csv` | three trainings of the sequence model's update, scored on one validation week | 1 | section 8 |
| `results/v2_s6_m3/state_records/s6m3-r12/results/repeats_decision.csv` | the update made repeatable, and what that costs | 1 | section 8 |
| `results/v2_s6_m3/state_records/s6m3-smoke2/results/acceptance_repeat-k.csv` | one week trained twice after that change | 3 | section 8 |
| `results/v2_s6_m5/state_records/s6m5-smoke/results/acceptance_repeat-smoke.csv` | the last test week and the Kaggle week trained once more, by the last code | 7 | section 8 |
| `configs/v2/score_source_limits.yaml` | the limits of the score sources' signals | 2 | section 8 |
| `results/v2_s6_m3/state_records/s6m3-history/results/history_gains.csv` | the share of each score source in the gain of the models | 2 | section 8 |
| `results/v2_s6_m5/service_check.csv` | the live service's answers against the release | 1 | section 8 |
| `results/v2_s6_m4/policies_2026-12-23.csv` | the alert policies | 1 | section 8 |
| `results/v2_s6_m4/alerts_*.csv` | every alert line of the drills and the incident it opened | 4 | section 8 |
| `results/v2_s6_m*/acceptance_s6m*-drill-*.csv` | what each drill had to show, and what it showed | 41 | section 8 |
| `results/v2_s6_m4/reached_s6m4-drill-5-r3.csv` | the requests to the service while the release was changed | 1 | section 1, section 8 |
| `configs/v2/drills.yaml` | the drills and their rules, fixed before they ran | 1 | section 8 |
| `results/v2_s6_m5/stop_costs.csv` | what a wrong checkpoint costs, by where it is found | 2 | section 8 |
| `results/v2_s7_m0/lists.csv` | how many objects were kept and deleted | 2 | section 8 |
| `results/v2_s7_m0/image_lists.csv` | how many images were kept and deleted | 2 | section 8 |
| `results/v2_s6_m5/bucket_states.csv` | the bucket before the clean-up | 2 | section 9 |
| `results/v2_s7_m0/storage_after.csv` | the storage after the clean-up | 4 | section 9 |
| `results/v2_s7_m0/registry_stored_size.csv` | the image registry's stored size, each time it was read | 3 | section 9 |
| `results/v2_s1_m*/jobs.csv` | every job of the set-up | 11 | before section 1, section 1, section 9, figure 12 |
| `results/v2_s2_m*/jobs.csv` | every job of recall | 15 | section 1, section 9, figure 12 |
| `results/v2_s3_m*/jobs.csv` | every job of pre-ranking | 10 | section 1, section 9, figure 12 |
| `results/v2_s4_m*/jobs.csv` | every job of ranking | 11 | section 1, section 9, figure 12 |
| `results/v2_s5_m*/jobs.csv` | every job of the final test and Kaggle | 11 | section 1, section 9, figure 12 |
| `results/v2_s6_m*/jobs.csv` | every job of MLOps | 12 | section 1, section 9, figure 12 |
| `results/v2_s7_m*/jobs.csv` | every job of the clean-up | 7 | section 1, section 9, figure 12 |
| `results/v2_s7_m0/deletions.csv` | every run of the clean-up that deleted files | 1 | before section 1 |
| `results/v2_s7_m0/images_keep.csv` | the images that were kept, and why | 1 | section 8 |
| `results/v2_s7_m4/restore.csv` | the one deleted file that was brought back, and when | 3 | section 8 |
| `results/v2_s2_m*/job_plan.csv` | the plans of two parts of the recall stage, each written before its jobs | 5 | section 9 |
| `results/v2_s4_m*/job_plan*.csv` | the job plans of ranking, each written before its first job | 2 | section 9 |
| `results/v2_s5_m*/job_plan*.csv` | the job plans of the final test and Kaggle | 6 | section 9 |
| `results/v2_s6_m*/job_plan*.csv` | the job plans of MLOps | 4 | section 9 |
| `results/v2_s5_m4/billing_compare.csv` | the bill of every stage before MLOps, against the computed cost | 23 | section 1, section 9, figure 12 |
| `results/v2_s6_m5/billing_compare.csv` | the bill of MLOps, against the computed cost | 25 | section 1, section 9, figure 12 |
| `results/v2_s5_m4/billing_hours.csv` | the machine hours of the first bill, against those of the jobs | 3 | section 9 |
| `results/v2_s6_m5/billing_hours.csv` | the machine hours of the second bill, against those of the jobs | 3 | section 9 |
| `configs/v2/union_search.yaml` | how places were given to the channels | 1 | section 4 |

How each kind of number is written:

| What is written | Its form | For example |
|---|---|---|
| MAP@12 | six decimals | 0.020214 |
| a Kaggle score | five decimals, as Kaggle gives it | 0.03714 |
| a relative change | percent, two decimals, with its sign | +3.87% |
| a spread | percent, two decimals, no sign | 1.58% |
| a share of the purchases found (recall) | percent, two decimals, no sign | 15.20% |
| a difference of two such shares | points, two decimals, with its sign | +0.71 points |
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
