# hm-recsys v2 — report

> **The final test of v2 has run once on T1–T4** (v2-s5-m1, §7.2), and the two Kaggle late submissions were made on 2026-12-16 (v2-s5-m2); their scores were read in v2-s5-m4 (§7.3). The depth-1,500 follow-up (v2-s5-m3, §7.4) was added after the T weeks were opened and is reported only. **Stage 5 is closed** (§7.5), and so is **stage 6** (§10.6, §10.7); §9 sets the computed costs of both against their bills. The measurements of the cloud environment (v2-s1-m0), the v1 baseline and recall diagnosis on the v2 runtime (v2-s1-m1), and the GPU profile's benchmarks (v2-s1-m2) exist; they are in §3. The recall search of R7–R11 on D1–D4 (v2-s2-m0) is in §4.1, and the search of R6, the first models v2 trained, in §4.2 (v2-s2-m1); the search of R12 (v2-s2-m2) is in §4.3, and the union of the twelve channels, its lock and the frozen candidates of the F and V weeks (v2-s2-m3) in §4.4; §4.5 closes stage 2. Stage 3 (pre-ranking) is in §5: its table, samples and baselines (v2-s3-m0) in §5.1, the search of the two learned arms (v2-s3-m1) in §5.2, the lock and the top-300 panels of F1–F4 (v2-s3-m2) in §5.3, and its close in §5.4. Stage 4 (ranking) is in §6: the V weeks' panels, the wide table and the baselines (v2-s4-m0) in §6.1, the search of the LightGBM ranker (v2-s4-m1) in §6.2, phase A of DCNv2 (v2-s4-m2) in §6.3, its phase B, the search, in §6.4, the arms side by side and the lock of the ranker (v2-s4-m3) in §6.5, and the close of stage 4 in §6.6. Stage 5, the final test, is in §7: the stage-5 path, its rehearsal on V4 and the frozen predictions of T1–T4 (v2-s5-m0) in §7.1, the one evaluation of T1–T4 (v2-s5-m1) in §7.2, the full-customer run of the Kaggle week (v2-s5-m2) in §7.3, the depth-1,500 follow-up (v2-s5-m3) in §7.4, and the close of stage 5 (v2-s5-m4) in §7.5. Stage 6, MLOps for v2, is in §10: the design and the trial of the orchestrator (v2-s6-m0) in §10.1, the tick as a pipeline, rehearsed in buyers mode on T4 (v2-s6-m1), in §10.2, the two full-customer ticks, the releases and the service (v2-s6-m2) in §10.3, the tick's fixes, its monitoring and R12's reproducibility (v2-s6-m3) in §10.4, the alert policies and the nine drills (v2-s6-m4) in §10.5, the close of stage 6 in §10.6, and the two checks of a chain's checkpoint (v2-s6-m5) in §10.7. Stage 7 is in §11: the clean-up of the cloud (v2-s7-m0) in §11.1, the documents at their final places (v2-s7-m1) in §11.2, the final report of v2 (v2-s7-m2) in §11.3, the design document, the code map, the front page and the Word version (v2-s7-m3) in §11.4, the one table that the clean-up should have kept (v2-s7-m4) in §11.5. The compute and cost of every milestone are in §9, with the two bills, the bucket's states and what is at rest after the clean-up. A stage's section is written when its results exist, from result tables only. The design is `docs/proposal.md`; the report of v1 is `docs/v1/final_report.md`.
> The documents got their present places on 2026-12-26 (v2-s7-m1). Older text here still writes the old paths; [`docs/README.md`](../README.md) says what each one means now.

---

## 1. Summary

The cloud environment of v2 runs the v1 configuration on Vertex AI custom jobs: on `c4-highcpu-16`, a tick of the weekly pipeline took 13 to 17 minutes, and V1 equals the stage-1 record within 0.015% on every acceptance quantity (§3.1). With 13 threads, V1–V4 equal the stage-1 record within 0.45% on every acceptance quantity (MAP@12 of V3), and the six v1 channels on D1–D4, cut to v1's quotas, reproduce v1's D-week record within 0.006%. On D1–D4, the union recall rises from 0.2524 at v1's quotas (307 candidates per query) to 0.4427 at the maximum cutoffs (1,017), while the Recall@300 of an RRF order rises from 0.2431 to 0.2612 (§3.2). A GPU profile (`n1-standard-8` with one T4) was measured against `c4-highcpu-16`. By the device rule, scoring with top-k stays on the CPU, since the T4 is slower and costs 1.16–1.87 times as much. One R6 fine-tune moves to the GPU, at a cost ratio of 0.755. The R5 fit stays on the CPU, because implicit's GPU build has no kernel for the T4. Vector scoring in v2 uses torch on the CPU, which gives numpy's lists in 0.65–0.75 of the time (§3.3). The five new channels R7–R11 were searched on D1–D4 by the union recall each adds to the six v1 channels. The rule replaced the defaults of R7 (+71.6%), R8 (+36.7%), R9 (+8.6%) and R10 (+26.6%), each higher in all four weeks, and kept R6's pool. R11 was left to the user, who chose its global three-day momentum (+1.8%, higher in two weeks, the best on the customers without history and on the new articles). At their maximum cutoffs the selected configurations add between 0.0080 (R9 at 200) and 0.0257 (R7 at 200) to the union recall of the six v1 channels (§4.1). R6 was then searched and retrained on a T4 (§4.2): of six single changes to v1's settings, only a history of 50 purchases instead of 20 beat the baseline by more than the seed-to-seed margin (+9.22% at epoch 2, higher in all four weeks), and a weekly fine-tune at learning rate 3e-4 beat v1's 1e-4 (+1.05%, higher in all three weeks). This R6, with the age bucket as its only customer field, adds 0.103747 to the union recall of the other five v1 channels against 0.096081 for v1's R6 (+7.98%, higher in all four weeks), so it replaces v1's R6. With it in the base, every selection of R7–R10 still holds, and R11's outcome is as before. The 34 jobs of the search cost 6.00 USD (computed). R12, the sequential channel, was then ported and trained on the T4 (§4.3): GRU4Rec with the content projections and a history of 50 beat the reference's SASRec default by 6.10% (higher in all four weeks) in the union recall it adds to R1–R5 and v2's R6, and a weekly update at learning rate 1e-4 with one epoch was chosen; but R12 without any update adds 15.50% more on D2–D4 than the default update, because an update makes its lists more like the base's. About 84–87% of R12's hits are also hits of v2's R6. To the end of v2-s2-m2, v2 has run 89 jobs, 7.9 GPU hours and 11.3 CPU hours, for 15.50 USD computed of its budget of 100 USD; the last milestone's total came within its plan, though its trainings cost about twice the plan's low end and its measuring less (§9). The union of the twelve channels was measured twice on D1–D4 (§4.4); the second run, every channel generated up to 1,500 rows per query, is the one for the decision. Allocated 50 places at a time to the highest gain in union recall per added candidate, the twelve channels reach a union recall of 0.4414 at 768.3 candidates per query, 0.4895 at 986.5, 0.5245 at 1,176.7 and 0.5727 at 1,488.4. No channel reaches 1,500 places; R6 takes most (1,200 of them at 1,500), then R12 (850). At the same budget the union is 1.02–2.66% above R6 alone, R12 alone is 6.97–8.00% below R6 alone, and every channel but R6 is 1.21–5.28% below R6 alone, while the RRF Recall@300 of the union (0.2721–0.2868) is about R6's own recall@300 (0.2755). By the committed rule R7 stays at every budget and R8–R12 fail, as in the first run. The user locked the proposed union at 1,500: R1, R2, R3, R5 and R7 at 100 each and v2's R6 at 1,350. It holds 1,493.5 candidates per query with a union recall of 0.5702 on D1–D4. Its new-article recall is 0.5718, against 0.4512 for R6 alone. Since the curve has no knee, the lock holds four nested depths (800–1,500), and stage 3 chooses among them on the F weeks. Applied to the D weeks' files, the lock reproduces part A's table at every depth. The channels left out add few new candidates, or gain less per candidate than R6's last step. R12's few new rows gain more, but its whole effect stays under the rule's 1%. The frozen candidates of D1–D4, F1–F4 and V1–V4 are in a kept state, with R6's chain continued over D4–V3 and R5's factors of every generated week, and all 148 rows of their check are ok. The milestone's 22 jobs cost 6.27 USD computed of its cap of 12. The second run's 4.22 USD passed that run's cap of 4 USD, and parts B and C cost 1.01 USD against 2.84–4.46 planned (§4.4). Stage 2 cost 19.15 USD over 91 jobs (§4.5). Stage 3's first milestone (§5.1) built the pre-ranking table of F1–F4 (474.8 M rows at 390–432 k rows per second), the samples of D1–D4 and F1–F4, and the untrained baselines. On F1–F4 the union at 1,500 holds 0.5784 of the labels. The RRF order keeps 0.2631 in its top 300 and the R6 order 0.2777. The R6 order fails the new-article gate at 1,500. The RRF check of D1–D4 equals the lock's values. Its 15 jobs cost 1.31 USD of a plan of 1.78–3.72. The search of the pre-ranker (§5.2) chose LightGBM by the committed rule, with 0.31243 at 1,500 (binary, 25 trees, the base group and G3), against 0.27770 for the R6 order. Two runs the user added after the results were seen did better: A (lambdarank, 50 trees, 63 leaves, all four feature groups) scored 0.32309, +3.41% in all four weeks. The COLD-MLP, not tuned, tied LightGBM within its seed spread at about five times the cost per week. The user locked A (§5.3), with the caveat that it was chosen after the F1–F4 results were seen. By the unchanged depth rule its depth is 800, where it scores 0.32103 (0.32055 trained again at 800) and both slice gates pass, though its new-article Recall@300 is 5.8% below 1,500's. Its top-300 panels of F1–F4 equal the model's record in every week. Stage 3 cost 11.67 USD over 50 jobs (§5.4). Stage 4's first milestone (§6.1) continued R12's chain to V4 and built the V weeks' pre-ranking tables by a path that reproduces F4's table and samples bit for bit. It trained the pre-ranker for V1–V4 (F4's model trained again has the lock's sha256) and wrote their panels: pooled Recall@300 0.33183 on V1–V4, 3.5% above F1–F4's, with both gates passing in every week. The ranker's wide table (73 features over the 186.1 M rows of the eight panels) and its samples are written. Untrained, the pre-ranker's order scores 0.030259 MAP@12 on V1–V4, 7.5% below v1's trained ranker (0.032713); the upper bound given the panels is 0.333968. m0 cost 1.30 USD. The search of the LightGBM ranker on V1–V4 (§6.2) started from v1's hyperparameters on F0: 0.033040 pooled MAP@12, with a seed spread of 0.166%. Of its five stages only one change passed the 1% margin: the feature group F1 (R7's columns, `item_momentum_3d`, `icf_pair_score` and R12's `seq_dot`), +2.65% and higher in all four weeks. The learning rate, the pre-ranker's score (F2), R8's and R10's pair scores (F3), within-query z-scores, the capacity and the negatives each moved the value by less than the margin. The whole panel was 1.40% lower and lost 47% on the customers without history. The combined run of the five values above the incumbent in at least 3 weeks gave +0.20%. The selected configuration, v1's hyperparameters on F0+F1 at 400 trees, scores 0.033916: 3.64% above v1's trained ranker on the v2 runtime and 12.1% above the pre-ranker's order. It is not locked; m3 compares it with DCNv2 and the blend. m1's 20 jobs cost 10.10 USD of its cap of 15. Phase A of DCNv2 (§6.3) trained the reference repository's DCNv2 on the same inputs on the T4, with three seeds: after its 5 epochs it scores 0.033200, 0.032838 and 0.032594, 2.95–4.72% below the LightGBM arm read at 600 trees (0.034208, a reading the user chose after m1's results), with a seed spread of 1.83%, and its value falls over the epochs while its training loss falls. Yet a preliminary blend of the two (equal weights of within-query z-scores) is 0.91–1.57% above the LightGBM arm, in all four weeks for two of the three seeds: the two arms share about 7.9 of their 12 articles a query. Phase A cost 1.40 USD. Phase B (§6.4) searched the epochs, a lower learning rate, the deep branch alone, an item ID and attention over the recent purchases, three seeds a candidate, judged by their mean. Only fewer epochs passed: one epoch scores 0.033310, 1.32% above the 5-epoch reference and still 2.62% below the LightGBM arm at 600 trees. The ID lowered it (−0.48%), the attention on top of the ID added 0.14%, and the combined run (3 epochs at the rate 0.0005) came 0.97% above, below the rule's 1%. Every blend but one is 1.06–1.52% above the LightGBM arm in all four weeks; the highest, the combined run's, is not the selected DCNv2. Phase B cost 3.03 USD. m3 (§6.5) put the arms side by side and locked the ranker. Two DCNv2 runs added after phase B's results, the item ID and the attention on C's training (3 epochs at the rate 0.0005, the DCNv2 arm the user chose after the results), stayed below C (−1.01% and −0.93%), so the lock was written with C. By the registered rule the blend of S2-f1 at 600 trees and C serves: the mean of its three seeds' blends is 0.034729, 1.52% above S2-f1 at 600 trees (0.034208) and higher in all four weeks, and the served model, seed 42's, scores 0.034793. Over v1's trained ranker on the v2 runtime (0.032724), v2's ranker is +3.64% like-for-like (both read by v1's rule) and +6.13% with the two choices made after results (the 600 trees and the blend with C). Of the four feature groups, F2, the pre-ranker's score, is the one that lowers them together: on top of F0+F1 it is 1.70% lower at 600 trees, while F3 is neutral. S2-f1's seed spread at 600 trees is 0.481%. The lock `configs/v2/rank.lock.yaml` was written once from committed tables, and its check scored V1–V4 again from the locked models: every sum equals its record exactly, the DCNv2 arm's too. m3 cost 3.45 USD of its cap of 7, and stage 4 19.28 USD of its cap of 30 (§6.6). Stage 4 is closed. v2 so far: 245 jobs and 52.72 USD (§9).

Stage 5 (§7) tests the locked system once on T1–T4. Its first milestone, m0 (§7.1), built the stage-5 path from the code of stages 2–4 and rehearsed it on V4 against every record. Everything compared reproduced, including what was named as not comparable bit for bit: R5's refit gave part C's list, and the DCNv2 arm trained again scored within 5.2e-6 of its kept scores. The evaluation's code reproduced the lock's MAP@12 on V4 within 3.9e-16. m0 then ran the path for T1–T4 up to frozen predictions: 310 files with their sha256, five orders for each week. A label-free table of the T weeks found no gross break. Their inputs drift with the season: more new articles and fewer customers with a history than in V1–V4. One conflict was in the approved design: the chains' update code, reused unchanged, recorded counts and training losses of T1–T3's updates. They stay unread until m1's evaluation (§7.1). m0 cost 2.62 USD of its cap of 8, over 37 jobs. **The one evaluation of T1–T4** (m1, §7.2) ran once through the gate, after v1's ticks T1–T4 on the v2 runtime. T1–T4 is used data: v1 read its labels before, and the Kaggle submission is the only number on data nobody has looked at. Pooled MAP@12 on T1–T4:
- the locked ranker, the blend: 0.041464;
- the LightGBM arm alone: 0.040898;
- the DCNv2 arm alone: 0.039891;
- v1 on the v2 runtime: 0.039163, within 0.08% of stage 1's record of 0.039194; each tick's own value equals the evaluation's exactly.

Every order scores 14.5–21.4% higher on T1–T4 than on V1–V4, v1 too, so the weeks are easier.
- **The step to the LightGBM arm held**: +4.43%, against +4.53% on V1–V4. That is above the advisor's prediction of 2–4%.
- **The step to the blend shrank**: +1.39%, against +1.71% for the served seed on V1–V4. That is inside the prediction of 0.5–1.5%.
- **Both descriptions are true**: "the blend holds" and "v2 is above v1" (+5.88%), each higher in all four weeks.
- **m2 will submit two files** (the user's decision 1 of 2026-12-14, which replaced the one-submission rule of `configs/v2/final_eval.yaml`): the blend, whose Private score is v2's Kaggle number, and the LightGBM arm alone, as a comparison only.
- **The new articles**: 53.4% of T's queries buy one, against 36.6% of V's. On them, the LightGBM arm is 15.03% above v1. The DCNv2 arm loses most there (−3.42% against LightGBM alone, +0.17% on V). The report reads these two as an interpretation, not a finding.

m1 cost 0.97 USD of its cap of 3, over 6 jobs.

**The full-customer run of the Kaggle week** (m2, §7.3) predicted all 1,371,980 customers of `sample_submission.csv` for the week from 2020-09-23. The week has no labels, so no metric of it exists in the project. Every model was trained once on T1–T4, by the three locks. 18 shards of 76,222 customers then ran m0's path unchanged.
- **The rehearsal** ran the full-customer path at T4's anchor with m0's frozen models, on the shards that hold 7,698 of T4's buyers. Every input and output equals m0's bit for bit: the user vectors, the six channels, the float sums, the panels, both Top-12s and DCNv2's scores. Nothing depends on which other customers are queried.
- **The two files**, the blend and the LightGBM arm alone, passed every structural check and the round trip. They are in m2's state, not in the repository.
- **The label-free table**: the Top-12s of K hold fewer new articles than T4's (0.304 against 0.390 for the blend), and the two files share 10.45 of 12 articles a customer.
- **One breach of the rule for the files**: copying m2's records began to copy the two files to the laptop. It was stopped; two partial copies stayed in a git-ignored folder and were removed on 2026-12-15 by the user's decision, and the command now excludes them.

m2 cost 4.44 USD of its cap of 10, over 50 jobs.

**The depth-1,500 follow-up** (m3, §7.4) was added after the T weeks were opened, as one configuration, reported only. It asked whether the LightGBM arm would be higher had the pre-ranker's lock said depth 1,500 instead of 800. Only the depth changed: run A trained and cut at 1,500, then S2-f1 at 600 trees. The control is the record.
- **The control check passed bit for bit**: m3's code at 800 reproduced V4's table, samples, pre-ranker, panel, wide table and S2-f1's model, and V4's sum of AP@12 with a difference of 0.
- **By the registered rule, depth 1,500 has no detectable effect.** On V1–V4 the mean of three seeds is 0.034154 against 0.034106 (+0.14%); on T1–T4 seed 42 scores 0.041014 against 0.040898 (+0.28%). Both are higher in all four weeks and under the seed spread of 0.48%.
- **The pooled predictions held; the new-article predictions were wrong.** The deeper union holds 25–28% more of the labels, and the pre-ranker's new-article Recall@300 rises 8.2–8.5%. But the new-article MAP@12 moves −0.66% (V) and +0.09% (T), against +1% to +3% predicted. Fewer than 1% of the Top-12 rows come from beyond depth 800.
- **The cost**: on V the pre-ranking steps cost 1.64 times as much at 1,500, 0.037 USD a week more.
- **Three jobs failed on bugs in m3's new code** and ran again after the fixes. One was the evaluation, which passed the memory line after writing its tables; its rerun reproduced them row for row. `eval-T` ran once.

m3 cost 4.40 USD of its cap of 10, over 43 jobs.

**The Kaggle verdict** (m4, §7.3). The blend's Private score is 0.03714 and the LightGBM arm's 0.03700, against v1's recorded 0.03600.
- **By `configs/v2/kaggle.yaml`**, the blend is above v1 on the Kaggle week (+3.17%), and the blend and the LightGBM arm cannot be told apart on it (+0.38%). Both of the advisor's predictions are inside their ranges.
- **On the unseen week**, the step from v1 holds, and the blend's step over the LightGBM arm does not; on T1–T4 and V1–V4 both held. The single week is not compared with the pooled values.
- **The position**: 0.03714 would stand at position 3 of the 2,954 teams of the final private leaderboard, a late submission, not an official rank.

**The bill** (m4, §9). It is the project's billing export from 2026-12-01, in Australian dollars.
- **The machines**: the billed hours of the C4 and N1 machines equal the jobs' hours. At the rate the export gives (1.506433 AUD per USD), their SKUs charge the list prices the computed cost used, the C4's included.
- **The T4**: its 22.1 hours have no row in the export.
- **Left out of the computed cost**: 14.41 AUD (9.57 USD) of the period's bill — the image registry, the buckets' storage and operations, the jobs' boot disks, and a Colab runtime. A plan should add about 5% to a computed cost for the disks and operations, plus the storage at rest.
- **The bucket** holds 332.65 GiB (about 6.65 USD a month). 141.50 GiB of it are states nothing reads any more; the user decides about them.

**Stage 5 is closed** (§7.5): 136 jobs and 12.43 USD of its cap of 20. Stage 6 starts from K's models and the full-customer prediction set in `states/s5m2-kaggle`. v2: 381 jobs and 65.15 USD computed of its budget of 100 (§9).

**Stage 6** (§10) runs v2's weekly tick as a pipeline; nothing of the system changes. Its first milestone, m0 (§10.1), wrote the design (`docs/mlops_v2.md`) and tried the orchestrator, Vertex AI Pipelines, with a toy pipeline that computes nothing of the system. It ran three times: by hand with a task that fails on purpose, by hand again on the same state, and by a schedule.
- **Every point the trial had to show held.** Each task ran as a custom job with the settings of a `v2-submit` job, and the GPU task saw the T4. Outputs reached the next task and the loop, an empty list included. The loop ran at most 3 at once, and the condition ran one branch. A failure left the independent tasks to finish and ran the task after it. A second run skipped every finished task by the project's state. The schedule started one run, as the pipeline account. A task's JSON line arrives in Cloud Logging as `jsonPayload`. Every custom job of a run was ours, and the runs needed no permission beyond the least-privilege roles, except one grant to Vertex AI's service agent.
- **What m1 needs from it**: a C4 task names its boot disk (`hyperdisk-balanced`); a task's id is a signed integer, which keys its work; a schedule's cron has no time-zone prefix; a task waited up to 11 minutes for its machine.
- **The cost**: 30 custom jobs in 5 runs, 0.33 USD computed (1.15 USD counting each job from its creation) of m0's cap of 1.5. v2: 411 jobs and 65.48 USD computed of its budget of 100 (§9).

Its second milestone, m1 (§10.2), ran the tick as a pipeline on a state of its own, rehearsed in buyers mode: the T4 tick from a bootstrap of frozen files, then a close-only tick at K's anchor that closed T4.
- **Every rule of the acceptance held.** The T4 week's 17 compared files and folders equal stage 5 m0's by sha256. T4's AP@12 sums of the five orders, DCNv2 and the blend included, equal the one evaluation's records with relative difference 0.0. T4's samples equal those of the Kaggle week's run by sha256. The chains' updates on T4 met the label-free chain rule against K's models.
- **A failure injected inside o5-shard resumed both ways**: the rerun skipped the 9 finished tasks by their records and o5-shard's 13 finished steps by theirs, then published the rehearsal release, whose ten checks passed. T4's labels were read twice inside the pipeline, by c2-evaluate and c3-samples, each through stage 6's door and recorded first.
- **The probe**: a fourth C4 job waits for the quota instead of failing, so m2's loop runs four shards at once.
- **Three attempts failed on bugs of the tick's code** (the plan's quotes in a job request, two tasks appending to one table through the bucket's mount, a field read from a manifest that has none); each was fixed and the attempt superseded. The rule behind the second, **no two tasks that can run at the same time write the same object**, is now the design's.
- **The cost**: 57 custom jobs, 1.12 USD computed (2.52 USD counting each job from its creation) of m1's cap of 3. v2: 468 jobs and 66.60 USD computed of its budget of 100 (§9).

Its third milestone, m2 (§10.3), ran the tick for all 1,371,980 customers in 18 shards, twice, each started by its own schedule: the T4 tick, and the K tick, which closed T4. Before them the same code ran on T4's 68,984 buyers only.
- **Both releases are published** and serve the blend. T4 and K equal the records of stage 5 by the rules of `docs/mlops_v2.md` §14.2. Two of those rules were corrected after a result, because two trainings of one week, or two batches of one encoder, do not give the same last digits; the rows that failed first stay recorded as failed.
- **The K tick was cancelled at `c3-samples`' limit of 60 minutes and finished by one resumed hand run**, which computed no finished task again. Moving the closed week's buyers out of 80 GB of shard tables must change before another full-customer tick.
- **What a second training of the same week changes**: 4.3% of the 1,371,980 lists of each arm. For most of them only the order moves; 0.7–0.9% of the lists get another article, almost always one. Every difference that was traced comes from R12's update.
- **The service of v2 answers from the published release**: 100 known customers got their 12 articles of the release, and 5 unknown ids the fallback list. Its first start was refused for one storage permission, which the user granted.
- **The cost**: 179 custom jobs, 11.71 USD computed (17.15 USD counting each job from its creation) of m2's cap of 16; a full-customer tick costs 4.14 USD and takes 2 h 9 min. v2: 647 jobs and 78.31 USD computed of its budget of 100 (§9).

Its fourth milestone, m3 (§10.4), fixed what the full-size ticks had shown, gave the rankers' score sources a monitoring of their own, and made R12's weekly update reproducible.
- **R12's update now gives the same model twice.** Under torch's deterministic algorithms two updates have equal tensors, at 1.07 times the training time. On V4 the old update's noise spreads the served order's MAP@12 by 0.012%, against 0.48% of LightGBM's seed noise, so no earlier conclusion changes. One week trained twice inside the tick now gives all 68,984 customers of the smoke the same lists; without the setting 1.5–1.6% of them change.
- **The move that had passed its hour takes seven minutes**: 79.14 GB in 421 s, every file equal to m2's.
- **The four retrieval scores that feed both rankers are monitored**: their update, their distribution, their strength a week late, their share of the gain. The limits were computed once from the kept weeks, by a formula fixed before any history was read. The smoke raised one flag, on a column that was right: its customers had all just bought. On customers who were not chosen by a purchase the same measure is 0.0001 against a limit of 0.1.
- **Two gaps that m1 and m2 could not show are closed**: their ticks had applied no history rule, and a failed DCNv2 would have stopped the shards instead of degrading the release.
- **The cost**: 89 custom jobs, 3.88 USD computed (6.02 USD counting each job from its creation) of m3's cap of 9. v2: 736 jobs and 82.19 USD computed of its budget of 100 (§9).

Its fifth milestone, m4 (§10.5), gave every kind of alert a policy and made nine things go wrong on purpose. Each drill ran on a state of its own, by m3's unchanged code, and was judged by rows committed before it ran.
- **Every drill passed every one of its rows.** A release whose parts do not agree is refused by the check made for it, and the service stays on the release before. Without DCNv2, every customer gets the LightGBM list. A killed or a stopped task is resumed without computing a finished unit again. A rollback and a roll forward between two releases of 1,371,980 customers failed none of 485 requests. A withdrawn week's chains, made again, came back equal in every tensor.
- **One limit was found.** The monitoring sees a stale checkpoint of R12 only from four weekly updates back on; one, two or three updates behind lie inside its limits, and the release's checks compare records, not models. The file itself names the week it was trained on, and no check read it. The next milestone built that check.
- **Every kind of alert opened its incident**, 10 to 52 s after its line. Ten policies exist.
- **The cost**: 123 custom jobs, 2.40 USD computed (4.63 USD counting each job from its creation) of m4's cap of 6. v2: 859 jobs and 84.59 USD computed of its budget of 100 (§9).

Its sixth milestone, m5 (§10.7), closed that limit. Every task that opens a chain's checkpoint now asks the file which week it was trained on, and an update that changed no tensor is not committed. A checkpoint that fails either check stops the tick, and no release is made with it.
- **Nothing else changed.** m3's smoke ran again from m5's images, two ticks for 68,984 customers. Both chains' updates are equal to m3's in every tensor, and so is every file that a CPU makes. DCNv2's training on the GPU does not repeat bit for bit: it changed one article in one customer's list of 68,984 in the K week, and the order of two neighbours for three customers in the T4 week.
- **A stale file stops the tick.** Drill 10 put the parent's file under the update's name, the one file that no signal sees. The run failed 7.1 minutes after its start, for 0.0385 USD; nothing was computed from the file and nothing was published.
- **The cost**: 55 custom jobs, 1.58 USD computed (2.76 USD counting each job from its creation) of m5's cap of 4. v2: 914 jobs and 86.17 USD computed of its budget of 100 (§9).

**The bill of stage 6's days** (§9, Table 7) is 40.7 AUD, 27.04 USD at the rate it gives (1.505317 AUD per USD).
- **A pipeline task is billed from its start to its end**, as every cost of v2 is computed. The billed machine hours equal the jobs' hours, but for three jobs that were cancelled by hand and are not billed.
- **The T4** has no row, as in the first bill.
- **Left out of the computed cost**: 12.4 AUD (8.24 USD) — the images, the buckets' storage and operations, the jobs' boot disks, network. With nothing running, the images and the v2 bucket cost about 0.95 USD a day.

**Stage 6 is closed** (§10.6): 533 jobs and 21.02 USD computed of its cap of 26. The locked system runs as a weekly pipeline that publishes releases, checks them, degrades, resumes and rolls back; two weeks of it were published for every customer, and v2's service answers from the later one.

**The clean-up of the cloud** (v2-s7-m0, §11.1). Two committed lists named every object of the v2 bucket and every image, and nothing was deleted without the user's word for the lists.
- **What went**: 54,596 of 60,385 objects (693.79 of 707.08 GiB), 108 of 123 images, the drill service and seven BigQuery tables.
- **What stays**: both published releases with their models, the frozen predictions, the Kaggle files, the locked models, the inputs, and v1's demo, untouched.
- **Every one of the eleven checks passed.** The live service gave 105 of 105 answers from an instance that started after the last deletion, and every kept object is unchanged.
- **At rest** the v2 bucket costs about 0.27 USD a month instead of 14.14, and the images about 1.24 instead of 17.25 (derived). The registry's stored size fell some hours after the images went, to 12.92 GiB (§9, Table 8).
- **The cost**: 2 jobs, 0.07 USD computed of a cap of 1. v2: 916 jobs and 86.23 USD computed of its budget of 100.

**The documents are at their final places** (v2-s7-m1, §11.2). Nine were renamed without a changed byte. One rule reads the 2,079 old paths that code, configs, results and older text still write, and a test holds it. No job ran.

**The final report of v2 is written** (v2-s7-m2, §11.3): [`docs/v2/final_report_v2.md`](final_report_v2.md), with twelve figures, for a reader who has seen nothing else of this repository. A script takes every number of it from a committed file, and a test computes all of them again. No job ran.

**The documents of v2 are complete** (v2-s7-m3, §11.4): the design as it was built ([`docs/v2/proposal_v2.md`](proposal_v2.md)), the map of the code ([`docs/code_map.md`](../code_map.md)), the front page ([`README.md`](../../README.md)) with a page on what can be run ([`docs/running.md`](../running.md)), and the Word version of the final report. No job ran.

**One table that the clean-up should have kept is back** (v2-s7-m4, §11.5). A further weekly run reads it, 485 bytes. It was deleted on 2026-12-25, found on 2026-12-28 by v2-s7-m3's independent reading, and restored the same day. What such a run reads outside its own state is a committed table now. No job ran.

## 2. Stage 0: documents

This stage reorganised the documents (v2-s0-m0) and produces no result.

## 3. Stage 1: Foundation

### 3.1 v2-s1-m0: the cloud environment and the runtime

The cloud environment and the runtime of v2 (`docs/proposal.md` §7), measured on 2026-12-01 (UTC) with the image `sha256:5ab2516baa4a…` of commit `0e890b1`. The records are in `results/v2_s1_m0/`, and the decision entry is `docs/decisions.md`, 2026-12-02, "the measurements of phase 2". The measurements chose nothing. The user's decisions taken from them are at the end of this section.

**The copy of the inputs** (`inputs_copy.csv`): 35 objects, 2,433,485,884 bytes, 0 differences from `configs/data_manifest.json` in size and md5. Read through the mount in the smoke test, every file's sha256 equals the manifest (`smoke_test_log.txt`).

**The smoke test** (`smoke_test_log.txt`; one job on `c4-highcpu-16`):

| What | Found |
|---|---|
| User of the process | uid 1000 (`hmrec`) |
| Writing to `/gcs` | works: Vertex AI mounts `/gcs` with `allow_other`; 11 checks, 0 failed (a folder rename is refused with `Errno 24`, a reported check) |
| The stage-3 bucket | a listing and a read through the mount fail (input/output error); the Storage permission test gives the job no permission on it, and `storage.objects.get`, `.list`, `.create`, `.delete` on the v2 bucket |
| CPUs | 16 logical, 16 in the process's affinity mask, **a cgroup quota of 13 CPUs** |
| Memory | 31.34 GiB seen, a container limit of 27.98 GiB (the memory line of a step process is 25 GB, `configs/v2/runtime.yaml`) |
| Wait for a machine | 506 s for the first job, 12 to 14 s for the next four (`jobs.csv`, creation to start) |

**The benchmark** (`jobs.csv`, `bench-c4h16-t16/`, `bench-c4h16-t8/`): ticks V1 and then V2 (which closes V1), each setting in a state of its own. `c4-highcpu-24` was refused for quota at creation (HTTP 429, `custom_model_training_c4_cpus`), so its two settings were not measured.

| Setting | Tick | Job run time (s) | Sum of the tick's steps (s) | Highest true peak of a step (GB) | Cost of the job (USD, computed) |
|---|---|---|---|---|---|
| `c4-highcpu-16`, 16 threads | V1 | 788 | 765.1 | 6.11 | 0.1713 |
| `c4-highcpu-16`, 16 threads | V2 | 938 | 893.6 | 5.77 | 0.2039 |
| `c4-highcpu-16`, 8 threads | V1 | 847 | 814.6 | 6.06 | 0.1841 |
| `c4-highcpu-16`, 8 threads | V2 | 1,030 | 992.5 | 5.95 | 0.2239 |

The job run time is start to end, as Vertex AI reports it (`wall_seconds`); the sum of the steps is `total_seconds` of `v2_runtime.csv`. The cost is the run time × 0.7824784 USD per hour, the C4 price of the pricing page's prediction table: its training table lists no C4 (`configs/v2/cloud.yaml`). It is an estimate, not the bill. For scale, the same two ticks on Cloud Run with 6 vCPUs in M13 took 1,540 s and 1,579 s (`results/m13_cloud/executions.csv`).

Per step (`steps.csv` of the two states; seconds; the ratio is 16 threads / 8 threads; peak is the higher of the two settings):

| Tick | Step | 16 threads | 8 threads | Ratio | Peak (GB) | What runs (from the code) |
|---|---|---|---|---|---|---|
| V1 | C1_ingest | 71.4 | 70.8 | 1.01 | 1.07 | reads and writes the mounted bucket |
| V1 | O1_recall_r1–r3 (sum) | 11.0 | 12.4 | 0.89 | 2.63 | Polars |
| V1 | O1_recall_r4_itemcf | 29.5 | 33.4 | 0.88 | 2.64 | Polars; `scipy.sparse` products (one thread) |
| V1 | O1_recall_r5_wals | 66.8 | 65.0 | 1.03 | 2.27 | implicit (fit); scoring: a BLAS product, then `np.partition` (one thread) |
| V1 | O1_recall_r6_twotower | 29.3 | 28.9 | 1.01 | 3.14 | torch (user tower); scoring as R5 |
| V1 | O2_features | 161.2 | 163.9 | 0.98 | 6.11 | Polars; a Python loop with small BLAS products |
| V1 | O3_dataset | 31.7 | 36.7 | 0.86 | 1.75 | Polars, LightGBM |
| V1 | O3_train | 181.2 | 187.9 | 0.96 | 2.00 | LightGBM |
| V1 | O4_score | 89.8 | 111.3 | 0.81 | 2.32 | LightGBM |
| V2 | C1_ingest | 61.9 | 64.6 | 0.96 | 1.08 | reads and writes the mounted bucket |
| V2 | C2_evaluate | 41.5 | 43.9 | 0.95 | 2.57 | Polars |
| V2 | C3_sample | 13.0 | 14.2 | 0.92 | 3.81 | Polars |
| V2 | C4_fine_tune_r6 | 120.0 | 104.7 | 1.15 | 3.03 | torch (deterministic on Linux) |
| V2 | O1_recall_r1–r3 (sum) | 9.5 | 9.6 | 0.99 | 2.54 | Polars |
| V2 | O1_recall_r4_itemcf | 31.5 | 31.8 | 0.99 | 2.65 | as in V1 |
| V2 | O1_recall_r5_wals | 69.2 | 62.9 | 1.10 | 2.21 | as in V1 |
| V2 | O1_recall_r6_twotower | 23.6 | 23.9 | 0.99 | 3.06 | as in V1 |
| V2 | O2_features | 146.3 | 158.8 | 0.92 | 5.95 | as in V1 |
| V2 | O3_dataset | 24.4 | 27.2 | 0.90 | 1.59 | as in V1 |
| V2 | O3_train | 177.0 | 241.9 | 0.73 | 1.97 | LightGBM |
| V2 | O4_score | 80.7 | 101.1 | 0.80 | 2.32 | LightGBM |

The rows "r1–r3 (sum)" add the three steps' seconds and show the highest peak of the three. O1_queries and O5_publish took 1 to 4 s in every setting. In V1, steps C2 to C4 have nothing to close.

- **The thread count shows most in the LightGBM steps.** O4_score is 19% to 20% faster with 16 threads, and O3_train 27% faster in V2 but only 4% in V1.
- **With 16 threads, the R6 fine-tune and R5 are slower** (ratios 1.15 and 1.03 to 1.10). This fits 16 threads on a quota of 13 CPUs; it was not measured further.
- **No step was found whose time is dominated by numpy or scipy BLAS**, which uses all CPUs in every setting. The BLAS products are the scoring products of R5 and R6 and small products of two history features in O2. On synthetic arrays of the shapes of one scoring chunk, timed on the laptop, the product took 0.12 s (R5) and 0.20 s (R6). The single-threaded `np.partition` and `np.nonzero` after it took 2.5 s and 2.6 s (`docs/decisions.md`, 2026-12-02).
- **The steps that do not move with the thread count** are held by single-threaded work or by the mounted bucket: numpy in R5 and R6, `scipy.sparse` in R4, a Python loop in O2, file reads and writes in C1 and O5.

**The sanity check against the stage-1 record** (`comparison.csv` of each state, `scripts/m12_replay_compare.py --v2 --without-candidates`; threshold 1.0%, `docs/v1/mlops.md` §8.3). V1, relative differences:

| Quantity | 16 threads | 8 threads |
|---|---|---|
| Recall of R1, R2, R3, R4, R6 | 0 | 0 |
| Recall of R5 | 0.011% | 0.011% |
| Union recall | 0.005% | 0.005% |
| MAP@12 (record 0.030112) | 0.015% (0.030108) | 0.012% (0.030109) |
| Structural checks | both pass | both pass |

Both settings are inside the threshold on every acceptance quantity. Only the labels of V1 and V2 were read (`label_access.csv`); no T label.

**The code-tree check of a real v2 step record.** All 58 step records of the two states carry the image commit `0e890b1` and the code-tree hash `03d80a2bf80d…`. A step records that hash only after `hmrec.git_state` verified it inside the image, and the same hash was computed on the laptop from the tree of `0e890b1`.

**BigQuery** (`bigquery_checks.csv`; external tables over the v2 bucket):

- The row counts of the processed transactions, articles and customers equal `data/processed/metadata.json`: 31,788,324, 105,542 and 1,371,980 (0 bytes processed).
- One grouped count over the V1 wide table of the 16-thread state, the candidates of each channel, equals the tick's own records (1,210,856,064 bytes processed).

**Cost** (`jobs.csv`): five jobs (the smoke test and four ticks), 0.7964 USD computed from their run times. Counting each job from its creation instead, it is 0.9177 USD. The cap was 15 USD.

**The user's decisions after phase 2** (2026-12-02; the three entries of that date in `docs/decisions.md` that follow "the measurements of phase 2"). Phase 2 is accepted, and no further benchmark runs in this milestone.

- **Machine type**: `c4-highcpu-16`, provisionally. The workload of v2 will differ from the v1 tick measured here, so the machine type is reviewed when a stage's workload is known. `c4-highcpu-24` is not measured.
- **Comparisons**: all runs of one comparison use the same machine type and thread count, and every record names them. This replaces "chosen once for the whole of v2, then fixed". On the acceptance quantities of V1, each setting is within 0.015% of the stage-1 record (table above). The two settings differ from each other by at most 0.0036%: MAP@12 0.030107659927623542 against 0.030108735740832514, relative to the 8-thread value; the recall values are equal. That is derived from the two `comparison.csv`, and set against the 1% minimum relative improvement of a selection.
- **Default thread count**: `HMREC_V2_THREADS=all` now gives the floor of the container's CPU quota, 13 on `c4-highcpu-16`, instead of the 16 CPUs of the affinity mask; a number still overrides it. Each run records the quota and where its thread count came from (`cpu_quota`, `thread_source`).
  - This is a change of code only. No image was built for it in this milestone, and none of the ticks above ran with it (they gave 16 and 8 as numbers).
  - The image of v2-s1-m1 is the first to carry it, and its runs will show the timings with the new default.

### 3.2 v2-s1-m1: the v1 baseline and the recall diagnosis

Run on 2026-12-02 (UTC) with the image `sha256:93458b372261…` of commit `d66513a`, on `c4-highcpu-16` with `--threads all`. The records are in `results/v2_s1_m1/`; the decision entries are `docs/decisions.md`, 2026-12-02, the five entries of v2-s1-m1. Nothing was selected or tuned. Numbers are rounded from the tables; the tables hold the full values.

**The jobs** (`jobs.csv`; the cost is run time × 0.7824784 USD per hour, an estimate, not the bill):

| Job | Kind | Run time (s) | Cost (USD, computed) |
|---|---|---|---|
| tick V1 (2020-07-29) | tick | 756 | 0.1643 |
| tick V2 (2020-08-05) | tick | 940 | 0.2043 |
| tick V3 (2020-08-12) | tick | 880 | 0.1913 |
| tick V4 (2020-08-19) | tick | 1,030 | 0.2239 |
| part B: R1–R6 on D1–D4 | batch | 816 | 0.1774 |
| part C: the diagnosis tables | batch | 790 | 0.1717 |
| close-only tick at 2020-08-26 (closes V4) | tick | 242 | 0.0526 |
| **7 jobs** | | **5,454** | **1.1855** |

The cap of the milestone was 10 USD. The upload of v1's R6 chain models (`r6_chain_upload.csv`): 3 objects of 35,172,845 bytes, 0 differences from `configs/v2/r6_chain_manifest.json`.

#### Part A: the v1 baseline on V1–V4

**Runtime** (`s1m1-v1-baseline/v2_runtime.csv`): every tick ran with 13 threads, from a CPU quota of 13 (`thread_source` = `cgroup v2 cpu.max`), on 16 logical CPUs. The highest true peak of a step was 7.44 GB (O2_features of V1), below the line of 25 GB.

**Against the stage-1 record** (`s1m1-v1-baseline/comparison.csv`, the sanity check of `docs/proposal.md` §7.4, threshold 1.0%): every acceptance quantity of every week is inside, and both structural checks pass every week.

| Week | MAP@12 | Record | Relative difference | Union recall | Record | Largest relative difference of the week |
|---|---|---|---|---|---|---|
| V1 | 0.030109 | 0.030112 | 1.2e-4 | 0.254391 | 0.254379 | 1.2e-4 (MAP@12) |
| V2 | 0.031305 | 0.031332 | 8.9e-4 | 0.275385 | 0.275415 | 8.9e-4 (MAP@12) |
| V3 | 0.035184 | 0.035029 | 4.4e-3 | 0.263896 | 0.263840 | 4.4e-3 (MAP@12) |
| V4 | 0.034777 | 0.034850 | 2.1e-3 | 0.276134 | 0.276163 | 2.1e-3 (MAP@12) |

The recall of R1–R4 equals the record exactly in all four weeks. R5 differs by 2.4e-5 to 1.6e-4, R6 by 0 (V1) to 3.9e-4 (V2). The pooled MAP@12 of the comparison script needs all eight weeks of the stage-3 replay and is not computed for four.

**Answers read** (`s1m1-v1-baseline/label_access.csv`, 11 rows, each written before the read): the query list of the week a tick opens (V1–V4, step O1) and the labels of the week it closes (V1–V4, steps C2 and C3). No answer of T1 was read: the close-only tick at 2020-08-26 ran C1–C4 only (66.6, 46.6, 11.4 and 79.6 s), marked T1's week `close-only` and published nothing; the state's pointer stays at V4.

**Step times next to the 16-thread benchmark of §3.1** (`steps.csv`; seconds; 13 threads here, 16 there; same machine type):

| Tick | Step | 13 threads | 16 threads |
|---|---|---|---|
| V1 | C1_ingest | 64.3 | 71.4 |
| V1 | O1_recall_r5_wals | 64.4 | 66.8 |
| V1 | O2_features | 164.3 | 161.2 |
| V1 | O3_train | 158.8 | 181.2 |
| V1 | O4_score | 78.7 | 89.8 |
| V1 | **sum of the steps** | **722.9** | **765.1** |
| V2 | C4_fine_tune_r6 | 102.0 | 120.0 |
| V2 | O2_features | 158.5 | 146.3 |
| V2 | O3_train | 148.0 | 177.0 |
| V2 | O4_score | 64.9 | 80.7 |
| V2 | **sum of the steps** | **904.0** | **893.6** |

The sums of V3 and V4 are 872.5 and 942.4 s. One run per setting: the differences are not repeated measurements.

**The copy of the state after V4** (`state_copies.csv`, `state_copy_s1m1-v1-after-v4.csv`): `states/s1m1-v1-baseline` was copied bucket to bucket into `states/s1m1-v1-after-v4` before the close-only tick. The copy holds the source's 337 files, 11,643,283,976 bytes, with 0 differences in size, md5 and crc32c. The source's 96 folder markers were not copied (`docs/decisions.md`, 2026-12-02, "v2-s1-m1 phase 2"). Checked again after the close-only tick (`v2-verify-state`): 0 differences. The final test's v1 comparison starts from this copy (`docs/proposal.md` §5.1).

#### Part B: the six v1 channels on D1–D4 at maximum cutoffs

`s1m1-d-recall/recall_generation.csv`: 28 steps (the query list and six channels per week), each in its own process; the highest true peak was 12.62 GB (R6 on D4). The weeks have 78,193, 77,306, 120,190 and 115,992 queries (391,681 in all). R6 predicted D1 with the locked base model and D2, D3 and D4 with the chain models `D1.pt`, `D2.pt` and `D3.pt`, each checked by sha256 before its weights were loaded. Part B read the D weeks' query lists only (`s1m1-d-recall/label_access.csv`).

**The prefix check** (`prefix_check.csv`): the files cut to v1's quotas against v1's D-week record (`results/m4_union_check_r3_active_pool.csv`), D1–D4 and pooled: 45 comparisons, 27 exact, none outside 1.0%. R1–R4 and R6 are exact in every week. R5 differs by at most 4.3e-5 (D2) and the union recall by at most 5.7e-5 (D2); the zero-hit share and the candidates per query (reported) by at most 2.6e-5.

#### Part C: the diagnosis tables of D1–D4

`s1m1-d-recall/recall_*.csv`. Query statistics are pooled over the 391,681 queries of D1–D4 (the query-weighted value of `configs/selection_rule.yaml`); the tables hold each week and the weekly mean next to it. Article slices and misses are shares of the 1,506,571 labels (the sum of the article slices). The part read the D weeks' labels only, each read recorded first.

**Union profiles** (`recall_profiles.csv`; quotas R1, R2, R3, R4, R5, R6):

| Profile | Quotas | Union recall | Candidates per query | Zero-hit share | RRF Recall@300 |
|---|---|---|---|---|---|
| v1's quotas | 100, 30, 50, 100, 100, 100 | 0.2524 | 307.1 | 0.5055 | 0.2431 |
| deeper_1 | 150, 50, 75, 200, 200, 200 | 0.3297 | 539.0 | 0.4075 | 0.2543 |
| deeper_2 | 200, 100, 100, 300, 300, 300 | 0.3853 | 763.8 | 0.3468 | 0.2597 |
| maximum cutoffs | 200, 100, 100, 400, 400, 500 | 0.4427 | 1,016.8 | 0.2923 | 0.2612 |

By week, the union recall at v1's quotas is 0.2651, 0.2715, 0.2346 and 0.2497 (weekly mean 0.2552), and at the maximum cutoffs 0.4441, 0.4644, 0.4260 and 0.4447.

**Depth curves** (`recall_depth.csv`; pooled recall at each cutoff; candidates per query in brackets where a channel returns fewer than the cutoff):

| Channel | Recall by cutoff |
|---|---|
| R1 popularity | 25: 0.0241 · 50: 0.0430 · 100: 0.0739 · 150: 0.0998 · 200: 0.1232 |
| R2 repurchase | 10: 0.0370 (7.7) · 20: 0.0412 (12.9) · 30: 0.0427 (16.4) · 50: 0.0438 (20.4) · 100: 0.0443 (23.7) |
| R3 sibling | 10: 0.0199 (7.2) · 25: 0.0281 (15.4) · 50: 0.0324 (24.1) · 75: 0.0338 (28.9) · 100: 0.0344 (31.6) |
| R4 ItemCF | 25: 0.0485 (22.5) · 50: 0.0676 (44.9) · 100: 0.0933 (89.8) · 200: 0.1276 (176.5) · 300: 0.1515 (259.1) · 400: 0.1699 (337.5) |
| R5 WALS | 25: 0.0592 (20.5) · 50: 0.0804 (40.9) · 100: 0.1081 (81.9) · 200: 0.1443 (163.7) · 300: 0.1706 (245.6) · 400: 0.1922 (327.5) |
| R6 two-tower | 25: 0.0634 · 50: 0.0972 · 100: 0.1463 · 200: 0.2155 · 300: 0.2667 · 400: 0.3083 · 500: 0.3433 |

**Overlap at the maximum cutoffs** (`recall_overlap.csv`):

| Channel | Candidates per query | Unique candidates per query | Unique label recall | Channels per candidate (mean) |
|---|---|---|---|---|
| R1 | 200.0 | 95.1 | 0.0228 | 1.738 |
| R2 | 23.7 | 13.3 | 0.0025 | 1.893 |
| R3 | 31.6 | 9.5 | 0.0021 | 2.423 |
| R4 | 337.5 | 172.5 | 0.0167 | 1.784 |
| R5 | 327.5 | 153.1 | 0.0232 | 1.824 |
| R6 | 500.0 | 278.7 | 0.1177 | 1.642 |
| union | 1,016.8 | | | 1.397 |

A unique candidate is one no other channel returns for the query; the unique label recall is the recall of those candidates alone.

**Customer slices** (`recall_slices.csv`; share of queries; union recall and zero-hit share at v1's quotas → at the maximum cutoffs; channel recall at the maximum cutoffs):

| Slice | Share | Union recall | Zero-hit share | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---|---|---|---|---|---|---|---|---|
| no history | 0.0757 | 0.1300 → 0.2876 | 0.7103 → 0.4772 | 0.1442 | 0 | 0 | 0 | 0 | 0.2629 |
| last purchase within 30 days | 0.4786 | 0.3071 → 0.4954 | 0.4418 → 0.2482 | 0.1167 | 0.0786 | 0.0567 | 0.2394 | 0.2813 | 0.3711 |
| other | 0.4456 | 0.2146 → 0.4126 | 0.5391 → 0.3083 | 0.1266 | 0.0151 | 0.0163 | 0.1241 | 0.1292 | 0.3270 |

**Label-article slices** (share of labels; share of labels returned at v1's quotas → at the maximum cutoffs; channel shares at the maximum cutoffs):

| Slice | Share | Union | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---|---|---|---|---|---|---|---|
| no prior sale | 0.0214 | 0 → 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| first sale within 28 days | 0.1037 | 0.1812 → 0.3375 | 0.1392 | 0.0200 | 0.0277 | 0.0716 | 0.0943 | 0.2372 |
| established | 0.8749 | 0.2385 → 0.4384 | 0.1214 | 0.0351 | 0.0308 | 0.1661 | 0.1826 | 0.3387 |

**Misses at the maximum cutoffs** (`recall_misses.csv`; 875,988 of the 1,506,571 labels, the sum of the misses of each dimension):

| Dimension | Class | Labels | Missed | Share of the misses | Miss rate |
|---|---|---|---|---|---|
| article slice | no prior sale | 32,311 | 32,311 | 0.0369 | 1.0000 |
| article slice | first sale within 28 days | 156,166 | 103,464 | 0.1181 | 0.6625 |
| article slice | established | 1,318,094 | 740,213 | 0.8450 | 0.5616 |
| pool membership | in v1's active pool A(a) | 1,447,554 | 817,297 | 0.9330 | 0.5646 |
| pool membership | sold in the 28 days, not in A(a) | 18,643 | 18,401 | 0.0210 | 0.9870 |
| pool membership | not sold in the 28 days | 40,374 | 40,290 | 0.0460 | 0.9979 |
| customer's history | a product bought before | 121,555 | 12,603 | 0.0144 | 0.1037 |
| customer's history | a product type bought before | 810,414 | 465,251 | 0.5311 | 0.5741 |
| customer's history | neither | 574,602 | 398,134 | 0.4545 | 0.6929 |

**What the tables say** (descriptive; nothing was selected):

- Going from v1's quotas to the maximum cutoffs raises the union recall from 0.2524 to 0.4427, with 3.3 times the candidates per query (307.1 → 1,016.8), and lowers the zero-hit share from 0.5055 to 0.2923. The RRF Recall@300 rises far less, from 0.2431 to 0.2612: an RRF order over the deeper lists brings few of the added labels into its first 300.
- R6 has the highest recall of the six at every cutoff from 25 up and the highest unique label recall (0.1177); the next are R5 (0.0232), R1 (0.0228) and R4 (0.0167). R2 and R3 add 0.0025 and 0.0021 alone, and their lists end early (23.7 and 31.6 candidates per query at a cutoff of 100).
- Customers without history (7.57% of queries) get candidates only from R1 and R6; their zero-hit share is 0.4772 even at the maximum cutoffs.
- No channel returns an article that had no sale before the anchor (2.14% of the labels, 3.69% of the misses). Articles outside v1's active pool are almost never returned (miss rates 0.9870 and 0.9979) but are 6.70% of the misses (0.0210 + 0.0460); 93.30% of the misses are articles of the active pool.
- An article of a product the customer bought before is missed in 10.37% of the cases; one of a product type bought before in 57.41%; one with neither relation in 69.29%.

### 3.3 v2-s1-m2: the GPU profile and compute optimisation

**Records** (`results/v2_s1_m2/`):

| File | What it holds |
|---|---|
| `jobs.csv` | the 7 jobs, their run times and computed costs |
| `gpu_smoke_s1m2-gpu-smoke.csv`, `gpu_smoke_s1m2-gpu-smoke-2.csv` | the two smoke tests |
| `gpu_bench_<state>.csv` | the steps of the four benchmark jobs, copied from their scratch states |
| `gpu_equivalence.csv` | 220 rows: every comparison at every cutoff of its channel's depth ladder |
| `device_rule.csv` | 26 rows: the rule of `docs/proposal.md` §4 applied by `scripts/v2_gpu_devices.py` (commit `499f36a`) |
| `local_inputs_s1m2-cpu.csv` | part C; the bucket's name is written `<bucket>` |
| `label_access_s1m2-cpu.csv`, `label_access_s1m2-gpu.csv` | the label reads: D1–D4 only |
| `gpu_smoke_s1m2-gpu-smoke-3.csv` | the third smoke test (rmm 26.2) |
| `state_records/<state>/` | the 78 small records of the scratch states: output records, vector records, run-once records |

The scratch states were deleted on 2026-12-03, after every table and record above was copied and compared with its original. The candidate, vector and model files are gone; their sha256 are in the bench tables and the records.

**How to read the numbers:**
- Every benchmark job ran from commit `7b2efad`, with the images of the tag `image-v2-s1-m2-3`, and the thread setting `all`.
- That gave 13 threads on `c4-highcpu-16`. On `n1-standard-8` with one T4 it gave 5 threads: the container's CPU quota is 5 of the machine's 8 vCPUs (cgroup `cpu.max`, as recorded in the bench tables).
- The time of a step is its own process from start to end (`step_seconds`). The work timed inside the step (`seconds`) is in the bench tables.
- The cost of a step is its time × the price per hour of its profile: 0.7824784 USD on `c4-highcpu-16`, 0.8394977 USD on `n1-standard-8` with one T4 (`configs/v2/cloud.yaml`). Every cost is computed, not the bill.

**The GPU image and the smoke tests** (`docs/decisions.md`, 2026-12-03):
- **The first smoke test failed** (job 7607606516920614912, the images of `image-v2-s1-m2`):
  - torch saw no CUDA device, and `nvidia-smi` was not on the PATH;
  - implicit's CUDA extension could not load `libcurand.so.10`;
  - Vertex AI started the failed container five times.
  - The fixes: the driver's folders in the GPU job's spec, `nvidia-curand`, a build-time library check, and a run-once guard.
- **The second build of the GPU image** stopped at the new library check: torch's `libgfortran.so.5` needs `libquadmath.so.0`. The GPU image now installs `libquadmath0`.
- **The second smoke test passed** (job 2681249066716758016, the images of `image-v2-s1-m2-3`):
  - torch `2.15.0+cu132` sees one Tesla T4: 14.56 GB, compute capability 7.5;
  - the build has kernels for sm_75, sm_80, sm_86, sm_90, sm_100 and sm_120;
  - a matrix product on the T4 is within 7.629e-06 of the CPU's;
  - the driver is 580.178.04 (`nvidia-smi` in `/usr/local/nvidia/bin`), with `libcuda.so.1` in `/usr/local/nvidia/lib64`;
  - the container ran once.
- **implicit's GPU model cannot fit on the T4.** So no R5 fit ran on the GPU, and the GPU jobs ran with `--without-gpu-fit`.
  - With rmm 26.10, its module did not load: `implicit/gpu/_cuda.so: undefined symbol: _ZTIN3rmm9bad_allocE`. The library check could not catch this: every library is there, but one symbol is missing.
  - With `rmm-cu13` pinned to 26.2 (option A, the third smoke test, job 1337839371620974592, tag `image-v2-s1-m2-4`), the module loads, but a fit fails with `cudaErrorNoKernelImageForDevice`: implicit 0.7.3's CUDA extension has no kernel for the T4's compute capability 7.5.
  - As the user decided, the R5 fit stays on the CPU, and nothing further was tried (`docs/decisions.md`, 2026-12-03, "the GPU fit of R5 stays on the CPU").
  - **The user's reasons** (decision 1 of v2-s2-m0, 2026-12-03): the fit takes about 51 s per week on the CPU and uses little memory (Table 2: 50.6–51.4 s and at most 2.08 GB per D week), so a GPU fit is not needed unless the CPU is very slow; and it was tried, and implicit's GPU build does not support the T4.

**Table 1: scoring with top-k** (R5 at cutoffs 25–400, R6 at 25–500; all three arms score the same vectors, those of the CPU job). Seconds, with the computed cost in USD in brackets.

| Week | Channel | numpy, CPU | torch, CPU | torch, T4 | T4 / numpy: time, cost | T4 / torch CPU: time, cost | Device |
|---|---|---|---|---|---|---|---|
| D1 | R5 | 26.8 (0.00582) | 17.6 (0.00382) | 30.6 (0.00714) | 1.144, 1.227 | 1.741, 1.868 | CPU |
| D1 | R6 | 33.0 (0.00718) | 24.2 (0.00525) | 38.6 (0.00899) | 1.168, 1.253 | 1.596, 1.712 | CPU |
| D2 | R5 | 26.3 (0.00571) | 17.1 (0.00372) | 28.5 (0.00664) | 1.083, 1.162 | 1.662, 1.783 | CPU |
| D2 | R6 | 32.7 (0.00710) | 23.9 (0.00519) | 37.7 (0.00878) | 1.152, 1.236 | 1.576, 1.691 | CPU |
| D3 | R5 | 37.3 (0.00811) | 26.8 (0.00583) | 40.5 (0.00944) | 1.085, 1.164 | 1.510, 1.620 | CPU |
| D3 | R6 | 50.6 (0.01100) | 38.0 (0.00826) | 57.3 (0.01335) | 1.132, 1.214 | 1.506, 1.616 | CPU |
| D4 | R5 | 36.0 (0.00783) | 25.7 (0.00558) | 39.5 (0.00921) | 1.096, 1.176 | 1.539, 1.651 | CPU |
| D4 | R6 | 50.1 (0.01089) | 37.6 (0.00818) | 57.2 (0.01334) | 1.142, 1.225 | 1.519, 1.630 | CPU |

- **Equivalence**: torch on the CPU and torch on the T4 give numpy's recall at every cutoff (relative difference 0). No query's list differs at the largest cutoff (`lists_differ_share` 0.0), in every week and both channels.
- **Why the T4 does not help**: on the T4 only the matrix product of the selection moves to the GPU. The stored score (`dot_pairs`), the ranking and the reading of the vectors stay on the CPU, which on the GPU profile has 5 threads instead of 13. Even in the timed work, the T4 arm is not faster: summed over D1–D4 (the `seconds` of the bench tables), R5 took 91.05 s on the T4, 95.20 s with numpy and 68.59 s with torch on the CPU; R6 took 137.00 s, 136.68 s and 99.86 s.
- **Peak memory**: process memory up to 12.66 GB on `c4-highcpu-16` (R6 of D3, torch) and 10.85 GB on `n1-standard-8` (R6 of D3), against memory lines of 25 GB and 24 GB. GPU memory peaked at 0.578 GB.
- **torch on the CPU** gives the same lists as numpy in 0.65–0.75 of numpy's step time: the ratio of the two CPU times of `device_rule.csv` per week and channel, from 0.652 (R5 of D2, 17.1 / 26.3) to 0.752 (R6 of D3 and of D4). That is a choice between two CPU paths, which the device rule does not make. **The user decided it on 2026-12-03: vector scoring in v2 uses the torch path on the CPU**, and the numpy path stays for the v1 configuration.

**Table 2: the R5 fit** (implicit; the settings of `hmrec.recall.r5_wals.build_als_model`):

| Week | CPU fit, s | Repeat CPU fit, s | Peak process memory, GB |
|---|---|---|---|
| D1 | 51.4 | 49.3 | 1.55 |
| D2 | 50.9 | 49.7 | 2.05 |
| D3 | 50.6 | 49.6 | 2.06 |
| D4 | 50.9 | 51.1 | 2.08 |

- The GPU fit did not run: implicit 0.7.3's GPU model has no kernel for the T4. **The rule does not decide this step; it stays on the CPU.**
- **Two Linux fits on the same machine type**: the repeat fit's recall equals the first fit's at every cutoff, in all four weeks (relative difference 0).
- The CPU job's R5 lists also equal those of the frozen files of v2-s1-m1, an earlier job on the same machine type, for every query at the maximum cutoff (sanity rows, `lists_differ_share` 0.0). The R6 lists equal them too.

**Table 3: one weekly R6 fine-tune** (the model v1's chain predicted D3 with, fine-tuned on D3's purchases for 2 epochs, then predicting D4):

| | CPU, `c4-highcpu-16` | T4, `n1-standard-8` |
|---|---|---|
| step, s (USD) | 206.0 (0.04477) | 144.9 (0.03379) |
| timed work, s | 154.6 | 59.4 |
| train loss / alarm loss | 5.5371 / 5.6181 | 5.5371 / 5.6182 |
| peak process / GPU memory, GB | 12.61 / – | 11.47 / 0.673 |

- **Equivalence**: the D4 recall of the T4 model is within 4.73e-4 of the CPU model's at every cutoff; the largest difference is at cutoff 25 (0.060802 against 0.060773).
- The CPU fine-tune lies within 8.44e-4 of v1's chain, the frozen R6 file of D4 (sanity).
- **Device: GPU**, with a time ratio of 0.703 and a cost ratio of 0.755.

**Table 4: end to end, D3** (R5 fit and R6 fine-tune of one week; each run is a job of its own):

| | CPU, `c4-highcpu-16` | GPU profile, `n1-standard-8` + T4 |
|---|---|---|
| step, s (USD) | 132.8 (0.02886) | 166.0 (0.03870) |
| job, s (USD) | 181 (0.0393) | 242 (0.0564) |
| peak process / GPU memory, GB | 13.38 / – | 12.31 / 0.691 |

- The GPU job fitted R5 with implicit's CPU model on its 5 threads, and fine-tuned R6 on the T4.
- **Equivalence**: R5 is within 2.89e-4 at every cutoff, but 99.94% of the queries' lists differ: a fit on 5 threads is not the fit on 13. R6 has a difference of 0 at every cutoff, and 7.71% of its lists differ.
- **Device: CPU**: the time ratio is 1.250 and the cost ratio 1.341.

**Table 5: the inputs on local disk** (part C; the CPU benchmark job, 38 files, 2,539,004,419 bytes):

| Measurement | Seconds |
|---|---|
| read every file through the mount (before the copy; the sum of 38 reads) | 25.12 |
| copy to the local disk | 1.16 |
| check of the copy (size and sha256 of every file) | 5.51 |
| read every file from the copy (the sum of 38 reads) | 0.42 |
| load the shared tables through the mount / from the copy | 0.0147 / 0.0088 |

- The copy and the reads from it come right after the reads through the mount. Their bytes were most likely in the page cache, so these two numbers do not measure the disk.
- "Load the shared tables" checks the metadata and reads two small columns of the customers and the articles. The transactions are only scanned lazily (`hmrec.recall.inputs.load_shared_tables`), so these numbers do not measure loading the data either.
- What part C settles: a job reads its inputs once through the mount (25.12 s for 2.54 GB here) and then works from a checked local copy.

**The jobs** (`jobs.csv`; times and costs from Vertex AI's start and end times):

| Job | Profile | Run time, s | Computed cost, USD |
|---|---|---|---|
| first smoke test (failed) | `n1-standard-8` + T4 | 0 | 0.0 |
| second smoke test | `n1-standard-8` + T4 | 1 | 0.0002 |
| third smoke test (rmm 26.2) | `n1-standard-8` + T4 | 0 | 0.0 |
| CPU benchmark | `c4-highcpu-16` | 1,454 | 0.3160 |
| end to end, CPU | `c4-highcpu-16` | 181 | 0.0393 |
| end to end, GPU | `n1-standard-8` + T4 | 242 | 0.0564 |
| GPU benchmark | `n1-standard-8` + T4 | 643 | 0.1499 |
| equivalence | `c4-highcpu-16` | 334 | 0.0726 |
| **total, 8 jobs** | | | **0.6346** |

- The total is the sum of the `cost_usd` column, within the cap of 10 USD.
- Vertex AI gives the smoke tests start times later than the work in their containers. For example, the second one's run-once record started at 01:22:29 and Vertex AI's start time is 01:22:38. So their computed costs understate them.
- The first smoke test ran for 794 s from its creation to its end. If that time was billed, it would be at most 0.19 USD at the profile's price.

**The device per step, and the job layout of stage 2:**

| Step | Device | Why (`device_rule.csv`) |
|---|---|---|
| scoring with top-k (R5, R6) | CPU | equivalent, but on the T4 it is slower than both CPU arms and costs 1.16–1.87 times as much |
| R5 fit | CPU | not decided: implicit 0.7.3's GPU model has no kernel for the T4, so no GPU fit can run |
| R6 user and item vectors | CPU | not decided: the GPU vectors' equivalence was not measured (1.2–2.8 s of work on either device) |
| one R6 fine-tune (neural training) | GPU | equivalent, time ratio 0.703, cost ratio 0.755 |
| end to end, R5 fit + R6 fine-tune in one GPU job | CPU | equivalent, cost ratio 1.341: the R5 fit runs on the GPU profile's 5 threads |

What follows for stage 2:
- **One CPU job per D week on `c4-highcpu-16`** (up to 3 at once on different state roots). It generates the statistical channels, fits R5, and scores every vector channel with top-k from saved vectors (R5, R6, and later R7, R9 and R12) with the torch path on the CPU (the user's decision of 2026-12-03).
- **A GPU job on `n1-standard-8` + T4 only for neural training** (up to 2 at once). It writes its model's vectors into the state, and the CPU job of the week scores them.
- R6 was not to be retrained in v2 when this was written, so in stage 2 that meant R12. Its training, and that of DCNv2, is to be measured on both devices when it is ported (`docs/proposal.md` §6). (The user decided on 2026-12-03, evening, that R6 is searched and retrained in v2-s2-m1, on the GPU profile: §4.2.) (For v2-s2-m2 the user's rule of 2026-12-04 trains R12 on the T4 and scores it on the CPU, without a CPU training: §4.3.)
- A GPU job should hold no CPU-heavy step, because its container has 5 CPUs.

## 4. Stage 2: Recall

Stage 2 has four milestones (`docs/proposal.md` §5; the user's decision 3 of 2026-12-03, evening): m0 R7–R11 and the deeper R1 and R6, m1 the search of R6, m2 R12, m3 the union of the twelve channels.

### 4.1 v2-s2-m0: R7–R11 ported, searched and ablated on D; deeper R1 and R6

Run on 2026-12-03 (UTC) with the image `sha256:2acc2c7195c3…` of commit `5497946` (tag `image-v2-s2-m0`), on `c4-highcpu-16` with `--threads all`: 13 threads from a CPU quota of 13, and a memory line of 25 GB (`search_generation_D*.csv`, `search_runs.csv`). The decision entries are `docs/decisions.md`, 2026-12-03, the entries of v2-s2-m0. Labels: D1–D4 only. The evaluation recorded each of its four reads before it read (`label_access_s2m0-recall.csv`, the rows of run `search-evaluate-20261203T064607Z`). Numbers are rounded from the tables; the tables hold the full values.

**Records** (`results/v2_s2_m0/`):

| File | What it holds |
|---|---|
| `jobs.csv` | the 6 jobs, their run times and computed costs |
| `state_copies.csv`, `state_copy_s2m0-recall.csv` | the copy of `states/s1m1-d-recall` into the kept state `states/s2m0-recall`: 64 objects, 2,643,892,072 bytes, compared object by object |
| `search_generation_D1.csv` … `search_generation_D4.csv` | the 49 steps of each week job: work time, peak memory, runtime |
| `search_configurations.csv` | 47 rows: every configuration's statistic, its four weekly values, the two slices, rows per query, generation time and peak |
| `search_selection.csv` | the rule's outcome per channel, as the evaluation wrote it (R11: "the user decides") |
| `search_depth.csv` | 249 rows: added and stand-alone recall at every quota of every configuration's ladder, and of R1 and the frozen R4 |
| `search_overlap.csv` | 275 rows: the pairs of the eleven channels, per week and pooled |
| `search_prefix_check.csv` | the deeper R1 and R6 against the files of v2-s1-m1 |
| `search_kept.csv`, `search_kept_r11_trending.momentum_3d.global.csv` | the files copied from the scratch state into the kept state, with their sha256 |
| `search_runs.csv` | the evaluation's run |
| `label_access_s2m0-recall.csv` | the label reads of the kept state (those of v2-s1-m1, copied with it, and the four of this milestone) |
| `state_records/s2m0-recall/`, `state_records/s2m0-search/` | the 232 small records of the two states (68 of the kept state, 164 of the scratch state): one per output file, and the run-once records of the jobs |

The scratch state `scratch/s2m0-search` (the 41 configurations that are not defaults, per week) was deleted on 2026-12-03, after its records were copied here and compared with the downloads. Its candidate files are gone; their sha256 are in its records.

**How to read the numbers** (`docs/proposal.md` §5.3; `hmrec.recall_search.select`):
- **The statistic** of a configuration is the union recall it adds to the six v1 channels at the reference quotas (R1 200, R2 and R3 whole, R4 300, R5 300, R6 500). It is averaged over the configuration's quota ladder (50, 100, … its maximum) and pooled by query over D1–D4, on 391,681 queries (78,193, 77,306, 120,190 and 115,992; derived from R1's rows at quota 200 in `search_prefix_check.csv`, 200 per query). For R6's pools it is the recall added to the other five channels.
- **D1–D4** are the same statistic within each week.
- **New article**: the added hits on the labels whose article was first sold within the 28 days before the anchor, divided by those labels, pooled over D1–D4 and averaged over the ladder.
- **No history**: the statistic over the customers without history only.
- **Rows per query** at the maximum cutoff, and the rows outside the base union per query.
- **Generation**: the work time of the configuration's step, summed over the four week jobs.
- **The rule**: a configuration replaces the default only if it is at least 1% higher (relative) and higher in at least 3 of the 4 weeks; the highest such configuration wins. Ablations select nothing. For R7 and R11, if the rule's choice is not the best on the channel's slice, nothing is selected and the user decides.

**Table 1: the selection** (`search_selection.csv`; `configs/v2/recall_selected.yaml`):

| Channel | Default | Selected | By | Statistic: default → selected | Against the default | Weeks higher |
|---|---|---|---|---|---|---|
| R7 | `content.fresh28` | `r6.fresh14` | the rule | 0.010620 → 0.018227 | +71.62% | 4 |
| R8 | `product_type.d180` | `department.d365` | the rule | 0.009290 → 0.012700 | +36.72% | 4 |
| R9 | `balanced.tau30` | `image_heavy.tau7` | the rule | 0.004743 → 0.005151 | +8.60% | 4 |
| R10 | `directed.d90` | `channel_directed.d180` | the rule | 0.005601 → 0.007091 | +26.60% | 4 |
| R11 | `momentum_3d.index_age_global` | `momentum_3d.global` | the user | 0.012400 → 0.012623 | +1.80% | 2 |
| R6 | `active` | `active` (default kept) | the rule | 0.096081 | – | – |

- **R7**: `r6.fresh14` is the rule's choice and also the best on R7's slice, the new articles (0.181458). On the customers without history the best R7 is `both.fresh28` (0.018935, against 0.016604); that slice is reported and decides nothing for R7.
- **R11 is the user's choice** (`docs/decisions.md`, 2026-12-03, "the results of the search; R11 chosen by the user"):
  - No R11 configuration qualified, so the rule kept the default. But `momentum_3d.global` is the best of the nine on R11's slice, the customers without history (0.016409 against 0.012349), so the rule selected nothing.
  - The user chose `momentum_3d.global`, with three reasons: the two configurations tie on the pooled statistic (each is higher in two weeks: `global` in D2 and D4, the default in D1 and D3), and on a tie the selection rule prefers the simpler one, which is the global order; it is the best of the nine on both slices R11 is meant for (no history 0.016409 against 0.012349; new article 0.102957 against 0.084724); and personalising by index group now overlaps with R8.
  - **The caveat**: the slice values are pooled over D1–D4, without a week-by-week test. The evaluation wrote no weekly slice values, so they are not in this report; no job was run for them.
  - A job copied its four files from the scratch state into the kept state (`search_kept_r11_trending.momentum_3d.global.csv`). `search_selection.csv` keeps the rule's row as written; the choice enters `configs/v2/recall_selected.yaml` through `scripts/v2_search_selected.py --user-choice`.
- **R6** keeps v1's active pool: the pool of articles sold in the last 28 days is 0.12% lower and higher in 2 weeks. It is the better of the two on the new articles (0.079654 against 0.079154).

**Table 2: R7, the cold-start channel** (maximum cutoff 200; slice: new article). Selected in bold.

| Configuration | Statistic | D1 | D2 | D3 | D4 | Against the default | Weeks higher | New article | No history | Rows per query | Outside the base per query | Generation, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `content.fresh28` (default) | 0.010620 | 0.011374 | 0.010969 | 0.008717 | 0.011853 | – | – | 0.104956 | 0.018654 | 200.0 | 180.1 | 60.5 |
| `content.fresh14` | 0.012055 | 0.012546 | 0.013292 | 0.009918 | 0.013115 | +13.51% | 4 | 0.122176 | 0.018865 | 200.0 | 187.1 | 54.8 |
| `content.sold28` | 0.005516 | 0.005769 | 0.005111 | 0.005193 | 0.005948 | -48.07% | 0 | 0.019851 | 0.018654 | 200.0 | 153.7 | 288.9 |
| `r6.fresh28` | 0.017058 | 0.018354 | 0.015964 | 0.014473 | 0.019593 | +60.62% | 4 | 0.161570 | 0.016760 | 200.0 | 150.9 | 27.5 |
| **`r6.fresh14`** | 0.018227 | 0.018269 | 0.018574 | 0.015270 | 0.021031 | +71.62% | 4 | 0.181458 | 0.016604 | 200.0 | 177.2 | 20.5 |
| `r6.sold28` | 0.000050 | 0.000065 | 0.000075 | 0.000050 | 0.000021 | -99.53% | 0 | 0.000224 | 0.000000 | 200.0 | 0.6 | 169.8 |
| `both.fresh28` | 0.016106 | 0.017113 | 0.016106 | 0.013419 | 0.018212 | +51.65% | 4 | 0.154746 | 0.018935 | 200.0 | 157.4 | 66.2 |
| `both.fresh14` | 0.017428 | 0.017786 | 0.018610 | 0.014570 | 0.019360 | +64.10% | 4 | 0.174784 | 0.018550 | 200.0 | 178.5 | 58.4 |
| `both.sold28` | 0.004454 | 0.004290 | 0.004247 | 0.004497 | 0.004659 | -58.06% | 0 | 0.007164 | 0.001321 | 200.0 | 48.3 | 312.3 |
| `text_only` (ablation) | 0.009825 | 0.010272 | 0.010009 | 0.008353 | 0.010925 | -7.49% | 0 | 0.096652 | 0.018654 | 200.0 | 182.0 | 60.2 |
| `image_only` (ablation) | 0.009789 | 0.010677 | 0.010096 | 0.007773 | 0.011074 | -7.83% | 0 | 0.096068 | 0.018654 | 200.0 | 182.0 | 59.5 |

**Table 3: R8, category popularity** (maximum cutoff 300):

| Configuration | Statistic | D1 | D2 | D3 | D4 | Against the default | Weeks higher | New article | No history | Rows per query | Outside the base per query | Generation, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `product_type.d180` (default) | 0.009290 | 0.011366 | 0.009097 | 0.008967 | 0.008352 | – | – | 0.018016 | 0.000000 | 242.9 | 134.7 | 143.4 |
| `product_type.d90` | 0.007384 | 0.008328 | 0.007308 | 0.006977 | 0.007219 | -20.52% | 0 | 0.015262 | 0.000000 | 201.6 | 111.9 | 143.4 |
| `product_type.d365` | 0.011395 | 0.014765 | 0.011072 | 0.010792 | 0.009964 | +22.67% | 4 | 0.020258 | 0.000000 | 267.9 | 149.1 | 134.6 |
| `department.d180` | 0.009950 | 0.011589 | 0.009573 | 0.009568 | 0.009494 | +7.11% | 4 | 0.023077 | 0.000000 | 236.9 | 125.2 | 169.6 |
| `department.d90` | 0.007705 | 0.008211 | 0.007428 | 0.007515 | 0.007746 | -17.05% | 0 | 0.018417 | 0.000000 | 195.4 | 104.1 | 152.7 |
| **`department.d365`** | 0.012700 | 0.015998 | 0.012177 | 0.011847 | 0.011710 | +36.72% | 4 | 0.027607 | 0.000000 | 264.5 | 142.2 | 174.2 |
| `hierarchical_price.d180` | 0.008961 | 0.010617 | 0.008566 | 0.008543 | 0.008541 | -3.54% | 1 | 0.019882 | 0.000000 | 245.6 | 113.2 | 157.8 |
| `hierarchical_price.d90` | 0.007119 | 0.007834 | 0.007021 | 0.006588 | 0.007251 | -23.37% | 0 | 0.016553 | 0.000000 | 204.4 | 94.3 | 177.3 |
| `hierarchical_price.d365` | 0.010864 | 0.013828 | 0.010313 | 0.010045 | 0.010080 | +16.95% | 4 | 0.022664 | 0.000000 | 269.5 | 124.6 | 146.4 |
| `hierarchical_no_price` (ablation) | 0.008557 | 0.010333 | 0.008463 | 0.008131 | 0.007865 | -7.88% | 0 | 0.018167 | 0.000000 | 245.6 | 109.4 | 133.8 |

**Table 4: R9, content similarity to active articles** (maximum cutoff 200):

| Configuration | Statistic | D1 | D2 | D3 | D4 | Against the default | Weeks higher | New article | No history | Rows per query | Outside the base per query | Generation, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `balanced.tau30` (default) | 0.004743 | 0.005156 | 0.004298 | 0.004772 | 0.004730 | – | – | 0.007907 | 0.000000 | 184.9 | 134.4 | 190.2 |
| `balanced.tau7` | 0.004982 | 0.005327 | 0.004580 | 0.004976 | 0.005023 | +5.04% | 4 | 0.008384 | 0.000000 | 184.9 | 134.9 | 190.3 |
| `image_heavy.tau30` | 0.004932 | 0.005428 | 0.004535 | 0.004890 | 0.004906 | +3.99% | 4 | 0.008574 | 0.000000 | 184.9 | 134.0 | 192.7 |
| **`image_heavy.tau7`** | 0.005151 | 0.005556 | 0.004803 | 0.005083 | 0.005179 | +8.60% | 4 | 0.008941 | 0.000000 | 184.9 | 134.4 | 193.5 |
| `text_only` (ablation) | 0.004296 | 0.004593 | 0.003770 | 0.004431 | 0.004306 | -9.43% | 0 | 0.007229 | 0.000000 | 184.9 | 139.4 | 189.9 |
| `image_only` (ablation) | 0.004797 | 0.005373 | 0.004395 | 0.004928 | 0.004539 | +1.14% | 3 | 0.008337 | 0.000000 | 184.9 | 148.9 | 187.3 |

**Table 5: R10, transitions** (maximum cutoff 300):

| Configuration | Statistic | D1 | D2 | D3 | D4 | Against the default | Weeks higher | New article | No history | Rows per query | Outside the base per query | Generation, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `directed.d90` (default) | 0.005601 | 0.005890 | 0.005260 | 0.005363 | 0.005879 | – | – | 0.005911 | 0.000000 | 194.5 | 112.4 | 101.1 |
| `directed.d60` | 0.004915 | 0.005117 | 0.004615 | 0.004649 | 0.005253 | -12.25% | 0 | 0.005248 | 0.000000 | 169.3 | 98.9 | 87.4 |
| `directed.d180` | 0.006987 | 0.007683 | 0.006486 | 0.006762 | 0.007084 | +24.74% | 4 | 0.006887 | 0.000000 | 238.4 | 139.8 | 137.6 |
| `channel_directed.d90` | 0.005656 | 0.005905 | 0.005278 | 0.005470 | 0.005935 | +0.99% | 4 | 0.006030 | 0.000000 | 194.5 | 111.7 | 141.7 |
| `channel_directed.d60` | 0.004991 | 0.005152 | 0.004639 | 0.004724 | 0.005394 | -10.88% | 0 | 0.005384 | 0.000000 | 169.3 | 98.5 | 123.6 |
| **`channel_directed.d180`** | 0.007091 | 0.007813 | 0.006493 | 0.006925 | 0.007173 | +26.60% | 4 | 0.007051 | 0.000000 | 238.4 | 139.1 | 198.6 |
| `swing.d90` | 0.004487 | 0.004268 | 0.004319 | 0.004443 | 0.004794 | -19.88% | 0 | 0.001241 | 0.000000 | 189.3 | 79.5 | 134.0 |
| `swing.d60` | 0.003635 | 0.003252 | 0.003584 | 0.003508 | 0.004059 | -35.10% | 0 | 0.001628 | 0.000000 | 155.7 | 63.5 | 104.5 |
| `swing.d180` | 0.005449 | 0.005657 | 0.005413 | 0.005225 | 0.005566 | -2.71% | 1 | 0.001035 | 0.000000 | 237.6 | 108.1 | 215.5 |

**Table 6: R11, trending** (maximum cutoff 150; slice: no history; the selection is the user's):

| Configuration | Statistic | D1 | D2 | D3 | D4 | Against the default | Weeks higher | New article | No history | Rows per query | Outside the base per query | Generation, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `momentum_3d.index_age_global` (default) | 0.012400 | 0.011343 | 0.013717 | 0.010631 | 0.014066 | – | – | 0.084724 | 0.012349 | 150.0 | 100.4 | 10.5 |
| `momentum_3d.age_global` | 0.008585 | 0.007634 | 0.009056 | 0.007023 | 0.010531 | -30.76% | 0 | 0.058959 | 0.012349 | 150.0 | 67.8 | 9.8 |
| **`momentum_3d.global`** | 0.012623 | 0.011151 | 0.015410 | 0.009309 | 0.015190 | +1.80% | 2 | 0.102957 | 0.016409 | 150.0 | 108.2 | 9.5 |
| `accel_7d.index_age_global` | 0.008148 | 0.010118 | 0.009972 | 0.009140 | 0.004575 | -34.29% | 0 | 0.050261 | 0.006252 | 150.0 | 89.1 | 10.6 |
| `accel_7d.age_global` | 0.004490 | 0.005736 | 0.006289 | 0.004542 | 0.002398 | -63.79% | 0 | 0.026339 | 0.006252 | 150.0 | 51.3 | 9.9 |
| `accel_7d.global` | 0.007045 | 0.009153 | 0.009828 | 0.006881 | 0.003938 | -43.19% | 0 | 0.051035 | 0.009551 | 150.0 | 90.6 | 9.6 |
| `price_drop.index_age_global` | 0.006547 | 0.008244 | 0.005047 | 0.008027 | 0.004869 | -47.20% | 0 | 0.000939 | 0.009039 | 150.0 | 120.5 | 10.9 |
| `price_drop.age_global` | 0.007000 | 0.009260 | 0.006108 | 0.009228 | 0.003764 | -43.54% | 0 | 0.001661 | 0.009039 | 150.0 | 114.8 | 10.1 |
| `price_drop.global` | 0.006622 | 0.008335 | 0.005582 | 0.008234 | 0.004489 | -46.60% | 0 | 0.000995 | 0.008343 | 150.0 | 120.8 | 9.7 |

**Table 7: R6's pool** (at 700; the statistic is the recall added to the other five v1 channels):

| Configuration | Statistic | D1 | D2 | D3 | D4 | Against the default | Weeks higher | New article | No history | Rows per query | Outside the base per query | Generation, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`active` (default)** | 0.096081 | 0.083152 | 0.097141 | 0.098230 | 0.101863 | – | – | 0.079154 | 0.105308 | 700.0 | 453.9 | 159.3 |
| `sold28` | 0.095965 | 0.082564 | 0.097175 | 0.098205 | 0.101872 | -0.12% | 2 | 0.079654 | 0.105231 | 700.0 | 454.5 | 164.8 |

What the tables show:
- **R7**: in the two pools of new articles (first sold within 28 or 14 days), the R6 vectors score better than the content vectors, and both together lie between them; the 14-day pool beats the 28-day pool for every scorer. The pools of all articles sold within 28 days add 48–99.5% less than the default: there R7 mostly ranks articles the base already holds (153.7, 0.6 and 48.3 rows per query outside the base union, against 180.1 for the default).
- **R8, R9, R10** add nothing on the customers without history (0 in every configuration): they start from a customer's purchases. R8 and R10 gain with the window in every taxonomy and kind: the longest of their grids (365 and 180 days) is the highest.
- **R11**: the three-day momentum beats the 7-day acceleration and the price drop in every personalisation.
- **No history**: among R7–R11 only R7 and R11 add recall there: R7 0.016604–0.018935 (except the pools of articles sold within 28 days), R11 at most 0.016409. R6's pools add 0.105 to the other five v1 channels.

**The ablations** (they select nothing):
- **R7**: text vectors only −7.49%, image vectors only −7.83% against the default, which uses both.
- **R8**: without the price kernel, 0.008557 against 0.008961 for `hierarchical_price.d180`, the same configuration with it (−4.50%, derived as 0.008557 / 0.008961 − 1).
- **R9**: text only −9.43%; image only +1.14% and higher in 3 weeks, below the selected `image_heavy.tau7` (+8.60%).

**Table 8: the depth curves** (`search_depth.csv`): the union recall added to the six v1 channels at each quota, pooled over D1–D4, with the recall of the configuration alone in brackets. R1 and R4 are in the base up to 200 and 300, so they add 0 there; R10 is shown next to R4 at the same quotas.

| Quota | R7 `r6.fresh14` | R8 `department.d365` | R9 `image_heavy.tau7` | R10 `channel_directed.d180` | R11 `momentum_3d.global` | R11 default | R1 | R4 (frozen) |
|---|---|---|---|---|---|---|---|---|
| 50 | 0.009072 (0.021424) | 0.003363 (0.048631) | 0.002248 (0.047894) | 0.001827 (0.041130) | 0.006485 (0.016427) | 0.006524 (0.018752) | 0 (0.042985) | 0 (0.067597) |
| 100 | 0.016466 (0.030111) | 0.006995 (0.078180) | 0.004211 (0.059450) | 0.003864 (0.060671) | 0.013212 (0.029965) | 0.012613 (0.035454) | 0 (0.073883) | 0 (0.093321) |
| 150 | 0.021719 (0.035883) | 0.010782 (0.101331) | 0.006156 (0.068345) | 0.006027 (0.076532) | 0.018171 (0.043726) | 0.018062 (0.052366) | 0 (0.099848) | 0 (0.112562) |
| 200 | 0.025651 (0.040040) | 0.014593 (0.120445) | 0.007988 (0.075919) | 0.008209 (0.089917) | | | 0 (0.123199) | 0 (0.127594) |
| 250 | | 0.018306 (0.137177) | | 0.010309 (0.101944) | | | 0.006659 (0.145147) | 0 (0.140462) |
| 300 | | 0.022162 (0.151989) | | 0.012307 (0.112341) | | | 0.012960 (0.165204) | 0 (0.151549) |

R6's active pool, added to the other five v1 channels (with R6 alone):

| Quota | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 | 650 | 700 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| added | 0.013419 | 0.027889 | 0.042247 | 0.056283 | 0.069422 | 0.082078 | 0.094167 | 0.105818 | 0.116880 | 0.127560 | 0.137751 | 0.147776 | 0.157289 | 0.166555 |
| alone | 0.097230 | 0.146338 | 0.184001 | 0.215529 | 0.242623 | 0.266688 | 0.288392 | 0.308282 | 0.326416 | 0.343290 | 0.358922 | 0.373858 | 0.387916 | 0.401118 |

- Every curve still rises at its maximum cutoff. The quotas are chosen in v2-s2-m2 from the union of the twelve channels.
- From R6's 500 places to 700 the added recall rises from 0.127560 to 0.166555; R1's places 201–300 add 0.012960.

**Table 9: the overlap of the eleven channels** (`search_overlap.csv`, pooled over D1–D4): the share of the row channel's (query, article) pairs that the column channel also returns. The v1 channels are at the reference quotas, R7–R11 at their maxima, and R2 and R3 are whole; the rows per query of each channel are in brackets. **The R11 row and column are the default, `momentum_3d.index_age_global`**: the evaluation wrote the table before the user's choice, and the overlap of `momentum_3d.global` with the other channels was not measured.

| Row channel (rows per query) | R1 | R2 | R3 | R4 | R5 | R6 | R7 | R8 | R9 | R10 | R11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 (200.0) | – | 0.4% | 0.8% | 11.4% | 9.3% | 47.8% | 7.2% | 16.8% | 2.1% | 14.1% | 19.6% |
| R2 (23.7) | 3.7% | – | 0.7% | 26.1% | 31.5% | 22.0% | 0.3% | 17.9% | 11.9% | 13.1% | 0.9% |
| R3 (31.6) | 5.3% | 0.5% | – | 54.8% | 43.9% | 27.9% | 1.9% | 28.2% | 21.3% | 25.6% | 2.0% |
| R4 (259.1) | 8.8% | 2.4% | 6.7% | – | 33.8% | 33.1% | 0.6% | 19.3% | 12.2% | 18.0% | 1.7% |
| R5 (245.6) | 7.6% | 3.0% | 5.6% | 35.6% | – | 38.5% | 0.6% | 21.6% | 11.2% | 18.3% | 2.2% |
| R6 (500.0) | 19.1% | 1.0% | 1.8% | 17.1% | 18.9% | – | 1.8% | 16.3% | 4.9% | 13.5% | 4.5% |
| R7 (200.0) | 7.2% | 0.0% | 0.3% | 0.7% | 0.7% | 4.6% | – | 6.5% | 1.5% | 1.6% | 21.5% |
| R8 (264.5) | 12.7% | 1.6% | 3.4% | 18.9% | 20.0% | 30.7% | 4.9% | – | 9.9% | 12.8% | 7.0% |
| R9 (184.9) | 2.3% | 1.5% | 3.6% | 17.1% | 14.9% | 13.2% | 1.7% | 14.1% | – | 6.7% | 1.4% |
| R10 (238.4) | 11.8% | 1.3% | 3.4% | 19.6% | 18.9% | 28.4% | 1.4% | 14.2% | 5.2% | – | 2.8% |
| R11 (150.0) | 26.1% | 0.1% | 0.4% | 2.9% | 3.6% | 14.9% | 28.7% | 12.3% | 1.7% | 4.4% | – |

The shares are derived from the pooled rows as `shared` divided by the row channel's pairs; the rows per query as its pairs / 391,681.

- R7's candidates are the most separate: at most 7.2% of them (with R1) are in a v1 channel. 21.5% of them are also in R11.
- R11 (the default) shares 26.1% of its pairs with R1 and 28.7% with R7. 12.3% of its pairs are also in R8.

**Table 10: the deeper R1 and R6 against the files of v2-s1-m1** (`search_prefix_check.csv`): this milestone's file at its maximum cutoff, cut to v2-s1-m1's quota, against v2-s1-m1's file.

| Week | R1 at 300, first 200: rows | Rows that differ | R6 at 700, first 500: rows | Rows only in the new / only in the old |
|---|---|---|---|---|
| D1 | 15,638,600 | 0 | 39,096,500 | 22 / 22 |
| D2 | 15,461,200 | 0 | 38,653,000 | 18 / 18 |
| D3 | 24,038,000 | 0 | 60,095,000 | 52 / 52 |
| D4 | 23,198,400 | 0 | 57,996,000 | 52 / 52 |

- R1's first 200 rows at 300 equal v2-s1-m1's file at 200 in every week.
- R6 differs in at most 52 rows of 60 million per week. The cause was not checked row by row. It is the case `docs/proposal.md` §4 names: R6 selects by a float32 matrix product at its cutoff, so at a near-tie a run at 700 cut to 500 can keep another article than a run at 500. The equal counts on both sides fit a swapped article.

**Time and memory** (`search_generation_D*.csv`, `search_configurations.csv`):
- The slowest step was R7 `both.sold28` in D3, 88.4 s of work; no configuration came near the stop of 60 minutes.
- The highest peak was 14.32 GB (R6's `sold28` pool in D3), against the line of 25 GB. Every R7–R11 step stayed at or below 7.79 GB.
- Each week's steps took 1,168–1,574 s of work in all; the evaluation took 1,789 s and peaked at 3.72 GB.

**The jobs** (`jobs.csv`; the cost is run time × 0.7824784 USD per hour, an estimate, not the bill):

| Job | Run time, s | Computed cost, USD |
|---|---|---|
| generation D1 (alone) | 1,336 | 0.2904 |
| generation D2 (side by side with D3 and D4) | 1,423 | 0.3093 |
| generation D3 | 1,757 | 0.3819 |
| generation D4 | 1,758 | 0.3821 |
| evaluation | 1,820 | 0.3956 |
| keep-only: R11 `momentum_3d.global` | 61 | 0.0133 |
| **6 jobs** | **8,155** | **1.7725** |

The cap of the milestone was 10 USD.

### 4.2 v2-s2-m1: the search of R6 on the GPU profile

Run on 2026-12-03 (UTC) from commit `b8dbb3f` (tag `image-v2-s2-m1`). The trainings and update chains ran with the GPU image `sha256:ac14390291fa…` on `n1-standard-8` with one T4: 5 threads from a CPU quota of 5, and a memory line of 24 GB. The arrays, the week measurements, the rules and part D ran with the pipeline image `sha256:a35670d77ab6…` on `c4-highcpu-16`: 13 threads from a quota of 13, and a memory line of 25 GB. Both used `--threads all` (`jobs.csv`; the runtime columns of every table). The decision entries are `docs/decisions.md`, 2026-12-03, the entries of v2-s2-m1.

Labels: D1–D4 only, each read recorded before it happened:
- the label sets read by the week jobs (`label_access_D1.csv` … `label_access_D4.csv`, 7 reads);
- the purchases of D1–D3 that each update chain trains on (`label_access_update_*.csv`, 3 per chain, 18 in all);
- the label sets read by part D's evaluation (`label_access_r6v2.csv`, 4).

Numbers are rounded from the tables; the tables hold the full values.

**Records** (`results/v2_s2_m1/`):

| File | What it holds |
|---|---|
| `jobs.csv` | the 34 jobs, their run times and computed costs |
| `r6_arrays.csv` | the three sets of training arrays; v1's set (`w182_h20`) equals v1's arrays file by file (`matches_v1`, `configs/v2/r6_v1_arrays_manifest.json`) |
| `r6_training_<training>.csv` | one row per epoch of each of the 10 trainings: steps, seconds, loss, alarm loss, peaks, the checkpoint's sha256 |
| `r6_vectors_<training>.csv` | the vectors of every epoch for D1–D4, and those of v1's locked base model (`r6_vectors_v1_base.csv`) |
| `r6_update_<update>.csv` | one row per week of each of the 6 update chains |
| `r6_measures_D1.csv` … `r6_measures_D4.csv` | one row per model and week: the week's sums of the statistic, R6 alone, the slices, rows per query |
| `r6_base_qualify.csv`, `r6_base_values.csv`, `r6_base_selection.csv` | part B: the qualification of the options, the values of every training at every epoch, the base of v2 |
| `r6_update_values.csv`, `r6_update_selection.csv` | part C |
| `r6_chain_values.csv`, `r6_chain_selection.csv` | part D: v2's R6 against v1's |
| `search_r6v2_configurations.csv`, `search_r6v2_selection.csv` | part D: v2-s2-m0's evaluation again, with v2's R6 in the base |
| `label_access_*.csv` | the label reads (above) |
| `state_records/s2m1-r6/` | the 604 small records of the search's state: one per output (with the sha256 of every file), and the run-once records of the jobs; its 49 tables are the `r6_*` and `label_access_D*`, `label_access_update_*` files above |
| `state_records/s2m0-recall/` | the 30 records that part D added to the stage-2 state |

The search's state `scratch/s2m1-r6` (2,465 objects, 36,702,206,213 bytes: the arrays, every checkpoint and every vector set) was deleted on 2026-12-03 (UTC). Before that, its records had been copied here and compared with a fresh download (653 files, no difference), and part D had copied the models of v2's R6 into the stage-2 state. Its model and vector files are gone; their sha256 are in its records.

**How to read the numbers** (`docs/proposal.md` §5.4; `configs/v2/r6_search.yaml`; `hmrec.r6_search`):
- **The statistic** is that of R6's pools in §4.1: the union recall R6 adds to the other five v1 channels at the reference quotas (R1 200, R2 and R3 whole, R4 300, R5 300). It is averaged over the ladder 50, 100, … 700 and pooled by query over D1–D4, on 391,681 queries (78,193, 77,306, 120,190 and 115,992; the `queries` column of `r6_measures_D*.csv`). In part C it is pooled over D2–D4 only.
- **Part B** measures each training's model (the base) predicting all four weeks alone, at every epoch. **Part C** measures the base followed by its weekly updates: the model after the fine-tune on D1 predicts D2, and so on.
- **Alone k**: R6's own recall at quota k, pooled over the weeks. **New article** and **No history**: as in §4.1.
- **The margins** are the largest absolute difference of the statistic between seeds:
  - part B: the baseline's seeds 42, 43 and 44 at epoch 4, 0.072508 − 0.070518 = 0.001990;
  - part C: the default update's seeds 42, 43 and 44, 0.105868 − 0.105620 = 0.000248;
  - part D: the larger of the two, 0.001990.
- **The rules**, committed before the first run:
  - an option qualifies for the combination if at its best epoch it beats the baseline at epoch 4 by more than the margin in the pooled statistic and is higher in at least 3 of the 4 weeks;
  - the highest (setting, epoch) becomes the base if it beats the baseline at epoch 4 by more than the margin, by at least 1% and in at least 3 weeks;
  - the highest update replaces the default by the same rule, with at least 2 of the 3 weeks;
  - v2's R6 replaces v1's by the same rule as the base, over D1–D4.
- The margin seeds, the ablation and "no update" are reported and select nothing.

**Table 1: the outcome** (`r6_base_qualify.csv`, `r6_base_selection.csv`, `r6_update_selection.csv`, `r6_chain_selection.csv`):

| Part | Reference | Highest | Statistic: reference → highest | Difference | Margin | Against the reference | Weeks higher | Chosen |
|---|---|---|---|---|---|---|---|---|
| B, the base | `baseline` at epoch 4 | `history_50` at epoch 2 | 0.071616 → 0.078218 | 0.006602 | 0.001990 | +9.22% | 4 of 4 | `history_50` at epoch 2 |
| C, the update | `lr1e-4_e2` (v1's) | `lr3e-4_e2` | 0.105868 → 0.106982 | 0.001113 | 0.000248 | +1.05% | 3 of 3 | `lr3e-4_e2` |
| D, v2's R6 against v1's | v1's R6 | v2's R6 | 0.096081 → 0.103747 | 0.007666 | 0.001990 | +7.98% | 4 of 4 | **v2's R6 replaces v1's** |

- **Only `history_50` qualified** for the combination (+9.22%, higher in all four weeks). The rule needs two, so **no combination was trained** (`r6_base_qualify.csv`).
- **v2's R6** is `history_50` at epoch 2: v1's settings with a history of 50 purchases instead of 20 and the age bucket as its only customer field, trained for 2 epochs. Each week it is fine-tuned at learning rate 3e-4 for 2 epochs, with v1's replay of 0.5. It is in `configs/v2/recall_selected.yaml` (`r6_twotower.model`; not a lock).
- **v1's R6 measured again**: by this milestone's code it is 0.096081 pooled and 0.083152 on D1, the values v2-s2-m0 recorded (`search_configurations.csv` of v2-s2-m0: 0.0960809…, D1 0.0831522…).

**Table 2: part B, every training at its best epoch** (`r6_base_values.csv`, `r6_base_qualify.csv`; "against" and "weeks higher" compare with the baseline at epoch 4):

| Training | Change | Best epoch | Statistic | D1 | D2 | D3 | D4 | Against the baseline at epoch 4 | Weeks higher | Qualifies |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | v1's settings, age bucket only, seed 42 | 6 | 0.071669 | 0.081239 | 0.072345 | 0.068772 | 0.067769 | – | – | – |
| `temperature_003` | temperature 0.03 | 4 | 0.071303 | 0.081913 | 0.072110 | 0.067841 | 0.067199 | -0.44% | 1 | no |
| `temperature_010` | temperature 0.1 | 6 | 0.071496 | 0.081269 | 0.072211 | 0.068592 | 0.067440 | -0.17% | 1 | no |
| `output_256` | output dimension 256 | 2 | 0.071456 | 0.083713 | 0.072391 | 0.067020 | 0.067166 | -0.22% | 1 | no |
| `batch_2048` | batch 2,048 | 4 | 0.070749 | 0.081025 | 0.071428 | 0.067241 | 0.067003 | -1.21% | 0 | no |
| `history_50` | history 50 | 2 | 0.078218 | 0.090779 | 0.079217 | 0.074187 | 0.073261 | +9.22% | 4 | yes |
| `window_365` | window 365 days | 6 | 0.069704 | 0.078245 | 0.070884 | 0.066648 | 0.066326 | -2.67% | 0 | no |
| `baseline_seed43` | the baseline, seed 43 (margin) | 6 | 0.072087 | 0.082615 | 0.073573 | 0.068858 | 0.067345 | +0.66% | 3 | – |
| `baseline_seed44` | the baseline, seed 44 (margin) | 4 | 0.072508 | 0.082721 | 0.073361 | 0.069295 | 0.068385 | +1.25% | 4 | – |
| `v1_profile` | v1's settings with v1's three customer fields (ablation) | 6 | 0.071982 | 0.081838 | 0.072647 | 0.069131 | 0.067849 | +0.51% | 4 | – |

**Table 3: part B, the statistic at every epoch** (`r6_base_values.csv`):

| Training | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 |
|---|---|---|---|---|---|---|
| `baseline` | 0.069204 | 0.071532 | 0.070924 | 0.071616 | 0.068905 | 0.071669 |
| `temperature_003` | 0.068352 | 0.070912 | 0.070379 | 0.071303 | 0.069017 | 0.070409 |
| `temperature_010` | 0.068924 | 0.070654 | 0.070069 | 0.070864 | 0.068996 | 0.071496 |
| `output_256` | 0.069002 | 0.071456 | 0.071044 | 0.071330 | 0.069988 | 0.070865 |
| `batch_2048` | 0.066769 | 0.069431 | 0.069997 | 0.070749 | 0.069656 | 0.070248 |
| `history_50` | 0.072846 | 0.078218 | 0.075988 | 0.077302 | 0.074714 | 0.078003 |
| `window_365` | 0.064746 | 0.068301 | 0.068440 | 0.069239 | 0.068208 | 0.069704 |
| `baseline_seed43` | 0.067980 | 0.069523 | 0.070519 | 0.070518 | 0.070575 | 0.072087 |
| `baseline_seed44` | 0.068105 | 0.071931 | 0.071236 | 0.072508 | 0.072503 | 0.070618 |
| `v1_profile` | 0.068506 | 0.071968 | 0.070455 | 0.071848 | 0.069311 | 0.071982 |

- The statistic does not rise steadily with the epochs (the baseline: 0.071616 at epoch 4, 0.068905 at epoch 5, 0.071669 at epoch 6). Of the six options, only `history_50` is above all three seeds of the baseline at every epoch.
- **History 50** is the highest training at every epoch from 1 to 6. **Window 365** is the lowest at every epoch, and lower on the customers without history (0.0624–0.0656 over its six epochs, against 0.0816–0.0825 for the baseline; `r6_base_values.csv`).
- **Temperatures 0.03 and 0.1, output 256 and batch 2,048** are, at their best epoch, below the baseline at epoch 4 (by 0.17% to 1.21%).

**Table 4: the ablation** (`r6_base_values.csv`; at epoch 4, the epoch of v1's locked base model):

| Model | Statistic | D1 | D2 | D3 | D4 | Alone 100 | Alone 300 | Alone 500 | Alone 700 | New article | No history |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v1's locked base model, epoch 4 (trained on the laptop) | 0.073229 | 0.083152 | 0.074274 | 0.069760 | 0.069438 | 0.1184 | 0.2178 | 0.2833 | 0.3338 | 0.0404 | 0.0832 |
| `v1_profile` at epoch 4: v1's settings and fields, retrained on the T4 | 0.071848 | 0.081907 | 0.072765 | 0.068521 | 0.067903 | 0.1174 | 0.2161 | 0.2812 | 0.3313 | 0.0370 | 0.0815 |
| `baseline` at epoch 4: v1's settings, age bucket only | 0.071616 | 0.081676 | 0.072540 | 0.068291 | 0.067663 | 0.1178 | 0.2163 | 0.2808 | 0.3311 | 0.0389 | 0.0816 |
| `baseline_seed43` at epoch 4 | 0.070518 | 0.081204 | 0.071496 | 0.067339 | 0.065956 | 0.1161 | 0.2131 | 0.2774 | 0.3276 | 0.0363 | 0.0848 |
| `baseline_seed44` at epoch 4 | 0.072508 | 0.082721 | 0.073361 | 0.069295 | 0.068385 | 0.1177 | 0.2159 | 0.2809 | 0.3303 | 0.0398 | 0.0835 |

- **Retraining v1's settings on the T4** (`v1_profile`) gives 0.071848 at epoch 4, 0.001381 (1.89%) below v1's own base model (0.073229), and lower in all four weeks. The difference is less than the margin of part B (0.001990).
- **The two export-time fields**: `v1_profile` is 0.000232 (0.32%) above `baseline` at epoch 4, about an eighth of the margin. The seed-to-seed spread at epoch 4 is larger: 0.001990.

**Table 5: part C, the weekly update** (`r6_update_values.csv`; from the base `history_50` at epoch 2; D2–D4):

| Update | Learning rate × epochs per week | Statistic (D2–D4) | D2 | D3 | D4 | Against the default | Weeks higher | New article | No history |
|---|---|---|---|---|---|---|---|---|---|
| `lr1e-4_e2` | 1e-4 × 2 (v1's; default) | 0.105868 | 0.103367 | 0.104849 | 0.108592 | – | – | 0.0943 | 0.1035 |
| `lr1e-4_e1` | 1e-4 × 1 | 0.103449 | 0.101546 | 0.102263 | 0.105947 | -2.28% | 0 | 0.0855 | 0.1036 |
| `lr3e-4_e2` | 3e-4 × 2 | 0.106982 | 0.104938 | 0.106270 | 0.109081 | +1.05% | 3 | 0.1015 | 0.1035 |
| `lr3e-4_e1` | 3e-4 × 1 | 0.106329 | 0.104148 | 0.104783 | 0.109385 | +0.44% | 2 | 0.0954 | 0.1029 |
| `lr1e-4_e2_seed43` | 1e-4 × 2, seed 43 (margin) | 0.105802 | 0.103441 | 0.104468 | 0.108757 | -0.06% | 2 | 0.0936 | 0.1033 |
| `lr1e-4_e2_seed44` | 1e-4 × 2, seed 44 (margin) | 0.105620 | 0.103073 | 0.104253 | 0.108736 | -0.23% | 1 | 0.0931 | 0.1034 |
| `history_50@2` | no update: the base predicts every week (reported) | 0.075085 | 0.079217 | 0.074187 | 0.073261 | -29.08% | 0 | 0.0304 | 0.0783 |

- With no update, the base alone predicts D2–D4 at 0.075085, 29.08% below the default update. Each update chain trains on the week before the one it predicts.
- **Learning rate 3e-4 with 2 epochs** is the highest, and the only update above the default by more than the margin and by at least 1%. With 1 epoch per week, 1e-4 is 2.28% below the default and 3e-4 is 0.44% above it.

**Table 6: part D, v2's R6 against v1's** (`r6_chain_values.csv`):

| R6 | Statistic | D1 | D2 | D3 | D4 | Against v1's | Weeks higher | New article | No history | Rows per query outside the base |
|---|---|---|---|---|---|---|---|---|---|---|
| v1's (v2-s2-m0's files: v1's base for D1, v1's chain for D2–D4) | 0.096081 | 0.083152 | 0.097141 | 0.098230 | 0.101863 | – | – | 0.0792 | 0.1053 | 453.9 |
| v2's (`history_50` epoch 2 for D1; update `lr3e-4_e2` for D2–D4) | 0.103747 | 0.090779 | 0.104938 | 0.106270 | 0.109081 | +7.98% | 4 | 0.0929 | 0.1038 | 462.4 |

**Table 7: R6 alone** (`r6_chain_values.csv`, `r6_base_values.csv`; pooled over D1–D4):

| R6 | Weeks | Alone 100 | Alone 300 | Alone 500 | Alone 700 |
|---|---|---|---|---|---|
| v1's R6 (base and chain) | D1–D4 | 0.1463 | 0.2667 | 0.3433 | 0.4011 |
| v2's R6 (base and update) | D1–D4 | 0.1520 | 0.2755 | 0.3536 | 0.4122 |
| v1's base model alone | D1–D4 | 0.1184 | 0.2178 | 0.2833 | 0.3338 |
| v2's base model alone (`history_50` epoch 2) | D1–D4 | 0.1217 | 0.2245 | 0.2919 | 0.3445 |

- v2's R6 is higher than v1's in every week, at every quota of R6 alone, and on the new articles (0.0929 against 0.0792).
- **On the customers without history, v2's R6 is lower** (0.1038 against 0.1053). The slices are reported and are not part of the rule.

**Part D's steps** (v2's R6 replaced v1's):
- **The files** (`state_records/s2m0-recall/`): one week job per D week wrote into the stage-2 state `states/s2m0-recall`, under names of their own:
  - the model that predicts the week (`search/{fold}/r6v2_model/`: D1 `epoch_2.pt` of `history_50`, D2–D4 the update's `D1.pt`, `D2.pt` and `D3.pt`, with the sha256 of the search's records);
  - its vectors (`r6v2_vectors/`);
  - v2's R6 at 700 on A(a) (`r6_twotower.v2.parquet`, by the torch path);
  - R7's selected configuration generated again with these vectors (`r7_coldstart.r6.fresh14.r6v2.parquet`).
  v1's files were not touched. Compared with the copy listing of v2-s2-m0, the only object of the state that differs is `results/label_access.csv`, which equals v2-s2-m0's copy (`results/v2_s2_m0/label_access_s2m0-recall.csv`). The state now holds 354 objects, 10,315,954,322 bytes.
- **v2-s2-m0's evaluation again, with v2's R6 at 500 in the base** (`search_r6v2_selection.csv`, `search_r6v2_configurations.csv`). **Only the selected configuration and the default of each channel were measured against the new base** (the user's answer of 2026-12-03). The other configurations' files were deleted with v2-s2-m0's scratch state, and R6's pool was not chosen again.

**Table 8: the selections of v2-s2-m0 with v2's R6 in the base** (`search_r6v2_selection.csv`; the right column from `search_configurations.csv` of v2-s2-m0):

| Channel | Default | Selected | Measured as | Statistic: default → selected | Against the default | Weeks higher | Selected by the rule now | In v2-s2-m0 (v1's R6 in the base) |
|---|---|---|---|---|---|---|---|---|
| r7_coldstart | `content.fresh28` | `r6.fresh14` | `r6.fresh14.r6v2` | 0.010315 → 0.018523 | +79.57% | 4 | yes | 0.010620 → 0.018227, +71.62%, 4 weeks; replaced |
| r8_category_pop | `product_type.d180` | `department.d365` | `department.d365` | 0.008915 → 0.012017 | +34.81% | 4 | yes | 0.009290 → 0.012700, +36.72%, 4 weeks; replaced |
| r9_content_active | `balanced.tau30` | `image_heavy.tau7` | `image_heavy.tau7` | 0.004630 → 0.005040 | +8.86% | 4 | yes | 0.004743 → 0.005151, +8.60%, 4 weeks; replaced |
| r10_transition | `directed.d90` | `channel_directed.d180` | `channel_directed.d180` | 0.005468 → 0.006901 | +26.22% | 4 | yes | 0.005601 → 0.007091, +26.60%, 4 weeks; replaced |
| r11_trending | `momentum_3d.index_age_global` | `momentum_3d.global` | `momentum_3d.global` | 0.011737 → 0.012020 | +2.41% | 2 | no | 0.012400 → 0.012623, +1.80%, 2 weeks; the user decides (chosen by the user) |

- **No selection changes.** R7–R10's selections would still be made by the rule, each higher in all four weeks.
- **R11's rule outcome is the same as in v2-s2-m0**. `momentum_3d.global` is now 2.41% above the default, but still higher in only 2 of the 4 weeks, again D2 and D4. So the rule would not select it, and it stays the user's choice. Nothing was changed.
- **The reasons for the user's R11 choice still hold with the new base** (`search_r6v2_configurations.csv`):
  - it is still the higher of the two on the customers without history (0.016316 against 0.012281) and on the new articles (0.098940 against 0.081129);
  - its weekly values are 0.011152, 0.014449, 0.008531 and 0.014601, against the default's 0.011184, 0.012724, 0.009695 and 0.013569.

**Table 9: the time of every training** (`r6_training_<training>.csv`; the T4, 5 threads):

| Training | Samples | Steps per epoch | Seconds per epoch (min–max) | Training, s | GPU peak, GB |
|---|---|---|---|---|---|
| `baseline` | 6,100,012 | 11,915 | 124.3–124.9 | 747.3 | 1.20 |
| `temperature_003` | 6,100,012 | 11,915 | 135.1–142.2 | 824.5 | 1.20 |
| `temperature_010` | 6,100,012 | 11,915 | 126.9–136.2 | 772.8 | 1.20 |
| `output_256` | 6,100,012 | 11,915 | 139.0–145.1 | 840.4 | 1.21 |
| `batch_2048` | 6,100,012 | 2,979 | 68.9–70.2 | 415.3 | 1.33 |
| `history_50` | 6,100,012 | 11,915 | 154.1–157.2 | 934.8 | 2.09 |
| `window_365` | 13,663,018 | 26,686 | 294.0–296.8 | 1773.0 | 2.00 |
| `baseline_seed43` | 6,100,012 | 11,915 | 125.0–125.8 | 752.5 | 1.20 |
| `baseline_seed44` | 6,100,012 | 11,915 | 125.9–129.5 | 762.3 | 1.20 |
| `v1_profile` | 6,100,012 | 11,915 | 128.3–134.6 | 777.8 | 1.21 |

- The longest base training, `window_365`, trained in 1,773 s, at 294–297 s per epoch, and its job ran 2,089 s. No training came near the stop at 90 minutes.
- A step of the baseline took about 10.5 ms (124.8 s for 11,915 steps in epoch 1; derived). The plan had estimated 20 ms from v2-s1-m2's one fine-tune.
- 6,100,012 of the 6,160,524 samples of v1's window train; the rest belong to the 1% alarm users (7,141), which are only logged. The samples of `window_365` are 13,663,018 of 13,802,525 (`r6_arrays.csv`).

**Table 10: the time of every update chain** (`r6_update_<update>.csv`; new and replay rows are equal, v1's replay of 0.5: 282,369, 271,852 and 494,868 new rows for D1, D2 and D3):

| Update | Week trained → predicted: steps, seconds | Training, s |
|---|---|---|
| `lr1e-4_e2` | D1→D2: 2,208, 35.6; D2→D3: 2,124, 30.1; D3→D4: 3,868, 55.4 | 121.1 |
| `lr1e-4_e1` | D1→D2: 1,104, 19.8; D2→D3: 1,062, 15.3; D3→D4: 1,934, 28.0 | 63.0 |
| `lr3e-4_e2` | D1→D2: 2,208, 32.0; D2→D3: 2,124, 30.1; D3→D4: 3,868, 55.3 | 117.4 |
| `lr3e-4_e1` | D1→D2: 1,104, 20.4; D2→D3: 1,062, 15.9; D3→D4: 1,934, 28.9 | 65.2 |
| `lr1e-4_e2_seed43` | D1→D2: 2,208, 31.8; D2→D3: 2,124, 30.2; D3→D4: 3,868, 55.4 | 117.3 |
| `lr1e-4_e2_seed44` | D1→D2: 2,208, 31.9; D2→D3: 2,124, 30.0; D3→D4: 3,868, 55.0 | 116.8 |

**Table 11: the jobs and their computed costs** (`jobs.csv`; computed from run times and list prices, not the bill):

| Job | Machine | Run time, s | Cost, USD (computed) |
|---|---|---|---|
| arrays w182_h20 (v1's, compared), w182_h50, w365_h20; c4-highcpu-16 | c4-highcpu-16 | 152 | 0.0330 |
| part B training baseline (6 epochs + vectors of D1-D4), n1-standard-8 + T4 | n1-standard-8 + T4 | 998 | 0.2327 |
| part B training window_365 (6 epochs + vectors of D1-D4), n1-standard-8 + T4 | n1-standard-8 + T4 | 2089 | 0.4871 |
| part B training baseline_seed43 (margin; 6 epochs + vectors of D1-D4), n1-standard-8 + T4 | n1-standard-8 + T4 | 1066 | 0.2486 |
| part B training baseline_seed44 (margin; 6 epochs + vectors of D1-D4), n1-standard-8 + T4 | n1-standard-8 + T4 | 1034 | 0.2411 |
| part B training temperature_003 (6 epochs + vectors of D1-D4), n1-standard-8 + T4 | n1-standard-8 + T4 | 1123 | 0.2619 |
| part B training temperature_010 (6 epochs + vectors of D1-D4), n1-standard-8 + T4 | n1-standard-8 + T4 | 1058 | 0.2467 |
| part B training output_256 (6 epochs + vectors of D1-D4), n1-standard-8 + T4 | n1-standard-8 + T4 | 1210 | 0.2822 |
| part B training batch_2048 (6 epochs + vectors of D1-D4), n1-standard-8 + T4 | n1-standard-8 + T4 | 699 | 0.1630 |
| part B training history_50 (6 epochs + vectors of D1-D4), n1-standard-8 + T4 | n1-standard-8 + T4 | 1242 | 0.2896 |
| part B reference v1_base: v1's locked base model (epoch 4) encoding D1-D4, n1-standard-8 + T4 | n1-standard-8 + T4 | 92 | 0.0215 |
| part B ablation v1_profile: v1's settings with v1's three customer fields (6 epochs + vectors of D1-D4), n1-standard-8 + T4 | n1-standard-8 + T4 | 1133 | 0.2642 |
| part B measurements of D2, round 1 (62 rows), c4-highcpu-16 | c4-highcpu-16 | 2181 | 0.4741 |
| part B measurements of D1, round 1 (62 rows), c4-highcpu-16 | c4-highcpu-16 | 2239 | 0.4867 |
| part B measurements of D3, round 1 (62 rows), c4-highcpu-16 | c4-highcpu-16 | 3010 | 0.6542 |
| part B measurements of D4, round 1 (62 rows), c4-highcpu-16 | c4-highcpu-16 | 3275 | 0.7118 |
| part B stage qualify, c4-highcpu-16 | c4-highcpu-16 | 30 | 0.0065 |
| part B stage base, c4-highcpu-16 | c4-highcpu-16 | 60 | 0.0130 |
| part C update chain lr1e-4_e2 (default) from history_50@2: fine-tunes on D1-D3, vectors of D2-D4, n1-standard-8 + T4 | n1-standard-8 + T4 | 241 | 0.0562 |
| part C update chain lr1e-4_e1 from history_50@2: fine-tunes on D1-D3, vectors of D2-D4, n1-standard-8 + T4 | n1-standard-8 + T4 | 181 | 0.0422 |
| part C update chain lr3e-4_e2 from history_50@2: fine-tunes on D1-D3, vectors of D2-D4, n1-standard-8 + T4 | n1-standard-8 + T4 | 247 | 0.0576 |
| part C update chain lr3e-4_e1 from history_50@2: fine-tunes on D1-D3, vectors of D2-D4, n1-standard-8 + T4 | n1-standard-8 + T4 | 212 | 0.0494 |
| part C update chain lr1e-4_e2_seed43 (margin) from history_50@2: fine-tunes on D1-D3, vectors of D2-D4, n1-standard-8 + T4 | n1-standard-8 + T4 | 241 | 0.0562 |
| part C update chain lr1e-4_e2_seed44 (margin) from history_50@2: fine-tunes on D1-D3, vectors of D2-D4, n1-standard-8 + T4 | n1-standard-8 + T4 | 242 | 0.0564 |
| part C stage update, c4-highcpu-16 | c4-highcpu-16 | 61 | 0.0133 |
| part C measurements of D2, round 2 (6 update rows), c4-highcpu-16 | c4-highcpu-16 | 457 | 0.0993 |
| part C measurements of D3, round 2 (6 update rows), c4-highcpu-16 | c4-highcpu-16 | 394 | 0.0856 |
| part C measurements of D4, round 2 (6 update rows), c4-highcpu-16 | c4-highcpu-16 | 394 | 0.0856 |
| part D stage chain, c4-highcpu-16 | c4-highcpu-16 | 63 | 0.0137 |
| part D generate D1 on states/s2m0-recall: v2's R6 model and vectors, R6 at 700, R7 r6.fresh14 again, c4-highcpu-16 | c4-highcpu-16 | 90 | 0.0196 |
| part D generate D2 on states/s2m0-recall: v2's R6 model and vectors, R6 at 700, R7 r6.fresh14 again, c4-highcpu-16 | c4-highcpu-16 | 91 | 0.0198 |
| part D generate D3 on states/s2m0-recall: v2's R6 model and vectors, R6 at 700, R7 r6.fresh14 again, c4-highcpu-16 | c4-highcpu-16 | 123 | 0.0267 |
| part D generate D4 on states/s2m0-recall: v2's R6 model and vectors, R6 at 700, R7 r6.fresh14 again, c4-highcpu-16 | c4-highcpu-16 | 121 | 0.0263 |
| part D evaluate on states/s2m0-recall: v2-s2-m0's evaluation again with v2's R6 in the base (default and selected of R7-R11), c4-highcpu-16 | c4-highcpu-16 | 787 | 0.1711 |
| **All 34 jobs** (GPU 17: 13108 s, 3.0567 USD; CPU 17: 13528 s, 2.9404 USD) | | 26636 | 5.9971 |

- **In all, 34 jobs and 5.9971 USD computed**, against the cap of 15 USD and the plan's estimate of about 11–14 USD.
- The week measurements of round 1 took 36–55 minutes each: 62 models per week, 22–54 s of scoring and 7–14 s of measuring per model (v1's R6 is read from its file, not scored) (`r6_measures_D*.csv`). Their highest true peak was 6.71 GB (D3).

### 4.3 v2-s2-m2: R12, the sequential channel, on the GPU profile

R12, ported from the reference repository and trained on the T4 on 2026-12-04 with the images of commit `cc6fe78` (`image-v2-s2-m2`), searched on D1–D4 by the rules of `configs/v2/r12_search.yaml`, committed before the first run (`docs/proposal.md` §5.5; `docs/decisions.md`, 2026-12-04, the entries of v2-s2-m2). The records are in `results/v2_s2_m2/`: the job plan written before the first job (`job_plan.csv`), the jobs (`jobs.csv`), and the 42 tables and 420 records of the search's state with the 24 records part D wrote into the stage-2 state (`state_records/`), compared file by file with a second download (0 differences).

**How to read the values.** The statistic is the union recall R12 adds to the base of R1–R5 at the reference quotas and v2's R6 at 500 (the user's decision 2), averaged over R12's ladder 50–400 and pooled by query over the weeks; a week's value is the mean over its queries. "Share in v2's R6" is, of the labels R12 holds within 400, the share v2's R6 also holds within 500 (pooled over the labels). R12 has no row for a customer without an earlier purchase, so its value on that slice is 0. The base was chosen on the weeks its values are reported on, so they are optimistic (§8).

**Table 1: the outcome**

| Part | Reference → highest | Statistic | Difference | Margin | Relative | Weeks higher | Chosen |
|---|---|---|---|---|---|---|---|
| B, the base | `sasrec_id_h20`@5 → `gru4rec_mm_h50`@5 | 0.008995 → 0.009543 | 0.000549 | 0.000129 | +6.10% | 4 of 4 | `gru4rec_mm_h50`@5 |
| C, the update | `lr1e-4_e2` → `lr1e-4_e1` | 0.008484 → 0.008884 | 0.000400 | 0.0000768 | +4.72% | 3 of 3 | `lr1e-4_e1` |

- **The base of R12 is GRU4Rec with the content projections and a history of 50, at epoch 5**; its weekly update is learning rate 1e-4 with 1 epoch per week (`r12_base_selection.csv`, `r12_update_selection.csv`).
- **No update at all is higher than every update** on this statistic (Table 5): the base alone predicting D2–D4 gives 0.009799, 15.50% above the default update. By the committed rule it is reported and selects nothing, so the kept chain is the base on D1 and `lr1e-4_e1` on D2–D4: 0.008812 over D1–D4, 7.67% below the base alone (0.009543; `r12_chain_values.csv`). D1's kept model is the base itself (`search/D1/r12_model/epoch_5.pt` of the stage-2 state). Whether R12 enters the union, and in which form, is decided in v2-s2-m3.

**Table 2: part B, each training at its best epoch** (the default at epoch 5 is the reference; the margin seeds select nothing):

| Training | Role | Best epoch | Statistic | D1 | D2 | D3 | D4 | vs default@5 | Weeks higher | Share in v2's R6 |
|---|---|---|---|---|---|---|---|---|---|---|
| `sasrec_id_h20` | default | 5 | 0.008995 | 0.007638 | 0.008697 | 0.008607 | 0.010509 | – | – | 0.835 |
| `sasrec_id_h50` | option | 5 | 0.009138 | 0.007514 | 0.009222 | 0.008742 | 0.010589 | +1.60% | 3 | 0.844 |
| `sasrec_mm_h20` | option | 1 | 0.008679 | 0.006360 | 0.009063 | 0.008472 | 0.010201 | −3.50% | 1 | 0.837 |
| `sasrec_mm_h50` | option | 1 | 0.008864 | 0.006259 | 0.009398 | 0.008698 | 0.010436 | −1.45% | 2 | 0.844 |
| `gru4rec_mm_h20` | option | 5 | 0.009428 | 0.007992 | 0.009623 | 0.009024 | 0.010684 | +4.82% | 4 | 0.827 |
| **`gru4rec_mm_h50`** | option | 5 | 0.009543 | 0.008520 | 0.009614 | 0.009112 | 0.010634 | +6.10% | 4 | 0.838 |
| `sasrec_id_h20_seed43` | margin | 5 | 0.009040 | 0.007255 | 0.008901 | 0.008817 | 0.010568 | +0.51% | 3 | 0.833 |
| `sasrec_id_h20_seed44` | margin | 5 | 0.009123 | 0.007527 | 0.009169 | 0.008877 | 0.010424 | +1.43% | 2 | 0.832 |

**Table 3: part B, the statistic at every epoch** (`r12_base_values.csv`):

| Training | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `sasrec_id_h20` | 0.008425 | 0.008158 | 0.008590 | 0.008614 | 0.008995 |
| `sasrec_id_h50` | 0.008477 | 0.008238 | 0.008517 | 0.008812 | 0.009138 |
| `sasrec_mm_h20` | 0.008679 | 0.008245 | 0.008360 | 0.008463 | 0.008607 |
| `sasrec_mm_h50` | 0.008864 | 0.008099 | 0.008417 | 0.008492 | 0.008592 |
| `gru4rec_mm_h20` | 0.008779 | 0.008247 | 0.008863 | 0.009146 | 0.009428 |
| `gru4rec_mm_h50` | 0.008661 | 0.008224 | 0.008864 | 0.009104 | 0.009543 |
| `sasrec_id_h20_seed43` | 0.008651 | 0.008506 | 0.008619 | 0.009002 | 0.009040 |
| `sasrec_id_h20_seed44` | 0.008823 | 0.008621 | 0.008526 | 0.008701 | 0.009123 |

- **The margin** of the default's three seeds at epoch 5 is 0.000129 (0.008995, 0.009040, 0.009123).
- Every training dips at epoch 2. Six of the eight are highest at epoch 5, the last epoch trained, so a longer training might be higher (§8). The two `sasrec_mm` trainings are highest at epoch 1.
- **A history of 50** is higher than 20 for every architecture, each at its best epoch (derived from Table 2): `sasrec_id` +1.60%, `sasrec_mm` +2.13%, `gru4rec_mm` +1.23%.

**Table 4: R12 next to v2's R6** (pooled over D1–D4; R12 alone at 100–400; rows per query of the first 400):

| | Statistic | Alone at 100 | 200 | 300 | 400 | Share in v2's R6 | New article | Rows per query | Outside the base per query |
|---|---|---|---|---|---|---|---|---|---|
| R12, the kept chain (base on D1, `lr1e-4_e1` on D2–D4) | 0.008812 | 0.1435 | 0.2081 | 0.2563 | 0.2950 | 0.865 | 0.0106 | 369.7 | 75.7 |
| R12, the base alone (`gru4rec_mm_h50`@5) | 0.009543 | 0.1189 | 0.1729 | 0.2134 | 0.2461 | 0.838 | 0.0099 | 369.7 | 119.6 |
| v2's R6 (its first 400 rows; in the base) | 0 | 0.1520 | 0.2231 | 0.2755 | 0.3178 | – | – | 400.0 | 0 |

- About 84–87% of R12's hits within 400 are also hits of v2's R6 within 500. R12 alone is below v2's R6 at every quota.
- R12 returns 369.7 rows per query on average: customers without an earlier purchase get none.

**Table 5: part C, the weekly update** (from `gru4rec_mm_h50`@5, D2–D4):

| Update | Role | Statistic | D2 | D3 | D4 | vs default | Weeks higher | Alone at 400 | Share in v2's R6 | Outside the base per query |
|---|---|---|---|---|---|---|---|---|---|---|
| `lr1e-4_e2` | default | 0.008484 | 0.007944 | 0.008127 | 0.009213 | – | – | 0.3010 | 0.872 | 69.9 |
| **`lr1e-4_e1`** | option | 0.008884 | 0.008169 | 0.008227 | 0.010042 | +4.72% | 3 | 0.2969 | 0.866 | 73.9 |
| `lr3e-4_e2` | option | 0.008811 | 0.008286 | 0.008853 | 0.009118 | +3.86% | 2 | 0.3007 | 0.872 | 74.8 |
| `lr3e-4_e1` | option | 0.008260 | 0.007768 | 0.007782 | 0.009085 | −2.63% | 0 | 0.3031 | 0.874 | 67.7 |
| `lr1e-4_e2_seed43` | margin | 0.008407 | 0.007807 | 0.008012 | 0.009216 | −0.90% | 1 | 0.3009 | 0.872 | 69.6 |
| `lr1e-4_e2_seed44` | margin | 0.008429 | 0.007895 | 0.007962 | 0.009268 | −0.65% | 1 | 0.3007 | 0.873 | 69.7 |
| no update (reported) | – | 0.009799 | 0.009614 | 0.009112 | 0.010634 | +15.50% | 3 | 0.2359 | 0.832 | 128.8 |

- An update raises R12 alone at 400 from 0.236 to 0.297–0.303, but makes its lists more like the base's: the rows outside the base fall from 128.8 to 67.7–74.8 per query, and the share of its hits that v2's R6 also holds rises from 0.832 to 0.866–0.874. What R12 adds to the base falls.
- The updates trained on 254,897–466,074 new rows per week and as many replay rows (`r12_update_*.csv`); each read of a D week's purchases was recorded first.

**Table 6: R12 on the T4 against the CPU** (the default's first epoch, the same 5,473 steps in the same order; the user's answer to phase 1; speed only):

| Device | Machine | Epoch, s | ms per step | Loss | Cost of the epoch, USD (derived: seconds × price) |
|---|---|---|---|---|---|
| T4 | `n1-standard-8`, 5 threads | 237.1 | 43.3 | 6.3414 | 0.0553 |
| CPU | `c4-highcpu-16`, 13 threads | 1,638.9 | 299.4 | 6.3391 | 0.3562 |

- The T4 is 6.9 times faster per epoch and 6.4 times cheaper (derived). The CPU job ran 1,691 s and cost 0.3675 USD (`jobs.csv`), against 10–15 minutes and 0.13–0.20 USD in the plan.

**Table 7: the time of every training** (`r12_training_*.csv`, `jobs.csv`; 5 epochs of 5,473 steps; the examples, 5,604,271, built in 8.9–10.7 s):

| Training | s per epoch | ms per step | Training, s | Job, s | USD |
|---|---|---|---|---|---|
| `sasrec_id_h20` | 237.0–237.7 | 43.3–43.4 | 1,187 | 1,419 | 0.3309 |
| `sasrec_id_h50` | 471.4–471.6 | 86.1–86.2 | 2,358 | 2,627 | 0.6126 |
| `sasrec_mm_h20` | 258.4–261.1 | 47.2–47.7 | 1,301 | 1,539 | 0.3589 |
| `sasrec_mm_h50` | 503.8–504.6 | 92.1–92.2 | 2,521 | 2,778 | 0.6478 |
| `gru4rec_mm_h20` | 111.2–117.3 | 20.3–21.4 | 577 | 816 | 0.1903 |
| `gru4rec_mm_h50` | 186.0–188.5 | 34.0–34.4 | 935 | 1,177 | 0.2745 |
| `sasrec_id_h20_seed43` | 235.8–241.6 | 43.1–44.1 | 1,200 | 1,450 | 0.3381 |
| `sasrec_id_h20_seed44` | 237.8–239.3 | 43.4–43.7 | 1,191 | 1,418 | 0.3307 |

- The longest training took 2,521 s (`sasrec_mm_h50`), far below the stop at 90 minutes. SASRec's two Transformer layers take most of a step: `sasrec_id_h20` 43 ms against `gru4rec_mm_h20` 20 ms, and a history of 50 doubles SASRec's step.
- An update chain took 151–242 s per job: 31.5–37.2 ms per step (`r12_update_*.csv`).
- A week job measured 41 models in 845–1,720 s: 12.9–24.9 s of scoring top 400 per model (once 231.4 s, in D3) and 4.6–8.2 s of measuring (`r12_measures_D*.csv`).

**Table 8: plan against actual** (the plan: `job_plan.csv`, written before the first job; the actual: `jobs.csv`):

| Part | Jobs | Machine | Planned minutes per job | Actual run time per job, s | Planned USD | Actual USD |
|---|---|---|---|---|---|---|
| B: base trainings, history 20 (with the margin seeds) | 5 | T4 | 12–22 | 816–1,539 | 0.8395–1.5391 | 1.5489 |
| B: base trainings, history 50 | 3 | T4 | 16–31 | 1,177–2,778 | 0.6716–1.3012 | 1.5349 |
| B: speed of the default on the CPU | 1 | C4 | 10–15 | 1,691 | 0.1304–0.1956 | 0.3675 |
| B: measuring round 1 (41 models per week) | 4 | C4 | 23–37 | 845–1,720 | 1.1998–1.9301 | 1.0561 |
| B–D: the stages base, update, chain | 3 | C4 | 1–2 | 60–61 | 0.0391–0.0782 | 0.0393 |
| C: weekly-update chains | 6 | T4 | 6–9 | 151–242 | 0.5037–0.7555 | 0.2892 |
| C: measuring round 2 (6 models per week) | 3 | C4 | 7–8 | 242–362 | 0.2739–0.3130 | 0.2100 |
| D: keep one D week | 4 | C4 | 2–3 | 60–91 | 0.1043–0.1565 | 0.0659 |
| **total** | **29** | | | | **3.7623–6.2692** | **5.1118** |

- **The total came within the plan**: 5.1118 USD is 0.82–1.36 of its two ends (derived). The parts did not: the trainings cost 3.0838 USD against 1.51–2.84, because a step took 20–92 ms against the 15–50 ms assumed from R6's 10.5 ms, mostly in SASRec's Transformer layers; the CPU epoch cost 1.9–2.8 times its plan. Measuring cost 1.2661 USD against 1.47–2.24 USD, because scoring top 400 took 13–25 s per model against the 22–54 s of R6's top 700 that the plan was based on.
- 29 jobs, 4.018 GPU hours and 2.222 CPU hours (derived from `jobs.csv`), from 00:44 to 04:24 UTC on 2026-12-04 (3.66 h).

**The run.** No ci run or job failed and no memory line was passed: the highest true peak was 9.89 GB in a week job (line 25 GB) and 5.49 GB in a GPU job (line 24 GB), with at most 1.48 GB on the T4. Labels: D1–D4 only, each read recorded before it happened: 7 reads of label sets by the week jobs and 18 reads of the purchases of D1–D3 by the six update chains; part D read none (the stage-2 state's `label_access.csv` is unchanged). **The kept files**: part D wrote 48 objects into `states/s2m0-recall`: for each D week, the model that predicts it (`search/{fold}/r12_model/`), its vectors (`r12_vectors/`) and R12 at 400 (`r12_sequential.parquet`), each with its record, and the 8 records of its jobs; nothing else of the state changed. `configs/v2/recall_selected.yaml` names R12 (`r12_sequential`; not a lock). The search's state `scratch/s2m2-r12` (1,693 objects, 20,117,400,204 bytes) was deleted after its records were copied.

### 4.4 v2-s2-m3: the union of the twelve channels, the lock, the frozen candidates of F and V

Part A ran twice.

- **The first run** (2026-12-04, below) gave its channels unequal maximum cutoffs. Its results were seen, and the user decided to run part A again at a uniform ceiling and K grid (2026-12-05, `docs/decisions.md`, "v2-s2-m3: part A is run again at a uniform ceiling"; a redesign after results were seen).
- **The first run's tables are kept here and are not used for the decision.**
- **The second run** (2026-12-05) is at the end of this section; its tables are the ones for the decision.
- **The user chose the lock on 2026-12-06**: the proposed union of the second run at 1,500, with four nested depths. Parts B (the lock and its check), C (the frozen candidates) and the plan against actual follow the second run below; §4.5 closes stage 2.

#### Part A, first run (2026-12-04; not used for the decision)

Part A's first run ran on 2026-12-04 as two CPU jobs. Every number below is from `results/v2_s2_m3/`: copies of the tables of `scratch/s2m3-union` (deleted on 2026-12-06, after the copies were compared with it) and of the stage-2 state's `union_r6_deep.csv`. The job's log lines are quoted in `docs/decisions.md`, 2026-12-04, "v2-s2-m3: part A's results". Union recall, candidates per query, the zero-hit share, RRF Recall@300 and the two slices are pooled by query over D1–D4 (`configs/v2/union_search.yaml`). Nothing was selected here; the committed rule and the user decide.

- **The reference** (`union_reference.csv`): v1's six channels at v1's quotas, computed by the new code from their frozen files. Union recall 0.2524, 307.1 candidates per query, zero-hit share 0.5055, RRF Recall@300 0.2431. These are v2-s1-m1's record (§3.2).
- **v2's R6 at 1,000** (`union_r6_deep.csv`): 1,000 rows for every query of D1–D4.
  - Its first 700 rows against the file at 700: 56, 30, 55 and 68 queries differ, by 2 rows each (112, 60, 110 and 136 rows), out of 78,193, 77,306, 120,190 and 115,992 queries. This is a difference at a near-tie; it is reported and not fixed (reading 6 of phase 1).
  - The job's process peaked at 13.08 GB on D1 and D2 and at 22.84 GB on D3 and D4, of the line of 25 GB.

**Table 1: the four budgets.** Sources: `union_budgets.csv` (the twelve-channel curve at its last step not above the budget), `union_proposed.csv` (the allocation without the channels that failed inclusion, Table 3) and `union_reference.csv`.

| Budget | Union | Step | Quotas | Candidates per query | Union recall | Zero-hit share | RRF Recall@300 | New-article recall | No-history recall |
|---|---|---|---|---|---|---|---|---|---|
| – | v1's six at v1's quotas | – | R1 100, R2 30, R3 50, R4 100, R5 100, R6 100 | 307.1 | 0.2524 | 0.5055 | 0.2431 | 0.1812 | 0.1300 |
| 800 | twelve channels (the curve) | 22 | R2 100, R3 100, R5 50, R6 600, R7 50, R12 400 | 768.3 | 0.4414 | 0.2960 | 0.2810 | 0.4252 | 0.3028 |
| 800 | proposed (without R8, R9, R10, R11, R12) | 16 | R2 100, R3 100, R5 50, R6 700, R7 50 | 784.5 | 0.4428 | 0.2957 | 0.2746 | 0.4225 | 0.3293 |
| 1,000 | twelve channels (the curve) | 27 | R2 100, R3 100, R5 50, R6 850, R7 50, R12 400 | 977.0 | 0.4871 | 0.2568 | 0.2810 | 0.4496 | 0.3642 |
| 1,000 | proposed (without R8, R9, R10, R11, R12) | 21 | R1 50, R2 100, R3 100, R5 50, R6 900, R7 50 | 990.2 | 0.4873 | 0.2566 | 0.2696 | 0.4508 | 0.3757 |
| 1,200 | twelve channels (the curve) | 34 | R1 100, R2 100, R3 100, R5 100, R6 1000, R7 100, R12 400 | 1,199.5 | 0.5265 | 0.2252 | 0.2772 | 0.5518 | 0.4046 |
| 1,200 | proposed (without R8, R9, R10, R11, R12) | 28 | R1 150, R2 100, R3 100, R4 50, R5 100, R6 1000, R7 100 | 1,194.4 | 0.5230 | 0.2280 | 0.2541 | 0.5529 | 0.4069 |
| 1,500 | twelve channels (the curve) | 49 | R1 300, R2 100, R3 100, R4 50, R5 300, R6 1000, R7 100, R8 200, R11 100, R12 400 | 1,484.5 | 0.5616 | 0.1988 | 0.2763 | 0.6213 | 0.4223 |
| 1,500 | proposed (without R8, R9, R10, R11, R12) | 40 | R1 300, R2 100, R3 100, R4 150, R5 400, R6 1000, R7 150 | 1,467.9 | 0.5548 | 0.2042 | 0.2622 | 0.6214 | 0.4200 |

**Table 2: union recall and candidates per query by week** (the same unions):

| Budget | Union | D1 | D2 | D3 | D4 | candidates D1 | D2 | D3 | D4 |
|---|---|---|---|---|---|---|---|---|---|
| 800 | curve | 0.4296 | 0.4618 | 0.4283 | 0.4494 | 778.2 | 759.8 | 762.9 | 773.0 |
| 800 | proposed | 0.4306 | 0.4653 | 0.4313 | 0.4478 | 789.1 | 778.8 | 782.8 | 786.9 |
| 1,000 | curve | 0.4732 | 0.5075 | 0.4754 | 0.4951 | 988.7 | 967.5 | 971.5 | 981.0 |
| 1,000 | proposed | 0.4756 | 0.5084 | 0.4762 | 0.4927 | 1,001.7 | 981.1 | 985.6 | 993.2 |
| 1,200 | curve | 0.5161 | 0.5456 | 0.5126 | 0.5350 | 1,221.3 | 1,184.5 | 1,190.3 | 1,204.4 |
| 1,200 | proposed | 0.5144 | 0.5428 | 0.5094 | 0.5299 | 1,214.1 | 1,180.4 | 1,186.0 | 1,199.2 |
| 1,500 | curve | 0.5600 | 0.5811 | 0.5433 | 0.5686 | 1,522.4 | 1,467.6 | 1,464.1 | 1,491.4 |
| 1,500 | proposed | 0.5519 | 0.5736 | 0.5381 | 0.5615 | 1,488.9 | 1,452.3 | 1,458.6 | 1,473.8 |

**Table 3: inclusion of R7–R12** (`union_leave_one_out.csv`).
- The union with the channel is the curve's union at the budget. The union without it is the allocation run again without the channel, to the same budget.
- "Relative" is the pooled union recall with the channel over the recall without it, minus 1.
- A channel stays if that is at least +1% and higher in at least 3 of 4 weeks. R7 and R11 also stay if that holds on their slice.

| Budget | Channel | Its quota in the curve | Without it: candidates, recall | Union recall with it, relative | Weeks higher | Slice | Slice relative | Slice weeks higher | Stays |
|---|---|---|---|---|---|---|---|---|---|
| 800 | R7 | 50 | 772.9, 0.4411 | +0.06% | 2 | new_article | +26.33% | 4 | yes |
| 800 | R8 | 0 | 768.3, 0.4414 | +0.00% | 0 | – | – | – | no |
| 800 | R9 | 0 | 768.3, 0.4414 | +0.00% | 0 | – | – | – | no |
| 800 | R10 | 0 | 768.3, 0.4414 | +0.00% | 0 | – | – | – | no |
| 800 | R11 | 0 | 768.3, 0.4414 | +0.00% | 0 | no_history | +0.00% | 0 | no |
| 800 | R12 | 400 | 784.5, 0.4428 | -0.31% | 1 | – | – | – | no |
| 1,000 | R7 | 50 | 960.1, 0.4818 | +1.09% | 4 | new_article | +17.91% | 4 | yes |
| 1,000 | R8 | 0 | 977.0, 0.4871 | +0.00% | 0 | – | – | – | no |
| 1,000 | R9 | 0 | 977.0, 0.4871 | +0.00% | 0 | – | – | – | no |
| 1,000 | R10 | 0 | 977.0, 0.4871 | +0.00% | 0 | – | – | – | no |
| 1,000 | R11 | 0 | 977.0, 0.4871 | +0.00% | 0 | no_history | +0.00% | 0 | no |
| 1,000 | R12 | 400 | 990.2, 0.4873 | -0.04% | 1 | – | – | – | no |
| 1,200 | R7 | 100 | 1,160.9, 0.5184 | +1.55% | 4 | new_article | +17.96% | 4 | yes |
| 1,200 | R8 | 0 | 1,199.5, 0.5265 | +0.00% | 0 | – | – | – | no |
| 1,200 | R9 | 0 | 1,199.5, 0.5265 | +0.00% | 0 | – | – | – | no |
| 1,200 | R10 | 0 | 1,199.5, 0.5265 | +0.00% | 0 | – | – | – | no |
| 1,200 | R11 | 0 | 1,199.5, 0.5265 | +0.00% | 0 | no_history | +0.00% | 0 | no |
| 1,200 | R12 | 400 | 1,194.4, 0.5230 | +0.66% | 4 | – | – | – | no |
| 1,500 | R7 | 100 | 1,487.5, 0.5593 | +0.41% | 4 | new_article | +8.59% | 4 | yes |
| 1,500 | R8 | 200 | 1,491.6, 0.5613 | +0.06% | 2 | – | – | – | no |
| 1,500 | R9 | 0 | 1,484.5, 0.5616 | +0.00% | 0 | – | – | – | no |
| 1,500 | R10 | 0 | 1,484.5, 0.5616 | +0.00% | 0 | – | – | – | no |
| 1,500 | R11 | 100 | 1,485.5, 0.5612 | +0.07% | 2 | no_history | +0.57% | 4 | no |
| 1,500 | R12 | 400 | 1,478.6, 0.5579 | +0.67% | 4 | – | – | – | no |

**Table 4: leave one out of R1–R6** (the same table; these channels are reported and never dropped):

| Budget | Channel | Its quota | Without it: candidates per query | Without it: union recall | With it, relative | Weeks higher |
|---|---|---|---|---|---|---|
| 800 | R1 | 0 | 768.3 | 0.4414 | +0.00% | 0 |
| 800 | R2 | 100 | 791.9 | 0.4459 | -1.01% | 0 |
| 800 | R3 | 100 | 763.9 | 0.4394 | +0.45% | 4 |
| 800 | R4 | 0 | 768.3 | 0.4414 | +0.00% | 0 |
| 800 | R5 | 50 | 799.1 | 0.4486 | -1.61% | 0 |
| 800 | R6 | 600 | 777.8 | 0.4152 | +6.31% | 4 |
| 1,000 | R1 | 0 | 977.0 | 0.4871 | +0.00% | 0 |
| 1,000 | R2 | 100 | 976.1 | 0.4856 | +0.31% | 4 |
| 1,000 | R3 | 100 | 972.5 | 0.4853 | +0.38% | 4 |
| 1,000 | R4 | 0 | 977.0 | 0.4871 | +0.00% | 0 |
| 1,000 | R5 | 50 | 982.1 | 0.4878 | -0.13% | 0 |
| 1,000 | R6 | 850 | 994.2 | 0.4476 | +8.82% | 4 |
| 1,200 | R1 | 100 | 1,187.8 | 0.5241 | +0.44% | 4 |
| 1,200 | R2 | 100 | 1,194.5 | 0.5245 | +0.37% | 4 |
| 1,200 | R3 | 100 | 1,194.8 | 0.5248 | +0.32% | 4 |
| 1,200 | R4 | 0 | 1,199.5 | 0.5265 | +0.00% | 0 |
| 1,200 | R5 | 100 | 1,191.4 | 0.5250 | +0.29% | 4 |
| 1,200 | R6 | 1000 | 1,198.4 | 0.4705 | +11.90% | 4 |
| 1,500 | R1 | 300 | 1,495.5 | 0.5582 | +0.60% | 4 |
| 1,500 | R2 | 100 | 1,493.1 | 0.5615 | +0.02% | 4 |
| 1,500 | R3 | 100 | 1,494.9 | 0.5617 | -0.02% | 1 |
| 1,500 | R4 | 50 | 1,499.2 | 0.5629 | -0.23% | 0 |
| 1,500 | R5 | 300 | 1,488.6 | 0.5601 | +0.26% | 4 |
| 1,500 | R6 | 1000 | 1,480.6 | 0.4924 | +14.06% | 4 |

**Table 5: add one in** (`union_add_one_in.csv`). The start is R1–R6 allocated to the budget. Each row adds the channel of R7–R12 whose allocation, with the channels so far, reaches the highest union recall at the budget. A tie goes to the earlier channel.

| Budget | Order | Added | Quotas | Candidates per query | Union recall | RRF Recall@300 |
|---|---|---|---|---|---|---|
| 800 | 0 | R1–R6 | R2 100, R3 100, R5 50, R6 750 | 797.8 | 0.4444 | 0.2815 |
| 800 | 1 | R8 | R2 100, R3 100, R5 50, R6 750 | 797.8 | 0.4444 | 0.2815 |
| 800 | 2 | R9 | R2 100, R3 100, R5 50, R6 750 | 797.8 | 0.4444 | 0.2815 |
| 800 | 3 | R10 | R2 100, R3 100, R5 50, R6 750 | 797.8 | 0.4444 | 0.2815 |
| 800 | 4 | R11 | R2 100, R3 100, R5 50, R6 750 | 797.8 | 0.4444 | 0.2815 |
| 800 | 5 | R7 | R2 100, R3 100, R5 50, R6 700, R7 50 | 784.5 | 0.4428 | 0.2746 |
| 800 | 6 | R12 | R2 100, R3 100, R5 50, R6 600, R7 50, R12 400 | 768.3 | 0.4414 | 0.2810 |
| 1,000 | 0 | R1–R6 | R1 50, R2 100, R3 100, R5 50, R6 900 | 960.1 | 0.4795 | 0.2774 |
| 1,000 | 1 | R7 | R1 50, R2 100, R3 100, R5 50, R6 900, R7 50 | 990.2 | 0.4873 | 0.2696 |
| 1,000 | 2 | R8 | R1 50, R2 100, R3 100, R5 50, R6 900, R7 50 | 990.2 | 0.4873 | 0.2696 |
| 1,000 | 3 | R9 | R1 50, R2 100, R3 100, R5 50, R6 900, R7 50 | 990.2 | 0.4873 | 0.2696 |
| 1,000 | 4 | R10 | R1 50, R2 100, R3 100, R5 50, R6 900, R7 50 | 990.2 | 0.4873 | 0.2696 |
| 1,000 | 5 | R11 | R1 50, R2 100, R3 100, R5 50, R6 900, R7 50 | 990.2 | 0.4873 | 0.2696 |
| 1,000 | 6 | R12 | R2 100, R3 100, R5 50, R6 850, R7 50, R12 400 | 977.0 | 0.4871 | 0.2810 |
| 1,200 | 0 | R1–R6 | R1 300, R2 100, R3 100, R4 50, R5 100, R6 1000 | 1,193.7 | 0.5204 | 0.2653 |
| 1,200 | 1 | R7 | R1 150, R2 100, R3 100, R4 50, R5 100, R6 1000, R7 100 | 1,194.4 | 0.5230 | 0.2541 |
| 1,200 | 2 | R12 | R1 100, R2 100, R3 100, R5 100, R6 1000, R7 100, R12 400 | 1,199.5 | 0.5265 | 0.2772 |
| 1,200 | 3 | R8 | R1 100, R2 100, R3 100, R5 100, R6 1000, R7 100, R12 400 | 1,199.5 | 0.5265 | 0.2772 |
| 1,200 | 4 | R9 | R1 100, R2 100, R3 100, R5 100, R6 1000, R7 100, R12 400 | 1,199.5 | 0.5265 | 0.2772 |
| 1,200 | 5 | R10 | R1 100, R2 100, R3 100, R5 100, R6 1000, R7 100, R12 400 | 1,199.5 | 0.5265 | 0.2772 |
| 1,200 | 6 | R11 | R1 100, R2 100, R3 100, R5 100, R6 1000, R7 100, R12 400 | 1,199.5 | 0.5265 | 0.2772 |
| 1,500 | 0 | R1–R6 | R1 300, R2 100, R3 100, R4 400, R5 400, R6 1000 | 1,466.5 | 0.5448 | 0.2668 |
| 1,500 | 1 | R7 | R1 300, R2 100, R3 100, R4 150, R5 400, R6 1000, R7 150 | 1,467.9 | 0.5548 | 0.2622 |
| 1,500 | 2 | R12 | R1 300, R2 100, R3 100, R4 100, R5 400, R6 1000, R7 150, R12 400 | 1,478.9 | 0.5594 | 0.2817 |
| 1,500 | 3 | R11 | R1 300, R2 100, R3 100, R4 50, R5 400, R6 1000, R7 100, R11 150, R12 400 | 1,491.6 | 0.5613 | 0.2757 |
| 1,500 | 4 | R8 | R1 300, R2 100, R3 100, R4 50, R5 300, R6 1000, R7 100, R8 200, R11 100, R12 400 | 1,484.5 | 0.5616 | 0.2763 |
| 1,500 | 5 | R9 | R1 300, R2 100, R3 100, R4 50, R5 300, R6 1000, R7 100, R8 200, R11 100, R12 400 | 1,484.5 | 0.5616 | 0.2763 |
| 1,500 | 6 | R10 | R1 300, R2 100, R3 100, R4 50, R5 300, R6 1000, R7 100, R8 200, R11 100, R12 400 | 1,484.5 | 0.5616 | 0.2763 |

**Table 6: the overlap at each budget's curve** (`union_overlap_channels.csv`). Only channels with places are shown. Values are per query, pooled over D1–D4. "Recall alone" is the channel's own recall within its quota.

| Budget | Channel | Quota | Rows per query | Rows no other channel returns, per query | Recall alone | Recall of the labels only it returns |
|---|---|---|---|---|---|---|
| 800 | R2 | 100 | 23.7 | 16.3 | 0.0443 | 0.0052 |
| 800 | R3 | 100 | 31.6 | 19.2 | 0.0344 | 0.0062 |
| 800 | R5 | 50 | 40.9 | 9.4 | 0.0804 | 0.0025 |
| 800 | R6 | 600 | 600.0 | 300.1 | 0.3848 | 0.1049 |
| 800 | R7 | 50 | 50.0 | 36.3 | 0.0231 | 0.0103 |
| 800 | R12 | 400 | 369.7 | 79.5 | 0.2950 | 0.0230 |
| 1,000 | R2 | 100 | 23.7 | 15.9 | 0.0443 | 0.0046 |
| 1,000 | R3 | 100 | 31.6 | 18.1 | 0.0344 | 0.0054 |
| 1,000 | R5 | 50 | 40.9 | 8.0 | 0.0804 | 0.0019 |
| 1,000 | R6 | 850 | 850.0 | 508.7 | 0.4483 | 0.1506 |
| 1,000 | R7 | 50 | 50.0 | 31.5 | 0.0231 | 0.0083 |
| 1,000 | R12 | 400 | 369.7 | 48.5 | 0.2950 | 0.0123 |
| 1,200 | R1 | 100 | 100.0 | 27.4 | 0.0739 | 0.0046 |
| 1,200 | R2 | 100 | 23.7 | 15.3 | 0.0443 | 0.0037 |
| 1,200 | R3 | 100 | 31.6 | 16.4 | 0.0344 | 0.0042 |
| 1,200 | R5 | 100 | 81.9 | 20.4 | 0.1081 | 0.0037 |
| 1,200 | R6 | 1000 | 1,000.0 | 605.9 | 0.4797 | 0.1566 |
| 1,200 | R7 | 100 | 100.0 | 73.5 | 0.0318 | 0.0140 |
| 1,200 | R12 | 400 | 369.7 | 34.7 | 0.2950 | 0.0080 |
| 1,500 | R1 | 300 | 300.0 | 91.3 | 0.1652 | 0.0133 |
| 1,500 | R2 | 100 | 23.7 | 14.0 | 0.0443 | 0.0023 |
| 1,500 | R3 | 100 | 31.6 | 12.1 | 0.0344 | 0.0021 |
| 1,500 | R4 | 50 | 44.9 | 7.8 | 0.0676 | 0.0008 |
| 1,500 | R5 | 300 | 245.6 | 88.2 | 0.1706 | 0.0103 |
| 1,500 | R6 | 1000 | 1,000.0 | 500.5 | 0.4797 | 0.1160 |
| 1,500 | R7 | 100 | 100.0 | 49.5 | 0.0318 | 0.0077 |
| 1,500 | R8 | 200 | 177.6 | 67.8 | 0.1204 | 0.0074 |
| 1,500 | R11 | 100 | 100.0 | 45.0 | 0.0300 | 0.0051 |
| 1,500 | R12 | 400 | 369.7 | 28.5 | 0.2950 | 0.0059 |

- The curve's union holds 768.3, 977.0, 1,199.5 and 1,484.5 pairs per query at the four budgets. On average 1.452, 1.398, 1.423 and 1.612 channels return each pair (`channels_per_pair`).
- The columns `rows_per_query` and `unique_rows_per_query` of the table were written as `np.float64(...)`, the repr of a numpy number. The values are right. The writer is fixed for any later run (`docs/decisions.md`).

**What the tables show** (descriptive; the rule and the user decide):

- **The rule keeps R7 at every budget and drops R8–R12 at every budget.**
  - R7 passes on its slice at all four budgets: +8.59% to +26.33% on the new-article labels, in 4 of 4 weeks. It also passes on the whole union at 1,000 and 1,200: +1.09% and +1.55%, in 4 weeks.
  - R12 changes the union recall by −0.31% (800), −0.04% (1,000), +0.66% (1,200) and +0.67% (1,500). All four are below the rule's 1%.
  - R8 and R11 have places only at 1,500, where they add +0.06% and +0.07%. R11 is +0.57% on its slice.
  - R9 and R10 have no places at any budget.
- **R12 takes places early but adds little at a budget.**
  - The allocation gives R12 the second step, and R12 reaches its maximum of 400 by step 21 (Table 7).
  - Its rows that no other channel returns fall from 79.5 per query at 800 to 28.5 at 1,500 (Table 6).
  - At 400 it returns 369.7 rows per query, and none for a customer without history. The proposed union gives R12's places to R6, so it is higher on that slice at 800 and 1,000: 0.3293 against 0.3028, and 0.3757 against 0.3642.
- **R12 raises the RRF Recall@300 at every budget.** RRF Recall@300 is reported next to the union recall but is not part of the inclusion rule.
  - The curve's union against the proposed one: 0.2810 against 0.2746 (800), 0.2810 against 0.2696 (1,000), 0.2772 against 0.2541 (1,200), and 0.2763 against 0.2622 (1,500).
  - In add one in, adding R12 raises it from 0.2541 to 0.2772 at 1,200 and from 0.2622 to 0.2817 at 1,500 (Table 5).
- **A budget is read at a step, so two unions at one budget have different numbers of candidates per query.**
  - At 800, the curve's union has 768.3 and the union without R12 has 784.5.
  - The step after each budget's step adds 39.9, 43.8, 18.7 and 22.3 candidates per query. These are derived from Table 7: steps 22 to 23, 27 to 28, 34 to 35 and 49 to 50.
- **v2's R6 carries the union.** The union with it is 6.31% (800) to 14.06% (1,500) higher than the allocation without it (Table 4). Its own recall within its quota is 0.3848–0.4797 (Table 6).
- **R1–R6 are never dropped, but the allocation gives some of them no places** (Table 1):
  - R1 has none at 800 in both forms, and none at 1,000 in the curve's union.
  - R4 has none at 800 and 1,000 in both forms, and none at 1,200 in the curve's union.
  - A channel without places is not in a locked union, because part B takes only the positive quotas.
- From 800 to 1,500, the proposed union's recall rises from 0.4428 to 0.5548 (+0.1120) for 683.4 more candidates per query (derived from Table 1).

**Table 7: the curve in steps** (`union_curve.csv`). The start is R2 and R3 whole. Each step adds 50 places to the channel with the highest gain in union recall per added candidate. The quota in brackets is the channel's quota after the step.

| Step | Channel (its new quota) | Candidates per query | Union recall | Zero-hit share | RRF Recall@300 | New-article recall | No-history recall |
|---|---|---|---|---|---|---|---|
| 0 | start: R2, R3 whole | 55.2 | 0.0783 | 0.8365 | 0.0783 | 0.0476 | 0.0000 |
| 1 | R6 (50) | 101.3 | 0.1504 | 0.6763 | 0.1504 | 0.0982 | 0.0563 |
| 2 | R12 (50) | 121.2 | 0.1704 | 0.6393 | 0.1704 | 0.1120 | 0.0563 |
| 3 | R6 (100) | 160.9 | 0.2033 | 0.5838 | 0.2033 | 0.1380 | 0.0932 |
| 4 | R12 (100) | 187.1 | 0.2212 | 0.5555 | 0.2210 | 0.1507 | 0.0932 |
| 5 | R6 (150) | 224.8 | 0.2453 | 0.5194 | 0.2439 | 0.1711 | 0.1237 |
| 6 | R6 (200) | 266.8 | 0.2683 | 0.4872 | 0.2639 | 0.1895 | 0.1495 |
| 7 | R12 (150) | 289.1 | 0.2796 | 0.4725 | 0.2721 | 0.1984 | 0.1495 |
| 8 | R6 (250) | 329.4 | 0.2986 | 0.4479 | 0.2822 | 0.2145 | 0.1739 |
| 9 | R12 (200) | 353.3 | 0.3089 | 0.4350 | 0.2840 | 0.2224 | 0.1739 |
| 10 | R6 (300) | 392.4 | 0.3252 | 0.4154 | 0.2860 | 0.2366 | 0.1955 |
| 11 | R12 (250) | 417.3 | 0.3348 | 0.4045 | 0.2867 | 0.2444 | 0.1955 |
| 12 | R6 (350) | 455.5 | 0.3490 | 0.3886 | 0.2868 | 0.2564 | 0.2143 |
| 13 | R6 (400) | 495.9 | 0.3630 | 0.3732 | 0.2868 | 0.2690 | 0.2313 |
| 14 | R12 (300) | 518.6 | 0.3704 | 0.3653 | 0.2873 | 0.2757 | 0.2313 |
| 15 | R6 (450) | 558.2 | 0.3831 | 0.3521 | 0.2872 | 0.2868 | 0.2480 |
| 16 | R5 (50) | 569.4 | 0.3865 | 0.3487 | 0.2862 | 0.2873 | 0.2480 |
| 17 | R7 (50) | 609.2 | 0.3984 | 0.3367 | 0.2806 | 0.4014 | 0.2599 |
| 18 | R6 (500) | 649.0 | 0.4099 | 0.3256 | 0.2805 | 0.4074 | 0.2743 |
| 19 | R12 (350) | 669.4 | 0.4156 | 0.3202 | 0.2808 | 0.4109 | 0.2743 |
| 20 | R6 (550) | 708.6 | 0.4261 | 0.3102 | 0.2808 | 0.4167 | 0.2888 |
| 21 | R12 (400) | 729.7 | 0.4317 | 0.3051 | 0.2811 | 0.4198 | 0.2888 |
| 22 | R6 (600) | 768.3 | 0.4414 | 0.2960 | 0.2810 | 0.4252 | 0.3028 |
| 23 | R6 (650) | 808.2 | 0.4510 | 0.2874 | 0.2811 | 0.4304 | 0.3164 |
| 24 | R6 (700) | 849.1 | 0.4604 | 0.2792 | 0.2810 | 0.4354 | 0.3293 |
| 25 | R6 (750) | 891.0 | 0.4697 | 0.2711 | 0.2810 | 0.4402 | 0.3414 |
| 26 | R6 (800) | 933.6 | 0.4785 | 0.2640 | 0.2810 | 0.4450 | 0.3528 |
| 27 | R6 (850) | 977.0 | 0.4871 | 0.2568 | 0.2810 | 0.4496 | 0.3642 |
| 28 | R6 (900) | 1,020.8 | 0.4956 | 0.2499 | 0.2810 | 0.4544 | 0.3744 |
| 29 | R6 (950) | 1,065.3 | 0.5039 | 0.2434 | 0.2810 | 0.4593 | 0.3845 |
| 30 | R1 (50) | 1,077.7 | 0.5061 | 0.2410 | 0.2775 | 0.4645 | 0.3857 |
| 31 | R6 (1000) | 1,122.3 | 0.5141 | 0.2348 | 0.2775 | 0.4693 | 0.3953 |
| 32 | R1 (100) | 1,139.1 | 0.5168 | 0.2323 | 0.2778 | 0.4751 | 0.3965 |
| 33 | R7 (100) | 1,186.2 | 0.5244 | 0.2269 | 0.2757 | 0.5515 | 0.4046 |
| 34 | R5 (100) | 1,199.5 | 0.5265 | 0.2252 | 0.2772 | 0.5518 | 0.4046 |
| 35 | R1 (150) | 1,218.2 | 0.5292 | 0.2229 | 0.2784 | 0.5576 | 0.4069 |
| 36 | R1 (200) | 1,238.4 | 0.5321 | 0.2205 | 0.2792 | 0.5620 | 0.4088 |
| 37 | R1 (250) | 1,260.3 | 0.5354 | 0.2176 | 0.2800 | 0.5666 | 0.4116 |
| 38 | R4 (50) | 1,270.1 | 0.5368 | 0.2166 | 0.2789 | 0.5671 | 0.4116 |
| 39 | R1 (300) | 1,293.2 | 0.5399 | 0.2141 | 0.2795 | 0.5708 | 0.4144 |
| 40 | R8 (50) | 1,306.7 | 0.5417 | 0.2126 | 0.2784 | 0.5732 | 0.4144 |
| 41 | R5 (150) | 1,322.3 | 0.5438 | 0.2112 | 0.2794 | 0.5736 | 0.4144 |
| 42 | R5 (200) | 1,340.5 | 0.5460 | 0.2097 | 0.2800 | 0.5741 | 0.4144 |
| 43 | R8 (100) | 1,357.6 | 0.5480 | 0.2082 | 0.2804 | 0.5768 | 0.4144 |
| 44 | R11 (50) | 1,376.7 | 0.5502 | 0.2066 | 0.2763 | 0.5929 | 0.4176 |
| 45 | R11 (100) | 1,403.5 | 0.5533 | 0.2043 | 0.2748 | 0.6159 | 0.4223 |
| 46 | R5 (250) | 1,423.4 | 0.5555 | 0.2028 | 0.2752 | 0.6163 | 0.4223 |
| 47 | R8 (150) | 1,442.4 | 0.5574 | 0.2014 | 0.2757 | 0.6184 | 0.4223 |
| 48 | R8 (200) | 1,463.4 | 0.5596 | 0.2001 | 0.2760 | 0.6207 | 0.4223 |
| 49 | R5 (300) | 1,484.5 | 0.5616 | 0.1988 | 0.2763 | 0.6213 | 0.4223 |
| 50 | R8 (250) | 1,506.8 | 0.5637 | 0.1974 | 0.2764 | 0.6236 | 0.4223 |
| 51 | R8 (300) | 1,530.5 | 0.5659 | 0.1961 | 0.2767 | 0.6257 | 0.4223 |
| 52 | R5 (350) | 1,552.5 | 0.5679 | 0.1948 | 0.2769 | 0.6263 | 0.4223 |
| 53 | R5 (400) | 1,575.7 | 0.5700 | 0.1934 | 0.2771 | 0.6268 | 0.4223 |
| 54 | R11 (150) | 1,601.4 | 0.5723 | 0.1918 | 0.2767 | 0.6390 | 0.4260 |
| 55 | R7 (150) | 1,636.7 | 0.5753 | 0.1898 | 0.2753 | 0.6692 | 0.4290 |
| 56 | R4 (100) | 1,649.7 | 0.5762 | 0.1892 | 0.2752 | 0.6696 | 0.4290 |
| 57 | R4 (150) | 1,665.8 | 0.5773 | 0.1885 | 0.2753 | 0.6698 | 0.4290 |
| 58 | R7 (200) | 1,704.3 | 0.5798 | 0.1868 | 0.2745 | 0.6954 | 0.4317 |
| 59 | R4 (200) | 1,723.2 | 0.5810 | 0.1860 | 0.2747 | 0.6958 | 0.4317 |
| 60 | R10 (50) | 1,738.9 | 0.5819 | 0.1853 | 0.2735 | 0.6963 | 0.4317 |
| 61 | R10 (100) | 1,756.8 | 0.5830 | 0.1846 | 0.2736 | 0.6970 | 0.4317 |
| 62 | R10 (150) | 1,775.8 | 0.5841 | 0.1837 | 0.2736 | 0.6975 | 0.4317 |
| 63 | R4 (250) | 1,795.7 | 0.5852 | 0.1830 | 0.2738 | 0.6977 | 0.4317 |
| 64 | R4 (300) | 1,817.0 | 0.5865 | 0.1822 | 0.2739 | 0.6980 | 0.4317 |
| 65 | R4 (350) | 1,839.2 | 0.5878 | 0.1814 | 0.2741 | 0.6984 | 0.4317 |
| 66 | R10 (200) | 1,858.7 | 0.5888 | 0.1807 | 0.2741 | 0.6989 | 0.4317 |
| 67 | R4 (400) | 1,881.4 | 0.5901 | 0.1799 | 0.2742 | 0.6992 | 0.4317 |
| 68 | R10 (250) | 1,901.6 | 0.5911 | 0.1792 | 0.2742 | 0.6998 | 0.4317 |
| 69 | R10 (300) | 1,921.5 | 0.5921 | 0.1785 | 0.2743 | 0.7003 | 0.4317 |
| 70 | R9 (50) | 1,943.6 | 0.5932 | 0.1779 | 0.2730 | 0.7011 | 0.4317 |
| 71 | R9 (100) | 1,972.7 | 0.5942 | 0.1773 | 0.2727 | 0.7019 | 0.4317 |
| 72 | R9 (150) | 2,003.9 | 0.5952 | 0.1767 | 0.2726 | 0.7025 | 0.4317 |
| 73 | R9 (200) | 2,036.5 | 0.5962 | 0.1761 | 0.2725 | 0.7031 | 0.4317 |

**Table 8: plan against actual.** The plan is `job_plan.csv`, written before the first job, with minutes per job. The actual is `jobs.csv`. Costs are computed at the list prices of `configs/v2/cloud.yaml`.

| Part | Jobs | Machine | Planned minutes per job | Planned USD | Actual run time | Actual USD |
|---|---|---|---|---|---|---|
| A: v2's R6 at 1,000 for D1–D4 | 1 | C4 | 8–15 | 0.1043–0.1956 | 272 s | 0.0591 |
| A: the curve (pairs, allocations, RRF pass, overlap) | 1 | C4 | 50–100 | 0.6521–1.3041 | 4,498 s | 0.9777 |
| C: R6's chain continued over D4–V3 | 1 | T4 | 12–22 | 0.1679–0.3078 | – | – |
| C: R12's chain continued over D4–V3 | 1 | T4 | 10–18 | 0.1399–0.2518 | – | – |
| C: one F or V week, every channel at its locked quota | 8 | C4 | 12–20 | 1.2520–2.0866 | – | – |
| C: the check of the eight weeks | 1 | C4 | 3–6 | 0.0391–0.0782 | – | – |
| **total** | **13** | | | **2.3553–4.2241** | | **1.0368 so far** |

- Part A cost 1.0368 USD against 0.7564–1.4997 planned (derived: the sums of its two jobs and of their plans).
- **Where the curve job's 75.0 minutes went** (its log):
  - the pairs of the four weeks and their signatures: 10.4 minutes from the job's start;
  - the allocations of the four budgets: 2.0 minutes;
  - the RRF pass: 61.0 minutes (109 unions per week; 732.7, 662.8, 1,143.1 and 1,120.0 s);
  - the overlap and the tables: 0.5 minutes.
- The plan took 30–45 minutes for the RRF pass, at about 150 unions and 0.15–0.22 s per chunk of 5,000 queries and union. The job measured about 0.41 s (derived: 3,658.6 s over 109 unions and 81 chunks).
- The curve job's process peaked at 16.21 GB, of the line of 25 GB.
- Part C's week jobs compute the chains' vectors themselves, on the CPU (`docs/decisions.md`, "v2-s2-m3: part C's code"). The plan put them in the chain jobs.

#### Part A, second run: a uniform ceiling (2026-12-05)

Part A's second run ran on 2026-12-05 as five CPU jobs on `c4-highcpu-16`: one job per D week (images `image-v2-s2-m3-2`, commit `cf5b536`), then one job for the tables (`image-v2-s2-m3-3`, commit `4da3432`). All five succeeded, and no memory line was passed. Every number below is from `results/v2_s2_m3/`: copies of the tables of `scratch/s2m3-ceiling`, and `jobs.csv`. The jobs' log lines are quoted in `docs/decisions.md`, 2026-12-05, "v2-s2-m3: part A's second run, the results". Values are pooled by query over D1–D4 unless a column names a week. Nothing was selected here; the committed rule and the user decide.

- **Labels**: the label sets of D1–D4 were read once by each week job (its measure step) and once by the tables job (its RRF pass), each read recorded before it (`label_access_D1.csv` … `label_access_D4.csv`, `label_access_tables.csv`). No other label was read.
- **No channel reached 1,500 inside the curve** (`ceiling_reach.csv`, `ceiling_curve.csv`). The curve stopped at step 47, its first step above 1,500 candidates per query (1,508.8). The highest quota of each channel in the curve:
  - R6 1,200 (from step 44);
  - R12 900, at step 47 only; 850 at the last step not above 1,500;
  - R1 100, R7 100, R5 50;
  - R2 and R3 100, whole from step 0 (their cap, the user's decision 2);
  - R4, R8, R9, R10 and R11 0: no step on them was ever the best.
- **The check values** (`channel_checks.csv`): all seven equal the first run's to four decimals: R6@1,000 0.4797, R12@400 0.2950, R1@300 0.1652, R5@100 0.1081, R4@50 0.0676, R2@100 0.0443, R3@100 0.0344. No gate stopped the run.
- **The prefix checks** (`ceiling_generation_D1.csv` … `_D4.csv`): each new file's first rows against the channel's old file of the stage-2 state, at the old file's depth.
  - R1, R2, R3, R4, R7, R8, R9, R10 and R11: no row differs in any week.
  - R6 (old depth 1,000): 53, 39, 52 and 77 queries differ, out of 78,193, 77,306, 120,190 and 115,992.
  - R12 (old depth 400): 17, 27, 33 and 39 queries.
  - R5 (old depth 400): 1, 7, 6 and 3 queries.
  - **Every differing query differs by exactly one article at the old file's last rank**: 2 rows differ (one only in the old file, one only in the new), and the old rows kept are the old rows less one per differing query (for example R6 on D1: 78,193,000 old rows, 78,192,947 kept, 53 queries). If an article had left the list higher up, every row below it would have moved and differed too. So each difference is a near-tie at the old file's cut: the old list was cut at its depth, the new one at 1,500, and the article just above the cut and the one just below it swap places when their scores agree to the last bits. This is the near-tie of the first run's R6 at 1,000 (§4.4, first run), reported and not fixed.
- **R5's refit** (`ceiling_refit.csv`; R5 was fitted again, its factors were not kept): R5's recall of the old file and of the new one are equal at both depths, pooled and in every week: 0.108071 at 100 and 0.192202 at 400 (relative difference 0, below the gate's 2%). The share of the old file's first 400 rows that are among the new file's first 400 is 0.99999996, 0.99999973, 0.99999985 and 0.99999992 in D1–D4 (derived: rows kept over old rows); the mean of the per-query shares is the same to eight decimals. The fit is reproduced on the same machine type and thread count, as in v2-s1-m2 (§3.3).
- **R2 and R3 beyond 100** (`channel_whole_gain.csv`): from K = 100 to their exhaustion (K = 800), R2 gains 0.00013 recall and R3 0.00043, below the flag of 0.001. Starting them whole at 100 loses almost nothing.
- **The reference** (`ceiling_reference.csv`) equals v2-s1-m1's record: 0.2524, 307.1 candidates per query, zero-hit share 0.5055, RRF Recall@300 0.2431.
- **The curve is the first run's up to step 23** (`union_curve.csv` against `ceiling_curve.csv`): the same channel at every step and the same union recall to eight decimals. From step 21 the candidates per query differ by less than 0.0001 (729.703889 against 729.703873), from the near-ties above. At step 24 the curves part: the second run gives R12 its 450th place, which the first run's cap of 400 did not allow. So the budget of 800 (step 22) is the first run's union.

**Table 9: plan against actual** (`results/v2_s2_m3/job_plan.csv`, rows "A2", written before any job; `jobs.csv`; costs at the list prices of `configs/v2/cloud.yaml`, computed, not the bill):

| Job | Machine | Planned minutes | Planned USD | Actual run time | Actual USD | Process peak |
|---|---|---|---|---|---|---|
| D1 at the ceiling (78,193 queries) | C4 | 25–40 | 0.3260–0.5217 | 1,961 s (32.7 min) | 0.4262 | 6.57 GB |
| D2 at the ceiling (77,306 queries) | C4 | 25–40 | 0.3260–0.5217 | 1,992 s (33.2 min) | 0.4330 | 6.59 GB |
| D3 at the ceiling (120,190 queries) | C4 | 35–55 | 0.4564–0.7173 | 3,139 s (52.3 min) | 0.6823 | 6.97 GB |
| D4 at the ceiling (115,992 queries) | C4 | 35–55 | 0.4564–0.7173 | 3,202 s (53.4 min) | 0.6960 | 6.88 GB |
| the tables (Tables 1–3, the RRF pass) | C4 | 45–80 | 0.5869–1.0433 | 9,122 s (152.0 min) | 1.9827 | 18.64 GB |
| **total** | | **165–270** | **2.1518–3.5212** | **19,416 s (323.6 min)** | **4.2202** | |

- **The cap of this run was passed.** The run cost 4.2202 USD against its cap of 4 USD, 0.2202 USD above it (derived: the sum of the five jobs). Before the tables job, the four week jobs had cost 2.2375 USD and the tables job was planned at most at 1.0433, so the planned total was 3.2808. The tables job then ran 152.0 minutes, 1.90 times its planned high: under the stop rule of twice the planned high, but above what the cap had left (1.7625 USD, 135 minutes; derived). Its time limit was set to twice its planned high (160 minutes) and not to what the cap had left; it should have been the lower of the two. The milestone's cap of 12 USD holds: 5.2570 USD for its seven jobs.
- The minutes are run minutes (derived: the run time over 60); the process peak is the highest true peak a step or the job logged, of the line of 25 GB. The week jobs' steps that generate peaked at 0.69–3.28 GB; the peak of a week job is its measure step.
- **Where the week jobs' time went** (the steps' `seconds` in `ceiling_generation_*.csv` and the log's times of the measure step):
  - generating the twelve channels: 1,501, 1,523, 2,444 and 2,489 s in D1–D4 (derived: the sums). The slowest are R9, R5 (the fit and the scoring), R6 and R8, 193–342 s each; R2 and R3 take 9–16 s.
  - the measure step (Table 1's sums, R5's refit check and the union's material): 324, 318, 482 and 512 s;
  - the rest (start, the inputs on the local disk, a process per step): 136, 151, 213 and 201 s (derived: the run time less the two above).
  - The week jobs came within their plans: 0.82–0.97 of the planned high (derived).
- **Where the tables job's 152.0 minutes went** (the log's times):
  - the inputs and the week tables, Table 1 and the gates, the material of the four weeks merged (197,058,632 signatures, 1,506,571 labels): 1.1 minutes;
  - the allocations: the curve, Table 2's allocations without R6 and, at the four decided budgets, leave one out, inclusion, the proposed union and add one in: 59.5 minutes. The first run's allocations took 2.0 minutes. The log does not split this time further;
  - the RRF pass over the four weeks' parts: 87.1 minutes (1,059, 1,104, 1,563 and 1,499 s), for 22 unions (derived: the distinct quotas with an RRF value in the tables), the reference and the overlap of 8 unions. That is about 2.9 s per chunk and union (derived: 5,225 s over 22 unions and 81 chunks), against the 0.41 s of the first run, on which the plan was built. The pass reads each channel to its deepest quota among these unions (R6 1,350, R12 1,200);
  - writing the tables and the end of the job: 4.3 minutes.
- **The memory of the tables job.** Before it ran, the allocation's band index was changed for memory only (commit `4da3432`, `docs/decisions.md`, "v2-s2-m3: part A's second run, the results"): its true peak was 16.82 GB with the material and the allocations, and 18.64 GB in the RRF pass of D4.
- **The scratch state** `scratch/s2m3-ceiling`: 1,223 objects, 24,991,873,183 bytes (`v2-state-size` on 2026-12-05). The plan estimated 15–30 GB of candidates and 2–6 GB of material.

**Table 10: one channel against many at the same budget** (the task's Table 2, `single_vs_union.csv`). A channel alone takes its first B rows; "every channel but R6" is the allocation without R6 to the budget B; "all twelve" is the curve at its last step not above B. A channel alone keeps its own order under RRF, so its RRF Recall@300 is its recall@300.

| Budget | Union | Step | Quotas | Candidates per query | Union recall | Zero-hit share | RRF Recall@300 | New-article recall | No-history recall |
|---|---|---|---|---|---|---|---|---|---|
| 300 | R6 alone (K = budget) | – | R6 300 | 300.0 | 0.2755 | 0.4738 | 0.2755 | 0.1971 | 0.1955 |
| 300 | R12 alone (K = budget) | – | R12 300 | 277.3 | 0.2563 | 0.5099 | 0.2563 | 0.1702 | 0.0000 |
| 300 | every channel but R6 | 5 | R2 100, R3 100, R12 250 | 275.6 | 0.2609 | 0.5075 | 0.2530 | 0.1718 | 0.0000 |
| 300 | all twelve (the curve) | 7 | R2 100, R3 100, R6 200, R12 150 | 289.1 | 0.2796 | 0.4725 | 0.2721 | 0.1984 | 0.1495 |
| 500 | R6 alone (K = budget) | – | R6 500 | 500.0 | 0.3536 | 0.3820 | 0.2755 | 0.2612 | 0.2624 |
| 500 | R12 alone (K = budget) | – | R12 500 | 462.1 | 0.3274 | 0.4256 | 0.2563 | 0.2286 | 0.0000 |
| 500 | every channel but R6 | 11 | R1 50, R2 100, R3 100, R5 50, R7 50, R12 400 | 493.7 | 0.3472 | 0.3959 | 0.2562 | 0.3788 | 0.0648 |
| 500 | all twelve (the curve) | 13 | R2 100, R3 100, R6 400, R12 250 | 495.9 | 0.3630 | 0.3732 | 0.2868 | 0.2690 | 0.2313 |
| 800 | R6 alone (K = budget) | – | R6 800 | 800.0 | 0.4369 | 0.2998 | 0.2755 | 0.3338 | 0.3425 |
| 800 | R12 alone (K = budget) | – | R12 800 | 739.4 | 0.4028 | 0.3509 | 0.2563 | 0.2967 | 0.0000 |
| 800 | every channel but R6 | 18 | R1 150, R2 100, R3 100, R5 50, R7 50, R12 650 | 765.1 | 0.4242 | 0.3159 | 0.2537 | 0.4340 | 0.1284 |
| 800 | all twelve (the curve) | 22 | R2 100, R3 100, R5 50, R6 600, R7 50, R12 400 | 768.3 | 0.4414 | 0.2960 | 0.2810 | 0.4252 | 0.3028 |
| 1,000 | R6 alone (K = budget) | – | R6 1,000 | 1,000.0 | 0.4797 | 0.2629 | 0.2755 | 0.3737 | 0.3852 |
| 1,000 | R12 alone (K = budget) | – | R12 1,000 | 924.3 | 0.4420 | 0.3173 | 0.2563 | 0.3347 | 0.0000 |
| 1,000 | every channel but R6 | 24 | R1 300, R2 100, R3 100, R5 50, R7 50, R12 800 | 980.7 | 0.4711 | 0.2716 | 0.2611 | 0.4743 | 0.1971 |
| 1,000 | all twelve (the curve) | 29 | R2 100, R3 100, R5 50, R6 800, R7 50, R12 550 | 986.5 | 0.4895 | 0.2549 | 0.2814 | 0.4528 | 0.3528 |
| 1,200 | R6 alone (K = budget) | – | R6 1,200 | 1,200.0 | 0.5161 | 0.2340 | 0.2755 | 0.4077 | 0.4213 |
| 1,200 | R12 alone (K = budget) | – | R12 1,200 | 1,109.1 | 0.4751 | 0.2912 | 0.2563 | 0.3667 | 0.0000 |
| 1,200 | every channel but R6 | 29 | R1 350, R2 100, R3 100, R5 50, R7 50, R12 1,000 | 1,175.2 | 0.5069 | 0.2437 | 0.2614 | 0.5006 | 0.2165 |
| 1,200 | all twelve (the curve) | 36 | R1 50, R2 100, R3 100, R5 50, R6 950, R7 50, R12 700 | 1,176.7 | 0.5245 | 0.2270 | 0.2778 | 0.4790 | 0.3857 |
| 1,500 | R6 alone (K = budget) | – | R6 1,500 | 1,500.0 | 0.5619 | 0.2008 | 0.2755 | 0.4512 | 0.4662 |
| 1,500 | R12 alone (K = budget) | – | R12 1,500 | 1,386.4 | 0.5169 | 0.2612 | 0.2563 | 0.4104 | 0.0000 |
| 1,500 | every channel but R6 | 39 | R1 500, R2 100, R3 100, R5 100, R7 100, R8 50, R12 1,200 | 1,488.3 | 0.5551 | 0.2071 | 0.2552 | 0.5942 | 0.2729 |
| 1,500 | all twelve (the curve) | 46 | R1 100, R2 100, R3 100, R5 50, R6 1,200, R7 100, R12 850 | 1,488.4 | 0.5727 | 0.1925 | 0.2757 | 0.5790 | 0.4392 |

**Table 11: union recall by week** (the same unions):

| Budget | Union | D1 | D2 | D3 | D4 |
|---|---|---|---|---|---|
| 300 | R6 alone (K = budget) | 0.2651 | 0.2961 | 0.2676 | 0.2767 |
| 300 | R12 alone (K = budget) | 0.2512 | 0.2711 | 0.2468 | 0.2596 |
| 300 | every channel but R6 | 0.2584 | 0.2786 | 0.2485 | 0.2636 |
| 300 | all twelve (the curve) | 0.2767 | 0.2991 | 0.2666 | 0.2820 |
| 500 | R6 alone (K = budget) | 0.3380 | 0.3753 | 0.3470 | 0.3565 |
| 500 | R12 alone (K = budget) | 0.3168 | 0.3443 | 0.3175 | 0.3335 |
| 500 | every channel but R6 | 0.3450 | 0.3690 | 0.3302 | 0.3517 |
| 500 | all twelve (the curve) | 0.3531 | 0.3848 | 0.3507 | 0.3679 |
| 800 | R6 alone (K = budget) | 0.4169 | 0.4596 | 0.4306 | 0.4420 |
| 800 | R12 alone (K = budget) | 0.3863 | 0.4205 | 0.3940 | 0.4111 |
| 800 | every channel but R6 | 0.4212 | 0.4453 | 0.4071 | 0.4298 |
| 800 | all twelve (the curve) | 0.4296 | 0.4618 | 0.4283 | 0.4494 |
| 1,000 | R6 alone (K = budget) | 0.4578 | 0.5019 | 0.4743 | 0.4854 |
| 1,000 | R12 alone (K = budget) | 0.4228 | 0.4601 | 0.4336 | 0.4517 |
| 1,000 | every channel but R6 | 0.4709 | 0.4902 | 0.4541 | 0.4761 |
| 1,000 | all twelve (the curve) | 0.4746 | 0.5096 | 0.4771 | 0.4989 |
| 1,200 | R6 alone (K = budget) | 0.4922 | 0.5391 | 0.5108 | 0.5224 |
| 1,200 | R12 alone (K = budget) | 0.4543 | 0.4927 | 0.4668 | 0.4859 |
| 1,200 | every channel but R6 | 0.5050 | 0.5250 | 0.4902 | 0.5136 |
| 1,200 | all twelve (the curve) | 0.5105 | 0.5432 | 0.5124 | 0.5339 |
| 1,500 | R6 alone (K = budget) | 0.5364 | 0.5846 | 0.5571 | 0.5689 |
| 1,500 | R12 alone (K = budget) | 0.4946 | 0.5335 | 0.5094 | 0.5286 |
| 1,500 | every channel but R6 | 0.5547 | 0.5709 | 0.5373 | 0.5633 |
| 1,500 | all twelve (the curve) | 0.5594 | 0.5906 | 0.5594 | 0.5835 |

- **One channel against many.** At every budget, all twelve channels allocated by the curve give a higher union recall than R6 alone at K = B, with slightly fewer candidates: +1.50%, +2.66%, +1.02%, +2.03%, +1.62% and +1.92% at 300, 500, 800, 1,000, 1,200 and 1,500 (derived from Table 10), higher in all four weeks at 500, 1,000, 1,200 and 1,500 and in three at 300 and 800 (lower in D3).
- **R6 is the channel the union needs most.** Every channel but R6 is 1.21–5.28% below R6 alone (higher in at most one week), and 3.17–7.16% below all twelve (lower in every week). Without R6 the no-history recall falls from 0.3528 to 0.1971 at 1,000; the new-article recall rises from 0.4528 to 0.4743, as R1 gets 300 places and R12 800.
- **R12 alone is 6.97–8.00% below R6 alone** at every budget and in every week, and gives nothing to a customer without history (no-history recall 0).
- **The order of the first 300**: the RRF Recall@300 of all twelve is 0.2721–0.2868, against R6 alone's 0.2755; every channel but R6 gives 0.2530–0.2614. The union's gain is in the candidates it holds, not in the order of its first 300.

**Table 12: each channel alone, recall@K** (the task's Table 1, `channel_recall_at_k.csv`, pooled; the weekly values are in the same file). \*: the channel has no query with more rows than the previous K in at least one week, so that week's value no longer changes; –: in every week, and the cell is empty.

| Channel | 12 | 20 | 30 | 50 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1,000 | 1,100 | 1,200 | 1,300 | 1,400 | 1,500 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 0.0128 | 0.0199 | 0.0285 | 0.0430 | 0.0739 | 0.1232 | 0.1652 | 0.2003 | 0.2313 | 0.2596 | 0.2855 | 0.3092 | 0.3316 | 0.3514 | 0.3708 | 0.3892 | 0.4064 | 0.4222 | 0.4379 |
| R2 | 0.0383 | 0.0412 | 0.0427 | 0.0438 | 0.0443 | 0.0445 | 0.0445 | 0.0445 | 0.0445 | 0.0445 | 0.0445 | 0.0445* | – | – | – | – | – | – | – |
| R3 | 0.0216 | 0.0262 | 0.0294 | 0.0324 | 0.0344 | 0.0348 | 0.0348 | 0.0348 | 0.0348 | 0.0348 | 0.0348 | 0.0348* | – | – | – | – | – | – | – |
| R4 | 0.0332 | 0.0434 | 0.0529 | 0.0676 | 0.0933 | 0.1276 | 0.1515 | 0.1699 | 0.1847 | 0.1968 | 0.2070 | 0.2157 | 0.2232 | 0.2294 | 0.2349 | 0.2396 | 0.2438 | 0.2475 | 0.2506 |
| R5 | 0.0414 | 0.0534 | 0.0643 | 0.0804 | 0.1081 | 0.1443 | 0.1706 | 0.1922 | 0.2108 | 0.2269 | 0.2416 | 0.2549 | 0.2673 | 0.2789 | 0.2895 | 0.2996 | 0.3091 | 0.3180 | 0.3264 |
| R6 | 0.0407 | 0.0569 | 0.0733 | 0.1010 | 0.1520 | 0.2231 | 0.2755 | 0.3178 | 0.3536 | 0.3848 | 0.4122 | 0.4369 | 0.4593 | 0.4797 | 0.4987 | 0.5161 | 0.5323 | 0.5475 | 0.5619 |
| R7 | 0.0108 | 0.0144 | 0.0179 | 0.0231 | 0.0318 | 0.0412 | 0.0466 | 0.0501 | 0.0522 | 0.0535 | 0.0541 | 0.0545 | 0.0546* | 0.0546* | – | – | – | – | – |
| R8 | 0.0171 | 0.0252 | 0.0338 | 0.0486 | 0.0782 | 0.1204 | 0.1520 | 0.1768 | 0.1972 | 0.2145 | 0.2293 | 0.2422 | 0.2535 | 0.2637 | 0.2725 | 0.2806 | 0.2878 | 0.2944 | 0.3005 |
| R9 | 0.0317 | 0.0368 | 0.0413 | 0.0479 | 0.0594 | 0.0759 | 0.0887 | 0.0996 | 0.1095 | 0.1186 | 0.1274 | 0.1356 | 0.1435 | 0.1512 | 0.1584 | 0.1657 | 0.1727 | 0.1794 | 0.1861 |
| R10 | 0.0179 | 0.0243 | 0.0307 | 0.0411 | 0.0607 | 0.0899 | 0.1123 | 0.1308 | 0.1466 | 0.1601 | 0.1720 | 0.1826 | 0.1920 | 0.2004 | 0.2080 | 0.2145 | 0.2205 | 0.2259 | 0.2308 |
| R11 | 0.0051 | 0.0087 | 0.0109 | 0.0164 | 0.0300 | 0.0585 | 0.0854 | 0.1102 | 0.1354 | 0.1580 | 0.1803 | 0.2023 | 0.2235 | 0.2410 | 0.2592 | 0.2759 | 0.2925 | 0.3086 | 0.3246 |
| R12 | 0.0406 | 0.0558 | 0.0715 | 0.0970 | 0.1435 | 0.2081 | 0.2563 | 0.2950 | 0.3274 | 0.3554 | 0.3806 | 0.4028 | 0.4233 | 0.4420 | 0.4591 | 0.4751 | 0.4898 | 0.5039 | 0.5169 |

**Table 13: rows per query at K** (the same file):

| Channel | 12 | 20 | 30 | 50 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1,000 | 1,100 | 1,200 | 1,300 | 1,400 | 1,500 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 12.0 | 20.0 | 30.0 | 50.0 | 100.0 | 200.0 | 300.0 | 400.0 | 500.0 | 600.0 | 700.0 | 800.0 | 900.0 | 1,000.0 | 1,100.0 | 1,200.0 | 1,300.0 | 1,400.0 | 1,500.0 |
| R2 | 8.9 | 12.9 | 16.4 | 20.4 | 23.7 | 24.8 | 24.9 | 24.9 | 24.9 | 24.9 | 24.9 | 24.9* | – | – | – | – | – | – | – |
| R3 | 8.5 | 13.0 | 17.6 | 24.1 | 31.6 | 34.7 | 35.1 | 35.2 | 35.2 | 35.2 | 35.2 | 35.2* | – | – | – | – | – | – | – |
| R4 | 10.8 | 18.0 | 26.9 | 44.9 | 89.8 | 176.5 | 259.1 | 337.5 | 411.6 | 481.5 | 547.1 | 608.7 | 666.2 | 719.9 | 769.9 | 816.4 | 859.6 | 899.6 | 936.7 |
| R5 | 9.8 | 16.4 | 24.6 | 40.9 | 81.9 | 163.7 | 245.6 | 327.5 | 409.4 | 491.2 | 573.1 | 655.0 | 736.9 | 818.7 | 900.6 | 982.5 | 1,064.3 | 1,146.2 | 1,228.1 |
| R6 | 12.0 | 20.0 | 30.0 | 50.0 | 100.0 | 200.0 | 300.0 | 400.0 | 500.0 | 600.0 | 700.0 | 800.0 | 900.0 | 1,000.0 | 1,100.0 | 1,200.0 | 1,300.0 | 1,400.0 | 1,500.0 |
| R7 | 12.0 | 20.0 | 30.0 | 50.0 | 100.0 | 200.0 | 300.0 | 400.0 | 500.0 | 600.0 | 700.0 | 792.9 | 847.6* | 863.6* | – | – | – | – | – |
| R8 | 10.8 | 18.0 | 26.9 | 44.8 | 89.4 | 177.6 | 264.5 | 350.2 | 434.3 | 516.7 | 597.6 | 676.9 | 754.8 | 830.9 | 905.1 | 977.4 | 1,048.1 | 1,117.1 | 1,184.4 |
| R9 | 11.1 | 18.5 | 27.7 | 46.2 | 92.4 | 184.9 | 277.3 | 369.7 | 462.1 | 554.6 | 647.0 | 739.4 | 831.9 | 924.3 | 1,016.7 | 1,109.1 | 1,201.6 | 1,294.0 | 1,386.4 |
| R10 | 9.8 | 16.3 | 24.5 | 40.8 | 81.2 | 161.1 | 238.4 | 312.7 | 384.5 | 452.6 | 518.3 | 580.5 | 640.2 | 696.7 | 750.7 | 801.8 | 850.3 | 896.3 | 939.9 |
| R11 | 12.0 | 20.0 | 30.0 | 50.0 | 100.0 | 200.0 | 300.0 | 400.0 | 500.0 | 600.0 | 700.0 | 800.0 | 900.0 | 1,000.0 | 1,100.0 | 1,200.0 | 1,300.0 | 1,400.0 | 1,500.0 |
| R12 | 11.1 | 18.5 | 27.7 | 46.2 | 92.4 | 184.9 | 277.3 | 369.7 | 462.1 | 554.6 | 647.0 | 739.4 | 831.9 | 924.3 | 1,016.7 | 1,109.1 | 1,201.6 | 1,294.0 | 1,386.4 |

**Table 14: each channel once** (`channel_coverage.csv`, pooled; the values at 1,500, or at the last K before a channel's exhaustion):

| Channel | Coverage | MAP@12 | Most rows of a query | Rows per query at 1,500 | Fill rate at 1,500 | Hit share at 1,500 | New-article recall at 1,500 | No-history recall at 1,500 |
|---|---|---|---|---|---|---|---|---|
| R1 | 1.0000 | 0.0041 | 1,500 | 1,500.0 | 1.0000 | 0.7087 | 0.4825 | 0.4667 |
| R2 | 0.8983 | 0.0202 | 715 | 24.9 (K 800) | 0.0000 | 0.0991 | 0.0200 | 0.0000 |
| R3 | 0.8009 | 0.0090 | 746 | 35.2 (K 800) | 0.0000 | 0.0900 | 0.0285 | 0.0000 |
| R4 | 0.8983 | 0.0133 | 1,500 | 936.7 | 0.3568 | 0.4683 | 0.1150 | 0.0000 |
| R5 | 0.8187 | 0.0170 | 1,500 | 1,228.1 | 0.8187 | 0.5444 | 0.2177 | 0.0000 |
| R6 | 1.0000 | 0.0150 | 1,500 | 1,500.0 | 1.0000 | 0.7992 | 0.4512 | 0.4662 |
| R7 | 1.0000 | 0.0042 | 954 | 863.6 (K 1,000) | 0.0000 | 0.1605 | 0.5410 | 0.0526 |
| R8 | 0.8982 | 0.0056 | 1,500 | 1,184.4 | 0.6644 | 0.5065 | 0.3153 | 0.0000 |
| R9 | 0.9243 | 0.0173 | 1,500 | 1,386.4 | 0.9243 | 0.3664 | 0.1694 | 0.0000 |
| R10 | 0.8183 | 0.0069 | 1,500 | 939.9 | 0.4240 | 0.4414 | 0.1574 | 0.0000 |
| R11 | 1.0000 | 0.0014 | 1,500 | 1,500.0 | 1.0000 | 0.6080 | 0.5784 | 0.3535 |
| R12 | 0.9243 | 0.0157 | 1,500 | 1,386.4 | 0.9243 | 0.7388 | 0.4104 | 0.0000 |

- Coverage is the share of queries with at least one row; MAP@12 is of the channel's own order. The fill rate is the share of queries with K rows; the hit share the share of queries with at least one hit.
- **The pools** (`channel_pools.csv`): R1, R6, R9 and R12 score v1's active pool A(a): 20,764, 21,321, 21,690 and 22,534 in D1–D4. R7's pool, the articles first sold in the 14 days before the anchor: 886, 840, 777 and 954. R11's, the articles sold in the 28 days before the anchor: 29,539, 30,403, 30,798 and 31,544.
- **Below 1,500 rows**: the limits inside the configurations keep R4 (936.7 rows per query at 1,500), R10 (939.9), R8 (1,184.4), R5 (1,228.1), R9 and R12 (1,386.4) below the ceiling. R2, R3 and R7 run out at 715, 746 and 954 rows at most.

**Table 15: the budgets** (`ceiling_budgets.csv`, `ceiling_proposed.csv`, `ceiling_reference.csv`; the proposed union is the allocation without the channels that failed inclusion, Table 16):

| Budget | Union | Step | Quotas | Candidates per query | Union recall | Zero-hit share | RRF Recall@300 | New-article recall | No-history recall |
|---|---|---|---|---|---|---|---|---|---|
| – | v1's six at v1's quotas | – | R1 100, R2 30, R3 50, R4 100, R5 100, R6 100 | 307.1 | 0.2524 | 0.5055 | 0.2431 | 0.1812 | 0.1300 |
| 300 | twelve channels (the curve) | 7 | R2 100, R3 100, R6 200, R12 150 | 289.1 | 0.2796 | 0.4725 | 0.2721 | 0.1984 | 0.1495 |
| 500 | twelve channels (the curve) | 13 | R2 100, R3 100, R6 400, R12 250 | 495.9 | 0.3630 | 0.3732 | 0.2868 | 0.2690 | 0.2313 |
| 800 | twelve channels (the curve) | 22 | R2 100, R3 100, R5 50, R6 600, R7 50, R12 400 | 768.3 | 0.4414 | 0.2960 | 0.2810 | 0.4252 | 0.3028 |
| 800 | proposed (without R8, R9, R10, R11, R12) | 16 | R2 100, R3 100, R5 50, R6 700, R7 50 | 784.5 | 0.4428 | 0.2957 | 0.2746 | 0.4225 | 0.3293 |
| 1,000 | twelve channels (the curve) | 29 | R2 100, R3 100, R5 50, R6 800, R7 50, R12 550 | 986.5 | 0.4895 | 0.2549 | 0.2814 | 0.4528 | 0.3528 |
| 1,000 | proposed (without R8, R9, R10, R11, R12) | 21 | R1 50, R2 100, R3 100, R5 50, R6 900, R7 50 | 990.2 | 0.4873 | 0.2566 | 0.2696 | 0.4508 | 0.3757 |
| 1,200 | twelve channels (the curve) | 36 | R1 50, R2 100, R3 100, R5 50, R6 950, R7 50, R12 700 | 1,176.7 | 0.5245 | 0.2270 | 0.2778 | 0.4790 | 0.3857 |
| 1,200 | proposed (without R8, R9, R10, R11, R12) | 26 | R1 100, R2 100, R3 100, R5 50, R6 1,100, R7 50 | 1,197.7 | 0.5249 | 0.2266 | 0.2628 | 0.4765 | 0.4138 |
| 1,500 | twelve channels (the curve) | 46 | R1 100, R2 100, R3 100, R5 50, R6 1,200, R7 100, R12 850 | 1,488.4 | 0.5727 | 0.1925 | 0.2757 | 0.5790 | 0.4392 |
| 1,500 | proposed (without R8, R9, R10, R11, R12) | 33 | R1 100, R2 100, R3 100, R5 100, R6 1,350, R7 100 | 1,493.5 | 0.5702 | 0.1944 | 0.2525 | 0.5718 | 0.4614 |

**Table 16: inclusion of R7–R12, by the committed rule** (`ceiling_leave_one_out.csv`; a channel stays if the union with it is at least 1% higher than without it, pooled, and higher in at least 3 of 4 weeks; R7 and R11 also if they are that much better on their slice, the user's decision 3):

| Budget | Channel | Its quota in the curve | Without it: candidates per query | Without it: union recall | Relative (the curve over it) | Weeks higher | On its slice: relative | Weeks higher | Stays |
|---|---|---|---|---|---|---|---|---|---|
| 800 | R7 | 50 | 793.2 | 0.4459 | -1.01% | 0 | +24.65% | 4 | yes |
| 800 | R8 | 0 | 768.3 | 0.4414 | +0.00% | 0 | – | – | no |
| 800 | R9 | 0 | 768.3 | 0.4414 | +0.00% | 0 | – | – | no |
| 800 | R10 | 0 | 768.3 | 0.4414 | +0.00% | 0 | – | – | no |
| 800 | R11 | 0 | 768.3 | 0.4414 | +0.00% | 0 | +0.00% | 0 | no |
| 800 | R12 | 400 | 784.5 | 0.4428 | -0.31% | 1 | – | – | no |
| 1,000 | R7 | 50 | 969.3 | 0.4841 | +1.11% | 4 | +17.85% | 4 | yes |
| 1,000 | R8 | 0 | 986.5 | 0.4895 | +0.00% | 0 | – | – | no |
| 1,000 | R9 | 0 | 986.5 | 0.4895 | +0.00% | 0 | – | – | no |
| 1,000 | R10 | 0 | 986.5 | 0.4895 | +0.00% | 0 | – | – | no |
| 1,000 | R11 | 0 | 986.5 | 0.4895 | +0.00% | 0 | +0.00% | 0 | no |
| 1,000 | R12 | 550 | 990.2 | 0.4873 | +0.44% | 3 | – | – | no |
| 1,200 | R7 | 50 | 1,188.7 | 0.5246 | -0.01% | 2 | +13.17% | 4 | yes |
| 1,200 | R8 | 0 | 1,176.7 | 0.5245 | +0.00% | 0 | – | – | no |
| 1,200 | R9 | 0 | 1,176.7 | 0.5245 | +0.00% | 0 | – | – | no |
| 1,200 | R10 | 0 | 1,176.7 | 0.5245 | +0.00% | 0 | – | – | no |
| 1,200 | R11 | 0 | 1,176.7 | 0.5245 | +0.00% | 0 | +0.00% | 0 | no |
| 1,200 | R12 | 700 | 1,197.7 | 0.5249 | -0.07% | 1 | – | – | no |
| 1,500 | R7 | 100 | 1,493.2 | 0.5717 | +0.18% | 3 | +4.29% | 3 | yes |
| 1,500 | R8 | 0 | 1,488.4 | 0.5727 | +0.00% | 0 | – | – | no |
| 1,500 | R9 | 0 | 1,488.4 | 0.5727 | +0.00% | 0 | – | – | no |
| 1,500 | R10 | 0 | 1,488.4 | 0.5727 | +0.00% | 0 | – | – | no |
| 1,500 | R11 | 0 | 1,488.4 | 0.5727 | +0.00% | 0 | +0.00% | 0 | no |
| 1,500 | R12 | 850 | 1,493.5 | 0.5702 | +0.43% | 4 | – | – | no |

- **R7 stays at every budget**, on its slice (+4.29% to +24.65%), and on the whole union at 1,000.
- **R8, R9, R10, R11 and R12 fail at every budget.** R8–R11 have no place in the curve at any decided budget. R12 changes the union recall by −0.31%, +0.44%, −0.07% and +0.43% at the four budgets (higher in 1, 3, 1 and 4 weeks), below the 1% of the rule. With R12, the RRF Recall@300 is higher at every budget (Table 15: 0.2810 against 0.2746 at 800, 0.2757 against 0.2525 at 1,500); it is reported and is not part of the rule.
- So the proposed union at every budget is the allocation of R1–R7, as in the first run.

**Table 17: leave one out of R1–R6** (reported; the rule never drops them):

| Budget | Channel | Its quota in the curve | Without it: candidates per query | Without it: union recall | Relative (the curve over it) | Weeks higher |
|---|---|---|---|---|---|---|
| 800 | R1 | 0 | 768.3 | 0.4414 | +0.00% | 0 |
| 800 | R2 | 100 | 791.9 | 0.4459 | -1.01% | 0 |
| 800 | R3 | 100 | 763.9 | 0.4394 | +0.45% | 4 |
| 800 | R4 | 0 | 768.3 | 0.4414 | +0.00% | 0 |
| 800 | R5 | 50 | 799.1 | 0.4486 | -1.61% | 0 |
| 800 | R6 | 600 | 765.1 | 0.4242 | +4.06% | 4 |
| 1,000 | R1 | 0 | 986.5 | 0.4895 | +0.00% | 0 |
| 1,000 | R2 | 100 | 985.3 | 0.4880 | +0.30% | 4 |
| 1,000 | R3 | 100 | 981.9 | 0.4877 | +0.37% | 4 |
| 1,000 | R4 | 0 | 986.5 | 0.4895 | +0.00% | 0 |
| 1,000 | R5 | 50 | 978.9 | 0.4877 | +0.36% | 4 |
| 1,000 | R6 | 800 | 980.7 | 0.4711 | +3.91% | 4 |
| 1,200 | R1 | 50 | 1,165.2 | 0.5225 | +0.38% | 4 |
| 1,200 | R2 | 100 | 1,173.9 | 0.5229 | +0.31% | 4 |
| 1,200 | R3 | 100 | 1,172.0 | 0.5228 | +0.33% | 4 |
| 1,200 | R4 | 0 | 1,176.7 | 0.5245 | +0.00% | 0 |
| 1,200 | R5 | 50 | 1,170.3 | 0.5231 | +0.26% | 4 |
| 1,200 | R6 | 950 | 1,175.2 | 0.5069 | +3.46% | 4 |
| 1,500 | R1 | 100 | 1,486.8 | 0.5723 | +0.06% | 1 |
| 1,500 | R2 | 100 | 1,493.1 | 0.5724 | +0.06% | 4 |
| 1,500 | R3 | 100 | 1,483.8 | 0.5713 | +0.25% | 4 |
| 1,500 | R4 | 0 | 1,488.4 | 0.5727 | +0.00% | 0 |
| 1,500 | R5 | 50 | 1,493.5 | 0.5732 | -0.10% | 0 |
| 1,500 | R6 | 1,200 | 1,488.3 | 0.5551 | +3.17% | 4 |

- R1 and R4 have no place in the curve at 800 or 1,000, and R4 none at any budget: a channel without places is not in a locked union. Without R5, the union at 800 and at 1,500 is higher than with it (−1.61% and −0.10%); without R2 at 800 too (−1.01%). The note below says why this is no harm done by R5 or R2.

**How Tables 16 and 17 are to be read** (a note of 2026-12-27, v2-s7-m3). Both compare two unions at the same *budget*, each at its last step not above it, so the two lists are not equally long. At 800 the curve's union holds 768.3 candidates per query, and the one without R5 holds 799.1, 30.8 more. **Read at an equal length, no channel lowers the union**, and no verdict of Table 16 changes:

| Budget | R1 | R2 | R3 | R5 | R6 | R7 | R7 on its slice | R12 |
|---|---|---|---|---|---|---|---|---|
| 800 | +0.00% | +0.26% | +0.20% | +0.04% | +3.87% | +0.33% | +25.59% | +0.57% |
| 1,000 | +0.00% | +0.25% | +0.19% | +0.05% | +3.66% | +0.40% | +17.36% | +0.59% |
| 1,200 | +0.00% | +0.22% | +0.17% | +0.05% | +3.41% | +0.37% | +13.47% | +0.61% |
| 1,500 | +0.02% | +0.17% | +0.14% | +0.03% | +3.17% | +0.30% | +4.37% | +0.55% |

- Derived: the curve's recall at the number of candidates of the union without the channel, on a straight line between the two steps around it (`ceiling_curve.csv`), over the recall of that union (`ceiling_leave_one_out.csv`), minus 1. `docs/v2/final_report_v2.numbers.csv` computes the rows of 800 and 1,500 (`worth_*`).
- R12 stays below the 1% of the rule at every budget. R7 passes on its slice at every budget (higher in 4, 4, 4 and 3 weeks); on the whole union it no longer passes at 1,000. R4 and R8–R11 have no place in the curve at these budgets, so nothing changes for them.
- The lock is unchanged. The first run (Tables 3 and 4) compares in the same way and was not read again: the lock does not rest on it.

**Table 18: add one in** (`ceiling_add_one_in.csv`; from R1–R6, the channel that adds most is added, then the next, each union allocated to the budget):

| Budget | Order | Added | Quotas | Candidates per query | Union recall | RRF Recall@300 |
|---|---|---|---|---|---|---|
| 800 | 0 | start: R1–R6 | R2 100, R3 100, R5 50, R6 750 | 797.8 | 0.4444 | 0.2815 |
| 800 | 1 | R12 | R2 100, R3 100, R5 50, R6 650, R12 450 | 793.2 | 0.4459 | 0.2872 |
| 800 | 2 | R8 | R2 100, R3 100, R5 50, R6 650, R12 450 | 793.2 | 0.4459 | 0.2872 |
| 800 | 3 | R9 | R2 100, R3 100, R5 50, R6 650, R12 450 | 793.2 | 0.4459 | 0.2872 |
| 800 | 4 | R10 | R2 100, R3 100, R5 50, R6 650, R12 450 | 793.2 | 0.4459 | 0.2872 |
| 800 | 5 | R11 | R2 100, R3 100, R5 50, R6 650, R12 450 | 793.2 | 0.4459 | 0.2872 |
| 800 | 6 | R7 | R2 100, R3 100, R5 50, R6 600, R7 50, R12 400 | 768.3 | 0.4414 | 0.2810 |
| 1,000 | 0 | start: R1–R6 | R1 50, R2 100, R3 100, R5 50, R6 900 | 960.1 | 0.4795 | 0.2774 |
| 1,000 | 1 | R7 | R1 50, R2 100, R3 100, R5 50, R6 900, R7 50 | 990.2 | 0.4873 | 0.2696 |
| 1,000 | 2 | R12 | R2 100, R3 100, R5 50, R6 800, R7 50, R12 550 | 986.5 | 0.4895 | 0.2814 |
| 1,000 | 3 | R8 | R2 100, R3 100, R5 50, R6 800, R7 50, R12 550 | 986.5 | 0.4895 | 0.2814 |
| 1,000 | 4 | R9 | R2 100, R3 100, R5 50, R6 800, R7 50, R12 550 | 986.5 | 0.4895 | 0.2814 |
| 1,000 | 5 | R10 | R2 100, R3 100, R5 50, R6 800, R7 50, R12 550 | 986.5 | 0.4895 | 0.2814 |
| 1,000 | 6 | R11 | R2 100, R3 100, R5 50, R6 800, R7 50, R12 550 | 986.5 | 0.4895 | 0.2814 |
| 1,200 | 0 | start: R1–R6 | R1 100, R2 100, R3 100, R5 50, R6 1,100 | 1,172.6 | 0.5186 | 0.2707 |
| 1,200 | 1 | R7 | R1 100, R2 100, R3 100, R5 50, R6 1,100, R7 50 | 1,197.7 | 0.5249 | 0.2628 |
| 1,200 | 2 | R8 | R1 100, R2 100, R3 100, R5 50, R6 1,100, R7 50 | 1,197.7 | 0.5249 | 0.2628 |
| 1,200 | 3 | R9 | R1 100, R2 100, R3 100, R5 50, R6 1,100, R7 50 | 1,197.7 | 0.5249 | 0.2628 |
| 1,200 | 4 | R10 | R1 100, R2 100, R3 100, R5 50, R6 1,100, R7 50 | 1,197.7 | 0.5249 | 0.2628 |
| 1,200 | 5 | R11 | R1 100, R2 100, R3 100, R5 50, R6 1,100, R7 50 | 1,197.7 | 0.5249 | 0.2628 |
| 1,200 | 6 | R12 | R1 50, R2 100, R3 100, R5 50, R6 950, R7 50, R12 700 | 1,176.7 | 0.5245 | 0.2778 |
| 1,500 | 0 | start: R1–R6 | R1 250, R2 100, R3 100, R5 100, R6 1,350 | 1,483.4 | 0.5665 | 0.2661 |
| 1,500 | 1 | R12 | R1 150, R2 100, R3 100, R5 50, R6 1,250, R12 900 | 1,497.8 | 0.5716 | 0.2823 |
| 1,500 | 2 | R7 | R1 100, R2 100, R3 100, R5 50, R6 1,200, R7 100, R12 850 | 1,488.4 | 0.5727 | 0.2757 |
| 1,500 | 3 | R8 | R1 100, R2 100, R3 100, R5 50, R6 1,200, R7 100, R12 850 | 1,488.4 | 0.5727 | 0.2757 |
| 1,500 | 4 | R9 | R1 100, R2 100, R3 100, R5 50, R6 1,200, R7 100, R12 850 | 1,488.4 | 0.5727 | 0.2757 |
| 1,500 | 5 | R10 | R1 100, R2 100, R3 100, R5 50, R6 1,200, R7 100, R12 850 | 1,488.4 | 0.5727 | 0.2757 |
| 1,500 | 6 | R11 | R1 100, R2 100, R3 100, R5 50, R6 1,200, R7 100, R12 850 | 1,488.4 | 0.5727 | 0.2757 |

**Table 19: the channels of each union** (`ceiling_channels.csv`; "rows no other channel returns" and "recall only it returns" are within the union; the last column is the share of the channel's rows that R6 also returns in that union):

| Budget | Union | Channel | Quota | Rows per query | Rows no other channel returns | Recall alone | Recall only it returns | Share of its rows R6 also returns |
|---|---|---|---|---|---|---|---|---|
| 800 | curve | R2 | 100 | 23.7 | 16.3 | 0.0443 | 0.0052 | 0.243 |
| 800 | curve | R3 | 100 | 31.6 | 19.2 | 0.0344 | 0.0062 | 0.303 |
| 800 | curve | R5 | 50 | 40.9 | 9.4 | 0.0804 | 0.0025 | 0.655 |
| 800 | curve | R6 | 600 | 600.0 | 300.1 | 0.3848 | 0.1049 | 1.000 |
| 800 | curve | R7 | 50 | 50.0 | 36.3 | 0.0231 | 0.0103 | 0.239 |
| 800 | curve | R12 | 400 | 369.7 | 79.5 | 0.2950 | 0.0230 | 0.772 |
| 1,000 | curve | R2 | 100 | 23.7 | 15.8 | 0.0443 | 0.0045 | 0.273 |
| 1,000 | curve | R3 | 100 | 31.6 | 17.9 | 0.0344 | 0.0052 | 0.352 |
| 1,000 | curve | R5 | 50 | 40.9 | 7.6 | 0.0804 | 0.0018 | 0.715 |
| 1,000 | curve | R6 | 800 | 800.0 | 386.1 | 0.4369 | 0.1122 | 1.000 |
| 1,000 | curve | R7 | 50 | 50.0 | 31.6 | 0.0231 | 0.0084 | 0.326 |
| 1,000 | curve | R12 | 550 | 508.4 | 106.1 | 0.3419 | 0.0248 | 0.781 |
| 1,200 | curve | R1 | 50 | 50.0 | 11.5 | 0.0430 | 0.0020 | 0.710 |
| 1,200 | curve | R2 | 100 | 23.7 | 15.4 | 0.0443 | 0.0040 | 0.292 |
| 1,200 | curve | R3 | 100 | 31.6 | 16.9 | 0.0344 | 0.0046 | 0.384 |
| 1,200 | curve | R5 | 50 | 40.9 | 6.4 | 0.0804 | 0.0014 | 0.749 |
| 1,200 | curve | R6 | 950 | 950.0 | 422.6 | 0.4697 | 0.1047 | 1.000 |
| 1,200 | curve | R7 | 50 | 50.0 | 26.9 | 0.0231 | 0.0067 | 0.391 |
| 1,200 | curve | R12 | 700 | 647.0 | 138.9 | 0.3806 | 0.0280 | 0.774 |
| 1,500 | curve | R1 | 100 | 100.0 | 22.3 | 0.0739 | 0.0033 | 0.713 |
| 1,500 | curve | R2 | 100 | 23.7 | 15.0 | 0.0443 | 0.0034 | 0.320 |
| 1,500 | curve | R3 | 100 | 31.6 | 15.7 | 0.0344 | 0.0038 | 0.430 |
| 1,500 | curve | R5 | 50 | 40.9 | 5.3 | 0.0804 | 0.0010 | 0.794 |
| 1,500 | curve | R6 | 1,200 | 1,200.0 | 532.8 | 0.5161 | 0.1107 | 1.000 |
| 1,500 | curve | R7 | 100 | 100.0 | 66.4 | 0.0318 | 0.0118 | 0.263 |
| 1,500 | curve | R12 | 850 | 785.6 | 148.6 | 0.4132 | 0.0251 | 0.797 |
| 800 | proposed | R2 | 100 | 23.7 | 16.4 | 0.0443 | 0.0056 | 0.259 |
| 800 | proposed | R3 | 100 | 31.6 | 19.3 | 0.0344 | 0.0065 | 0.329 |
| 800 | proposed | R5 | 50 | 40.9 | 10.1 | 0.0804 | 0.0029 | 0.687 |
| 800 | proposed | R6 | 700 | 700.0 | 650.1 | 0.4122 | 0.3138 | 1.000 |
| 800 | proposed | R7 | 50 | 50.0 | 35.7 | 0.0231 | 0.0102 | 0.283 |
| 1,000 | proposed | R1 | 50 | 50.0 | 13.6 | 0.0430 | 0.0027 | 0.699 |
| 1,000 | proposed | R2 | 100 | 23.7 | 16.0 | 0.0443 | 0.0050 | 0.286 |
| 1,000 | proposed | R3 | 100 | 31.6 | 18.2 | 0.0344 | 0.0056 | 0.374 |
| 1,000 | proposed | R5 | 50 | 40.9 | 8.4 | 0.0804 | 0.0022 | 0.739 |
| 1,000 | proposed | R6 | 900 | 900.0 | 810.5 | 0.4593 | 0.3249 | 1.000 |
| 1,000 | proposed | R7 | 50 | 50.0 | 30.1 | 0.0231 | 0.0078 | 0.370 |
| 1,200 | proposed | R1 | 100 | 100.0 | 28.4 | 0.0739 | 0.0049 | 0.695 |
| 1,200 | proposed | R2 | 100 | 23.7 | 15.6 | 0.0443 | 0.0044 | 0.309 |
| 1,200 | proposed | R3 | 100 | 31.6 | 17.2 | 0.0344 | 0.0050 | 0.412 |
| 1,200 | proposed | R5 | 50 | 40.9 | 7.2 | 0.0804 | 0.0017 | 0.778 |
| 1,200 | proposed | R6 | 1,100 | 1,100.0 | 971.5 | 0.4987 | 0.3377 | 1.000 |
| 1,200 | proposed | R7 | 50 | 50.0 | 25.2 | 0.0231 | 0.0062 | 0.454 |
| 1,500 | proposed | R1 | 100 | 100.0 | 23.1 | 0.0739 | 0.0037 | 0.737 |
| 1,500 | proposed | R2 | 100 | 23.7 | 14.9 | 0.0443 | 0.0034 | 0.335 |
| 1,500 | proposed | R3 | 100 | 31.6 | 15.3 | 0.0344 | 0.0037 | 0.455 |
| 1,500 | proposed | R5 | 100 | 81.9 | 17.3 | 0.1081 | 0.0029 | 0.756 |
| 1,500 | proposed | R6 | 1,350 | 1,350.0 | 1,183.4 | 0.5401 | 0.3566 | 1.000 |
| 1,500 | proposed | R7 | 100 | 100.0 | 66.9 | 0.0318 | 0.0121 | 0.299 |

- In the curve's unions R12 shares 77–80% of its rows with R6, R1 71%, R5 66–79%; R3 30–43%, R7 24–39% and R2 24–32%.

**Table 20: the curve** (`ceiling_curve.csv`; RRF Recall@300 only at the budgets' steps):

| Step | Change (the channel's new quota) | Gain per 100 added candidates | Candidates per query | Union recall | Zero-hit share | RRF Recall@300 | New-article recall | No-history recall |
|---|---|---|---|---|---|---|---|---|
| 0 | start: R2 and R3 at 100 | – | 55.2 | 0.0783 | 0.8365 | – | 0.0476 | 0.0000 |
| 1 | R6 (50) | 0.1560 | 101.3 | 0.1504 | 0.6763 | – | 0.0982 | 0.0563 |
| 2 | R12 (50) | 0.1009 | 121.2 | 0.1704 | 0.6393 | – | 0.1120 | 0.0563 |
| 3 | R6 (100) | 0.0828 | 160.9 | 0.2033 | 0.5838 | – | 0.1380 | 0.0932 |
| 4 | R12 (100) | 0.0684 | 187.1 | 0.2212 | 0.5555 | – | 0.1507 | 0.0932 |
| 5 | R6 (150) | 0.0639 | 224.8 | 0.2453 | 0.5194 | – | 0.1711 | 0.1237 |
| 6 | R6 (200) | 0.0549 | 266.8 | 0.2683 | 0.4872 | – | 0.1895 | 0.1495 |
| 7 | R12 (150) | 0.0503 | 289.1 | 0.2796 | 0.4725 | 0.2721 | 0.1984 | 0.1495 |
| 8 | R6 (250) | 0.0472 | 329.4 | 0.2986 | 0.4479 | – | 0.2145 | 0.1739 |
| 9 | R12 (200) | 0.0433 | 353.3 | 0.3089 | 0.4350 | – | 0.2224 | 0.1739 |
| 10 | R6 (300) | 0.0417 | 392.4 | 0.3252 | 0.4154 | – | 0.2366 | 0.1955 |
| 11 | R12 (250) | 0.0384 | 417.3 | 0.3348 | 0.4045 | – | 0.2444 | 0.1955 |
| 12 | R6 (350) | 0.0372 | 455.5 | 0.3490 | 0.3886 | – | 0.2564 | 0.2143 |
| 13 | R6 (400) | 0.0345 | 495.9 | 0.3630 | 0.3732 | 0.2868 | 0.2690 | 0.2313 |
| 14 | R12 (300) | 0.0328 | 518.6 | 0.3704 | 0.3653 | – | 0.2757 | 0.2313 |
| 15 | R6 (450) | 0.0320 | 558.2 | 0.3831 | 0.3521 | – | 0.2868 | 0.2480 |
| 16 | R5 (50) | 0.0302 | 569.4 | 0.3865 | 0.3487 | – | 0.2873 | 0.2480 |
| 17 | R7 (50) | 0.0301 | 609.2 | 0.3984 | 0.3367 | – | 0.4014 | 0.2599 |
| 18 | R6 (500) | 0.0288 | 649.0 | 0.4099 | 0.3256 | – | 0.4074 | 0.2743 |
| 19 | R12 (350) | 0.0277 | 669.4 | 0.4156 | 0.3202 | – | 0.4109 | 0.2743 |
| 20 | R6 (550) | 0.0270 | 708.6 | 0.4261 | 0.3102 | – | 0.4167 | 0.2888 |
| 21 | R12 (400) | 0.0261 | 729.7 | 0.4317 | 0.3051 | – | 0.4198 | 0.2888 |
| 22 | R6 (600) | 0.0253 | 768.3 | 0.4414 | 0.2960 | 0.2810 | 0.4252 | 0.3028 |
| 23 | R6 (650) | 0.0240 | 808.2 | 0.4510 | 0.2874 | – | 0.4304 | 0.3164 |
| 24 | R12 (450) | 0.0231 | 828.2 | 0.4556 | 0.2835 | – | 0.4334 | 0.3164 |
| 25 | R6 (700) | 0.0227 | 867.5 | 0.4646 | 0.2757 | – | 0.4383 | 0.3293 |
| 26 | R12 (500) | 0.0222 | 888.1 | 0.4691 | 0.2718 | – | 0.4413 | 0.3293 |
| 27 | R6 (750) | 0.0217 | 926.9 | 0.4776 | 0.2646 | – | 0.4456 | 0.3414 |
| 28 | R12 (550) | 0.0203 | 948.0 | 0.4818 | 0.2610 | – | 0.4486 | 0.3414 |
| 29 | R6 (800) | 0.0199 | 986.5 | 0.4895 | 0.2549 | 0.2814 | 0.4528 | 0.3528 |
| 30 | R6 (850) | 0.0194 | 1,026.0 | 0.4971 | 0.2486 | – | 0.4570 | 0.3642 |
| 31 | R6 (900) | 0.0189 | 1,066.3 | 0.5048 | 0.2425 | – | 0.4614 | 0.3744 |
| 32 | R12 (600) | 0.0183 | 1,085.1 | 0.5082 | 0.2399 | – | 0.4643 | 0.3744 |
| 33 | R12 (650) | 0.0182 | 1,105.6 | 0.5119 | 0.2370 | – | 0.4671 | 0.3744 |
| 34 | R6 (950) | 0.0179 | 1,144.3 | 0.5189 | 0.2316 | – | 0.4713 | 0.3845 |
| 35 | R12 (700) | 0.0175 | 1,165.2 | 0.5225 | 0.2290 | – | 0.4740 | 0.3845 |
| 36 | R1 (50) | 0.0172 | 1,176.7 | 0.5245 | 0.2270 | 0.2778 | 0.4790 | 0.3857 |
| 37 | R6 (1,000) | 0.0170 | 1,214.8 | 0.5310 | 0.2221 | – | 0.4831 | 0.3953 |
| 38 | R12 (750) | 0.0165 | 1,235.9 | 0.5345 | 0.2196 | – | 0.4855 | 0.3953 |
| 39 | R6 (1,050) | 0.0162 | 1,273.7 | 0.5406 | 0.2151 | – | 0.4888 | 0.4042 |
| 40 | R7 (100) | 0.0156 | 1,320.2 | 0.5478 | 0.2101 | – | 0.5623 | 0.4123 |
| 41 | R6 (1,100) | 0.0154 | 1,358.7 | 0.5538 | 0.2058 | – | 0.5653 | 0.4207 |
| 42 | R6 (1,150) | 0.0151 | 1,398.0 | 0.5597 | 0.2016 | – | 0.5685 | 0.4297 |
| 43 | R1 (100) | 0.0148 | 1,411.8 | 0.5618 | 0.1999 | – | 0.5724 | 0.4308 |
| 44 | R6 (1,200) | 0.0146 | 1,451.5 | 0.5676 | 0.1959 | – | 0.5754 | 0.4392 |
| 45 | R12 (800) | 0.0142 | 1,469.3 | 0.5701 | 0.1941 | – | 0.5772 | 0.4392 |
| 46 | R12 (850) | 0.0137 | 1,488.4 | 0.5727 | 0.1925 | 0.2757 | 0.5790 | 0.4392 |
| 47 | R12 (900) | 0.0141 | 1,508.8 | 0.5756 | 0.1906 | – | 0.5808 | 0.4392 |

- The gain per 100 added candidates falls from 0.1560 (step 1) to 0.0137 (step 46). Step 47 (R12 at 900, 0.0141) is the first above 1,500 candidates per query, where the curve stops.

#### The choice (2026-12-06) and why

The user chose the lock on 2026-12-06: the proposed union of the second run at the budget of 1,500 (`ceiling_proposed.csv`, step 33), that is R1 100, R2 whole (cap 100), R3 whole (cap 100), R5 100, v2's R6 1,350 and R7 100. R4 and R8–R12 are not candidate sources. The argument follows, claim by claim, each with its number and its source (`docs/decisions.md`, 2026-12-06, "v2-s2-m3: the union is locked: the argument").

**a. Why six channels.** The allocation gives each step of 50 places to the channel with the highest gain in union recall per added candidate (`configs/v2/union_ceiling.yaml`, the user's decision 2). So a channel is left out when the hits it would add are already found by the channels in the union, not because it is weak alone. Table 21 shows the six channels of the locked union.

**Table 21: the channels of the locked union** (`ceiling_channels.csv`, the proposed union at 1,500; per query, pooled over D1–D4; "only it" is within the union):

| Channel | Quota | Rows per query | Rows no other channel returns | Recall alone | Recall only it returns | Share of its rows R6 also returns |
|---|---|---|---|---|---|---|
| R1 | 100 | 100.0 | 23.1 | 0.0739 | 0.0037 | 0.737 |
| R2 | 100 | 23.7 | 14.9 | 0.0443 | 0.0034 | 0.335 |
| R3 | 100 | 31.6 | 15.3 | 0.0344 | 0.0037 | 0.455 |
| R5 | 100 | 81.9 | 17.3 | 0.1081 | 0.0029 | 0.756 |
| R6 | 1,350 | 1,350.0 | 1,183.4 | 0.5401 | 0.3566 | 1.000 |
| R7 | 100 | 100.0 | 66.9 | 0.0318 | 0.0121 | 0.299 |

R5 is the worked example.
- Alone, its first 100 rows (81.9 per query: it has no vector for some customers) find 0.1081 of the labels, more than R1, R2, R3 or R7 alone.
- But only 17.3 of its 81.9 rows are rows no other channel returns, and the labels that only R5 finds are 0.0029 of the union recall.
- Three quarters of its rows (0.756) are rows R6 also returns. Its hits are mostly R6's hits.

**b. Why each channel outside the lock is out.** Table 22 is the user's addition of 2026-12-06. It adds each channel to the locked union at K and measures what it brings. It selects nothing. The gain per 100 is the union recall gained over the added candidates per query, times 100, as in the curve.

**Table 22: the channels outside the lock, added to the locked union** (`outside_lock.csv`, written by the job of part B's check; pooled over D1–D4, with the range of the four weeks for the gain per 100; the last rows are R6's own last steps within the locked union, every other channel at its locked quota):

| Channel | K | Its rows per query | Not in the union | Union recall gained | Per 100 added (D1–D4) | New-article gain | No-history gain |
|---|---|---|---|---|---|---|---|
| R4 | 50 | 44.9 | 9.2 | 0.0012 | 0.0132 (0.0125–0.0150) | 0.0005 | 0.0000 |
| R4 | 100 | 89.8 | 25.2 | 0.0026 | 0.0105 (0.0103–0.0106) | 0.0009 | 0.0000 |
| R4 | 200 | 176.5 | 65.7 | 0.0057 | 0.0087 (0.0085–0.0091) | 0.0019 | 0.0000 |
| R4 | 500 | 411.6 | 210.7 | 0.0144 | 0.0068 (0.0065–0.0074) | 0.0047 | 0.0000 |
| R8 | 50 | 44.8 | 13.3 | 0.0017 | 0.0130 (0.0108–0.0181) | 0.0025 | 0.0000 |
| R8 | 100 | 89.4 | 30.4 | 0.0037 | 0.0122 (0.0109–0.0163) | 0.0053 | 0.0000 |
| R8 | 200 | 177.6 | 70.8 | 0.0078 | 0.0110 (0.0100–0.0141) | 0.0109 | 0.0000 |
| R8 | 500 | 434.3 | 220.7 | 0.0201 | 0.0091 (0.0085–0.0110) | 0.0261 | 0.0000 |
| R9 | 50 | 46.2 | 28.2 | 0.0020 | 0.0071 (0.0065–0.0080) | 0.0017 | 0.0000 |
| R9 | 100 | 92.4 | 62.3 | 0.0035 | 0.0057 (0.0053–0.0065) | 0.0033 | 0.0000 |
| R9 | 200 | 184.9 | 134.4 | 0.0063 | 0.0047 (0.0044–0.0054) | 0.0062 | 0.0000 |
| R9 | 500 | 462.1 | 362.2 | 0.0137 | 0.0038 (0.0036–0.0042) | 0.0133 | 0.0000 |
| R10 | 50 | 40.8 | 17.5 | 0.0013 | 0.0072 (0.0065–0.0080) | 0.0010 | 0.0000 |
| R10 | 100 | 81.2 | 37.0 | 0.0025 | 0.0067 (0.0059–0.0074) | 0.0020 | 0.0000 |
| R10 | 200 | 161.1 | 79.0 | 0.0050 | 0.0063 (0.0059–0.0068) | 0.0036 | 0.0000 |
| R10 | 500 | 384.5 | 211.9 | 0.0121 | 0.0057 (0.0054–0.0061) | 0.0084 | 0.0000 |
| R11 | 50 | 50.0 | 23.1 | 0.0027 | 0.0116 (0.0080–0.0143) | 0.0208 | 0.0038 |
| R11 | 100 | 100.0 | 53.0 | 0.0062 | 0.0117 (0.0086–0.0161) | 0.0454 | 0.0087 |
| R11 | 200 | 200.0 | 112.3 | 0.0120 | 0.0107 (0.0090–0.0129) | 0.0738 | 0.0160 |
| R11 | 500 | 500.0 | 308.0 | 0.0298 | 0.0097 (0.0093–0.0100) | 0.1256 | 0.0396 |
| R12 | 50 | 46.2 | 0.3 | 0.0001 | 0.0274 (0.0147–0.0523) | 0.0001 | 0.0000 |
| R12 | 100 | 92.4 | 1.0 | 0.0003 | 0.0274 (0.0173–0.0395) | 0.0002 | 0.0000 |
| R12 | 200 | 184.9 | 4.2 | 0.0011 | 0.0249 (0.0192–0.0323) | 0.0009 | 0.0000 |
| R12 | 500 | 462.1 | 34.6 | 0.0067 | 0.0192 (0.0165–0.0231) | 0.0051 | 0.0000 |
| R6 step | 1,100 → 1,150 | 50.0 | 46.9 | 0.0076 | 0.0161 (0.0149–0.0166) | 0.0040 | 0.0090 |
| R6 step | 1,150 → 1,200 | 50.0 | 46.9 | 0.0074 | 0.0157 (0.0145–0.0162) | 0.0038 | 0.0084 |
| R6 step | 1,200 → 1,250 | 50.0 | 47.0 | 0.0071 | 0.0151 (0.0139–0.0157) | 0.0034 | 0.0073 |
| R6 step | 1,250 → 1,300 | 50.0 | 47.1 | 0.0068 | 0.0145 (0.0141–0.0151) | 0.0033 | 0.0071 |
| R6 step | 1,300 → 1,350 | 50.0 | 47.2 | 0.0068 | 0.0143 (0.0133–0.0150) | 0.0033 | 0.0077 |

- **R4: its first rows are already in the union.** Of its first 50 rows (44.9 per query), only 9.2 are not in the union. They gain 0.0012 union recall: 0.0132 per 100 added candidates, just below R6's last step (0.0143). Deeper, its gain per 100 falls to 0.0105 at 100 and 0.0068 at 500.
- **R12: interchangeable with deeper R6.** Its rows are almost all in the union already. Of its first 100 (92.4 per query) only 1.0 is not, and of its first 500 (462.1) only 34.6. **Those few new rows gain more per added candidate than R6's last step**: 0.0274 per 100 at K = 100 and 0.0192 at 500, against 0.0143. But their whole gain is small: 0.0003 at 100 and 0.0067 at 500. At equal budgets the union with R12 and the union without it differ by −0.31%, +0.44%, −0.07% and +0.43% at 800, 1,000, 1,200 and 1,500 (Table 16, at equal ceilings): without R12, R6 takes its places (1,350 instead of 1,200 at 1,500). The committed rule (at least 1% higher, and higher in 3 of 4 weeks) drops it. **It is out by the rule, not because its rows are worse.**
- **R8 and R11: new rows with a lower gain than R6's next step.** R8 gains 0.0130 per 100 at K = 50 and 0.0122 at 100; R11 gains 0.0116 and 0.0117. R6's step to 1,350 gains 0.0143. Its next step, to 1,400, was not measured; R6's gain falls step by step (0.0161 to 0.0143 over its last five). R11's rows carry the new-article slice: at K = 100 they add 0.0454 to the union's new-article recall of 0.5718.
- **R9 and R10: new rows with few hits.** R9's first 50 rows (46.2 per query) hold 28.2 rows not in the union and gain 0.0071 per 100. R10's (40.8) hold 17.5 and gain 0.0072. That is half of R6's last step.

**c. The margins are small.** R6's last five steps, from 1,100 to 1,350, gain 0.0161, 0.0157, 0.0151, 0.0145 and 0.0143 per 100 added candidates. The channels left out gain, at K = 50: R12 0.0274 (on 0.3 added candidates), R4 0.0132, R8 0.0130, R11 0.0116, R10 0.0072 and R9 0.0071.
- The weeks overlap: R4 at K = 50 runs 0.0125–0.0150 over D1–D4 and R8 0.0108–0.0181, against 0.0133–0.0150 for R6's last step.
- **The six channels are the cheapest way to this recall on D1–D4. That is not a finding that the other channels are useless.**

**d. A candidate source is not a feature source.** The lock decides only which pairs are candidates.
- Each channel's own MAP@12 (`channel_coverage.csv`, its own order, pooled): R2 0.0202, R9 0.0173, R5 0.0170, R12 0.0157, R6 0.0150, R4 0.0133, R3 0.0090, R10 0.0069, R8 0.0056, R7 0.0042, R1 0.0041, R11 0.0014.
- R4, R5, R9 and R12 are precise at the top of their lists, although they add few candidates to the union.
- Whether their ranks and scores become features of the pre-ranker and the ranker is stage 3's decision. The lock keeps their configurations for it (`not_candidates`), and `scratch/s2m3-ceiling` kept all twelve channels at 1,500 rows per query for D1–D4 until it was deleted on 2026-12-06 (stage 3 read nothing from it).

**e. Why several channels at all.** In union recall, several channels are only a little better than R6 alone. Table 10 (`single_vs_union.csv`): at every budget the twelve channels are 1.02–2.66% above R6 alone. At 1,500 the locked union's 0.5702 is 1.5% above R6 alone's 0.5619 (derived). So total recall is a weak argument. The arguments are elsewhere:
- **The new-article slice**: 0.5718 for the locked union against 0.4512 for R6 alone at 1,500 (Table 23).
- **Precision at the top**: R2's MAP@12, 0.0202, is above R6's, 0.0150. Repurchases are few but precise, and the ranker can use them.

The RRF order settles nothing here. The locked union's RRF Recall@300 is 0.2525, below R6 alone's 0.2755. The curve's union with R12 at 850 has 0.2757 (Table 23): RRF rewards channels that agree with each other. RRF is not how the union will be ranked; the pre-ranker of stage 3 is.

**f. Why 1,500, and why it is an upper bound.**
- **The curve has no knee.** Its gain per 100 added candidates falls slowly: 0.0253 at step 22, the last step not above 800 candidates per query, and 0.0137 at step 46, the last step not above 1,500 (`ceiling_curve.csv`).
- **The first run's drop after 1,200 came from R6's cap of 1,000.** In the first run R6 could not go deeper, so the curve spent its places on R1, R5, R8 and R11 at lower gains (Table 7). The recommendation of 1,200 made after the first run rested partly on that drop.
- **So the D weeks cannot choose the budget, and the lock is an upper bound.** The proposed unions at 800, 1,000 and 1,200 are nested inside the one at 1,500: each quota is at most the next depth's, and a quota is a rank prefix. Stage 3 can read Recall@300 at each depth from one scored table of the 1,500 union and decide the depth on the F weeks.
- **1,500 is the ceiling the user set.** Nothing above it was evaluated.

**g. The options the user had, and the choice.**
- **A: the six channels as evaluated. Chosen.**
- **B: A plus R4 at 50**: about 9 more candidates per query (9.2) and 0.0012 more union recall (Table 22). Not chosen: that union was not evaluated as a whole, and the gain is negligible.
- **C: head quotas for R8–R12.** Not chosen: these channels failed the committed rule.

**h. What this decision does not show.**
- **Every verdict is on recall, not on MAP@12.** No pre-ranker or ranker has scored these candidates yet.
- **Deep recall is partly popular articles.** Popularity alone (R1) reaches 0.4379 recall at 1,500 (`channel_recall_at_k.csv`).
- **The allocation is greedy.** It is not the best union at every budget.
- **R4's and R10's lists are limited by their neighbour settings** (100 and 250 neighbours per seed, unchanged). At K = 1,500 they hold 936.7 and 939.9 rows per query on average (`channel_coverage.csv`). Their tables measure the channels as configured, not what more neighbours would give.
- **Customers without history get nearly the same recall from R6 and from R1**: 0.4662 and 0.4667 at 1,500 (`channel_recall_at_k.csv`).

**Table 23: the locked union against v1's union and R6 alone** (pooled over D1–D4; union recall by week in the last four columns):

| Union | Candidates per query | Union recall | Zero-hit share | RRF Recall@300 | New-article recall | No-history recall | D1 | D2 | D3 | D4 |
|---|---|---|---|---|---|---|---|---|---|---|
| v1's six channels at v1's quotas (`ceiling_reference.csv`) | 307.1 | 0.2524 | 0.5055 | 0.2431 | 0.1812 | 0.1300 | 0.2651 | 0.2715 | 0.2346 | 0.2497 |
| R6 alone at K = 1,500 (`single_vs_union.csv`) | 1,500.0 | 0.5619 | 0.2008 | 0.2755 | 0.4512 | 0.4662 | 0.5364 | 0.5846 | 0.5571 | 0.5689 |
| **the locked union** (`ceiling_proposed.csv`, 1,500) | 1,493.5 | 0.5702 | 0.1944 | 0.2525 | 0.5718 | 0.4614 | 0.5568 | 0.5903 | 0.5588 | 0.5778 |
| all twelve: the curve at 1,500, R12 at 850 (`single_vs_union.csv`) | 1,488.4 | 0.5727 | 0.1925 | 0.2757 | 0.5790 | 0.4392 | 0.5594 | 0.5906 | 0.5594 | 0.5835 |

#### Part B: the lock and its check

- **The lock** `configs/v2/recall.lock.yaml` was written once on 2026-12-06 by `scripts/v2_recall_lock.py` from the clean commit `3adce9e`. Its sha256 is `87bdb018…332e`. It holds:
  - the union: budget 1,500, the proposed form, step 33, and its values;
  - **the four nested depths** with their quotas and values: 800 (R2 100, R3 100, R5 50, R6 700, R7 50), 1,000 (R1 50 added, R6 900), 1,200 (R1 100, R6 1,100) and 1,500 (R5 100, R6 1,350, R7 100);
  - every channel with its configuration: R1–R5 from v1's lock (its sha256), R7's selected configuration with v2's R6 vectors, R6's base `history_50@2` and the model that predicts D4 with their sha256, and the update `lr3e-4_e2`;
  - `not_candidates`: R4 and R8–R12 with their selected configurations and R12's chain (`gru4rec_mm_h50@5`, the update `lr1e-4_e1`), marked "not candidates; kept for stage 3's decision on feature sources";
  - the source: `ceiling_proposed.csv` with its sha256, the commit, the date, the decision, the stage-2 state and the second run's state.
- A test (`tests/unit/test_frozen_candidates_lock.py`) builds the lock again from the committed tables and requires it to equal the committed file.
- **The check** (`scripts/v2_lock_check.py`, one CPU job on `scratch/s2m3-ceiling`, 2026-12-05 UTC, image `image-v2-s2-m3-4` of commit `ded7b6d`, 1,088 s, 0.2365 USD computed): the lock was applied to the D weeks' files at the ceiling. **All 168 rows of `lock_check.csv` are equal**:
  - 48 quota rows: each depth's quotas are its row's of `ceiling_proposed.csv`;
  - 120 value rows: the six measures at four depths, pooled and in each week, against the table, within a relative 1e-9. The largest relative difference is 7.8e-13, from float sums in another order. The RRF Recall@300 values are equal to the last bit.
  - So the four depths reproduce their rows: at 1,500, 1,493.45 candidates per query, union recall 0.5702, zero-hit share 0.1944, RRF Recall@300 0.2525, new-article recall 0.5718 and no-history recall 0.4614.
- **Labels**: the job read the label sets of D1–D4 once each, each read recorded before it (`label_access_lock_check.csv`). No other label was read. Its true peak was 2.19 GB.


#### Part C: the frozen candidates (2026-12-05 UTC)

Fourteen jobs on 2026-12-05 (UTC), from the image `image-v2-s2-m3-4` (commit `ded7b6d`, the commit of the lock): R6's chain on the T4, four D-week jobs and eight F- and V-week jobs on `c4-highcpu-16` (up to three at once), and the check. All succeeded, and no memory line was passed (the true peak of a step at most 2.71 GB; the chain's GPU peak 0.81 GB). The state is `states/s2m3-candidates`; its tables and the records of every output are copied into `results/v2_s2_m3/` (`frozen_generation_*.csv`, `chain_r6.csv`, `frozen_check.csv`, `chain_check.csv`, the label-access tables, `state_records/s2m3-candidates/`).

- **R6's chain** (`chain_r6.csv`; Table 25): from the lock's model that predicts D4 (`f617b301…`, its sha256 checked), the update `lr3e-4_e2` on D4, F1–F4 and V1–V3, one model per week. The model that predicts week w was trained only on purchases before w's anchor. Each update's read of its week's purchases was recorded first (`label_access_chain_r6.csv`). The new rows of F1–V3 equal v1's chain's (`results/m6_twotower_chain.csv`): the same weeks' purchases. R12's chain was not continued (the user's choice).
- **The D weeks** were copied from part A's second run (`scratch/s2m3-ceiling`), each channel's folder checked against its record and cut at the locked quotas, part by part. Nothing was generated again and no label was read.
- **The generated weeks**: for each week's buyers, the query list (who buys; the label sets dropped, each read recorded first in `label_access_F1.csv` … `label_access_V4.csv`), R6's vectors from the chain model that predicts the week, R5's fit, then R1, R2, R3, R5, R6 and R7 at their locked quotas, one part per chunk of 5,000 queries. Everything was computed from the history before the week's anchor. **R5's factors are kept** (`search/{week}/r5_factors/`: every article of the fit and the week's query customers that have a vector), so deeper rows of R5 can be read later from the same fit.
- **The check** (`frozen_check.csv`, `chain_check.csv`): **all 148 rows are ok.** Every output of the twelve weeks matches its record. Each channel's lists are at most its quota, hold no query outside the week's list, and come as one part per chunk. **For every D week the union at each depth equals the second run's candidates per query** (`ceiling_proposed.csv`), within a relative 1e-9. R6's chain links each model to the one before it, from the lock's start, and the vectors of each week were computed from the model that predicts it.
- **Labels**: no label set of an F or V week was read, and no T week was touched. The reads were the query lists of the eight weeks (who buys) and the chain's eight reads of a week's purchases for its update, each recorded first.

**Table 24: the frozen candidates of the twelve weeks** (`frozen_generation_*.csv`, `frozen_check.csv`; R1 and R7 have 100 rows and R6 1,350 rows for every query; the union's candidates per query are deduplicated over the six channels, at each of the lock's four depths):

| Week | Queries | How | R2 rows per query | R3 | R5 | Union at 800 | at 1,000 | at 1,200 | at 1,500 | R5's factors: customers, articles | Run time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 78,193 | copied | 24.2 | 30.9 | 81.8 | 789.1 | 1,001.7 | 1,217.4 | 1,513.3 | – | 152 s |
| D2 | 77,306 | copied | 24.2 | 31.9 | 82.5 | 778.8 | 981.1 | 1,185.3 | 1,478.4 | – | 181 s |
| D3 | 120,190 | copied | 23.5 | 31.0 | 81.6 | 782.8 | 985.6 | 1,190.3 | 1,487.2 | – | 272 s |
| D4 | 115,992 | copied | 23.2 | 32.5 | 81.8 | 786.9 | 993.2 | 1,200.4 | 1,496.6 | – | 211 s |
| F1 | 85,648 | generated | 24.1 | 35.2 | 83.2 | 776.7 | 981.4 | 1,188.6 | 1,474.9 | 71,240, 51,374 | 272 s |
| F2 | 75,996 | generated | 24.7 | 36.3 | 83.7 | 779.7 | 985.7 | 1,194.0 | 1,482.7 | 63,629, 50,991 | 241 s |
| F3 | 77,277 | generated | 24.4 | 36.3 | 83.8 | 787.3 | 994.7 | 1,204.2 | 1,499.5 | 64,729, 50,928 | 242 s |
| F4 | 80,591 | generated | 24.2 | 36.4 | 83.6 | 783.1 | 989.3 | 1,196.7 | 1,488.0 | 67,376, 51,019 | 272 s |
| V1 | 82,802 | generated | 24.2 | 36.4 | 83.4 | 778.8 | 983.6 | 1,192.3 | 1,478.1 | 69,093, 50,879 | 272 s |
| V2 | 74,833 | generated | 24.4 | 36.7 | 83.3 | 780.5 | 987.4 | 1,197.4 | 1,486.2 | 62,306, 50,781 | 242 s |
| V3 | 71,094 | generated | 25.3 | 38.2 | 84.7 | 785.3 | 991.4 | 1,200.2 | 1,491.3 | 60,247, 50,277 | 243 s |
| V4 | 72,035 | generated | 24.9 | 37.8 | 84.3 | 781.3 | 987.1 | 1,196.2 | 1,483.0 | 60,720, 49,981 | 243 s |

- The union holds 1,474.9–1,499.5 candidates per query at 1,500 in the generated weeks, against 1,478.4–1,513.3 in the D weeks. R5 has 81.6–84.7 rows per query, that is rows for 81.6–84.7% of the queries (derived; a customer without a purchase in its fit window has no vector).

**Table 25: R6's chain** (`chain_r6.csv`, `chain_check.csv`; the T4, 5 threads; the base's arrays, in every model's record: 6,160,524 samples, 714,091 customers, 7,141 alarm customers kept out):

| Trained on | Predicts | New rows (= replay rows) | Steps | Seconds | GPU peak, GB | Model |
|---|---|---|---|---|---|---|


#### Plan against actual, parts A–C

**Table 26: parts B and C** (`results/v2_s2_m3/job_plan.csv`, the rows written on 2026-12-06 before any job of parts B and C; `jobs.csv`; computed at the list prices of `configs/v2/cloud.yaml`, not the bill):

| Job | Machine | Planned minutes | Planned USD | Actual run time | Actual USD |
|---|---|---|---|---|---|
| part B: the lock's check and the channels outside the lock | `c4-highcpu-16` | 25–45 | 0.3260–0.5869 | 1,088 s (18.1 min) | 0.2365 |
| part C: D1 copied | `c4-highcpu-16` | 10–16 | 0.1304–0.2087 | 152 s (2.5 min) | 0.0330 |
| part C: D2 copied | `c4-highcpu-16` | 10–16 | 0.1304–0.2087 | 181 s (3.0 min) | 0.0393 |
| part C: D3 copied | `c4-highcpu-16` | 12–19 | 0.1565–0.2478 | 272 s (4.5 min) | 0.0591 |
| part C: D4 copied | `c4-highcpu-16` | 12–18 | 0.1565–0.2347 | 211 s (3.5 min) | 0.0459 |
| part C: R6's chain, D4–V3 | `n1-standard-8` + T4 | 12–22 | 0.1679–0.3078 | 394 s (6.6 min) | 0.0919 |
| part C: F1 generated | `c4-highcpu-16` | 16–24 | 0.2087–0.3130 | 272 s (4.5 min) | 0.0591 |
| part C: F2 generated | `c4-highcpu-16` | 16–23 | 0.2087–0.3000 | 241 s (4.0 min) | 0.0524 |
| part C: F3 generated | `c4-highcpu-16` | 16–23 | 0.2087–0.3000 | 242 s (4.0 min) | 0.0526 |
| part C: F4 generated | `c4-highcpu-16` | 16–23 | 0.2087–0.3000 | 272 s (4.5 min) | 0.0591 |
| part C: V1 generated | `c4-highcpu-16` | 16–24 | 0.2087–0.3130 | 272 s (4.5 min) | 0.0591 |
| part C: V2 generated | `c4-highcpu-16` | 16–23 | 0.2087–0.3000 | 242 s (4.0 min) | 0.0526 |
| part C: V3 generated | `c4-highcpu-16` | 15–22 | 0.1956–0.2869 | 243 s (4.0 min) | 0.0528 |
| part C: V4 generated | `c4-highcpu-16` | 15–22 | 0.1956–0.2869 | 243 s (4.0 min) | 0.0528 |
| part C: the check | `c4-highcpu-16` | 10–20 | 0.1304–0.2608 | 303 s (5.0 min) | 0.0659 |
| **parts B and C, 15 jobs** | | | **2.8415–4.4552** | **4,628 s** | **1.0122** |

**Table 27: the milestone by part** (the plan rows of each part as written before its jobs; part A's first plan for part C, 2026-12-04, was replaced before any part C job and is not counted):

| Part | Jobs | Planned USD | Actual run time | Actual USD | Actual / planned |
|---|---|---|---|---|---|
| A, first run (2026-12-04) | 2 | 0.7564–1.4997 | 4,770 s | 1.0368 | 0.69–1.37 |
| A, second run (2026-12-05) | 5 | 2.1517–3.5213 | 19,416 s | 4.2202 | 1.20–1.96 |
| B, the lock's check | 1 | 0.3260–0.5869 | 1,088 s | 0.2365 | 0.40–0.73 |
| C, the frozen candidates | 14 | 2.5155–3.8683 | 3,540 s | 0.7757 | 0.20–0.31 |
| **the milestone** | **22** | **5.7496–9.4762** | **28,814 s** | **6.2691** | **0.66–1.09** |

- Actual / planned is the actual cost over the plan's two ends (derived). The milestone's cap was 12 USD.
- **Where parts B and C's time went.** The plan scaled each job by its rows and queries from the second run's measured rates, as the user asked. It overestimated: the plan's two ends are 2.8 and 4.4 times the actual cost (derived).
  - **The rates included work this run did not do.** The second run's per-query time of each channel included the prefix check against the old file and the deeper rows (up to 1,500). Here R6's step took 68.8–88.3 s for 71,094–85,648 queries, about 1.0 ms per query (derived), against the 2.27–2.79 ms of the plan.
  - **The fixed time was overestimated.** The plan counted 4 minutes to start and half a minute to start each step's process. A job's run time (Vertex AI's start to end) holds about one minute of that: the steps of a generated week summed 185–213 s, its job 241–272 s.
  - **The D-week copies** took 152–272 s against 10–19 minutes planned: the same overestimated fixed time, and steps that read and wrote about twice as fast as the plan's rates (D1's steps summed 104 s against 188–255 s planned for the work, derived from `frozen_generation_D1.csv`).
  - The lock's check took 18.1 minutes against 25–45. Its four weeks took 202–317 s each (the job's log).
  - The chain's updates matched the plan's rows: 2,357,740 new rows, against 2.33–2.79 M planned, at 0.116 ms per row on the T4 (planned 0.112–0.113). Its job took 6.6 minutes against 12–22 because the start was overestimated.

### 4.5 Stage 2 closed: what each milestone cost and what its channel contributes

Stage 2 ran four milestones from 2026-12-03 to 2026-12-05 (UTC): 91 jobs, 19.1505 USD computed (the sum of the four `jobs.csv`). It ends with the lock of v2's recall and the frozen candidates of D1–D4, F1–F4 and V1–V4.

**Table 28: stage 2 by milestone** (costs from `jobs.csv`; contributions from §4.4, Tables 21 and 22, on D1–D4):

| Milestone | Jobs | Computed USD | What it gave | What its channel contributes to the locked union |
|---|---|---|---|---|
| v2-s2-m0: R7–R11 ported and searched; deeper R1 and R6 (§4.1) | 6 | 1.7725 | the selected configurations of R7–R11; R1 at 300 | **R7** is in the union at 100: 0.0121 of the union recall only it returns, the most after R6, and only 0.299 of its rows are R6's; it serves the new articles. **R8–R11 are not candidate sources**: added at K = 50 they gain 0.0130 (R8), 0.0071 (R9), 0.0072 (R10) and 0.0116 (R11) per 100 added candidates, against 0.0143 for R6's last step. R11 adds most to the new-article slice (0.0454 at K = 100) |
| v2-s2-m1: the search of R6 (§4.2) | 34 | 5.9971 | v2's R6 (`history_50@2`, the update `lr3e-4_e2`), +7.98% over v1's R6 | **v2's R6 holds 1,350 of the 1,493.5 candidates** and returns 0.3566 of the 0.5702 union recall alone. Its chain continues over D4–V3 |
| v2-s2-m2: R12, the sequential channel (§4.3) | 29 | 5.1118 | R12 (`gru4rec_mm_h50@5`, the update `lr1e-4_e1`) | **R12 is not a candidate source.** At equal budgets it is interchangeable with deeper R6 (−0.31% to +0.44%), so the rule drops it. Its few rows outside the union gain more per candidate than R6's last step, and its own MAP@12 is 0.0157, above R6's. It is kept in the lock as a possible feature source, and its chain is not continued |
| v2-s2-m3: the union, the lock, the frozen candidates (§4.4) | 22 | 6.2691 | the lock (six channels, four nested depths), the frozen candidates of twelve weeks, R5's factors of eight | R1, R2, R3 and R5 at 100 each (v1's channels at new quotas) add 0.0029–0.0037 each of union recall that only they return |
| **stage 2** | **91** | **19.1505** | | |

- **What stage 2 bought.** The locked union holds 1,493.5 candidates per query with a union recall of 0.5702, against 0.2524 at 307.1 for v1's six channels at v1's quotas (Table 23). Most of the gain is v2's R6 at a deep quota. The new channels add the new articles (R7) but little total recall.
- **What it leaves to stage 3**: the depth (800–1,500) on the F weeks; whether the channels outside the union, or the deeper rows of the union's channels, give features; and whether the union's recall becomes MAP@12.

## 5. Stage 3: Pre-ranking

The plan of the stage (the user's, 2026-12-06) is `docs/proposal.md` §5.7 and `docs/decisions.md`, "Stage 3 starts: the plan of the stage and the user's six decisions". The stage closed on 2026-12-07 with the lock of the pre-ranker (§5.3, §5.4).

### 5.1 v2-s3-m0: the table, the sources, the samples, the untrained baselines, the unit times

v2-s3-m0 ran on 2026-12-06 (UTC) as 15 jobs: the 12 of the plan and 3 first attempts that stopped. Every number below is from `results/v2_s3_m0/` (copies of the state's tables, `jobs.csv`, the tables of `scripts/v2_prerank_tables.py`). The design and its readings are `docs/decisions.md`, "v2-s3-m0 phase 1" and "phase 2 approved"; the results entry is "v2-s3-m0: the results". No learned arm was evaluated, and the timing runs computed no recall.

**The order of the jobs**:
- R12's chain on the T4 and D1–D3 started together.
- **The first D1–D3 attempts stopped** in their last step, `samples`: a D week's R6-order sums need `tt_dot` on every pair, but a D week computes the columns of its sampled rows only. They had already committed their first four steps. The fix (commit `67db04c`, a test added) computes the R6 dot of every pair of a D chunk before the sums.
- The second attempts ran only the missing step (their runs skip a committed step), and D4 ran whole.
- **The RRF check held** on the laptop.
- F1–F4 ran next, then the three timing jobs.

**The sources** (`r5_refit.csv`, `chain_r12.csv`, `prerank_generation_*.csv`):
- **R5 fitted again on D1–D4** (50.7–55.8 s per week): every stored R5 score of the frozen D-week candidates equals the new fit's dot, so the fit is the same. Its lists at quota 100 differ for 0, 2, 3 and 2 of the weeks' queries, one pair each. That is a near-tie at the cutoff: a list scored at 100 against one cut from 1,500 (`docs/proposal.md` §4).
- **R12's chain** continued over D4, F1, F2 and F3 on the T4: 20.7–34.2 s per update, 151 s for the job. The F weeks' vectors cover 71,020–79,730 query customers of 75,996–85,648; the others have no R12 vector, so their `seq_dot` is NaN.
- **R4's source**: 5.48–5.87 M kept neighbours per week, 24.4–26.0 s. **The lookups**: 4.5–5.8 s per week.

**The table and the samples** (`prerank_generation_*.csv`, `rrf_check.csv`):
- **The F tables**: 126,322,306 (F1), 112,679,566 (F2), 115,877,095 (F3) and 119,921,623 (F4) rows, built in 277.5–302.6 s each. That is **390–432 k rows per second**, against the 154–266 k of the plan. They hold 37.3–37.6 bytes per row, 17.79 GB in all (derived: the sum of the four tables' bytes).
- **The dot check holds on every row**: tt_dot equals R6's stored score on all 431,341,200 rows R6 returns in the F weeks, and wals_dot equals R5's on all its rows (0 rows not bit-equal). The sampled D rows hold the same (R5's dot against the D weeks' new fit).
- **The samples** (160 negatives per positive, in drawn order; 45.7–46.4 bytes per row):
  - D1–D4: 23,907,167, 24,528,218, 41,206,708 and 40,693,619 rows;
  - F1–F4: 27,117,494, 23,030,906, 23,691,086 and 24,202,352 rows;
  - in all 228,377,550 rows (derived).
- **The steps' true peak** stayed at or below 5.34 GB (the F tables' steps).
- **The RRF check holds**: the RRF Recall@300 of D1–D4, from the table's columns on every pair at the lock's four depths, is 0.2746, 0.2696, 0.2628 and 0.2525 (391,681 queries). These equal the lock's values within a relative 2.1e-16.
- **The state** `states/s3m0-prerank`: 536 objects, 29,743,014,055 bytes (`v2-state-size`), against the 37–75 GB planned at 50–100 bytes per row.

**Table 29: the untrained baselines on F1–F4 at the cut of 300, pooled by query over F1–F4** (`baselines.csv`; 319,512 queries, 148,096 new-article labels, 21,197 queries without history; the union recall is the same for both orders; a gate passes if the slice's retention is at least 0.8 times the order's overall retention):

| Depth | Union recall | RRF Recall@300 | RRF retention | RRF new-article retention | RRF no-history retention | R6 order Recall@300 | R6 retention | R6 new-article retention | R6 no-history retention |
|---|---|---|---|---|---|---|---|---|---|
| 800 | 0.4487 | 0.2816 | 0.6276 | 0.7798 | 0.5770 | 0.2777 | 0.6189 | 0.5031 | 0.5853 |
| 1,000 | 0.4936 | 0.2773 | 0.5619 | 0.7273 | 0.5168 | 0.2777 | 0.5626 | 0.4697 | 0.5165 |
| 1,200 | 0.5314 | 0.2707 | 0.5094 | 0.6806 | 0.4703 | 0.2777 | 0.5226 | 0.4402 | 0.4662 |
| 1,500 | 0.5784 | 0.2631 | 0.4549 | 0.6279 | 0.3893 | 0.2777 | 0.4801 | 0.3719 (**fails**) | 0.4156 |

**Table 30: Recall@K at the depth of 1,500, pooled** (`baselines.csv`):

| K | RRF Recall@K | RRF new-article | RRF no-history | R6 order Recall@K | R6 new-article | R6 no-history |
|---|---|---|---|---|---|---|
| 100 | 0.1628 | 0.1839 | 0.0886 | 0.1532 | 0.1049 | 0.0907 |
| 200 | 0.2211 | 0.2749 | 0.1352 | 0.2245 | 0.1595 | 0.1489 |
| 300 | 0.2631 | 0.3409 | 0.1815 | 0.2777 | 0.2019 | 0.1938 |
| 500 | 0.3506 | 0.4233 | 0.2622 | 0.3565 | 0.2680 | 0.2644 |

**Table 31: per week at the depth of 1,500, Recall@300** (`baselines.csv`; v1's union recall from `v1_union.csv`, v1's record `results/m6_candidates.csv`, scope union at v1's quotas, 480 places):

| Week | Queries | Union recall | RRF Recall@300 | R6 order Recall@300 | v1's union recall (about 308 candidates per query) |
|---|---|---|---|---|---|
| F1 | 85,648 | 0.5753 | 0.2579 | 0.2759 | 0.2561 (307.9) |
| F2 | 75,996 | 0.5754 | 0.2611 | 0.2761 | 0.2589 (308.7) |
| F3 | 77,277 | 0.5860 | 0.2662 | 0.2816 | 0.2633 (308.2) |
| F4 | 80,591 | 0.5772 | 0.2676 | 0.2774 | 0.2613 (306.7) |
| pooled | 319,512 | 0.5784 | 0.2631 | 0.2777 | |

- **The union recall at 1,500 is 0.5784** on F1–F4 (0.5753–0.5860 per week), against v1's 0.2561–0.2633 with about 308 candidates per query. That is about 1,486 candidates per query (derived: 474,800,590 rows / 319,512 queries), so the two are not at equal budgets.
- **The R6 order's Recall@300 is 0.2777 at every depth**: its top 300 are R6's own first 300 ranks at each depth, and the slices agree within 1e-4. **RRF's falls as the union deepens**, from 0.2816 at 800 to 0.2631 at 1,500. So at 1,500 the R6 order is above RRF overall (0.2777 against 0.2631), and RRF is above it on the new articles (0.3409 against 0.2019).
- **The gates**: at 1,500 **the R6 order fails the new-article gate** (retention 0.3719 against 0.8 × 0.4801 = 0.3841, derived); every other case passes. These are untrained baselines; nothing is selected from them.

**Table 32: the labels of D1–D4 the locked union does not return at 1,500, pooled** (`misses.csv`; 1,506,571 labels, 680,374 missed, 0.4516 of all; derived: 680,374 / 1,506,571):

| Classification | Class | Labels | Missed | Share of the misses | Miss rate |
|---|---|---|---|---|---|
| the article | established article | 1,318,094 | 581,198 | 0.8542 | 0.4409 |
| the article | new article | 156,166 | 66,865 | 0.0983 | 0.4282 |
| the article | zero prior sale | 32,311 | 32,311 | 0.0475 | 1.0000 |
| the customer's earlier purchases | neither | 574,602 | 315,236 | 0.4633 | 0.5486 |
| the customer's earlier purchases | product bought before | 121,555 | 9,465 | 0.0139 | 0.0779 |
| the customer's earlier purchases | product type bought before | 810,414 | 355,673 | 0.5228 | 0.4389 |
| its pool | active pool | 1,447,554 | 622,068 | 0.9143 | 0.4297 |
| its pool | not sold in window | 40,374 | 40,290 | 0.0592 | 0.9979 |
| its pool | sold in window | 18,643 | 18,016 | 0.0265 | 0.9664 |
| the customer | no history | 107,958 | 59,967 | 0.0881 | 0.5555 |
| the customer | other | 697,635 | 323,334 | 0.4752 | 0.4635 |
| the customer | recent purchase | 700,978 | 297,073 | 0.4366 | 0.4238 |

**Table 33: the unit times of the two learned arms** (`timing_*.csv`; train for F1 on D1–D4's samples at 80 negatives per positive, 66,837,591 rows of 315,540 queries, the base group of 30 columns; score F1's table of 126,322,306 rows; no recall computed; reading includes the reading of F1's table for scoring):

| Run | Machine, threads | Reading, s | Preparing, s | Training, s | Training rows per s | Scoring, s | Scoring rows per s | True peak, GB | Job, s | Computed USD |
|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM (300 trees, 63 leaves) | `c4-highcpu-16`, 13 | 81.9 (samples 51.4) | 8.8 (the Dataset) | 230.2 | 290,386 | 170.9 | 739,126 | 15.70 | 543 | 0.1180 |
| COLD-MLP, 5 epochs | `n1-standard-8` with one T4, 5 | 125.3 (samples 79.4) | 20.6 (the moments) | 808.1 (161.6 per epoch) | 413,552 | 73.1 | 1,727,850 | 16.46 (GPU 0.15) | 1,086 | 0.2532 |
| COLD-MLP, 1 epoch | `c4-highcpu-16`, 13 | 56.4 | 12.3 | 245.0 | 272,816 | – | – | 16.97 | 362 | 0.0787 |

- **An epoch of the COLD-MLP** took 161.6 s on the T4 and 245.0 s on the CPU: 1.52 times faster, and 0.0377 against 0.0533 USD (derived from the list prices). **300 trees of LightGBM** took 230.2 s on the CPU. Scoring F1 took 170.9 s with LightGBM and 73.1 s with the COLD-MLP on the T4.

**Table 34: the memory of each step at 80 negatives per positive** (`timing_memory_*.csv`; GB = 1024³ bytes; the sampled peak is a lower bound of the step's peak, the true peak is the process's since it started; the training arrays hold 7.78 GB; the memory line is 25 GB on `c4-highcpu-16` and 24 GB on `n1-standard-8`):

| Run | Reading the samples | Building the Dataset / the moments | Training | Scoring |
|---|---|---|---|---|
| LightGBM | 15.50 sampled, 15.71 true | 15.63 sampled (10.00 at its end) | 8.73 (2.22 at its start) | 2.86 |
| COLD-MLP on the T4 | 16.03 sampled, 16.16 true | 16.37 sampled, 16.47 true | 9.30 | 11.91 |
| COLD-MLP on the CPU | 15.75 sampled, 15.87 true | 16.87 sampled, 16.97 true | 8.24 | – |

**At 160 negatives per positive** (m1's option; an estimate, derived): the training rows are at most 66,837,591 × 161 / 81 = 132.8 M and the arrays about 15.5 GB. Scaling each step's row-dependent part by 1.99:
- **As the code is now, both runs would pass their memory line.**
  - **Reading the samples** holds every part and their concatenation at once: about 31 GB for LightGBM (line 25 GB) and 32 GB for the COLD-MLP (line 24 GB).
  - **The COLD-MLP's moments** copy the 27 value columns once more: about 33 GB.
  - **LightGBM's Dataset** holds the raw arrays and the bins (about 2.2 GB at 80 negatives) together: about 20 GB once the reading is fixed.
  - **Training** stays under its line: LightGBM about 17 GB, the COLD-MLP about 17 GB.
- **Fitting under the line without changing any result**, to be checked bit for bit in m1 before a 160-negative run:
  1. **Allocate the arrays once and fill them part by part.** Count the nested sample's rows first from the label, draw and query_positives columns, then fill. The same values in the same order give the same Dataset and the same batches. Reading would peak near 16 GB.
  2. **Build LightGBM's Dataset from that one array and release it right after** (as now: `free_raw_data`, and the array deleted). The Dataset step would peak near 20 GB and training near 17 GB, under 25 GB.
  3. **Compute the COLD-MLP's moments on views of the columns** rather than on a copy of them: the same float64 sums, and the step near 16 GB.
  4. **If more room is needed, hold the integer-valued columns in int16 or int32** (the ranks, the counts, the codes) and convert them to float32 per batch. They are exact in both types.

**Table 35: the job plan against the actual** (the plan: `results/v2_s3_m0/job_plan.csv`, written before any job, F4's line updated before any job; the actual: `jobs.csv`; computed cost, not the bill):

| Part | Jobs planned (run) | Machine | Planned minutes per job | Planned, USD | Actual run time, s | Actual, USD | Actual / planned |
|---|---|---|---|---|---|---|---|
| 1. R12's chain over D4, F1, F2, F3 | 1 (1) | `n1-standard-8` with one T4 | 4–8 | 0.0560–0.1119 | 151 | 0.0352 | 0.31–0.63 |
| 2. D1, D2 | 2 (4: 2 first attempts stopped) | `c4-highcpu-16` | 8–15 | 0.2086–0.3912 | 815 | 0.1771 | 0.45–0.85 |
| 2. D3, D4 | 2 (3: 1 first attempt stopped) | `c4-highcpu-16` | 11–21 | 0.2869–0.5478 | 1,058 | 0.2300 | 0.42–0.80 |
| 3. F1–F4 | 4 (4) | `c4-highcpu-16` | 14–30 | 0.7304–1.5648 | 1,933 | 0.4201 | 0.27–0.58 |
| 4. LightGBM timed | 1 (1) | `c4-highcpu-16` | 15–28 | 0.1956–0.3652 | 543 | 0.1180 | 0.32–0.60 |
| 4. COLD-MLP on the T4 | 1 (1) | `n1-standard-8` with one T4 | 15–40 | 0.2099–0.5597 | 1,086 | 0.2532 | 0.45–1.21 |
| 4. COLD-MLP, one epoch on the CPU | 1 (1) | `c4-highcpu-16` | 7–14 | 0.0913–0.1826 | 362 | 0.0787 | 0.43–0.86 |
| **total** | **12 (15)** | | | **1.7788–3.7232** (cap 5) | **5,948** | **1.3124** | **0.35–0.74** |

- The three first attempts cost 0.1050 USD (483 s); they are in the rows of D1–D4.
- **The table was planned from v1's feature build** (154–266 k rows per second, 71 features with image and text similarities) **and ran at 390–432 k**: its columns are lookups and dot products only. **LightGBM was planned from v1's ranker** (lambdarank, 31 leaves) and trained at 0.77 s per tree on 66.8 M rows (derived: 230.2 / 300). **The COLD-MLP had no measured rate and came inside its range.**
- The wall clock from the first job's creation to the last job's end was 1.24 h (derived from `jobs.csv`), with one fix, one image and three resubmissions inside it.

### 5.2 v2-s3-m1: the search of the two learned arms, the feature groups, the depth and the gates

v2-s3-m1 ran on 2026-12-06 and 07 (UTC) as 32 jobs. Every number below is from `results/v2_s3_m1/` (copies of the state's tables, `jobs.csv`, `job_plan.csv`). The design, the user's changes and every decision are in `docs/decisions.md`, the entries of v2-s3-m1; the config is `configs/v2/preranking_search.yaml`. Every value is Recall@300 pooled by query over F1–F4, all queries, at the depth of 1,500, unless it says otherwise. Every run checked its R6 order against m0's record in every week (relative difference at most 2.4e-16).

**Phase 1** (`docs/decisions.md`, the phase-1 entries):
- **The readers' checks held on the full data**:
  - LightGBM's Dataset built from the samples' files one at a time is byte-identical to the one-array Dataset of m0's reader (`reader_check_lightgbm.csv`). Its build peaks at 3.59 GB, against 16.90 GB.
  - The COLD-MLP's prepared inputs equal m0's (`inputs_check_cold_mlp.csv`); preparing them peaks at 10.19 GB, against 16.51 GB.
- **C0's loop takes 130.1 s an epoch**, against m0's 161.6 s.
- **Reading through the bucket was slow**: F1's table read straight from the bucket's mount took 1,176.6 s on the T4's machine, so every run reads checked local copies.
- **The histogram mode stays row-wise** (1.221 s a tree, against col-wise 1.762 and neither 1.223; `timing_modes_lightgbm.csv`).
- **Scoring in blocks of the reading step** costs 0.628–0.775 s a tree for F1's table (`timing_blocks_lightgbm.csv`).

**Table 36: every run of the search** (`search_sums_*.csv`, `jobs.csv`). "Point" is the trees or the epoch the run is read at by the rule. Retention is Recall@300 over the union recall at the depth (0.57839 at 1,500; 0.44874 at 800, the depth run's). New-article is the new-article labels' Recall@300 (pooled by label), no-history the no-history queries' (pooled by query). \* C1's three seeds shared four week jobs (2.3713 USD); the cost shown is a third.

| Stage | Run | Configuration | Point | Recall@300 | F1 | F2 | F3 | F4 | Retention | New-article | No-history | Job s | USD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | `L1-lr0p1` | rate 0.1 to 600 trees, every 50 | 50 | 0.31067 | 0.30527 | 0.30824 | 0.31489 | 0.31467 | 0.5371 | 0.30644 | 0.20594 | 3048 | 0.6625 |
| L1 | `L1-lr0p2` | rate 0.2 to 300 trees, every 25 | 25 | 0.30952 | 0.30418 | 0.30703 | 0.31406 | 0.31320 | 0.5352 | 0.30350 | 0.20405 | 1720 | 0.3739 |
| L1 | `L1-lr0p05` | rate 0.05 to 1,200 trees, every 100 | 100 | 0.31108 | 0.30608 | 0.30813 | 0.31536 | 0.31508 | 0.5378 | 0.30648 | 0.20592 | 4917 | 1.0687 |
| L2 | `L2-g1` | + G1 | 25 | 0.31107 | 0.30589 | 0.30935 | 0.31536 | 0.31408 | 0.5378 | 0.30446 | 0.20504 | 695 | 0.1511 |
| L2 | `L2-g2` | + G2 | 25 | 0.31233 | 0.30731 | 0.30846 | 0.31722 | 0.31662 | 0.5400 | 0.30719 | 0.20483 | 664 | 0.1443 |
| L2 | `L2-g3` | + G3 (kept) | 25 | 0.31292 | 0.30787 | 0.31017 | 0.31675 | 0.31721 | 0.5410 | 0.30516 | 0.20512 | 634 | 0.1378 |
| L2 | `L2-g4` | base, G3 + G4 | 25 | 0.31511 | 0.30777 | 0.31302 | 0.31961 | 0.32055 | 0.5448 | 0.31135 | 0.20661 | 665 | 0.1445 |
| L3 | `L3-lambdarank` | lambdarank | 25 | 0.31590 | 0.31237 | 0.31302 | 0.31783 | 0.32050 | 0.5462 | 0.30920 | 0.20668 | 936 | 0.2034 |
| L4 | `L4-leaves31` | 31 leaves (chosen) | 25 | 0.31155 | 0.30579 | 0.30985 | 0.31585 | 0.31513 | 0.5386 | 0.30164 | 0.20526 | 664 | 0.1443 |
| L4 | `L4-leaves127` | 127 leaves | 25 | 0.31242 | 0.30711 | 0.31000 | 0.31612 | 0.31679 | 0.5402 | 0.30126 | 0.20547 | 664 | 0.1443 |
| L5 | `L5-mdl125` | min_data_in_leaf 125 | 25 | 0.31049 | 0.30441 | 0.30920 | 0.31413 | 0.31465 | 0.5368 | 0.30205 | 0.20483 | 573 | 0.1245 |
| L5 | `L5-mdl2000` | 2,000 | 25 | 0.31158 | 0.30604 | 0.30993 | 0.31524 | 0.31554 | 0.5387 | 0.30224 | 0.20513 | 573 | 0.1245 |
| L5 | `L5-mdl8000` | 8,000 | 25 | 0.31214 | 0.30712 | 0.31001 | 0.31581 | 0.31595 | 0.5397 | 0.30451 | 0.20675 | 604 | 0.1313 |
| L6 | `L6-neg40` | 40 negatives (chosen) | 25 | 0.31243 | 0.30719 | 0.31020 | 0.31654 | 0.31617 | 0.5402 | 0.30107 | 0.20615 | 423 | 0.0919 |
| L6 | `L6-neg160` | 160 negatives | 25 | 0.30867 | 0.30231 | 0.30711 | 0.31388 | 0.31189 | 0.5337 | 0.29700 | 0.20597 | 664 | 0.1443 |
| C1 | `C1-seed42` | seed 42 | 1 | 0.30967 | 0.30658 | 0.30780 | 0.30933 | 0.31503 | 0.5354 | 0.29145 | 0.20044 | shared | 0.7904* |
| C1 | `C1-seed43` | seed 43 | 1 | 0.31455 | 0.31159 | 0.31192 | 0.31697 | 0.31786 | 0.5438 | 0.30310 | 0.20680 | shared | 0.7904* |
| C1 | `C1-seed44` | seed 44 | 1 | 0.31418 | 0.31028 | 0.31247 | 0.31578 | 0.31842 | 0.5432 | 0.29630 | 0.20515 | shared | 0.7904* |
| L7 | `L7-final` | the final configuration to 300 trees, every 25 | 25 | 0.31243 | 0.30719 | 0.31020 | 0.31654 | 0.31617 | 0.5402 | 0.30107 | 0.20615 | 1389 | 0.3019 |
| L7 | `L7-without-g3` | without G3 (ablation) | 25 | 0.30986 | 0.30514 | 0.30677 | 0.31414 | 0.31367 | 0.5357 | 0.30203 | 0.20651 | 514 | 0.1117 |
| L7 | `L7-linear` | the linear baseline | 1 | 0.30313 | 0.30033 | 0.30401 | 0.30458 | 0.30386 | 0.5241 | 0.25200 | 0.19952 | 3380 | 0.7882 |
| depth | `depth800-lightgbm` | LightGBM trained at depth 800 | 25 | 0.31213 | 0.30747 | 0.30976 | 0.31598 | 0.31563 | 0.6956 | 0.28640 | 0.20604 | 483 | 0.1050 |

**The decisions** (the rule; `docs/decisions.md`):

| Stage | Decision | Why |
|---|---|---|
| L1 | rate 0.2 at 25 trees | each rate's first reading is not beaten by 1%; 0.1 at 50 (+0.37%) and 0.05 at 100 (+0.50%) do not beat 0.2 at 25 |
| L2 | the base group and G3 | G3 +1.10% in all four weeks; G1 +0.50%, G2 +0.91%, G4 +0.70% |
| L3 | binary | lambdarank +0.95% |
| L4 | 31 leaves | 63 +0.44% and 127 +0.28% over 31 (cost-ordered) |
| L5 | 500 | 2,000 +0.01%, 8,000 +0.19%, 125 −0.34% |
| L6 | 40 negatives | 80 −0.28% and 160 −1.20% against 40 (cost-ordered) |
| C1 | seed spread 0.00488 (1.6%) | each seed is read at epoch 1 |
| C2–C5 | not run (the user's decision) | the COLD-MLP ties LightGBM within the spread; see the limits |
| L7 | 25 trees | the curve's best, 100 trees, is +0.47% |
| arms | LightGBM | see Table 39 |
| depth | 800 | see Table 40 |

**Table 37: the curves** (trees or epoch: Recall@300).

| Run | Curve |
|---|---|
| L1, rate 0.2 | 25 0.30952, 50 0.30974, 75 0.30965, 100 0.30960, 125 0.30933, 150 0.30916, 175 0.30914, 200 0.30905, 225 0.30895, 250 0.30899, 275 0.30883, 300 0.30872 |
| L1, rate 0.1 | 50 0.31067, 100 0.31109, 150 0.31107, 200 0.31112, 250 0.31113, 300 0.31104, 350 0.31116, 400 0.31111, 450 0.31117, 500 0.31114, 550 0.31112, 600 0.31117 |
| L1, rate 0.05 | 100 0.31108, 200 0.31140, 300 0.31173, 400 0.31168, 500 0.31179, 600 0.31174, 700 0.31176, 800 0.31168, 900 0.31173, 1,000 0.31170, 1,100 0.31166, 1,200 0.31175 |
| L7, the final configuration | 25 0.31243, 50 0.31353, 75 0.31390, 100 0.31391, 125 0.31353, 150 0.31341, 175 0.31337, 200 0.31342, 225 0.31350, 250 0.31344, 275 0.31337, 300 0.31345 |
| C1, seed 42 | 1 0.30967, 2 0.31174, 3 0.31168, 4 0.31209, 5 0.31201 |
| C1, seed 43 | 1 0.31455, 2 0.31386, 3 0.30930, 4 0.31094, 5 0.30924 |
| C1, seed 44 | 1 0.31418, 2 0.31171, 3 0.31082, 4 0.31350, 5 0.31324 |
| the linear baseline | 1 0.30313, 2 0.30505, 3 0.30505, 4 0.30505, 5 0.30504 |
| run A (added) | 50 0.32309, 100 0.32537, 150 0.32613, 200 0.32619, 250 0.32609, 300 0.32612 |
| run B (added) | 50 0.31975, 100 0.32131, 150 0.32177, 200 0.32181, 250 0.32192, 300 0.32200 |

**Table 38: the feature groups and the ablation**:

| Run | Groups | Recall@300 | Against its reference |
|---|---|---|---|
| L1's winner | base | 0.30952 | — |
| `L2-g1` | base, G1 | 0.31107 | +0.50% (not kept) |
| `L2-g2` | base, G2 | 0.31233 | +0.91% (not kept) |
| `L2-g3` | base, G3 | 0.31292 | +1.10%, 4 weeks (kept) |
| `L2-g4` | base, G3, G4 | 0.31511 | +0.70% over base and G3 (not kept) |
| `L7-without-g3` (ablation of the final configuration) | base | 0.30986 | G3 adds 0.00257 (0.83%) to the final configuration |

**Table 39: the arms** (Recall@300 at 1,500; F1–F4; the cost per week from the runs' own timing rows at their points: reading, preparing, training to the point, reading the table and scoring one model; the untrained orders' seconds from the final scoring job). The rule orders them by cost and keeps the cheapest that no costlier arm beats (with the seed spread when the COLD-MLP is one side).

| Arm | Cost per week, USD | Training s per week | Scoring s per week (reading the table included) | Recall@300 | F1 | F2 | F3 | F4 |
|---|---|---|---|---|---|---|---|---|
| R6 order | 0.00002 | 0 | 0.1 | 0.27770 | 0.27587 | 0.27613 | 0.28165 | 0.27736 |
| RRF | 0.00013 | 0 | 0.6 | 0.26312 | 0.25793 | 0.26107 | 0.26622 | 0.26758 |
| **LightGBM** (chosen) | 0.02074 | 50.7 | 44.7 | **0.31243** | 0.30719 | 0.31020 | 0.31654 | 0.31617 |
| linear | 0.08960 | 269.7 | 114.5 | 0.30313 | 0.30033 | 0.30401 | 0.30458 | 0.30386 |
| COLD-MLP (C1, seed 42, epoch 1) | 0.10091 | 309.5 | 123.2 | 0.30967 | 0.30658 | 0.30780 | 0.30933 | 0.31503 |

- LightGBM beats the R6 order by 12.5% and RRF by 18.7% (derived: 0.31243 / 0.27770 and / 0.26312).
- The two costlier arms do not beat it.
- The final scorings run at 118.7 M rows a week (derived: 474,800,590 / 4). LightGBM scores them in 12.28 s a week (35.5 s with reading the table) on `c4-highcpu-16`; the COLD-MLP in 68.43 s (121.1 s with reading) on the T4.

**Table 40: the depth of the chosen arm, and the gates** (`search_sums_final-*.csv`). The ratio is a slice's retention over the overall retention; the gate needs 0.8.

| Arm | Depth | Recall@100 | @200 | **@300** | @500 | **New-article Recall@300** | No-history Recall@300 | Union recall | Retention | New ratio | No-history ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM | **800** | 0.18713 | 0.25913 | **0.31153** | 0.38723 | **0.28725** | 0.20584 | 0.44874 | 0.6942 | 1.031 | 0.895 |
| LightGBM | 1,000 | 0.18711 | 0.25927 | **0.31187** | 0.38913 | **0.29020** | 0.20581 | 0.49357 | 0.6319 | 1.069 | 0.868 |
| LightGBM | 1,200 | 0.18714 | 0.25939 | **0.31204** | 0.38964 | **0.29277** | 0.20582 | 0.53142 | 0.5872 | 1.087 | 0.843 |
| LightGBM | 1,500 | 0.18719 | 0.25959 | **0.31243** | 0.39075 | **0.30107** | 0.20615 | 0.57839 | 0.5402 | 1.027 | 0.818 |
| COLD-MLP | 800 | 0.18629 | 0.25830 | 0.31064 | 0.38698 | 0.27893 | 0.20252 | 0.44874 | 0.6923 | 1.004 | 0.884 |
| COLD-MLP | 1,000 | 0.18603 | 0.25779 | 0.31012 | 0.38778 | 0.28161 | 0.20108 | 0.49357 | 0.6283 | 1.043 | 0.853 |
| COLD-MLP | 1,200 | 0.18594 | 0.25759 | 0.30975 | 0.38758 | 0.28467 | 0.20090 | 0.53142 | 0.5829 | 1.065 | 0.829 |
| COLD-MLP | 1,500 | 0.18588 | 0.25743 | 0.30967 | 0.38771 | 0.29145 | 0.20044 | 0.57839 | 0.5354 | 1.003 | 0.803 |

- **The depth by the rule is 800**: 1,000, 1,200 and 1,500 are +0.11%, +0.16% and +0.29% over it (derived), in all four weeks, but below 1%.
- **The new-article Recall@300 falls with the depth**, from 0.30107 at 1,500 to 0.28725 at 800 (−4.6%, derived), while the overall value falls 0.29%.
- **Trained again at 800** (`depth800-lightgbm`): 0.31213 (F1–F4 0.30747, 0.30976, 0.31598, 0.31563), against 0.31153 read at 800 from the scoring at 1,500. Its new-article Recall@300 is 0.28640 and its no-history Recall@300 0.20604.
- **The gates pass** for both learned arms at every depth; the no-history gate is the narrow one (0.818 for LightGBM and 0.803 for the COLD-MLP at 1,500).
- Both final scorings equal their runs' records in every week (LightGBM by its sums, the COLD-MLP by its sums at epoch 1); every candidate's score is kept in m1's state.

**Table 41: the two LightGBM runs added after results were seen** (outside the committed search; the user's decision of 2026-12-07; they select nothing).

| Run | Configuration | Trees (the rule on its curve) | Recall@300 | F1 | F2 | F3 | F4 | Against the final configuration | New-article (ratio) | No-history (ratio) | Cost per week, USD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| final | binary, 0.2, 31 leaves, 40 negatives, base and G3 | 25 | 0.31243 | 0.30719 | 0.31020 | 0.31654 | 0.31617 | — | 0.30107 (1.027) | 0.20615 (0.818) | 0.02074 |
| A | lambdarank, 0.1, 63 leaves, 40 negatives, base and G1–G4 | 50 | 0.32309 | 0.31707 | 0.31983 | 0.32702 | 0.32879 | +0.01066 (+3.41%), 4 weeks: beats | 0.31478 (1.038) | 0.20970 (0.805) | 0.03965 |
| B | A without G4 | 50 | 0.31975 | 0.31596 | 0.31695 | 0.32184 | 0.32440 | +0.00732 (+2.34%), 4 weeks: beats | 0.31249 (1.041) | 0.20748 (0.805) | 0.04355 |

- **Both beat the final configuration by the unchanged rule**, and both pass the gates; their curves reach 0.32619 (A, 200 trees) and 0.32200 (B, 300 trees).
- **The search rejected six options that each scored above their incumbent but below 1%** (G1, G2, G4, lambdarank, 63 leaves, more trees). Together they give +3.41%: the stage-by-stage search did not see this interaction.
- A costs 1.9 times the final configuration's cost per week (derived: 0.03965 / 0.02074).
- The user decides at the review whether A or B replaces the final configuration.

**The rules that fired**:
- No edge step: no edge value beat its inner neighbour by the rule.
- The draw at 320 was not needed: 160 did not beat 80.
- The refinement of C2, C4's 0.55 and C5 were not run: C2–C5 were not run.
- The depth's retraining ran, because the depth is 800.
- The gate after C1 stopped the COLD-MLP for the user (`cold_mlp.after_c1`).

**The limits of m1**:
- **The COLD-MLP was not tuned**: it ran at the reference settings only (the user's decision; it ties LightGBM within its seed spread).
- **LightGBM has one sample seed** (the draw of the negatives).
- **The COLD-MLP uses LightGBM's feature groups.**
- **A stage-by-stage search does not cover every interaction**: runs A and B show one it missed.
- **The two added runs were chosen after results were seen.**

**Table 42: plan against actual** (`job_plan.csv`, each part's plan written before its jobs; `jobs.csv`):

| Part | Jobs | Planned, USD | Run time, s | Actual, USD |
|---|---|---|---|---|
| phase 1: five time-only runs | 5 | 0.84–1.46 | 4,316 | 0.9816 |
| L1 | 3 | 4.20–5.33 | 9,685 | 2.1051 |
| L2–L6 (planned after L1) | 12 | 2.11–2.63 | 7,759 | 1.6865 |
| C1, one job per week | 4 | 2.46–3.75 | 10,169 | 2.3713 |
| L7's curve, the ablation, LightGBM's final scoring | 3 | 0.69–1.40 | 2,296 | 0.4990 |
| the linear baseline | 1 | 0.88–1.29 | 3,380 | 0.7882 |
| the COLD-MLP's final scoring | 1 | 0.22–0.30 | 876 | 0.2043 |
| the depth's retraining | 1 | 0.10–0.21 | 483 | 0.1050 |
| runs A and B (added) | 2 | 1.13–1.91 | 5,493 | 1.1939 |
| **total** | **32** | **12.63–18.28** | **44,457** | **9.9349** |

- The first phase-2 plan, made before L1, came to 24.67–54.06 USD, because L2–L6 could have trained up to 600 trees each. L1 chose 25 trees, and the user's changes cut the scoring and the COLD-MLP's runs.
- m1 used 9.9349 of its 27 USD (4.770 GPU hours, 7.579 CPU hours; 9.33 h from the first job to the last end).
- m1's state `states/s3m1-search` holds 924 objects, 4,880,224,329 bytes.

### 5.3 v2-s3-m2: the lock of the pre-ranker and the top-300 panels of F1–F4

**The choice** (the user's, at the review of m1; `docs/decisions.md`, 2026-12-07, "v2-s3-m2: the user's choice of run A, and the design of m2"): m1's run A replaces the rule's final configuration. Run A is LightGBM on the base group with G1–G4, lambdarank, learning rate 0.1, 50 trees, 63 leaves, min_data_in_leaf 500 and 40 negatives per positive.
- It beats the rule's final configuration by 3.41% and B by 1.04%, both in all four weeks.
- 200 trees would add 0.96%, under 1%, and lower the no-history gate ratio to 0.798.
- **It was chosen after the F1–F4 results of about 30 configurations were seen**, so its gain may be slightly optimistic.

m2's config is `configs/v2/prerank_panels.yaml`, committed before its first job; its three jobs ran on m1's state under names of their own (`m2-…`). No label of a V or T week was read: every label read is an F week's, recorded first (`label_access_m2-*.csv`).

**Table 43: A scored on every candidate of F1–F4 at 50 trees** (`m2-final-A`, from A's models of m1; `search_sums_m2-final-A.csv`; the scores are kept in the state). Its sums at 1,500 equal A's record in every week. The ratio is a slice's retention over the overall retention; the gate needs 0.8.

| Depth | Recall@100 | @200 | **@300** | @500 | **New-article Recall@300** | No-history Recall@300 | Union recall | Retention | New ratio | No-history ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| **800** | 0.19416 | 0.26800 | **0.32103** | 0.39440 | **0.29663** | 0.20838 | 0.44874 | 0.7154 | 1.034 | 0.880 |
| 1,000 | 0.19414 | 0.26836 | **0.32194** | 0.39816 | **0.30022** | 0.20886 | 0.49357 | 0.6523 | 1.071 | 0.853 |
| 1,200 | 0.19419 | 0.26850 | **0.32235** | 0.39983 | **0.30361** | 0.20957 | 0.53142 | 0.6066 | 1.091 | 0.831 |
| 1,500 | 0.19432 | 0.26890 | **0.32309** | 0.40174 | **0.31478** | 0.20970 | 0.57839 | 0.5586 | 1.038 | 0.805 |

**The depth of A is 800**, by the unchanged depth rule.
- **The deeper depths gain less than 1%**: 1,000, 1,200 and 1,500 are +0.29%, +0.41% and +0.64% over 800 (derived). They are higher in all four weeks, but below the 1% margin (0.00321).
- **Both gates pass at 800**: the new-article ratio is 1.034 and the no-history ratio 0.880.
- **The new-article Recall@300 falls with the depth more than the overall value**: from 0.31478 at 1,500 to 0.29663 at 800, −5.77% (derived), while the overall value falls 0.64%. The union at 800 holds 0.40119 of the new-article labels against 0.54283 at 1,500 (the lock's `new_article_union`).
- **The no-history gate is wider at 800** (0.880) than at 1,500 (0.805): a shallower union holds a smaller share of these queries' labels, and the pre-ranker keeps more of what it holds.

**A trained again at 800** (`m2-depth800-A`: samples and rows with depth ≤ 800, 50 trees): **0.32055** (F1–F4 0.31548, 0.31836, 0.32306, 0.32561).
- That is 0.15% below the 0.32103 read at 800 from the scoring at 1,500 (derived).
- It is 2.70% above the rule's final configuration trained again at 800 in m1 (0.31213, derived).
- Its new-article Recall@300 is 0.29715 (ratio 1.037) and its no-history Recall@300 0.20571 (ratio 0.870): **the gates pass**.
- Its training rows at 800 are 15.9–18.5 M a week, about 0.53 of those at 1,500 (derived: F1's 18,050,821 against 33,873,017). Its cost is 0.03317 USD a week (training 28.7–32.1 s and scoring 31.3–36.4 s a week).

**The lock** (`configs/v2/prerank.lock.yaml`, sha256 `3483d0465d0473feb751abe406152eb368198a900da514d032fab33506597880`): written once by `scripts/v2_prerank_lock.py` from the tables committed at `6298871`. It names:
- the arm, A's configuration with the search's fixed parameters, and the 38 feature columns of the base group and G1–G4 (three of them categorical);
- the depth of 800 and the cut of 300;
- the sampling (m0's samples, the first 40 × P negatives, rows with depth ≤ 800) and the training window (the four weeks before each F week);
- each F week's model of `m2-depth800-A`, with its sha256 and lambdarank's truncation level (852–866);
- the measured values of Table 43 and of the retraining, the depth rule's checks, and each run's commit and image;
- that A was chosen after the F1–F4 results were seen.

**Table 44: the top-300 panels of F1–F4** (`m2-panels`, from the lock's models; `panel_checks_m2-panels.csv`). The panel's Recall@300 is computed from the written panel and the week's labels (a join, summed per query); the record's is `m2-depth800-A`'s sums at (50 trees, 800, 300).

| Week | Queries | Rows | Most rows of a query | Recall@300 from the panel | The record's | New-article hits (panel = record) | Largest relative difference |
|---|---|---|---|---|---|---|---|
| F1 | 85,648 | 25,694,400 | 300 | 0.31548 | 0.31548 | 9,770 | 1.3e-16 |
| F2 | 75,996 | 22,798,800 | 300 | 0.31836 | 0.31836 | 9,973 | 1.5e-16 |
| F3 | 77,277 | 23,183,100 | 300 | 0.32306 | 0.32306 | 11,704 | 2.2e-16 |
| F4 | 80,591 | 24,177,300 | 300 | 0.32561 | 0.32561 | 12,559 | 2.8e-16 |

- **Every query of every F week has exactly 300 rows**: each has at least 300 candidates at depth 800. That is 95,853,600 rows of 319,512 queries (derived).
- **Each panel equals the model's record**: the new-article hits are equal, and the recall sums agree within 2.8e-16 relative (another order of summation).
- **Each row holds** the query, the article, the pre-ranker's score (float32, the raw score at 50 trees) and its rank (1–300; score DESC, article_idx ASC). Each week's scoring also equalled the record's sums as written, and the R6 order equalled m0's record.
- A week's panel cost 0.0166–0.0200 USD: the table read 37.7–50.2 s, the scoring 38.5–47.1 s, and the measure with the panel built and written 23.3–26.2 s (the check that reads the panel back is not timed).

**Table 45: plan against actual** (`job_plan.csv`, written before m2's first job from m1's rates of the same operations; `jobs.csv`; computed, not the bill):

| Job | Planned, USD | Run time, s | Actual, USD |
|---|---|---|---|
| `m2-final-A` | 0.1043–0.1565 | 574 | 0.1248 |
| `m2-depth800-A` (conditional: the depth is below 1,500) | 0.1565–0.2608 | 756 | 0.1643 |
| `m2-panels` | 0.1174–0.1956 | 604 | 0.1313 |
| **total** | **0.3782–0.6129** | **1,934** | **0.4204** |

- **Each job came within its planned range**: each plan was made from m1's measured rates of the same operation.
- m2 used 0.4204 of its 2 USD cap: 0.537 CPU hours, and 1.04 h from the first job's creation to the last end, which includes building the image that carries the lock.
- m2 added 205 objects and 3,022,361,192 bytes to m1's state (derived: 1,129 objects and 7,902,585,521 bytes after m2, against 924 and 4,880,224,329 after m1); most of that is A's kept scores and the panels.

**The limits of m2**:
- **A was chosen after the F1–F4 results of about 30 configurations were seen**; its F-week values are optimistic by an unknown amount, and V1–V4 are the first weeks it has not been chosen on.
- **The new-article Recall@300 at the locked depth is 5.8% below 1,500's** (Table 43), against 0.64% overall: the depth rule looks only at the overall value.
- **The panels exist for F1–F4 only.** The V weeks need A's models trained for them, and **R12's chain continued for every later week**, because G4 is R12's dot product and stage 2 continued only R6's chain.
- **Every scoring read and scored all 1,500 candidates of a week**, and the depth was a mask. A cascade that scores only the rows at 800 would score fewer rows; that time was not measured.

### 5.4 Stage 3 closed: what each arm, feature group and depth gives

Stage 3 (v2-s3-m0 to m2) is closed with the lock of 2026-12-07. Every value below is Recall@300 pooled by query over F1–F4 (319,512 queries); the costs are computed per F week (training plus scoring, at the machines' list prices).

**Table 46: the arms** (at 1,500 unless a depth is named; m1's Tables 39 and 41, and Table 43 above):

| Arm | Recall@300 | Against the R6 order | Cost per week, USD | Machine |
|---|---|---|---|---|
| RRF (untrained) | 0.26312 | −5.25% | 0.00013 | `c4-highcpu-16` |
| R6 order (untrained) | 0.27770 | — | 0.00002 | `c4-highcpu-16` |
| linear (C1's training, base and G3) | 0.30313 | +9.16% | 0.08960 | T4 |
| COLD-MLP (C1, seed 42, epoch 1; not tuned) | 0.30967 | +11.51% | 0.10091 | T4 |
| LightGBM, the rule's final (binary, 25 trees, base and G3) | 0.31243 | +12.51% | 0.02074 | `c4-highcpu-16` |
| LightGBM, B (A without G4) | 0.31975 | +15.14% | 0.04355 | `c4-highcpu-16` |
| **LightGBM, A** | **0.32309** | **+16.34%** | 0.03965 | `c4-highcpu-16` |
| **A trained again at 800: the lock** | **0.32055** | +15.43% | 0.03317 | `c4-highcpu-16` |

The percentages are derived (each value over 0.27770).
- **A learned pre-ranker adds 9–16%** over the best untrained order.
- **LightGBM is the cheapest learned arm and the best.** The linear model and the COLD-MLP cost 4.3–4.9 times the rule's final configuration per week and 2.3–2.5 times A's (derived), and they score lower.

**Table 47: the feature groups** (LightGBM; m1's Table 38 and the added runs):

| Measured | Recall@300 | Effect |
|---|---|---|
| the base group (30 columns), L1's winner | 0.30952 | — |
| + G1, + G2 (each alone on the base) | 0.31107, 0.31233 | +0.50%, +0.91% (not kept by the rule) |
| + G3 (kept) | 0.31292 | +1.10%, 4 weeks |
| + G4 on base and G3 | 0.31511 | +0.70% (not kept by the rule) |
| G3 out of the rule's final configuration (ablation) | 0.30986 | G3 adds 0.83% |
| G4 on top of base, G1, G2 and G3 (A against B) | 0.32309 against 0.31975 | +1.04%, 4 weeks |

G1 and G2 were not measured on top of the full set: their share of A's gain is not known.

**Table 48: the depth** (Recall@300 and the new-article Recall@300 from each final scoring at 1,500; the retrained value at 800):

| Depth | Union recall | Rule's final: @300 | its new-article | A: @300 | A's new-article | No-history ratio, A |
|---|---|---|---|---|---|---|
| **800** | 0.44874 | 0.31153 (0.31213 trained at 800) | 0.28725 | **0.32103 (0.32055 trained at 800)** | **0.29663** | 0.880 |
| 1,000 | 0.49357 | 0.31187 | 0.29020 | 0.32194 | 0.30022 | 0.853 |
| 1,200 | 0.53142 | 0.31204 | 0.29277 | 0.32235 | 0.30361 | 0.831 |
| 1,500 | 0.57839 | 0.31243 | 0.30107 | 0.32309 | 0.31478 | 0.805 |

- **The extra candidates add little to the first 300.** From 800 to 1,500 the union recall rises by 28.9%, from 0.44874 to 0.57839, but A's Recall@300 rises only 0.64% and the rule's final configuration's 0.29% (derived).
- **The new-article slice is where depth matters**: A's new-article Recall@300 is 5.77% lower at 800 than at 1,500.
- **The cost of depth was measured on the training only.** At 800 the training rows are about 0.53 of those at 1,500, so A's cost per week falls from 0.03965 to 0.03317 USD, and the rule's final configuration's from 0.02074 to 0.01991 (derived: −16% and −4%). Every scoring still read all 1,500 candidates.

**Table 49: the cost of stage 3** (`jobs.csv` of each milestone; computed, not the bill):

| Milestone | Jobs | GPU hours | CPU hours | Computed cost, USD | Planned, USD | Cap, USD |
|---|---|---|---|---|---|---|
| v2-s3-m0: table, samples, baselines, unit times | 15 | 0.344 | 1.309 | 1.3124 | 1.78–3.72 | 5 |
| v2-s3-m1: the search | 32 | 4.770 | 7.579 | 9.9349 | 12.63–18.28 | 27 |
| v2-s3-m2: the lock and the panels | 3 | 0 | 0.537 | 0.4204 | 0.38–0.61 | 2 |
| **stage 3** | **50** | **5.114** | **9.425** | **11.6677** | | **30** |

**The GPU hours went to the arm that was not chosen.** m1's eight jobs on the T4 (the COLD-MLP's and the linear model's runs, their time-only runs and the COLD-MLP's final scoring) ran 4.770 hours and cost 4.0044 USD of m1's 9.9349 (derived from `results/v2_s3_m1/jobs.csv`). The locked arm, LightGBM, ran on the CPU only.

**What stage 4 starts from**:
- **The lock**: `configs/v2/prerank.lock.yaml` (LightGBM, run A at 50 trees, depth 800, the cut of 300).
- **The top-300 panels of F1–F4** in `states/s3m1-search/prerank_search/m2-panels/`, with each kept pair's score and rank.
- **Not done yet**: the models and panels of the V weeks, and R12's chain continued for them (G4). No label of a V or T week has been read in stage 3.
- **The limits of stage 3** are in §8.

## 6. Stage 4: Ranking

Stage 4 ranks each query's top-300 panel and keeps its Top-12 (`docs/proposal.md` §5.10). The ranker is chosen on V1–V4 by MAP@12, pooled by query, among LightGBM, DCNv2 and one blend; none is the main model in advance (the user's decisions of 2026-12-07). The stage's cap is 30 USD, and **no label of a T week is read in stage 4.**

### 6.1 v2-s4-m0: the V weeks' panels, the wide table and samples, the untrained baselines, the unit time

**The design** (phase 1, approved on 2026-12-08 with four answers; `docs/decisions.md`, the entries of 2026-12-08):
- **The configs**: `configs/v2/ranking_columns.yaml` (73 features: F0 64, F1 5, F2 2, F3 2) and `configs/v2/ranking.yaml` (m0's config and the blend's form). Both were committed before the first job.
- **The float sums**: four float-sum columns may differ by one float32 rounding in the two checks. This rule was also set before any job (`float_sums`), and it was never needed.
- **The state and images**: m0 wrote only its new state, `states/s4m0-ranking`. It ran from three images, each tagged after its commit's ci passed:
  - `image-v2-s4-m0` on `a73ae75`: the chain, the check of F4, the V weeks and the pre-ranker's models;
  - `image-v2-s4-m0-2` on `debfccf`: the wide tables;
  - `image-v2-s4-m0-3` on `84344a0`: the panels' report, the labels job and the unit time.

**R12's chain** (on the T4; `chain_r12.csv`):
- It starts from stage 3's model that predicts F4, checked by its record and sha256.
- The locked update ran on F4, V1, V2 and V3 in 19.1–22.8 s each, over 226,185–273,667 new rows. The job ran 121 s.
- Each of V1–V4 now has a model trained only on purchases before its anchor.

**Table 50: the check of the V path on F4** (`check_F4.csv`): the path run on F4 against stage 3's F4 table (restricted to depth ≤ 800) and against the rows the lock reads from stage 3's F4 samples.

| Output | Rows | Columns | Values not bit-equal | Passed |
|---|---|---|---|---|
| the table at depth ≤ 800 | 63,112,037 | 41 | 0 | every column |
| the samples (40 negatives per positive, depth ≤ 800) | 3,336,962 | 44 | 0 | every column |

- **Every value of both outputs equals stage 3's bit for bit.** That includes the two columns whose sources the check computed again (`seq_dot` from R12's vectors, `icf_pair_score` from R4's source) and the four float sums, so no tolerance was used.
- So the V path gives the F weeks' definitions exactly: every pair at 1,500 first, then the rows at depth ≤ 800, then the lock's sampling on the draw over every pair.

**Table 51: the V weeks** (`prerank_generation_V*.csv`, one job per week):

| Week | Queries | Table rows at depth ≤ 800 | Table, s | Sample rows | Samples, s |
|---|---|---|---|---|---|
| V1 | 82,802 | 64,482,704 | 217.7 | 3,496,448 | 57.6 |
| V2 | 74,833 | 58,405,094 | 179.1 | 3,315,558 | 50.0 |
| V3 | 71,094 | 55,831,715 | 177.1 | 2,988,468 | 48.9 |
| V4 | 72,035 | 56,277,680 | 157.8 | 2,804,145 | 48.3 |

- The tables hold 781.3 rows per query (derived: 234,997,193 rows of 300,764 queries).
- Every R6 dot and every R5 dot equals the channel's stored score bit for bit.

**The pre-ranker's models** (`prerank_models_m0-models.csv`):
- **F4's model, trained again by the same code on D4 and F1–F3, has the lock's sha256** (`088a56fc…`): the same rows, parameters, seed and thread count give the same model file.
- The models that predict V1–V4 trained on 13.1–13.5 M rows each, in 21.6–23.1 s, with lambdarank's truncation at 861. Their sha256 are in the table.

**Table 52: the top-300 panels of V1–V4** (`panel_report_m0-panels.csv`; reported only, the lock does not change). The F row is v2-s3-m2's, from its record.

| Weeks | Recall@300 | Union recall at 800 | Retention | New-article Recall@300 | its union | New ratio | No-history Recall@300 | its union | No-history ratio |
|---|---|---|---|---|---|---|---|---|---|
| V1 | 0.31409 | 0.44576 | 0.7046 | 0.28935 | 0.37153 | 1.105 | 0.19814 | 0.33307 | 0.844 |
| V2 | 0.34556 | 0.47054 | 0.7344 | 0.31351 | 0.41918 | 1.018 | 0.24855 | 0.37389 | 0.905 |
| V3 | 0.33031 | 0.45538 | 0.7253 | 0.30095 | 0.40503 | 1.024 | 0.21538 | 0.35069 | 0.847 |
| V4 | 0.33947 | 0.44090 | 0.7700 | 0.38614 | 0.43730 | 1.147 | 0.22384 | 0.31517 | 0.922 |
| **V1–V4 pooled** | **0.33183** | 0.45304 | 0.7325 | 0.32788 | 0.41096 | 1.089 | 0.22133 | 0.34319 | 0.880 |
| F1–F4 pooled (v2-s3-m2) | 0.32055 | 0.44874 | 0.7143 | 0.29715 | 0.40119 | 1.037 | 0.20571 | 0.33109 | 0.870 |

- **Every query of V1–V4 has exactly 300 rows**: 90,229,200 rows of 300,764 queries (derived). Each panel's Recall@300, computed from the written panel and the week's labels, equals the scoring's within 3.1e-16, and the new-article hits are equal (`panel_checks_m0-panels.csv`).
- **The V weeks are the first the pre-ranker was not chosen on.** Pooled, their Recall@300 is 3.52% above F1–F4's (derived), and both gates pass in every V week: the new-article ratio is 1.018–1.147 and the no-history ratio 0.844–0.922.

**Table 53: the ranker's wide table** (`wide_generation_*.csv`, `wide_stats_*.csv`, each week's record; one job per week):

| Week | Rows | Bytes per row | The week's tables, s | The parts, s | True peak, GB | F3 pairs checked against R8 / R10 |
|---|---|---|---|---|---|---|
| F1 | 25,694,400 | 79.6 | 23.5 | 171.1 | 5.11 | 353,582 / 269,562 |
| F2 | 22,798,800 | 80.6 | 22.3 | 151.9 | 5.26 | 359,683 / 258,125 |
| F3 | 23,183,100 | 80.3 | 25.1 | 161.5 | 5.16 | 357,800 / 241,310 |
| F4 | 24,177,300 | 80.2 | 24.8 | 169.7 | 5.24 | 362,229 / 246,810 |
| V1 | 24,840,600 | 80.2 | 23.3 | 165.6 | 4.91 | 361,017 / 239,868 |
| V2 | 22,449,900 | 80.0 | 23.9 | 156.6 | 4.82 | 366,756 / 248,639 |
| V3 | 21,328,200 | 79.9 | 22.4 | 143.5 | 4.95 | 372,112 / 261,904 |
| V4 | 21,610,500 | 80.1 | 23.3 | 146.2 | 4.87 | 374,848 / 241,540 |

- **Size**: 186,082,800 rows of 620,276 queries, 14,908,884,997 bytes, 80.1 bytes per row (derived).
- **Every check passed in every week**:
  - **R6**: the article vectors have norm 1 within 2.4e-7.
  - **No R1 fill-in row**, neither in the frozen R1 file nor in R1 generated again. So `pop_is_fallback` would have been 0 on every R1 row, as phase 1 said, and `pop_bucket_score` equals `pop_score` exactly where R1 returns the pair.
  - **The shared columns**: every column v1's code shares with the pre-ranking table is bit-equal, so the float-sum allowance was never used.
  - **F3**: the pair scores of the first part equal R8's and R10's own output on every pair the channel returns.
- **The new columns' missing share over the eight weeks**:
  - `r8_pair_score` 9.1–10.1%;
  - `r10_pair_score` 54.2–58.0%;
  - `icf_pair_score` 55.3–59.6%;
  - `seq_dot` 6.3–7.1%;
  - `r7_rank` 89.8–93.2%;
  - none for the panel's score and rank;
  - 6.3–7.5% for the five history features (the queries without history).

**The ranker's samples** (`ranker_samples_labels.csv`): one set per panel week, aligned with the wide table's parts.
- Over the eight weeks, 349,464 of 620,276 queries (56.3%, derived) have a positive in their panel, with 645,945 positives.
- The 40-negative reading keeps 26,242,750 rows, and the whole-panel reading 104,839,200.

**Table 54: the untrained baselines on V1–V4** (MAP@12 with every query in the denominator; `baselines_labels.csv`). v1's records are quoted, not run again.

| Order | V1 | V2 | V3 | V4 | **Pooled** | Weekly mean | No-history, pooled | New-article, pooled |
|---|---|---|---|---|---|---|---|---|
| the pre-ranker's order | 0.027212 | 0.028706 | 0.032451 | 0.033210 | **0.030259** | 0.030395 | 0.007519 | 0.023686 |
| the RRF order of the panel | 0.019747 | 0.020499 | 0.023360 | 0.023123 | **0.021597** | 0.021682 | 0.005504 | 0.017811 |
| the upper bound given the panel | 0.316252 | 0.347869 | 0.332617 | 0.341225 | **0.333968** | 0.334491 | 0.222345 | 0.321806 |
| v1's trained ranker, stage 1's record | 0.030112 | 0.031332 | 0.035029 | 0.034850 | **0.032713** | | | |
| v1's trained ranker on the v2 runtime (v2-s1-m1) | 0.030109 | 0.031305 | 0.035184 | 0.034777 | 0.032724 (derived by query count) | | | |

- **The pre-ranker's order is not trained for MAP@12, yet it is only 7.50% below v1's trained ranker** (derived: 0.030259 / 0.032713 − 1) and 40.1% above the RRF order of the same panels (derived).
- **The upper bound is 11.0 times the pre-ranker's order** (derived). It is the MAP@12 the panel allows if every positive in it comes first: the room the ranker has.
- **The slices**: 20,257 queries are without history, and 109,993 queries bought a new article (the slices of `configs/v2/ranking.yaml`).
- **RRF**: the panel's RRF order is 11.2% above v1's own RRF baseline on the v2 runtime (0.019418, derived from `results/v2_s1_m1/s1m1-v1-baseline/metrics.csv` by query count).

**Table 55: the unit time of the LightGBM ranker** (`ranker_timing_V1.csv`, `ranker_timing_memory_V1.csv`; time only, nothing kept):
- **The configuration**: v1's locked hyperparameters (config `ca1a3cdfce49`: lambdarank, rate 0.05, 31 leaves, min_data_in_leaf 500, fractions 0.8, truncation 30), read through the v2 entry.
- **The run**: F0's 64 columns, 13 threads, LightGBM 4.7.0 with `libgomp1 14.2.0-19`, on `c4-highcpu-16`.

| Step | Rows | Seconds |
|---|---|---|
| read F1–F4's wide parts and samples (40 negatives per positive) | 13,428,925 (179,190 queries) | 63.9 |
| the Dataset | | 5.3 |
| train to 100 / 200 / 300 / 500 / 1,000 trees | | 47.7 / 93.2 / 135.6 / 210.6 / 382.8 |
| score V1 at 1,000 trees | 24,840,600 | 138.9 |

- **Training time**: 0.38 s per tree (derived: 382.8 s for 1,000).
- **Against v1's training**: v1's ranker on the same machine trained 500 trees in 142.7–171.9 s on 10.5–10.7 M rows (v2-s1-m1). Here 500 trees take 210.6 s on 1.27 times the rows (derived).
- **Memory**: the true peak was 6.91 GB, with arrays of 3.2 GB.
- **Cost**: one training to 1,000 trees and one V week's scoring cost about 0.128 USD of compute (derived: 590.9 s at 0.7824784 USD per hour); the job ran 634 s, 0.1378 USD.

**Table 56: plan against actual** (`job_plan.csv`, written in phase 1 before any job; `jobs.csv`; computed, not the bill):

| Part | Planned, realistic – worst case, USD | Jobs | Run time, s | Actual, USD |
|---|---|---|---|---|
| R12's chain (T4) | 0.0560–0.1399 | 1 | 121 | 0.0282 |
| the check of F4 | 0.1304–0.2608 | 1 | 363 | 0.0789 |
| the V weeks | 0.4173–0.8346 | 4 | 1,302 | 0.2830 |
| the pre-ranker's models | 0.2087–0.3912 | 1 | 302 | 0.0656 |
| the V panels | 0.1304–0.2608 | 2 (the first stopped in its report) | 454 | 0.0987 |
| the wide table | 1.0433–2.2953 | 9 (wide-F1's first attempt stopped) | 2,511 | 0.5458 |
| the samples and baselines | 0.1043–0.2087 | 1 | 302 | 0.0656 |
| the unit time | 0.1826–0.3652 | 1 | 634 | 0.1378 |
| contingency (worst case only) | 0–0.5738 | the two stopped attempts, in their parts above | | 0.1380 |
| **total** | **2.2730–5.3303** | **20** | **5,989** | **1.3037** |

- **Cost against the plan and the cap**: m0 cost 0.57 of its realistic plan and 0.22 of its cap of 6 USD (derived). Every part came below its realistic estimate.
- **Why lower**: the plan's minutes included about 2 minutes for each job to start, which is not run time. The wide table ran 4–6.5 minutes a week, not the 10 planned: its parts took 144–171 s at about 150 k rows per second (derived from F1), and its week's tables 22–25 s.
- **Two attempts stopped on bugs** that the first run of the new code found:
  - `wide-F1`: the view of stage 3's code named only F4 and the V weeks as F weeks, so it refused F1;
  - the panels' report: `pooled_slices` was given every week's rows for one week.

  Each was fixed, tested, committed and built into a new image after ci, then run again. The second panels job found the four committed panels and read no label again. The two stopped attempts cost 0.1380 USD.
- **Hours and wall clock**: 1.630 CPU hours and 0.034 GPU hours; 1.38 h from the first job's creation to the last end, including two image builds (derived: 14:24:50 to 15:47:28 UTC).
- **The state**: 835 objects and 29,243,595,312 bytes (`v2-state-size`; planned 25–35 GB).

**The labels read in m0**, each recorded first (`label_access_*.csv`):
- **F labels**: F4's for the check's samples; F1–F4's for the ranker's samples.
- **V labels**: V1–V4's for the pre-ranker's samples, the panels' reported recall, the ranker's samples and the baselines.
- **R12's chain** read the purchases of F4 and V1–V3.
- **No T week** was touched.

**The limits of m0**:
- **The baselines are untrained orders.** The upper bound assumes a perfect ranker inside the panel; it is not a target any ranker reaches.
- **The unit time is one training**, of v1's configuration on F0. m1's plan scales it by rows and trees.
- **F3 scores only pairs already in the panel**: `r10_pair_score` is missing for 54–58% of the pairs, and `r8_pair_score` for 9–10%.

### 6.2 v2-s4-m1: the search of the LightGBM ranker

**The design** (phase 1, approved on 2026-12-08 with five answers; `docs/proposal.md` §5.11; `docs/decisions.md`, the entries of v2-s4-m1):
- **The config**: `configs/v2/ranking_search.yaml` was committed before the first job. S2b, the within-query z-scores, was added at the review, also before any result.
- **The runs**: each configuration is trained once for each of V1–V4 on the four weeks before it, and scores every row of the target's panel. The statistic is MAP@12 pooled by query over V1–V4, with every query in the denominator. k* is v1's rule: the smallest reading point within 1% of the curve's best.
- **The rule**: `configs/selection_rule.yaml` unchanged, with the margin max(1%, S0's relative seed spread). The incumbent changes only when a candidate passes.
- **The image and the state**: every job ran from one image, `image-v2-s4-m1` on `98fec08`, tagged after its ci passed, on `c4-highcpu-16` with 13 threads. m1 wrote only its new state, `states/s4m1-lgb` (708 objects, 1,896,277,641 bytes, `v2-state-size`), and read m0's state without writing it.

**Every check passed** (`search_checks_*.csv`, `reader_check_S0-V1.csv`, the jobs' records):
- **The reader check** (in S0-V1): the Dataset built file by file is byte-equal to the one-array Dataset of m0's unit time (13,428,925 rows, sha256 `d5953d5f…`).
- **The pre-ranker's order** of every target equals m0's record within 2.12e-16, in all 68 checks.
- **The final job's sums**: at k*, they equal the runs' records exactly, for both configurations and all four weeks.
- **Memory**: the highest true peak was 17.36 GB (S4-whole, 53.3 M training rows), under the memory line of 25 GB. Every other run peaked at 2.75–6.89 GB.

**Table 57: every run** (`search_sums_*.csv`, `search_timing_*.csv`; MAP@12 at k*, every query in the denominator; the cost per week is the computed cost of one target up to k* (reading, the Dataset, training and scoring), the mean of the four targets).

| Run | What changes | k* | **Pooled** | V1 | V2 | V3 | V4 | No-history | New-article | Cost per week, USD |
|---|---|---|---|---|---|---|---|---|---|---|
| S0-seed42 | the reference: v1's hyperparameters on F0, 40 negatives | 500 | **0.033040** | 0.030523 | 0.031256 | 0.035521 | 0.035337 | 0.007729 | 0.026458 | 0.0712 |
| S0-seed43 | LightGBM seed 43 | 400 | 0.033057 | 0.030318 | 0.031254 | 0.035725 | 0.035446 | 0.008072 | 0.026292 | 0.0624 |
| S0-seed44 | LightGBM seed 44 | 400 | 0.033002 | 0.030384 | 0.031213 | 0.035541 | 0.035366 | 0.008015 | 0.026259 | 0.0620 |
| S1-lr0p1 | rate 0.1 | 200 | 0.032911 | 0.030070 | 0.031328 | 0.035422 | 0.035344 | 0.007771 | 0.025959 | 0.0327 |
| S1-lr0p2 | rate 0.2 | 75 | 0.032652 | 0.029902 | 0.030898 | 0.035092 | 0.035229 | 0.008125 | 0.026556 | 0.0183 |
| S1-lr0p025 | S1's edge step: rate 0.025, 2,000 trees | 800 | 0.033142 | 0.030475 | 0.031274 | 0.035720 | 0.035603 | 0.007934 | 0.026409 | 0.1047 |
| **S2-f1** | **F0+F1** | **400** | **0.033916** | 0.030766 | 0.032526 | 0.036116 | 0.036807 | 0.008344 | 0.027424 | 0.0496 |
| S2-f2 | F0+F2 | 300 | 0.033065 | 0.029909 | 0.031638 | 0.035322 | 0.035948 | 0.007334 | 0.027215 | 0.0487 |
| S2-f3 | F0+F3 | 500 | 0.033246 | 0.030623 | 0.031297 | 0.035789 | 0.035777 | 0.008255 | 0.026605 | 0.0677 |
| S2-f123 | F0+F1+F2+F3 | 500 | 0.033515 | 0.030354 | 0.032135 | 0.035223 | 0.036897 | 0.007455 | 0.028161 | 0.0731 |
| S2b-zscore | S2-f1 with 9 z-score columns added (78) | 400 | 0.034044 | 0.030932 | 0.032574 | 0.036240 | 0.036979 | 0.008392 | 0.027389 | 0.0631 |
| S3-leaves15 | S2-f1 with 15 leaves | 600 | 0.033919 | 0.030792 | 0.032548 | 0.036020 | 0.036862 | 0.008650 | 0.027711 | 0.0682 |
| S3-leaves63 | S2-f1 with 63 leaves | 300 | 0.034110 | 0.031140 | 0.032396 | 0.036050 | 0.037392 | 0.008317 | 0.027694 | 0.0553 |
| S3-mdl125 | S2-f1 with min_data_in_leaf 125 | 400 | 0.033982 | 0.030915 | 0.032396 | 0.036050 | 0.037116 | 0.008510 | 0.027634 | 0.0524 |
| S3-mdl2000 | S2-f1 with min_data_in_leaf 2,000 | 500 | 0.034115 | 0.030921 | 0.032662 | 0.036221 | 0.037218 | 0.008664 | 0.027935 | 0.0676 |
| S4-neg80 | S2-f1 with 80 negatives | 300 | 0.033937 | 0.030663 | 0.032267 | 0.036369 | 0.037033 | 0.008211 | 0.027934 | 0.0783 |
| S4-whole | S2-f1 on the whole panel | 500 | 0.033439 | 0.030277 | 0.031576 | 0.035605 | 0.036872 | 0.004425 | 0.028873 | 0.1842 |
| S5-combined | S2-f1 with 0.025 and 2,000 trees, F3, the z-scores (82 columns), 15 leaves, min_data_in_leaf 2,000 | 1,200 | 0.033984 | 0.030812 | 0.032610 | 0.036162 | 0.036907 | 0.008598 | 0.027305 | 0.1520 |

**Table 58: the decisions** (`search_decisions_final.csv`; the margin is max(1%, 0.166%) = 1% of the incumbent's pooled value; "weeks" counts the weeks the candidate is above it).

| Stage | Candidate | Against | Difference | Weeks | Outcome |
|---|---|---|---|---|---|
| S0 | seeds 43 and 44 | S0-seed42@500 | +0.05%, −0.11% | 2, 2 | the relative seed spread is 0.001660 (derived: (0.033057 − 0.033002) / 0.033040), so the margin is 1% |
| S1 | lr0p1@200, lr0p2@75 | S0-seed42@500 | −0.39%, −1.17% | 2, 0 | not adopted: 0.05 stays |
| S1 edge | lr0p025@800 | S0-seed42@500 | +0.31% | 3 | not adopted: below the margin |
| S2 | **f1@400** | S0-seed42@500 | **+2.65%** | **4** | **adopted** |
| S2 | f2@300, f3@500, f123@500 | S0-seed42@500 | +0.08%, +0.62%, +1.44% | 2, 4, 2 | not adopted (f123 is better in only 2 weeks) |
| S2b | zscore@400 | S2-f1@400 | +0.38% | 4 | not adopted: below the margin |
| S3 | leaves15@600, leaves63@300, mdl125@400, mdl2000@500 | S2-f1@400 | +0.01%, +0.57%, +0.20%, +0.59% | 3, 2, 2, 4 | not adopted; the centre stays, so no edge step |
| S4 | neg80@300, whole@500 | S2-f1@400 | +0.06%, −1.40% | 2, 1 | not adopted: 40 negatives stay |
| S5 | combined@1200 | S2-f1@400 | +0.20% | 4 | not adopted: below the margin |

- **The selected configuration is S2-f1 at 400 trees**: v1's hyperparameters (rate 0.05, 31 leaves, min_data_in_leaf 500, 40 negatives, the raw reader) on F0+F1, 69 columns. It is reported, not locked; the lock is m3's.
- **Seven runs are above S2-f1 in pooled value**, by 0.01–0.59%, none by the margin: S2b, the four arms of S3, 80 negatives and the combined run.
- **Only F1 passes.** F1 adds R7's rank and score, `item_momentum_3d`, `icf_pair_score` and `seq_dot` to v1's features. It is +2.65% and above the reference in all four weeks.
- **F2 adds almost nothing on F0** (+0.08%): the pre-ranker's score and rank. All three groups together are +1.44%, 1.18% below F1 alone (derived: 0.033515 / 0.033916 − 1).
- **No extension was needed**: no run the rule would have made the incumbent had its k* at its last point. The rule's k* lay at 300–600 of 1,000 trees at rate 0.05, and at 800 and 1,200 of 2,000 at 0.025.
- **The capacity surface is flat**: the four arms of S3's cross lie within +0.01% to +0.59% of the centre, none passes, and no edge step runs.
- **Five values reached rule D4** (each above its stage's incumbent in at least 3 weeks without passing): the rate 0.025, F3, the z-scores, 15 leaves and min_data_in_leaf 2,000. Together they are +0.20%, less than min_data_in_leaf 2,000 alone (+0.59%) or the z-scores alone (+0.38%). The small gains do not add up.
- **The whole panel lowers the customers without history by 47.0%** (0.004425 against 0.008344, derived) and raises the new articles by 5.3% (0.028873 against 0.027424, derived). Overall it is −1.40%.

**Table 59: the selected configuration against the reference, the pre-ranker's order and v1** (`final_comparison_final.csv`, from the final job's scores at k*; MAP@12, every query in the denominator; v1 is v1's trained ranker on the v2 runtime, v2-s1-m1, which has no slice values).

| Slice | Queries | **S2-f1@400** | Reference S0-seed42@500 | The pre-ranker's order | v1 on the v2 runtime |
|---|---|---|---|---|---|
| all, V1 | 82,802 | 0.030766 | 0.030523 | 0.027212 | 0.030109 |
| all, V2 | 74,833 | 0.032526 | 0.031256 | 0.028706 | 0.031305 |
| all, V3 | 71,094 | 0.036116 | 0.035521 | 0.032451 | 0.035184 |
| all, V4 | 72,035 | 0.036807 | 0.035337 | 0.033210 | 0.034777 |
| **all, pooled** | **300,764** | **0.033916** | 0.033040 | 0.030259 | 0.032724 |
| no history, pooled | 20,257 | 0.008344 | 0.007729 | 0.007519 | |
| new article, pooled | 109,993 | 0.027424 | 0.026458 | 0.023686 | |

- **Against v1's trained ranker on the v2 runtime: +3.64%** (derived: 0.033916 / 0.032724 − 1), above it in all four weeks. Against v1's stage-1 record (0.032713) it is +3.68% (derived).
- **Against the pre-ranker's order of the same panels: +12.09%** (derived), above it in every week and both slices.
- **The weekly mean** is 0.034054, against 0.033159 for the reference (derived).
- **The upper bound**: the selected configuration reaches 10.2% of the panel's upper bound, 0.333968 (derived; §6.1, Table 54).
- **The slices**: the reference beats S2-f1 on the customers without history in V1 and V3, and on the new articles in V2. Pooled, S2-f1 is higher on both: +7.96% without history and +3.65% on the new articles (derived).

**Table 60: the gain importance by group** (`final_importance_final.csv`; the total gain of the trees up to k* summed over V1–V4's models, as a share; F0's columns by v1's groups of `configs/features.yaml`).

| Group | Columns | Reference S0-seed42@500 | S2-f1@400 |
|---|---|---|---|
| F0-A: recall source | 11 | 34.1% | 31.3% |
| F0-B: dense scores | 7 | 7.3% | 4.2% |
| F0-C: article | 17 | 29.4% | 24.4% |
| F0-D: customer | 8 | 6.1% | 5.7% |
| F0-E: customer × article | 21 | 23.1% | 22.3% |
| F1 | 5 | | 12.2% |

- **The largest columns of S2-f1**: `rrf_score` (16.6%), `ui_days_since_pcode` (9.6%), `best_rank` (7.1%), `product_type_no` (6.3%), `tt_rank` (5.6%), `seq_dot` (5.6%) and `item_momentum_3d` (4.8%).
- **F1's other columns**: `icf_pair_score` 1.5%, R7's score 0.2% and rank 0.1%.
- **F0-B, the dense scores**, falls from 7.3% to 4.2% when F1's dot product `seq_dot` (5.6%) is added.

**The kept scores** (for m3's blend): the float64 score of every row of the V1–V4 panels, for the reference at 500 trees and for S2-f1 at 400. They are in `ranking_search/final-reference/` and `final-final/` of m1's state, one part per wide part, each part's sha256 in its record.

**The speed** (`search_timing_*.csv`; the mean of the four targets):
- **Training at rate 0.05 on 13.3 M rows**: 0.31–0.42 s per tree. S0 ran at 0.35 s, against m0's 0.38 for the same configuration. The time per tree does not follow the number of columns: S2-f2 (66 columns) took 0.385 s and S2-f1 (69) 0.314 s.
- **The negatives**: 80 negatives per positive (24.6 M rows) took 0.73 s per tree, and the whole panel (53.3 M rows) 1.39 s. That is 2.34 and 4.43 times S2-f1's 0.314 s, on 1.85 and 4.02 times the rows (derived).
- **Scoring**: a V week's 22.6 M rows took about 0.08 s per tree, against the plan's 0.126.
- **The z-scores**: computing them over the panel's rows raised the Dataset step from 16.0 s to 43.4 s.

**Table 61: plan against actual** (`job_plan.csv`, written in phase 1 before any job; `jobs.csv`; computed, not the bill). The plan's realistic path assumed that 0.05 stays (with its edge step), that one feature group is adopted, that S3 keeps its centre, that 40 negatives stay, and that one S5 run happens. The search took that path, with F1 adopted instead of the assumed F2.

| Stage | Planned, realistic – worst case, USD | Jobs | Run time, s | Actual, USD |
|---|---|---|---|---|
| S0 (four target jobs, three seeds each) | 1.5365–1.9206 | 4 | 5,960 | 1.2954 |
| S1 with its edge step | 1.6139–2.0174 | 3 | 5,930 | 1.2889 |
| S2 | 2.3930–4.0836 | 4 | 8,651 | 1.8803 |
| S2b | 0.6299–1.1602 | 1 | 2,177 | 0.4732 |
| S3 | 2.3935–4.6657 | 4 | 8,642 | 1.8784 |
| S4 | 2.5617–5.3650 | 2 | 9,976 | 2.1683 |
| S5 | 0.5881–5.8960 | 1 | 4,298 | 0.9342 |
| the final job | 0.1955–0.8807 | 1 | 817 | 0.1776 |
| the conditional runs (the reference's extension, S3's edge, a winner's extension) | 0–7.4600 | 0 | | 0 |
| contingency (worst case only) | 0–1.1439 | 0 | | 0 |
| **total** | **11.9121–34.5931** | **20** | **46,451** | **10.0964** |

- **Cost against the plan and the cap**: m1 cost 0.85 of its realistic plan and 0.67 of its cap of 15 USD (derived).
- **Every stage but S5 came below its realistic estimate.** S5 ran at rate 0.025 with 2,000 trees, where the plan's realistic path had assumed 0.05 and 1,000.
- **Rule E**: it was checked after S0 and after every stage's decision (`plan_checks.csv`). The realistic cost of what was left stayed below what the cap had left at every check, so phase 2 never stopped. At the last check, after S5, 9.9188 USD was spent and the final job (0.134 USD) remained.
- **Why lower**:
  - the plan's minutes held about 2 minutes for each job to start, which is not run time;
  - scoring ran at 0.08 s per tree, not 0.126;
  - S0 trained at 0.35 s per tree, not m0's 0.38.
- **S5 against its recomputed estimate**: 4,298 s against 65.1 minutes (3,906 s), 10% above it. The plan's worst case for S5 (452 minutes: the whole panel with 63 leaves) did not arise.
- **Hours and wall clock**: 12.903 CPU hours and no GPU hour. The wall clock is 8.95 h from the first job's creation to the last end (derived: 06:06:37 to 15:03:40 UTC on 2026-12-08). Up to 3 jobs ran side by side.

**The labels read in m1**, each recorded first (`label_access_*.csv`):
- **V labels only**: 68 reads, 17 of each of V1–V4 (one per run part and target, and the final job's four), with the purpose of m1's evaluation.
- **No F label** was read again: the samples are m0's. **No T week** was touched.

**Table 62: the curves at equal reading points** (added on 2026-12-09, from the advisor's note: the user's task of v2-s4-m2, B; `search_sums_*.csv`). The table gives each run's pooled MAP@12 at the reading points it shares with the runs at rate 0.05, and its curve's maximum. Runs at other rates read at other points: 0.1 every 50, 0.2 every 25, and 0.025 and S5 every 200. The last two columns are derived.

| Run | 200 | 300 | 400 | 500 | 600 | 800 | 1,000 | Maximum (trees) | Maximum against S2-f1's | k* against S2-f1 at the same trees |
|---|---|---|---|---|---|---|---|---|---|---|
| S0-seed42 | 0.032377 | 0.032767 | 0.032963 | 0.033040 | 0.033178 | 0.033230 | 0.033301 | 0.033301 (1,000) | −2.70% | −3.20% |
| S0-seed43 | 0.032456 | 0.032840 | 0.033057 | 0.033172 | 0.033201 | 0.033359 | 0.033347 | 0.033365 (900) | −2.52% | −2.53% |
| S0-seed44 | 0.032420 | 0.032828 | 0.033002 | 0.033062 | 0.033163 | 0.033194 | 0.033197 | 0.033197 (1,000) | −3.01% | −2.69% |
| S1-lr0p1 | 0.032911 | 0.033077 | 0.033099 | 0.033181 |  |  |  | 0.033181 (500) | −3.06% | −1.25% |
| S1-lr0p2 | 0.032898 |  |  |  |  |  |  | 0.032898 (200) | −3.88% | no equal reading |
| S1-lr0p025 | 0.031504 |  | 0.032491 |  | 0.032896 | 0.033142 | 0.033268 | 0.033418 (2,000) | −2.36% | −3.13% |
| **S2-f1** | 0.033328 | 0.033715 | 0.033916 | 0.034132 | 0.034208 | 0.034214 | 0.034213 | 0.034226 (900) | – | – |
| S2-f2 | 0.032822 | 0.033065 | 0.033238 | 0.033363 | 0.033328 | 0.033372 | 0.033389 | 0.033389 (1,000) | −2.45% | −1.93% |
| S2-f3 | 0.032456 | 0.032902 | 0.033108 | 0.033246 | 0.033352 | 0.033450 | 0.033456 | 0.033456 (1,000) | −2.25% | −2.59% |
| S2-f123 | 0.032927 | 0.033208 | 0.033402 | 0.033515 | 0.033512 | 0.033696 | 0.033747 | 0.033747 (1,000) | −1.40% | −1.81% |
| S2b-zscore | 0.033391 | 0.033793 | 0.034044 | 0.034174 | 0.034273 | 0.034298 | 0.034350 | 0.034359 (900) | +0.39% | +0.38% |
| S3-leaves15 | 0.032841 | 0.033304 | 0.033548 | 0.033779 | 0.033919 | 0.034083 | 0.034196 | 0.034196 (1,000) | −0.09% | −0.85% |
| S3-leaves63 | 0.033726 | 0.034110 | 0.034226 | 0.034242 | 0.034290 | 0.034232 | 0.034186 | 0.034290 (600) | +0.19% | +1.17% |
| S3-mdl125 | 0.033358 | 0.033785 | 0.033982 | 0.034092 | 0.034142 | 0.034242 | 0.034300 | 0.034300 (1,000) | +0.21% | +0.20% |
| S3-mdl2000 | 0.033287 | 0.033747 | 0.033978 | 0.034115 | 0.034229 | 0.034328 | 0.034364 | 0.034374 (900) | +0.43% | −0.05% |
| S4-neg80 | 0.033498 | 0.033937 | 0.034068 | 0.034142 | 0.034195 | 0.034188 | 0.034188 | 0.034246 (900) | +0.06% | +0.66% |
| S4-whole | 0.032444 | 0.033034 | 0.033220 | 0.033439 | 0.033550 | 0.033611 | 0.033638 | 0.033638 (1,000) | −1.72% | −2.03% |
| S5-combined | 0.031885 |  | 0.032898 |  | 0.033440 | 0.033722 | 0.033900 | 0.034264 (2,000) | +0.11% | no equal reading |

- **At a run's own k*, the configuration and the reading point both change.** min_data_in_leaf 2,000 is "+0.59%" in Table 58 because it is read at 500 trees and S2-f1 at 400. At 500 trees the two are 0.034115 and 0.034132.
- **At equal trees, the seven runs above S2-f1 lie −0.85% to +1.17% from it**, so they do not all coincide with it. 63 leaves rises fastest and is +1.17% at 300 trees, then flat. S2b is +0.38% at the same 400 trees.
- **At the maxima, the surface around S2-f1 is flat.** Every run on F0+F1 except the whole panel has its maximum within −0.09% to +0.43% of S2-f1's (0.034226 at 900 trees). The whole panel is −1.72%, and the four groups together −1.40%. The runs without F1 lie 2.25–3.88% below.
- **The combined run agrees with the flat surface**: it is +0.20% at its k* and +0.11% at its maximum.
- **S2-f1 at 600 trees**: 0.034208, 0.86% above its rule reading at 400, higher in all four weeks. The user reads it at 600 at the lock (m3; `docs/decisions.md`, 2026-12-09), a choice made after m1's results. The like-for-like comparison with v1 stays +3.64%, both read by v1's rule. At 600 trees it is +4.54% (derived), which is not like-for-like.

**The limits of m1**:
- **The values are on the weeks they were selected on.** S2-f1 was selected among 18 runs on V1–V4, so its value is optimistic in the way §8 describes for R6. Its value on other weeks is first seen at the final test.
- **The seed spread was measured on the reference only** (0.166%, three seeds). The selected configuration's own spread is measured in m3 (the user's decision 4).
- **Changes between the seed spread and the margin are neither selected nor shown to be noise.** S2b, S3-leaves63, S3-mdl2000 and the combined run lie 0.20–0.59% above the incumbent, below the 1% margin.
- **S2b tested the z-scores of F0's and F1's continuous scores only.** `prerank_score`, the user's example of the drift, is in F2, which S2 did not adopt, so its z-score was not tested.
- **The whole panel** was tried at v1's other hyperparameters only, and it costs 3.7 times the run at 40 negatives (derived from the cost per week: 0.1842 / 0.0496).

### 6.3 v2-s4-m2: DCNv2, phase A (the port, the unit times, three seeds, the gate report)

**The design** (phase 1, approved on 2026-12-09 with four answers; `docs/proposal.md` §5.12; `docs/decisions.md`, the entries of v2-s4-m2):
- **The config**: `configs/v2/ranking_dcnv2.yaml`, committed before the first job.
- **The model**: the reference repository's DCNv2 (commit `1de8da3`): three cross layers of rank 32, a deep branch of 256 and 128, dropout 0.15. It trains 5 epochs with AdamW at 0.001 and a cosine stepped per epoch, on batches of 4,096 rows of whole queries shuffled every epoch, with the listwise weight 0.7.
- **The inputs**: the LightGBM arm's, so the two arms differ in the model only. That is S2-f1's 69 columns (63 numeric, each standardised with the training rows' moments and given a missing flag; 6 article codes embedded in 8 dimensions: 174 inputs), m0's samples at 40 negatives, and m1's windows.
- **The device**: DCNv2 trains and scores on the T4 (`n1-standard-8`, 5 threads). One CPU epoch was measured for speed (`c4-highcpu-16`, 13 threads).
- **Nothing is selected in phase A.**
- **The images and the state**:
  - `image-v2-s4-m2` on `d005e02` ran every job but the gate;
  - `image-v2-s4-m2-2` on `c13be0c` ran the gate, with its check corrected (below);
  - both were tagged after their commit's ci passed;
  - m2 wrote only its new state, `states/s4m2-dcn` (440 objects, 2,266,551,237 bytes), and read m0's and m1's states without writing them.

**Every check passed** (`dcn_checks_*.csv`):
- **The pre-ranker's order** of every target equals m0's record within 2.12e-16, in every job that read labels.
- **Every query of the week** was measured at every epoch.
- **No article code** is outside its vocabulary, in all 13 trainings' inputs.
- **lgb600's sums at 600 trees equal m1's record of S2-f1 exactly**, in all three slices of every week.
- **The gate measured each arm again** from its kept scores and found the record's sums, the queries exactly and the sums within 2e-16.
- **Memory**: the highest true peak was 7.54 GB (ref-V1), under the T4 machine's memory line of 24 GB. The GPU's peak was 0.14 GB of 16.

**The gate's first attempt stopped on its own check**:
- **What happened**: it compared the sums from the kept scores with the records exactly, and ref-seed43's sum of V2 differed by 2.4e-16 (relative).
- **Why**: `hmrec.ranking.baselines.ap_sum` adds the per-query values in the order polars' `group_by` returns them, and that order is not fixed. Two measurements of the same scores can therefore differ in the last bits.
- **The fix**: the check now compares the queries exactly and each sum within the config's tolerance of a second measurement (1e-9 relative, the pre-ranker check's). It was tested, committed (`c13be0c`) and built into a new image after ci; the gate then passed.
- **The cost**: the stopped attempt wrote only its label-read records (V1 and V2) and cost 0.0197 USD.

**Table 63: the unit times** (`dcn_timing_unit-*.csv`, `dcn_memory_unit-*.csv`; V1 from F1–F4, seed 42: 13,428,925 training rows in 179,190 queries).

| Step | `unit-gpu` (T4, 5 threads) | `unit-cpu` (`c4-highcpu-16`, 13 threads) |
|---|---|---|
| copy the inputs to the local disk (9,934,382,066 bytes) | 336.9 s (29.5 MB/s) | 93.3 s (106.5 MB/s) |
| the index and the inputs (moments, transform, arrays) | 1.6 s + 77.8 s | 0.5 s + 44.9 s |
| one epoch (3,333–3,334 batches) | 32.7–33.5 s; 5 epochs 165.3 s | 86.1 s |
| scoring one model | V1's 24,840,600 rows: 9.7 s (read 12.0 s and transform 36.3 s once for every model) | one part's 1,500,000 rows: 1.3 s |
| measuring | 15.7 s for 5 models | none (no label read) |
| the process's true peak; the GPU's peak | 7.45 GB; 0.14 GB | 6.20 GB |
| the job | 817 s, 0.1905 USD | 273 s, 0.0593 USD |

- **The model has 116,061 parameters**, as derived from the vocabularies in phase 1 (113,741 dense, 2,320 in the embeddings).
- **The T4 trains an epoch 2.6 times as fast as 13 CPU threads** (derived: 86.1 / 33.5 s).
- **The copy is the T4 machine's slowest step**: 29.5–77.6 MB/s in m2's T4 jobs against 106.5 MB/s on the CPU's machine.
- **The plan check after the unit parts** (`plan_checks.csv`): 0.2499 USD spent, 7.7501 left, 1.3798 realistic left. The ref parts ran.

**The ref parts** ran all four side by side on the T4, started within 26 s of one another (18:09:10–18:09:36 UTC). No quota stopped them. Each trained three seeds on one prepared input in 1,027–1,150 s:
- the shared steps took 243–318 s (the copy 125–190 s);
- a seed's 5 epochs and 5 scorings took 203–226 s;
- the measuring took 34–42 s, and the rest (the labels, the files, the start) 113–129 s.

**Table 64: DCNv2 after each epoch, and the other arms** (MAP@12 with every query in the denominator, pooled over V1–V4 by query; `dcn_sums_ref-V*.csv`, `dcn_sums_lgb600.csv`, `results/v2_s4_m1/search_sums_*.csv`, `results/v2_s4_m0/baselines_labels.csv`). The cosine spans the 5 epochs, so a reading after epoch k is not a training of k epochs. The arm's value is the one after epoch 5.

| | Pooled | V1 | V2 | V3 | V4 | No-history | New-article |
|---|---|---|---|---|---|---|---|
| DCNv2 seed 42, epoch 1 | 0.033412 | 0.030547 | 0.032562 | 0.034692 | 0.036323 | 0.008946 | 0.027326 |
| DCNv2 seed 42, epoch 2 | 0.033175 | 0.030543 | 0.031712 | 0.034120 | 0.036789 | 0.007819 | 0.028055 |
| DCNv2 seed 42, epoch 3 | 0.033733 | 0.030368 | 0.031934 | 0.035796 | 0.037434 | 0.008141 | 0.029730 |
| DCNv2 seed 42, epoch 4 | 0.033338 | 0.030483 | 0.031293 | 0.034990 | 0.037111 | 0.007706 | 0.029665 |
| **DCNv2 seed 42, epoch 5** | **0.033200** | 0.030674 | 0.030951 | 0.034659 | 0.037000 | 0.007594 | 0.029376 |
| DCNv2 seed 43, epoch 1 | 0.033429 | 0.030578 | 0.032377 | 0.035593 | 0.035666 | 0.007894 | 0.027660 |
| DCNv2 seed 43, epoch 2 | 0.033213 | 0.030557 | 0.031908 | 0.034683 | 0.036171 | 0.007752 | 0.028337 |
| DCNv2 seed 43, epoch 3 | 0.033418 | 0.030807 | 0.031703 | 0.035667 | 0.035982 | 0.008322 | 0.026529 |
| DCNv2 seed 43, epoch 4 | 0.033099 | 0.030413 | 0.031819 | 0.034706 | 0.035930 | 0.007837 | 0.026276 |
| **DCNv2 seed 43, epoch 5** | **0.032838** | 0.030643 | 0.031562 | 0.034417 | 0.035128 | 0.007839 | 0.026945 |
| DCNv2 seed 44, epoch 1 | 0.033088 | 0.030610 | 0.031596 | 0.034837 | 0.035763 | 0.008036 | 0.025878 |
| DCNv2 seed 44, epoch 2 | 0.033019 | 0.030793 | 0.031104 | 0.034693 | 0.035915 | 0.007722 | 0.026333 |
| DCNv2 seed 44, epoch 3 | 0.033012 | 0.030955 | 0.030537 | 0.035201 | 0.035787 | 0.007951 | 0.026709 |
| DCNv2 seed 44, epoch 4 | 0.032724 | 0.030686 | 0.030530 | 0.034321 | 0.035768 | 0.007663 | 0.026039 |
| **DCNv2 seed 44, epoch 5** | **0.032594** | 0.030799 | 0.030344 | 0.033992 | 0.035613 | 0.007871 | 0.026829 |
| S2-f1 at 400 trees (m1's rule) | 0.033916 | 0.030766 | 0.032526 | 0.036116 | 0.036807 | 0.008344 | 0.027424 |
| S2-f1 at 600 trees (lgb600) | 0.034208 | 0.031074 | 0.032747 | 0.036343 | 0.037220 | 0.008437 | 0.027787 |
| m1's reference S0-seed42 at 500 trees | 0.033040 | 0.030523 | 0.031256 | 0.035521 | 0.035337 | 0.007729 | 0.026458 |
| v1 on the v2 runtime (v2-s1-m1) | 0.032724 | 0.030109 | 0.031305 | 0.035184 | 0.034777 | | |
| the pre-ranker's order | 0.030259 | 0.027212 | 0.028706 | 0.032451 | 0.033210 | 0.007519 | 0.023686 |

**The differences after epoch 5** (relative, derived: pooled, then V1, V2, V3, V4):

| DCNv2 against | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| S2-f1 at 600 trees | −2.95%: −1.29, −5.48, −4.63, −0.59 | −4.00%: −1.39, −3.62, −5.30, −5.62 | −4.72%: −0.89, −7.34, −6.47, −4.32 |
| S2-f1 at 400 trees | −2.11%: −0.30, −4.84, −4.03, +0.52 | −3.18%: −0.40, −2.96, −4.70, −4.56 | −3.90%: +0.11, −6.71, −5.88, −3.24 |
| m1's reference | +0.49%: +0.49, −0.98, −2.43, +4.71 | −0.61%: +0.39, +0.98, −3.11, −0.59 | −1.35%: +0.90, −2.92, −4.30, +0.78 |
| v1 on the v2 runtime | +1.45%: +1.88, −1.13, −1.49, +6.39 | +0.35%: +1.77, +0.82, −2.18, +1.01 | −0.40%: +2.29, −3.07, −3.39, +2.40 |
| the pre-ranker's order | +9.72%: +12.72, +7.82, +6.80, +11.41 | +8.52%: +12.61, +9.95, +6.06, +5.77 | +7.72%: +13.18, +5.71, +4.75, +7.24 |

- **DCNv2 at the reference settings is 2.95–4.72% below S2-f1 at 600 trees**, in every week. Against S2-f1 at 400 two weeks are above (seed 42's V4 +0.52%, seed 44's V1 +0.11%). It is within ±1.5% of v1's trained ranker and m1's reference, and 7.7–9.7% above the pre-ranker's order.
- **The seed spread after epoch 5 is 0.000606, 1.83% of seed 42's value** (derived: 0.033200 − 0.032594). That is 11 times the LightGBM reference's 0.166%.
- **The value falls with the epochs while the training loss keeps falling.**
  - The mean of the three seeds is 0.033310, 0.033136, 0.033388, 0.033053 and 0.032877 after epochs 1–5 (derived), lowest after the last.
  - Seed 42's mean batch loss falls from 2.7272 to 2.6715 over the five epochs on V1 (`dcn_timing_ref-V1.csv`).
  - Since each reading belongs to one 5-epoch cosine, this does not show what a shorter training gives. It is phase B's question.
- **The slices**: seed 42 is 5.7% above S2-f1 at 600 trees on the new articles (0.029376 against 0.027787, derived); seeds 43 and 44 are 3.0% and 3.4% below. On the customers without history all three are 6.7–10.0% below (derived).
- **The same-seed repeat** (`unit-gpu` against ref-V1's seed 42, two trainings with one seed on two T4 machines):
  - their mean batch losses are equal at every epoch to every digit recorded, and so are their MAP@12 sums on V1 after every epoch;
  - their kept score files differ (sha256 in `dcn_models_*.csv`), so the scores are not bit-identical.

  On the T4 the seed spread is the larger source of variation by far.

**The cost per week of one model** (m1's convention: one target's training and scoring for one seed, with the shared steps in full; `dcn_timing_ref-V*.csv`):
- DCNv2: 0.0753 USD after epoch 1 and 0.1150–0.1154 after epoch 5. The copy alone is 125–190 s of it.
- S2-f1: 0.0496 at 400 trees and 0.0649 at 600 (m1).
- So one DCNv2 model costs 1.77 times S2-f1 at 600 trees (derived: 0.1150 / 0.0649).

**Table 65: the preliminary blend** (`dcn_sums_gate.csv`, `dcn_overlap_gate.csv`). It is `configs/v2/ranking.yaml`'s form: 0.5 times each arm's within-query z-score over the panel's rows, ties by `article_idx`, with S2-f1 at 600 trees and DCNv2 after epoch 5, one blend per seed. **It is preliminary and selects nothing**; m3's blend is made from the selected configurations.

| Blend of S2-f1 at 600 with | Pooled | V1 | V2 | V3 | V4 | No-history | New-article | Against S2-f1 at 600, pooled |
|---|---|---|---|---|---|---|---|---|
| DCNv2 seed 42 | 0.034745 | 0.031498 | 0.033244 | 0.036555 | 0.038252 | 0.008596 | 0.028675 | +1.57% |
| DCNv2 seed 43 | 0.034635 | 0.031743 | 0.033498 | 0.036526 | 0.037275 | 0.008438 | 0.027675 | +1.25% |
| DCNv2 seed 44 | 0.034517 | 0.031702 | 0.033144 | 0.036534 | 0.037191 | 0.008657 | 0.027461 | +0.91% |

- **Against the better single arm of each week** (S2-f1 at 600 in every week):
  - seed 42: +0.000423, +0.000497, +0.000213, +0.001032 (V1–V4);
  - seed 43: +0.000668, +0.000751, +0.000183, +0.000055;
  - seed 44: +0.000627, +0.000397, +0.000191, −0.000029.

  So the blend is above in all four weeks with seeds 42 and 43, and in three with seed 44.
- **The two arms' Top-12 share 7.81–7.89 articles a query** on average (65–66%, derived from the overlap sums over 300,764 queries). Only 0.27–0.30% of queries get the same twelve articles from both.
- **DCNv2 alone is below LightGBM, yet the blend is above it**: the two arms rank differently enough that their average helps. Read by the rule (at least 1% and better in 3 of 4 weeks), two of the three seeds' blends would pass against S2-f1 at 600. The rule is m3's, on the selected configurations, and this is not that comparison.

**Table 66: a proposed grid for phase B** (a proposal only: nothing of it is committed or run).
- **The design**: each candidate is trained with 3 seeds (the spread is 1.83%) and compared by its mean of three after its last epoch.
- **The costs** come from the measured rates: about 400 s a target job for the shared steps, and 45 s a seed and epoch (training 33, scoring 9.6, measuring 2.5).
- **One job per target** holds all candidates of a stage.
- **The worst case**: a copy as slow as unit-gpu's (600 s fixed), epochs 1.25 times slower, then 1.25 times the whole.

| Stage | Candidates | Minutes a target job | Realistic, USD | Worst, USD |
|---|---|---|---|---|
| B1: the epochs, 1, 3 and 8 (each its own cosine) | 3 x 3 seeds | 33.9 | 1.90 | 3.08 |
| B2: the learning rate, 0.0005 and 0.002 | 2 x 3 seeds | 29.3 | 1.64 | 2.68 |
| B3: the listwise weight, 0.5 and 1.0 | 2 x 3 seeds | 29.3 | 1.64 | 2.68 |
| B4: the capacity, cross rank 64; deep 512 and 256 (1.15 and 1.3 times an epoch, assumed) | 2 x 3 seeds | 34.4 | 1.93 | 3.13 |
| A1: without the cross layers (0.8 times an epoch, assumed) | 1 x 3 seeds | 15.8 | 0.88 | 1.49 |
| A2: an item ID embedding (new code; 1.1 times an epoch, assumed) | 1 x 3 seeds | 19.1 | 1.07 | 1.79 |
| A3: attention over the recent purchases (a new input path from the history before the anchor; 2 times an epoch, assumed) | 1 x 3 seeds | 29.3 | 1.64 | 2.68 |
| C: the combined run | 1 x 3 seeds | 18.0 | 1.01 | 1.69 |
| **total** | | | **11.71** | **19.21** |

- **A compact grid**: B1 with 1 and 3 epochs, B2 with 0.0005, A1 and C. It costs 3.78 USD realistic and 6.36 worst.
  - Its order follows what phase A shows: the value falls over the 5 epochs, so fewer epochs and a lower rate come first.
  - It also asks whether the cross layers matter at all.
- **The budget**: stage 4 has spent 12.8026 USD of its 30 (derived: m0 1.3037, m1 10.0964, m2's phase A 1.4025). m3's work comes after phase B: the two diagnostic runs, the seed spreads, the blend and the lock.

**Table 67: plan against actual** (`job_plan.csv`, written in phase 1 before any job; `jobs.csv`; computed, not the bill).

| Part | Planned, realistic – worst case, USD | Jobs | Run time, s | Actual, USD |
|---|---|---|---|---|
| unit-gpu | 0.1411–0.3979 | 1 | 817 | 0.1905 |
| unit-cpu | 0.0872–0.3143 | 1 | 273 | 0.0593 |
| lgb600 | 0.1185–0.1777 | 1 | 453 | 0.0984 |
| ref-V1 … ref-V4 | 0.9561–2.9324 | 4 | 4,321 | 1.0073 |
| gate | 0.0696–0.1739 | 2 (the first stopped on its check) | 214 | 0.0464 |
| contingency (worst case only) | 0–0.7331 | the stopped gate, in its part above | | 0.0197 |
| **total** | **1.3725–4.7293** | **9** | **6,078** | **1.4025** |

- **Cost against the plan and the cap**: phase A cost 1.02 of its realistic plan and 0.18 of its cap of 8 USD (derived).
- **Where the plan was off**:
  - The T4's epoch was as planned (33 s against 32). Scoring took 9.7 s a model against 7.5 planned.
  - The copy was slower than planned: 29.5–77.6 MB/s against 96 MB/s. That made unit-gpu 0.05 USD dearer and the ref parts 0.05 USD dearer than their realistic rows.
  - lgb600 ran 453 s against 545 planned, and the gate 123 s against 320.
- **Hours and wall clock**: 1.427 GPU hours and 0.261 CPU hours. The wall clock was 1.26 h from the first job's creation to the last end (derived: 17:44:22 to 18:59:59 UTC on 2026-12-08), including the gate's fix and a new image.

**The labels read in m2**, each recorded first (`label_access_*.csv`, purpose `RANK_DCN_LABELS_PURPOSE`):
- **V labels only**: 18 reads. unit-gpu read V1, each ref part its target, lgb600 V1–V4, and the gate V1–V4 (plus V1 and V2 in its stopped attempt).
- **unit-cpu read none.** **No T week** was touched.

**The limits of phase A**:
- **DCNv2 ran at the reference settings only**: they were the reference repository's, chosen there on V weeks with week-blocked batches. The data order was not searched.
- **Three seeds and a spread of 1.83%**: a comparison of single seeds cannot tell differences under about 2% apart.
- **The blend is preliminary**: it pairs S2-f1 at 600 trees (a reading chosen after m1's results) with the reference DCNv2, and selects nothing.
- **The values are on V1–V4**, the weeks m3 will select on.

### 6.4 v2-s4-m2: DCNv2, phase B (the search)

Phase B searched DCNv2 over a compact grid and two structure experiments (the user's decisions of 2026-12-09, `docs/decisions.md`; `docs/proposal.md` §5.12; `configs/v2/ranking_dcnv2_search.yaml`, committed before its first job).
- **The candidates**: the epochs (B1), a lower learning rate (B2), the deep branch without the cross layers (A1), an item ID embedding (A2), attention over the last 20 purchases on top of A2 (A3), and the combined run of rule D4 (C).
- **What a candidate is**: three seeds (42, 43, 44) on V1–V4. Its value is the mean of the three seeds' pooled MAP@12 after its last epoch, and its weeks are the weekly means.
- **The first incumbent** is phase A's reference: 5 epochs, mean 0.032877.
- **No lock is written** (the lock is m3's), and **no T week was touched**.

**The run**:
- 18 jobs ran on 2026-12-09, every one to its end, with up to four T4 jobs side by side.
- No quota stopped them, and every check passed: 372 check rows in all.
- The plan was recomputed after every stage's decision and after `a3-unit` (`plan_checks_b.csv`), and it never came near the cap.

**Table 68: every stage's decision** (`dcn_search_decisions_blends.csv`, `dcn_search_sums_*.csv`; MAP@12 pooled over V1–V4 by query, every query in the denominator; the difference is relative, derived from the means).

| Stage | Candidate | Seeds 42, 43, 44 | Mean | Compared with | Difference | Weeks higher | Adopted | Why |
|---|---|---|---|---|---|---|---|---|
| B1 | 1 epoch (`B1-e1`) | 0.033412, 0.033429, 0.033088 | 0.033310 | reference, 5 epochs (0.032877) | +1.32% | 3 | **yes** | not below the incumbent; within 1% of 3 epochs (0.34% below), so the fewer epochs win |
| B1 | 3 epochs (`B1-e3`) | 0.033776, 0.033407, 0.033093 | 0.033425 | reference (0.032877) | +1.67% | 4 | no | the higher mean, but within 1% of 1 epoch |
| B2 | learning rate 0.0005, 1 epoch | 0.033449, 0.033558, 0.033099 | 0.033369 | 1 epoch (0.033310) | +0.18% | 4 | no | below the 1% of the rule |
| A1 | the deep branch alone, 1 epoch | 0.032984, 0.033118, 0.032705 | 0.032936 | 1 epoch | −1.12% | 0 | no | lower in every week |
| A2 | the item ID, 1 epoch | 0.033269, 0.033365, 0.032820 | 0.033152 | 1 epoch | −0.48% | 0 | no | lower in every week |
| A3 | A2 plus the attention, 1 epoch | 0.033102, 0.033530, 0.032958 | 0.033196 | 1 epoch | −0.34% | 1 | no | lower in three weeks |
| (reported) | A3 against A2 | | 0.033196 | A2 (0.033152) | +0.14% | 3 | – | what the attention adds to the ID; it selects nothing |
| C | rule D4: 3 epochs and rate 0.0005 | 0.033844, 0.033591, 0.033467 | 0.033634 | 1 epoch (0.033310) | +0.97% | 3 | no | below the 1% of the rule, by 0.03 points |

- **The selected configuration is `B1-e1`**: phase A's reference settings trained for 1 epoch (the cosine of one epoch is the rate 0.001 throughout).
  - Its mean is 0.033310, +1.32% over phase A's reference.
  - It is 2.62% below S2-f1 at 600 trees (0.034208) and lower in every week.
  - The seed spread of its three trainings is 0.000341, 1.02% of seed 42's value (derived). It is **reported, not locked**.
- **A 1-epoch training is phase A's epoch-1 model trained again.**
  - **Why**: the first epoch of any cosine runs at the full rate, with the same seed and the same batches.
  - **What matched**: its sums equal phase A's epoch-1 sums in 35 of 36 cases (seeds × weeks × the slice "all" and the two slices).
  - **The difference**: the 36th differs by 7.1e-6 relative (derived), from a training on another T4 machine. A model trained on a GPU is not bit-reproducible.
  - **C's first epoch equals B2's** in every sum: the same seed and rate, trained on other T4 machines.
- **Rule D4** took two values, each above the incumbent it was compared with in four weeks and not adopted:
  - 3 epochs (B1-e3, not adopted only because of B1's band for fewer epochs);
  - the rate 0.0005 (B2).

  C, both together, is the highest DCNv2 mean of phase B, and it missed the rule's 1% by 0.03 points. Its margin is well inside the seed spread (1.02% for the selected configuration), so this difference may come from the seeds alone.
- **The structures**:
  - **The item ID (A2)** lowers the mean by 0.48% and is lower in every week.
  - **The attention on top of it (A3)** adds 0.14% to A2 (higher in three weeks). It is still 0.34% below the incumbent.
  - **Without the cross layers (A1)** the mean is 1.12% lower in every week. On these inputs the cross layers help, and the ID and the attention do not.

**Table 69: each candidate after its last epoch, the mean of three seeds** (`dcn_search_sums_*.csv`; the slices are the means of the seeds' slice values).

| | Pooled | V1 | V2 | V3 | V4 | No-history | New-article |
|---|---|---|---|---|---|---|---|
| reference, 5 epochs (phase A) | 0.032877 | 0.030705 | 0.030953 | 0.034356 | 0.035914 | 0.007768 | 0.027717 |
| **1 epoch (selected)** | **0.033310** | 0.030578 | 0.032178 | 0.035041 | 0.035917 | 0.008292 | 0.026955 |
| 3 epochs | 0.033425 | 0.030906 | 0.031338 | 0.035507 | 0.036435 | 0.007985 | 0.027712 |
| rate 0.0005 | 0.033369 | 0.030590 | 0.032194 | 0.035060 | 0.036114 | 0.008311 | 0.026804 |
| the deep branch alone | 0.032936 | 0.030195 | 0.031808 | 0.034778 | 0.035439 | 0.008283 | 0.025763 |
| the item ID | 0.033152 | 0.030468 | 0.031983 | 0.034795 | 0.035829 | 0.008372 | 0.027072 |
| the item ID and the attention | 0.033196 | 0.030490 | 0.031892 | 0.034864 | 0.036017 | 0.008401 | 0.027418 |
| C: 3 epochs, rate 0.0005 | 0.033634 | 0.031049 | 0.031748 | 0.035676 | 0.036548 | 0.008222 | 0.027169 |
| S2-f1 at 600 trees (lgb600) | 0.034208 | 0.031074 | 0.032747 | 0.036343 | 0.037220 | 0.008437 | 0.027787 |

- **The slices of the ID** (the user's point 3), against the selected configuration (derived):
  - **New articles**: A2 is 0.43% higher (0.027072 against 0.026955) and A3 1.72% higher (0.027418).
  - **The customers without history**: A2 is 0.96% higher and A3 1.31% higher.
  - Both slices are small, and their means move with the seeds.

**Table 70: the item ID per target** (`dcn_search_ids_*.csv`; A3's vocabulary equals A2's on every target, sha256 checked).

| Target | Vocabulary (articles with ≥ 20 training rows) | Training rows on the unknown row (before the dropout) | Panel rows with an unknown article | Panel positives with an unknown article |
|---|---|---|---|---|
| V1 | 11,315 | 56,438 of 13,428,925 (0.42%) | 844,380 of 24,840,600 (3.40%) | 3,792 of 83,279 (4.55%) |
| V2 | 11,386 | 55,765 of 13,115,513 (0.43%) | 1,056,648 of 22,449,900 (4.71%) | 4,372 of 83,380 (5.24%) |
| V3 | 11,304 | 54,488 of 13,360,174 (0.41%) | 749,549 of 21,328,200 (3.51%) | 4,839 of 74,920 (6.46%) |
| V4 | 11,135 | 53,165 of 13,176,602 (0.40%) | 1,087,467 of 21,610,500 (5.03%) | 6,313 of 73,975 (8.53%) |

- **The rare articles hardly train the unknown row**: their rows are 0.40–0.43% of the training rows. The ID dropout of 0.1 gives it about 10% of all rows, mostly ordinary articles, as the user's change intended.
- **At the target**, 3.40–5.03% of the panel's rows and 4.55–8.53% of its positives have an article the model has no row for. The share of positives grows from V1 to V4.
- **The table** has 11,137–11,388 rows of width 16. A2 has 304,461 parameters on V1, and A3 312,759 (the config's formulas with K = 11,315).
- **The histories** (`dcn_search_history_*.csv`): 6.25–7.05% of a week's queries have no purchase before the week's anchor, and the others fill 15.29–15.90 of the 20 slots on average. Each week's counts are the same whichever target reads it, as the time rule requires.

**Table 71: the preliminary blends with S2-f1 at 600 trees, the mean of three seeds** (`dcn_search_sums_blends.csv`, `dcn_search_overlap_blends.csv`; the first incumbent's are phase A's gate's). They are reported only: nothing is selected by a blend (the user's task, E). m3 judges the blend on the mean of three seeds (the user's decision 2).

| Blend of S2-f1 at 600 with | Pooled | V1 | V2 | V3 | V4 | No-history | New-article | Against S2-f1 at 600 | Weeks higher | Shared Top-12 a query | Identical lists |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reference, 5 epochs | 0.034633 | 0.031647 | 0.033295 | 0.036538 | 0.037572 | 0.008564 | 0.027937 | +1.24% | 4 | 7.84 | 0.28% |
| **1 epoch (selected)** | **0.034571** | 0.031559 | 0.033269 | 0.036551 | 0.037430 | 0.008509 | 0.027747 | +1.06% | 4 | 8.33 | 0.64% |
| 3 epochs | 0.034704 | 0.031621 | 0.033252 | 0.036789 | 0.037700 | 0.008563 | 0.027925 | +1.45% | 4 | 8.13 | 0.45% |
| rate 0.0005 | 0.034575 | 0.031535 | 0.033246 | 0.036619 | 0.037432 | 0.008486 | 0.027689 | +1.07% | 4 | 8.39 | 0.69% |
| the deep branch alone | 0.034250 | 0.031289 | 0.032936 | 0.036412 | 0.036887 | 0.008505 | 0.027144 | +0.12% | 3 | 8.46 | 0.76% |
| the item ID | 0.034587 | 0.031576 | 0.033242 | 0.036430 | 0.037626 | 0.008643 | 0.027871 | +1.11% | 4 | 8.19 | 0.52% |
| the item ID and the attention | 0.034592 | 0.031584 | 0.033118 | 0.036548 | 0.037652 | 0.008641 | 0.028020 | +1.12% | 4 | 8.13 | 0.49% |
| **C: 3 epochs, rate 0.0005 (the highest)** | **0.034729** | 0.031644 | 0.033297 | 0.036876 | 0.037642 | 0.008525 | 0.027818 | +1.52% | 4 | 8.29 | 0.55% |

- **The candidate with the highest mean blend is C, not the selected configuration.** C's blend is 0.034729 (+1.52% over S2-f1 at 600 trees). The selected configuration's (1 epoch) is 0.034571 (+1.06%). m3 shows both, and the user decides.
- **Every blend but A1's is above S2-f1 at 600 in all four weeks.** A1's is higher in three weeks and only 0.12% above.
- **A DCNv2 that is better alone does not give a better blend**: the 1-epoch model is 1.32% above the 5-epoch reference alone, and its blend is 0.18% below the reference's (derived). Its Top-12 shares more articles with S2-f1's (8.33 against 7.84 a query), so it adds less that LightGBM does not already rank.

**Table 72: the cost per week of one model, the parameters and the epoch** (`dcn_search_timing_*.csv`; m1's convention: one target's shared steps in full and its own training and scoring up to the last epoch; the mean over the three seeds and four targets).

| Candidate | Cost per week of one model, USD | Parameters (V1) | Seconds of an epoch (the mean) |
|---|---|---|---|
| reference, 5 epochs | 0.1152 | 116,061 | 33.2 |
| **1 epoch (selected)** | **0.0630** | 116,061 | 31.1 |
| 3 epochs | 0.0817 | 116,061 | 30.8 |
| rate 0.0005 | 0.0648 | 116,061 | 32.2 |
| the deep branch alone | 0.0621 | 80,913 | 26.2 |
| the item ID | 0.0654 | 304,461 | 33.8 |
| the item ID and the attention | 0.0647 | 312,759 | 40.1 |
| C: 3 epochs, rate 0.0005 | 0.0817 | 116,061 | 32.2 |
| S2-f1 at 600 trees (m1) | 0.0649 | | |

- **The selected configuration costs 0.0630 USD a week**, about S2-f1 at 600 trees (0.0649), and 0.55 of the 5-epoch reference (derived). Most of a 1-epoch model's cost is the shared steps (the copy, the inputs and the panel's pass).
- **A3's epoch** took 45.4 s in its unit time and 40.1 s on average: 1.21–1.37 times the reference's 33.2 s, against 2 times assumed in the plan. The histories of five weeks took about 8 s.

**Table 73: plan against actual** (`job_plan_b.csv`, written in phase 1 before any job; `plan_checks_b.csv`; `jobs.csv`; computed, not the bill).

| Part | Planned, realistic – worst case, USD | Jobs | Run time, s | Actual, USD |
|---|---|---|---|---|
| b1-V1 … b1-V4 | 0.8779–1.7142 | 4 | 3,693 | 0.8612 |
| b2-a1-a2-V1 … -V4 (planned at 5 epochs; ran at B1's 1) | 2.2159–4.2349 | 4 | 3,599 | 0.8393 |
| a3-unit | 0.2049–0.5828 | 1 | 394 | 0.0919 |
| a3-V1 | 0.3071–0.8829 | 1 | 454 | 0.1059 |
| a3-V2 … a3-V4 | 1.2281–3.5491 | 3 | 1,453 | 0.3388 |
| c-V1 … c-V4 (planned as A2 at 5 epochs; ran at 3 epochs without the ID) | 1.0731–4.7321 | 4 | 2,877 | 0.6709 |
| blends | 0.1089–0.2722 | 1 | 576 | 0.1252 |
| contingency (worst case only) | 0–1.1830 | 0 | | 0 |
| **total** | **6.0159–17.1512** | **18** | **13,046** | **3.0331** |

- **Cost against the plan and the cap**: phase B cost 0.50 of its realistic plan, 0.18 of its worst case and 0.28 of its cap of 11 USD (derived).
- **Where the plan was off**: it priced every stage after B1 at 5 epochs, so that it presumed no result. B1 adopted 1 epoch, so the middle stage ran at 0.38 of its realistic plan and A3's five jobs at 0.31 (derived). B1 itself, priced from phase A's rates, came at 0.98 of its realistic plan. A3's epoch was 1.21–1.37 times the reference's, not 2. C ran at 3 epochs without the ID, below its realistic price as A2 at 5 epochs.
- **The plan checks** (`plan_checks_b.csv`): after B1 2.2300 USD realistic was left against 10.1389 left of the cap; after B2, A1 and A2, 1.3879 against 9.2997; after `a3-unit`, 1.6860 against 9.2078 (C priced at its dearer reading); after A3, 0.8598 against 8.7630; after C, 0.1089 against 8.0920.
- **Hours and wall clock**: 3.464 GPU hours and 0.160 CPU hours (derived from `jobs.csv`). The wall clock was 1.73 h, from the first job's creation to the last end (derived: 01:48:21 to 03:31:56 UTC on 2026-12-09).

**The labels read in phase B**, each recorded first (`label_access_*.csv`, purpose `RANK_DCN_SEARCH_LABELS_PURPOSE`): 21 reads of V weeks, one per training job and four by the blends. **No T week** was touched.

**The state**: `states/s4m2-dcn` now holds 2,418 objects, 11,586,359,252 bytes (`v2-state-size` on 2026-12-09); phase B added 1,978 objects and 9,319,808,015 bytes (derived), mostly the kept scores of 21 trainings per target. Phase B's 168 JSON records hold no absolute path (scanned after the download; AGENTS.md §13).

**The limits of phase B**:
- **The selection is on the weeks it is reported on** (V1–V4), like m1's.
- **The rule's margin of 1% is near the seed spread** (1.02% for the selected configuration's three seeds). C's +0.97%, B2's +0.18% and A3's +0.14% over A2 are all inside it.
- **The grid is compact**: the learning rate 0.002, the listwise weight, the capacity and 8 epochs were not run (the user's decision 1).
- **The structures have one form each**: the ID's width of 16, its threshold of 20 rows and its dropout of 0.1, and the attention's single head over 20 purchases without positions. None was searched.
- **The blends pair S2-f1 at 600 trees** (a reading chosen after m1's results) with each candidate, and they select nothing.

### 6.5 v2-s4-m3: the arms side by side, the lock of the ranker

m3 put the arms side by side on V1–V4, ran the four LightGBM runs and the two DCNv2 runs the user added after m1's and phase B's results, decided by the registered rule and wrote the lock of the ranker (the user's task and decisions of 2026-12-09, `docs/decisions.md`; `docs/proposal.md` §5.13; `configs/v2/ranking_final.yaml`, committed before its first job).
- **The DCNv2 arm is C** (3 epochs at the learning rate 0.0005, phase B's rule D4 run), **chosen by the user after phase B's results**; the rule's selection was 1 epoch (§6.4).
- **The LightGBM arm is S2-f1 read at 600 trees**, a reading the user chose after m1's results; v1's rule read it at 400 (§6.2).
- **No label of a T week was read**, and stage 5 is not started.

**The run**:
- 17 jobs ran on 2026-12-09, every one to its end, with up to three CPU jobs and four T4 jobs side by side. No quota stopped them.
- Two images, each tagged after its commit's ci passed: `image-v2-s4-m3` on `0f65e44` ran the runs and the arms; `image-v2-s4-m3-2` on `212ec27`, the commit of the lock, ran the lock's check.
- Every check passed: 148 check rows of the runs and the arms (`*checks*.csv`), and the lock's (Table 81).
- **Memory**: the highest true peak was 8.11 GB (`catt-V3`) under the T4 machine's memory line of 24 GB, and 3.6 GB on `c4-highcpu-16` under its 25 GB. The GPU's peak was 0.18 GB of 16.
- m3 wrote only its new state, `states/s4m3-final`, and read m0's, m1's and m2's states without writing them.

**Table 74: the arms side by side** (MAP@12 pooled over V1–V4 by query, every query in the denominator; v1's records and the untrained orders are §6.1's Table 54, m1's runs Table 57, the DCNv2 candidates and their blends §6.4's Tables 69 and 71, the seeds of S2-f1 at 600 trees `search_sums_seed4*.csv`. The cost is computed per week for one model: one target's training and scoring at its reading, the mean of the four targets, at the machines' list prices, not the bill. The last column is the mean number of articles a query's Top-12 shares with S2-f1's at 600 trees, seed 42, pooled over V1–V4 (`final_overlap_arms.csv`; derived from its sums).)

| Arm | Seeds' values | **Pooled** | V1 | V2 | V3 | V4 | No-history | New-article | Cost per week, USD | Top-12 shared with S2-f1 at 600 |
|---|---|---|---|---|---|---|---|---|---|---|
| the upper bound given the panel | | 0.333968 | 0.316252 | 0.347869 | 0.332617 | 0.341225 | 0.222345 | 0.321806 | | |
| the RRF order of the panel (untrained) | | 0.021597 | 0.019747 | 0.020499 | 0.023360 | 0.023123 | 0.005504 | 0.017811 | 0 | 5.15 |
| the pre-ranker's order (untrained) | | 0.030259 | 0.027212 | 0.028706 | 0.032451 | 0.033210 | 0.007519 | 0.023686 | 0 | 8.52 |
| v1's trained ranker, stage 1's record | | 0.032713 | 0.030112 | 0.031332 | 0.035029 | 0.034850 | | | | |
| v1's trained ranker on the v2 runtime | | 0.032724 | 0.030109 | 0.031305 | 0.035184 | 0.034777 | | | | |
| m1's reference: v1's hyperparameters on F0, at its k* (500) | | 0.033040 | 0.030523 | 0.031256 | 0.035521 | 0.035337 | 0.007729 | 0.026458 | 0.0712 | 9.00 |
| S2-f1 at 400 trees (v1's rule) | | 0.033916 | 0.030766 | 0.032526 | 0.036116 | 0.036807 | 0.008344 | 0.027424 | 0.0496 | 11.27 |
| **S2-f1 at 600 trees, seed 42 (the lock's LightGBM arm)** | | **0.034208** | 0.031074 | 0.032747 | 0.036343 | 0.037220 | 0.008437 | 0.027787 | 0.0649 | 12 |
| S2-f1 at 600 trees, the mean of seeds 42, 43, 44 | 0.034208, 0.034068, 0.034043 | 0.034106 | 0.031041 | 0.032637 | 0.036194 | 0.037097 | 0.008376 | 0.027729 | 0.0649, 0.0766, 0.0796 | |
| DCNv2, 1 epoch (phase B's rule), the mean of three seeds | 0.033412, 0.033429, 0.033088 | 0.033310 | 0.030578 | 0.032178 | 0.035041 | 0.035917 | 0.008292 | 0.026955 | 0.0630 | 8.33 |
| **DCNv2, C (the lock's DCNv2 arm)**, the mean of three seeds | 0.033844, 0.033591, 0.033467 | **0.033634** | 0.031049 | 0.031748 | 0.035676 | 0.036548 | 0.008222 | 0.027169 | 0.0817 | 8.29 |
| the blend of S2-f1 at 600 with 1 epoch, the mean of three | 0.034603, 0.034639, 0.034470 | 0.034571 | 0.031559 | 0.033269 | 0.036551 | 0.037430 | 0.008509 | 0.027747 | 0.1279 | 10.25 |
| **the blend of S2-f1 at 600 with C (the lock: serves)**, the mean of three | 0.034793, 0.034749, 0.034644 | **0.034729** | 0.031644 | 0.033297 | 0.036876 | 0.037642 | 0.008525 | 0.027818 | 0.1466 | 10.24 |

- **The blend serves** (the rule below): its mean is 0.034729, 1.52% above S2-f1 at 600 trees, and it reaches 10.40% of the panel's upper bound (derived).
- **The served model is seed 42's blend**: 0.034793, 0.19% above the mean of three (derived). The mean is what the rule judged (the user's decision 2 of 2026-12-09).
- **The two arms rank differently**: C's Top-12 shares 8.29 of 12 articles a query with S2-f1's, less than the pre-ranker's order shares (8.52). The blend keeps 10.24 of S2-f1's.
- **The cost**: the blend costs 0.1466 USD a week, 2.26 times S2-f1 at 600 trees alone (derived). The seeds 43 and 44 cost more than seed 42 for the same 600 trees: on other machines of the same type their training ran 1.18–1.25 times and their scoring 1.28–1.32 times as long as S2-f1's in m1 (derived from `search_timing_*.csv` at 600 trees).
- **The slices**: the blend is above S2-f1 at 600 on the customers without history (+1.04%) and on the new articles (+0.11%) (derived). Both slices are small, and the DCNv2 arm alone is below S2-f1 on both.

**Table 75: where v2's gain over v1 comes from, step by step** (V1–V4, pooled; each difference relative, derived from the two values it names; "weeks" counts the weeks the later value is higher).

| Step | From | To | Difference | Weeks | Like-for-like with v1? |
|---|---|---|---|---|---|
| v2's candidates and panel, with v1's hyperparameters and F0 | v1 on the v2 runtime, 0.032724 | m1's reference at k* 500, 0.033040 | +0.97% | 3 | **yes**: both read by v1's rule for the trees |
| the group F1 | 0.033040 | S2-f1 at k* 400, 0.033916 | +2.65% | 4 | **yes**: read by v1's rule, selected by the committed rule |
| the reading at 600 trees | 0.033916 | S2-f1 at 600, 0.034208 | +0.86% | 4 | no: chosen by the user after m1's results |
| the blend with C | 0.034208 | the mean of three blends, 0.034729 | +1.52% | 4 | no: C chosen after phase B's results, the blend among eight candidates' blends |
| **all four steps** | **0.032724** | **0.034729** | **+6.13%** | 4 | the like-for-like part is +3.64% (0.033916) |

- **v2 over v1, like-for-like, is +3.64%**; with the two choices made after results it is +6.13%, and the served model (seed 42's blend) +6.32% (derived). Against stage 1's record of v1 (0.032713) the blend is +6.16%.
- **The steps are measured on the weeks they were chosen on.** The first two are selections by committed rules on V1–V4, the last two choices after results on V1–V4. Every one of them is optimistic in the same way; the final test on T1–T4 reports the blend and the LightGBM arm alone next to v1 (the user's decision 4 of 2026-12-09).

**The two diagnostic runs** (reported only, they select nothing; the user's decision 1 of 2026-12-09). Their question: which group makes the four groups together (S2-f123) worse than F0+F1 (1.40% at the curves' maxima, Table 62). Each run has S2-f1's settings with one group added, seed 42, 1,000 trees read every 100.

**Table 76: F0+F1+F2 (`diag-f012`) against S2-f1 at equal reading points** (`search_sums_diag-f012.csv`; the differences relative, per week and pooled).

| Trees | F0+F1+F2 | S2-f1 | Pooled | V1 | V2 | V3 | V4 |
|---|---|---|---|---|---|---|---|
| 100 | 0.032144 | 0.032434 | −0.89% | −1.64% | −0.60% | −1.40% | +0.06% |
| 200 | 0.032846 | 0.033328 | −1.44% | −2.15% | −0.34% | −2.33% | −0.91% |
| 300 | 0.033232 | 0.033715 | −1.43% | −2.26% | −0.88% | −1.82% | −0.77% |
| 400 | 0.033369 | 0.033916 | −1.61% | −2.12% | −1.38% | −2.58% | −0.40% |
| 500 | 0.033513 | 0.034132 | −1.81% | −2.42% | −1.26% | −2.70% | −0.89% |
| 600 | 0.033626 | 0.034208 | −1.70% | −2.00% | −0.90% | −2.87% | −1.02% |
| 700 | 0.033674 | 0.034192 | −1.51% | −2.11% | −0.43% | −2.85% | −0.65% |
| 800 | 0.033720 | 0.034214 | −1.44% | −2.38% | −0.18% | −2.50% | −0.68% |
| 900 | 0.033769 | 0.034226 | −1.34% | −2.08% | −0.32% | −2.47% | −0.45% |
| 1,000 | 0.033806 | 0.034213 | −1.19% | −1.75% | −0.15% | −2.55% | −0.29% |
| the maxima (1,000 against 900) | 0.033806 | 0.034226 | −1.23% | −1.99% | −0.18% | −2.43% | −0.28% |

**Table 77: F0+F1+F3 (`diag-f013`) against S2-f1 at equal reading points** (`search_sums_diag-f013.csv`).

| Trees | F0+F1+F3 | S2-f1 | Pooled | V1 | V2 | V3 | V4 |
|---|---|---|---|---|---|---|---|
| 100 | 0.032347 | 0.032434 | −0.27% | −0.46% | −0.33% | +0.44% | −0.71% |
| 200 | 0.033336 | 0.033328 | +0.03% | +0.10% | +0.10% | +0.05% | −0.14% |
| 300 | 0.033740 | 0.033715 | +0.07% | −0.15% | +0.27% | +0.39% | −0.21% |
| 400 | 0.034026 | 0.033916 | +0.32% | +0.21% | +0.29% | +0.28% | +0.51% |
| 500 | 0.034125 | 0.034132 | −0.02% | −0.12% | +0.20% | −0.05% | −0.09% |
| 600 | 0.034187 | 0.034208 | −0.06% | +0.04% | +0.16% | −0.15% | −0.28% |
| 700 | 0.034218 | 0.034192 | +0.08% | −0.16% | +0.59% | −0.19% | +0.10% |
| 800 | 0.034282 | 0.034214 | +0.20% | −0.35% | +0.81% | +0.03% | +0.34% |
| 900 | 0.034244 | 0.034226 | +0.05% | −0.51% | +0.40% | +0.01% | +0.32% |
| 1,000 | 0.034261 | 0.034213 | +0.14% | −0.23% | +0.61% | −0.11% | +0.31% |
| the maxima (800 against 900) | 0.034282 | 0.034226 | +0.16% | −0.54% | +0.60% | −0.02% | +0.62% |

- **F2 is the group that lowers the four groups.** On top of F0+F1, F2 (the pre-ranker's score and rank) is below S2-f1 at every reading point, by 0.89–1.81% pooled, and in every week from 200 trees on. At the maxima it is 1.23% lower, about the four groups' 1.40%.
- **F3 is neutral on top of F0+F1**: R8's and R10's pair scores move the value by −0.27% to +0.32% pooled, the weeks go both ways, and at the maxima it is +0.16%.
- **F2 on F0 alone was neutral** (S2-f2 was +0.08% over the reference at k*, Table 58). The pre-ranker's score adds nothing to v1's features, and lowers the value by 0.89–1.81% at every reading point once F1 is there. These runs do not say why.

**Table 78: the seed spread of S2-f1 at 600 trees** (`search_sums_seed4*.csv`, m1's record for seed 42; LightGBM's seed only, on one draw of the negatives).

| Seed | Pooled | V1 | V2 | V3 | V4 | No-history | New-article |
|---|---|---|---|---|---|---|---|
| 42 | 0.034208 | 0.031074 | 0.032747 | 0.036343 | 0.037220 | 0.008437 | 0.027787 |
| 43 | 0.034068 | 0.031070 | 0.032644 | 0.036181 | 0.036910 | 0.008268 | 0.027567 |
| 44 | 0.034043 | 0.030978 | 0.032521 | 0.036057 | 0.037161 | 0.008423 | 0.027834 |
| the spread | 0.000165 (0.481%) | | | | | | |

- **The spread at 600 trees is 0.481%** of seed 42's value (the lock's `measured`), 2.9 times the reference's 0.166% at its k* (derived). Seed 42 is the highest of the three in the pooled value and in every week.
- **The step from 400 to 600 trees (+0.86%) is 1.8 times this spread** (derived). The blend's +1.52% over seed 42 is 3.2 times it; over the mean of the three seeds the blend is +1.82% (derived).
- **DCNv2's spreads are larger**: C's three seeds span 1.11% of seed 42's value (derived), the 1-epoch configuration's 1.02%.

**The two added DCNv2 runs** (the user's decision 2 of 2026-12-09, labelled as added). Phase B tested the item ID and the attention at 1 epoch only, because B1 fixed the epochs before they ran. Here each runs on C's training (3 epochs at the rate 0.0005), three seeds, V1–V4, and is compared with C by `configs/selection_rule.yaml` on the means (`final_plan.added_checks`; the margin is 1% of C's mean, 0.000336).

**Table 79: the added runs against C, the mean of three seeds** (`dcn_search_sums_cid-*.csv`, `dcn_search_sums_catt-*.csv`, `dcn_search_timing_*.csv`; the cost per week of one model, m1's convention, the mean over seeds and targets; the slices the means of the seeds' slice values).

| Run | Seeds 42, 43, 44 | Mean | V1 | V2 | V3 | V4 | No-history | New-article | Against C | Weeks higher | Beats C | Cost per week, USD | Epoch, s (mean) | Parameters (V1) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **C** (phase B) | 0.033844, 0.033591, 0.033467 | **0.033634** | 0.031049 | 0.031748 | 0.035676 | 0.036548 | 0.008222 | 0.027169 | | | | 0.0817 | 32.2 | 116,061 |
| C with the item ID (`C-id`, added) | 0.033446, 0.033508, 0.032930 | 0.033295 | 0.030627 | 0.031441 | 0.035174 | 0.036432 | 0.008297 | 0.026659 | −1.01% | 0 | no | 0.0830 | 34.7 | 304,461 |
| C with the item ID and the attention (`C-attention`, added) | 0.033355, 0.033272, 0.033335 | 0.033321 | 0.030697 | 0.031442 | 0.035077 | 0.036555 | 0.008402 | 0.027538 | −0.93% | 1 | no | 0.0925 | 40.3 | 312,759 |
| (reported) `C-attention` against `C-id` | | | | | | | | | +0.08% | 3 | | | | |

- **Neither added run beats C**, so the lock was written with C (section G of the task). Both are lower than C in the pooled mean, and `C-id` in every week.
- **More epochs did not help the structures.** At 1 epoch the ID was 0.48% below its incumbent and the attention 0.34% (§6.4, Table 68). On C's training the ID is 1.01% below C and the attention 0.93%. The attention adds +0.08% to the ID here, +0.14% at 1 epoch.
- **The new-article slice**: `C-id` is 1.88% below C on the new articles and `C-attention` 1.36% above; on the customers without history they are 0.91% and 2.19% above (derived). These slices are small and move with the seeds; neither shift reaches the pooled value.
- **The ID tables equal phase B's** (Table 70) in every column of every target: the vocabularies (11,135–11,386 articles) have A2's sha256, as `final_dcn` checks before a training, and the training and panel counts are the same. The attention's histories (`dcn_search_history_catt-*.csv`) equal A3's in all 20 rows.
- **The seeds**: `C-attention`'s three seeds lie within 0.25% of seed 42's value, `C-id`'s within 1.73% (derived).

**Table 80: the added runs' blends with S2-f1 at 600 trees** (`final_sums_arms.csv`, `final_overlap_arms.csv`; the form of `configs/v2/ranking.yaml`, as phase B's; reported only, they select nothing).

| Blend of S2-f1 at 600 with | Seeds 42, 43, 44 | Mean | V1 | V2 | V3 | V4 | No-history | New-article | Against S2-f1 at 600 | Weeks higher | DCNv2's Top-12 shared with S2-f1 | The blend's |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **C** | 0.034793, 0.034749, 0.034644 | **0.034729** | 0.031644 | 0.033297 | 0.036876 | 0.037642 | 0.008525 | 0.027818 | +1.52% | 4 | 8.29 | 10.24 |
| `C-id` | 0.034662, 0.034744, 0.034592 | 0.034666 | 0.031598 | 0.033225 | 0.036705 | 0.037679 | 0.008594 | 0.027649 | +1.34% | 4 | 8.01 | 10.13 |
| `C-attention` | 0.034558, 0.034641, 0.034810 | 0.034670 | 0.031628 | 0.033182 | 0.036636 | 0.037771 | 0.008727 | 0.028049 | +1.35% | 4 | 7.98 | 10.12 |

- **Both added runs' blends are above S2-f1 at 600 in all four weeks, and below C's blend** (−0.18% and −0.17%, derived). Their DCNv2 Top-12 shares fewer articles with S2-f1's (8.01 and 7.98 against C's 8.29), but the difference they add ranks lower.
- **`C-attention`'s blend is the highest on both slices**: +2.37% without history and +0.83% on the new articles over C's blend (derived).
- **The arms part measured every added training again from its kept scores**: its 24 sums (two runs, three seeds, four weeks) equal the training jobs' records within 3.8e-16 (`final_checks_arms.csv`).

**The decision** (the registered rule, `configs/v2/ranking_final.yaml`; the user's decision 2 of 2026-12-09): the blend replaces the best single arm only if the mean of the three blends (S2-f1 at 600 trees, seed 42, with each seed's C) is at least 1% above S2-f1 at 600 trees and its weekly means are higher in at least 3 of 4 weeks.
- **The mean of the three blends is 0.034729**, 1.52% above 0.034208, higher in all four weeks: **the blend serves**.
- The best single arm is S2-f1 at 600 trees; C alone is 1.68% below it (derived).

**The lock** (`configs/v2/rank.lock.yaml`, written once on 2026-12-09 by `scripts/v2_rank_lock.py write` from committed tables and configs, at `212ec27`; never edited or replaced):
- **`serve: blend`**, with the decision's numbers (0.034728615 against 0.034207845, +1.5224%, 4 weeks).
- **The LightGBM arm in full**: S2-f1 (`configs/v2/ranking_search.yaml` with its sha256), the 69 columns of F0+F1 in the wide table's order, the raw reader, 40 negatives, v1's locked hyperparameters (`configs/locks/ranker.lock.yaml` with its sha256 and configuration id) with the rate 0.05, 31 leaves, min_data_in_leaf 500, 600 trees and seed 42, and the four models (`states/s4m1-lgb/ranking_search/S2-f1/{week}/model.txt`) by their keys below the bucket and their sha256.
- **The DCNv2 arm in full**: C (`configs/v2/ranking_dcnv2_search.yaml` with its sha256), the inputs and the transform, the model (116,061 parameters), the loss, the training (3 epochs, 0.0005, AdamW, the cosine per epoch, batches of 4,096 rows of whole queries), seed 42, the device (`n1-standard-8` with one T4), and the four models of `C-combined-seed42` by their keys and sha256.
- **The blend's form**: equal weights of within-query z-scores, ties by `article_idx`.
- **The training rule**: to predict week w, the four weeks before it (V1 from F1–F4, …, V4 from F4–V3); stage 5's windows of T1–T4 follow from it.
- **The measured values**: each seed's pooled, weekly and slice values of both arms and the blend, their means and the LightGBM spread; the two added runs and their outcome; the cost per week (LightGBM 0.064894, DCNv2 0.081723, the blend 0.146617 USD, computed); the alternative (LightGBM alone, which stage 5 also reports).
- **What was chosen after results**, in the lock's own words: the 600 trees, C, and the blend among eight candidates' blends. And: **the DCNv2 arm is trained on a GPU and is not bit-reproducible**; two trainings with one seed agree within about 1e-5 in MAP@12.
- **32 sources**, each a committed table or config with its sha256 (`configs/` and `results/`); `read_lock` checks every one again before a check part uses the lock.

**Table 81: the lock's check** (`final_checks_lock-*.csv`, `final_sums_lock-*.csv`, `final_*_timing_lock-*.csv`; three parts after the lock's commit, each reading the lock and nothing else of the choices).

| Part | Machine | What it does | Result | Run time, s | Cost, USD |
|---|---|---|---|---|---|
| `lock-lgb` | `c4-highcpu-16` | reads the four models of S2-f1 named by the lock (each file's sha256 the lock's) and scores V1–V4 again at 600 trees | the sums equal m1's record of S2-f1 at 600 trees **exactly**, in all three slices of every week: 0.034208 | 426 | 0.0926 |
| `lock-dcn` | T4 | reads the four models of C seed 42 named by the lock (sha256 the lock's) and scores V1–V4 again | the queries equal and every sum within **0** of the record (the tolerance was 1e-5); the largest difference from phase B's kept scores is **0**: 0.033844 | 544 | 0.1269 |
| `lock-blend` | `c4-highcpu-16` | blends the two re-scored arms by the lock's form, writes the served Top-12 of V1–V4 once, and measures both | the blend's sums within **0** of the record of `blend-C-combined-seed42`: **0.034793** (V1 0.031460, V2 0.033340, V3 0.036870, V4 0.038086; no-history 0.008464, new-article 0.028275); LightGBM alone equal to `lock-lgb`'s: 0.034208 | 121 | 0.0263 |

- **The locked ranker reproduces its record from the lock alone**: every model named by its key and sha256, every sum equal to the record. In every part the pre-ranker's order equals m0's record within 2.12e-16, as in every earlier job.
- **Scoring the DCNv2 arm again gave the same scores, bit for bit**, in a job of its own on the T4. Its training is not bit-reproducible (§6.4), but its kept model scores the same on this machine type. The lock's tolerance of 1e-5 was not needed.
- **The served Top-12 of V1–V4** is in `states/s4m3-final/ranking_final/lock-blend/{week}/`: 62 files, 7,627,999 bytes, each named with its sha256 in `final_models_lock-blend.csv`, written once. The re-scored arms are kept next to it (`lock-lgb/`, `lock-dcn/`).

**Table 82: plan against actual** (`job_plan.csv`, written in phase 1 before any job; `plan_checks.csv`; `jobs.csv`; computed, not the bill).

| Part | Planned, realistic – worst case, USD | Jobs | Run time, s | Actual, USD | Actual against realistic |
|---|---|---|---|---|---|
| diag-f012, diag-f013 | 0.9998–1.5606 | 2 | 3,869 | 0.8409 | 0.84 |
| seed43, seed44 | 0.4999–0.9851 | 2 | 3,174 | 0.6899 | 1.38 |
| cid-V1 … cid-V4 | 0.7276–1.0634 | 4 | 3,025 | 0.7054 | 0.97 |
| catt-unit | 0.1241–0.2481 | 1 | 486 | 0.1133 | 0.91 |
| catt-V1 | 0.1702–0.3405 | 1 | 695 | 0.1621 | 0.95 |
| catt-V2 … catt-V4 | 0.6296–1.2592 | 3 | 2,510 | 0.5853 | 0.93 |
| arms | 0.1304–0.3260 | 1 | 484 | 0.1052 | 0.81 |
| lock-lgb | 0.1000–0.1521 | 1 | 426 | 0.0926 | 0.93 |
| lock-dcn | 0.1399–0.2798 | 1 | 544 | 0.1269 | 0.91 |
| lock-blend | 0.0326–0.0869 | 1 | 121 | 0.0263 | 0.81 |
| contingency (worst case only) | 0–0.4197 | 0 | | 0 | |
| **total** | **3.5541–6.7214** | **17** | **15,334** | **3.4479** | **0.97** |

- **Cost against the plan and the cap**: m3 cost 0.97 of its realistic plan, 0.51 of its worst case and 0.49 of its cap of 7 USD (derived).
- **Where the plan was off**: every part but one came at 0.81–0.97 of its realistic price. The seed runs came at 1.38: their training and scoring ran 1.18–1.32 times as long as S2-f1's in m1 (above), and the plan priced them at S2-f1's rate. They stayed within their worst case.
- **The plan checks** (`plan_checks.csv`): after `catt-unit`, 3.3612 USD realistic was left against 6.8867 left of the cap; after the decision on the added runs, 0.4029 against 3.9030.
- **Hours and wall clock**: 2.017 GPU hours and 2.243 CPU hours (derived from `jobs.csv`: 7,260 s and 8,074 s). The wall clock was 1.64 h, from the first job's creation to the last end (derived: 04:56:05 to 06:34:28 UTC on 2026-12-09).

**The labels read in m3**, each recorded first (`label_access_*.csv`, purpose `RANK_FINAL_LABELS_PURPOSE`): 41 reads of V1–V4, one per part and week that read labels. **No T week** was touched.

**The state**: `states/s4m3-final` holds 1,026 objects, 3,990,438,783 bytes (`v2-state-size` on 2026-12-09): the added runs' models and kept scores, the LightGBM runs' models, the lock's re-scored arms and the served Top-12. m3's 110 JSON records hold no absolute path (scanned after the download; AGENTS.md §13).

**The limits of m3**:
- **Every value is on the weeks it was chosen on** (V1–V4): S2-f1 by the committed rule, the 600 trees and C by the user after the results, the blend among eight candidates' blends. The final test reports the blend and LightGBM alone next to v1.
- **The served model is one blend (seed 42)**, 0.19% above the mean the rule judged; the spread of the three blends is 0.43% of seed 42's (derived).
- **The added runs ran after phase B's results**: they could only have stopped the lock (one run beating C) and selected nothing otherwise. Their negative results hold for the one form of the ID and the attention (§6.4).
- **The diagnostic runs are one seed each**: F3's ±0.3% is inside the seed spread at 600 trees (0.481%); F2's −0.89% to −1.81% is not.

### 6.6 Stage 4 closed: what each change of the ranker gives

Stage 4 (v2-s4-m0 to m3) is closed with the lock of 2026-12-09. Every value below is MAP@12 pooled over V1–V4 by query (300,764 queries, every query in the denominator); the costs are computed per V week for one model, at the machines' list prices.

**Table 83: what stage 4 found, step by step and in the negative** (§6.1–§6.5; each difference relative to the value it names, derived; "weeks" counts the weeks above it; one seed unless the mean of three is named).

| Change | Measured against | Difference | Weeks | Outcome | Where |
|---|---|---|---|---|---|
| a learned ranker on the panels (v1's hyperparameters on F0) | the pre-ranker's order, 0.030259 | +9.19% | 4 | the reference of m1 | Table 57 |
| v2's candidates and panels with v1's hyperparameters on F0 | v1 on the v2 runtime, 0.032724 | +0.97% | 3 | like-for-like with v1 | Table 75 |
| **F1** (R7's columns, `item_momentum_3d`, `icf_pair_score`, R12's `seq_dot`) | the reference, 0.033040 | **+2.65%** | 4 | **adopted by the rule** | Table 58 |
| 600 trees instead of the rule's 400 | S2-f1 at 400, 0.033916 | +0.86% | 4 | the user's choice after the results | Table 62 |
| **the blend with DCNv2's C** (the mean of three) | S2-f1 at 600, 0.034208 | **+1.52%** | 4 | **serves, by the registered rule** | Table 74 |
| *the negatives:* | | | | | |
| the pre-ranker's score and rank (F2), on F0 | the reference at k* | +0.08% | 2 | not adopted | Table 58 |
| F2 on top of F0+F1 (one seed, diagnostic) | S2-f1 at 600 | −1.70% (−1.23% at the maxima) | 0 | reported only | Table 76 |
| R8's and R10's pair scores (F3), on F0 | the reference at k* | +0.62% | 4 | not adopted: below 1% | Table 58 |
| F3 on top of F0+F1 (one seed, diagnostic) | S2-f1 at 600 | −0.06% (+0.16% at the maxima) | 2 | reported only | Table 77 |
| the three groups F1+F2+F3 | the reference at k* | +1.44% | 2 | not adopted; 1.18% below F1 alone | Table 58 |
| within-query z-scores of the continuous scores (S2b) | S2-f1 at 400 | +0.38% | 4 | not adopted: below 1% | Table 58 |
| the learning rate 0.1, 0.2; 0.025 with 2,000 trees | the reference at k* | −0.39%, −1.17%; +0.31% | 2, 0; 3 | not adopted | Table 58 |
| the capacity: 15 or 63 leaves, min_data_in_leaf 125 or 2,000 | S2-f1 at 400 | +0.01% to +0.59% | 2–4 | not adopted: a flat surface | Table 58 |
| 80 negatives | S2-f1 at 400 | +0.06% | 2 | not adopted | Table 58 |
| the whole panel as negatives | S2-f1 at 400 | −1.40% (−47.0% without history) | 1 | not adopted | Table 58 |
| the combined run of rule D4 (five values) | S2-f1 at 400 | +0.20% | 4 | not adopted: the small gains did not add up | Table 58 |
| DCNv2 alone, the reference settings at 5 epochs (the mean of three) | S2-f1 at 600 | −3.89% | 0 | reported | Table 69 |
| DCNv2 alone, its best (C, the mean of three) | S2-f1 at 600 | −1.68% | 0 | the arm of the blend | Table 74 |
| DCNv2 without the cross layers, 1 epoch (the mean of three) | 1 epoch with them, 0.033310 | −1.12% | 0 | not adopted: the cross layers help | Table 68 |
| the item ID: at 1 epoch; at C's training (the means of three) | 1 epoch; C | −0.48%; −1.01% | 0; 0 | not adopted | Tables 68, 79 |
| the attention on top of the ID: at 1 epoch; at C's training | the ID's run | +0.14%; +0.08% | 3; 3 | reported (against the incumbents −0.34%; −0.93%) | Tables 68, 79 |
| fewer epochs (1 against 5), DCNv2 alone | the 5-epoch reference, 0.032877 | +1.32% | 3 | adopted in phase B; its blend is +1.06% against C's +1.52% | Table 68 |

- **What moved the ranker on V1–V4**: the candidates and panels of stages 2 and 3 (+0.97% with v1's hyperparameters), one feature group (+2.65%), and a second model whose ranking differs (the blend, +1.52%). Every other change moved it by less than 1%, or lowered it.
- **The upstream scores do not help the ranker on top of F1**: the pre-ranker's score lowers it, and R8's and R10's pair scores are neutral.
- **DCNv2 alone never reached LightGBM**: its best is 1.68% below, at about 1.26 times the cost per week (derived: 0.0817 / 0.0649). Its value is in the blend: its Top-12 shares 8.29 of 12 articles with LightGBM's.
- **The structures LightGBM cannot use did not help DCNv2**: the item ID lowered it at 1 epoch and at 3, and the attention over the recent purchases recovered 0.08–0.14% of it. These results hold for the one form each was given (§8).
- **Three rules that prefer the cheaper option on a tie chose the worse one for almost no saving**: the pre-ranker's depth (800, §5.3), the trees of S2-f1 (400, §6.2) and the epochs of DCNv2 (1, §6.4). The user overrode the last two after the results (`docs/decisions.md`, 2026-12-09).

**Table 84: the cost of stage 4** (`jobs.csv` of each milestone; computed, not the bill):

| Milestone | Jobs | GPU hours | CPU hours | Computed cost, USD | Planned, USD | Cap, USD |
|---|---|---|---|---|---|---|
| v2-s4-m0: the V panels, the wide table and samples, the baselines, the unit time | 20 | 0.034 | 1.630 | 1.3037 | 2.27–5.33 | 6 |
| v2-s4-m1: the search of the LightGBM ranker | 20 | 0 | 12.903 | 10.0964 | 11.91–34.59 | 15 |
| v2-s4-m2, phase A: DCNv2's port, unit times and three seeds | 9 | 1.427 | 0.261 | 1.4025 | 1.37–4.73 | 8 |
| v2-s4-m2, phase B: the search of DCNv2 | 18 | 3.464 | 0.160 | 3.0331 | 6.02–17.15 | 11 |
| v2-s4-m3: the arms side by side and the lock | 17 | 2.017 | 2.243 | 3.4479 | 3.55–6.72 | 7 |
| **stage 4** | **84** | **6.942** | **17.197** | **19.2836** | | **30** |

- **Stage 4 cost 19.2836 USD of its cap of 30** (64.3%, derived). m1's search of the LightGBM ranker was 52.4% of it: its trainings on 13.3 M rows (53.3 M for the whole panel) ran on the CPU only.
- **The plans**: the milestones came at 0.57, 0.85, 1.02, 0.50 and 0.97 of their realistic plans (derived from Tables 56, 61, 67, 73 and 82), and none passed its cap.

**What stage 5 starts from**:
- **The lock**: `configs/v2/rank.lock.yaml` (the blend of S2-f1 at 600 trees and C, equal weights of within-query z-scores; LightGBM alone as the alternative stage 5 also reports). Its training rule gives T1–T4's windows: T1 from V1–V4, and so on.
- **The upstream locks**: `configs/v2/recall.lock.yaml` and `configs/v2/prerank.lock.yaml`.
- **Not done yet**: the T weeks' candidates, R12's chain continued over V4–T3, the pre-ranker's models and panels of T1–T4, their wide tables, and the ranker's models of T1–T4. No label of a T week has been read in v2.
- **The limits of stage 4** are in §8.

## 7. Stage 5: Final test, full-customer run and Kaggle late submission

Stage 5 started on 2026-12-09 (`docs/proposal.md` §5.14; `docs/decisions.md`, "v2-s5-m0 starts"). Its first milestone, v2-s5-m0, ended on 2026-12-09 with the predictions of T1–T4 frozen (§7.1). The second, v2-s5-m1, measured them once through the gate on 2026-12-09 UTC (§7.2). Nothing was reselected, retuned or relocked after the result. The third, v2-s5-m2, wrote the two files of the Kaggle week on 2026-12-13 UTC (§7.3). The fourth, v2-s5-m3, added the depth-1,500 follow-up after the T weeks were opened (§7.4). The fifth, v2-s5-m4, read the Kaggle scores, compared the computed costs with the bill and closed the stage on 2026-12-17, with no cloud job (§7.3, §7.5, §9).

**What is said about the T weeks**:
- T1–T4 is used data: v1 read its labels on several occasions, and some design choices of v2 come from v1's diagnostics of those weeks.
- v2 itself has read no label of a T week before stage 5.
- The Kaggle submission is the only number on data nobody has looked at.

**What this section holds**, one subsection per milestone:
- **v2-s5-m0** (§7.1): the rehearsal on V4, what was built for T1–T4, the frozen predictions, the label reads, the chains' records, the label-free table of the T weeks, and the plan against actual.
- **v2-s5-m1, the one evaluation of T1–T4** (§7.2; `configs/v2/final_eval.yaml`), and v1's four ticks on the v2 runtime:
  - MAP@12 pooled over T1–T4 and per week, with the two slices, for the blend, the LightGBM arm alone, v1 on the v2 runtime, the DCNv2 arm alone, the pre-ranker's order, the RRF order and the upper bound given the panel;
  - per stage, the union recall at depth 800, the panel's Recall@300 and the retention;
  - next to each, its value on V1–V4;
  - the advisor's predictions written before the evaluation (the LightGBM arm alone 2–4% above v1; the blend 0.5–1.5% above the LightGBM arm alone), each with its measured difference and whether it falls inside;
  - the two descriptions applied by rule ("the blend holds", "v2 is above v1");
  - the Kaggle choice that follows.
- **v2-s5-m2** (§7.3): the full-customer run of the Kaggle week and the two files of the late submissions (the blend and the LightGBM arm alone; the user's decision 1 of 2026-12-14): K's training, the rehearsal at T4's anchor, the checks of the files, the label-free table of K, and the plan against actual. Their scores were read in m4, at the end of §7.3.
- **v2-s5-m3** (§7.4): the depth-1,500 follow-up, added after the T weeks were opened, one configuration, reported only.
- **v2-s5-m4** (§7.3, §7.5): the Kaggle verdict and the position, and the close of stage 5. The computed costs against the bill and the bucket's states are in §9.

### 7.1 v2-s5-m0: the stage-5 path, its rehearsal on V4, the frozen predictions of T1–T4

**No metric of a T week exists at the end of m0.** m0 built the stage-5 path, rehearsed it on V4 with V4's labels, and wrote the predictions of T1–T4 once, with their sha256. The one evaluation of T1–T4 is m1's, run at m0's commit through the gate; the user opens the T weeks.

**The design** (`docs/proposal.md` §5.14; `configs/v2/final_test.yaml` and `configs/v2/final_eval.yaml`, both committed before m0's first job):
- **The path of a week**: stages 2–4's code by import, on m0's state (`states/s5m0-test`), through views that let a T week through:
  - the chains of R6 and R12 from the kept models that predict V4, one locked update before each week;
  - part C's candidates at the lock's quotas;
  - stage 4's pre-ranking table at depth 800 and the pre-ranker's samples;
  - the pre-ranker's model by the lock, and its panel built without labels;
  - the wide table and the ranker's samples;
  - the LightGBM arm (S2-f1, 1,000 trees, read at 600) and the DCNv2 arm (C, seed 42);
  - the blend and the five Top-12s.
- **The windows**: the locks' rule, so T1 trains on V1–V4, T2 on V2–V4 and T1, and so on.
- **What m0 read of a T week**: the query lists of T1–T4 (the label sets dropped); the purchases of T1–T3 as history; and T1–T3's label sets for the training samples only, through `hmrec.eval.t_train_labels`, which refuses T4. Records of samples and trainings that hold a T week are blind (no count of labelled rows, no loss), with one exception, the chains, below.

**The run**:
- 37 jobs on 2026-12-09, up to three CPU jobs and four T4 jobs side by side; no quota stopped one.
- **Two images**, each tagged after its commit's ci passed:
  - `image-v2-s5-m0` (`e798963`) ran the rehearsal's first nine parts and the first attempt of `r-eval`;
  - `image-v2-s5-m0-2` (`82e8236`) ran `r-eval` again and every part of T1–T4.
- **One job stopped on a bug and was run again**, as the task allows: m0 holds no result a rerun could bias.
  - **The bug**: the first `r-eval` read every row of stage 4's `baselines_labels.csv` as an order to compare. That table also quotes v1's records (orders `v1_record_*`), which no part measures.
  - **The fix** (`82e8236`, with a test): the evaluation reads only stage 4's three orders. Because nothing in a state is replaced, each attempt now writes its values and checks under its run id. The stopped attempt's `final_eval_rehearsal_values.csv` stays in the state.
  - **Its cost**: 62 s, 0.0135 USD.
- **Every check passed**: the rehearsal's 23 check rows (`final_test_checks_r-*.csv`), the evaluation's 28, and the T parts' label-free checks.
- **Memory**: the highest process peak was 5.67 GB (dcn-T4, against the line of 24.0 GB of `n1-standard-8`); on `c4-highcpu-16` it was 5.00 GB (wide-T1, against 25.0 GB), and LightGBM's parts peaked at 2.85 GB (`final_test_timing_*.csv`, `*_generation_*.csv`).
- **The state** `states/s5m0-test`: 2,287 objects, 27,735,202,455 bytes at the end of m0 (`infra/operate.sh v2-state-size`).

**Table 85: the rehearsal on V4** (`final_test_checks_r-*.csv`; each output against its record; the T parts ran only after every row passed).

| Part | Against | What was compared | Result |
|---|---|---|---|
| r-candidates | part C's V4 | the query list; R6's vectors from the kept chain model; R1, R2, R3, R6 and R7, 15 parts each | equal |
| | | R5 refit (not comparable bit for bit; tolerance 1%) | Recall@100 0.094973 against 0.094973, union recall at 800 0.440898 and at 1,500 0.567471, each with a difference of 0; the frozen list's pairs kept: 1.0000 |
| r-week | stage 4's V4 | R12's vectors; R4's source (2 files); the lookups (5 files); the table and the pre-ranker's samples (15 parts each) | equal; 0 float-sum values not bit-equal |
| r-prerank | stage 4's V4 | the pre-ranker's model file; the label-free panel (15 parts) | sha256 `79920b4f…` = stage 4's; the panel equal |
| r-wide | stage 4's V4 | the wide table; the ranker's samples (15 parts each) | equal; 0 float-sum values not bit-equal |
| r-lgb | m1 and the lock's check | S2-f1's model file for V4; its scores at 600 trees | sha256 `4c2db164…` = m1's (the lock's model); the scores equal to lock-lgb's on every row |
| r-dcn | the lock's check | C seed 42 trained again on the T4; its scores | the keys equal to lock-dcn's; the largest score difference 5.2e-6 |
| r-predictions | the records' orders | the Top-12 of LightGBM alone, the pre-ranker's order and RRF | equal |
| r-chain-r6 | part C's chain | the update on V3 by the stage-5 path from the kept model that predicts V3 | exact: the parent `311cd3c2…` and the new and replay rows of V3 (238,334 each) are the kept update's; Recall@1,350 on V4 0.529562 for both models (difference 0, tolerance 1e-3); identical lists 1.0000 |
| r-chain-r12 | stage 4's chain | the same for R12 | exact: the parent `363cba59…` and the rows of V3 (226,185 each); seq_dot on V4's panel: correlation 0.99999987 (at least 0.999), mean absolute difference 4.8e-5 of the mean (at most 1e-3), largest 5.4e-4. For scale, the kept models one week apart: correlation 0.884, mean difference 0.046 |
| r-eval | the lock's check, stage 4's baselines and panel report, v1's record | the evaluation's code on V4 with V4's labels (Table 86) | 28 checks passed; the largest relative difference 3.9e-16 |

- **What was named as not comparable bit for bit reproduced anyway.**
  - **R5's refit** on the same machine type and thread count gave part C's list.
  - **No float-sum value** differed.
  - **The DCNv2 arm trained again** on the T4 scored within 5.2e-6 of lock-dcn's kept scores, and its MAP@12 sums equal the record within 1.9e-16 (Table 86).
  - **R6's rehearsed update** gave the kept model's lists for every query: the update runs with deterministic algorithms on CUDA (`docs/v1/decisions.md`, the fine-tune runtime).
- **The kept model's list computed in `r-chain-r6` equals part C's in 0.9993 of V4's queries.** That part ran on the T4 machine (5 CPU threads), part C on `c4-highcpu-16` (13 threads); why 0.07% of the lists differ was not examined. This is reported only: both lists of the check above were computed in the same part.

**Table 86: the evaluation's rehearsal on V4** (`final_eval_rehearsal_checks_r-eval-20261209T104254Z.csv`; the slice "all"; MAP@12 for the orders; every query of V4 in the denominator).

| Measured on V4 | The evaluation | The record | Relative difference |
|---|---|---|---|
| the blend (the lock's) | 0.038086 | 0.038086 (lock-blend) | 0 |
| LightGBM alone | 0.037220 | 0.037220 (lock-lgb) | 0 |
| DCNv2 alone (C seed 42, trained again) | 0.037126 | 0.037126 (lock-dcn) | 1.9e-16 |
| the pre-ranker's order | 0.033210 | 0.033210 (stage 4's baselines) | 0 |
| RRF | 0.023123 | 0.023123 | 0 |
| the upper bound given the panel | 0.341225 | 0.341225 | 0 |
| v1 on the v2 runtime (its tick's prediction set) | 0.034777 | 0.034777 (its tick) | 0 |
| the union recall at depth 800 | 0.440898 | 0.440898 (stage 4's panel report) | 1.3e-16 |
| the panel's Recall@300 | 0.339473 | 0.339473 | 1.6e-16 |
| the retention | 0.769960 | 0.769960 | 2.9e-16 |

The two slices of each (18 more checks) agree within 3.9e-16 as well. The passed rehearsal row holds the fingerprint of the code and configs, `7b84b920…` (`final_eval_rehearsal.csv`); m1's gate requires the same.

**Table 87: what was built for T1–T4** (`final_test_files_*.csv`: every file with its sha256 and bytes; `frozen_generation_{week}.csv`, `prerank_generation_{week}.csv`). The first two rows are counts; every other row is bytes, summed over the output's files.

| Output | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| queries (who buys in the week) | 80,253 | 75,822 | 72,019 | 68,984 |
| candidate rows (the six channels at the lock's quotas) | 136,008,313 | 128,456,203 | 122,015,988 | 116,775,914 |
| R6's chain model (the one that predicts the week) | 35,163,437 | 35,163,437 | 35,163,437 | 35,163,437 |
| R12's chain model | 35,286,837 | 35,286,837 | 35,286,837 | 35,286,837 |
| the pre-ranking sources, table (depth 800) and samples | 2,751,098,793 | 2,582,448,578 | 2,461,703,889 | 2,195,133,363 (no samples) |
| the pre-ranker's model | 376,933 | 377,695 | 379,020 | 376,702 |
| the panel (17, 16, 15, 14 parts) | 127,914,205 | 120,471,227 | 114,568,803 | 108,694,712 |
| the wide table | 1,892,899,289 | 1,747,821,923 | 1,651,061,180 | 1,584,908,859 |
| the ranker's samples | 62,803,050 | 57,245,285 | 54,279,219 | – (never built) |
| the LightGBM arm's model | 3,739,120 | 3,739,401 | 3,733,306 | 3,727,719 |
| its kept scores at 600 trees | 214,785,617 | 201,154,885 | 191,062,227 | 182,261,557 |
| the DCNv2 arm's model | 476,200 | 476,200 | 476,200 | 476,200 |
| its kept scores | 116,256,540 | 107,643,030 | 102,207,502 | 97,816,312 |

**Table 88: the frozen predictions** (`frozen_predictions.csv`: 310 rows, one per file with its sha256; the manifest's own sha256 `66831ee4…0bbd`). Each order's Top-12 holds every query of its week. Written once into `final_test/top12-{order}/{week}/`.

| Order | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| the blend (the locked ranker) | 17 files, 1,916,892 bytes | 16, 1,842,485 | 15, 1,739,958 | 14, 1,656,287 |
| LightGBM alone | 17, 1,923,829 | 16, 1,832,880 | 15, 1,743,475 | 14, 1,667,723 |
| DCNv2 alone | 17, 1,892,637 | 16, 1,853,342 | 15, 1,732,451 | 14, 1,665,860 |
| the pre-ranker's order | 17, 1,898,678 | 16, 1,792,418 | 15, 1,689,692 | 14, 1,619,561 |
| RRF | 17, 1,959,891 | 16, 1,808,113 | 15, 1,725,149 | 14, 1,633,249 |

**The label reads of m0**, each recorded first (`label_access_*.csv`):
- **V4's label sets**: 6 reads, with the rehearsal's purpose.
- **T1, T2 and T3's label sets**: 2 reads each, for the pre-ranker's and the ranker's samples only, through `hmrec.eval.t_train_labels` with the purpose `FINAL_TRAINING_LABELS_PURPOSE`.
- **The query lists** of V4 and T1–T4: one read each, the label sets dropped.
- **The purchases of V3, V4 and T1–T3**: read as the chains' update rows, 2 reads each (R6 and R12).
- **T4's label sets were never read.**

**The chains' records** (a conflict in the approved design; the user's decision of 2026-12-09, `docs/decisions.md`):
- **What happened**: the approved design reused part C's and R12's update code unchanged, and that code records and logs each update's new and replay purchase rows, its steps and its training loss. For the updates on T1, T2 and T3, these are counts and losses of training sets that hold a T week, which the blind-records rule forbids.
- **Where they are** (their values are not printed here):
  - `chain_r6.csv` and `chain_r12.csv` of m0's state: the rows whose `trained_week` is T1, T2 or T3, fields `n_new`, `n_replay` and `steps`;
  - the checkpoint metadata of `chains/r6/{T1,T2,T3}/` (`n_new`, `n_replay` and `fine_tune`: `steps`, `n_train_samples`, `n_alarm_samples`, `mean_train_loss`, `alarm_loss`);
  - the logs of the jobs `chain-r6` and `chain-r12` (the fine-tune and epoch lines of those updates).
- **They stay unread** until m1's evaluation has run, and are reported normally after it. The two chain tables are not copied into `results/v2_s5_m0/` until then; every other table of the state is.

**Table 89: the label-free table of the T weeks** (`t_table.csv`: 158 metrics, each T week next to V1–V4's minimum and maximum; no label is read; selected rows here). **No gross break**: no wide column is all missing or constant in a T week where it is not in V1–V4, and every channel has rows.

| Metric | T1 | T2 | T3 | T4 | V1–V4 |
|---|---|---|---|---|---|
| queries | 80,253 | 75,822 | 72,019 | 68,984 | 71,094–82,802 |
| candidates a query at depth 800 | 773.8 | 769.8 | 774.6 | 769.3 | 778.8–785.3 |
| R2 / R3 / R5 rows a query | 24.5 / 37.0 / 83.3 | 24.5 / 36.5 / 83.1 | 24.9 / 36.3 / 83.1 | 24.5 / 35.8 / 82.5 | 24.2–25.3 / 36.4–38.2 / 83.3–84.7 |
| R7 present on a panel row | 0.141 | 0.152 | 0.150 | 0.179 | 0.068–0.102 |
| R12's seq_dot present (customers with a history) | 0.926 | 0.925 | 0.925 | 0.919 | 0.930–0.937 |
| the pre-ranker's score mean | −0.0086 | 0.0668 | 0.0173 | −0.1561 | −0.1231–0.1214 |
| the LightGBM arm's score mean | −0.541 | −0.489 | −0.537 | −0.708 | −0.615–−0.359 |
| the DCNv2 arm's score mean | −4.075 | −4.007 | −4.046 | −4.294 | −4.278–−3.865 |
| the two arms' shared Top-12 a query | 7.68 | 8.35 | 8.30 | 8.65 | 8.08–8.58 |

- **113 of the 158 metrics have at least one T week outside V1–V4's range.** The changes are a drift of the season, in the same direction from T1 to T4:
  - more new articles: R7 is present on 14–18% of the panels' rows, against 7–10% in V;
  - slightly fewer customers with a history (the history features present on 92–93% of rows, against 93–94%);
  - higher prices and item counts (`item_price_mean_4w`, `item_cnt_1w`);
  - the history affinities lower (`ui_decay_*`).
- **The arms' scores stay inside V's range except in T4**, where both arms' means are lower. The two arms' Top-12 overlap moves from 7.7 to 8.6 articles a query.
- **This table describes inputs and scores only**: it is not a measure of the predictions, and the advisor reads it before the user opens the T weeks.

**Table 90: plan against actual** (`job_plan.csv`, written in phase 1 with the user's additions before any job; `plan_checks.csv`; `jobs.csv`; computed, not the bill).

| Part | Planned, realistic – worst case, USD | Jobs | Run time, s | Actual, USD | Against realistic |
|---|---|---|---|---|---|
| r-candidates | 0.0782–0.1565 | 1 | 332 | 0.0722 | 0.92 |
| r-week | 0.0913–0.1826 | 1 | 332 | 0.0722 | 0.79 |
| r-prerank | 0.0652–0.1304 | 1 | 152 | 0.0330 | 0.51 |
| r-wide | 0.0913–0.1826 | 1 | 273 | 0.0593 | 0.65 |
| r-lgb | 0.1043–0.1826 | 1 | 665 | 0.1445 | 1.39 |
| r-dcn | 0.0979–0.1959 | 1 | 423 | 0.0986 | 1.01 |
| r-predictions | 0.0326–0.0782 | 1 | 121 | 0.0263 | 0.81 |
| r-chain-r6 | 0.0700–0.1399 | 1 | 333 | 0.0777 | 1.11 |
| r-chain-r12 | 0.0560–0.1119 | 1 | 121 | 0.0282 | 0.50 |
| r-eval (two attempts) | 0.0652–0.1304 | 2 | 122 | 0.0265 | 0.41 |
| chain-r6 | 0.0839–0.1679 | 1 | 211 | 0.0492 | 0.59 |
| chain-r12 | 0.0420–0.0839 | 1 | 151 | 0.0352 | 0.84 |
| candidates-T1 … T4 | 0.2608–0.5217 | 4 | 996 | 0.2165 | 0.83 |
| week-T1 … T4 | 0.3130–0.6260 | 4 | 1,180 | 0.2565 | 0.82 |
| prerank-T | 0.1174–0.2347 | 1 | 454 | 0.0987 | 0.84 |
| wide-T1 … T4 | 0.2608–0.5217 | 4 | 1,001 | 0.2176 | 0.83 |
| samples-T | 0.0522–0.1043 | 1 | 123 | 0.0267 | 0.51 |
| lgb-T1 … T4 | 0.4173–0.7303 | 4 | 2,510 | 0.5456 | 1.31 |
| dcn-T1 … T4 | 0.3918–0.7835 | 4 | 1,663 | 0.3878 | 0.99 |
| predictions-T | 0.0522–0.1304 | 1 | 273 | 0.0593 | 1.14 |
| t-table | 0.1043–0.2087 | 1 | 393 | 0.0854 | 0.82 |
| contingency (worst case only) | 0–0.3785 | 0 | | 0 | |
| **total** | **2.8477–5.9826** | **37** | **11,829** | **2.6171** | **0.92** |

- **Cost against the plan and the cap**: m0 cost 0.92 of its realistic plan, 0.44 of its worst case and 0.33 of its cap of 8 USD (derived).
- **Where the plan was off**: the LightGBM parts came at 1.31–1.39 (their jobs ran 605–665 s against the 8 minutes planned a job) and predictions-T at 1.14 (273 s against 4 minutes). Every other part came at 0.41–1.11.
- **The plan check** (`plan_checks.csv`): after the rehearsal, 2.0957 USD realistic was left against 7.3614 left of the cap.
- **Hours and wall clock**: 0.806 GPU hours and 2.480 CPU hours (derived from `jobs.csv`). The wall clock was 3.54 h (derived: 09:25:04 to 12:57:24 UTC on 2026-12-09).

**The limits of m0**:
- **The T weeks' records are blind except the chains'** (above): their counts and training losses of T1–T3's updates exist, unread.
- **The rehearsal compares V4**, a week the configurations were chosen on, and the T weeks' path differs from it in its inputs only: m0's own chains, candidates and samples instead of the frozen ones. The T table is the only look at those inputs before the evaluation.
- **No metric of a T week exists.** The predictions above are frozen; m1 measures them once.

### 7.2 v2-s5-m1: the one evaluation of T1–T4

**What is said about the T weeks**, before any number (`configs/v2/final_eval.yaml`):
- **T1–T4 is used data.** v1 read its labels on several occasions, and some design choices of v2 come from v1's diagnostics of those weeks.
- **v2 itself read no label of a T week before stage 5.** Stage 5's m0 read T1–T3's label sets only as training labels of later weeks, and computed no metric of a T week.
- **The Kaggle submission (m2) is the only number on data nobody has looked at.**

**What ran** (2026-12-09 UTC). Every job ran on `c4-highcpu-16` with the CPU image of `82e8236`, the rehearsed commit (`results/v2_s5_m1/jobs.csv`):
1. **v1's ticks T1–T4** on `states/s1m1-v1-after-v4`, continued from the copy made after V4 in v2-s1-m1. They ran with v1's configuration, its lock files and code unchanged. Each tick closed the week before it and opened its own week.
2. **A close-only tick at 2020-09-23**, which closed and evaluated T4 and opened nothing. Its week's `tick.json` records the mode `close-only`, and the state's pointer still names T4's prediction set.
3. **The one evaluation** (`scripts/v2_final_eval.py --run t`, job `s5m1-t`), through the gate, once.
   - In `states/s5m1-eval` it wrote `final_eval_t_verdicts.csv`, then the result table `final_eval_t.csv`. The copies are in `results/v2_s5_m1/s5m1-eval/`.
   - Nothing was reselected, retuned or relocked. No job ran twice.
4. **Only after the result table existed**, the chains' records of T1–T3's updates were read (Table 96).

**The gate's access row** (`t_label_access.csv`: one row, appended before the permit was given):
- recorded 2026-12-09T15:31:46 UTC;
- purpose "the one evaluation of T1-T4 of v2's locked ranker (reported only)", script `scripts/v2_final_eval.py`;
- the image's commit `82e8236` and digest `sha256:31e6375a…67c1`;
- the fingerprint `7b84b920…d9f4` of `src/`, `scripts/` and `configs/`, equal to the passed rehearsal row's (checked 2026-12-09T10:43:20 UTC).

Before writing the row, the gate checked four things, in order:
- the job's milestone (`v2-s5-m1`);
- the rehearsal row;
- the sha256 of the 310 frozen files;
- that no result table existed yet.

**Table 91: MAP@12 of every order on T1–T4, next to V1–V4** (every query of a week in the denominator).
- **T values** come from `final_eval_t.csv`. "Pooled" is by query over the four weeks (its rows `T1+T2+T3+T4`). Week 1–4 are T1–T4 against V1–V4.
- **V values** come from the records `final_eval.yaml` names:
  - the blend (seed 42), S2-f1 at 600 trees and C seed 42 from the lock's `measured` block;
  - v1 from its ticks V1–V4 on the v2 runtime (`results/v2_s1_m1/s1m1-v1-baseline/metrics.csv`; pooled from `baselines_labels.csv`);
  - the pre-ranker's order, RRF and the upper bound from `results/v2_s4_m0/baselines_labels.csv`.
- **v1 has no slice value on V1–V4**: its ticks record the whole week only.

| Order | Weeks | Pooled | Week 1 | Week 2 | Week 3 | Week 4 | no_history | new_article |
|---|---|---|---|---|---|---|---|---|
| the blend (the locked ranker) | T1–T4 | **0.041464** | 0.037842 | 0.042315 | 0.041786 | 0.044409 | 0.011131 | 0.042329 |
| | V1–V4 | 0.034793 | 0.031460 | 0.033340 | 0.036870 | 0.038086 | 0.008464 | 0.028275 |
| LightGBM alone (S2-f1, 600 trees) | T1–T4 | **0.040898** | 0.036894 | 0.041802 | 0.041478 | 0.043956 | 0.010698 | 0.042119 |
| | V1–V4 | 0.034208 | 0.031074 | 0.032747 | 0.036343 | 0.037220 | 0.008437 | 0.027787 |
| v1 on the v2 runtime | T1–T4 | **0.039163** | 0.035139 | 0.040376 | 0.039470 | 0.042192 | 0.010414 | 0.036616 |
| | V1–V4 | 0.032724 | 0.030109 | 0.031305 | 0.035184 | 0.034777 | – | – |
| DCNv2 alone (C, seed 42) | T1–T4 | **0.039891** | 0.035815 | 0.040779 | 0.040096 | 0.043444 | 0.011131 | 0.040678 |
| | V1–V4 | 0.033844 | 0.030847 | 0.032169 | 0.035770 | 0.037126 | 0.008052 | 0.027834 |
| the pre-ranker's order | T1–T4 | **0.036718** | 0.033326 | 0.037278 | 0.036739 | 0.040028 | 0.010700 | 0.036365 |
| | V1–V4 | 0.030259 | 0.027212 | 0.028706 | 0.032451 | 0.033210 | 0.007519 | 0.023686 |
| RRF | T1–T4 | **0.024735** | 0.022532 | 0.023536 | 0.025110 | 0.028225 | 0.007844 | 0.025201 |
| | V1–V4 | 0.021597 | 0.019747 | 0.020499 | 0.023360 | 0.023123 | 0.005504 | 0.017811 |
| the upper bound given the panel | T1–T4 | **0.382879** | 0.375018 | 0.384476 | 0.378946 | 0.394374 | 0.276954 | 0.435648 |
| | V1–V4 | 0.333968 | 0.316252 | 0.347869 | 0.332617 | 0.341225 | 0.222345 | 0.321806 |

- **The queries**:
  - T1–T4 has 297,078 queries (80,253, 75,822, 72,019, 68,984). Every order and v1's ticks counted the same queries.
  - The no-history slice holds 22,621 of them, the new-article slice 158,569.
- **The T weeks are higher for every order.** Pooled, each order is 14.53% (RRF) to 21.35% (the pre-ranker's order) above its V1–V4 value. v1 is 19.68% above, and the upper bound 14.65% (derived). So the level is a property of the weeks; the differences between orders are what the evaluation compares. Stage 1 saw the same in v1: 0.039194 on T1–T4 against 0.032713 on V1–V4.
- **The weekly means** (`weekly_mean` rows) are 0.041588 for the blend, 0.041032 for LightGBM and 0.039294 for v1. Every pooled order is within 0.5% of its weekly mean (derived).

**Table 92: the stages on T1–T4, next to V1–V4**.
- **T per week** comes from `final_eval_t.csv`'s `stage` rows.
- **T pooled** is derived from its `stage_sum` rows, the way stage 4's panel report pools V1–V4:
  - all and no_history: the sum of the queries' recalls over the queries;
  - new_article: the hits over the labels.
- **The retention** is the panel's Recall@300 over the union recall.
- **V** is `results/v2_s4_m0/panel_report_m0-panels.csv`.

| Stage | Weeks | Pooled | Week 1 | Week 2 | Week 3 | Week 4 | no_history | new_article |
|---|---|---|---|---|---|---|---|---|
| the union recall at depth 800 | T1–T4 | **0.4853** | 0.4617 | 0.4848 | 0.4883 | 0.5101 | 0.3850 | 0.4890 |
| | V1–V4 | 0.4530 | 0.4458 | 0.4705 | 0.4554 | 0.4409 | 0.3432 | 0.4110 |
| the panel's Recall@300 | T1–T4 | **0.3811** | 0.3733 | 0.3827 | 0.3770 | 0.3925 | 0.2762 | 0.4332 |
| | V1–V4 | 0.3318 | 0.3141 | 0.3456 | 0.3303 | 0.3395 | 0.2213 | 0.3279 |
| the retention (300 of 800) | T1–T4 | **0.7852** | 0.8085 | 0.7895 | 0.7720 | 0.7695 | 0.7173 | 0.8860 |
| | V1–V4 | 0.7325 | 0.7046 | 0.7344 | 0.7253 | 0.7700 | 0.6449 | 0.7978 |

- **The union holds more of T's labels than of V's**: +7.12% pooled, +18.99% on the new articles (derived).
- **The pre-ranker keeps more of them**: the retention is 0.7852 against 0.7325, and 0.8860 against 0.7978 on the new articles. T4's retention (0.7695) equals V4's (0.7700).
- **Both slice gates of stage 3 hold on T** (each slice's retention at least 0.8 times the overall): the new-article slice is at 1.128 times, the no-history slice at 0.913 (derived).

**Table 93: the predictions, the descriptions and the Kaggle choice** (`final_eval_t_verdicts.csv`, applied by `final_eval.yaml`, not by judgement). The differences are relative, pooled over T1–T4. The pooled values behind them are the blend 0.041464, LightGBM alone 0.040898 and v1 0.039163.

| Kind | Name | First over second | Written before the evaluation | Measured | Weeks higher | Verdict |
|---|---|---|---|---|---|---|
| prediction (the advisor's) | `lightgbm_over_v1` | LightGBM alone over v1 | 2% to 4% | **+4.43%** | 4 of 4 | **above** |
| prediction (the advisor's) | `blend_over_lightgbm` | the blend over LightGBM alone | 0.5% to 1.5% | **+1.39%** | 4 of 4 | **inside** |
| description | `the_blend_holds` | the blend over LightGBM alone | at least 1% and higher in at least 3 weeks | +1.39% | 4 of 4 | **true** |
| description | `v2_is_above_v1` | the blend over v1 | at least 1% and higher in at least 3 weeks | +5.88% | 4 of 4 | **true** |
| Kaggle | `submission` | the blend unless it is below LightGBM alone | | +1.39% | | **the blend** |

- **LightGBM alone over v1 came above the advisor's range** (+4.43% against 2% to 4%).
- **The blend over LightGBM alone came inside its range** (+1.39%, below its +1.52% on V1–V4, as the prediction's note expected).
- **Both descriptions are true**: "the blend holds" and "v2 is above v1".
- **The Kaggle rule of `final_eval.yaml` gave the blend as the one submission.** the user's decision 1 of 2026-12-14 replaced that rule by two submissions, the blend and the LightGBM arm alone (§7.3).

**Table 94: v1 on the v2 runtime, against stage 1's record and against the evaluation**. The tick's own MAP@12 comes from the v1 state's `metrics.csv`. Stage 1's record is `results/t_phase_metrics.csv`, the M8 run (pooled: `results/t_phase_goals.csv`, G1, 0.039194).

| Week | The tick's own MAP@12 | The evaluation's v1 | Difference | Stage 1's record | v2 runtime over stage 1 |
|---|---|---|---|---|---|
| T1 | 0.035138669 | 0.035138669 | 0 | 0.034959976 | +0.51% |
| T2 | 0.040376251 | 0.040376251 | 0 | 0.040270233 | +0.26% |
| T3 | 0.039469852 | 0.039469852 | 0 | 0.039672827 | −0.51% |
| T4 | 0.042191824 | 0.042191824 | 0 | 0.042435136 | −0.57% |
| pooled | – | 0.039163223 | – | 0.039193597 | −0.08% |

- **The tolerance was 1.0e-9 relative.** Each tick's own value equals the evaluation's exactly (the same float in both tables), so v1's prediction sets were measured by the evaluation's code as the ticks measured them.
- **The sanity check against stage 1** (`scripts/m12_replay_compare.py --v2 --without-candidates` on the state's downloaded records; `results/v2_s5_m1/s1m1-v1-after-v4/comparison.csv`; threshold 1.0%, `docs/v1/mlops.md` §8.3): every acceptance quantity of T1–T4 is inside.
  - The recall of each channel is within 0.081% (R6 in T1). R1–R4 are exact in every T week.
  - The union recall is within 0.018%, and MAP@12 within 0.573% (T4).
  - Pooled over the eight weeks V1–T4, MAP@12 is 0.035924 against 0.035933 (−0.026%).
  - Both structural checks pass in every week.
- **The monitoring of v1's ticks raised flags and no alert** (`metrics.csv`, `configs/m12_monitoring.yaml` unchanged). Tick T1 flagged the share of top-popular articles in its output. Tick T2 flagged the recall of R3, R4 and R5 on T1.

**Table 95: the steps from v1 to the LightGBM arm alone to the blend, on T1–T4 and on V1–V4**. The values are relative differences of MAP@12 (derived from Table 91's values; per week, the same week's values). On V1–V4 the blend is the served model, seed 42's: its registered statistic, the mean of three seeds' blends, was +1.52% over LightGBM alone.

| Step | T1–T4 pooled | T1 | T2 | T3 | T4 | V1–V4 pooled | V1 | V2 | V3 | V4 | On T |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM alone over v1 | **+4.43%** | +5.00% | +3.53% | +5.09% | +4.18% | +4.53% | +3.21% | +4.61% | +3.29% | +7.02% | **holds** (−0.10 points; higher in every week of both) |
| the blend over LightGBM alone | **+1.39%** | +2.57% | +1.23% | +0.74% | +1.03% | +1.71% | +1.24% | +1.81% | +1.45% | +2.33% | **shrinks** (−0.32 points; −0.13 against the mean of three), higher in every week |
| the blend over v1 | **+5.88%** | +7.69% | +4.80% | +5.87% | +5.26% | +6.32% | +4.49% | +6.50% | +4.79% | +9.51% | shrinks by 0.44 points; higher in every week |
| DCNv2 alone over LightGBM alone | **−2.46%** | −2.93% | −2.45% | −3.33% | −1.16% | −1.06% | −0.73% | −1.76% | −1.58% | −0.25% | the gap widens |
| LightGBM alone over the pre-ranker's order | +11.38% | +10.71% | +12.13% | +12.90% | +9.81% | +13.05% | +14.19% | +14.08% | +11.99% | +12.07% | shrinks |

The same steps in the two slices. These are pooled over T1–T4; V1–V4 is given where it exists, and v1 has no slice value on V:

| Step | no_history, T1–T4 | no_history, V1–V4 | new_article, T1–T4 | new_article, V1–V4 |
|---|---|---|---|---|
| LightGBM alone over v1 | +2.72% (weeks −7.80% to +12.91%) | – | **+15.03%** (+10.35% to +21.44%) | – |
| the blend over LightGBM alone | +4.05% (−0.47% to +17.94%) | +0.31% | **+0.50%** (−2.15% to +3.08%) | +1.76% |
| the blend over v1 | +6.88% | – | +15.60% | – |
| DCNv2 alone over LightGBM alone | +4.05% (−11.66% to +34.54%) | −4.56% | **−3.42%** (−9.51% to +4.29%) | +0.17% |

- **The step to the LightGBM arm holds**: +4.43% on T against +4.53% on V. It is higher in every T week (+3.53% to +5.09%).
- **The step to the blend shrinks** from +1.71% (seed 42 on V; +1.52% the mean of three) to +1.39%. It stays higher in every T week, but only T1 (+2.57%), T2 (+1.23%) and T4 (+1.03%) pass 1% on their own.
  - In the new-article slice it shrinks most: from +1.76% to +0.50%, and it is lower in T2.
  - There, DCNv2 alone falls from +0.17% to −3.42% against LightGBM alone.
- **The no-history slice is small and noisy**: 5,395–5,940 queries a week, with weekly steps of −11.66% to +34.54%. Its pooled steps are reported, not read.

**m0's label-free table read against the result** (Table 89). **The paragraph below is an interpretation, not a finding: nothing was measured to test it.**
- **The facts from the result tables** (derived from the counts of `final_eval_t.csv` and `baselines_labels.csv`):
  - On T1–T4, 53.4% of the queries buy at least one new article (158,569 of 297,078), against 36.6% on V1–V4 (109,993 of 300,764). This agrees with the label-free table, where R7 is present on 14–18% of the panels' rows against 7–10%.
  - The no-history queries are 7.6% against 6.7%.
- **The new-article slice, which the result shows**: LightGBM alone is 15.03% above v1 there, against 4.43% overall. This may explain why the step from v1 held at V's size where the advisor expected it to shrink.
  - With more than half of the queries buying a new article, v2's sources for new articles have more to act on than on V: R7 in the union, R7's columns in F1, and the new-article features.
  - The pre-ranker's retention of new-article labels (0.8860 against 0.7978) points the same way.
  - **This cannot be checked against V**: v1's ticks record no slice value on V1–V4.
- **The shrinking of the blend's step**:
  - It comes from the new-article slice, where the DCNv2 arm loses most against LightGBM (−3.42% on T against +0.17% on V). The two arms read the same 69 columns, and 113 of the label-free table's 158 metrics have a T week outside V's range (more new articles, higher prices, fewer rows with a purchase history of the pair).
  - **A possible reason**: a network may extrapolate worse than trees outside its training range, since a tree's splits stop at the range's edges. The label-free table also showed both arms' score means lower in T4. Yet DCNv2's gap to LightGBM is smallest in T4 (−1.16%), so the shift of the scores alone does not explain it.
- **The higher prices and the fewer rows with a purchase history of the pair** show in no slice of their own. The two slices are cut by customer and by article, not by price or by pair, so the result says nothing about them.

**Table 96: the chains' records of the updates on T1–T3**. These were kept unread until the result table existed (the user's decision of 2026-12-09) and are reported here.
- The counts and steps come from `chain_r6.csv` and `chain_r12.csv` of m0's state, now copied into `results/v2_s5_m0/`.
- The losses come from the logs of the jobs `chain-r6` and `chain-r12` (R6's fine-tune lines to 4 decimals, R12's epoch lines).
- The checkpoint metadata of `chains/r6/{T1,T2,T3}/` holds R6's losses at full precision; the model files stay in the bucket.
- The row of the update on V4 (it predicts T1) was never blind and is shown for comparison.

| Chain | Update on | Predicts | New rows | Replay rows | Steps | Mean training loss | Alarm loss |
|---|---|---|---|---|---|---|---|
| R6 | V4 | T1 | 231,800 | 231,800 | 1,812 | 5.1678 | 5.3502 |
| R6 | T1 | T2 | 256,134 | 256,134 | 2,002 | 5.1522 | 5.7085 |
| R6 | T2 | T3 | 239,079 | 239,079 | 1,868 | 5.1369 | 5.5918 |
| R6 | T3 | T4 | 229,252 | 229,252 | 1,792 | 5.1254 | 5.5364 |
| R12 | V4 | T1 | 218,238 | 218,238 | 427 | 6.224149 | – |
| R12 | T1 | T2 | 240,562 | 240,562 | 470 | 6.208959 | – |
| R12 | T2 | T3 | 224,619 | 224,619 | 439 | 6.186601 | – |
| R12 | T3 | T4 | 214,949 | 214,949 | 420 | 6.163661 | – |

- **R6's alarm loss is higher on T1–T3's updates than on V4's**: 5.5364–5.7085 against 5.3502.
- **R6's training loss falls a little with each update**, and so does R12's.
- **R6's new rows equal those of v1's own R6 chain on the same weeks** (`twotower_chain.csv` of the v1 state). Both chains read the same week's purchases.
- **None of these values was used for anything.**

**The label reads of m1**, each recorded first:
- **v1's ticks**: 14 rows of `label_access.csv` in the v1 state (`results/v2_s5_m1/s1m1-v1-after-v4/`).
  - Tick T1 read V4's label sets (C2 evaluate, C3 sample) and T1's query list (O1).
  - Ticks T2, T3 and T4 each read the week before's label sets (C2, C3) and their own week's query list.
  - The close-only tick read T4's label sets (C2, C3).
- **The evaluation**: the gate's access row above, then T1–T4's label sets, once.

**Table 97: plan against actual** (`job_plan.csv`, committed before the first job; `jobs.csv`; computed, not the bill).

| Part | Planned, realistic – worst case, USD | Run time, s | Actual, USD | Against realistic |
|---|---|---|---|---|
| tick-T1 | 0.1956–0.3391 | 1,000 | 0.2174 | 1.11 |
| tick-T2 | 0.1956–0.3391 | 996 | 0.2165 | 1.11 |
| tick-T3 | 0.1956–0.3391 | 1,029 | 0.2237 | 1.14 |
| tick-T4 | 0.1956–0.3391 | 1,000 | 0.2174 | 1.11 |
| close-T4 (the close-only tick) | 0.0522–0.1043 | 213 | 0.0463 | 0.89 |
| t (the evaluation) | 0.0522–0.1304 | 212 | 0.0461 | 0.88 |
| **total** | **0.8868–1.5911** | **4,450** | **0.9672** | **1.09** |

- **Against the plan and the cap**: m1 cost 1.09 of its realistic plan, 0.61 of its worst case and 0.32 of its cap of 3 USD (derived).
- **The ticks ran longer than planned**: 996–1,029 s against 15 minutes. The plan took v2-s1-m1's mean of 901.5 s on V1–V4, whose range was 756–1,030 s; the T ticks ran at the top of that range.
- **Hours and wall clock**: 1.236 CPU hours and no GPU (derived from `jobs.csv`). The wall clock was 1.39 h (derived: 14:11:05 to 15:34:12 UTC on 2026-12-09).

**The limits of m1**:
- **The T weeks are used data** (above).
- **One evaluation of one seed**: the served DCNv2 is seed 42's. The blend's +1.39% over LightGBM alone on T is one blend's; no seed spread was measured on T.
- **The slices of v1 on V1–V4 do not exist**, so the reading of the new-article slice above cannot be checked against V.

### 7.3 v2-s5-m2: the full-customer run of the Kaggle week and the two late submissions

**No metric of the Kaggle week (K) exists in the project.** K has no labels: the last purchase in the data is on 2020-09-22, the day before K's anchor. m2 wrote the two files of the late submissions, `submission_v2_blend.csv` and `submission_v2_lightgbm.csv`. They are in m2's state (`states/s5m2-kaggle/submission/`), not in the repository. The agent submitted them on 2026-12-16 UTC, once each, on the user's decision of 2026-12-15 (`docs/decisions.md`, 2026-12-16). Their scores were read in m4 by `scripts/v2_kaggle_verdict.py`, from `configs/v2/kaggle.yaml` (the Private score counts; d = first / second − 1 against ±0.01): Tables 111–113 at the end of this section.

**The design** (`docs/proposal.md` §5.15; `configs/v2/kaggle.yaml`, committed before m2's first job with the user's approval of phase 1):
- **K**: anchor 2020-09-23, every customer of `sample_submission.csv` (1,371,980), trained as every week before it on T1–T4.
- **The path**: m0's stage-5 path by import, unchanged, on m2's state. The only new code is for a week without labels, the full customer list, the shards, the two files, their checks and the verdict script.
- **18 shards** of 76,222 customers (the last 76,206), cut by `customer_idx`. Each is a week of its own for m0's code, and K's models are trained once and read by every shard.
- **The rehearsal**: the same path at T4's anchor with m0's frozen models of T4, on R01 and R02 (the customers of K01 and K02), compared with m0's frozen files for T4's buyers among them.

**The run** (`jobs.csv`):
- 50 jobs on 2026-12-13 UTC, all from the two images of `b9dc16a` (tag `image-v2-s5-m2`, pushed after the commit's ci passed).
- **The order**: the rehearsal (6 jobs), then K's training (7 jobs), then shard K01 alone with its DCNv2 part and the plan check, then K02–K18 on three CPU queues with their DCNv2 parts on the T4, and the submission job last.
- **No job failed, stopped or ran again**, and every check passed.
- **Memory**: a shard's step peaked at 4.51–4.92 GB, the highest in a wide-table step (K14), against the line of 25.0 GB of `c4-highcpu-16` (`kaggle_timing_*.csv`).
- **The state** `states/s5m2-kaggle`: 7,776 objects, 100,519,034,449 bytes at the end of m2 (`infra/operate.sh v2-state-size`).

**Table 98: K's training** (the records of m2's state; the losses of the chains from the update lines of the jobs `chain-r6` and `chain-r12`). Every model was trained once, on T1–T4, by the locks' settings. K's training sets hold T weeks; m1's evaluation is done, so m0's blind-records rule no longer applies, and the counts and losses are reported.

| Model | Trained on | Rows | Steps, trees or epochs | Training loss | Time |
|---|---|---|---|---|---|
| R6's chain, one update from m0's model that predicts T4 (`chain_r6.csv`) | T4's purchases | 215,083 new and 215,083 replay | 1,682 steps (2 epochs) | 5.1219; alarm loss 5.4895 | 28.8 s |
| R12's chain, the same (`chain_r12.csv`) | T4's purchases | 201,022 new and 201,022 replay | 393 steps (1 epoch) | 6.152198 | 32.9 s |
| R5's one fit at K's anchor (`frozen_generation_K.csv`) | the purchases before K's anchor | 740,816 of 1,371,980 customers with factors, 51,146 articles | – | – | 58.7 s |
| T4's pre-ranker samples (`prerank/T4/samples.json`) | m0's T4 table at depth 800, T4's label sets | seed 42, 160 drawn, 40 kept | – | – | – |
| T4's ranker samples (`ranking/T4/samples.json`) | m0's T4 wide table, T4's label sets | 20,695,200 | – | – | – |
| the pre-ranker of K (`prerank_search/m0-models/K.json`) | the samples of T1–T4 | – | 50 trees (lambdarank, the lock's) | – | read 14.5 s, trained 23.6 s |
| S2-f1 of K (`final_test/lgb_model/K.json`) | the ranker samples of T1–T4 at 40 negatives | 13,583,845, of which 334,584 positive | 1,000 trees, read at 600 | – | trained 403.9 s |
| C of K, seed 42 (`final_test/dcn_model/K.json`) | the same rows, on the T4 | 13,583,845 | 3 epochs of 3,371 batches | 2.7029, 2.6754, 2.6622 | trained 264.3 s |

- **The chains' updates are in the range of the T updates' records** (Table 96): R6's new rows on T4 (215,083) are the fewest of the five weeks, its training loss continues the slow fall (5.1254 on T3, 5.1219 on T4), and its alarm loss (5.4895) lies between V4's 5.3502 and T1–T3's 5.5364–5.7085. R12's loss falls likewise, from 6.163661 to 6.152198.
- T4's ranker samples are the whole panel of T4 with its labels (68,984 queries × 300 rows, derived); the 40 negatives a positive are drawn when the ranker trains, as in m0.

**Table 99: the rehearsal** (`rehearsal_inputs_r-compare.csv`, `rehearsal_outputs_r-compare.csv`, `rehearsal_status_r-compare.csv`). It compared 7,698 of T4's buyers in R01 and R02 (at least 5,000 required) with m0's frozen files of T4. The rule (`configs/v2/kaggle.yaml`): float noise from the batch composition is accepted within tol = 1.0e-6 × max(1, |m0's value|); a structural difference is not. **Status: passed.**

| What was compared | Rows or buyers | Bit-equal | Largest difference | Result |
|---|---|---|---|---|
| R6's user vectors | 7,698 buyers | 1.000000 | 0 | pass |
| R12's user vectors (the buyers with a history) | 7,079 buyers | 1.000000 | 0 | pass |
| R1, R2, R3, R5, R6 and R7: pairs, ranks and scores | 769,800; 193,982; 281,325; 637,800; 10,392,300; 769,800 rows | 1.000000 each | 0 | pass: 0 pairs only on one side, 0 ranks moved |
| the table's `tt_dot`, `seq_dot` and four float-sum columns | 5,931,456 rows each | 1.000000 | 0 | pass |
| the same six columns in the wide table | 2,309,400 rows each | 1.000000 | 0 | pass |
| the panel: the same 300 pairs | 7,698 of 7,698 buyers | – | – | 1.000000 (reported only) |
| the LightGBM arm's Top-12, the same ordered list | 7,698 of 7,698 | – | – | 1.000000 against at least 0.99: pass |
| the blend's Top-12, the same ordered list | 7,698 of 7,698 | – | – | 1.000000 against at least 0.99: pass |
| buyers with bit-equal panel rows whose LightGBM scores or Top-12 differ | 7,698 such buyers | – | – | 0 exceptions: pass |
| DCNv2's scores on the rows with bit-equal inputs | 2,309,400 rows | – | – | 0 outside 1.0e-5: pass; no row had other inputs |

- **Nothing differed, not even in the last bit.** The places where the design expected float noise from the larger query set gave m0's values: R6's and R12's user vectors in batches of other customers, R7's scores, R5's and R6's selection in chunks of queries, the float sums, and DCNv2's scores in blocks of other rows. So the rehearsal found no dependence on which other customers are queried. The tolerances of the rule were never used.
- **What the rehearsal does not cover**: K's own models (trained once, Table 98) and R5's rows of K. m0 kept R5's factors of T4's buyers only, so the rehearsal's other customers got no R5 row (`shards_r-base.csv`: 3,167 and 3,211 customers with factors). K's R5 rows are checked separately, below.

**R5's rows of K** (the user's check 2; `final_test_checks_shard-K01-r5.csv`, in shard K01 before its plan check): all 41,339 customers of K01 with a factor row in K's fit have R5 rows, 0 missing. For 1,000 sampled R5 rows, the largest |stored score − the dot product of the kept factors| is 1.01e-7, and 0 rows are outside tol. **Pass.** Every shard holds 40,975–41,339 customers with R5 factors (`shards_k-base.csv`).

**Table 100: the structural checks of the two files** (`submission_checks_submission.csv`, written by a reader separate from the writer, `hmrec.kaggle.file_check`; `submission_files_submission.csv`). **Every check passed for both files.**

| Check | the blend | the LightGBM arm alone |
|---|---|---|
| the header `customer_id,prediction` | pass | pass |
| 1,371,980 rows in the order of `sample_submission.csv` (so the sample's set of ids) | pass: 0 rows out of order | pass: 0 |
| each prediction: 12 distinct ids separated by one space | pass: 0 rows with another field count, spacing, count or a repeated id | pass: 0 |
| each id 10 characters with the leading zero and present in `articles.csv` | pass: 0 ids of another length, 0 unknown | pass: 0 |
| every customer has 12 predictions | pass: 0 customers with fewer | pass: 0 |
| the round trip (the user's check 3): the ids mapped back to `customer_idx` and `article_idx` equal the shards' Top-12 arrays, row r being `customer_idx` r | pass: 0 customers differ | pass: 0 |
| size, bytes | 270,280,083 | 270,280,083 |
| sha256 | `11d5d2e526d28113c5cba814604ce238d3562422a0e1ab2d4aa4b7958b6b2550` | `c3059c39988d432229223cc19d278bd15add35dcfa5b1324444582df1331a842` |

The two files have the same size because every row has the same length (a 64-character customer id, a comma, 12 ids of 10 characters and 11 spaces).

**Table 101: the label-free table of K** (`label_free_k_submission.csv`: 17 statistics for K, for each of the 18 shards, for K's predictions restricted to the 68,984 customers who bought in T4, and for m0's frozen predictions of T4; no label is read, and nothing passes or fails). "Without history" is no purchase before the week's anchor; a new article is first sold at most 28 days before the anchor.

| Statistic | K (1,371,980 customers) | the 18 shards, min–max | K, the customers who bought in T4 | T4's frozen predictions |
|---|---|---|---|---|
| candidates at depth 800 a customer | 743.6 | 743.4–743.8 | 771.5 | 769.3 |
| panel rows a customer | 300 | 300 | 300 | 300 |
| R1 / R6 / R7 rows a customer | 100 / 1,350 / 100 | the same | 100 / 1,350 / 100 | 100 / 1,350 / 100 |
| R2 / R3 / R5 rows a customer | 9.2 / 14.4 / 54.0 | 9.1–9.3 / 14.2–14.5 / 53.8–54.2 | 27.0 / 41.6 / 100.0 | 24.5 / 35.8 / 82.5 |
| share without history | 0.0071 | 0.0065–0.0077 | 0 | 0.0808 |
| new articles in the Top-12s: blend / LightGBM | 0.304 / 0.299 | 0.302–0.305 / 0.298–0.301 | 0.355 / 0.343 | 0.390 / 0.415 |
| distinct articles in the Top-12s: blend / LightGBM | 20,646 / 21,267 | 9,484–9,661 / 9,685–9,862 | 17,197 / 17,570 | 12,311 / 12,403 |
| share whose first article is the most common first article: blend / LightGBM | 0.092 / 0.081 | 0.090–0.096 / 0.080–0.084 | 0.011 / 0.008 | 0.165 / 0.157 |
| articles the two files share a customer | 10.45 | 10.45–10.46 | 10.65 | 10.39 |

What the table shows:
- **The shards are alike.** Every statistic of a shard lies within a narrow band around K's (candidates 743.4–743.8 a customer), as expected for shards cut by `customer_idx`.
- **Most of K's customers are not recent buyers.** R5 has factors for 54.0% of them, and R2 and R3 give 9.2 and 14.4 rows a customer, against 27.0 and 41.6 for the customers who bought in T4. The share without any purchase is 0.71% (9,699 customers, `kaggle_customers.csv`).
- **The customers who bought in T4 get, in K, inputs close to their own in T4.** The candidates (771.5 against 769.3) and the R2 and R3 rows are near; R5's rows are 100 for all of them, since all have factors in K's fit (at T4's anchor, 8.1% of them had no history).
- **The Top-12s of K hold fewer new articles than T4's** (0.304 against 0.390 for the blend). For K's T4 buyers the share is between the two (0.355).
- **Few of the recent buyers start with the most common article**: 1.1% of K's T4 buyers under the blend, against 9.2% of all of K and 16.5% of T4's buyers in T4's frozen predictions. **This is an interpretation, not a finding:** a customer who just bought has repurchase and sibling candidates of their own, so their first article is more personal than a no-history query's. Nothing was measured to test it.
- **The two files differ little**: they share 10.45 of 12 articles a customer in K, against 10.39 in T4's frozen predictions. On T1–T4 the blend was 1.39% above the LightGBM arm (§7.2).

**The label reads of m2**, each recorded first (`label_access_*.csv` of m2's state):
- **T4's purchases**, read once by each chain's update, R6's and R12's (`label_access_chain_r6.csv`, `label_access_chain_r12.csv`).
- **T4's label sets**, read twice by `samples-T4`, for K's pre-ranker samples and K's ranker samples. The reads went through `hmrec.eval.k_train_labels` with the purpose `KAGGLE_TRAINING_LABELS_PURPOSE` (`label_access_samples-T4.csv`). **T4's labels are training labels here for the first time.**
- **T1–T3's labels were not read again**: their samples are m0's files.
- **The rehearsal read no label**: T4's buyers are m0's frozen T4 query list, read as a file.
- **K has no labels.**

**Table 102: plan against actual** (`job_plan.csv`, written in phase 1 before any job; `plan_checks.csv`; `jobs.csv`; computed, not the bill).

| Part | Planned, realistic – worst case, USD | Jobs | Run time, s | Actual, USD | Against realistic |
|---|---|---|---|---|---|
| r-base | 0.0261–0.0522 | 1 | 30 | 0.0065 | 0.25 |
| r-shard-R01, R02 | 0.3260–0.4956 | 2 | 1,360 | 0.2956 | 0.91 |
| r-dcn-R01, R02 | 0.1119–0.2239 | 2 | 362 | 0.0844 | 0.75 |
| r-compare | 0.0391–0.0782 | 1 | 181 | 0.0393 | 1.01 |
| k-base | 0.0391–0.0782 | 1 | 151 | 0.0328 | 0.84 |
| chain-r6 | 0.0350–0.0700 | 1 | 120 | 0.0280 | 0.80 |
| chain-r12 | 0.0280–0.0560 | 1 | 91 | 0.0212 | 0.76 |
| samples-T4 | 0.0391–0.0782 | 1 | 151 | 0.0328 | 0.84 |
| prerank-K | 0.0391–0.0782 | 1 | 91 | 0.0198 | 0.51 |
| lgb-K | 0.1435–0.2087 | 1 | 513 | 0.1115 | 0.78 |
| dcn-K | 0.0979–0.1539 | 1 | 302 | 0.0704 | 0.72 |
| shard-K01 … K18 | 2.9343–4.4601 | 18 | 12,373 | 2.6893 | 0.92 |
| dcn-K01 … K18 | 1.0074–2.0148 | 18 | 3,652 | 0.8516 | 0.85 |
| submission | 0.0782–0.1565 | 1 | 725 | 0.1576 | 2.02 |
| contingency (worst case only) | 0–0.3597 | 0 | | 0 | |
| **total** | **4.9447–8.5642** | **50** | **20,102** | **4.4410** | **0.90** |

- **Against the plan and the cap**: m2 cost 0.90 of its realistic plan, 0.52 of its worst case and 0.44 of its cap of 10 USD (derived).
- **The plan check after K01** (`plan_checks.csv`): K01's job ran 603 s against 750 planned, its largest step peak was 4.77 GB, and dcn-K01 ran 211 s against 240. With 0.9227 USD spent, the projection was 4.0655 USD, and the other 17 shards were run.
- **The shards**: their jobs ran 603–724 s (12.5 minutes planned), their steps 553–655 s in all; the wide table (153–192 s) and the pre-ranking table (121–141 s) took the most (`kaggle_timing_*.csv`). K01 ran alone; the others ran three at a time and took 663–724 s a job.
- **The submission part is the one part above its worst case**: 725 s against 6 minutes planned and 12 worst, 0.0011 USD above. Writing the two files took 61 s. The checks and the label-free table took 654 s (derived from the job's log times). The plan priced the reading of the 36 Top-12 files only; the label-free table also reads every shard's pre-ranking table, panel and channel files, which the plan did not price. The part was the last of m2: nothing was left to stop, and the milestone's total stayed at 0.52 of its worst case.
- **Hours and wall clock**: 1.258 GPU hours and 4.326 CPU hours (derived from `jobs.csv`: 4,527 s and 15,575 s). The wall clock was 3.23 h (derived: 15:01:38 to 18:15:19 UTC on 2026-12-13).
- **Stage 5 so far**: 93 jobs, 8.0253 USD of its cap of 20 (derived). **v2 so far**: 338 jobs, 22.133 GPU hours, 53.884 CPU hours, 60.7434 USD of the budget of 100 USD (§9).

**One breach of the user's rule for the files, after the run.** To copy m2's records, the laptop ran `infra/operate.sh v2-download-records states/s5m2-kaggle`. That command takes every CSV of a state, so it also began to copy the two files. It was stopped by hand within minutes. Two partial temporary copies, 254,524,273 and 223,826,248 bytes, stayed on the laptop in `artifacts/v2_cloud/states/s5m2-kaggle/submission/`, a folder git ignores; nothing entered the repository. The command now excludes the folder `submission/`, with a test (`tests/unit/test_infra_rules.py`). AGENTS.md §3.4 forbids deleting under `artifacts/`, so the two partial copies were left for the user's decision (`docs/decisions.md`, 2026-12-14). On 2026-12-15 the user decided to remove them, as a one-time exception to that rule, and they were removed; nothing else was (`docs/decisions.md`, 2026-12-15).

**The limits of m2**:
- **K has no labels, so no metric of K exists in the project.** The two Kaggle scores, read in m4 (below), are the only measure of these predictions.
- **One week.** The Kaggle scores describe one week of 2020, with no spread over weeks or seeds.
- **Kaggle scores only the customers who buy in K.** The predictions of everyone else change no score: about 95% of the customers if K has as many buyers as T4 (derived: 68,984 of 1,371,980).
- **The two scores are not compared with the pooled T1–T4 result** (§7.2): another week, another set of customers, and the Kaggle leaderboard's own MAP@12.
- **T1–T4's labels are training labels here.** K's models learned from the four weeks the final test measured, as every week's models learned from the four weeks before it.
- **The rehearsal covers the path, not K's models.** It ran at T4's anchor with m0's models; K's models were trained once and checked by their records (Table 98) and by R5's check in K01.

**The scores and the verdict (v2-s5-m4, 2026-12-17).** The four scores were recorded on 2026-12-16 from Kaggle's submissions listing (`docs/decisions.md`). `scripts/v2_kaggle_verdict.py` read them unchanged by `configs/v2/kaggle.yaml`, whose readings and predictions were fixed on 2026-12-14, before any score existed. The Private score counts; the Public score is recorded only. Nothing was reselected, retuned, relocked or resubmitted after the scores.

**Table 111: the scores, next to v1's** (`results/v2_s5_m4/kaggle_verdict.csv`, `kaggle_position.csv`; v1's from `docs/v1/decisions.md`, 2026-11-19 and 2026-11-20). The position is where a Private score would stand on the final private leaderboard, found the way v1's was: the leaderboard's recorded Private scores above it, plus one. v1 recorded the first ones from the Kaggle CLI on 2026-11-19: 0.03792, 0.03741, 0.03623, 0.03563, of 2,954 teams.

| Submission | Private | Public | Recorded scores above the Private score | Where it would stand |
|---|---|---|---|---|
| v2, the blend (`submission_v2_blend.csv`, ref 59963730) | **0.03714** | 0.03624 | 0.03792, 0.03741 | **position 3 of 2,954: late submission, not an official rank** |
| v2, the LightGBM arm alone (`submission_v2_lightgbm.csv`, ref 59963758) | 0.03700 | 0.03602 | 0.03792, 0.03741 | position 3 of 2,954: late submission, not an official rank |
| v1, the locked system of stage 1 (ref 58521284) | 0.03600 | 0.03548 | 0.03792, 0.03741, 0.03623 | position 4 of 2,954 (v1's record; the same count gives it) |
| v1's DeepFM, stage 2 of v1 (ref 58603890), for reference | 0.03588 | 0.03492 | the same three | position 4 (v1's record) |

- **Kaggle does not rank a late submission**, and these were made years after the competition ended, so the position is not comparable with a rank of 2022 (as v1's entry says).
- **v1's score is stage 1's system on the laptop**: the lock, R6 fine-tuned on T4, the ranker trained on T1–T4 with 500 trees. On T1–T4 the comparisons use v1 on the v2 runtime, which equals stage 1's record within 0.08% (Table 94).

**Table 112: the two readings and the two predictions** (`kaggle_verdict.csv`; d = first / second − 1 of the Private scores; the readings: d ≥ +1% "above on the Kaggle week", −1% < d < +1% "cannot be told apart on this week", d ≤ −1% "below on the Kaggle week").

| Pair | d, Private | Reading | The advisor's prediction | Against it | d, Public (recorded only) |
|---|---|---|---|---|---|
| the blend over v1's recorded submission | **+3.17%** | **above on the Kaggle week** | +3% to +7% | **inside** | +2.14% |
| the blend over the LightGBM arm alone | **+0.38%** | **cannot be told apart on this week** | 0% to +1.5% | **inside** | +0.61% |

**Table 113: the same steps on the Kaggle week, on T1–T4 and on V1–V4.** Each is read by its own rule; the single Kaggle week's numbers are not compared with the pooled values (another week, another set of customers, Kaggle's own MAP@12 over the customers who buy in K). T1–T4 and V1–V4 are Table 95's; on V1–V4 the blend is the served model, seed 42's.

| Step | the Kaggle week, Private | its reading (`configs/v2/kaggle.yaml`) | T1–T4, pooled | its reading (`configs/v2/final_eval.yaml`) | V1–V4, pooled | On the unseen week |
|---|---|---|---|---|---|---|
| the blend over v1 | +3.17% | above on the Kaggle week | +5.88%, higher in 4 of 4 weeks | "v2 is above v1": true | +6.32%, higher in 4 of 4 weeks | **holds** |
| the blend over the LightGBM arm alone | +0.38% | cannot be told apart on this week | +1.39%, higher in 4 of 4 weeks | "the blend holds": true | +1.71% (the registered mean of three seeds' blends: +1.52%), higher in 4 of 4 weeks | **does not hold** |
| the LightGBM arm alone over v1 (derived; not a pair of the config) | +2.78% | above, by the same thresholds | +4.43%, higher in 4 of 4 weeks | the prediction of 2% to 4%: above it | +4.53%, higher in 4 of 4 weeks | holds |

- **What holds on the unseen week**: v2 is above v1, the blend and the LightGBM arm alone each by more than 1%.
- **What does not hold**: the blend's step over the LightGBM arm. On T1–T4 and V1–V4 it was above 1% and higher in every week; on the Kaggle week the two files cannot be told apart. They share 10.45 of 12 articles a customer in K (Table 101), against 10.39 in T4's frozen predictions.
- **Both predictions came inside their ranges.** The blend over v1, +3.17%, is near the low end of +3% to +7%.
- **One week, one seed.** No spread over weeks or seeds exists for the Kaggle week, and its two scores are its only measure.

### 7.4 v2-s5-m3: the depth-1,500 follow-up

**Added after the T weeks were opened; one configuration; reported only.** Nothing was reselected, retuned or relocked, whatever the result. The three locks, the frozen configs and the Kaggle files are unchanged, and m1's evaluation, gate and result table were not used or touched.

**The question** (the user's task of 2026-12-15; `docs/proposal.md` §5.16): had the pre-ranker's lock said depth 1,500 instead of 800, would the LightGBM arm's MAP@12 be higher?

**The design** (`configs/v2/depth_followup.yaml`, committed before m3's first job; approved as designed on 2026-12-16, with m3's cap raised to 10 USD):
- **The only variable is the pre-ranker's depth**: 1,500, the whole locked union, instead of 800. m3's view of m0's path replaces the depth in memory. Neither `configs/v2/ranking.yaml` nor the pre-ranker's lock is edited.
- **The pre-ranker**: the lock's run A (38 columns, 50 trees), trained at 1,500 on the four weeks before each target and cut at 300 a query. The F weeks' panels are run A's kept scores at 1,500, after F4's model was trained again by m3's code and gave the same scores on all 119,921,623 rows of F4 (`depth_checks_panels-F.csv`).
- **The ranker**: S2-f1 (v1's hyperparameters on F0+F1), trained to 1,000 trees and read at 600. Seeds 42, 43 and 44 on V1–V4 change only LightGBM's `seed`, as in v2-s4-m3; T1–T4 use seed 42. There is no DCNv2 arm and no blend.
- **The control is the record, not a new run**. On V1–V4 it is S2-f1 at 600 trees with seeds 42, 43 and 44: 0.034208, 0.034068 and 0.034043 (§6.5). On T1–T4 it is the lock's LightGBM arm, seed 42: 0.040898 (§7.2).
- **The readings**, fixed in the config before any result:
  - d = (the 1,500 value) / (the control's) − 1, on MAP@12 pooled by query: the mean of three seeds on V, seed 42 on T.
  - The depth "helps" if d ≥ +1% and the 1,500 value is higher in at least 3 of 4 weeks. It "hurts" if d ≤ −1%. Otherwise the reading is "no detectable effect".
  - The noise yardstick is S2-f1's seed spread at 600 trees, 0.48% (§6.5).
- **The predictions**, written before any result: V pooled −0.5% to +0.5%; T pooled 0% to +1%; the new-article slice, pooled, +1% to +3% on V and on T.

**Table 103: the control check.** It ran first: m3's own code at depth 800 for V4, on a state of its own (`states/s5m3-depth-control-2`), compared with stage 4's files and the lock's model (`results/v2_s5_m3/s5m3-depth/depth_checks_c-*.csv`). m3 would have stopped on any difference. **Passed.**

| Step at 800, by m3's code | Compared with | Result |
|---|---|---|
| V4's pre-ranking table and the pre-ranker's samples, from the copied sources | stage 4's files | equal: 15 parts each, 0 float sums not bit-equal |
| V4's pre-ranker, trained on the frozen samples of F4 and V1–V3 | stage 4's model | sha256 `79920b4f…` equal |
| its panel | stage 4's panel | equal: 15 parts, 0 float sums not bit-equal |
| V4's wide table of that panel | stage 4's | equal: 15 parts, 0 float sums not bit-equal |
| S2-f1 seed 42, trained on the frozen wide tables and samples of F4 and V1–V3 | the lock's LightGBM model of V4 | sha256 `4c2db164…` equal |
| V4's sum of AP@12 at 600 trees | the record (lock-lightgbm, V4, at 600) | 2681.126988519237 on 72,035 queries in both; difference 0 (tolerance 1e-9) |

**The run** (`results/v2_s5_m3/jobs.csv`):
- **43 jobs on 2026-12-16 UTC**, 13:18 to 17:55, all on `c4-highcpu-16` with 13 threads, up to three at a time. There were 40 parts; 3 of them ran twice after a bug in m3's new code was fixed (below).
- **The checks of the parts at 1,500** (`depth_checks_*.csv`) all passed:
  - each week's sources were copied from the frozen states with their sha256;
  - each week's table at 1,500 holds, among its rows at depth ≤ 800, exactly the frozen table at 800. In V1 that is 64,482,704 of 122,389,008 rows, with 0 float sums not bit-equal;
  - every sample is aligned with its wide table, and stage 4's checks of every wide table passed.
- **The 800 side of every stage value was computed again** by m3's evaluation, from the frozen tables and panels, and equals its record: 45 values on V (largest difference 2.2e-16, against stage 4's panel report) and 36 on T (difference 0, against m1's result table).
- **Memory**: every step of the other parts peaked at 5.32 GB at most, V4's table at 1,500 (`prerank_generation_*.csv`, `wide_generation_*.csv`, `depth_timing_*.csv`). After the fix below, the evaluation peaked at 7.01 GB on V and 6.73 GB on T. The line is 25.0 GB.

**What was rerun, and why** (`docs/decisions.md`, 2026-12-17). Each failure was a bug in m3's new code, fixed and run again as the user's stop conditions allow:
1. **`c-week-V4`** (image `image-v2-s5-m3`, `de40fe6`) stopped with `KeyError: 'n_articles'`: the copy of a source wrote a record without the source record's fields. The copy now keeps every field. Its three incomplete copies stay in `states/s5m3-depth-control`, which is never written again, and the control check moved to `states/s5m3-depth-control-2`. No label was read.
2. **`c-prerank-V4`** (`image-v2-s5-m3-3`, `8d615dd`) committed its model and panel, then stopped in its file rows: they named a folder of the control state relative to m3's main state. The rows now name a folder by its key below the bucket. The rerun found the committed model and panel, checked them against their records and reused them.
3. **`eval-V`** (`image-v2-s5-m3-4`, `af3dc35`) wrote its three tables, then stopped at the memory line, with a true peak of 25.56 GB against 25.0. Its usage counts joined the whole table at 1,500 (about 120 million rows a week) with the panel and with each seed's Top-12.
   - The fix finds a pair's depth by binary search over the table's sorted keys. It gives the same integer counts, and a test compares them with the joins on a random table.
   - The memory line is now checked before anything is written, so an `eval-T` that passed it would have written nothing and kept m3's T door open.
   - The rerun (`image-v2-s5-m3-5`, `2dd9156`) peaked at 7.01 GB. Each of its three tables held exactly the rows it computed, so nothing was replaced, and it then wrote its part row. **`eval-T` ran once, on the same image.**
- **`image-v2-s5-m3-2`** (`aa0b7d9`) was built and never used. The control check ran on two images: `c-week-V4` on `-3`, the rest on `-4`. They differ only in how a file row names its folder.

**Table 104: MAP@12 at the two depths** (`depth_values_eval-V.csv`, `depth_values_eval-T.csv`; the 800 column is the record; d derived).

| Weeks | Seeds | 800, the record | 1,500 | d |
|---|---|---|---|---|
| V1 | the mean of 42, 43, 44 | 0.031041 | 0.031083 | +0.14% |
| V2 | the mean | 0.032637 | 0.032703 | +0.20% |
| V3 | the mean | 0.036194 | 0.036206 | +0.04% |
| V4 | the mean | 0.037097 | 0.037165 | +0.18% |
| **V1–V4 pooled** | **the mean** | **0.034106** | **0.034154** | **+0.14%** |
| V1–V4 pooled | 42 | 0.034208 | 0.034178 | −0.09% |
| V1–V4 pooled | 43 | 0.034068 | 0.034087 | +0.06% |
| V1–V4 pooled | 44 | 0.034043 | 0.034197 | +0.45% |
| T1 | 42 | 0.036894 | 0.037102 | +0.56% |
| T2 | 42 | 0.041802 | 0.041924 | +0.29% |
| T3 | 42 | 0.041478 | 0.041506 | +0.07% |
| T4 | 42 | 0.043956 | 0.044050 | +0.22% |
| **T1–T4 pooled** | **42** | **0.040898** | **0.041014** | **+0.28%** |

**Table 105: the readings and the predictions** (`depth_readings_eval-V.csv`, `depth_readings_eval-T.csv`, applied by the config, not by judgement).

| | Statistic | 800 | 1,500 | d | Weeks higher | Rule or range | Verdict |
|---|---|---|---|---|---|---|---|
| **reading, V1–V4** | the mean of three seeds' pooled MAP@12 | 0.034106 | 0.034154 | +0.139% | 4 of 4 | helps: ≥ +1% and ≥ 3 weeks; hurts: ≤ −1% | **no detectable effect** |
| **reading, T1–T4** | seed 42's pooled MAP@12 | 0.040898 | 0.041014 | +0.284% | 4 of 4 | the same | **no detectable effect** |
| prediction, V pooled | as the reading | | | +0.139% | | −0.5% to +0.5% | inside |
| prediction, T pooled | as the reading | | | +0.284% | | 0% to +1% | inside |
| prediction, V new-article | the mean of three seeds, the new-article slice | 0.027729 | 0.027546 | −0.662% | 1 of 4 | +1% to +3% | below |
| prediction, T new-article | seed 42, the new-article slice | 0.042119 | 0.042157 | +0.092% | 2 of 4 | +1% to +3% | below |

- **By the rule, depth 1,500 has no detectable effect** on V1–V4 or on T1–T4. Both values are higher in all four weeks, but both d are under the 1% of the rule and under the seed spread of 0.48%. On V one of the three seeds is lower at 1,500 (seed 42, −0.09%).
- **The two pooled predictions held; the two new-article predictions were wrong.** The new-article slice did not gain: −0.66% on V, +0.09% on T.

**Table 106: the stages at the two depths**, pooled by query (new-article by label) over the four weeks (`depth_values_eval-*.csv`, kind `stage`). The union recall is the share of the labels in the candidates at the depth; Recall@300 is the share in the panel; retention is Recall@300 / the union recall.

| Slice | Stage | V1–V4 at 800 | V1–V4 at 1,500 | T1–T4 at 800 | T1–T4 at 1,500 |
|---|---|---|---|---|---|
| all | union recall | 0.45304 | 0.58202 | 0.48529 | 0.60749 |
| all | Recall@300 | 0.33183 | 0.33634 (+1.36%) | 0.38106 | 0.38802 (+1.83%) |
| all | retention | 0.73247 | 0.57788 | 0.78523 | 0.63873 |
| new-article | union recall | 0.41096 | 0.55615 | 0.48899 | 0.62937 |
| new-article | Recall@300 | 0.32788 | 0.35486 (+8.23%) | 0.43323 | 0.47006 (+8.50%) |
| new-article | retention | 0.79785 | 0.63806 | 0.88596 | 0.74688 |
| no history | union recall | 0.34319 | 0.47695 | 0.38501 | 0.51491 |
| no history | Recall@300 | 0.22133 | 0.21986 (−0.67%) | 0.27615 | 0.27954 (+1.23%) |
| no history | retention | 0.64490 | 0.46096 | 0.71726 | 0.54290 |

- **The deeper union holds 25–28% more of the labels** (V +28.5%, T +25.2%, derived), and 35% (V) and 29% (T) more of the new-article labels. The pre-ranker keeps few of them in its 300: Recall@300 rises 1.36% (V) and 1.83% (T), and the retention falls from 0.73 to 0.58 on V.
- **The new-article Recall@300 rises most**, +8.2% on V and +8.5% on T, and that is where the predictions expected the gain. It did not reach the ranker's Top-12 (Table 105).

**Table 107: MAP@12 by slice**, pooled (V: the mean of three seeds; T: seed 42; `depth_values_eval-*.csv`; d derived).

| Slice | Queries, V / T | V1–V4 at 800 | at 1,500 | d | T1–T4 at 800 | at 1,500 | d |
|---|---|---|---|---|---|---|---|
| all | 300,764 / 297,078 | 0.034106 | 0.034154 | +0.14% | 0.040898 | 0.041014 | +0.28% |
| new-article | 109,993 / 158,569 | 0.027729 | 0.027546 | −0.66% | 0.042119 | 0.042157 | +0.09% |
| no history | 20,257 / 22,621 | 0.008376 | 0.008739 | +4.34% | 0.010698 | 0.011079 | +3.56% |

- The no-history slice is higher on both, with weekly d from +0.10% to +11.79% on V and +0.54% to +12.82% on T. It holds 6.7–7.6% of the queries (derived), and it is part of no reading or prediction.

**Table 108: the use of the rows beyond depth 800** (`depth_values_eval-*.csv`, kinds `usage` and `rows`).

| | V1–V4 | T1–T4 |
|---|---|---|
| table rows a query, at 800 / at 1,500 | 781.3 / 1,484.4 | 771.9 / 1,456.4 |
| the 1,500 panel's rows from beyond 800 | 6.76% (6,096,301 of 90,229,200); weeks 5.19–8.58% | 11.56% (10,299,969 of 89,123,400); weeks 9.04–12.83% |
| the 1,500 panel's rows that the 800 panel also holds | 89.46%; weeks 88.23–90.32% | 86.43%; weeks 85.27–88.42% |
| the Top-12 rows from beyond 800 | seed 42: 0.73%, 43: 0.77%, 44: 0.69%; seed 42's weeks 0.44–1.44% | seed 42: 0.89%; weeks 0.40–1.66% |

- **The ranker hardly uses the deeper rows.** About one panel row in 15 on V and one in 9 on T comes from beyond 800. Fewer than one Top-12 row in 100 does.
- The 1,500 panel shares 86–89% of its rows with the 800 panel. The rest of the difference, 3.8% of the panel on V and 2.0% on T (derived), is rows at depth ≤ 800 that the pre-ranker trained at 1,500 ranks into its 300 and the one trained at 800 does not.

**Table 109: the cost of depth** (`results/v2_s5_m3/depth_costs.csv`, from the records of `states/s4m0-ranking`, `states/s5m0-test` and `states/s5m3-depth`; seconds × 0.7824784 USD an hour, not the bill). Only the pre-ranking stage depends on the depth; the panel holds 300 rows a query at either depth, so the wide table and the ranker cost the same.

| Step, the sum of four weeks | V1–V4 at 800 | V1–V4 at 1,500 | × | T1–T4 at 800 | T1–T4 at 1,500 | × |
|---|---|---|---|---|---|---|
| the pre-ranking table | 731.7 s, 0.1590 USD | 1,107.9 s, 0.2408 USD | 1.51 | 649.6 s, 0.1412 USD | 1,063.5 s, 0.2312 USD | 1.64 |
| the pre-ranker's training (LightGBM's time only) | 88.9 s, 0.0193 USD | 232.7 s, 0.0506 USD | 2.62 | 99.5 s, 0.0216 USD | 216.0 s, 0.0469 USD | 2.17 |
| the panel step (score the table, keep 300) | 235.1 s, 0.0511 USD | 392.9 s, 0.0854 USD | 1.67 | no time recorded | 378.4 s, 0.0823 USD | – |

- **On V the three steps cost 1.64 times as much at 1,500**: 0.3768 against 0.2295 USD, or 0.037 USD a week more (derived). On T, the table and the training cost 1.71 times as much (0.2781 against 0.1628 USD; derived); stage 5's panels of T1–T4 recorded no time.
- **The panel step's two times cover different work.** At 800, stage 4's record times the copy, the reading and the scoring of the table. At 1,500, m3's timing row also covers the panel's check and commit.
- **For comparison**: the stage-5 path of a T week costs about 0.49 USD a week (§9, Table 3), so the extra 0.037 USD is about 7.5% of it (derived). It buys +0.14% (V) and +0.28% (T), under the seed spread.

**The label reads of m3**, each recorded first (`label_access_*.csv` of m3's two states, copied to `results/v2_s5_m3/`):
- **F1–F4 and V1–V4**, through stage 4's F/V door (`hmrec.ranking.answers`) with m3's purpose (`DEPTH_FV_LABELS_PURPOSE`):
  - V1–V4 once each by the week parts, for the pre-ranker's samples at 1,500;
  - F1–F4 and V1–V4 once each by `samples-FV`, for the ranker's samples;
  - V1–V4 twice by `eval-V`, once by the stopped run and once by its rerun;
  - V4 twice by the control check: `c-week-V4`'s samples and `c-compare`.
- **T1–T3 as training labels**, through m3's T door (`hmrec.eval.depth_t_labels`, `DEPTH_T_TRAINING_LABELS_PURPOSE`): once each by the week parts (the pre-ranker's samples) and once each by `samples-T` (the ranker's samples). T4's samples were never built.
- **T1–T4 once, by `eval-T`**, through the same door with `DEPTH_T_EVALUATION_LABELS_PURPOSE`, at `2dd9156`. Its values table now exists, so the door refuses another evaluation.

**Table 110: plan against actual** (`job_plan.csv`, written in phase 1 before any job; `jobs.csv`; computed, not the bill).

| Part | Planned, realistic – worst case, USD | Jobs | Run time, s | Actual, USD | Against realistic |
|---|---|---|---|---|---|
| c-week-V4 | 0.0782–0.1174 | 2 (1 failed) | 333 | 0.0724 | 0.93 |
| c-prerank-V4 | 0.0391–0.0587 | 2 (1 failed) | 182 | 0.0396 | 1.01 |
| c-wide-V4 | 0.0652–0.0978 | 1 | 272 | 0.0591 | 0.91 |
| c-lgb-V4 | 0.1500–0.2250 | 1 | 664 | 0.1443 | 0.96 |
| c-compare | 0.0261–0.0391 | 1 | 61 | 0.0133 | 0.51 |
| panels-F | 0.1565–0.2347 | 1 | 725 | 0.1576 | 1.01 |
| week-V1 … V4 | 0.5217–0.7825 | 4 | 1,720 | 0.3739 | 0.72 |
| week-T1 … T3 | 0.3912–0.5869 | 3 | 1,299 | 0.2823 | 0.72 |
| week-T4 | 0.1174–0.1761 | 1 | 302 | 0.0656 | 0.56 |
| prerank-V | 0.2347–0.3521 | 1 | 784 | 0.1704 | 0.73 |
| prerank-T | 0.2347–0.3521 | 1 | 724 | 0.1574 | 0.67 |
| wide-F1 … T4 | 0.8607–1.2911 | 12 | 3,472 | 0.7547 | 0.88 |
| samples-FV | 0.0717–0.1076 | 1 | 241 | 0.0524 | 0.73 |
| samples-T | 0.0326–0.0489 | 1 | 121 | 0.0263 | 0.81 |
| lgb-V1 … V4 | 1.4606–2.1909 | 4 | 5,947 | 1.2926 | 0.88 |
| lgb-T1 … T4 | 0.5738–0.8607 | 4 | 2,568 | 0.5582 | 0.97 |
| eval-V | 0.0913–0.1369 | 2 (1 failed) | 604 | 0.1313 | 1.44 |
| eval-T | 0.0652–0.0978 | 1 | 242 | 0.0526 | 0.81 |
| **total** | **5.1707–7.7563** | **43 (3 failed)** | **20,261** | **4.4038** | **0.85** |

- **Against the plan and the cap**: m3 cost 0.85 of its realistic plan, 0.57 of its worst case and 0.44 of its cap of 10 USD (derived). The three failed jobs cost 0.1183 USD (derived). `eval-V` came at 1.44 of its realistic plan because it ran twice, and stayed inside its worst case; no part passed its worst case.
- **Hours and wall clock**: 5.628 CPU hours and no GPU hour (derived: 20,261 s). The wall clock was 4.61 h (derived: 13:18:11 to 17:55:02 UTC on 2026-12-16), including two waits for a new image.
- **Stage 5 so far**: 136 jobs, 12.4291 USD of its cap of 20 (derived). **v2 so far**: 381 jobs, 22.133 GPU hours, 59.512 CPU hours, 65.1472 USD of the budget of 100 USD (§9).

**The limits of m3**:
- **It was added after the T weeks were opened.** It is a second look at T1–T4, after m1's evaluation, and T1–T4 is used data (§7.2). Its T result is one configuration, reported only.
- **It measured the LightGBM arm only.** The locked system, the blend with DCNv2, was not run at 1,500, so its value at 1,500 is unknown.
- **T has one seed.** On V the three seeds vary LightGBM's `seed` only, on one draw of the negatives.
- **The cut of 300 and the pre-ranker's settings were not varied.** Run A was locked after the F1–F4 results were seen (§5.3), and its kept F scores at 1,500 are the F panels here, as its scores at 800 are stage 4's.
- **The control is the record**, from runs on other machines on other days. The control check shows that m3's code reproduces it at 800 for V4 only.
- **The cost of the panel step is not like-for-like** (Table 109), and the T weeks have no panel time at 800.

### 7.5 Stage 5 closed

Stage 5 ran from 2026-12-09 to 2026-12-17. It tested the locked system once on T1–T4, ran it for every customer of the Kaggle week, added one follow-up on the pre-ranker's depth, and compared its computed costs with the bill. Nothing was reselected, retuned or relocked after any result of a T week or of the Kaggle week, and the three locks are unchanged.

**Table 114: what each milestone showed.**

| Milestone | Weeks | What it showed | Read by |
|---|---|---|---|
| v2-s5-m0 (§7.1) | V4 (the rehearsal), T1–T4 | The stage-5 path, built from stages 2–4's code, reproduced every record on V4; R5's refit and the DCNv2 arm agreed within the tolerances the config named. It froze the predictions of T1–T4 (310 files with their sha256) and computed no metric of a T week | its checks, `configs/v2/final_test.yaml` |
| v2-s5-m1 (§7.2) | **the T weeks**, T1–T4 | The blend 0.041464, the LightGBM arm alone 0.040898, the DCNv2 arm alone 0.039891, v1 on the v2 runtime 0.039163. "The blend holds" (+1.39%) and "v2 is above v1" (+5.88%) are both true, each higher in all four weeks. The LightGBM arm's prediction came above its range (+4.43% against 2–4%), the blend's inside | `configs/v2/final_eval.yaml` |
| v2-s5-m2 (§7.3) | **the Kaggle week**, K, every customer | The full-customer path equals m0's files bit for bit at T4's anchor, and the two files passed every check. Their Private scores, read in m4: the blend 0.03714, the LightGBM arm 0.03700. The blend is above v1 (+3.17%); the blend and the LightGBM arm cannot be told apart (+0.38%). Both predictions are inside; the blend would stand at position 3 of 2,954 (a late submission, not an official rank) | `configs/v2/kaggle.yaml` |
| v2-s5-m3 (§7.4) | **the depth follow-up**, V1–V4 and T1–T4 | Added after the T weeks were opened, one configuration, reported only. Depth 1,500 instead of 800 has no detectable effect: +0.14% on V1–V4 (three seeds) and +0.28% on T1–T4 (seed 42). The control check at 800 was bit for bit | `configs/v2/depth_followup.yaml` |
| v2-s5-m4 (§7.3, §7.5, §9) | – | The verdict and the position. The bill's machine hours equal the jobs', and its SKUs charge the list prices the computed cost used; the T4 has no row in the export. 9.57 USD of the period's bill (at the export's rate) was never in a computed cost. The bucket holds 332.65 GiB, 141.50 GiB of it in states nothing reads any more | `configs/v2/stage5_close.yaml` |

**Table 115: plan against actual, by milestone** (each milestone's `job_plan.csv`, written before its first job, and `jobs.csv`; computed, not the bill). Job-minutes are jobs × minutes a job in the plan, and the jobs' run times in the actual (derived).

| Milestone | Jobs | Job-minutes, planned (realistic) | Job-minutes, actual | Planned USD, realistic – worst | Actual USD | Against realistic | Cap, USD | Wall clock |
|---|---|---|---|---|---|---|---|---|
| v2-s5-m0 | 37 (1 stopped and run again) | 214.5 | 197.2 | 2.8477–5.9826 | 2.6171 | 0.92 | 8 | 3.54 h (2026-12-09) |
| v2-s5-m1 | 6 | 68.0 | 74.2 | 0.8868–1.5911 | 0.9672 | 1.09 | 3 | 1.39 h (2026-12-09) |
| v2-s5-m2 | 50 | 372.5 | 335.0 | 4.9447–8.5642 | 4.4410 | 0.90 | 10 | 3.23 h (2026-12-13) |
| v2-s5-m3 | 43 (3 failed and run again) | 396.5 | 337.7 | 5.1707–7.7563 | 4.4038 | 0.85 | 10 | 4.61 h (2026-12-16) |
| v2-s5-m4 | 0 (no cloud job) | 0 | 0 | none | 0 | – | – | – |
| **stage 5** | **136** | **1,051.5** | **944.1** | **13.8499–23.8942** | **12.4291** | **0.90** | **20** | |

- **Against the cap**: stage 5 cost 0.62 of its cap of 20 USD and 0.52 of its worst case (derived).
- **Every milestone but m1 came under its realistic plan.** m1's ticks ran at the top of the earlier ticks' range (§9, Table 4).
- **The reruns**: one stopped job of m0 and three failed jobs of m3 ran again after a fix of new code (§7.1, §7.4). Each is counted above and reported in its section.

**The limits of stage 5:**
- **T1–T4 is used data.** v1 read its labels on several occasions, and some of v2's design choices come from v1's diagnostics of those weeks. v2 itself read no label of a T week before stage 5.
- **The Kaggle week is the only number on data nobody had looked at, and it is one week.** Its two scores have no spread over weeks or seeds. They score only the customers who buy in K and are not compared with the pooled T1–T4 values.
- **The position is that of a late submission**, made years after the competition ended. It is placed among the scores v1 recorded on 2026-11-19 and is not an official rank.
- **Two choices of the locked system were made after results were seen**: run A of the pre-ranker (§5.3) and the DCNv2 arm C (§6.4), each stated where it was made. The LightGBM arm's reading at 600 trees was also chosen after m1's results (§6.2).
- **m3 was added after the T weeks were opened.** It is one configuration, reported only, and selects nothing.
- **The bill as exported does not show the T4's charge** (§9, Table 5), so the GPU part of the computed cost (8.91 USD) is not checked against the bill.

**What stage 6 starts from** (the user's task of 2026-12-17; stage 6 starts with the advisor's design, on the user's task):
- **K's models and the full-customer prediction set** in `states/s5m2-kaggle`:
  - the chains' updates on T4 (R6 and R12) and R5's one fit at K's anchor;
  - the pre-ranker of K, S2-f1 of K and C of K (seed 42), each trained once on T1–T4;
  - the 18 shards' candidates, tables, panels, wide tables, scores and Top-12s of the blend and of the LightGBM arm;
  - the two files in `submission/`, which never enter the repository.
- **The three locks** (`configs/v2/recall.lock.yaml`, `prerank.lock.yaml`, `rank.lock.yaml`). They name the models in `states/s2m0-recall`, `states/s3m1-search`, `states/s4m1-lgb` and `states/s4m2-dcn`.
- **K's path** (`hmrec.kaggle`, m0's path through `KaggleView`), which reads `states/s2m3-candidates`, `states/s4m0-ranking` and `states/s5m0-test` too. These are the states still read in §9, Table 6.
- **The cloud of v1** stays the demo it is (AGENTS.md §12).

## 8. Limitations

Written before any result of v2; the section grows with the results.

- **R11's configuration is the user's choice on pooled slice values** (v2-s2-m0, §4.1): `momentum_3d.global` is the best of the nine on the customers without history and on the new articles, but these values are pooled over D1–D4 without a week-by-week test, and the evaluation wrote no weekly slice values. Its overlap with the other channels was not measured (the overlap table holds the default).
- **R1–R5 keep v1's hyperparameters** (the user's decision 3 of 2026-12-03, for compute). They were selected at v1's quotas, not at the deeper cutoffs of v2; only their quotas are chosen again.
- **R12's weekly update lowers what it adds** (v2-s2-m2, §4.3): without an update, the base predicting D2–D4 adds 15.50% more than the default update, and the kept chain is 7.67% below the base alone over D1–D4. The committed rule had "no update" select nothing, so the kept chain holds an update; v2-s2-m3 decides whether and in which form R12 enters the union.
- **R12 was searched over its architecture and history length only**, with the reference's other settings, and six of its eight trainings were highest at epoch 5, the last trained (§4.3, Table 3): a longer training might be higher. By the rule, the epochs were not extended after the results. R12's values are optimistic in the same way as R6's: the base is the highest of 30 (option, epoch) pairs on the weeks it is reported on. R12 returns nothing for customers without an earlier purchase.
- **R6 was searched one change at a time from v1's settings** (v2-s2-m1, §4.2), not over a grid. Only one change qualified, so no combination was trained, and no pair of changes was measured (for example, a history of 50 with another temperature).
- **v2's R6 was chosen on the weeks its numbers are reported on** (§4.2): the base is the highest of 42 (training, epoch) pairs on D1–D4 (the baseline and the six options, 6 epochs each), and the update the highest of four on D2–D4. Its values in §4.2 are therefore optimistic. Its value on other weeks is first seen on the F and V weeks (v2-s2-m3 and later) and at the final test. The margin of part B was measured at epoch 4 only, and the base was chosen at epoch 2.
- **v2's R6 is lower than v1's on the customers without history** (0.1038 against 0.1053, §4.2 Table 6); the slices are reported and are not part of the rule.
- **The selections of v2-s2-m0 were checked against v2's R6 for the selected configuration and the default of each channel only** (§4.2, Table 8; the user's answer of 2026-12-03). The other configurations of v2-s2-m0 were not measured with the new base, and R6's pool was not chosen again.
- **The export-time customer fields** (the user's decision 4 of 2026-12-02): v1's R6 encodes `club_member_status` and `fashion_news_frequency`, which are values at export time. From v2-s2-m1 on, v2's recall uses v2's R6, which reads the age bucket only. The limit still holds for the v1 baseline (§3.2), whose R6 is v1's, and for the search of v2-s2-m0 (§4.1), whose base union held v1's R6. In the ablation the two fields changed the statistic by 0.000232, less than the seed-to-seed spread of 0.001990 (§4.2, Table 4).
- **The windows of R8 and R10** (the user's decision 4 of 2026-12-03, evening): the selected windows of R8 (365 days) and R10 (180 days) are the longest of their grids (§4.1, Tables 3 and 5), so a longer window might be better. By the rule, the grids are not extended after the results.
- **The union was chosen on the weeks it is reported on, after a redesign** (v2-s2-m3, §4.4): part A ran twice on D1–D4, and the second run's design was chosen after the first run's results were seen (`docs/decisions.md`, 2026-12-05). The union's recall on other weeks is first seen on the F and V weeks.
- **The ceiling of the second run is on the quota, not on the rows** (§4.4, Tables 13 and 14): the limits inside the configurations, unchanged by the task, keep R4 (936.7 rows per query at 1,500), R10 (939.9), R8 (1,184.4), R5 (1,228.1), R9 and R12 (1,386.4) below 1,500 rows, and R2, R3 and R7 run out at 715, 746 and 954 rows at most.
- **The allocation is greedy** (§4.4): a step is never taken back, so another division of the places may find more at the same length. None was searched. Until 2026-12-27 this line named R5 and R2 as evidence, with Table 17's −1.61% and −1.01%. Those compare lists of unequal length; at an equal length both channels add a little (the note below Table 17).
- **The union's gain is in its candidates, not in its first 300** (§4.4, Tables 10 and 23): the RRF Recall@300 of all twelve channels is 0.2721–0.2868, against R6 alone's 0.2755, and the locked union's is 0.2525. Whether the pre-ranker and the ranker turn the union's higher recall into MAP@12 is for stages 3 and 4.
- **The budget is an upper bound, not a choice made on the D weeks** (§4.4, "The choice (2026-12-06) and why", f): the curve has no knee (its gain per 100 added candidates falls slowly, from 0.0253 at 800 to 0.0137 at 1,500), so the lock holds four nested depths and stage 3 decides the depth on the F weeks. Nothing above 1,500 was evaluated.
- **Every verdict of the lock is on recall, not on MAP@12.** No ranker has scored the candidates yet; the pre-ranker is measured by its Recall@300 (§5). A channel left out of the union may still be a good feature source: R4, R5, R9 and R12 have high MAP@12 in their own order (0.0133–0.0173, `channel_coverage.csv`) although they add few candidates.
- **Deep recall is partly popular articles**: popularity alone (R1) reaches 0.4379 recall at 1,500 (`channel_recall_at_k.csv`), against 0.5702 for the locked union. Customers without history get nearly the same recall from R6 and from R1 (0.4662 and 0.4667 at 1,500).
- **R12 is out by the rule's threshold, not because its rows are worse** (§4.4, Table 22): the few rows it adds to the locked union gain 0.0192–0.0274 per 100 added candidates, more than R6's last step (0.0143), but its whole effect at an equal budget is below 1% (−0.31% to +0.44%). R4's and R10's neighbour limits (100 and 250 per seed) keep their lists at 936.7 and 939.9 rows per query on average at K = 1,500.
- **Part A's second run went 0.22 USD over its cap** (4.2202 USD computed against 4 USD; `docs/decisions.md`, 2026-12-05): the tables job's time limit was twice its planned high, more than the cap had left. From then on a job's time limit is the lower of the two.
- **The content vectors of R7 and R9** (CLIP ViT-B/32, 512 dimensions; all-MiniLM-L6-v2, 384 dimensions) were made outside this project from pretrained models and cannot be regenerated from this repository (the user's decision 6 of 2026-12-03).
- **Two R5 fits on Linux are not bit-identical** (found in v2-s1-m1, `docs/decisions.md`, 2026-12-02): with several OpenMP threads, two fits with the same settings and seed differ, so their lists can differ before the last item. One Linux fit per D week, cut to v1's quota, gives an R5 Recall@100 within 4.3e-5 (relative) of v1's laptop record and a union recall within 5.7e-5 (`results/v2_s1_m1/prefix_check.csv`, §3.2). On the real data, two fits on `c4-highcpu-16` with 13 threads did not differ: in v2-s1-m2 the repeat fit's recall equals the first fit's at every cutoff of D1–D4, and the R5 lists of one job equal those of an earlier job for every query (§3.3). A fit with another thread count differs: on `n1-standard-8` (5 threads) 99.94% of the D3 lists differ, with the recall within 2.89e-4 (§3.3). A week's candidates are generated once and then frozen, and a quota is a prefix of that one file (`docs/proposal.md` §4), so no result depends on a second fit.
- **The two-tower chain is validated only over the 16 weeks of this project** (D1–T4). v2 keeps v1's base model of R6 with a weekly fine-tune and does not run the challenger "a fixed sliding window trained from scratch every week" (`docs/decisions.md`, 2026-12-01). What the v1 records show of the chain: the Recall@100 of R6 rose from 14.52% (F1) to 16.01% (V4) and 20.46% (T4) (`docs/v1/final_report.md` §6.2, from `results/m6_candidates.csv` and `results/t_phase_recall.csv`); the training loss of the 11 weekly fine-tunes F1–T3 stayed between 5.503 and 5.575 (`results/m6_twotower_chain.csv`); the mean of the feature `tt_dot` fell week by week from 0.441 to 0.379 from F to T, 14% in all (`docs/v1/decisions.md`, 2026-11-18). This says nothing about a year of weekly updates: a long-running system would retrain the base model on a sliding window at intervals and continue the chain from the new base. In v2 the drift of the score scale is handled by normalising upstream scores within a query (`docs/proposal.md` §4), not by retraining.
- **The locked pre-ranker was chosen after its results were seen** (v2-s3-m2, §5.3): run A was added to m1's search after the F1–F4 results of about 30 configurations were seen, and it was locked on the same weeks. Its F-week values (0.32309 at 1,500, 0.32055 trained at 800) are optimistic by an unknown amount; V1–V4 are the first weeks it was not chosen on.
- **The stage-by-stage search and its 1% steps missed 3.4%** (§5.2, Table 41): six options each scored above their incumbent but under 1%, so each was rejected; together, in run A, they gave +3.41%. The search never tried the combination; the added runs found it.
- **The COLD-MLP was not tuned** (the user's decision of 2026-12-07, §5.2): it ran at its reference settings with three seeds, and tied LightGBM within its seed spread (0.00488, 1.6%).
- **LightGBM has one sample seed**: every LightGBM run trained on the same draw of the negatives (m0's samples), so no LightGBM comparison has a seed-to-seed margin; the rule's 1% is the only margin.
- **The new-article Recall@300 at the locked depth** (§5.3, Table 43): at 800 it is 0.29663, 5.8% below 1,500's 0.31478, while the overall value is 0.64% below. The depth rule reads only the overall value; the new-article gate passes (1.034). v2-s5-m3 measured what depth 1,500 gives the LightGBM arm: no detectable effect on MAP@12, and none on the new articles (§7.4).
- **R12's chain must be continued for every later week**: the locked pre-ranker reads G4, R12's dot product, and stage 2 continued only R6's chain over the F and V weeks. v2-s4-m0 continued it over F4–V3 (§6.1); the T weeks need it in the final stage.
- **"v1's configuration" in stage 4 is v1's hyperparameters on F0** (the user's decision 5 of 2026-12-07). F0 is v1's 71 features without seven, with v2's channel columns, v2's R6 and a history of 50 purchases. A ranker of stage 4 compared with v1 on V1–V4 is therefore not compared with v1's system; v1's system is the v1 baseline (§3.2), whose record is quoted (Table 54).
- **The panels' scores come from a pre-ranker chosen on F1–F4** (§5.3): each week's panel is out of sample, but the ranker that predicts V1 trains on F1–F4, the weeks the pre-ranker's configuration was chosen on.
- **R8 and R10 score only pairs already in the panel** (F3): they add no candidate, so their pairs outside the union are never ranked, and `r10_pair_score` is missing for 54–58% of the panel's pairs (§6.1).
- **The LightGBM ranker was selected on the weeks it is reported on** (v2-s4-m1, §6.2): S2-f1 was chosen among 18 runs on V1–V4, so its 0.033916 is optimistic in the same way as R6's values. Its value on other weeks is first seen at the final test.
- **Small gains of the ranker's search were neither selected nor shown to be noise** (§6.2, Tables 58 and 62). Seven runs lie 0.01–0.59% above S2-f1 at their own k*, below the 1% margin, which is six times the reference's seed spread (0.166%). Part of each difference is the reading point: at equal trees they lie −0.85% to +1.17% from S2-f1, and at the curves' maxima within −0.09% to +0.43%. The five values of rule D4 together gave +0.20%: unlike the pre-ranker's search (§5.2), the small gains did not add up, as a flat surface implies.
- **v1's rule for the trees reads early** (§6.2, Table 62): S2-f1's k* is 400, and 600 trees are 0.86% higher in all four weeks for 0.0153 USD a week more. The user reads the LightGBM arm at 600 at the lock, a choice made after the results (`docs/decisions.md`, 2026-12-09).
- **The ranker's seed spread covers LightGBM's seed only**: three seeds of the reference on one draw of the negatives (m0's samples). The selected configuration's own spread, measured in m3 at 600 trees, is 0.481% (§6.5, Table 78), 2.9 times the reference's 0.166%, on the same draw of the negatives.
- **S2b did not test the z-score of `prerank_score`** (§6.2): it added z-scores of the incumbent's continuous scores (F0 and F1), and F2, which holds `prerank_score`, was not adopted. The locked pre-ranker also reads raw upstream scores (`docs/proposal.md` §8).
- **DCNv2's search was a compact grid** (v2-s4-m2, §6.4): the epochs (1 and 3), one lower learning rate, the deep branch alone, an item ID and attention over the recent purchases, and a combined run. The learning rate 0.002, the listwise weight, the capacity and 8 epochs were not run (the user's decision 1 of 2026-12-09); its other settings are the reference repository's, chosen there on V weeks with week-blocked batches (design evidence only), and its data order is not searched.
- **DCNv2 was selected on the weeks it is reported on, with a margin near its seed spread** (§6.4): the selected configuration (1 epoch, 0.033310) was chosen among seven candidates on V1–V4, and the rule's 1% is about the spread of its three seeds (1.02%). C's +0.97%, B2's +0.18% and A3's +0.14% over A2 are inside it.
- **The item ID and the attention have one form each** (§6.4): a width of 16, a threshold of 20 training rows, a dropout of 0.1 (a conventional value with no source in this project), one head over the last 20 purchases without positions. None was searched; their negative results hold for these forms only.
- **DCNv2's seed spread is 1.83%** (§6.3), 11 times LightGBM's: a comparison of single DCNv2 trainings cannot separate differences under about 2%. Two trainings with one seed on two T4 machines gave the same losses and MAP@12 sums, but not bit-identical scores.
- **The preliminary blends of phases A and B select nothing** (§6.3, §6.4): they pair S2-f1 at 600 trees, a reading chosen after m1's results, with each DCNv2 candidate. The candidate with the highest blend (C) is not the selected DCNv2 (1 epoch): a DCNv2 better alone does not give a better blend. m3 judges the blend on the mean of three seeds and serves one (seed 42), whose blend can lie above or below that mean (the user's decision 2 of 2026-12-09).
- **The locked ranker was chosen after results** (v2-s4-m3, §6.5): the LightGBM arm at 600 trees (v1's rule read 400), the DCNv2 arm C (phase B's rule selected 1 epoch), and the blend among eight candidates' blends, all on V1–V4. Its gains on V1–V4 are therefore optimistic: +1.52% over LightGBM alone and +6.13% over v1, of which only +3.64% is like-for-like with v1 (Table 75). The final test reports the blend and LightGBM alone next to v1.
- **The served blend is one model of each arm (seed 42)** (§6.5): it scores 0.034793, 0.19% above the mean of three blends that the rule judged. Its DCNv2 arm cannot be trained again bit for bit on a GPU; scoring again from its kept model gave the same scores on the T4 (Table 81).
- **The pre-ranker's score lowers the LightGBM ranker on top of F0+F1** (§6.5, Table 76): −1.70% at 600 trees and −1.23% at the curves' maxima, on one seed. The runs do not show why. R8's and R10's pair scores (F3) are neutral there, within the seed spread.
- **The two added DCNv2 runs had one form each and ran after phase B's results** (§6.5): the item ID of width 16 with a dropout of 0.1, and one attention head over the last 20 purchases, at C's training. Their negative results (−1.01% and −0.93% against C) hold for these forms.
- **The blend costs 2.26 times LightGBM alone** per week (0.1466 against 0.0649 USD, computed) and needs a T4 for its DCNv2 arm (§6.5, Table 74).
- **The chains of T1–T4 recorded counts and training losses of T1–T3's updates** (v2-s5-m0, §7.1): a conflict in the approved design, which reused the chains' update code unchanged. The values stayed unread until m1's evaluation had written its result table, and were read and reported after it (§7.2, Table 96); the records of every other T part were blind.
- **The stage-5 path was rehearsed on V4 only** (§7.1), a week the configurations were chosen on. On the T weeks it ran on its own chains, candidates and samples, whose inputs drift from V1–V4's (Table 89). No measure of T1–T4 checked the path before m1's evaluation.
- **The final test is on used data** (v2-s5-m1, §7.2). v1 read T1–T4's labels on several occasions, and some of v2's design choices come from v1's diagnostics of those weeks. v2 read none of them before stage 5, and selected nothing after the result. The Kaggle submission (m2) is the only number on data nobody has looked at.
- **The T result is one evaluation of one seed** (§7.2). The served DCNv2 is seed 42's, so the blend's +1.39% over the LightGBM arm alone on T1–T4 is one blend's, with no seed spread measured on T. On V1–V4, S2-f1's spread at 600 trees was 0.481%.
- **The reading of the new-article slice cannot be checked against V1–V4** (§7.2): v1's ticks record no slice value. On T1–T4 the LightGBM arm is 15.03% above v1 on the new articles, and 53.4% of the queries buy one, against 36.6% on V1–V4. That this explains why the step from v1 held is an interpretation, not a finding.
- **No metric of the Kaggle week exists in the project** (v2-s5-m2, §7.3). K has no labels, so the two Kaggle scores read in m4 are its only measure. They describe one week, score only the customers who buy in it, and are not compared with the pooled T1–T4 result.
- **K's models learned from T1–T4**, the weeks the final test measured, as every week's models learned from the four weeks before it (§7.3). T4's label sets became training labels in m2.
- **The full-customer path was rehearsed at T4's anchor with m0's models** (§7.3, Table 99), not with K's. K's models were trained once and are checked by their records and by R5's check in shard K01 only.
- **The depth-1,500 follow-up was added after the T weeks were opened** (v2-s5-m3, §7.4). It is one configuration, reported only, and a second look at T1–T4 after m1's evaluation.
- **The depth was measured for the LightGBM arm only** (§7.4). The locked system, the blend with DCNv2, was not run at 1,500. T has one seed, and the cut of 300 and the pre-ranker's settings were not varied.
- **The pre-ranker's gain in recall did not reach the Top-12** (§7.4, Tables 106 and 108). At 1,500 the new-article Recall@300 is 8.2–8.5% higher, but the new-article MAP@12 is not, and fewer than 1% of the Top-12 rows come from beyond 800. The runs do not show why.

- **The Kaggle verdict is one week and one seed** (v2-s5-m4, §7.3). On it the blend is above v1 (+3.17%) and cannot be told apart from the LightGBM arm (+0.38%); no spread over weeks or seeds exists to say how firm either reading is.
- **The position is that of a late submission** (§7.3): position 3 of 2,954, among the first scores of the final private leaderboard as v1 recorded them on 2026-11-19, years after the competition ended. It is not an official rank.
- **Neither bill shows the T4's charge** (§9, Tables 5 and 7). Both bill the N1 hosts of the GPU jobs, hour for hour, but hold no GPU row. So the GPU part of the computed cost, 8.91 USD to the end of stage 5 and 2.13 USD in stage 6, is not checked against a bill.
- **The computed cost left out about 9.57 USD of the first bill** (14.41 AUD at the export's rate, §9 Table 5) **and 8.24 USD of stage 6's** (12.4 AUD, Table 7): the image registry, the buckets' storage and operations, the jobs' boot disks, network, and in the first period a Colab runtime that is not a job of v2. A bill is the whole project's, so part of it is v1's demo (its bucket, its images). The exports do not separate the two.
- **Two trainings of the same week do not give the same lists** (v2-s6-m2, §10.3): R12's weekly update is a GPU training that is not reproducible, and it changes 4.3% of the lists, most of them in the order only. What that does to MAP@12 on K is not known, because K has no labels; on V4 three updates spread the served order's MAP@12 by 0.012% (v2-s6-m3, §10.4). From m3's final images on, the update runs under torch's deterministic algorithms and gives the same model twice.
- **Two acceptance rules of m2 were corrected after a result** (§10.3): full-k after the smoke, and the check of §7 for `seq_dot` after the pipeline's result. Each corrected rule rests on an earlier rule of the project (the chain rule, v2-s5-m2's rehearsal tolerance), but neither was fixed before the numbers were seen. For R5's columns, the thresholds of full-k have no source of their own.
- **The replay's monitoring raised nothing because it could not** (§10.3): most signals had 0 weeks of history, and the rules need four. v2-s6-m3 found that the ticks' code had applied no history rule at all (§10.4); since then it does.
- **What R12's update noise does was measured on V4 only** (v2-s6-m3, §10.4): one validation week, three updates as before, with every other model held. V4's labels chose stage 4's models, so these values measure noise and are no new estimate of the system.
- **The limits of the score sources' signals rest on buyers-mode weeks** (§10.4): each kept week has its own buyers, while the pipeline scores the same customers every week, so the history's PSI also holds the change of customers. The 4 deviations, the 1,000 articles, the 20 neighbours and the ten bins have no source. The history drifts with the season, so a drift that goes on can raise a flag without a broken update.
- **T4's strength is judged against V1–V4** (§10.4), four weeks that are not next to it, because no label of T1–T3 is read. The user accepted it.
- **With the code before v2-s6-m5, a stale update is caught only when it is old enough** (v2-s6-m4, §10.5). Drill 9b served a checkpoint of R12 that was four weekly updates old, under records that all named it. Every check passed, the release was published, and 99.7% of the served lists were other ones; only the update's signals told it. A checkpoint one, two or three updates behind lies inside both limits of the update's signals, so it would be served without a word. The file itself names the week it was trained on, and nothing read it. **v2-s6-m5 built that check** (§10.7): from its images on, a file that names another week stops the tick. The two releases that v2's service can answer from were made by m2's code, without it. The K release's two updates were compared with v2-s5-m2's own when they were made (§10.3), and the T4 release holds the frozen checkpoints.
- **The check believes what the file says of itself** (v2-s6-m5, §10.7). An update that trained on other rows than the closed week's and saved the right week passes it, and so does a file whose metadata were rewritten. Four of its refusals were shown by tests only: a wrong file of R6, a wrong parent, a wrong file of the bootstrap, and an update that trained nothing.
- **The drills show the mechanisms, at small size and with failures made on purpose** (v2-s6-m4, §10.5). Only the rollback ran on releases of every customer. No machine was lost, no DCNv2 failed by itself, and the low recall of drill 6 is a made-up history.
- **m3's fixes and m5's checks have not run in a full-customer tick** (§10.6): the two ticks for 1,371,980 customers ran with m2's code, and the user decided not to run them again. The one fix that depends on size was timed at full size as a job of its own.
- **Most of v2's intermediate files are gone** (v2-s7-m0, §11.1). The result tables are in the repository, but a past week's candidates, tables or panels can be read only after computing them again from the inputs, and a model trained on a GPU does not come out bit for bit.

## 9. Compute and cost

Compute is a result of v2, not a footnote (the user's decision of 2026-12-04, `docs/decisions.md`): time and money decide which experiments can be run at all. Every number here comes from the job tables (`results/v2_s<n>_m<n>/jobs.csv`, one row per job, written by `scripts/v2_record_job.py` from Vertex AI's description of the job), the benchmark tables of v2-s1-m2 and the search tables of v2-s2-m1; a derived number says how it was derived. **A cost is computed: run time × the list price of the machine type (`configs/v2/cloud.yaml`), not the bill.** Tables 5 and 7 set it against the two bills that were read. The run time is Vertex AI's start to end; the wait from a job's creation to its start (for a machine, the image) is not in it. The bucket's storage is not in these costs either (about 0.97 USD a month at rest on 2026-12-04, `docs/status.md`). From v2-s2-m2 on, each milestone records its job plan in `results/` before its first job (`job_plan.csv`), and its section of this report has a plan-against-actual table.

**Table 1: the milestones.** GPU hours are run hours of jobs on the GPU profile (`n1-standard-8` with one T4, 0.8394977 USD per hour); CPU hours are run hours on `c4-highcpu-16` (0.7824784 USD per hour). The wall-clock time runs from the creation of the first job to the end of the last; it includes the waits between jobs (for an image, a review, a decision of the user).

| Milestone | Jobs | GPU hours | CPU hours | Computed cost, USD | Planned in phase 1, USD | Actual / planned | Wall clock, first job to last end |
|---|---|---|---|---|---|---|---|
| v2-s1-m0: cloud environment | 5 | 0 | 1.018 | 0.7964 | none (cap 15) | – | 1.25 h (2026-12-01) |
| v2-s1-m1: v1 baseline, recall diagnosis | 7 | 0 | 1.515 | 1.1855 | about 2.5 (8.2 at the time limits)* | 0.47 | 4.62 h (2026-12-02) |
| v2-s1-m2: GPU profile | 8 (1 failed) | 0.246 | 0.547 | 0.6346 | about 1.64 (5.93 at the time limits)* | 0.39 | 10.93 h (2026-12-02 to 03) |
| v2-s2-m0: R7–R11 search | 6 | 0 | 2.265 | 1.7725 | 3.4–6.0* | 0.30–0.52 | 3.16 h (2026-12-03) |
| v2-s2-m1: R6 search | 34 | 3.641 | 3.758 | 5.9971 | about 11–14 (`docs/proposal.md` §5.4) | 0.43–0.55 | 5.25 h (2026-12-03) |
| v2-s2-m2: R12 search | 29 | 4.018 | 2.222 | 5.1118 | 3.76–6.27 (`job_plan.csv`) | 0.82–1.36 | 3.66 h (2026-12-04) |
| v2-s2-m3: union, lock, frozen candidates | 22 | 0.109 | 7.894 | 6.2691 | 5.75–9.48 (`job_plan.csv`, by part)† | 0.66–1.09 | 33.94 h (2026-12-04 to 05)‡ |
| **all, to v2-s2-m3** | **111** | **8.014** | **19.219** | **21.7669** | | | |
| v2-s3-m0: pre-ranking table, samples, baselines, unit times | 15 (3 stopped and run again) | 0.344 | 1.309 | 1.3124 | 1.78–3.72 (`job_plan.csv`; cap 5) | 0.35–0.74 | 1.24 h (2026-12-06) |
| **all, to v2-s3-m0** | **126** | **8.358** | **20.528** | **23.0793** | | | |
| v2-s3-m1: the search of the pre-ranker | 32 | 4.770 | 7.579 | 9.9349 | 12.63–18.28 (`job_plan.csv`, by part; cap 27) | 0.54–0.79 | 9.33 h (2026-12-06 to 07) |
| **all, to v2-s3-m1** | **158** | **13.128** | **28.107** | **33.0142** | | | |
| v2-s3-m2: the lock of the pre-ranker and the panels of F1–F4 | 3 | 0 | 0.537 | 0.4204 | 0.38–0.61 (`job_plan.csv`; cap 2) | 0.69–1.11 | 1.04 h (2026-12-07) |
| **all, to v2-s3-m2 (stage 3 closed)** | **161** | **13.128** | **28.644** | **33.4346** | | | |
| v2-s4-m0: the V panels, the wide table and samples, the baselines, the unit time | 20 (2 stopped and run again) | 0.034 | 1.630 | 1.3037 | 2.27 realistic, 5.33 worst (`job_plan.csv`; cap 6) | 0.24–0.57 | 1.38 h (2026-12-07) |
| **all, to v2-s4-m0** | **181** | **13.162** | **30.274** | **34.7383** | | | |
| v2-s4-m1: the search of the LightGBM ranker | 20 | 0 | 12.903 | 10.0964 | 11.91 realistic, 34.59 worst (`job_plan.csv`; cap 15) | 0.29–0.85 | 8.95 h (2026-12-08) |
| **all, to v2-s4-m1** | **201** | **13.162** | **43.177** | **44.8347** | | | |
| v2-s4-m2, phase A: DCNv2's port, unit times, three seeds and the gate report | 9 (1 stopped and run again) | 1.427 | 0.261 | 1.4025 | 1.37 realistic, 4.73 worst (`job_plan.csv`; cap 8) | 0.30–1.02 | 1.26 h (2026-12-08) |
| **all, to v2-s4-m2's phase A** | **210** | **14.589** | **43.438** | **46.2372** | | | |
| v2-s4-m2, phase B: the search of DCNv2 | 18 | 3.464 | 0.160 | 3.0331 | 6.02 realistic, 17.15 worst (`job_plan_b.csv`; cap 11) | 0.18–0.50 | 1.73 h (2026-12-09) |
| **all, to v2-s4-m2 (phases A and B)** | **228** | **18.053** | **43.598** | **49.2703** | | | |
| v2-s4-m3: the arms side by side and the lock of the ranker | 17 | 2.017 | 2.243 | 3.4479 | 3.55 realistic, 6.72 worst (`job_plan.csv`; cap 7) | 0.51–0.97 | 1.64 h (2026-12-09) |
| **all, to v2-s4-m3 (stage 4 closed)** | **245** | **20.070** | **45.841** | **52.7182** | | | |
| v2-s5-m0: the stage-5 path, its rehearsal on V4, the frozen predictions of T1–T4 | 37 (1 stopped and run again) | 0.806 | 2.480 | 2.6171 | 2.85 realistic, 5.98 worst (`job_plan.csv`; cap 8) | 0.44–0.92 | 3.54 h (2026-12-09) |
| **all, to v2-s5-m0** | **282** | **20.876** | **48.321** | **55.3352** | | | |
| v2-s5-m1: v1's ticks T1–T4 and the close of T4, the one evaluation of T1–T4 | 6 | 0 | 1.236 | 0.9672 | 0.89 realistic, 1.59 worst (`job_plan.csv`; cap 3) | 0.61–1.09 | 1.39 h (2026-12-09) |
| **all, to v2-s5-m1** | **288** | **20.876** | **49.557** | **56.3024** | | | |
| v2-s5-m2: the full-customer run of the Kaggle week and the two files | 50 | 1.258 | 4.326 | 4.4410 | 4.94 realistic, 8.56 worst (`job_plan.csv`; cap 10) | 0.52–0.90 | 3.23 h (2026-12-13) |
| **all, to v2-s5-m2** | **338** | **22.133** | **53.884** | **60.7434** | | | |
| v2-s5-m3: the depth-1,500 follow-up | 43 (3 failed) | 0 | 5.628 | 4.4038 | 5.17 realistic, 7.76 worst (`job_plan.csv`; cap 10) | 0.57–0.85 | 4.61 h (2026-12-16) |
| **all, to v2-s5-m3** | **381** | **22.133** | **59.512** | **65.1472** | | | |
| v2-s5-m4: the Kaggle verdict, the bill, the bucket's states, the close of stage 5 | 0 (no cloud job) | 0 | 0 | 0 | none | – | – (2026-12-17) |
| **all, to v2-s5-m4 (stage 5 closed)** | **381** | **22.133** | **59.512** | **65.1472** | | | |
| v2-s6-m0: the design of MLOps for v2, the trial of the orchestrator | 30 (in 5 pipeline runs; 2 runs refused) | 0.003 | 0.232 | 0.3336 (0.15 of it the runs' fees) | 0.61 realistic, 1.12 worst (`job_plan.csv`; cap 1.5) | 0.30–0.55 | 5.68 h (2026-12-17) |
| **all, to v2-s6-m0** | **411** | **22.136** | **59.744** | **65.4808** | | | |
| v2-s6-m1: the tick as a pipeline, rehearsed in buyers mode on T4 | 57 (49 pipeline tasks in 7 runs, 8 batch jobs; 3 attempts failed and were superseded) | 0.258 | 0.884 | 1.1176 (0.21 of it the runs' fees) | 1.33 realistic, 1.93 worst (`job_plan.csv`; cap 3) | 0.58–0.84 | 7.12 h (2026-12-18) |
| **all, to v2-s6-m1** | **468** | **22.394** | **60.628** | **66.5984** | | | |
| v2-s6-m2: the two full-customer ticks, the releases, the service | 179 (157 pipeline tasks in 6 runs, 22 batch jobs) | 2.910 | 11.612 | 11.7094 (0.18 of it the runs' fees) | 11.96 realistic, 17.86 worst (`job_plan.csv`; cap 16) | 0.66–0.98 | 82.30 h (2026-12-18 to 22, with the waits for the user's decisions) |
| **all, to v2-s6-m2** | **647** | **25.304** | **72.240** | **78.3079** | | | |
| v2-s6-m3: the tick's fixes, the score sources' monitoring, R12's reproducibility | 89 (69 pipeline tasks in 3 runs, 20 batch jobs) | 1.091 | 3.677 | 3.8829 (0.09 of it the runs' fees) | 4.25 realistic, 6.66 worst (`job_plan.csv`; cap 9) | 0.58–0.91 | 5.13 h (2026-12-22) |
| **all, to v2-s6-m3** | **736** | **26.395** | **75.917** | **82.1907** | | | |
| v2-s6-m4: the alert policies, the nine drills, the lists, the close of stage 6 | 123 (107 pipeline tasks in 9 runs, 16 batch jobs) | 0.538 | 2.146 | 2.4005 (0.27 of it the runs' fees) | 2.49 realistic, 3.68 worst (`job_plan.csv`; cap 6) | 0.65–0.97 | 4.20 h (2026-12-23) |
| **all, to v2-s6-m4** | **859** | **26.932** | **78.062** | **84.5913** | | | |
| v2-s6-m5: a chain's checkpoint is checked by what it says of itself; the smoke again, drill 10 | 55 (52 pipeline tasks in 3 runs, 3 batch jobs) | 0.498 | 1.364 | 1.5755 (0.09 of it the runs' fees) | 1.64 realistic, 2.42 worst (`job_plan.csv`; cap 4) | 0.65–0.96 | 2.01 h (2026-12-24) |
| **all, to v2-s6-m5 (stage 6 closed)** | **914** | **27.430** | **79.427** | **86.1668** | | | |
| v2-s7-m0: the clean-up of the cloud | 2 | 0 | 0.084 | 0.0656 | 0.10 realistic, 0.29 worst (`job_plan.csv`; cap 1) | 0.22–0.65 | 0.32 h (2026-12-25) |
| **all, to v2-s7-m0** | **916** | **27.430** | **79.511** | **86.2325** | | | |
| v2-s7-m1: the documents move to their final places | 0 (no cloud job) | 0 | 0 | 0 | none | – | – (2026-12-26) |
| **all, to v2-s7-m1** | **916** | **27.430** | **79.511** | **86.2325** | | | |
| v2-s7-m2: the figures and the final report | 0 (no cloud job) | 0 | 0 | 0 | none | – | – (2026-12-26 and 27) |
| **all, to v2-s7-m2** | **916** | **27.430** | **79.511** | **86.2325** | | | |
| v2-s7-m3: the design document, the code map, the README and the Word version | 0 (no cloud job) | 0 | 0 | 0 | none | – | – (2026-12-27 and 28) |
| **all, to v2-s7-m3** | **916** | **27.430** | **79.511** | **86.2325** | | | |
| v2-s7-m4: the table that the clean-up should have kept | 0 (no cloud job; one request that writes) | 0 | 0 | 0 | none | – | – (2026-12-28) |
| **all, to v2-s7-m4** | **916** | **27.430** | **79.511** | **86.2325** | | | |

- \* From the phase-1 report in the session, not from a committed file (the user's answer of 2026-12-04, `docs/decisions.md`). v2-s1-m0 gave no estimate; v2-s2-m1's is in `docs/proposal.md` §5.4. "At the time limits" is the cost if every job had run to its time limit. Actual / planned is the computed cost over the estimate (derived; over both ends of a range).
- **The actual cost was about 30% to 55% of the plan every time** until v2-s2-m1. v2-s2-m2, whose plan was built from the unit costs measured in v2-s2-m1, came within its range: 0.82–1.36 of its two ends (§4.3, Table 8).
- † v2-s2-m3's plan is the sum of its parts' plans, each written before that part's jobs (§4.4, Table 27): part A's first run 0.76–1.50, its second run 2.15–3.52, parts B and C 2.84–4.46. Its second run came above its plan (1.20–1.96), parts B and C below (0.23–0.36).
- ‡ The wall clock of v2-s2-m3 includes the two waits for the user's decisions (the redesign of part A, the choice of the union); its 22 jobs ran 28,814 s (derived from `jobs.csv`).

**Table 2: v2-s2-m1, plan against actual** (the plan: `docs/proposal.md` §5.4; the actual: `results/v2_s2_m1/jobs.csv`, by the kind of job):

| Part | Planned | Actual jobs | Actual run time, s | Actual, USD |
|---|---|---|---|---|
| base trainings on the T4 (10 trainings; v1's base for the ablation) | about 6.4 GPU hours, 5.4 USD | 11 | 11,744 | 2.7386 |
| the combination, if any | 1.3–2.5 USD | 0 (none qualified) | 0 | 0 |
| 6 update chains on the T4 | about 0.9 USD | 6 | 1,364 | 0.3181 |
| week jobs (measuring, rounds 1 and 2) | about 3.9 USD | 7 | 11,950 | 2.5974 |
| the arrays and the rules | about 0.3 USD | 5 | 366 | 0.0795 |
| part D | about 0.7 USD | 4 + 1 | 1,212 | 0.2634 |
| **total** | **about 11–14 USD** | **34** | | **5.9971** |

- The trainings were half the plan: the plan took 20 ms per step on the T4, and a step took 10.4–10.5 ms (Table 4, line 2).
- The combination was not trained: only one option qualified.

**Table 3: unit costs measured so far** (each a job or a part of one; the cost is the job's):

| Unit | Where | Time | Computed cost, USD |
|---|---|---|---|
| one tick of the v1 configuration (C1–C4 and O1–O5 of the weekly pipeline) | v2-s1-m1, V1–V4, `c4-highcpu-16`, 13 threads | 756–1,030 s per job | 0.1643–0.2239 |
| one week of recall generation: the six v1 channels at their maximum cutoffs | v2-s1-m1 part B, one job for D1–D4 | 816 s for four weeks; about 204 s a week (derived: 816 / 4) | 0.1774 for four weeks |
| one week of the recall search: R6's vectors, R1 at 300 and 47 configurations | v2-s2-m0, one job per week | 1,336–1,758 s | 0.2904–0.3821 |
| one base training of R6 (v1's settings, the age bucket, 6 epochs) | v2-s2-m1, `baseline` on the T4 | 124.3–124.9 s per epoch of 11,915 steps, 10.4–10.5 ms per step (derived); 747 s of training; the job with 24 sets of vectors 998 s | 0.2327 |
| one weekly update chain of R6 (3 updates of 2 epochs) | v2-s2-m1, `lr1e-4_e2` on the T4 | 2,124–3,868 steps per update at 14.2–16.1 ms per step (derived); the job 241 s | 0.0562 |
| one week of measuring, 62 models (score top 700 on the CPU, measure) | v2-s2-m1, round 1 | 2,181–3,275 s per job; 35–53 s per model (derived) | 0.4741–0.7118 |
| one week of measuring, 6 models | v2-s2-m1, round 2 | 394–457 s per job | 0.0856–0.0993 |
| one base training of R12 (`sasrec_id_h20`, 5 epochs) | v2-s2-m2, on the T4 | 237.0–237.7 s per epoch of 5,473 steps, 43.3–43.4 ms per step; 1,187 s of training; the job with 20 sets of vectors 1,419 s | 0.3309 |
| one epoch of R12's default on the CPU | v2-s2-m2, `c4-highcpu-16`, 13 threads | 1,638.9 s, 299.4 ms per step; the job 1,691 s | 0.3675 |
| one weekly update chain of R12 (3 updates) | v2-s2-m2, on the T4 | 151–242 s per job, 31.5–37.2 ms per step | 0.0352–0.0564 |
| one week of measuring, 41 models (score top 400 on the CPU, measure) | v2-s2-m2, round 1 | 845–1,720 s per job | 0.1837–0.3739 |
| one week of the twelve channels at 1,500 rows per query, with the prefix check and the measure step | v2-s2-m3, part A's second run, one job per week | 1,961–3,202 s per job: generating 1,501–2,489 s, measuring 318–512 s | 0.4262–0.6960 |
| one tables job: Table 1, the curve to 1,500 and the allocations of four budgets, the RRF pass of 22 unions | v2-s2-m3, part A's second run | 9,122 s: allocations 3,570 s, RRF pass 5,225 s | 1.9827 |
| the lock's check: four depths with their RRF order and the six channels outside the lock, D1–D4 | v2-s2-m3, part B | 1,088 s: 202–317 s per week | 0.2365 |
| one week of frozen candidates: the query list, R6's vectors, R5's fit with its factors, six channels at the locked quotas (about 1,490 candidates per query) | v2-s2-m3, part C, one job per F or V week | 241–272 s per job for 71,094–85,648 queries; its steps 185–213 s; R5's fit 48.5–55.5 s, R6 at 1,350 68.8–88.3 s | 0.0524–0.0591 |
| one D week copied from the second run's parts at the locked quotas | v2-s2-m3, part C | 152–272 s | 0.0330–0.0591 |
| R6's weekly chain over eight weeks (2,357,740 new rows) | v2-s2-m3, part C, the T4 | 273.7 s of updates, 0.116 ms per new row (derived); the job 394 s | 0.0919 |
| the check of the frozen candidates (twelve weeks, about 1.7 billion rows) | v2-s2-m3, part C | 303 s | 0.0659 |
| one F week of the pre-ranking table: R12's vectors, R4's source, lookups, the full table of 112.7–126.3 M rows, the baselines' sums and the samples | v2-s3-m0, `c4-highcpu-16`, 13 threads | 453–514 s per job; the table 277.5–302.6 s (390–432 k rows per s, 37.3–37.6 bytes per row); the sums and samples 101.3–112.4 s | 0.0985–0.1117 |
| one D week's samples: every pair's sums at four depths, the misses, and every column of the 23.9–41.2 M sampled rows | v2-s3-m0 | the step 202.1–346.9 s | the second attempts and D4: 0.0526–0.1052 per job |
| LightGBM, binary, 300 trees of 63 leaves, 30 features, 66.8 M rows; then 126.3 M rows scored | v2-s3-m0, `c4-highcpu-16`, 13 threads | training 230.2 s (0.77 s per tree, derived); scoring 170.9 s; the job 543 s, true peak 15.70 GB | 0.1180 |
| the COLD-MLP, one epoch of 66.8 M rows in whole-query batches of about 4,096 | v2-s3-m0 | 161.6 s on the T4 (5 threads), 245.0 s on `c4-highcpu-16` (13 threads) | 0.0377 and 0.0533 per epoch (derived) |
| one F week scored by a locked LightGBM pre-ranker (lambdarank, 50 trees of 63 leaves, 38 features) on its 112.7–126.3 M candidates, its top 300 per query written and checked | v2-s3-m2, `c4-highcpu-16`, 13 threads | the table 37.7–50.2 s, scoring 38.5–47.1 s, the panel 23.3–26.2 s | 0.0166–0.0200 per week |
| one F week of the same model trained at depth 800 (15.9–18.5 M rows, 50 trees) and scored | v2-s3-m2 | training 28.7–32.1 s, scoring 31.3–36.4 s | 0.0286–0.0393 per week |
| R12's chain, four weekly updates (F4, V1, V2, V3; 226,185–273,667 new rows each) | v2-s4-m0, the T4 | 19.1–22.8 s per update; the job 121 s | 0.0282 |
| one V week of the pre-ranking table at depth 800 (55.8–64.5 M rows) with its sources and the pre-ranker's samples | v2-s4-m0, `c4-highcpu-16`, 13 threads | the table 157.8–217.7 s (296–357 k rows per s, derived), the samples 48.3–57.6 s; the job 272–363 s | 0.0591–0.0789 |
| one week of the ranker's wide table (73 features, 21.3–25.7 M rows, 80 bytes per row) | v2-s4-m0 | the week's tables 22.3–25.1 s, the parts 143.5–171.1 s (about 150 k rows per s); the job 242–334 s, true peak 4.8–5.3 GB | 0.0526–0.0726 |
| the LightGBM ranker with v1's hyperparameters, 64 features, 13.4 M rows, 1,000 trees; then a V week scored | v2-s4-m0 | training 382.8 s (0.38 s per tree); scoring 24.8 M rows 138.9 s; the job 634 s, true peak 6.91 GB | 0.1378 |
| one run of the LightGBM ranker's search: four targets of 13.3 M training rows each (S2-f1: 69 features, 1,000 trees at rate 0.05), each V week (22.6 M rows) scored at ten reading points | v2-s4-m1 | training 0.31–0.42 s per tree; scoring about 0.08 s per tree; the job 1,813 s, true peak 3.49 GB | 0.3941 |
| the same run on the whole panel (53.3 M training rows a target) | v2-s4-m1 | training 1.39 s per tree; the job 6,287 s, true peak 17.36 GB | 1.3665 |
| DCNv2 at the reference settings, one target with three seeds: 13.1–13.4 M training rows, 5 epochs each, every epoch's model scoring a V week (21.3–24.8 M rows) | v2-s4-m2, the T4 | an epoch 32.4–34.1 s (about 3,330 batches), a model's scoring 9.0–10.7 s, the copy of the inputs 125–190 s; the job 1,027–1,150 s, true peak 7.54 GB, the GPU's 0.14 GB | 0.2394–0.2681 |
| one CPU epoch of the same training (13.4 M rows) | v2-s4-m2, `c4-highcpu-16`, 13 threads | 86.1 s; the job 273 s | 0.0593 |
| DCNv2, one target with three candidates (B2, A1, A2) of three seeds at 1 epoch, each candidate's panel scored in its own pass | v2-s4-m2 phase B, the T4 | an epoch 26.2 s (the deep branch alone) to 33.8 s (with the ID); the job 846–938 s | 0.1973–0.2187 |
| DCNv2 with the item ID and the attention, one target with two or three seeds at 1 epoch (the histories of five weeks, 20 purchases each) | v2-s4-m2 phase B, the T4 | the histories about 8 s, an epoch 40–45 s, a model's scoring about 18 s; the job 454–485 s | 0.1059–0.1131 |
| S2-f1 with another LightGBM seed: four targets of 13.1–13.4 M training rows to 600 trees, each V week scored at six reading points | v2-s4-m3, `c4-highcpu-16` | training 0.41–0.43 s per tree; the job 1,570–1,604 s | 0.3412–0.3486 |
| a diagnostic run: S2-f1 with F2 or F3 added (71 columns), four targets to 1,000 trees, ten reading points | v2-s4-m3 | training 0.36 s per tree to 600; the job 1,907–1,962 s | 0.4145–0.4265 |
| DCNv2 C with the item ID, one target with three seeds at 3 epochs | v2-s4-m3, the T4 | an epoch 34.7 s (the mean); the job 726–787 s | 0.1693–0.1835 |
| DCNv2 C with the item ID and the attention, one target with three seeds at 3 epochs | v2-s4-m3, the T4 | an epoch 40.3 s (the mean); the job 815–880 s (695 s with two seeds, 486 s with one) | 0.1901–0.2052 |
| the lock's check: S2-f1 at 600 trees scored again on V1–V4 from its four models | v2-s4-m3, `c4-highcpu-16` | scoring 64.3–72.5 s a week; the job 426 s | 0.0926 |
| the lock's check: C seed 42 scored again on V1–V4 from its four models | v2-s4-m3, the T4 | the inputs' transform 31.4–35.4 s and the scoring 13.6–16.1 s a week; the job 544 s | 0.1269 |
| the lock's check: the blend of the two re-scored arms and the served Top-12 of V1–V4 | v2-s4-m3, `c4-highcpu-16` | the job 121 s | 0.0263 |
| one T week of candidates by the stage-5 path: the query list, R6's vectors from the chain, R5's fit, six channels at the lock's quotas (68,984–80,253 queries) | v2-s5-m0, `c4-highcpu-16` | 241–272 s per job | 0.0524–0.0591 |
| one T week's pre-ranking table at depth 800 with its sources (R12's vectors, R4's source, the lookups) and, for T1–T3, the pre-ranker's samples | v2-s5-m0 | 242–333 s per job | 0.0526–0.0724 |
| one T week's wide table (73 features) | v2-s5-m0 | 241–276 s per job | 0.0524–0.0600 |
| S2-f1 trained to 1,000 trees on a T week's window (four weeks of samples) and the week's panel scored at 600 without labels | v2-s5-m0, `c4-highcpu-16` | the part 578–603 s; the job 605–665 s, process peak 2.79–2.85 GB | 0.1315–0.1445 |
| C seed 42 trained (3 epochs) on a T week's window and the week's panel scored | v2-s5-m0, the T4 | the part 354–372 s; the job 393–424 s, process peak 5.50–5.67 GB | 0.0916–0.0989 |
| the stage-5 path of one T week from the chains to the frozen Top-12s, every part of T1–T4 together | v2-s5-m0 | 26 jobs, 8,955 s in all | 1.9785 for four weeks; about 0.49 a week (derived: the T parts of `jobs.csv` / 4) |
| one tick of v1's weekly pipeline on a T week (closes the week before, opens its own) | v2-s5-m1, `c4-highcpu-16` | 996–1,029 s per job | 0.2165–0.2237 |
| v1's close-only tick that closes and evaluates T4 | v2-s5-m1 | 213 s | 0.0463 |
| the one evaluation of T1–T4: seven orders, three stages, two slices, the verdicts, through the gate | v2-s5-m1 | 212 s | 0.0461 |
| one shard of the Kaggle week (76,222 customers): the six channels, the pre-ranking table at depth 800, the panel, the wide table and S2-f1's scores from K's saved models, each step in its own process | v2-s5-m2, `c4-highcpu-16` | the steps 553–655 s, the job 603–724 s; the largest step peak 4.92 GB (the wide table) | 0.1311–0.1574 |
| the same shard scored by K's C on the T4, with the blend and the two Top-12s | v2-s5-m2, the T4 | 181–212 s per job | 0.0422–0.0494 |
| K's training on T1–T4: both chains' updates, R5's one fit for every customer, T4's samples, the pre-ranker, S2-f1 (1,000 trees) and C (3 epochs) | v2-s5-m2 | 7 jobs, 1,419 s in all (S2-f1's job 513 s, C's 302 s) | 0.3165 |
| the two files of 1,371,980 rows written, their checks and round trip by a separate reader, and the label-free table over 18 shards | v2-s5-m2, `c4-highcpu-16` | the files 61 s, the checks and the table 654 s; the job 725 s | 0.1576 |
| one V or T week's pre-ranking table at depth 1,500 (100.0–122.4 M rows) with its copied sources, the check of its rows at depth ≤ 800 and, for V1–V4 and T1–T3, the pre-ranker's samples | v2-s5-m3, `c4-highcpu-16` | the table 232.0–306.6 s; the job 302–483 s | 0.0656–0.1050 |
| the pre-ranker at depth 1,500 for four targets (lambdarank, 50 trees, 38 features), each with its panel of 300 | v2-s5-m3 | LightGBM's training 51.5–60.8 s a target, the panel step 85.2–108.4 s; the job 724–784 s | 0.1574–0.1704 |
| S2-f1 with three LightGBM seeds on one V target, 1,000 trees each, scored at 600 | v2-s5-m3 | the job 1,389–1,721 s | 0.3019–0.3741 |
| the evaluation of four weeks at both depths: MAP@12 by slice, the stages, the use of the deeper rows (a binary search over 100–122 M keys a week) | v2-s5-m3 | the job 272 s (V, three seeds), 242 s (T, one seed); process peak 7.01 and 6.73 GB | 0.0591, 0.0526 |
| one evaluation job: the measurements and the rule of the recall search on D1–D4 | v2-s2-m0 | 1,820 s | 0.3956 |
| one evaluation job: the diagnosis tables of D1–D4 | v2-s1-m1 part C | 790 s | 0.1717 |
| one evaluation job: v2-s2-m0's evaluation again with v2's R6 | v2-s2-m1 part D | 787 s | 0.1711 |
| one full-customer tick as a pipeline: 48 tasks for 1,371,980 customers in 18 shards | v2-s6-m2, the T4 tick | 14,395 s on `c4-highcpu-16` and 4,226 s on the T4's machine, within 2 h 9 min | 4.1443 with the run's fee |
| one shard of that tick (the candidates to S2-f1's scores), and its DCNv2 scoring | v2-s6-m2, 36 shards | 627–800 s and 189–235 s per task | 0.1363–0.1739 and 0.0441–0.0548 (derived) |
| a full-customer release published: the checks of 618 files, the serving form of 1,371,980 customers, the monitoring rows | v2-s6-m2 | 353 and 355 s, about half of it writing 207 rows one by one | 0.0767, 0.0772 (derived) |
| one weekly update of R12 (`lr1e-4_e1`, 442 steps), with its load and its record | v2-s6-m3, the T4, five in one job | as before 23.5–38.0 s an update, its training 16.4–19.1 s; under deterministic algorithms 25.2–25.6 s, its training 18.7 s; the job 272 s | 0.0634 for the five |
| V4 from R12's vectors to both arms' scores and the five Top-12s, for one checkpoint | v2-s6-m3 | on `c4-highcpu-16` 1,056 and 1,116 s for two checkpoints, on the T4 725 s for four | 0.1603 a checkpoint (derived) |
| the score sources' signals of 14 kept weeks: vectors, neighbour lists, PSI, strength, gains | v2-s6-m3, `c4-highcpu-16` | the vectors 101.5 s, the tables 506.0 s; the job 663 s, process peak 2.03 GB | 0.1441 |
| a closed full-customer week's buyers moved out of its 18 shards: 79.14 GB read once, eight files at a time | v2-s6-m3, `c4-highcpu-16` | 421.2 s (187.9 MB/s), true peak 5.04 GB; the job 513 s | 0.1115 |
| two full-customer releases read as a rollback reads them (618 files each, 1,371,980 customers) | v2-s6-m3 | 67.4 and 66.5 s; the job 151 s | 0.0328 |
| a rollback of a full-customer release, as a person's command: its 618 files checked and its serving form loaded | v2-s6-m4, drill 5, six jobs on `c4-highcpu-16` | the job 61–91 s; the service followed 5.4–44.5 s after the pointer moved | 0.0133–0.0198 |
| one release refused by a check, and one published, for 68,984 customers (`o8-publish` alone) | v2-s6-m4, drills 3, 4, 9a and the check of `tick_cost` | 60–61 s refused, 91 s published | 0.0130–0.0133, 0.0198 |
| a withdrawn week's two chains made again (`tick-chains`: four tasks) | v2-s6-m4, drill 7 | 7.3 min | 0.1032 with the run's fee |
| two chain checkpoints compared with the originals: every tensor, 76,222 R6 lists, two dot products over 22,866,600 pairs | v2-s6-m4, drill 7 | the job 151 s | 0.0328 |
| the open half of a K tick for 68,984 customers after a copied close half, without and with DCNv2 | v2-s6-m4, drills 2 and 9b | 30.8 and 40.3 min | 0.4710 and 0.6724 with the run's fee |
| sixteen kept R12 checkpoints compared by the vectors of 1,000 probe articles | v2-s6-m4, drill 9b's scan | the job 121 s | 0.0263 |
| the end of a K tick again, with one of five shards left to finish: 15 tasks, 10 of them skipped by their records | v2-s6-m4, drill 2's second form | 14.3 min | 0.0801 with the run's fee |
| a K tick that stops at a stale checkpoint, after a copied close half: 6 tasks (`guard`, four skipped by their records, the one that refuses) | v2-s6-m5, drill 10 | 7.1 min | 0.0385 with the run's fee |
| a weekly update's tensors compared with its parent's (18 for R12, 19 for R6; about 35 MB a file) | v2-s6-m5, inside the K tick's two chain tasks | from the end of the training to the commit 3 s, the comparison in it; 2 to 3 s without it (v2-s6-m3's logs) | inside the task |

**Table 4: what was learned about speed.**

| Finding | Numbers | From |
|---|---|---|
| Neural training is faster on the T4 than on the CPU | R12's default (v2-s2-m2): one epoch in 237.1 s on the T4 against 1,638.9 s on `c4-highcpu-16` with 13 threads, 6.9 times faster and 6.4 times cheaper per epoch (derived). One R6 fine-tune (D3 to D4, 2 epochs): its training 59.35 s on the T4 against 154.58 s on `c4-highcpu-16` with 13 threads (2.6 times faster, derived); the whole step 144.88 s against 205.96 s; cost ratio 0.755, so the rule moved it to the GPU | `results/v2_s1_m2/gpu_bench_s1m2-gpu.csv`, `gpu_bench_s1m2-cpu.csv`, `device_rule.csv` |
| A step's time depends on the model, not only the device | R12 on the T4: 20–21 ms per step for GRU4Rec with history 20, 34 ms with 50; 43–48 ms for SASRec with 20, 86–92 ms with 50 (batch 1,024). The plan of v2-s2-m2 assumed 15–50 ms from R6's 10.5 ms, so its trainings cost 3.08 USD against 1.51–2.84 | `results/v2_s2_m2/r12_training_*.csv`, §4.3 Table 7 |
| The T4's time per step was planned at 20 ms and measured at 10.5 ms | The plan took it from that fine-tune, which ran under torch's deterministic algorithms (its record: "runtime setting deterministic"); a base training does not. Its 59.35 s over 3,868 steps (the steps of an update on the same week's rows in v2-s2-m1) is about 15.3 ms per step (derived), and the plan rounded up. The deterministic updates of v2-s2-m1 took 14.1–18.5 ms per step (18 updates, derived); the base trainings 10.4–10.5 ms (history 20) and about 13.0 ms (history 50, 154–157 s for 11,915 steps; derived) | `results/v2_s2_m1/r6_training_*.csv`, `r6_update_*.csv` |
| Vector scoring stays on the CPU | Scoring R5 and R6 with top-k on the T4 took 1.08–1.17 times numpy's time on the CPU and 1.51–1.74 times the torch path's, at 1.16–1.87 times the cost; the results were equivalent | `results/v2_s1_m2/device_rule.csv` |
| The torch path on the CPU against numpy | The same lists in 0.65–0.75 of numpy's time (R5: 17.1–26.8 s against 26.3–37.3 s per week; R6: 23.9–38.0 s against 32.7–50.6 s) | `results/v2_s1_m2/device_rule.csv` |
| The GPU profile has 5 CPUs | The container on `n1-standard-8` has a CPU quota of 5 of 8 vCPUs, so CPU work in a GPU job runs on 5 threads. End to end (the R5 fit on the CPU and one R6 fine-tune), the GPU profile took 165.98 s against 132.76 s on `c4-highcpu-16` (cost ratio 1.341); its R5 fit on 5 threads gave other lists for 99.94% of the D3 queries | `results/v2_s1_m2/device_rule.csv`, §3.3 |
| Jobs side by side | v2-s2-m0: the four week jobs ran 6,274 s in all within 3,353 s (up to three at once). v2-s2-m1: 34 jobs, 26,636 s of run time (7.40 machine hours) within 5.25 h, with up to 2 GPU and 3 CPU jobs at once; its 11 training jobs ran 11,744 s within 7,270 s (derived from the start and end times) | `jobs.csv` of both milestones |
| Inputs on local disk | Reading the 38 input files (2.54 GB) through the bucket's mount took 25.12 s; the copy to the local disk 1.16 s, its check 5.51 s, and reading the copy 0.42 s. The copy followed the reads through the mount, so its bytes were most likely in the page cache | `results/v2_s1_m2/local_inputs_s1m2-cpu.csv`, §3.3 Table 5 |
| Where the time goes now | In v2-s2-m1, measuring on the CPU cost about as much as training on the GPU: 7 week jobs 2.5974 USD (11,950 s) against 17 GPU jobs 3.0567 USD (13,108 s). In v2-s2-m2 training cost more than twice the measuring: 14 GPU jobs 3.3730 USD (14,464 s) against 7 week jobs 1.2661 USD (5,825 s), because R12's steps were slower and scoring top 400 cost 13–25 s per model. A model's measuring is 22–54 s of scoring top 700 and 7–14 s of measuring per week, and every (training, epoch) of a search is a model | `results/v2_s2_m1/jobs.csv`, `r6_measures_D*.csv` |
| Planning from the data's size works only with the same operation's rate | Part A's second run was planned from the first run's unit time (0.41 s per chunk and union of the RRF pass), measured at other depths; its tables job ran 1.90 times its planned high. Parts B and C were planned from their rows and queries times the second run's per-query rates and came at 0.23–0.36 of the plan, because those rates held work this run did not do (the prefix check, rows down to 1,500) and the plan counted fixed time (4 minutes to start, half a minute per step's process) that is mostly outside a job's run time (a generated week's steps summed 185–213 s, its job 241–272 s). The chain, planned from v2-s2-m1's time per new row on the T4, matched its rows: 0.116 ms per row against 0.112–0.113. So: scale by rows and queries from the rate of the same operation, and plan only what the run time holds | `results/v2_s2_m3/job_plan.csv`, `jobs.csv`, `frozen_generation_*.csv`, `chain_r6.csv`, §4.4 Tables 26 and 27 |
| A plan from the nearest measured operation can still be far off | v2-s3-m0 planned its table at v1's feature-build rate (154–266 k rows per s, 71 features with image and text similarities) and ran at 390–432 k, because its columns are lookups and dot products only: the F weeks cost 0.27–0.58 of their plan. The milestone came at 0.35–0.74 of its plan; the COLD-MLP, with no measured rate, was the only part inside its range. The measured rates of this milestone (Table 3) are the base of m1's plan | `results/v2_s3_m0/job_plan.csv`, `jobs.csv`, `prerank_generation_*.csv`, §5.1 Table 35 |
| The COLD-MLP trains faster and cheaper on the T4 | One epoch of 66.8 M rows: 161.6 s on the T4 against 245.0 s on `c4-highcpu-16` (1.52 times faster, 0.71 of the cost, derived); scoring 126.3 M rows took 73.1 s on the T4 | `results/v2_s3_m0/timing_*.csv` |
| A plan's start-up minutes are not run time | v2-s4-m0 came at 0.57 of its realistic plan and below every part's realistic estimate: the plan gave each job about 2 minutes to start, which Vertex AI's run time does not hold, and the wide table ran at about 150 k rows per second of assembly against v1's whole tick step on the same machine (148–182 s a week) | `results/v2_s4_m0/job_plan.csv`, `jobs.csv`, `wide_generation_*.csv`, §6.1 Table 56 |
| A staged search planned from one unit time | v2-s4-m1 was planned from m0's single training (0.38 s per tree) and came at 0.85 of its realistic plan, every stage but S5 below its estimate. S5 ran at rate 0.025 with 2,000 trees where the realistic path assumed 0.05 and 1,000, and rule E's check after each stage (S0's measured rates) put it at 65.1 minutes; it ran 71.6. The time per tree varied 0.31–0.42 s between runs of the same rows, without following the number of columns, and grew a little faster than the rows: 2.34 and 4.43 times S2-f1's on 1.85 and 4.02 times the rows (derived) | `results/v2_s4_m1/job_plan.csv`, `plan_checks.csv`, `search_timing_*.csv`, §6.2 Table 61 |
| DCNv2 trains on the T4 2.6 times as fast as on 13 CPU threads, but the T4 machine copies slowly | v2-s4-m2: an epoch 33.5 s on the T4 against 86.1 s on `c4-highcpu-16` (derived). The copy of the inputs ran at 29.5–77.6 MB/s on the T4's machine against 106.5 MB/s on the CPU's (9.4–9.9 GB a target); alone, unit-gpu's copy took 337 s, a third of its job. The plan from stage 3's COLD-MLP on the same machine held for the epoch (33 s against 32 planned) and came at 1.02 of the realistic total | `results/v2_s4_m2/dcn_timing_*.csv`, `job_plan.csv`, `jobs.csv`, §6.3 Tables 63 and 67 |
| A plan that presumes no result prices a search at its dearest | v2-s4-m2's phase B priced every stage after B1 at the incumbent's 5 epochs, so that it presumed no result; B1 adopted 1 epoch, and the phase came at 0.50 of its realistic plan (3.0331 against 6.0159 USD). B1 itself, priced from phase A's rates, came at 0.98 of its plan, and the attention's epoch was 1.21–1.37 times the reference's against 2 assumed | `results/v2_s4_m2/job_plan_b.csv`, `plan_checks_b.csv`, `jobs.csv`, §6.4 Table 73 |
| A plan from the same operation's rate holds within a machine's spread | v2-s4-m3 planned every part from m1's and m2's rates of the same operations and came at 0.97 of its realistic plan, nine of its ten parts at 0.81–0.97. The seed runs came at 1.38: the same 600 trees of S2-f1 trained 1.18–1.25 times and scored 1.28–1.32 times as long as in m1, on other machines of the same type | `results/v2_s4_m3/job_plan.csv`, `jobs.csv`, `search_timing_*.csv`, §6.5 Table 82 |
| A tick of the same pipeline on later weeks ran at the top of the earlier ticks' range | v2-s5-m1 planned v1's ticks T1–T4 from v2-s1-m1's mean on V1–V4 (901.5 s; range 756–1,030 s). They ran 996–1,029 s, 1.11–1.14 of the plan, and m1 came at 1.09 of its realistic plan (0.9672 against 0.8868 USD), inside its worst case | `results/v2_s5_m1/job_plan.csv`, `jobs.csv`, §7.2 Table 97 |
| A plan built from the same operations' rates holds for a whole path | v2-s5-m0 planned its 36 parts from stages 2–4's rates of the same operations and came at 0.92 of its realistic plan (2.6171 against 2.8477 USD). The LightGBM parts came at 1.31–1.39: the same 1,000 trees of S2-f1 ran 605–665 s a job against the 8 minutes planned, as m3's seed runs had (1.38). Every other part came at 0.41–1.14 | `results/v2_s5_m0/job_plan.csv`, `jobs.csv`, §7.1 Table 90 |
| A join of a whole table can pass the memory line where a binary search does not | v2-s5-m3's evaluation joined the table at depth 1,500 (about 120 M rows a week) with the panel and three Top-12s, and reached a true peak of 25.56 GB against the line of 25.0. A binary search over the table's sorted keys gives the same counts at 7.01 GB. On a synthetic table of 30 M rows (on the laptop), the joins added 4.4 GB above the inputs and the search 0.84 GB | `results/v2_s5_m3/jobs.csv`, the jobs' logs, `docs/decisions.md` 2026-12-17 |
| A plan that adds a step's time at the new size to the old job holds, with room | v2-s5-m3 planned each week job at 1,500 as the job at 800 plus the difference of stage 3's table step over the whole union, and came at 0.85 of its realistic plan: the week jobs at 0.56–0.72 (302–483 s against 9–10 minutes planned), the LightGBM parts at 0.88–0.97. The table at 1,500 took 1.51–1.64 times the table at 800, and LightGBM's training of the pre-ranker 2.17–2.62 times (Table 109) | `results/v2_s5_m3/job_plan.csv`, `jobs.csv`, `depth_costs.csv`, §7.4 Table 110 |
| A week's measured rate scales to every customer, if the plan prices every read | v2-s5-m2 planned a shard of 76,222 customers as one week of m0's path and came at 0.90 of its realistic plan (4.4410 against 4.9447 USD): the 18 shards at 0.92 and their DCNv2 parts at 0.85. The one part above its worst case was the submission job (725 s against 6 minutes planned): its plan priced the reading of the Top-12 files, not the label-free table's reading of every shard's table, panel and channels | `results/v2_s5_m2/job_plan.csv`, `jobs.csv`, `plan_checks.csv`, §7.3 Table 102 |
| A plan from the same operation's measured rate holds | v2-s3-m2 planned its three jobs from m1's rates of the same operations (the same model scored, the same configuration trained): each came within its range (0.1248, 0.1643 and 0.1313 USD against 0.10–0.16, 0.16–0.26 and 0.12–0.20), 0.4204 against 0.38–0.61 in all | `results/v2_s3_m2/job_plan.csv`, `jobs.csv`, §5.3 Table 45 |
| The allocation and the RRF pass grow with the ceiling | The first run of v2-s2-m3 (channels to 150–1,000 rows) allocated in 2.0 minutes and measured 109 unions in 61.0 minutes, 0.41 s per chunk and union. The second (every channel to 1,500) allocated in 59.5 minutes and measured 22 unions in 87.1 minutes, about 2.9 s per chunk and union (derived). Its tables job was planned at 45–80 minutes from the first run's 0.41 s and took 152.0, and the run passed its cap of 4 USD by 0.22 USD | `results/v2_s2_m3/jobs.csv`, `job_plan.csv`, §4.4 Tables 8 and 9 |
| A small rehearsal shows the code, not the time | v2-s6-m2's smoke ran the same code on 5% of the customers. `c3-samples` took 6.4 minutes there and passed 60 at full size, against 20 planned: it reads 80 GB twice through the bucket's mount where the smoke read 5.6. The shards, planned from v2-s5-m2's measured rate, came at 1.06 of their planned minutes (derived) | §10.3, Tables 8 and 9 |
| A table appended row by row through the bucket's mount costs about a second a row | Every append uploads the whole object again. A listing of 3,852 files had written 288 rows when it was stopped after 280 s; with its table in one write, the whole job took 31 s. 207 monitoring rows take about 3 of `o8-publish`'s 6 minutes | §10.3 |
| A mounted bucket gives more to several readers | The move of `c3-samples` read 79.14 GB in 421.2 s with eight readers and each file once (187.9 MB/s). m2's read every file twice, one at a time, and took 3,574 s | `results/v2_s6_m3/state_records/s6m3-move/`, `move_rates_m2_k.csv`, §10.4 |
| torch's deterministic algorithms cost R12's update little on the T4 | Its training took 18.7 s against 17.5 s, the mean of three as before (1.07 times). The job's first update, one of the three, was its slowest as a whole (38.0 s against 23.5 and 24.1 s; why was not measured) | `results/v2_s6_m3/state_records/s6m3-r12/`, §10.4 |
| A task alone, as a job of its own, costs little more than its own work | v2-s6-m4 made a refusal or a publish in 60–91 s and 0.0130–0.0198 USD, because only `o8-publish` ran, on a copy of a finished attempt. A whole K tick of the smoke cost 0.8143 USD with its run's fee | `results/v2_s6_m4/jobs.csv`, `results/v2_s6_m3/jobs.csv`, §10.5 |
| Waits for a machine are not in the cost, but they are in the time | m4's jobs waited 79 s (median) for a C4 machine and 163 s for a T4, from their creation to their start; the longest wait was 668 s | `results/v2_s6_m4/jobs.csv` (derived) |

**Table 5: the computed costs against the bill** (v2-s5-m4; `results/v2_s5_m4/billing_compare.csv`, `billing_hours.csv`, `billing_rate.csv`, `billing_skus.csv`, written by `scripts/v2_stage5_close.py billing`). The bill is the billing report of the project, grouped by SKU, from 2026-12-01 to 2026-12-17, the day the user exported it. It was read where it lies, outside the repository, and only aggregated rows were written. **The billing account's currency is the Australian dollar** (the user's answer of 2026-12-17; the export writes only "$"). The rate is derived from the export alone: the billed cost of `n1-standard-8`'s core and RAM SKUs over its machine hours, against its list price, gives **1.506433 AUD per USD**. The computed USD of a category is its hours × the list price of `configs/v2/cloud.yaml`.

| Category | In the computed cost | Computed, USD | Billed, AUD | Billed, USD at the rate | Billed over computed | Billed after the export's savings, AUD |
|---|---|---|---|---|---|---|
| the C4 machines (`c4-highcpu-16`, core and RAM) | yes | 46.566594 | 70.14 | 46.560307 | 0.999865 | 10.352538 |
| the N1 machines (the GPU jobs' `n1-standard-8`, core and RAM) | yes | 9.672094 | 14.57 | 9.671852 | 0.999975 | 0.603919 |
| the accelerators (the T4) | yes | 8.908555 | no row: 0.0 | 0.0 | 0.0 | 0.0 |
| **the computed categories** | yes | **65.147243** | **84.71** | **56.232158** | 0.863155 | 10.956457 |
| the image registry's storage | no | 0 | 5.12 | 3.398756 | – | 1.570102 |
| the buckets' storage (both buckets) | no | 0 | 3.04 | 2.018012 | – | 0.85487 |
| the buckets' operations | no | 0 | 2.33 | 1.5467 | – | 0.565448 |
| the jobs' boot disks | no | 0 | 1.99 | 1.321001 | – | 0.199894 |
| a Colab runtime (not a job of v2) | no | 0 | 1.68 | 1.115217 | – | −0.000005 |
| network (downloads to the laptop; the jobs' image pulls, billed 0) | no | 0 | 0.22 | 0.14604 | – | 0.195463 |
| network monitoring | no | 0 | 0.03 | 0.019915 | – | 0.0 |
| licence fees, logging, the scheduler | no | 0 | 0.0 | 0.0 | – | 0.0 |
| **the whole bill** | | **65.147243** | **99.12** | **65.797799** | 1.009986 | **14.342229** |

- **The hours match** (`billing_hours.csv`; no currency is needed). The C4 SKUs bill 952.19 core-hours and 1,904.37 GiB-hours. The jobs' 59.512 hours × 16 vCPUs and × 32 GiB give 952.19 and 1,904.37. The N1 SKUs bill 177.06 and 663.99, against 177.06 and 663.99 from the GPU jobs' 22.133 hours × 8 vCPUs and × 30 GiB. Every ratio is within 0.003% of 1, failed jobs included: Vertex AI's start-to-end run time is what the bill charges. The boot disks are billed in GiB-months, about 744 GiB-hours each (derived: 743.9 and 745.2 GiB-hours of the jobs' 100 GiB disks per billed GiB-month), the hours of December.
- **The T4 is not in the export.** No SKU holds "T4", against 22.133 accelerator hours, 8.9086 USD computed. The N1 hosts of the same jobs are billed hour for hour, so the GPU jobs ran. Whether the GPUs' charge is missing from this export or was not billed cannot be told from it.
- **Like for like, the bill equals the computed cost.** The machines' SKUs bill 56.2322 USD at the rate, against 56.2387 USD computed for the same machines (−0.01%, derived). The rate is known to ±0.069% from the export's rounding to cents.
- **The C4 price** (`billing_rate.csv`). The computed cost priced `c4-highcpu-16` at the prediction table's 0.7824784 USD per hour, because the pricing page's training table lists no C4. The bill charges C4 training SKUs: "Vertex AI: Training/Pipelines on C4 Instance Core in Iowa" and "… C4 Instance RAM in Iowa".
  - At the rate they charge 0.039842 USD per vCPU-hour and 0.004528 USD per GiB-hour (derived), so 0.78237 USD per hour of `c4-highcpu-16`.
  - That is −0.014% from the prediction table's price, within the export's rounding: **the C4 price of the computed cost is the price the bill charges.**
- **Never in the computed cost**: 14.41 AUD, 9.5656 USD at the rate (derived). The largest are the image registry's storage and the buckets' storage.
  - The bill is the project's, so these include v1's demo: the stage-3 bucket's storage and v1's images. The export does not separate them.
  - The Colab runtime is not a job of v2's records.
- **The export's savings** (its "Other savings" column, not named further) bring the 99.12 AUD to 14.342229 AUD, 9.5207 USD at the rate.

**What a plan should add to a computed cost** (derived from Table 5 at the rate; each a rate of this bill):
- **The boot disk of every job**: 0.0124 USD per hour of `c4-highcpu-16` (+1.6% of its price) and 0.0264 USD per hour of `n1-standard-8` (+6.0% of its price, +3.1% of a GPU job's 0.8394977).
- **The bucket's operations**: 1.5467 USD over the period, 2.4% of the computed cost. They include the laptop's listings and downloads, not only the jobs'.
- **Together**: the boot disks and the operations were 2.8677 USD, 5.1% of the billed machines (56.2322 USD). A plan should add about 5% to a computed cost for the job-related costs it leaves out.
- **Storage at rest, a month**:
  - the bucket at 0.0191 USD per GiB-month as billed, 0.95 of the list price of 0.020 (the export does not say why);
  - the image registry at 0.0986 USD per GiB-month.
  - Neither is a job's cost, and both grow with every milestone's state and image (Table 6).
- **Downloads to the laptop**: 0.187 USD per GiB.
- **The GPU**: until a bill shows the T4's charge, a GPU job's price in a plan is the list price only.

**Table 6: the v2 bucket's states** (v2-s5-m4; `results/v2_s5_m4/bucket_states.csv`, written by `scripts/v2_stage5_close.py storage`). Each state was measured one at a time with `infra/operate.sh v2-state-size` on 2026-12-17, 01:59–02:01 UTC, taking 4–21 s a state. The 19 below `states/` add up exactly to that folder's total by `v2-bucket-size`, 354,641,684,288 bytes; its `gcloud storage du` ran 32 minutes to its end (02:01–02:33 UTC). The monthly cost is the list price, 0.020 USD per GiB-month. "Still read by" names the locks and K's path (`configs/v2/kaggle.yaml`) that name the state; a state that only finished milestones' configs name is marked "nothing reads it any more". **Nothing was deleted: the user decides.**

| State | What it holds | Objects | Bytes | GiB | USD a month | Still read by | Status |
|---|---|---|---|---|---|---|---|
| `states/bench-c4h16-t16` | v2-s1-m0: the benchmark at 16 threads | 215 | 5,850,291,174 | 5.449 | 0.109 | – | **nothing reads it any more** |
| `states/bench-c4h16-t8` | v2-s1-m0: the benchmark at 8 threads | 215 | 5,850,275,685 | 5.448 | 0.109 | – | **nothing reads it any more** |
| `states/s1m1-v1-baseline` | v2-s1-m1: v1 on V1–V4 (part A) | 462 | 12,065,252,245 | 11.237 | 0.2247 | – | **nothing reads it any more** |
| `states/s1m1-v1-after-v4` | v1's state after V4, continued by v1's ticks T1–T4 in v2-s5-m1 | 804 | 23,688,189,615 | 22.061 | 0.4412 | – | **nothing reads it any more** |
| `states/s1m1-d-recall` | v2-s1-m1: v1's channels on D1–D4 (parts B and C) | 77 | 2,643,892,072 | 2.462 | 0.0492 | – | **nothing reads it any more** |
| `states/s2m0-recall` | stage 2: the recall state (v2's R6, R12, R7–R11) | 442 | 13,702,821,485 | 12.762 | 0.2552 | K's path, the recall lock | still read |
| `states/s2m3-candidates` | v2-s2-m3: the frozen candidates of D, F and V | 1,870 | 10,123,722,287 | 9.428 | 0.1886 | K's path | still read |
| `states/s3m0-prerank` | v2-s3-m0: the F weeks' tables and samples | 536 | 29,743,014,055 | 27.7 | 0.554 | – | **nothing reads it any more** |
| `states/s3m1-search` | v2-s3-m1/m2: the pre-ranker's search, its lock's models, the F panels | 1,129 | 7,902,585,521 | 7.36 | 0.1472 | K's path, the pre-ranker lock | still read |
| `states/s4m0-ranking` | v2-s4-m0: the V weeks' tables, panels, wide table, samples | 835 | 29,243,595,312 | 27.235 | 0.5447 | K's path | still read |
| `states/s4m1-lgb` | v2-s4-m1: the LightGBM ranker's search | 708 | 1,896,277,641 | 1.766 | 0.0353 | the ranker lock | still read |
| `states/s4m2-dcn` | v2-s4-m2: DCNv2's phases A and B | 2,418 | 11,586,359,252 | 10.791 | 0.2158 | the ranker lock | still read |
| `states/s4m3-final` | v2-s4-m3: the arms side by side, the lock's check | 1,026 | 3,990,438,783 | 3.716 | 0.0743 | – | **nothing reads it any more** |
| `states/s5m0-test` | v2-s5-m0: the stage-5 path and the frozen predictions of T1–T4 | 2,287 | 27,735,202,455 | 25.83 | 0.5166 | K's path | still read |
| `states/s5m1-eval` | v2-s5-m1: the one evaluation of T1–T4 | 8 | 15,884 | 0.0 | 0.0 | – | **nothing reads it any more** |
| `states/s5m2-kaggle` | v2-s5-m2: K's models and the full-customer run | 7,776 | 100,519,034,449 | 93.616 | 1.8723 | K's path; stage 6 | **stage 6 starts from it** |
| `states/s5m3-depth` | v2-s5-m3: the depth follow-up | 1,856 | 63,397,900,927 | 59.044 | 1.1809 | – | **nothing reads it any more** |
| `states/s5m3-depth-control` | v2-s5-m3: the first control attempt (never written again) | 28 | 164,021,358 | 0.153 | 0.0031 | – | **nothing reads it any more** |
| `states/s5m3-depth-control-2` | v2-s5-m3: the control check | 147 | 4,538,794,088 | 4.227 | 0.0845 | – | **nothing reads it any more** |
| `scratch/smoke` | v2-s1-m0: the smoke test (two empty objects) | 2 | 0 | 0.0 | 0.0 | – | **nothing reads it any more** |
| **all 20** | | **22,841** | **354,641,684,288** | **330.286** | **6.6057** | | |

- **The bucket**: with `inputs/` (2,539,357,104 bytes, unchanged since 2026-12-10) and `scratch/` (0 bytes), it holds 357,181,041,392 bytes, 332.65 GiB, about 6.65 USD a month (derived). That equals the figure derived at the end of m3.
- **What is still read**: 7 states, 95.17 GiB, about 1.90 USD a month, which the locks or K's path name, and the state stage 6 starts from, `states/s5m2-kaggle`, 93.62 GiB, about 1.87 USD a month (derived).
- **What nothing reads any more**: 12 states, 141.50 GiB, about 2.83 USD a month (derived). The largest are m3's state (59.04 GiB), stage 3's first state (27.70 GiB) and v1's state after T4 (22.06 GiB).
  - Each one's milestone has its tables in `results/`, so deleting a state would remove models and intermediate files, not a record.
  - The only v2 command that deletes names a state under `scratch/` (AGENTS.md §13), so deleting a state under `states/` would need the user's word and a command of its own.

**Table 7: the computed costs of stage 6 against the bill** (v2-s6-m5; `results/v2_s6_m5/billing_compare.csv`, `billing_hours.csv`, `billing_rate.csv`, `billing_skus.csv`, `billing_storage.csv`, written by `scripts/v2_stage6_close.py bill`). The bill is the user's billing report of the project, grouped by SKU, for the days 2026-12-17 to 2026-12-23 (Pacific time), which hold every job of stage 6. The user exported it on the evening of 2026-12-25, Sydney time. It was read like the first one (Table 5): where it lies, outside the repository, with only aggregated rows written, and with the rate derived from it alone, **1.505317 AUD per USD**, known to ±0.19% (derived). The computed USD of a category is its hours × the list price; of the runs, 0.03 USD each.

| Category | In the computed cost | Computed, USD | Billed, AUD | Billed, USD at the rate | Billed over computed |
|---|---|---|---|---|---|
| the C4 machines (`c4-highcpu-16`, core and RAM) | yes | 15.58284 | 23.38 | 15.531616 | 0.996713 |
| the N1 machines (the GPU jobs' `n1-standard-8`, core and RAM) | yes | 2.314631 | 3.47 | 2.305163 | 0.995909 |
| the accelerators (the T4) | yes | 2.131908 | no row: 0.0 | 0.0 | 0.0 |
| the fees of the pipeline runs | yes | 0.99 | 1.45 | 0.963252 | 0.972982 |
| **the computed categories** | yes | **21.019379** | **28.3** | **18.800031** | 0.894414 |
| the image registry's storage | no | 0 | 5.23 | 3.474352 | – |
| the buckets' storage (both buckets) | no | 0 | 3.79 | 2.517743 | – |
| the buckets' operations | no | 0 | 2.39 | 1.587706 | – |
| the jobs' boot disks | no | 0 | 0.58 | 0.385301 | – |
| network (downloads to the laptop; the jobs' image pulls, billed 0) | no | 0 | 0.39 | 0.259082 | – |
| the services on Cloud Run | no | 0 | 0.02 | 0.013286 | – |
| BigQuery's queries, logging, monitoring, the scheduler, the pipelines' metadata | no | 0 | 0.0 | 0.0 | – |
| **the whole bill** | | **21.019379** | **40.7** | **27.037501** | 1.286313 |

- **A pipeline task is billed from its start to its end** (`billing_hours.csv`; no currency is needed). m0's trial had left this open (§10.1).
  - The C4 SKUs bill 317.4 core-hours. The jobs have 318.64 from start to end, and 477.20 from creation to end: the bill is 0.9961 of the first and 0.6651 of the second.
  - For the N1 hosts it is 42.2 against 42.37 and 94.35: 0.9959 and 0.4473. The RAM SKUs say the same.
  - So the waits for a machine, 9.91 hours of C4 and 6.50 of N1 (derived), are not billed, and every computed cost of v2 already counts the billed span.
  - 28 of the 533 jobs have a run time of 0 s in the platform's record: skipped tasks and other very short ones. They are in the hours from creation only, and the bill agrees without them.
- **The missing 0.4% is three jobs that were cancelled by hand**: m2's first retention listing (280 s on C4) and the two chain tasks of drill 1's cancelled run (36 and 44 s on N1; they had not started, and the record counts them from their creation). Without them every ratio is within 0.011% of 1 (derived from `jobs.csv`). The two tasks that the platform stopped at their time limit, after 3,631 and 197 s, are billed. The export names no job: all of this is read from the sums.
- **A run's fee is the list price**, 0.03 USD at the rate (derived: 1.445984 AUD for 32 runs). Stage 6 made 33 runs. Which one has no fee the export does not say; two are candidates, the trial's first, refused before any task (§10.1), and drill 1's second, cancelled by hand (§10.5).
- **Like for like, the bill equals the computed cost.** The machines and the fees are 18.800031 USD billed against 18.887471 computed: −0.46%, and +0.07% without the three jobs and one fee (derived), inside the rate's ±0.19%.
- **The T4 is not in this export either**: 5.30 accelerator hours, 2.131908 USD computed, while the hosts of the same jobs are billed. Over both periods it is 27.43 hours and 11.04 USD (derived). Neither export can tell whether the GPUs were not billed or are shown elsewhere.
- **The whole bill is above 26 USD, the number of stage 6's cap.** The cap counts computed costs (the user's decision of 2026-12-22), and those are 21.02 USD. 12.4 AUD, 8.24 USD (derived), were never in a computed cost. The bill is the project's, so v1's demo is in it too.
- **The export's savings** took off 0.02 AUD, the services' CPU. In the first period they had taken off 84.78 of 99.12 AUD (derived from Table 5). The exports do not name them.
- **What a plan should add now**: the boot disks and the buckets' operations were 1.973 USD, 11.1% of the billed machines (17.837 USD), where the first period had 5.1% (derived).
  - The disks' share is as before, 2.2% against 2.3%. The operations are 8.9% against 2.8%: 301,283 of Class A and 193,223 of Class B, in 0.31 of the first period's machine hours.
  - Which of them come from the ticks, from the drills' copies or from the laptop's listings the export does not say.
- **At rest, a day** (`billing_storage.csv`): the v2 bucket's 707.08 GiB cost 0.6877 AUD, and the images 0.7471 AUD at the week's average of 153.671 GiB. Together that is 1.43 AUD or 0.95 USD a day, about 30 USD in 31 days (derived), with nothing running, until the user decides what is deleted (§10.7, the keep set). The clean-up followed on 2026-12-25 and 26 (Table 8).

**Table 8: what is at rest, before and after the clean-up** (v2-s7-m0; `results/v2_s7_m0/storage_plan.csv`, `storage_after.csv`, `bucket_after.csv`, `registry_after.csv`, `registry_stored_size.csv`; list prices, 0.020 USD per GiB-month for a bucket and 0.10 above the first 0.5 GiB for the registry; every USD is derived, no bill of these days was read):

| What | Before, GiB | After, GiB | USD a month before | USD a month after |
|---|---|---|---|---|
| the v2 bucket, live objects | 707.08 | 13.29 | 14.14 | 0.27 |
| its soft-deleted versions, until 2027-01-02 | 0.08 | 693.86 | – | about 3.19 once |
| the registry, as it says of itself | 173.04 | 12.92 (2026-12-26, 06:21 UTC) | 17.25 | 1.24 |
| the 15 images that stay, their sizes added up | – | 11.67 | – | at most 1.12 |
| v1's bucket, not touched | 35.17 | 35.17 | 0.70 | 0.70 |

- **The bucket** costs 2% of what it did (derived). The soft-deleted week is the price of the way back.
- **The registry** still gave its old size 16 minutes after the last image went, and 1 h 43 min after it; 4.26 hours after it, it gave 13,871,564,082 bytes (**measured**, `registry_stored_size.csv`). Google's page says that unreferenced layers are deleted daily, not at once (`docs/v2/mlops_v2.md` §13.6).
- **v1's bucket** holds the same bytes as on 2026-11-23, folder by folder (37,764,214,551 in all): the demo was not touched.
- **Together** the v2 bucket and the images should cost about 1.5 USD a month instead of 31.4 (derived: 0.27 and 1.24, against 14.14 and 17.25).

**The budget.** The computed cost of v2 to the end of v2-s2-m2 was 15.4978 USD (15.5%, derived), over 89 jobs: 7.905 GPU hours and 11.325 CPU hours. v2-s2-m3: 22 jobs, 0.109 GPU hours and 7.894 CPU hours (derived: 394 s and 28,420 s), 6.2691 USD computed. Stage 2 (v2-s2-m0 to m3): 91 jobs, 19.1505 USD. **v2 to the end of v2-s2-m3: 111 jobs, 8.014 GPU hours and 19.219 CPU hours, 21.7669 USD of the budget of 100 USD (21.8%, derived).** v2-s3-m0: 15 jobs, 0.344 GPU hours and 1.309 CPU hours (derived: 1,237 s and 4,711 s), 1.3124 USD computed of its cap of 5; stage 3 so far 1.3124 of its cap of 20 USD. **v2 to the end of v2-s3-m0: 126 jobs, 8.358 GPU hours and 20.528 CPU hours, 23.0793 USD of the budget of 100 USD (23.1%, derived).** v2-s3-m1: 32 jobs, 4.770 GPU hours and 7.579 CPU hours, 9.9349 USD of its cap of 27. v2-s3-m2: 3 jobs, 0.537 CPU hours (derived: 1,934 s), 0.4204 USD of its cap of 2. **Stage 3 (v2-s3-m0 to m2): 50 jobs, 5.114 GPU hours and 9.425 CPU hours, 11.6677 USD of its cap of 30. v2 to the end of stage 3: 161 jobs, 13.128 GPU hours and 28.644 CPU hours, 33.4346 USD of the budget of 100 USD (33.4%, derived).** v2-s4-m0: 20 jobs, 0.034 GPU hours and 1.630 CPU hours (derived: 121 s and 5,868 s), 1.3037 USD of its cap of 6; stage 4 so far 1.3037 of its cap of 30. **v2 to the end of v2-s4-m0: 181 jobs, 13.162 GPU hours and 30.274 CPU hours, 34.7383 USD of the budget of 100 USD (34.7%, derived).** v2-s4-m1: 20 jobs, 12.903 CPU hours (derived: 46,451 s), 10.0964 USD of its cap of 15; stage 4 so far 11.4001 of its cap of 30 (derived). **v2 to the end of v2-s4-m1: 201 jobs, 13.162 GPU hours and 43.177 CPU hours, 44.8347 USD of the budget of 100 USD (44.8%, derived).** v2-s4-m2's phase A: 9 jobs, 1.427 GPU hours and 0.261 CPU hours (derived: 5,138 s and 940 s), 1.4025 USD of its cap of 8; stage 4 so far 12.8026 of its cap of 30 (derived). **v2 to the end of v2-s4-m2's phase A: 210 jobs, 14.589 GPU hours and 43.438 CPU hours, 46.2372 USD of the budget of 100 USD (46.2%, derived).** v2-s4-m2's phase B: 18 jobs, 3.464 GPU hours and 0.160 CPU hours (derived: 12,470 s and 576 s), 3.0331 USD of its cap of 11; m2 in all 27 jobs and 4.4356 USD; stage 4 so far 15.8357 of its cap of 30 (derived). **v2 to the end of v2-s4-m2: 228 jobs, 18.053 GPU hours and 43.598 CPU hours, 49.2703 USD of the budget of 100 USD (49.3%, derived).** v2-s4-m3: 17 jobs, 2.017 GPU hours and 2.243 CPU hours (derived: 7,260 s and 8,074 s), 3.4479 USD of its cap of 7. **Stage 4 (v2-s4-m0 to m3): 84 jobs, 6.942 GPU hours and 17.197 CPU hours, 19.2836 USD of its cap of 30 (64.3%, derived). v2 to the end of stage 4: 245 jobs, 20.070 GPU hours and 45.841 CPU hours, 52.7182 USD of the budget of 100 USD (52.7%, derived).** v2-s5-m0: 37 jobs, 0.806 GPU hours and 2.480 CPU hours (derived: 2,902 s and 8,927 s), 2.6171 USD of its cap of 8; stage 5 so far 2.6171 of its cap of 20. **v2 to the end of v2-s5-m0: 282 jobs, 20.876 GPU hours and 48.321 CPU hours, 55.3352 USD of the budget of 100 USD (55.3%, derived).** v2-s5-m1: 6 jobs, 1.236 CPU hours (derived: 4,450 s), 0.9672 USD of its cap of 3; stage 5 so far 3.5843 of its cap of 20 (derived). **v2 to the end of v2-s5-m1: 288 jobs, 20.876 GPU hours and 49.557 CPU hours, 56.3024 USD of the budget of 100 USD (56.3%, derived).** v2-s5-m2: 50 jobs, 1.258 GPU hours and 4.326 CPU hours (derived: 4,527 s and 15,575 s), 4.4410 USD of its cap of 10; stage 5 so far 93 jobs and 8.0253 USD of its cap of 20 (derived). **v2 to the end of v2-s5-m2: 338 jobs, 22.133 GPU hours and 53.884 CPU hours, 60.7434 USD of the budget of 100 USD (60.7%, derived from every `jobs.csv`).** v2-s5-m3: 43 jobs, 5.628 CPU hours (derived: 20,261 s), 4.4038 USD of its cap of 10; stage 5 so far 136 jobs and 12.4291 USD of its cap of 20 (derived). **v2 to the end of v2-s5-m3: 381 jobs, 22.133 GPU hours and 59.512 CPU hours, 65.1472 USD of the budget of 100 USD (65.1%, derived from every `jobs.csv`).** The bucket at rest holds 188,561,290,570 bytes (`v2-bucket-size` on 2026-12-10, after v2-s5-m1: `inputs/` 2,539,357,104, `states/` 186,021,933,466, `scratch/` 0). The states grew by 12,044,921,523 bytes since v2-s5-m0: v1's ticks T1–T4 took `states/s1m1-v1-after-v4` from 337 files and 11,643,283,976 bytes to 804 objects and 23,688,189,615 bytes, and `states/s5m1-eval` holds 8 objects and 15,884 bytes (`v2-state-size`). That is about 3.51 USD a month (derived: 175.61 GiB × 0.020 USD). After v2-s5-m2, `states/` holds 286,540,967,915 bytes and `scratch/` 0 (`v2-bucket-size` on 2026-12-14): the states grew by exactly m2's state, `states/s5m2-kaggle` (7,776 objects, 100,519,034,449 bytes, `v2-state-size`), most of it the 18 shards' candidates, tables and wide tables. m2 wrote nothing below `inputs/`, so with its 2,539,357,104 bytes of 2026-12-10 the bucket holds 289,080,325,019 bytes, about 5.38 USD a month (derived: 269.23 GiB × 0.020 USD). v2-s5-m3 wrote three states (`v2-state-size` on 2026-12-17): `states/s5m3-depth` 1,856 objects and 63,397,900,927 bytes, `states/s5m3-depth-control-2` 147 objects and 4,538,794,088 bytes, and `states/s5m3-depth-control`, the first control attempt, 28 objects and 164,021,358 bytes. Nothing else was written, so the bucket holds about 357,181,041,392 bytes (derived: the total of 2026-12-14 plus m3's three states; `v2-bucket-size` was not run again), about 6.65 USD a month (derived: 332.65 GiB × 0.020 USD). v2-s5-m4 ran no cloud job. It measured the bucket to the end on 2026-12-17: `states/` 354,641,684,288 bytes, `scratch/` 0 and `inputs/` 2,539,357,104, so exactly the figure derived after m3 (Table 6). **Stage 5 (v2-s5-m0 to m4): 136 jobs, 2.064 GPU hours and 13.670 CPU hours, 12.4291 USD of its cap of 20 (62.1%, derived). v2 to the end of stage 5: 381 jobs, 22.133 GPU hours and 59.512 CPU hours, 65.1472 USD computed of the budget of 100 USD (65.1%, derived from every `jobs.csv`).** The bill of the same period is 99.12 AUD before the export's savings, 65.80 USD at the rate the export gives; it holds no row for the T4 (Table 5). v2-s6-m0: 30 jobs, 0.3336 USD of its cap of 1.5. v2-s6-m1: 57 jobs, 1.1176 USD of its cap of 3. v2-s6-m2: 179 jobs, 2.910 GPU hours and 11.612 CPU hours (derived: 10,476 s and 41,805 s), 11.7094 USD of its cap of 16; stage 6 so far 266 jobs and 13.1606 USD of its cap of 20 (derived). **v2 to the end of v2-s6-m2: 647 jobs, 25.304 GPU hours and 72.240 CPU hours, 78.3079 USD of the budget of 100 USD (78.3%, derived from every `jobs.csv`).** m1's and m2's states add 13,989,176,637 and 228,353,706,717 bytes (`v2-state-size`), so the bucket holds about 558 GiB, about 11.17 USD a month (derived). v2-s6-m3: 89 jobs, 1.091 GPU hours and 3.677 CPU hours (derived: 3,927 s and 13,237 s), 3.8829 USD of its cap of 9; stage 6 so far 355 jobs and 17.0435 USD of its cap of 26 (derived). **v2 to the end of v2-s6-m3: 736 jobs, 26.395 GPU hours and 75.917 CPU hours, 82.1907 USD of the budget of 100 USD (82.2%, derived from every `jobs.csv`).** m3's states add 75,817,617,257 bytes (`v2-state-size`), so the bucket holds about 629 GiB, about 12.58 USD a month (derived). v2-s6-m4: 123 jobs, 0.538 GPU hours and 2.146 CPU hours, 2.4005 USD of its cap of 6; stage 6 in all 478 jobs and 19.4440 USD of its cap of 26 (derived). **v2 to the end of v2-s6-m4: 859 jobs, 26.932 GPU hours and 78.062 CPU hours, 84.5913 USD computed of the budget of 100 USD (84.6%, derived from every `jobs.csv`).** With m4's states the bucket held 676.42 GiB, about 13.53 USD a month, measured state by state on 2026-12-23 (`results/v2_s6_m4/bucket_states.csv`). v2-s6-m5: 55 jobs, 0.498 GPU hours and 1.364 CPU hours, 1.5755 USD of its cap of 4; stage 6 in all 533 jobs and 21.0196 USD of its cap of 26 (derived). **v2 to the end of stage 6, with m5: 914 jobs, 27.430 GPU hours and 79.427 CPU hours, 86.1668 USD computed of the budget of 100 USD (86.2%, derived from every `jobs.csv`).** With m5's states the bucket holds 707.08 GiB, about 14.14 USD a month, measured on 2026-12-24 (`results/v2_s6_m5/bucket_states.csv`). v2-s7-m0: 2 jobs, 0.084 CPU hours (derived: 302 s), 0.0656 USD of its cap of 1. **v2 to the end of v2-s7-m0: 916 jobs, 27.430 GPU hours and 79.511 CPU hours, 86.2325 USD computed of the budget of 100 USD (86.2%, derived from every `jobs.csv`).** After it the bucket holds 13.29 GiB, about 0.27 USD a month (Table 8). v2-s7-m1 ran no cloud job.

**The two bills of these days** (Tables 5 and 7) add up to 139.82 AUD, 92.84 USD at their two rates, before savings (derived; the first export was made on 2026-12-17, so part of that day may be in both). They hold the storage, the images, the operations and v1's demo, which no computed cost holds. They do not hold the T4's 11.04 USD, nor about 1.0 AUD of storage, images, operations and downloads of the last days before 17 December: the first export was made on the day its period ended, and it had 3.19 AUD of them after savings, where the second export's column of change gives 4.22 to 4.23 for 10 to 16 December alone (derived; the column holds whole percents). For the machines and their disks the two exports agree.

## 10. Stage 6: MLOps for v2

Stage 6 runs v2's weekly tick as a pipeline, with releases, publishing, v2's own service, monitoring, retention and drills (the user's task and seven decisions of 2026-12-17; the design is `docs/mlops_v2.md`). Nothing of the system changes: the pipeline calls the functions of stages 2–5, and no lock, feature or model setting is touched.

### 10.1 v2-s6-m0: the design, the rules fixed before any tick, and the trial of the orchestrator

**Phase 1** (approved by the advisor on 2026-12-17): the design `docs/mlops_v2.md`, the draft configs of the tick, the monitoring and the releases, the proposal of `infra/setup.sh` (section 11: a service account for pipeline runs and two custom roles), and the trial's job plan. The user ran `infra/setup.sh`.

**Phase 2, the trial**: a toy pipeline, `trial`, on the project's images, which computes nothing of the system (`docs/mlops_v2.md` §17). Each task is a custom job that writes a marker into the trial's state and one JSON line, and does the one thing it tests. The task code is `hmrec.pipeline_trial`; the pipeline definition and its compiler are `orchestration/` (kfp 2.18.3 and google-cloud-pipeline-components 2.23.1, a uv project of its own); runs and schedules go through `infra/operate.sh`, which calls Vertex AI's REST API with the operator's token on curl's standard input.

**Table 1: the trial's runs** (`results/v2_s6_m0/jobs.csv`; the states' records are copied into `results/v2_s6_m0/trial_records/`):

| Run | Started | State | Commit, images | Ended | Tasks | Custom jobs |
|---|---|---|---|---|---|---|
| 1, `fail=true` (`4798305645973471232`) | by hand, 09:26 UTC | `scratch/s6m0-trial-hand` | `4c5bef8`, `image-v2-s6-m0-1` | `FAILED` before any task: Vertex AI's service agent could not create tokens for the pipeline account | none | 0 |
| 1 again (`6957781667297624064`) | by hand, 10:19 | the same | `ac55763`, `-1` | `FAILED`: `c4-highcpu-16` refused the boot disk `pd-ssd`; `gpu` ran | `gpu` | 1 |
| 1, third submission (`3518579664358473728`) | by hand, 12:29:45–12:41:13 | the same | `b63ac32`, `-1` | `FAILED` as designed: `fail` failed on purpose | all; `gpu` skipped by its marker | 11 |
| 2, `fail=false` (`3251178436483350528`) | by hand, 13:57:59–14:14:02 | the same | `fc6eef8`, `-1` | `SUCCEEDED` | every finished task skipped by its marker; `fail` done; the loop empty | 7 |
| 3, `fail=false` (`trial-20261217065500553`) | by a schedule at 14:55:00, ended 15:06:52 | `scratch/s6m0-trial-schedule` | `d376313`, `image-v2-s6-m0-2` | `SUCCEEDED` | all | 11 |

All on 2026-12-17. The first two submissions of run 1 stopped on the project's set-up (a grant the user approved, then the boot disk); every finding is in `docs/decisions.md` (the entries of 2026-12-17).

**Table 2: what the trial had to show** (`docs/mlops_v2.md` §17.3), answered:

| Point | Answer | Evidence |
|---|---|---|
| 1. Every task is a custom job with the named settings | **Yes.** Read back from each custom job's description and compared with a `v2-submit` job of stage 5 on the same machine type: the machine type and accelerator, the image by its digest, the runtime account of v2 jobs, the time limit (the trial's), the labels (ours, the run's `commit`, and Vertex AI's `vertex-ai-pipelines-run-billing-id` and `vertex_pipelines`), the boot disk. `restartJobOnWorkerRestart` is absent from both descriptions, which is its default, false. **`disableRetries` is `true` on every task**, as on `v2-submit`'s jobs, although the custom-job component has no parameter for it. The job key of `hmrec.job_once` comes from the task's id in the arguments, not from `HMREC_V2_JOB_KEY` | `v2-describe <job> json` |
| 2. The GPU is visible to torch | **Yes**, in run 1's second submission and in run 3: one CUDA device, Tesla T4, torch's CUDA 13.2, under `v2-submit`'s driver environment (`LD_LIBRARY_PATH`, `NVIDIA_VISIBLE_DEVICES`, `NVIDIA_DRIVER_CAPABILITIES`). `nvidia-smi` is not on the container's PATH | the GPU task's marker |
| 3. An output reaches the next task and a loop; an empty list works | **Yes**: `items` output four items and the loop ran four; `decide` output `a` and the condition followed it; in run 2 `items` output an empty list and the loop ran no item, and the run succeeded | the tasks' JSON lines (`trial_output`) |
| 4. The loop's limit of 3 | **Held**: in run 1 three items started at 12:34:06 and the fourth at 12:37:23, one second after the first ended; in run 3 at 14:59:12 and 15:02:28, one second after the first ended | the run's task times |
| 5. The condition runs one branch | **Yes**: `branch-a` ran in every run, `branch-b`'s condition was `NOT_TRIGGERED` | the run's tasks |
| 6. A failure | **As designed.** The run: `FAILED`, "The DAG failed because some tasks failed. The failed tasks are: [fail]." The task: `FAILED`, "The replica workerpool0-0 exited with a non-zero status of 1"; its custom job `JOB_STATE_FAILED`. The logs: the task's line with severity ERROR, "the task fail fails on purpose (the run's fail=true)". Our state: the attempt's record with status `failed`, its staging record moved to `.failed/`, and `job_once`'s end record with exit code 1. **The policy "slow"**: `branch-a` finished beside `fail`, and in run 1's second submission `gpu` finished after `cpu` was refused. **`ignore_upstream_failure()`** ran `after-failure` after `fail` failed | run 1's description, logs and records |
| 7. Resuming | **Yes**: run 2, on the same state with caching off, skipped every finished task by its marker (`cpu`, `gpu`, `branch-a`, `after-failure`), ran `fail` once and succeeded. No task was taken from a cache: each ran its own custom job (the run's log computes a cache key and does not use it) | run 2 |
| 8. The schedule | **Yes**: one schedule, at most 1 run and 1 at once, started run 3 at 14:55:00 UTC (the run created at 14:55:00.69), as the pipeline account, with the run's labels; the schedule went to `COMPLETED` with one started run and started no second. It was deleted after the run, and the list of schedules was empty. **Its cron has no time-zone prefix**: Vertex AI refused `TZ=UTC` in two forms ("Invalid cron schedule"), and a cron without a prefix fires in UTC. An hourly cron fires once in the schedule's window of 30 minutes either side, whatever the zone | `v2-schedule-list`, run 3's description |
| 9. Logs | **A task's lines** are entries of resource type `ml_job`, with the labels `job_id`, `project_id` and `task_name`; the JSON line arrives as **`jsonPayload` with every field** (`message`, `trial_status`, `run_id`, `custom_job_id`, …) and its severity. **The run's own lines** are entries of resource type `aiplatform.googleapis.com/PipelineJob`, with the labels `pipeline_job_id`, `location` and `resource_container`; their `jsonPayload` holds the run's and the tasks' states (`state`, `taskName`, `taskId`, …) | `v2-pipeline-entries run\|task` |
| 10. Costs | **Every custom job of a run is ours**: 30 in all, each with the labels `pipeline` and `task`; no launcher machine appeared as a custom job. The computed cost is in Table 3. Every custom job carries the run's billing label `vertex-ai-pipelines-run-billing-id` (for run 3, the number `7330032323997466624`, although its name is `trial-20261217065500553`). The bill of these days was read on 2026-12-25 (§9, Table 7) | `v2-pipeline-jobs <run>` |
| 11. Quotas | **Three C4 tasks at once fit**: the region's quota of custom training CPUs for C4 is 48, three tasks of 16, and the loop ran three at once in runs 1 and 3. The T4 task ran (the quota is 4 T4 GPUs). Read from Service Usage (`v2-pipeline-quotas`, what the console's quota page shows): **300 concurrent pipeline runs and 1,000 concurrent pipeline tasks** per project and region. The documentation's limits on the tasks of a run and a task's longest run time are not quotas there, so they are not cited. **Not tested**: whether a fourth C4 job waits for the quota or fails (the trial never had four at once) | `v2-pipeline-quotas` |
| 12. IAM | **The runs worked with the least-privilege roles of §18**: no permission was added to a custom role (0 of the 3 rounds). The one refusal asked for a grant to a Google-managed service agent: Vertex AI's service agent needs the token-creator role on the pipeline account, proposed in `infra/setup.sh` section 11, approved by the advisor and run by the user | `docs/decisions.md`, 2026-12-17 |

**It did not stop**: none of points 1–8 and 12 failed in a way the design needs, so the fallback (a driver of the project's own in a Cloud Run job) is not needed.

**What the trial found that m1 needs** (each in `docs/decisions.md`, 2026-12-17):
- **The boot disk is named per machine**: the custom-job component always writes a disk spec (`pd-ssd`, 100 GB, by default), and a C4 machine takes only `hyperdisk-balanced`. Read back from stage 5's jobs, where Vertex AI picked the disk, a C4 job gets `hyperdisk-balanced` of 100 GB and a T4 job `pd-ssd` of 100 GB; the trial's tasks get the same (`docs/mlops_v2.md` §17.4), so a task's times and costs compare with stage 5's.
- **A task's id is a signed 64-bit integer**, not a UUID: Vertex AI resolves `{{$.pipeline_task_uuid}}` to it for every task, and about half are negative. The trial's code first took a negative id as unresolved and gave a random key (8 of the 19 attempts of the hand state), so a container started again would not have found its first start; nothing ran twice, because no container was started again. A negative id now gives the key `{unit}-n{digits}`; run 3 checked it: all 11 keys resolved, 6 of them negative. `{{$.pipeline_job_uuid}}` resolves to the run's number.
- **A schedule's cron has no time-zone prefix**, and fires in UTC.
- **Provisioning**: from a custom job's creation to its start took 12–665 s (median 94 s) over the 30 jobs. In run 2, `cpu` and `gpu` waited about 8 minutes before Vertex AI began to prepare them. A plan of m1's wall clock adds this per wave of tasks.
- **A custom job's start comes a few seconds late**: the task's own first line came up to 8 s before Vertex AI's "Job is running" (10 s in run 1's second submission, where the GPU job's start equalled its end), and its machine's teardown ended 1.9–3.9 minutes after its end time.
- **The project's number in an answer**: the operator cannot read it with `gcloud projects describe` (the Resource Manager API is not enabled in the project), so `infra/operate.sh` reads it from an enabled service's name and replaces it wherever it stands as a number of its own.

**Which span a short task's cost is computed from: start to end.** It is the span the bill matched for v2's 381 jobs up to the close of stage 5 (machine hours computed from start to end against the billed core hours: 1.000004 for C4, 0.999975 for N1, `results/v2_s5_m4/billing_hours.csv`), where provisioning and teardown were not billed as machine hours. A pipeline task's start comes a few seconds after its container's first line, so start to end may undercount it by those seconds. `jobs.csv` keeps start to end, as for every v2 job, and m0's cap was checked on creation to end, an upper bound. **The bill of stage 6's days settled it on 2026-12-25** (§9, Table 7): the billed hours are those from start to end. That export is grouped by SKU, so all jobs were compared together, not run by run with the runs' billing label.

**Table 3: the trial, plan against actual** (the plan: `results/v2_s6_m0/job_plan.csv`, written before the first run; the actual: `results/v2_s6_m0/jobs.csv`. The computed cost is each job's run time, start to end, times its machine type's price, plus 0.03 USD a run; the conservative cost counts every job from creation to end):

| Run | Planned jobs | Planned, USD (realistic / worst) | Actual jobs | Actual run time, s (CPU / GPU) | Computed, USD | Conservative, USD |
|---|---|---|---|---|---|---|
| 1 (three submissions) | 11 | 0.2415 / 0.4530 | 0 + 1 + 11 | 419 / 6 | 0.1825 | 0.4266 |
| 2 | 7 | 0.1222 / 0.2145 | 7 | 16 / 4 | 0.0344 | 0.4029 |
| 3 | 11 | 0.2415 / 0.4530 | 11 | 399 / 0 | 0.1167 | 0.3201 |
| **all** | **29** | **0.6052 / 1.1205** | **30** (5 runs) | **834 / 10** | **0.3336** | **1.1496** |

- The computed cost is 0.55 of the realistic plan (derived: 0.3336 / 0.6052), although the two refused submissions of run 1 added two fees. The plan took a small task as about 1 minute of a running machine; a task that only reads or writes a record ran 0–10 s from start to end, and a loop item 85–115 s (90 s of hold).
- The conservative count is above the plan's worst case (1.1496 against 1.1205 for three runs): it counts every job from its creation, provisioning included, and it holds two more submissions. It is within m0's cap of 1.5 USD.
- The wall clock of the three runs: 11.5, 16.1 and 11.9 minutes.

**The fixes made during phase 2** (each committed on the branch; the trial's code, config, tests, records or documents, the user's word of 2026-12-17 for the rest of m0):
- the boot disk's type and then its size named per machine (`b63ac32`, `fc6eef8`);
- every task's component named after its task, so the run lists `cpu`, `gpu`, … (`b63ac32`);
- the mask of `infra/operate.sh`: first the project number's forms, then the number itself, read from an enabled service (`ac55763`, `9e115cd`, `fc6eef8`);
- every unconditional bucket binding of `infra/setup.sh` and `infra/teardown.sh` names its condition, so gcloud never asks (`9e115cd`; asked for by the user);
- a read of the REST API tried again after an error, a write never (`fc6eef8`);
- two read-only commands for this report, `v2-pipeline-entries` and `v2-pipeline-quotas` (`68e743f`);
- a schedule's cron at the minute of every hour, then without a time-zone prefix (`82c35c1`, `c131eec`);
- a negative task id gives a key of its own (`f2d177e`), with a new image, `image-v2-s6-m0-2`; the first schedule of run 3 was deleted before it fired, so that run 3 checks it.

**Not done in m0**: the trial's states (`scratch/s6m0-trial-hand`, `scratch/s6m0-trial-schedule`) are kept until the user's word; their records are in `results/v2_s6_m0/trial_records/`. The bill of the trial's days was read on 2026-12-25, with the rest of stage 6 (§9, Table 7). Whether a fourth C4 job waits for the quota is not known.

### 10.2 v2-s6-m1: the tick as a pipeline, rehearsed in buyers mode on T4

The tick of `docs/mlops_v2.md` §4 runs as a Vertex AI pipeline on its own state, `states/s6m1-rehearsal`, from a bootstrap copied once from frozen states (`states/s6m1-rehearsal-boot`, 247 objects, 7,985,535,489 bytes, each file checked by sha256 before and after its copy). Every task calls the functions of stages 2–5; the new code (`hmrec.tick_v2`) places, checks, records and publishes. The rehearsal is the T4 tick in buyers mode (anchor 2020-09-16, m0's frozen T4 query list and R5 fit), then a close-only tick at K's anchor (2020-09-23) that closes T4. Phase 1 (the code, the tests, the final configs and the job plan) was approved on 2026-12-18, with the five points where the build differs from the design agreed as built (`docs/mlops_v2.md` §4.2, §6.1, §6.2, §10).

**What ran** (2026-12-18 UTC; `results/v2_s6_m1/jobs.csv`; the state's small records are copied into `results/v2_s6_m1/state_records/`):

| Step | Run or job | Images | Outcome |
|---|---|---|---|
| The probe for m2's loop | run `2539117114149568512` | `image-v2-s6-m1-1` (`2d56b62`) | four C4 tasks at parallelism 4: **the fourth waits** (below) |
| The bootstrap | job `7831411421559652352` | `-1` | 247 objects copied and checked |
| T4 tick, attempt 1 | run `4387281811231735808` | `-2` (`5acb0e3`) | failed before any work: the plan, a JSON string, broke the next task's job request; **superseded** (the user's word) |
| T4 tick, attempt 2 | run `5315023334470057984` | `-3` (`0815042`) | failed in the close half: two tasks appended to one table through the bucket's mount ("Stale file handle"); **superseded** (the user's word) |
| T4 tick, attempt 3, run 1 | run `9132668443596685312` | `-4` (`c68bf58`) | **failed where injected**, inside o5-shard; o7-decide answered "stop", nothing published |
| T4 tick, attempt 3, run 2 | run `6679895496540028928` | `-4` | **SUCCEEDED**: the resume; the rehearsal release `2020-09-16-a3` published |
| T4 comparison, first job | job `5547329946482900992` | `-4` | stopped on a reading bug of the comparison, before any row |
| K tick, attempt 1 | run `1468104827765522432` | `-4` | failed in the close half's setup, before any label was read; **superseded** (the user's standing word) |
| T4 comparison | job `172002316239503360` | `-6` (`34aca11`) | **every row passed** (rows 1 and 6) |
| K tick, attempt 2 | run `7525446326578839552` | `-6` | **SUCCEEDED**: T4 closed |
| Close and chains comparisons | jobs `3458504144313122816`, `1267925138062442496` | `-6` | **every row passed** (rows 2–5) |

**Table 4: the acceptance of `docs/mlops_v2.md` §14.1** (the rules of `configs/v2/tick.yaml`, `acceptance`, committed at `2d56b62` before the T4 tick was submitted; the tables `acceptance_t4.csv`, `acceptance_close.csv` and `acceptance_chains.csv` of the pipeline state, one row per compared item):

| Row | Compared | Against | Rule | Measured | Passed |
|---|---|---|---|---|---|
| 1 | The T4 week: the query list, R6's and R12's vectors, the six channels, the table at depth 800, the pre-ranker, the panel, the wide table, S2-f1's model and scores at 600 trees, the LightGBM Top-12 (17 items) | `states/s5m0-test`, T4 | exact | every file's sha256 equal; the LightGBM-alone order equals the LightGBM order | **yes**, 17 of 17 |
| 2 | The AP@12 sums of the DCNv2 order and the blend (C retrained in the tick), three slices | `final_eval_t.csv` of `states/s5m1-eval`, T4 | within 1.0e-5 relative | relative difference 0.0 on all six, the same counts (blend 3063.518943589679 on 68,984 queries) | **yes**, 6 of 6 |
| 2, reported | C's scores; the blend's Top-12 | `states/s5m0-test` | reported | largest score difference 5.245208740234375e-06; the blend's ordered Top-12 identical for all 68,984 queries | – |
| 3 | The AP@12 sums of LightGBM, the pre-ranker and RRF (three slices), and the union's and the panel's stage sums | the same table | within 1.0e-9 relative | relative difference 0.0 on all 21 (LightGBM 3032.232650172098) | **yes**, 21 of 21 |
| 4 | T4's samples built by the close (the pre-ranker's and the ranker's) | `states/s5m2-kaggle` | exact | 14 files each, every sha256 equal | **yes**, 2 of 2 |
| 5 | The chains' updates on T4 | K's models of `states/s5m2-kaggle` | the label-free chain rule of §9.4: the same parent and rows; on K01's panel, correlation ≥ 0.999 and mean absolute difference ≤ 0.001 of the mean | parents equal; rows R6 215,083 new and 215,083 replayed, R12 201,022 and 201,022, as the records; R6's dot products: correlation 0.9999999999999998, mean absolute difference 0.0; R12's: 0.9999996476724395 and 0.0001152 (22,866,600 pairs each) | **yes**, 4 of 4 |
| 5, reported | The checkpoints' files; R6's lists of K01 | the same | reported | the checkpoints are not bit-equal (a training); R6's ordered lists identical for all 76,222 queries | – |
| 6 | The tick's structure | the design | every task ran once; a rerun after an injected failure resumed without computing a finished task again | 12 units as the rule says; o5-shard failed only where injected and was then done; 9 units skipped by their records; o5-shard's 11 recorded steps each recorded once, all by run 1 | **yes**, 2 of 2 |

**The injected failure and the resume** (the user's rule 2 of phase 2). The failure was put **inside o5-shard, after its steps of the kinds `candidates` and `week`** (the channels and the pre-ranking week: R12's vectors, R4's source, the lookups and the table) and before `panel`, `wide`, `lgb` and `lgb_order` (`fail_task=o5-shard:week`; `hmrec.tick_v2.job_tasks.shard`). Run 1 committed those 13 steps (2 of them, the query list and R5's factors, placed by o1-base from the bootstrap and found recorded), then raised `InjectedFailure: o5-shard fails on purpose after week (the run's fail_task)`; the failed try is recorded in `weeks/2020-09-16/a3/.failed/` and in its own row file, the run ended `FAILED`, o7-decide ran after the failure (`ignore_upstream_failure`) and answered "stop", and o8-publish was not triggered. Run 2, on the same state with the same images (its compiled spec has the same sha256 as run 1's), **resumed both ways at once**: the 9 finished tasks each found their record and wrote a row with the status `skipped` (1–19 s from start to end, against 0–526 s in run 1), and o5-shard's step processes found the 13 finished steps' records ("recorded by an earlier run; skipped", "done before, skipped") and computed only the panel, the wide table and the LightGBM scores and order; o6-dcn, o7-decide (the blend) and o8-publish ran.

**The probe's answer, and m2's parallelism** (the user's rule 3): four C4 tasks of one loop at parallelism 4, each holding its machine 90 s (`configs/v2/quota_probe.yaml`). **The fourth job waits; it does not fail**: it showed `JOB_STATE_PENDING`, then `JOB_STATE_QUEUED` while the three ran, then started after they had ended and succeeded (`results/v2_s6_m1/probe_states.csv`). No error and no log line names the quota. So `loop.parallelism` is 4, set before the T4 tick and not changed: in m2 four `o5-shard` jobs are created at once, three run, and the fourth waits for one to end while the GPU tasks of finished shards overlap them (`docs/mlops_v2.md` §4.4: about 1 h 50 min for a full-customer tick, against about 2 h 20 min at 3).

**The release of the rehearsal** (`releases/2020-09-16-a3/manifest.json`, state `rehearsal`, the blend served; not published to a service): the release, its code (commit `c68bf58`, both images' digests, run `6679895496540028928`), the 14 locks and frozen configs by sha256, the training window V4–T3, R5's fit, the two chains' checkpoints with their parents, the three models' files, the one shard and 36 files by sha256. **Its ten checks passed** (`release_checks.csv`): one tick (11 task records of one attempt), one configuration, the chains, R5 (the bootstrap's frozen fit), the models' window, the shards (68,984 queries of 68,984), the rows (12 distinct articles a row, all valid), the ranker (the lock's blend), the files (36, none differing) and no later release. The pointer moved once (`pointer_moves.csv`), and o8-publish wrote six same-week monitoring rows, none raised.

**The label reads, each recorded first.** T4's labels were read only by the K tick's attempt 2, in its work state `states/s6m1-rehearsal-20200923-a2`: c2-evaluate and c3-samples read T4's label sets once each, through stage 6's door `hmrec.eval.s6_close_labels` with the purpose `S6_CLOSE_LABELS_PURPOSE` (`label_access_c2-evaluate.csv`, `label_access_c3-samples.csv`), and each chain read T4's purchases once for its update (`label_access_chain_r6.csv`, `label_access_chain_r12.csv`). The K tick's attempt 1 and the T4 tick read no label.

**Table 5: the tick as it ran** (`jobs.csv`; a task's wait is its custom job's creation to its start; its run time is start to end):

| Task | Machine | Attempt 3, run 1: wait / run, s | Attempt 3, run 2: wait / run, s | K, attempt 2: wait / run, s |
|---|---|---|---|---|
| guard | C4 | 104 / 8 | 123 / 0 | 95 / 7 |
| c1-ingest | C4 | 12 / 70 | 87 / 10 (skipped) | 12 / 49 |
| c2-evaluate | C4 | 99 / 14 (nothing to close) | 80 / 7 (skipped) | 101 / 56 |
| c3-samples | C4 | 92 / 0 (nothing to close) | 85 / 7 (skipped) | 82 / 108 |
| c4-chain-r6 | T4 | 243 / 62 | 166 / 19 (skipped) | 262 / 69 |
| c4-chain-r12 | T4 | 269 / 33 | 175 / 8 (skipped) | 239 / 66 |
| o1-base | C4 | 13 / 9 | 11 / 3 (skipped) | – |
| o2-prerank | C4 | 94 / 84 | 98 / 8 (skipped) | – |
| o3-lgb | C4 | 11 / 526 | 102 / 1 (skipped) | – |
| o4-dcn | T4 | 18 / 314 | 21 / 2 (skipped) | – |
| o5-shard | C4 | 12 / 393 (failed as injected) | 12 / 403 | – |
| o6-dcn | T4 | – | 172 / 187 | – |
| o7-decide | C4 | 12 / 41 (stop) | 112 / 38 (blend) | – |
| o8-publish | C4 | – | 99 / 66 | – |
| **the run** | | **26.3 min** | **27.9 min** | **8.8 min** |

- **Waits for a machine**, over the 45 tasks of the ticks: a C4 task waited 11–123 s (median 83.5), a task on the T4 machine 18–269 s (median 239). The trial had measured 12–665 s (median 94).
- **The open half starts after the whole close half**: kfp starts the open half's condition group only when every close task that a task inside it depends on has ended, so o1-base started when the chains ended (09:12:34), not after c1-ingest (09:07:25), although it depends on c1-ingest alone.
- **Against the design's plan** for a buyers-mode tick (`docs/mlops_v2.md` §4.4: about 14 tasks, 45 minutes, 0.7 USD): the T4 tick took two runs because of the injected failure, 54.2 minutes in all, and 0.5126 USD for its 26 tasks plus two fees of 0.03.
- **Vertex AI reported a start equal to the end** for six short jobs (attempt 2's guard, c2-evaluate and c3-samples; the supersede of attempt 2; c3-samples of attempt 3's run 1; guard of its run 2): their computed cost is 0, and the conservative count below covers them.

**Table 6: m1, plan against actual** (the plan: `results/v2_s6_m1/job_plan.csv`, written before the first job; the actual: `jobs.csv`; computed from start to end, plus 0.03 USD a run; the conservative cost counts each job from its creation):

| Part | Planned jobs | Planned, USD (realistic / worst) | Actual jobs | Actual run time, s (CPU / GPU) | Computed, USD | Conservative, USD |
|---|---|---|---|---|---|---|
| The probe | 4 | 0.1082 / 0.1474 | 4 | 366 / 0 | 0.1096 | 0.2554 |
| The bootstrap | 1 | 0.1043 / 0.1565 | 1 | 241 / 0 | 0.0524 | 0.0750 |
| T4 tick, run 1 (attempt 3) | 12 | 0.4810 / 0.7065 | 12 | 1,145 / 409 | 0.3742 | 0.5954 |
| T4 tick, run 2 (attempt 3, the resume) | 13 | 0.2485 / 0.3578 | 14 | 543 / 216 | 0.1984 | 0.4988 |
| T4 attempts 1 and 2, and their supersedes (not planned) | 0 | – | 9 | 128 / 82 | 0.1069 | 0.3618 |
| The close-only K tick (attempt 2) | 6 | 0.2174 / 0.3110 | 6 | 220 / 135 | 0.1093 | 0.2892 |
| K's attempt 1 and its supersede (not planned) | 0 | – | 7 | 145 / 85 | 0.0813 | 0.2696 |
| The comparisons | 2 | 0.1695 / 0.2543 | 4 (one stopped) | 393 / 0 | 0.0854 | 0.1732 |
| **m1** | **38** | **1.3290 / 1.9334** | **57** (7 runs) | **3,181 / 927** | **1.1176** | **2.5183** |

- The computed cost is 0.84 of the realistic plan (derived: 1.1176 / 1.3290), with 0.1882 USD of it in the three failed attempts and their supersedes, which the plan did not hold. The conservative count, 2.5183 USD, is within m1's cap of 3.
- **Stage 6 so far**: 87 custom jobs, 1.4512 USD computed of its cap of 20 (derived: m0's 0.3336 and m1's 1.1176). **v2 so far**: 468 jobs, 22.394 GPU hours, 60.628 CPU hours, 66.5984 USD of the budget of 100 (§9).
- m1's states hold 13,989,176,637 bytes (`v2-state-size`, 2026-12-18 11:30 UTC), about 0.26 USD a month: the bootstrap 7,985,535,489, attempt 3's work state 5,153,627,289, K's attempt 2 438,447,920, the superseded attempts 411,437,576, the pipeline's state 126,207, and the probe's 2,156.

**The fixes made during phase 2** (each committed on the branch; stage 6's code, tests, records or documents, under the user's standing word unless said):
- the comparisons of §14.1 (`2d56b62`; the user's rule 1: committed before the T4 tick was submitted);
- the probe's answer and `loop.parallelism: 4` (`5acb0e3`; the user's rule 3);
- **the plan travels as base64url** (`1733cff`): a task's arguments go unescaped into the custom job's JSON request, so guard's plan, a JSON string, broke c1-ingest's request;
- **the supersede command** (`0815042`; the user's decision of 2026-12-18, an addition to `docs/mlops_v2.md` §6.3);
- **each try of a unit writes its row to a file of its own** (`c68bf58`): four close tasks appended to one `tasks.csv` through the bucket's mount, and one failed with "Stale file handle". The rule behind it, **no two tasks that can run at the same time ever write the same object**, is `docs/mlops_v2.md` rule 8 and §6.6 (the user's), and the tick was checked against it on paper for both modes (`6252923`);
- `v2-logs` passes both its streams through the mask (`6252923`; the user's word);
- **the comparisons read stage 2–5's step tables by the two columns they need** (`9a93913`): the first T4 comparison stopped because those tables have 28 and 29 columns; no rule, tolerance or compared object changed;
- **the previous release's work state is read from its attempt's record** (`34aca11`): the K tick's close tasks stopped reading it from the release's manifest, which names none.
- **The supersedes**: attempt 1 and attempt 2 of the T4 tick (the user's word each time), and attempt 1 of the K tick (the user's standing word, the first of the three it allowed; the other two were not used).

**What m2 needs, shown by m1:**
- **The supersede command, priced for a full-customer attempt.** A superseded attempt's outputs are never reused, so the next attempt computes again whatever had finished. From the means of `docs/mlops_v2.md` §4.4 (derived): the three trainings about 0.20 USD (S2-f1 8.6 and the pre-ranker 1.5 CPU minutes, C 5.0 GPU minutes), and each finished shard about 0.20 USD (11.5 CPU minutes and its DCNv2's 3.4 GPU minutes); superseding a whole tick that failed in its publish costs about 4.15 USD and about 1 h 50 min again. The job itself is one C4 job of about 30 s (0.0065 USD). On m2's pipeline state every supersede is the user's decision.
- **"One run per state" by construction**: `v2-submit` refuses a job on a state while a pipeline run of that state has not ended (today it sees a task's custom job, not a run between two tasks), and nothing is run by hand on a state while a schedule of it can fire (`docs/mlops_v2.md` §6.6).
- **Tests against the writers' real records**: both bugs that stopped a job in phase 2 came from test fixtures that held what the real writer does not write (a manifest with a work state; step tables with two columns). m2's full-customer code (o1-base, the shards' query lists, R5's fit for every customer) is tested with records built by their writers.
- **The time plan**: a C4 task waits up to about 2 minutes for its machine and a T4 task up to about 4.5; the open half starts only after the whole close half (c4's chains, about 5 minutes with the wait); a task's start can be reported equal to its end.
- **guard's decision column** reads the tick's kind and the attempt (`open attempt 3`) also for a run that continues an attempt; a wording that tells opening from continuing would read better.

**Not done in m1**: the bill of m1's days (it was read on 2026-12-25, with the rest of stage 6: §9, Table 7). The rehearsal's states are kept (above); the probe's state `scratch/s6m1-probe` too, until the user's word. The rehearsal release is not served: v2's service is m2's.

### 10.3 v2-s6-m2: the two full-customer ticks started by the scheduler, the releases, the service

m2 ran the tick for all 1,371,980 customers in 18 shards, twice, on its own state `states/s6m2-pipeline`: the T4 tick (anchor 2020-09-16) and the K tick (2020-09-23), each started by its own schedule. Before them, the same code ran on a state with only T4's 68,984 buyers, `states/s6m2-smoke` ("the smoke"). Phase 1 was approved on 2026-12-19 with its twelve points agreed as built (`docs/decisions.md`, "v2-s6-m2: phase 1 built").

**The K tick as it ran**: started by its schedule, cancelled at `c3-samples`' limit of 60 minutes, finished by one resumed hand run.

**What ran** (2026-12-18 to 2026-12-22 UTC; `results/v2_s6_m2/jobs.csv`; the states' small records are in `results/v2_s6_m2/state_records/`). The ticks, the rollbacks and the listings ran from `image-v2-s6-m2-1` (`3420be3`), the comparisons from `-2` (`363b04f`) or, where said, `-3` (`4907738`), and the last listing from `-4` (`dbd7093`):

| Step | Run or job | Outcome |
|---|---|---|
| The smoke's T4 tick, run 1 | `tick-20261218082300484`, by schedule | **failed where injected**: inside the middle shard's `o5-shard-s03`, after its candidates and week steps; the other four shards finished |
| The smoke's T4 tick, run 2 | `6450035993683689472`, by hand | **SUCCEEDED**: the resume; rehearsal release `2020-09-16-a1` |
| The smoke's K tick | `tick-20261218094400547`, by schedule | **SUCCEEDED**: the sharded T4 week closed, K opened; rehearsal release `2020-09-23-a1` |
| The smoke's comparisons | 8 jobs | full-t4, full-close, full-chains and releases passed. **full-k failed its first rule**, and the check of §7 stopped on a bug of its own; the replaced rule (full-k2) and the fixed check passed |
| The smoke's rollback and back; its retention listing | 3 jobs | the pointer moved to `2020-09-16-a1` and back; 355 files, 5,562,911,177 bytes listed, none deleted |
| **T4 tick** | `tick-20261218192600520`, by schedule | **SUCCEEDED** in 2 h 9 min; release `2020-09-16-a1` published |
| full-t4 | `2563791950373191680` | **every row passed** |
| **K tick, run 1** | `tick-20261218215100613`, by schedule | **FAILED**: `c3-samples` cancelled at its time limit; nothing published |
| **K tick, run 2** | `4308504002124840960`, by hand, the same images | **SUCCEEDED** in 2 h 21 min: the resume of attempt 1; release `2020-09-23-a1` published |
| full-k2 | `9097758545687871488` | **every judged row passed** |
| The check of §7 | `6131293766134267904` | **failed its first rule** on `seq_dot` (3 of 12 rows, 2 buyers, one float32 step) |
| full-check7, the check by its corrected rule | `777045972818591744` (`-3`) | **every row passed**, on the check's committed outputs, without a label read |
| full-close, full-chains, releases | `2845887051641913344`, `2684601889986707456`, `9121371657405988864` (`-3`) | **every judged row passed** |
| The service of v2, first deployment | 2026-12-21 15:20 UTC, `-1` | **refused at its mount** for one missing permission (below) |
| The service of v2, after the grant | 2026-12-22 02:08 UTC, the same digest | **serving**: release `2020-09-23-a1`, the blend, for 1,371,980 customers; 105 of 105 answers as expected (below) |
| The retention listing of the closed T4 week | `3338186785908850688` (`-1`), `2640376783538487296` (`-4`) | the first **stopped by the agent** after 280 s: it could not end within its hour (below); the second **SUCCEEDED** in 31 s: 3,852 files listed, none deleted |

**Three acceptance rules were corrected in m2, each recorded when it was made** (`docs/decisions.md`): MAP@12 of T4, before any run (2026-12-19); full-k, after the smoke's result and before any real tick (2026-12-19); and the check of §7 for `seq_dot`, after its result on the pipeline (2026-12-22). A row that failed under a first rule stays recorded as failed.

**Table 7: the acceptance of `docs/mlops_v2.md` §14.2 on `states/s6m2-pipeline`** (`acceptance_*.csv` of the state):

| Tick | Compared | Rule | Measured | Passed |
|---|---|---|---|---|
| T4 | R5's fit: stage 5 m0's T4 pairs kept, for T4's buyers | at least 0.9999 | 5,693,200 of 5,693,200 | **yes** |
| T4 | The pre-ranker's and S2-f1's files against m0's | exact | both sha256-equal | **yes**, 2 of 2 |
| T4 | T4's buyers' Top-12 against m0's frozen ones | at least 99% identical | LightGBM 68,984 of 68,984; the blend 68,983 | **yes**, 2 of 2 |
| T4, closed by K | MAP@12 of T4's orders against the one evaluation | sum within 1.0e-5 relative where every buyer's Top-12 is identical, else the 99% rule | the sums of all five orders equal (relative difference 0.0); the blend's Top-12 differs for 1 buyer of 68,984, DCNv2's for 2 | **yes**, 5 of 5 |
| T4, closed by K | T4's samples against v2-s5-m2's | reported | the pre-ranker's 2,916,249 of 2,916,257 rows equal (the 8 rows of `seq_dot` below); the ranker's 20,695,200 of 20,695,200 | – |
| K | K's pre-ranker and S2-f1 against v2-s5-m2's | exact if T4's samples are exact, else reported | reported, because 8 rows differ: **both files are sha256-equal all the same** | – |
| K | T4's samples and every folder they come from, against a buyers-mode rebuild (the check of §7) | first rule: exact, the float sums within 1.0e-6 | 9 of 12 rows exact; `seq_dot` differs in the table (775 of 53,070,198 rows), the wide table (262 of 20,695,200) and the pre-ranker's samples (8 of 2,916,257) | **no**: 3 rows failed |
| K | the same, on the same committed outputs (full-check7) | corrected: `seq_dot` within 1.0e-6 × max(1, \|the value\|), all else as before | `seq_dot` differs in the same rows, by at most 1.19e-7, no value missing on one path only; every other column, the lists, the panel and the ranker's samples exact | **yes**, 17 of 17 |
| K | Every customer's lists and features against v2-s5-m2's K week (full-k2, S01 against K01, 76,222 customers) | point 1: the lists of R1, R2, R3, R6, R7 and every column not derived from R12 or R5 exact | 0 lists and 0 columns differ | **yes**, 7 of 7 |
| K | R5's fit at K (point 2) | at least 0.9999 of the pairs | 4,133,900 of 4,133,900 | **yes** |
| K | The derived columns (point 3) | correlation ≥ 0.999, mean absolute difference ≤ 0.001 of the mean | R5's: 1.0 and 0.0. `seq_dot` 0.99999980 and 0.000114; `prerank_score` 0.99998357 and 0.000454; `prerank_rank` 0.99993789 and 0.000867 | **yes**, all 16 |
| K | The chains' updates on T4 against v2-s5-m2's (full-chains, on K01's panel) | the same parent and rows; correlation ≥ 0.999, mean absolute difference ≤ 0.001 of the mean | parents equal; rows R6 215,083 new and 215,083 replayed, R12 201,022 and 201,022; R6's dot products: 1.0 and 0.0; R12's: 0.99999973 and 0.000105 (22,866,600 pairs each) | **yes**, 4 of 4 |
| K, reported | The checkpoints' tensors; R6's lists of K01 | reported | R6: 19 of 19 tensors equal; R12: 0 of 18, largest difference 0.0036; R6's ordered lists identical for all 76,222 customers | – |
| Both | The releases (releases) | every check passed, each loads with the service's loader, the pointer names the latest | 13 of 13 checks each; both load, 1,371,980 customers; the pointer names `2020-09-23-a1` | **yes**, 5 of 5 |
| Both | The service's answers | the release's 12 articles for known customers, the fallback for unknown ids | 100 known customers: the 12 articles in order; 5 unknown ids: the fallback list (`service_check.csv`). The form the answers were compared with equals the tick's Top-12 files for every customer | **yes**, 105 of 105 |

**Why R6's checkpoint file differed in m1 while its dot products were equal**: the file holds the update's metadata next to the model, and all 19 of the model's tensors are equal.

**A finding of its own: what a second training of the same week changes.** v2-s5-m2 trained and served the Kaggle week once; m2's K tick did it again, from the same rows and the same parents. For all 1,371,980 customers (full-k2, point 4, reported and not judged):

| | LightGBM alone | The blend (served) |
|---|---|---|
| The same 12 articles in the same order | 1,312,391 (95.66%) | 1,312,847 (95.69%) |
| The same 12 articles, any order | 1,360,210 (99.14%) | 1,361,854 (99.26%) |
| Shared articles of 12, mean | 11.991 | 11.993 |

- So a second training of the same week changes 4.3% of the lists. For most of them only the order moves; 0.7–0.9% get another article, almost always one (derived).
- **Every difference that was traced comes from R12's update.** On the 76,222 compared customers, 3,351 LightGBM lists and 3,245 blends differ, and for every one the first step that differs is a column derived from R12 (`seq_dot`): R5's columns, R6's lists and every other input are equal. R12's update is a training on the T4 that is not reproducible; R6's is (19 of 19 tensors equal), because its fine-tune runs under torch's deterministic algorithms.
- What this does to MAP@12 is not known: K has no labels. m3 measures it on V4 (the user's decision of 2026-12-22). *Measured on 2026-12-22 (§10.4)*: on V4, three updates made as in m2 spread the served order's MAP@12 by 0.012%.

**What failed in the check of §7, and its cause.** The check builds T4 in buyers mode from the T4 tick's own R5 factors and models and compares it with the rows `c3-samples` moved from the shards. **The cause is R12's user vectors** (full-check7): both paths loaded the same checkpoint, and all 105,542 item vectors are equal. Of T4's 63,412 warm buyers, the vectors of 2 differ, in 140 of 8,116,736 elements, by at most 5.96e-8. Those 2 buyers are exactly the 2 whose `seq_dot` differs in the table and in the wide table; the samples hold differing rows of one of them. R12 encodes customers in batches, and a full-customer shard encodes a buyer among other customers than the rebuild does, so the last float32 step can move. Nothing after it moved: the pre-ranker's top 300, the ranker's samples and both of K's trained models are equal. The smoke could not show this, because its shards held only T4's buyers. The first rule, "exact", did not reuse the tolerance v2-s5-m2's rehearsal had held for the same two paths.

**The ticks, task by task** (Table 8; `jobs.csv`; a wait is the job's creation to its start, a run its start to its end, in seconds; for a group of 18: the smallest / the median / the largest):

| Task | Machine | T4: wait / run | K, run 1: wait / run | K, run 2 (the resume): wait / run |
|---|---|---|---|---|
| guard | C4 | 97 / 7 | 123 / 0 | 97 / 13 (continues attempt 1) |
| c1-ingest | C4 | 117 / 68 | 93 / 50 | 92 / 8 (skipped) |
| c4-chain-r6 | T4 | 165 / 86 | 174 / 133 | 204 / 0 (skipped) |
| c4-chain-r12 | T4 | 178 / 67 | 191 / 83 | 176 / 17 (skipped) |
| c3-samples | C4 | 13 / 2 (nothing to close) | 50 / 3,631 (cancelled) | 96 / 165 |
| c2-evaluate | C4 | 79 / 13 (nothing to close) | – | 59 / 137 |
| o1-base | C4 | 90 / 160 | – | 51 / 190 |
| o2-prerank | C4 | 47 / 73 | – | 97 / 71 |
| o3-lgb | C4 | 93 / 590 | – | 97 / 491 |
| o4-dcn | T4 | 21 / 334 | – | 169 / 311 |
| o5-shard, 18 | C4 | 12 / 101.5 / 761; 648 / 739.5 / 772 | – | 12 / 106 / 1,332; 627 / 708 / 800 |
| o6-dcn, 18 | T4 | 18 / 156 / 254; 189 / 208 / 235 | – | 21 / 159.5 / 194; 189 / 211.5 / 232 |
| o7-decide | C4 | 131 / 16 | – | 115 / 15 |
| o8-publish | C4 | 75 / 353 | – | 84 / 355 |
| **the run** | | **2 h 9.1 min, 4.1443 USD** | **1 h 6.6 min, 0.8805 USD** | **2 h 20.8 min, 4.0762 USD** |

- **A full-customer tick costs 4.14 USD and takes 2 h 9 min**, against 4.12 USD and about 1 h 50 min planned at parallelism 4 (`docs/mlops_v2.md` §4.4). The cost was right; the time was not: with the C4 quota at three jobs the 18 shards run in six waves, and a machine can take 10 minutes to come (the first wave of K's shards waited about 10 minutes, its fourth job 22).
- The largest waits are the fourth job of a wave queued behind the quota (761 s and 1,332 s).
- **`o8-publish` spends about half its time on its monitoring rows**: it appends 207 rows one by one, after it moves the pointer. From the move to the job's end were 181 s of 353 s in the T4 tick and 188 s of 355 s in the K tick (derived). It is the retention listing's pattern; m3 changes it with `c3-samples`.

**The kill at the time limit** (the first task the platform stopped instead of the code):
- *Why*: `c3-samples` moves T4's buyers' rows out of the 18 shards. The folders it reads hold 79.96 GB, each read twice through the bucket's mount (its checksum, then its rows). The plan gave the task 20 minutes. The smoke, whose shards hold 5.56 GB, ran it in 6.4 and did not show the problem. It had committed all 15 folders of the buyers' view and was writing the samples when it was cancelled.
- *What it left in the state*: the 15 folders with their records, and a staging folder with 8 part files (84,077,303 bytes). A start record without an end record (`jobs/c3-samples-n1263752225147060224.started.json`) is the one trace of the try itself. No `task.json`, no row in `results/tasks/`, no monitoring row, **no alert line**: the code writes those only when it ends or raises.
- *What the logs show*: the job's own log holds only Vertex AI's lines ("Job is running.", "Job cancelled."). The run's log holds an ERROR entry for `c3-samples` ("Custom job in JOB_STATE_CANCELLED state is unexpected").
- *The resume* found the 15 folders by their records, moved nothing again and built the samples in 147 s.

**The releases.** Both are published, serve the blend, and passed their 13 checks (`release_checks.csv`): 45 task records of one attempt, 18 shards holding 1,371,980 customers, 618 files with none differing, and a serving form of 1,371,980 customers that loads with the service's own loader before the manifest is written. The pointer moved twice, both times by `o8-publish`.

**The service of v2 answers from the published release** (`docs/mlops_v2.md` §11; the numbers below are in `docs/decisions.md`, 2026-12-22):
- *Its first start was refused.* Cloud Run could not mount the pipeline's state, because the service's account could not list the folder `states/s6m2-pipeline/`. Its grant covered the bucket and the objects below `states/s6`, but the mount of one folder also asks for the folder itself. Phase 1 said that `infra/setup.sh` needs no change; that was wrong. The missing grant (`docs/mlops_v2.md` §18, item 11) was read by the advisor and run by the user, and the same digest then started.
- *What it serves*: `2020-09-23-a1`, the blend, for 1,371,980 customers. An instance is ready about 7 s after its start, 2.6 s of it loading the release.
- *Its answers*: 100 customers drawn with a seed got the release's 12 articles in order, and 5 unknown ids the fallback list, 105 of 105 as expected (`results/v2_s6_m2/service_check.csv`, which holds no customer id). The expected answers came from the release's serving form, whose files equal the published manifest by sha256.
- *The form is the tick's own predictions.* Two fingerprints over every customer, article and rank are equal between the form and the 288 Top-12 files of the K tick (16,463,760 rows). The fallback list is R1's first 12 articles for a customer without an age (63 such customers of S01, 756 of 756 rows).
- *It is private*: a call without a token is refused. Its log lines hold no customer id. By them, an answer took 0.6 ms (median), 1.2 ms (95th percentile) and at most 3.2 ms inside the service.

**The label reads of T4, each recorded first** (`label_access_*.csv` of the work and check states). No other T label was read, and nothing was selected from them:

| Where | Reader | Reads | By |
|---|---|---|---|
| the smoke's K tick | `c3-samples`; `c2-evaluate` (label sets, purchase values); the two chains (T4's purchases) | 1; 2; 1 each | decision A |
| the smoke's check state | `c3-check` | 2 (the first returned no label) | decisions C, F |
| the K tick, run 1 | the two chains; `c3-samples` (killed later) | 1 each; 1 | the task |
| the K tick, run 2 | `c3-samples`; `c2-evaluate` | 1; 2 | decision G; the task |
| the pipeline's check state | `c3-check` | 1 | decision C |

`full-check7` and every other comparison read no label.

**Monitoring: 430 rows on the pipeline, none raised** (`monitoring.csv`; the rules record without judging until a signal has four weeks of history, `docs/mlops_v2.md` §12.3):

| Signals | Rows a tick | History in the K tick | T4 / K |
|---|---|---|---|
| Same week: queries, candidates per query at 800, the served lists' distinct articles | 3 | 0 weeks | 1,371,980 / 1,371,980; 740.9 / 743.6; 21,952 / 20,644 |
| The share of the popularity list, of new articles, of customers without history | 3 | 0 | 0.549 / 0.559; 0.340 / 0.304; 0.0111 / 0.0071 |
| The two arms' score means, their agreement (shared articles of 12) | 3 | 0 | −1.014 / −0.963; −4.571 / −4.472; 10.34 / 10.45 |
| Rows per query of each channel | 6 | 0 | R1 100, R2 9.19 / 9.20, R3 14.88 / 14.35, R5 53.8 / 54.0, R6 1,350, R7 100 |
| The missing rate and mean of the 73 wide columns | 146 | 0 | in the table |
| Cost: minutes of each task, the tick's cost so far | 46 | judged against the plan | 3.94 / 3.96 USD |
| One week late: the union's and the panel's recall, the five orders' MAP@12 | 7 | **3 weeks** (T1–T3 of the one evaluation) | union 0.5101, panel 0.3925; the blend 0.04441, LightGBM 0.04396, DCNv2 0.04344, the pre-ranker 0.04003, RRF 0.02822 |
| One week late: each channel's recall, the hit value, the two flags | 9 | 0 | R1 0.128, R2 0.047, R3 0.032, R5 0.098, R6 0.612, R7 0.097; 729.25; the blend above RRF by 0.0162 and above LightGBM by 0.00045 |

- **A gap found**: the K tick's same-week rows record 0 weeks of history although the T4 tick is one earlier full-customer week: the code does not read the earlier tick's rows (`hmrec.tick_v2.monitoring.same_week_signals`). No rule could have fired yet (four weeks are needed), so nothing was missed; m3 fixes it. *Corrected on 2026-12-22 (v2-s6-m3, `docs/decisions.md`)*: the gap was larger. The ticks of m1 and m2 applied no history rule at all, so no flag that needs a history and no `quality_alert` could have been raised, whatever the values. Nothing was missed all the same.
- The K tick's cost so far (3.963 USD) leaves out the killed try, which has no record.

**What the runs showed about phase 1's twelve points:**

| Point | What the smoke and the real ticks showed |
|---|---|
| 1. The closed week's buyers' view | Moved row for row on both states. At full size the move exceeds its time limit (above) |
| 2. `c2-evaluate` after `c3-samples` | Held. In practice it does hold up the open half: kfp starts the open half only after every close task it depends on, so `o1-base`'s job was created 11 s after `c2-evaluate` ended |
| 3. Shards as weeks, v2-s5-m2's query ids | S01 compares with K01 query by query: every list not moved by R12 is equal |
| 4. `o7-decide` and `o8-publish` read every shard | The smoke's resume computed one shard and read all five |
| 5. The serving form in the pipeline state | Built and loaded before the manifest in all four releases |
| 6. One loader for the check, the rollback and the service | Used by `o8-publish`, the rollback, the comparison `releases` and the running service |
| 7. The check of §7 as a job of its own | Found a bug of its own on the smoke, then a rule that was too strict on the pipeline |
| 8. Withdrawing the only servable release is refused | Tested in code only; no withdrawal ran |
| 9. Retention | Listed on both states, deleted nothing. At full size the first listing did not fit its hour; with its table in one write it took 31 s |
| 10. One run per state | No job met a run of its state; the refusal itself is tested in code only |
| 11. The 13 checks of a full-customer release | Passed on all four releases |
| 12. The signals | Written by all four ticks; their history is in the table above |

**Supersedes and resumes**: no attempt was superseded. Two attempts were resumed: the smoke's T4 tick (planned, after the injected failure) and the K tick (the user's decision of 2026-12-20). Both resumes used the same images, and no finished task was computed again.

**Table 9: m2, plan against actual** (the plan: `job_plan.csv`, written before the first job, with the rows of the smoke's resume added on 2026-12-19; the actual: `jobs.csv`; computed from start to end, plus 0.03 USD a run; the conservative cost counts each job from its creation):

| Part | Planned jobs | Planned minutes of run time | Planned, USD (realistic / worst) | Actual jobs | Actual minutes (CPU / GPU) | Computed, USD | Conservative, USD |
|---|---|---|---|---|---|---|---|
| The smoke: bootstrap | 1 | 4 | 0.0522 / 0.0782 | 1 | 4 (242 / 0 s) | 0.0526 | 0.1893 |
| The smoke: T4 tick, run 1 | 21 | 60 | 0.8295 / 1.2294 | 20 | 46 (2,000 / 766 s) | 0.6433 | 1.1576 |
| The smoke: T4 tick, the resume | 14 | 11 | 0.1828 / 0.2591 | 14 | 10 (481 / 117 s) | 0.1618 | 0.4724 |
| The smoke: K tick | 22 | 70 | 0.9628 / 1.4292 | 22 | 63 (2,746 / 1,009 s) | 0.8621 | 1.4411 |
| The smoke: comparisons and the check | 6 | 38 | 0.4955 / 0.7434 | 8 | 24 (1,422 / 0 s) | 0.3091 | 0.4241 |
| The smoke: retention, rollback | 3 | 3 | 0.0391 / 0.0587 | 3 | 5 (273 / 0 s) | 0.0593 | 0.1219 |
| The pipeline: bootstrap | 1 | 4 | 0.0522 / 0.0782 | 1 | 5 (271 / 0 s) | 0.0589 | 0.0769 |
| **The T4 tick** | 48 | 309 | 4.1216 / 6.1674 | 48 | 310 (14,395 / 4,226 s) | 4.1443 | 5.4566 |
| **The K tick** | 48 | 333 | 4.4375 / 6.6412 | 53 (2 runs) | 370 (17,853 / 4,358 s) | 4.9567 | 7.0151 |
| The pipeline: comparisons and the check | 6 | 58 | 0.7564 / 1.1346 | 7 | 30 (1,811 / 0 s) | 0.3936 | 0.6725 |
| The pipeline: retention | 1 | 2 | 0.0261 / 0.0391 | 2 (1 stopped) | 5 (311 / 0 s) | 0.0676 | 0.1228 |
| **m2** | **171** | **892** | **11.9557 / 17.8585** | **179** (6 runs) | **871** (41,805 / 10,476 s) | **11.7094** | **17.1503** |

- The computed cost is 0.98 of the realistic plan (derived: 11.7094 / 11.9557) and within the cap of 16. The conservative count, 17.1503 USD, is above 16; the cap is on the computed cost.
- The K tick cost 0.52 USD more than its plan because `c3-samples` ran for an hour and was cancelled (0.79 USD of run 1's 0.88).
- **Stage 6 so far**: 266 custom jobs, 13.1606 USD computed of its cap of 20 (derived: m0's 0.3336, m1's 1.1176 and m2's 11.7094). The Cloud Run service is not a job and is not in these costs.

**Retention of the closed T4 week: 3,852 files, 83.63 GiB, nothing deleted** (`retention_2020-09-16.*.csv` of the pipeline's state). The command's first run was stopped: it wrote its table row by row, every row uploaded the whole table again through the bucket's mount, and at about one row a second it would have passed its limit of 60 minutes. With its table in one write (the user's word of 2026-12-22 for one more run), it listed the week in 31 s. Every key and size equals the state's own listing, which was the same before and after:

| Folders of the 18 shards | Files | Bytes |
|---|---|---|
| prerank (the table at depth 800 and its sources) | 576 | 38,959,255,029 |
| wide | 306 | 29,134,602,356 |
| search (the channels, R6's vectors, R5's rows) | 2,052 | 13,880,563,201 |
| lgb_scores | 306 | 3,670,244,512 |
| panel | 306 | 2,208,357,386 |
| dcn_scores | 306 | 1,944,963,880 |
| **all** | **3,852** | **89,797,986,364** |

Deleting them would save about 1.67 USD a month (derived: × 0.020 USD per GiB-month). **They stay for now** (the user's decision): `c3-samples` reads most of them (the channels, the table, the panel and the wide table), so m3 times its fix on them at full size. The question of the first real deletion comes back after that. *On 2026-12-22 (§10.4)*: the fix is timed, 421.2 s at full size, and nothing is deleted before the end of the project (the user's decision 3 of that day), so the question comes then.

**The states** (`v2-state-size`, 2026-12-21 UTC; the pipeline's state while the retention listing ran):

| State | What it holds | Objects | Bytes | GiB |
|---|---|---|---|---|
| `states/s6m2-pipeline` | the pipeline's state: the pointer, both releases with their serving forms, the records, the tables | 536 | 311,482,164 | 0.29 |
| `states/s6m2-pipeline-boot` | its bootstrap | 234 | 7,929,533,613 | 7.38 |
| `states/s6m2-pipeline-20200916-a1` | the T4 tick's work state: 18 shards, the models, the scores | 7,096 | 90,650,032,020 | 84.42 |
| `states/s6m2-pipeline-20200923-a1` | the K tick's work state: the same for K, T4's buyers' view and samples | 7,422 | 95,152,383,395 | 88.62 |
| `states/s6m2-pipeline-check` | the check of §7: T4 in buyers mode | 276 | 4,886,424,935 | 4.55 |
| `states/s6m2-smoke` | the smoke's pipeline state | 308 | 17,946,999 | 0.02 |
| `states/s6m2-smoke-boot` | its bootstrap | 234 | 7,929,532,995 | 7.38 |
| `states/s6m2-smoke-20200916-a1` | its T4 tick | 921 | 5,874,316,870 | 5.47 |
| `states/s6m2-smoke-20200923-a1` | its K tick | 1,237 | 10,715,628,535 | 9.98 |
| `states/s6m2-smoke-check` | its check of §7 | 276 | 4,886,425,191 | 4.55 |
| **all of m2** | | **18,540** | **228,353,706,717** | **212.67** |

- At rest that is about 4.25 USD a month (derived: × 0.020 USD per GiB-month), 3.71 of it the pipeline's.
- The bucket holds about 558 GiB, 11.17 USD a month (derived: the total of 2026-12-17 plus m1's and m2's states).

**The registry** (read-only, 2026-12-19, `registry_images.csv`): 105 images, 194,212,025,640 bytes listed (GPU 45, pipeline 55, v1's service 3, v2's service 2). Committed records name 76 of them; 29 are named by none. The images `-3` and `-4` were added after the listing.

**The MLflow view** (`make mlflow-sync`, `make mlflow-check`; `docs/mlops_v2.md` §16.1): 9 attempts of ticks as runs of the experiment "v2-stage6-ticks (cloud)" (m1's five, the smoke's two, the pipeline's two), and 5 releases as versions of the models `v2-release-s6m1-rehearsal`, `v2-release-s6m2-smoke` and `v2-release-s6m2-pipeline`, by key and sha256. The check found 0 differences over 74 runs and 2,730 metric values.

**Three answers for m3's monitoring of the score sources** (the user's questions of 2026-12-20):
1. *Does each chain update record its loss?* R6's does, in its checkpoint's metadata (`fine_tune`: the mean training loss and the alarm loss). R12's writes its loss only to a log line. Neither is in `chain_r6.csv` or `chain_r12.csv`. *Corrected on 2026-12-22 (v2-s6-m3, `docs/decisions.md`)*: this answer also said that the ticks' own log lines were not found in Cloud Logging. They do arrive there, R12's loss among them; that had been concluded from `c3-samples` alone, whose code wrote no line.
2. *Can a feature be traced to its checkpoint?* A week's vectors name theirs, by path and sha256. The table, the wide table and the samples name only their run; so tracing goes from the run's id to the vectors' record of the same attempt. The release manifest names both chains' checkpoints and their parents.
3. *What is still in the bucket?* Both chains without a gap, from their base to T4: R6 in `s2m0-recall` (base, D1–D3), `s2m3-candidates` (D4–V3), `s5m0-test` (V3–T3) and `s5m2-kaggle` (T4); R12 in `s2m0-recall`, `s3m0-prerank` (D4–F3), `s4m0-ranking` (F4–V3), `s5m0-test` and `s5m2-kaggle`. The pre-ranking tables and wide tables from F1 to K (`s3m0-prerank`, `s4m0-ranking`, `s5m0-test`, `s5m2-kaggle`, and every shard of m2's two ticks).

**What m3 needs:**
- **`c3-samples` at full size**: read once, or move per shard in parallel, with a time limit from a measured rate; the smoke runs again after the change.
- **The tasks' log lines**: find out, read-only, why they are not in Cloud Logging. The alert policies match log lines, so they cannot work before that; and a task killed at its limit writes none, so an alert on a failed run must read the run's own ERROR entry. *Answered on 2026-12-22 (v2-s6-m3, `docs/decisions.md`)*: they are in Cloud Logging, but most tasks wrote none (13 of the 22 tasks of the smoke's K run, `results/v2_s6_m3/log_lines_m2_smoke_k.csv`). A `step_failed` line arrives with severity ERROR and its fields, so an alert policy can match it.
- **The history of the same-week signals** (above).
- **R12's update**: under torch's deterministic algorithms, twice; its loss in its record; its noise on MAP@12, on V4. **The score sources' monitoring** in four layers, and how a samples folder is traced to its checkpoint.
- **Tables written row by row through the mount**: every such write in the tick's code is found on paper and fixed with the `c3-samples` change, before the smoke runs again (the user's). A first search found three loops: the monitoring rows (207 in `o8-publish`, 16 in `c2-evaluate`), `c2-evaluate`'s 55 values, and the 13 release checks.
- **The drill service's grants**: m3's drills deploy a drill service on a drill state. Before m3's phase 2 it is checked on paper that both bindings of the service's account cover the drill states' names. *Checked on 2026-12-22 (`docs/mlops_v2.md` §15)*: both do.
- The torch-side test suite takes over two minutes, against a target of one for `make test-fast`.
- The cap of stage 6 is reviewed with m3's job plan.

(*Since 2026-12-22*: the alert policies and the drills are m4's, the cap of stage 6 is 26 USD, and nothing is deleted before the end of the project; `docs/decisions.md`.)

**Not done, or not certain**: the bill of these days (it was read on 2026-12-25, with the rest of stage 6: §9, Table 7). Nothing was deleted by retention: **T4's shard intermediates are kept until m3 has timed the fix of `c3-samples` at full size**, and then the user decides. The BigQuery queries (7.79 GB processed for the diagnosis of the check of §7, 0.41 GB for the service's check) have no price in `configs/v2/cloud.yaml` and are not in the cost.

### 10.4 v2-s6-m3: the tick fixed, its monitoring completed, R12's reproducibility

m3 fixed what m2's full-size ticks had shown, gave the rankers' score sources a monitoring of their own, and measured what R12's update, which does not give the same model twice, does to a week's lists. Phase 1 was approved on 2026-12-22 with its sixteen points, one of them corrected (the factor of `c3-samples`' time limit), and with four additions that were built before the first job (`docs/decisions.md`, "v2-s6-m3: phase 1 approved"). No label of T1–T3 was read, nothing was deleted, and the live service was touched only by its check.

**What ran** (2026-12-22 UTC; `results/v2_s6_m3/jobs.csv`; the states' small records are in `results/v2_s6_m3/state_records/`). The first four rows ran from `image-v2-s6-m3-1` (`0a83338`), everything after them from the final images, `image-v2-s6-m3-2` (`44fdb3e`):

| Step | Run or job | Outcome |
|---|---|---|
| m2's two releases read with m3's code | 1 job | **SUCCEEDED**: both pass a rollback's checks and load |
| Part F: the move of `c3-samples` at full size | 1 job | **SUCCEEDED**: every file equal to m2's, 421.2 s |
| Part D: the signals' history of D2–T3 | 1 job | **SUCCEEDED**; the limits were computed from it and committed (`df43b13`) |
| Part C3: V4 with R12's update made again | 8 jobs | **SUCCEEDED**: the control exact, then five updates; decision 4's conditions hold |
| The smoke's bootstrap | 1 job | **SUCCEEDED** |
| The smoke's T4 tick | `tick-20261222020500549`, by schedule | **SUCCEEDED** in 42 min; rehearsal release `2020-09-16-a1` |
| full-t4 | 1 job | **every row passed** |
| The smoke's state copied for C4 | 2 copies, no job | 122 and 227 files, 0 differences |
| The smoke's K tick | `tick-20261222030400545`, by schedule | **SUCCEEDED** in 45 min; rehearsal release `2020-09-23-a1`; one monitoring flag (below) |
| full-close, full-chains, full-k2, releases, the check of §7 | 5 jobs | **every rule held**, 57 judged rows; with full-t4 62 |
| The retention listing of the closed T4 week | 1 job | **SUCCEEDED**: 355 files, 5,562,901,741 bytes listed; nothing deleted |
| Part C4: the K tick on the copy | `7886772235745099776`, by hand | **SUCCEEDED** in 46 min; the copy's rehearsal release `2020-09-23-a1`; the same one flag |
| repeat-k: the two K releases compared | 1 job | **the rule held**: R12's 18 tensors equal; both arms' Top-12 identical for all 68,984 customers |
| Part E: the live service's check | the laptop, no job | **105 of 105 answers as expected**, 0.80 questions a second |

**Part A: the tasks' log lines.** They do arrive in Cloud Logging; most tasks had written none. Of the 22 tasks of m2's smoke K run, 9 wrote lines and 13 wrote none (`results/v2_s6_m3/log_lines_m2_smoke_k.csv`). m2's conclusion, that the lines were not found, came from `c3-samples` alone, whose code had no log call. An alert line arrives as a policy needs it (severity ERROR, the field `hmrec_alert`), so no grant was needed. **From the final images on, every task writes**: all 23 tasks of each of the three ticks left lines (`log_lines_smoke_t4.csv`, `log_lines_smoke_k.csv`, `log_lines_smoke2_k.csv`; 1 to 65 a task), and the one alert line of each K tick is there with severity ERROR.

**Part B: the tick's fixes.**
- **`c3-samples` reads each of the closed week's files once**, eight at a time, and hashes the very bytes it parses. **Timed at full size (part F)**: 79.14 GB of the 18 shards of m2's T4 tick moved in 421.2 s, against 3,574 s in m2's K tick, and every file of the 15 folders has the sha256 of the K tick's (`results/v2_s6_m3/state_records/s6m3-move/results/move_timing.csv`). The true peak was 5.04 GB, against the machine type's line of 25 GB. So its time limit is 3 × (421.2 + 147.2) s, rounded up: **29 minutes** (it was 60), and its planned minutes are 9.5 (they were 20).
- **Every table of a tick is one write.** Three loops had written row by row: the monitoring rows (207 in `o8-publish`, 16 in `c2-evaluate`), `c2-evaluate`'s 55 values and the release's 13 checks.
- **The monitoring applies its history rules.** m1's and m2's code had written every signal without a history and without a rule, so no flag could have been raised. Nothing was missed: no signal had its four weeks.
- **Every try is in the state.** A try writes a start record; the next run's guard records one without an end as killed.
- **A stopped task writes its own traces**: on SIGTERM its alert line, then its failed record and its row. A best effort: Vertex AI documents no signal. m4's drill 8 shows which of the traces appear.
- **What the smoke showed of them**: all of its 23 tasks a tick ended at their first try, so no killed try had to be recorded and no task was stopped; those two paths are held by tests, and drill 8 kills a task.

**The degraded path could not have run as designed.** Listing every alert's writer (`docs/mlops_v2.md` §12.6) showed three gaps that no run of m1 or m2 had met. A failed `o4-dcn` would have stopped every shard, because kfp gives a dependency of a task inside a loop to the whole loop; `o8-publish` would have failed on a week where one shard has DCNv2 scores and no Top-12s; and the next close would have looked for Top-12s that some shards never wrote. A new short task, `o4-ready`, closes the first; a tick has 49 tasks now. The smoke ran the normal path; the degraded one is held by a test and by m4's drill 2.

**m2's two releases can be read by m3's code** (`results/v2_s6_m3/state_records/s6m3-releases/results/release_reading.csv`): both pass every check of a rollback to them (618 files each, about 67 s) and load for 1,371,980 customers, and the pointer names `2020-09-23-a1` with the manifest it had. What m3's code can and cannot do with a state of m2 is `docs/mlops_v2.md` §8.4.

**Part D: the score sources' monitoring.** `seq_dot` (R12) and `icf_pair_score` (R4) feed both rankers, and no channel's recall watches them. They, `tt_dot` (R6) and `wals_dot` (R5) are now monitored as feature producers in four layers: the update itself, the distribution, the strength a week late, and the share of the gain (`docs/mlops_v2.md` §12.4). The limits follow the user's formula, fixed before any history was read; they were computed once from the kept weeks and committed before the smoke.

**Table 10: the limits and the history behind each** (`configs/v2/score_source_limits.yaml`; the history is `results/v2_s6_m3/state_records/s6m3-history/results/`):

| Signal | History | Lowest to highest | At T3 | Mean | Deviation | A flag |
|---|---|---|---|---|---|---|
| `update_loss:r6` | D2–T3 (14) | 5.1369–5.3738 | 5.1369 | 5.2511 | 0.0760 | above 5.5553 |
| `update_loss:r12` | D2–T3 (14) | 6.0649–6.2497 | 6.1866 | 6.2049 | 0.0531 | above 6.4172 |
| `broken_vectors:r6` | D2–T3 (14) | 0 | 0 | 0 | 0 | above 0 |
| `broken_vectors:r12` | D2–T3 (14) | 0 | 0 | 0 | 0 | above 0 |
| `item_norm:r5` | D2–T3 (14) | 0.2651–0.2877 | 0.2651 | 0.2805 | 0.0063 | below 0.2554 or above 0.3055 |
| `item_cosine:r6` | D2–T3 (14) | 0.9806–0.9933 | 0.9860 | 0.9889 | 0.0038 | below 0.9737 |
| `item_cosine:r12` | D2–T3 (14) | 0.9850–0.9982 | 0.9962 | 0.9956 | 0.0033 | below 0.9824 |
| `neighbour_overlap:r6` | D2–T3 (14) | 0.7680–0.8467 | 0.7875 | 0.8170 | 0.0258 | below 0.7138 |
| `neighbour_overlap:r12` | D2–T3 (14) | 0.9081–0.9488 | 0.9378 | 0.9329 | 0.0133 | below 0.8796 |
| `neighbour_overlap:r5` | D2–T3 (14) | 0.6130–0.6856 | 0.6214 | 0.6468 | 0.0218 | below 0.5596 |
| `neighbour_overlap:r4` | D2–T3 (14) | 0.8401–0.9276 | 0.8401 | 0.8928 | 0.0277 | below 0.7822 |
| `psi:tt_dot` | F2–T3 (10) | 0.0025–0.0628 | 0.0628 | 0.0207 | 0.0188 | above 0.1000 |
| `psi:seq_dot` | F2–T3 (10) | 0.0003–0.0455 | 0.0257 | 0.0110 | 0.0149 | above 0.1000 |
| `psi:wals_dot` | F2–T3 (10) | 0.0000–0.0015 | 0.0000 | 0.0005 | 0.0004 | above 0.1000 |
| `psi:icf_pair_score` | F2–T3 (10) | 0.0007–0.0025 | 0.0007 | 0.0016 | 0.0007 | above 0.1000 |

- **The strength** has no fixed limit: a flag is raised more than 10% below the mean of the 4 weeks before. Its history (Recall@300 by one score alone, F1–V4): `tt_dot` 0.2753–0.2998, `seq_dot` 0.2732–0.3006, `wals_dot` 0.2288–0.2544, `icf_pair_score` 0.2245–0.2444. The strength of `tt_dot` equals stage 3's R6-order baseline in F1–F4, so the job measured what stage 3 defined.
- **The share of the gain** (V1–T3, recorded only): in the pre-ranker `seq_dot` holds 8.3–12.4%, `icf_pair_score` 1.7–2.8%, `wals_dot` 0.4–0.9% and `tt_dot` 0.05–0.11%; in S2-f1 `seq_dot` 4.0–6.2%, `icf_pair_score` 1.2–1.7%, `wals_dot` 0.6–0.8% and `tt_dot` 0.18–0.24%. So of the four, R12's score is the one both models use most, and it is the one whose update could not be reproduced.
- **The history is not flat.** R4's neighbour overlap falls from 0.92 (F4) to 0.84 (T3), R6's from 0.85 to 0.79 and R5's norm from 0.288 to 0.265, and the PSI of `tt_dot` is highest in T3. A drift of the season that goes on can raise a flag without a broken update. For `wals_dot` and `icf_pair_score` the PSI's limit of 0.1 is far above anything seen (at most 0.0015 and 0.0025): a coarse rule for these two.
- **Limits of this history**: the kept weeks are buyers-mode weeks, each with its own buyers, while the pipeline scores the same customers every week, so the history's PSI also holds the change of customers; and T4's strength is judged against V1–V4, four weeks that are not next to it, because no label of T1–T3 is read.
- **Designed, not built**: limits calibrated on full-customer weeks, and a periodic ablation of one feature.

**Table 11: the signals on the smoke's two ticks** (`monitoring.csv` of `states/s6m3-smoke`; the smoke's customers are T4's 68,984 buyers in both weeks):

| Signal | The kept weeks | A flag | T4 | K |
|---|---|---|---|---|
| `update_loss:r6` | 5.1369–5.3738 | above 5.5553 | – | 5.1219 |
| `update_loss:r12` | 6.0649–6.2497 | above 6.4172 | – | 6.1522 |
| `broken_vectors:r6` | 0.0000–0.0000 | above 0 | 0.0000 | 0.0000 |
| `broken_vectors:r12` | 0.0000–0.0000 | above 0 | 0.0000 | 0.0000 |
| `item_norm:r5` | 0.2651–0.2877 | below 0.2554 or above 0.3055 | 0.2625 | 0.2658 |
| `item_cosine:r6` | 0.9806–0.9933 | below 0.9737 | 0.9838 | 0.9834 |
| `item_cosine:r12` | 0.9850–0.9982 | below 0.9824 | 0.9964 | 0.9965 |
| `neighbour_overlap:r6` | 0.7680–0.8467 | below 0.7138 | 0.7770 | 0.7837 |
| `neighbour_overlap:r12` | 0.9081–0.9488 | below 0.8796 | 0.9329 | 0.9387 |
| `neighbour_overlap:r5` | 0.6130–0.6856 | below 0.5596 | 0.6213 | 0.6458 |
| `neighbour_overlap:r4` | 0.8401–0.9276 | below 0.7822 | 0.8340 | 0.8567 |
| `psi:tt_dot` | 0.0025–0.0628 | above 0.1000 | 0.0058 | 0.0361 |
| `psi:seq_dot` | 0.0003–0.0455 | above 0.1000 | 0.0425 | 0.0030 |
| `psi:wals_dot` | 0.0000–0.0015 | above 0.1000 | 0.0001 | 0.0544 |
| `psi:icf_pair_score` | 0.0007–0.0025 | above 0.1000 | 0.0005 | 0.2053 **alert score_source_flag: flag: above 0.1 (mean 0.00162116)** |

The copy's K tick gave the same values. **T4's strength, a week late** (Recall@300 by one score alone, against the mean of V1–V4): `tt_dot` 0.3446 (0.2847), `seq_dot` 0.3480 (0.2892), `wals_dot` 0.2599 (0.2419), `icf_pair_score` 0.2450 (0.2322). None is weaker.

**One flag was raised, and nothing was broken.** At K the PSI of `icf_pair_score` is 0.205, above its limit of 0.1, so `o8-publish` wrote a `score_source_flag` line.
- **The value is right.** Recomputed from the shards' histograms by code of its own, it is the same number. R4's scores are right too: on the compared customers the column equals v2-s5-m2's (full-k2, point 1).
- **What moved is who the smoke's customers are.** They are T4's buyers, so at K every one of them had bought in the week before. Their mean time since the last purchase falls from 69.2 to 3.9 days, the pairs without an R5 score from 16.3% to 0.1%, and R4's mean score in the wide table rises by 74%. m2's smoke shows the same 74%.
- **On the pipeline's own customers the measure stays far below its limit.** For all 1,371,980 customers of m2's ticks that mean moves by 1.1%. The same PSI on shard S01 of m2's pipeline (76,222 customers, not chosen by a purchase) is 0.0001, and the other three columns' are at most 0.0075 (`psi_all_customers_s01.csv`; a read-only query, 5.43 GB processed).
- **The limits stay as they are.** The smoke's K week is a population no pipeline week has, so it is no test of the limit's height. It is a test of the path: a flag blocked nothing, the release was published, and the line arrived.

**Part C: R12's update.** R12's weekly update did not give the same model twice, and R6's did, because R6's fine-tune runs under torch's deterministic algorithms. m3 measured on V4 what that costs and whether the same setting works for R12. V4 is a validation week: its labels chose stage 4's models, so its MAP@12 here measures noise and is no new estimate of the system.

- **The control came first and is exact.** With the kept checkpoint, the path from R12's vectors to the five Top-12s gave V4's record exactly: no value of the vectors differs, every file of the table, the panel, the wide table and both arms' scores has the record's sha256, every place of the five Top-12s holds the same article, and the AP@12 sums differ by 0.0 (`results/v2_s6_m3/state_records/s6m3-r12/results/repeats_control.csv`). So every difference below comes from R12's checkpoint alone.
- **The setting works.** The two updates under it have 18 of 18 tensors equal, largest difference 0.0. Every other pair of the six checkpoints, the kept one included, has 0 of 18, with largest differences between 0.0036 and 0.0040 (`repeats_tensors.csv`).
- **It costs almost no time.** The slower deterministic update took 25.6 s against a mean of 28.5 s as today, and its training alone 18.7 s against 17.5 s, 1.07 times (without the job's first update, which was the slowest: 1.08 and 1.12 times).

**Table 12: V4 with R12's update made again** (`repeats_values.csv`, `repeats_spread.csv`; MAP@12 over V4's 72,035 buyers; everything but R12's checkpoint is the record's; in brackets the change against the record; the spread is the highest of the three updates made as today less the lowest, over the record):

| V4's MAP@12 | record | as today, 1 | as today, 2 | as today, 3 | deterministic | spread of the three |
|---|---|---|---|---|---|---|
| the served order (the blend) | 0.038086 | 0.038092 (+0.016%) | 0.038088 (+0.004%) | 0.038091 (+0.011%) | 0.038091 (+0.011%) | 0.012% |
| S2-f1 alone | 0.037220 | 0.037224 (+0.010%) | 0.037224 (+0.012%) | 0.037229 (+0.025%) | 0.037224 (+0.011%) | 0.015% |
| DCNv2 alone | 0.037126 | 0.037124 (-0.006%) | 0.037126 (-0.002%) | 0.037132 (+0.015%) | 0.037131 (+0.013%) | 0.021% |
| the pre-ranker's score | 0.033210 | 0.033202 (-0.024%) | 0.033202 (-0.023%) | 0.033203 (-0.019%) | 0.033204 (-0.017%) | 0.004% |
| RRF | 0.023123 | 0.023123 (+0.000%) | 0.023123 (+0.000%) | 0.023123 (+0.000%) | 0.023123 (+0.000%) | 0.000% |

| Against the record | as today, 1 | as today, 2 | as today, 3 | deterministic |
|---|---|---|---|---|
| `seq_dot`: correlation with the record's | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `seq_dot`: mean difference / mean value | 0.006% | 0.006% | 0.005% | 0.006% |
| `seq_dot`: largest difference | 0.0005 | 0.0006 | 0.0005 | 0.0007 |
| the panel's pairs kept | 99.98% | 99.98% | 99.98% | 99.98% |
| the panel's Recall@300 | 0.339458 | 0.339461 | 0.339440 | 0.339441 |
| S2-f1's score: correlation | 0.999996 | 0.999995 | 0.999996 | 0.999995 |
| DCNv2's score: correlation | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| identical Top-12, in order: blend | 98.1% | 98.0% | 98.2% | 97.9% |
| identical Top-12, in order: lightgbm | 98.0% | 98.0% | 98.3% | 98.0% |
| identical Top-12, in order: dcnv2 | 98.5% | 98.5% | 98.6% | 98.4% |
| identical Top-12, as sets: blend | 99.7% | 99.7% | 99.7% | 99.6% |
| identical Top-12, as sets: lightgbm | 99.6% | 99.6% | 99.7% | 99.6% |
| identical Top-12, as sets: dcnv2 | 99.8% | 99.8% | 99.8% | 99.7% |
| shared articles of 12: blend | 11.997 | 11.997 | 11.997 | 11.996 |

- **The update's noise is small beside a ranker's seed.** Over three updates the served order's MAP@12 spreads by 0.012%, S2-f1's by 0.015%. S2-f1 trained with three seeds spreads by 0.48% pooled over V1–V4 and by 0.83% on V4 alone (`configs/v2/rank.lock.yaml`).
- **It still changes lists**: 1.8–2.1% of the buyers get another ordered Top-12 than the record's, 0.3–0.4% another set of articles. This is V4 with one model made again. m2's 4.3% (§10.3) is K for every customer with every model made again, so the two are not the same measurement.

**Decision 4** (`repeats_decision.csv`): equal tensors, yes; at most 3 times today's time, yes (0.90, and 1.07 for the training alone); the served order at most 0.5% below the record on V4, yes (0.011% above it). **So later ticks run R12's update under torch's deterministic algorithms**, on Linux only (`r12_update` of `configs/v2/tick.yaml`; AGENTS.md §12). The final images hold it.

**One week trained twice inside the tick (part C4).** After the smoke's T4 tick its state was copied, and the K tick ran on both: two trainings of the same week from the same rows and the same parents, as in m2's finding (§10.3), but with R12's update under the setting (`acceptance_repeat-k.csv` of `states/s6m3-smoke2`).

| K, compared | the smoke's tick against the copy's: both under the setting | the smoke's tick against v2-s5-m2's, whose R12 was trained without it (`full-k2`, `full-chains`, `full-close`) |
|---|---|---|
| R12's update on T4 | **18 of 18 tensors equal** (the rule) | 0 of 18 |
| R6's update on T4 | 19 of 19 | 19 of 19 |
| `seq_dot` | 0 of 53,221,342 values differ | mean difference 0.000098 of the mean (the 3,829 customers in K01) |
| R5's lists and scores | 0 of 6,898,400 differ | 382,900 of 382,900 pairs kept (the same 3,829) |
| the pre-ranker and S2-f1 | both files sha256-equal | both files sha256-equal |
| DCNv2 (C) | 0 of 31 tensors equal, largest difference 0.0000017 | not compared |
| LightGBM's Top-12, the same 12 in the same order | **68,984 of 68,984** | 67,946 (98.50%) |
| the blend's Top-12, the same | **68,984 of 68,984** | 67,914 (98.45%) |

- **A second training of the week changed no list.** Every customer of the smoke gets the same 12 articles in the same order, in both arms. T4's 67 evaluation values, the score histograms and the wide table's statistics are identical files, too. Without the setting 1.5–1.6% of the same customers' lists change (derived, the last column); for all 1,371,980 customers m2 had measured 4.3% (§10.3).
- **DCNv2 is still not bit-reproducible.** None of its 31 tensors is equal, and its mean score differs in the ninth digit. That changed no list here. It can change a few: against stage 5 m0's record the blend differs for 2 of T4's 68,984 buyers (Table 13).
- **The two runs are the same code**: the images are the same, and the compiled specs differ only in the state's name.
- **What this does not show**: it is one week and the smoke's customers. It was not measured again for all customers, and nothing published was made again.

**Part G: the smoke's comparisons**, each by its rule as it stood (`docs/mlops_v2.md` §14.2, §14.3; `acceptance_*.csv` of `states/s6m3-smoke`):

**Table 13: the acceptance on the smoke**

| Comparison | Compared | Rule | Measured | Passed |
|---|---|---|---|---|
| full-t4 | R5's fit against stage 5 m0's T4 pairs; the pre-ranker's and S2-f1's files; T4's buyers' Top-12 | at least 0.9999 of the pairs; exact; at least 99% identical | 5,693,200 of 5,693,200; both files sha256-equal; LightGBM 68,984 of 68,984, the blend 68,982 | **yes**, 5 of 5 |
| full-close | T4's MAP@12, five orders, against the one evaluation | the sum within 1.0e-5 relative where every buyer's Top-12 is identical, else the 99% rule | every sum equal (relative difference 0.0); the blend's Top-12 differs for 2 buyers of 68,984, DCNv2's for 4 | **yes**, 5 of 5 |
| full-close | K's pre-ranker and S2-f1 against v2-s5-m2's | exact, because T4's samples are exact (2,916,257 and 20,695,200 rows) | both files sha256-equal | **yes**, 2 of 2 |
| full-chains | The two updates on T4 against v2-s5-m2's | the same parent and rows; on K01's panel a correlation of at least 0.999 and a mean absolute difference of at most 0.001 of the mean | parents and rows equal; R6's product 1.0 and 0.0; R12's 0.99999974 and 0.000093 (22,866,600 pairs each) | **yes**, 4 of 4 |
| full-k2 | The lists of R1, R2, R3, R6 and R7 and every column not derived from R12 or R5, for the 3,829 of the smoke's customers in K01 (point 1) | exact | 0 lists and 0 columns differ | **yes**, 7 of 7 |
| full-k2 | R5's fit at K (point 2) | at least 0.9999 of the pairs | 382,900 of 382,900 | **yes** |
| full-k2 | The 16 derived columns (point 3) | the chain rule's thresholds | R5's columns 1.0 and 0.0; `seq_dot` 0.99999983 and 0.000098; the largest difference is `prerank_rank`'s, 0.000677 | **yes**, 16 of 16 |
| releases | Both rehearsal releases | every check passed, each loads with the service's loader, the pointer names the latest | 14 of 14 checks each, `trace` included; both load, 68,984 customers; the pointer names `2020-09-23-a1` | **yes**, 5 of 5 |
| the check of §7 | T4's samples and every folder they come from, against a buyers-mode rebuild | `seq_dot` within 1.0e-6 × max(1, \|the value\|), every other value exact | not one value differs: 53,070,198 rows of the table, 20,695,200 of the wide table and of the ranker's samples, 2,916,257 of the pre-ranker's samples; the 63,412 warm buyers' R12 vectors equal on both paths | **yes**, 17 of 17 |

**The ticks, task by task** (Table 14; `jobs.csv`). Each cell is "wait / run" in seconds: the wait from the job's creation to its start, the run from its start to its end. For the five shards of `o5-shard` and `o6-dcn` a cell holds the smallest, the median and the largest wait, then the same of the runs.

| Task | the smoke's T4 tick | the smoke's K tick | the copy's K tick |
|---|---|---|---|
| guard | 113 / 16 | 121 / 0 | 87 / 5 |
| c1-ingest | 106 / 53 | 102 / 66 | 12 / 54 |
| c4-chain-r6 | 260 / 30 | 191 / 103 | 181 / 113 |
| c4-chain-r12 | 253 / 33 | 174 / 104 | 204 / 88 |
| c3-samples | 14 / 3 | 15 / 328 | 100 / 331 |
| c2-evaluate | 103 / 2 | 15 / 111 | 13 / 87 |
| o1-base | 57 / 113 | 88 / 115 | 83 / 106 |
| o2-prerank | 96 / 71 | 104 / 83 | 98 / 68 |
| o3-lgb | 94 / 517 | 102 / 519 | 85 / 495 |
| o4-dcn | 19 / 312 | 156 / 297 | 184 / 305 |
| o4-ready | 13 / 3 | 81 / 3 | 97 / 2 |
| o5-shard | 5×: 12, 82, 286 / 245, 251, 261 | 5×: 11, 94, 285 / 239, 263, 271 | 5×: 12, 96, 267 / 239, 242, 261 |
| o6-dcn | 5×: 23, 112, 229 / 87, 87, 92 | 5×: 18, 158, 235 / 68, 85, 99 | 5×: 21, 167, 262 / 85, 87, 92 |
| o7-decide | 104 / 32 | 112 / 24 | 119 / 22 |
| o8-publish | 98 / 97 | 82 / 81 | 84 / 66 |
| **all tasks, the runs added** | 2,984 | 3,541 | 3,423 |

- **The waits**: a task waited 98, 102 and 97 s (median of each tick), and 286 s at most.
- **The two K ticks against m2's smoke K tick**, the same customers and shards (`results/v2_s6_m2/jobs.csv`): `o8-publish` took 81 and 66 s (199 s in m2), now that each of its tables is one write; `c3-samples` 328 and 331 s (386 s); `c2-evaluate` 111 and 87 s (88 s), now with the four strengths; all tasks together 3,541 and 3,423 s (3,755 s), now with the new signals. `o4-ready` adds 2 to 3 s and a wait.
- A run of 0 s is what Vertex AI's record gives: `guard`'s start and end carry the same second.

**Part E: the live service's check.** The check reads the address and the token once, keeps them in the process's memory, and sends one request a question; the token reaches curl on standard input. It ran once against the live service (2026-12-22, 13:22 UTC; `service_check.csv`, `service_check_times.csv`, without a customer id): **105 of 105 answers as expected**, 100 known customers with the 12 articles of release `2020-09-23-a1` in order and 5 unknown ids with the fallback list.
- **It took 149.5 s instead of 22 min 23 s** (derived: 19.6 s to the first answer, with the address, the token and a cold start of the service, then 129.9 s for the other 104).
- **The rate was 0.80 questions a second**, so drill 5 can observe a pointer move about 48 times within a poll period of 60 s (derived); m2's way gave four or five.
- **The time is spent on the way**: a request took 1.16 s (median) from the laptop, and 0.6 ms inside the service (median; 7.1 ms at most, by its own log lines). One later request took 7.1 s; the service's own time for it was a few milliseconds, and why it waited is not known.
- **No 401 came**, so the rule of one new token was not needed in the cloud; a test holds it. The download of the serving form, which had hung in m2, ended in 28.8 s at its first try.

**The four additions of the approval**, all built before the first job:
- **a. An alert line for a broken score source** (`score_source_flag`): a flag of an update's signal or of a PSI writes it in the week of the tick, and blocks nothing. Both K ticks wrote one, for the reason above.
- **b. Every alert kind has one writer** (`docs/mlops_v2.md` §12.6, held by a test). m4 needs only policies and drills; three gaps of the degraded path were found this way and closed (above).
- **c. What m3's code can do with a state of m2** (`docs/mlops_v2.md` §8.4): read its releases, roll back to them, serve them; not continue it with a tick, because its tables carry no trace. Tested on the laptop with m2's manifests, and in the cloud on both releases.
- **d. The move's peak memory** at full size: 5.04 GB against the line of 25 GB.

**The labels m3 read**, each recorded before it was read:

| Read by | State | Weeks | Reads |
|---|---|---|---|
| the signals' history: the strength | `states/s6m3-history` | F1–F4, V1–V4, once each | 8 |
| C3: the control and the evaluation | `states/s6m3-r12` | V4, twice | 2 |
| C3: the five updates (purchases as training rows) | `states/s6m3-r12-today1` to `-today3`, `-det1`, `-det2` | V3, once each | 5 |
| the smoke's K tick: `c3-samples`, the two chains (purchases), `c2-evaluate` twice | `states/s6m3-smoke-20200923-a1` | T4 | 5 |
| the check of §7: `c3-check` | `states/s6m3-smoke-check` | T4 | 1 |
| the copy's K tick: as the smoke's | `states/s6m3-smoke2-20200923-a1` | T4 | 5 |
| **all of m3** | | | **26** |

No label of T1–T3 was read, and nothing was selected with any of these reads. The user's decisions 6 and H allowed the reads of T4; they are made, and another needs the user's word. The door refuses m4 (`hmrec.eval.s6_close_labels`).

**Supersedes and resumes**: none. All 89 jobs and all 3 runs succeeded at their first try. The standing word for the smoke's states (at most three supersedes) was not used.

**Table 15: the plan against what ran** (`job_plan.csv`, `jobs.csv`; the computed cost is start to end plus the runs' fees):

| Part | Planned jobs | Planned minutes | Planned, USD (realistic / worst) | Actual jobs | Actual seconds (CPU / GPU) | Computed, USD | From creation, USD |
|---|---|---|---|---|---|---|---|
| m2's two releases read with m3's code | 1 | 1 | 0.0130 / 0.0196 | 1 | 151 / 0 | 0.0328 | 0.0563 |
| F: the move at full size | 1 | 9 | 0.1174 / 0.2608 | 1 | 513 / 0 | 0.1115 | 0.1367 |
| D: the signals' history | 1 | 12 | 0.1565 / 0.3912 | 1 | 663 / 0 | 0.1441 | 0.1469 |
| C3: R12's update made again on V4 | 8 | 80 | 1.0731 / 1.6515 | 8 | 3,078 / 1,239 | 0.9579 | 1.2184 |
| G: the smoke's bootstrap | 1 | 4 | 0.0587 / 0.0880 | 1 | 272 / 0 | 0.0591 | 0.0878 |
| G: the T4 tick | 22 | 55 | 0.7663 / 1.1342 | 23 | 2,169 / 815 | 0.6915 | 1.2281 |
| G: the K tick | 23 | 63 | 0.8650 / 1.3034 | 23 | 2,616 / 925 | 0.8143 | 1.3715 |
| G: its comparisons and the check of §7 | 6 | 22 | 0.2934 / 0.4402 | 6 | 1,208 / 0 | 0.2626 | 0.3408 |
| G: the retention listing | 1 | 0 | 0.0065 / 0.0098 | 1 | 31 / 0 | 0.0067 | 0.0267 |
| C4: the K tick on the copy | 23 | 63 | 0.8650 / 1.3035 | 23 | 2,475 / 948 | 0.7890 | 1.3690 |
| C4: the two K releases compared | 1 | 3 | 0.0391 / 0.0587 | 1 | 61 / 0 | 0.0133 | 0.0356 |
| **m3** | **88** | **314** | **4.2540 / 6.6610** | **89** | **13,237 / 3,927** | **3.8829** | **6.0179** |

- **m3 cost 0.91 of its realistic plan and 0.58 of its worst case.** The three ticks cost 0.6915, 0.8143 and 0.7890 USD, against 0.7663, 0.8650 and 0.8650 planned.
- **One job more than planned**: the plan's row of the T4 tick lists 14 CPU tasks and counts 13.
- **The wall clock**: 5 h 8 min from the first job's creation to the last one's end (08:12 to 13:20 UTC on 2026-12-22, derived). The three ticks took 42, 45 and 46 minutes, one after the other.
- **Stage 6 so far**: 355 jobs and 17.0435 USD of its cap of 26; with m4's cap it would reach 21.04 (derived).

**The states m3 wrote** (`v2-state-size`, 2026-12-22):

| State | What it holds | Objects | Bytes | GiB |
|---|---|---|---|---|
| `states/s6m3-releases` | m2's two releases read with m3's code | 6 | 893 | 0.00 |
| `states/s6m3-move` | part F: the buyers' view moved at full size | 278 | 4,376,875,719 | 4.08 |
| `states/s6m3-history` | part D: the signals of the kept weeks | 17 | 42,937 | 0.00 |
| `states/s6m3-r12` | part C3: the control, the comparisons, decision 4 | 87 | 52,001 | 0.00 |
| `states/s6m3-r12-kept` | C3: V4 with the kept checkpoint (the control) | 236 | 4,544,301,283 | 4.23 |
| `states/s6m3-r12-today1` | C3: V4 with the update made again as before, 1 | 241 | 4,544,382,576 | 4.23 |
| `states/s6m3-r12-today2` | the same, 2 | 241 | 4,544,413,109 | 4.23 |
| `states/s6m3-r12-today3` | the same, 3 | 241 | 4,544,388,846 | 4.23 |
| `states/s6m3-r12-det1` | C3: V4 with the update made under the setting | 241 | 4,544,376,238 | 4.23 |
| `states/s6m3-r12-det2` | C3: the second update under the setting (its checkpoint only) | 12 | 35,288,602 | 0.03 |
| `states/s6m3-smoke` | the smoke's pipeline state: two rehearsal releases, records, tables | 309 | 17,973,514 | 0.02 |
| `states/s6m3-smoke-boot` | its bootstrap | 261 | 8,227,781,231 | 7.66 |
| `states/s6m3-smoke-20200916-a1` | the work state of its T4 tick | 926 | 5,874,316,794 | 5.47 |
| `states/s6m3-smoke-20200923-a1` | the work state of its K tick | 1,242 | 10,715,617,409 | 9.98 |
| `states/s6m3-smoke-check` | its check of §7 | 276 | 4,886,428,061 | 4.55 |
| `states/s6m3-smoke2` | the copy of the smoke's state (C4) | 262 | 17,918,069 | 0.02 |
| `states/s6m3-smoke2-boot` | the copy's bootstrap | 227 | 8,227,781,231 | 7.66 |
| `states/s6m3-smoke2-20200923-a1` | the work state of the copy's K tick | 1,242 | 10,715,678,744 | 9.98 |
| **all of m3** | | **6,345** | **75,817,617,257** | **70.61** |

At rest that is about 1.41 USD a month (derived: × 0.020 USD per GiB-month). Nothing is deleted before the end of the project (the user's decision 3); m4 starts its drills from copies of the smoke's states.

**The MLflow view** (`make mlflow-sync`, `make mlflow-check`; `docs/mlops_v2.md` §16.1) holds m3's ticks and releases: 4 attempts and 4 release versions more, one of each twice, because the copy's state (C4) also holds the T4 tick it was copied with. The check found 0 differences over 78 runs and 2,810 metric values.

**Found on the way, and fixed**:
- **m1's and m2's ticks had applied no history rule** (above, part B).
- **A listing of the bucket can hang.** The listing that ends a copy of a state stood still for three minutes with its connection open. The copy itself was complete. It is the second hang of a gcloud command on 2026-12-22 (the first was the download of m2's serving form), and neither is explained. Listings and downloads now have a time limit of 120 s a try and up to 3 more tries (`infra/operate.sh`).
- **`make test-fast` runs in parts side by side**: 46.6 s when it was built and 55.0 s at m3's close, against a target of one minute; it took over two minutes.

**What m4 needs** (it starts on the user's task; it changes no code of the tick, `docs/mlops_v2.md` §12.6 and §15):

- **A second proposal of `infra/setup.sh`** for the alert policies, read by the advisor and run by the user: one policy each for `release_degraded`, `publish_refused`, `tick_cost` and `score_source_flag`, and one on a failed pipeline run's own ERROR entry, which needs no line of the task. The policies of `step_failed`, `input_check_failed`, `quality_alert` and `prediction_set_load_failed` exist since stage 3 and match the field `hmrec_alert` alone, so they see v2's lines too.
- **The nine drills**, each on a state of its own (`states/s6m4-drill-<n>`), from the final images of m3. Their states, their failure points and their two options are built and held by tests (`docs/mlops_v2.md` §15).
- **Drill 9 in two forms** (the user's word of 2026-12-22): (a) R12's vectors come from another checkpoint than the release names, and the trace refuses the release; (b) every record names the wrong checkpoint consistently, the trace passes, and the signals and the alert line `score_source_flag` must catch it.
- **Drill 9b must look for R12's own signals** (`item_cosine:r12`, `neighbour_overlap:r12`, `update_loss:r12`, `psi:seq_dot`): on a copy of the smoke's state `psi:icf_pair_score` is flagged in every K tick (above), so a `score_source_flag` line alone proves nothing. With its policy in place, every such K tick opens an incident.
- **Drill 8 reports which of three traces appeared** after a task was killed at its limit: its own alert line, its own failed record, the run's ERROR entry.
- **Drill 5 reports the request rate it reached.** The check now sends one request a question and reached 0.80 a second against the live service, about 48 a poll period (derived). It can name the drill's service, and that service needs no new grant: both bindings of the service's account cover the drill states' names (`docs/mlops_v2.md` §15).
- **A plan of its own**, against its cap of 4 USD computed: drills 8, 9a and 9b were not estimated.
- **No label**: the door refuses m4 and every drill state, so drills 2, 3, 4, 6 and 9 start from copies made after the K tick's close half.

**Not done, or not certain**:
- **That the monitoring catches a broken update is not shown.** The limits exist and the path of a flag works, but the one flag came from who the smoke's customers are. m4's drill 9 is the first real test.
- **The degraded path, and the traces of a stopped task, have run only in tests.** m4's drills 2 and 8 are their first runs in the cloud.
- **`c3-samples` was timed at full size once**, by one job; its limit leaves three times that.
- **What R12's noise does was measured on one week** (V4), with one model made again and every other held.
- **Why two gcloud commands stood still on 2026-12-22** is not explained; they now have a time limit.
- **Limits calibrated on full-customer weeks** are designed and not built: the pipeline has two such weeks, and the rule needs eight.

### 10.5 v2-s6-m4: the alert policies, the nine drills, the lists

m4 made nine things go wrong on purpose and looked at what the tick, the release checks, the service and the alerts do about them. Phase 1 was approved on 2026-12-23 with five answers and four corrections, made before any row ran (`docs/decisions.md`, "v2-s6-m4: phase 1 approved"). **m4 changed no code of the tick**: every pipeline run and every command of the tick ran from m3's final images (`image-v2-s6-m3-2`, `44fdb3e`). Two jobs of drill 9b, the scan and the agreement, ran from an image of m4's own (`image-v2-s6-m4-1`, `49bface`). No label set was read, nothing was deleted, and the live service was touched only by its check.

**The alert policies.** Ten exist, each with the one email channel (`results/v2_s6_m4/policies_2026-12-23.csv`): the five of v1's stage 3, and five new ones, for `release_degraded`, `publish_refused`, `tick_cost`, `score_source_flag` and a failed pipeline run. The user ran `infra/setup.sh` twice. The first run made four of the five; the API refused the fifth, because its condition's name had 116 characters and Cloud Monitoring takes at most 100. The script now gives that condition a short name and measures both names of a policy before it calls the API (`docs/decisions.md`, "v2-s6-m4: infra/setup.sh stopped at its tenth policy").

**The drills.** Each ran in a state of its own, and its rows were committed before its run (`configs/v2/drills.yaml`; `docs/mlops_v2.md` §15). **Every drill passed every one of its rows**, drill 5 on its third try and drill 2's second form on its second. Drills 2, 3, 4, 6, 7 and 9 ran on copies of m3's smoke (68,984 customers), drills 1 and 8 in buyers mode on T4, drill 5 on a copy of the pipeline's state with its two releases for 1,371,980 customers.

**Table 16: the drills** (`acceptance_<state>.csv`). "Rows" are the judged rows that passed; a reported row has no rule.

| Drill | Provoked | Expected | Seen | Rows |
|---|---|---|---|---|
| 1 | The new week's purchases are cut after its second day | `c1-ingest` refuses the week and keeps nothing; the next run continues the attempt with the real inputs | 81,887 purchase lines, 0.306 of the four weeks' mean, and none on the last day: refused, nothing kept. The second run wrote the smoke's file and was cancelled, as planned | 7 of 7; 1 reported |
| 2 | DCNv2's training fails at its start | A degraded release: LightGBM alone for every customer, published, and named as such by the service | 14 checks passed, the one of the ranker with the lock's alternative; all five shards serve the LightGBM arm's lists, 15 files equal to the smoke's; the service answered `lightgbm` to all 105 questions | 9 of 9 |
| 2, second form | One shard's DCNv2 fails after its scores | The same: never half a blend | Four shards had a finished blend and none of it was served: all five serve the LightGBM arm's lists, 15 files equal to the smoke's; 14 checks passed; the service answered `lightgbm` to all 105 questions | 9 of 9 |
| 3 | One customer's served list has 11 articles | The check `rows` refuses the release and the pointer stays | Refused by `rows` alone; the pointer unchanged byte for byte; the next run would open attempt 2 | 8 of 8 |
| 4 | One shard was scored with last week's pre-ranker | The check `models` refuses the release | Refused by `models` alone ("S03's panel") | 8 of 8 |
| 5 | The pointer goes back to T4's release and forward to K's while questions go on | No question fails, every answer is the named release's list, the service follows within 120 s | 485 of 485 answers right; followed after 42.2 and 44.5 s | 11 of 11; 3 reported |
| 6 | One channel's recall is low for the third week in a row (a made-up history) | One `quality_alert` line, and nothing else raised | 20.0% below the history's mean; one line; the 19 other labelled signals quiet | 7 of 7 |
| 7 | K's release is withdrawn | The two chains are made again from T4's release and equal the withdrawn ones | 19 of 19 tensors of R6 and 18 of 18 of R12 equal | 8 of 8 |
| 8 | A task is killed at a time limit of 3 minutes | The run fails and alerts; the next run does only what is missing | All three traces of the kill; 8 finished tasks skipped; 180 files equal stage 5 m0's | 6 of 6; 2 reported |
| 9a | One shard's R12 vectors name another checkpoint than the release | The check `trace` refuses the release | Refused by `trace` alone ("S03's table", "S03's wide table") | 8 of 8 |
| 9b | Every record names an R12 checkpoint that is four weekly updates old | Every check passes, the release is published, and a signal of R12 is flagged | All 14 checks passed, the trace with them, and the release was published. `item_cosine:r12` (0.9791) and `neighbour_overlap:r12` (0.8545) were flagged, at exactly the scan's values | 7 of 7; 1 reported |
| the check of `tick_cost` | Two made-up tries of killed tasks | One `tick_cost` line; the release is published all the same | 1.9860 USD by the tick's own count, against a worst case of 1.4488; published | 4 of 4 |

**What each drill showed**

- **Drills 3, 4 and 9a: three wrong releases, each refused by the one check that is made for it.** The other twelve checks passed each time. The pointer stayed byte for byte, no manifest was written, 431 objects of the state were untouched, and the attempt was closed, so the next run opens attempt 2 from nothing. Each refusal wrote `publish_refused` and then `step_failed`.
- **Drill 6: a signal that is low for the third week in a row alerts, once.** All 20 labelled values are the smoke's, and no label was read: the task found the week's values committed.
- **The check of `tick_cost`**: a cost is reported and stops nothing. The release was published with its 14 checks passed.
- **Drill 7: the chains recover from a withdrawn week.** After the withdrawal the pointer named T4's release, `guard` opened attempt 2, and `tick-chains` updated both chains again from the checkpoints of T4's release. The remade models equal the withdrawn ones in every tensor, in every one of 76,222 ordered R6 lists, and in both dot products over 22,866,600 pairs. The files differ in their metadata only, the training's measured seconds. The 46 files of the withdrawn release are unchanged. T4's purchases were read as update rows, recorded first.
- **Drill 5: every part switches at once, and no request fails.** The service started on a state without a pointer. It wrote its line, answered 503 to all 24 questions, and answered 200 from 9.1 s after the pointer was written. Then the pointer went back to T4's release and forward to K's while questions went on: **all 485 were answered with HTTP 200 and with the list of the release the answer named.** The service followed the two moves after 42.2 and 44.5 s. The plan was at most 79.6 s (its poll period of 60 s and one load), the limit 120 s. The series reached 0.57 questions a second, about 34 a poll period (derived). `guard` answered "nothing to do" before, between and after the moves: a rollback does not change which week comes next. The service used at most 0.20 of its memory in this try and 0.33 in the second.
  - **It took three tries, twice because of the drill's own set-up.** In the first, 2 of 452 questions never left the laptop, whose connection failed, and the row counts every question. The tool now asks an unsent question again and counts it: 9 times in the third try, while the platform's log and the service's own hold exactly 485 requests, none failed. In the second, all 355 answers were right, but its first line came 48 s after the first try's incident had closed, and Cloud Monitoring opened that incident again, so the try had none of its own. The third waited until no such incident had been open for ten minutes. In the first two tries the service followed after 18.6 and 15.4 s, and after 26.8 and 5.4 s.
  - The third try's second move came 9 minutes after its first, not directly: the agent's helper script had misread the first job's id. The questions went on meanwhile.
- **Drill 1: a week that arrives cut short is stopped at the door.** The new week held 81,887 purchase lines, 0.306 of the four weeks' mean, and none on its last day. `c1-ingest` refused it, kept no object of the week and wrote `input_check_failed` and `step_failed`; with the run's own entry three incidents opened, 19 to 26 s after the lines. With the real inputs the next run continued attempt 1 and wrote the smoke's file (31,548,013 rows, the same sha256). It was then cancelled, as planned. The cancellation met two chain tasks whose programs had not started: they wrote nothing, so a task that is stopped before it starts leaves only the platform's own record.
- **Drill 8: a task killed at its time limit leaves traces, and the next run picks up behind it.** `o3-lgb` got a limit of 3 minutes and was cancelled after 197 s. **All three traces were there**: its own alert line, its own failed record (`killed`, 196.6 s), and the run's ERROR entry 2 min 20 s later, whose incident opened 13 s after it. In m2 a killed task had left nothing of its own (§10.3); the code that writes on the platform's stop signal is m3's, and this is its first run in the cloud. The second run skipped the 8 finished tasks by their records, did every other unit once and published the rehearsal release with its 12 checks passed. Its 180 files that a CPU computed equal stage 5 m0's T4 by sha256. DCNv2's scores are never bit-equal: none of 14 files is, 10 of the 14 files of its own Top-12 are, and all 14 of the blend's are.
- **Drill 2: without DCNv2 every customer still gets a list.** `o4-dcn` was told to fail at its first step. The LightGBM arm trained, `o4-ready` let the five shards go on, and every shard wrote the LightGBM arm's lists: its 15 files equal the smoke's LightGBM arm by sha256. The release says `degraded` and names the LightGBM arm. It passed its 14 checks, the one of the ranker with the lock's alternative, and the drill service on it answered `ranker: lightgbm` to all 105 questions. The run itself ended FAILED, as the design says, 17 s after the release was published. So a degraded release sends two emails, one for the release and one for the run, and the run is not resumed: `guard`, asked on the state's records afterwards, answers "nothing to do" (`drill_preview.csv`; `docs/mlops_v2.md` §12.7).
- **Drill 2's second form: one shard fails after DCNv2 trained.** `o6-dcn` of S03 failed after it had scored its panel, before it wrote a list. That shard then has no blend, and one release may not serve two rankers: `o7-decide` answered `lightgbm`, and the release was published as degraded with its 14 checks passed. **Four shards had a finished blend, and none of it was served**: all five serve the LightGBM arm's lists, 15 files equal to the smoke's by sha256, and the drill service answered `ranker: lightgbm` to all 105 questions. The run ended FAILED, 16 s after the release was published.
  - **It took two tries, because of the drill's own set-up.** The first copy had left out S03's LightGBM order, which `o5-shard` had written before the copy was made. `o7-decide` answered `stop`, nothing was published, and the pointer stayed at T4's release: its answer for a shard without a LightGBM list, seen in m1 when an `o5-shard` had failed (§10.2).
- **Drill 9b: a stale checkpoint that every record names.** The copied close half claimed the checkpoint chosen by the scan as the update of T4, in all of its records. The trace compares records with records, so it passed; all 14 checks did, and the release was published, a rehearsal like the smoke's. **Only the monitoring told it.** `item_cosine:r12` read 0.9791 (its limit 0.9824) and `neighbour_overlap:r12` 0.8545 (its limit 0.8796), exactly the scan's values. Each wrote its line, and the incident opened 22 s later. R12's two other signals stayed inside their limits: `update_loss:r12` because the record keeps the true update's loss (`docs/mlops_v2.md` §15.4), `psi:seq_dot` at 0.0539 against a limit of 0.1. The pre-ranker and S2-f1 equal the smoke's by sha256, because no training input had changed. **Nearly every list was another one**: of K's 68,984 customers, 99.34% got another Top-12 from the LightGBM arm, 99.87% from DCNv2 and 99.70% from the blend, with 10.3, 10.0 and 10.2 of 12 articles in common on average. In m3 a second training of the same week had changed no list of the LightGBM arm or the blend (§10.4). What the change does to the quality is not known, because K has no labels.
  - The shares are derived. The job's table (`stale_agreement.csv`) and the drill's reported row count 137,968 customers, because the tool also read T4's lists, which lie in the same folder and which the copy holds unchanged (14 files an arm, equal to the smoke's by md5). Without those 68,984 customers, 68,529, 68,891 and 68,776 of 68,984 lists changed. The tool now reads the shards only.

**The scan of drill 9b** (Table 17; `stale_scan.csv`; one job of m4's own image, no label). It asks how old a checkpoint must be before the two signals of an update see it: for each kept checkpoint older than the update of T4, the values the K tick would record if that checkpoint stood in the update's place. In brackets, how many standard deviations of the history a value lies beyond its limit. Row 0 is the control, the smoke's own update: all four values are what the smoke's K tick recorded.

**Table 17: what the signals read for an old checkpoint**

| Updates behind | The checkpoint predicts | `item_cosine:r12` | `neighbour_overlap:r12` | `item_cosine:r6` | `neighbour_overlap:r6` |
|---|---|---|---|---|---|
| 0 | K | 0.9965 | 0.9387 | 0.9834 | 0.7837 |
| 1 | T4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2 | T3 | 0.9960 | 0.9317 | 0.9799 | 0.7434 |
| 3 | T2 | 0.9897 | 0.8932 | 0.9635 **(2.7)** | 0.6515 **(2.4)** |
| 4 | T1 **(chosen)** | 0.9791 **(1.0)** | 0.8545 **(1.9)** | 0.9400 **(8.9)** | 0.5815 **(5.1)** |
| 5 | V4 | 0.9645 **(5.4)** | 0.8254 **(4.1)** | 0.9125 **(16.1)** | 0.5218 **(7.4)** |
| 6 | V3 | 0.9483 **(10.3)** | 0.8026 **(5.8)** | 0.8913 **(21.7)** | 0.4876 **(8.8)** |
| 7 | V2 | 0.9438 **(11.6)** | 0.7928 **(6.5)** | 0.8836 **(23.7)** | 0.4749 **(9.3)** |
| 8 | V1 | 0.9356 **(14.1)** | 0.7845 **(7.1)** | 0.8748 **(26.1)** | 0.4595 **(9.9)** |
| 9 | F4 | 0.9235 **(17.8)** | 0.7738 **(7.9)** | 0.8590 **(30.3)** | 0.4498 **(10.2)** |
| 10 | F3 | 0.9121 **(21.2)** | 0.7651 **(8.6)** | 0.8520 **(32.1)** | 0.4438 **(10.5)** |
| 11 | F2 | 0.9004 **(24.7)** | 0.7580 **(9.1)** | 0.8403 **(35.2)** | 0.4425 **(10.5)** |
| 12 | F1 | 0.8765 **(32.0)** | 0.7475 **(9.9)** | 0.8269 **(38.7)** | 0.4407 **(10.6)** |
| 13 | D4 | 0.8532 **(39.0)** | 0.7427 **(10.3)** | 0.8142 **(42.0)** | 0.4407 **(10.6)** |
| 14 | D3 | 0.8407 **(42.7)** | 0.7407 **(10.4)** | 0.7963 **(46.8)** | 0.4423 **(10.5)** |
| 15 | D2 | 0.8173 **(49.8)** | 0.7323 **(11.0)** | 0.7871 **(49.2)** | 0.4381 **(10.7)** |
| 16 | D1 | 0.7767 **(62.1)** | 0.7093 **(12.8)** | 0.7874 **(49.1)** | 0.4336 **(10.9)** |

- **R12's two signals see a checkpoint from four weekly updates back on.** The limits: a flag below 0.9824 (`item_cosine:r12`) or below 0.8796 (`neighbour_overlap:r12`). Two and three updates behind, both values lie inside.
- **One update behind is the parent itself**, and both read exactly 1. The limits have a lower side only, so a file that is the parent's own passes.
- **R6's two signals see it one week earlier**, from three updates back on: R6 moves more from week to week.
- **The committed rule chose the checkpoint that predicts T1**, the least stale one with a signal a standard deviation or more beyond its limit.

**The alert lines and their incidents** (Table 18; `alerts_<state>.csv`). All nine kinds were provoked, and each opened its policy's incident at least once. The tenth policy watches the executions of v1's Cloud Run job, which no drill runs.

**Table 18: every kind of alert, provoked**

| Kind | Lines | Incidents opened | Seconds from the line to its incident | Where (UTC) |
|---|---|---|---|---|
| `step_failed` | 8 | 3 | 52, 26, 33 | 3 09:35:08; 4 09:43:18 (into an open incident); 9a 09:53:17 (into an open incident); 8 10:23:11 (into an open incident); 1 11:13:12; 2 11:34:46 (into an open incident); 2, second form, first try 12:59:47; 2, second form 13:32:13 (into an open incident) |
| `input_check_failed` | 1 | 1 | 26 | 1 11:13:12 |
| `quality_alert` | 1 | 1 | 13 | 6 09:33:52 |
| `release_degraded` | 2 | 2 | 25, 27 | 2 11:58:01; 2, second form 13:34:30 |
| `publish_refused` | 3 | 3 | 52, 10, 15 | 3 09:35:08; 4 09:43:18; 9a 09:53:17 |
| `tick_cost` | 1 | 1 | 22 | the check of `tick_cost` 09:56:37 |
| `score_source_flag` | 9 | 7 | 19, 34, 23, 31, 29, 22, 47 | 3 09:34:58; 4 09:43:07; 9a 09:53:09; the check of `tick_cost` 09:56:44; 2 11:57:44; 9b 12:44:26; 9b 12:44:26 (into an open incident); 9b 12:44:26 (into an open incident); 2, second form 13:34:10 |
| `prediction_set_load_failed` | 3 | 2 | 20, 14 | 5, first try 09:42:54; 5, second try 10:18:47 (its closed incident opened again); 5, third try 11:05:15 |
| a failed run (the run's own entry) | 5 | 5 | 13, 19, 20, 29, 27 | 8 10:25:31; 1 11:13:19; 2 11:58:18; 2, second form, first try 13:01:01; 2, second form 13:34:45 |
| **all** | **33** | **25** | 10 to 52 | |

- **More emails than incidents can have arrived.** A further line while its incident is open opens no second one, and may send another email, at most one in 5 minutes ([Google's page on the alerts of log policies](https://docs.cloud.google.com/monitoring/alerts/log-based-incidents)). **The user checked the alert emails against the 25 incidents, policy by policy** (their word of 2026-12-24): emails of all nine policies arrived, and the counts are in order.
- The policies of m4 tell runs apart; the older ones take only the note from a line, so they hold one incident for all runs of a half hour.

**Made again, resumed, superseded.** Drill 5 was made three times (above), and drill 2's second form twice: its first copy had left out one folder that `o7-decide` asks for (above). Every other drill passed on its first name. No run was resumed for a reason outside a drill, and no attempt was superseded.

**The labels**: none was read, and stage 6's door stayed shut. T4's purchases were read twice, by the two chain updates of drill 7, each recorded first.

**The live service** ran through m4 untouched. Before the first drill and after the last one its pointer has the same sha256 and its health route gives the same answer (`live_service.csv`). Its check ran once, after the drills: 105 questions, none failed (`service_check.csv`). 100 known customers got their list from the release's serving form and 5 unknown ids the fallback list, all from the blend. The first answer took 12.9 s, the others came at 0.85 a second.

**Table 19: the plan against what ran** (`job_plan.csv`, `time_plan.csv`, `jobs.csv`; computed, start to end, with a run's fee of 0.03 USD). The planned minutes from start to finish hold the copies and the reading of the evidence; the actual ones run from a drill's first job to its last one's end, waits included (derived).

| Drill | Jobs and runs, planned | actual | Job-minutes, planned | actual | Planned, USD (realistic / worst) | Computed, USD | From creation, USD | Minutes start to finish, planned | first job created to last ended |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 1 | 1 | 2 | 1 | 0.0261 / 0.0391 | 0.0133 | 0.1585 | 9 | 12 |
| 4 | 1 | 1 | 2 | 1 | 0.0261 / 0.0391 | 0.0130 | 0.0350 | 9 | 3 |
| 9a | 1 | 1 | 2 | 1 | 0.0261 / 0.0391 | 0.0133 | 0.0156 | 9 | 1 |
| the check of `tick_cost` | 1 | 1 | 2 | 2 | 0.0261 / 0.0391 | 0.0198 | 0.0374 | 9 | 3 |
| 6 | 1 | 1 | 2 | 1 | 0.0261 / 0.0391 | 0.0130 | 0.0213 | 9 | 2 |
| 7 | 6 + 1 | 6 + 1 | 8 | 8 | 0.1400 / 0.1950 | 0.1425 | 0.2536 | 21 | 16 |
| 5 (three tries) | 2 | 6 | 5 | 8 | 0.0652 / 0.0978 | 0.1050 | 0.1789 | 24 | 97 |
| 1 | 8 + 2 | 7 + 2 | 5 | 3 | 0.1289 / 0.1633 | 0.0948 | 0.1515 | 19 | 12 |
| 8 | 27 + 2 | 27 + 2 | 47 | 45 | 0.6823 / 0.9934 | 0.6618 | 1.1750 | 69 | 70 |
| 2 | 18 + 1 | 18 + 1 | 37 | 34 | 0.5086 / 0.7478 | 0.4710 | 0.8234 | 46 | 31 |
| 9b | 25 + 1 | 25 + 1 | 53 | 51 | 0.7342 / 1.1580 | 0.7054 | 1.2291 | 55 | 44 |
| 2, second form (two tries) | 15 + 1 | 29 + 2 | 5 | 7 | 0.0969 / 0.1304 | 0.1477 | 0.5520 | 31 | 44 |
| **m4** | **106 + 8** | **123 + 9** | **170** | **161** | **2.4866 / 3.6812** | **2.4005** | **4.6312** | **320** | **252** |

m4 cost 2.4005 USD of its cap of 6, 0.97 of the realistic plan and 0.65 of the worst case (derived). Three tries did not pass, the first two of drill 5 and the first of drill 2's second form; they cost 0.1459 USD together (derived), and only these two drills went over their own worst case. Drill 3's twelve minutes are one job's wait of 668 s for a machine.

**Table 20: the pipeline runs of the drills** (`runs.csv`, `jobs.csv`; all from m3's final images; every other job of m4 is a job of its own)

| Drill | Run | Id | How it ended | From start to end | Tasks | USD, with the fee |
|---|---|---|---|---|---|---|
| 7 | chains | `1943454490778664960` | SUCCEEDED | 7.3 min | 4 tasks | 0.1032 |
| 8 | run-1 | `3121145793336049664` | FAILED | 15.3 min | 11 tasks | 0.2094 |
| 8 | run-2 | `2403051381981184` | SUCCEEDED | 41.4 min | 15 tasks | 0.3868 |
| 1 | run-1 | `6788201789922476032` | FAILED | 1.5 min | 2 tasks | 0.0307 |
| 1 | run-2 | `3772478889444507648` | CANCELLED | 5.2 min | 5 tasks | 0.0641 |
| 2 | run-1 | `7679351566188412928` | FAILED | 30.8 min | 18 tasks | 0.4710 |
| 9b | run-1 | `8959499760268476416` | SUCCEEDED | 40.3 min | 23 tasks | 0.6724 |
| 2, second form, first try | run-1 | `7250383701681373184` | FAILED | 10.0 min | 14 tasks | 0.0675 |
| 2, second form | run-1 | `9060830751884312576` | FAILED | 14.3 min | 15 tasks | 0.0801 |

**What the drills wrote** (41 folders below `states/s6m4-drill-`, `bucket_states.csv`): 8,190 objects, 47.46 GiB, against 44.84 planned; about 0.95 USD a month at rest. What the judges read of them is in the repository, unchanged: `results/v2_s6_m4/state_records/<state>/` holds each state's tables, its task records and failed tries, its pointer, and each release's `manifest.json`, `refused.json` or `withdrawn.json` (1,954 files). There are the 19 of 19 and 18 of 18 tensors, the 76,222 lists and the 22,866,600 pairs of drill 7 (`s6m4-drill-7/results/acceptance_remade-chains.csv`), the checks of every drill's release (`release_checks.csv`) and drill 9b's signals (`monitoring.csv`). Nothing was left out for the publication rules. Every judge, run again on these copies, gives the verdicts of its committed table.

**The lists** (measured on 2026-12-23; nothing was deleted):

- **Every state** (`bucket_states.csv`): 98 folders, 676.42 GiB, about 13.53 USD a month, each with what it is, what reads it, and what is lost with it.
- **A proposed keep set** (`keep_set.csv`, Table 21): 12.84 GiB, about 0.26 USD a month.
- **What a rollback reads** (`rollback_files.csv`): every file that the manifests of the pipeline's two releases name is in the bucket and in the keep set.
- **The images** (`registry_images.csv`): 120 (60 of the pipeline, 50 of its GPU build, 7 of v2's service, 3 of v1's). A committed record names 85 of them, two more run v1's job and v1's service now, and no record names the other 33.
- **The rest** (`cloud_resources.csv`): 29 rows. Three Cloud Run services (v1's, v2's and the drill service, none with a minimum instance), v1's weekly job and its paused scheduler job, the ten alert policies, and 14 BigQuery tables over files of the v2 bucket. No schedule of a pipeline exists.

**Table 21: the proposed keep set**

| Purpose | Folder | Objects | GiB | USD a month |
|---|---|---|---|---|
| what the live service reads | `states/s6m2-pipeline` | 540 | 0.291 | 0.0058 |
| what a rollback's check reads | `states/s6m2-pipeline-20200916-a1` | 618 | 0.062 | 0.0012 |
| what a next tick would start from | `states/s6m2-pipeline-20200923-a1` | 2,342 | 4.946 | 0.0989 |
| what a next tick would start from | `states/s6m2-pipeline-boot` | 110 | 3.551 | 0.0710 |
| the frozen predictions of T | `states/s5m0-test` | 585 | 0.042 | 0.0008 |
| what the two Kaggle files were made from | `states/s5m2-kaggle` | 982 | 1.025 | 0.0205 |
| the inputs | `inputs` | 39 | 2.365 | 0.0473 |
| m4's addition: what closes a door to T's labels | `states/s5m1-eval` | 8 | 0.000 | 0.0000 |
| m4's addition: what closes a door to T's labels | `states/s5m3-depth` | 169 | 0.000 | 0.0000 |
| m4's addition: the models the three locks name | `states/s2m0-recall` | 8 | 0.131 | 0.0026 |
| m4's addition: the models the three locks name | `states/s3m1-search` | 13 | 0.001 | 0.0000 |
| m4's addition: the models the three locks name | `states/s4m1-lgb` | 13 | 0.014 | 0.0003 |
| m4's addition: the models the three locks name | `states/s4m2-dcn` | 79 | 0.413 | 0.0083 |
| **in the set** | | **5,506** | **12.84** | **0.26** |
| K's 18 shards | `states/s6m2-pipeline-20200923-a1` | 3,617 | 78.366 | 1.5673 |

**The MLflow view leaves the drills out**: it reads the pipeline states that `configs/v2/tick.yaml` names, and a drill's attempts and releases are records of a drill, not of the pipeline (`docs/mlops_v2.md` §16.1). `make mlflow-check` found 0 differences over 78 runs and 2,810 metric values, the numbers of the end of m3.

**Found on the way:**

- **An upload from the laptop can stand still.** Twice gcloud's upload stopped with its worker process and its parent waiting for each other. A drill's file is now written by one process and one thread, with a time limit by its size and up to 3 more tries.
- **`infra/operate.sh v2-log-entries` had ignored the span it was given** and returned the oldest 20 entries. It was corrected before the first drill's lines were read.
- **A network error on the laptop ended two commands early.** The copies and uploads of a drill go on with what is missing, and an unsent question is asked again.
- **The upload times in the list of images were the laptop's local time**, which is what gcloud prints unless it is told. The command now asks for UTC, and the reader refuses a time that is not marked as UTC. The column `created_utc` of m2's `registry_images.csv` holds local time, 11 hours ahead; the table is a record and stays as it is.
- **A cancelled run tells nobody**: one entry with the severity INFO, and no policy reacts (drill 1).

**Not done, or not certain:**

- **The bill of stage 6's days** was read once, after v2-s6-m5 (the user's decision of 2026-12-24; §9, Table 7).
- **Why an upload stood still** is known only as far as gcloud's two processes waited for each other. m3's hang of a download (2026-12-22) may have been the same; that is not shown.

**What follows from it.** On 2026-12-24 the advisor accepted m4's phase 2 as reported, after computing this section's numbers again from the tables. The user then decided that the two checks of `docs/mlops_v2.md` §16.2 are built now, as a small milestone of their own, **v2-s6-m5** (§10.7), before stage 6 closes. The second finding, the cancelled run that tells nobody, stays a stated limit.

### 10.6 Stage 6 closed

This section was written at the end of v2-s6-m4 and brought up to date with **v2-s6-m5** (§10.7), which built the two checks that m4's first finding had asked for (the user's decision of 2026-12-24). The bill of stage 6's days was read once, after m5, on 2026-12-25 (§9, Table 7).

Stage 6 ran from 2026-12-17 to 2026-12-24, the day of m5's last job. It turned the locked system into a weekly pipeline on Vertex AI Pipelines, ran it for every customer of two weeks, published both weeks as releases that a service answers from, and showed with ten drills what happens when a part fails. Nothing of the system changed: the three locks, the features and every model setting are stage 5's. One runtime setting did, by the user's decision: from m3's images on, R12's weekly update runs under torch's deterministic algorithms, so that two trainings of a week are equal (§10.4).

**Table 22: what each milestone showed**

| Milestone | What it showed |
|---|---|
| v2-s6-m0 (§10.1) | The design, with its rules fixed before any tick. The orchestrator's trial held all 12 points: custom jobs with named machines, a loop, a condition, a failure, a resume, a schedule, the logs, the costs, the quotas, the roles |
| v2-s6-m1 (§10.2) | The tick as a pipeline, in buyers mode on T4: 17 of 17 items equal stage 5's by sha256, the AP@12 sums by a relative difference of 0.0. A failure injected inside the longest task was resumed without computing a finished step again |
| v2-s6-m2 (§10.3) | Two ticks for all 1,371,980 customers, T4 and K, started by the scheduler; two published releases; the service of v2 answers from the later one. A full-customer tick costs 4.14 USD and takes 2 h 9 min. The K tick was cancelled at a time limit and finished by one resume |
| v2-s6-m3 (§10.4) | The slow task fixed (79 GB moved in 421 s instead of an hour), the rankers' score sources monitored with limits fixed before the smoke, and R12's update made repeatable: a second training of the same week changed no list of 68,984 customers |
| v2-s6-m4 (§10.5) | Ten alert policies, and nine drills that passed every committed row: a wrong release is refused, a missing arm is replaced for everyone, a killed task is resumed, a rollback fails no request, a withdrawn week's chains come back equal. One limit found: a stale checkpoint is seen only from four weekly updates back on |
| v2-s6-m5 (§10.7) | That limit closed: a chain's checkpoint is asked for the week it was trained on, wherever a task opens it. m3's smoke from its images came out equal in every tensor of both updates and in every file that a CPU makes. Drill 10 stopped a tick whose checkpoint was one update behind, which no signal sees |

**Table 23: plan against actual, by milestone** (each milestone's `job_plan.csv`, written before its first job, and `jobs.csv`; computed, not the bill). Job-minutes are jobs × minutes a job in the plan, and the jobs' run times in the actual (derived).

| Milestone | Jobs | Runs | Job-minutes, planned | Job-minutes, actual | Planned USD, realistic – worst | Actual USD | Against realistic | Cap, USD | From creation, USD | CPU s / GPU s | Wall clock |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v2-s6-m0 | 30 | 5 | 39.0 | 14.1 | 0.6052–1.1205 | 0.3336 | 0.55 | 1.5 | 1.1496 | 834 / 10 | 5.68 h (12-17 to 12-17) |
| v2-s6-m1 | 57 | 7 | 91.5 | 68.5 | 1.3289–1.9335 | 1.1176 | 0.84 | 3 | 2.5183 | 3,181 / 927 | 7.12 h (12-18 to 12-18) |
| v2-s6-m2 | 179 | 6 | 892.0 | 871.3 | 11.9557–17.8585 | 11.7094 | 0.98 | 16 | 17.1503 | 41,805 / 10,476 | 82.30 h (12-18 to 12-22) |
| v2-s6-m3 | 89 | 3 | 313.9 | 286.1 | 4.2540–6.6610 | 3.8829 | 0.91 | 9 | 6.0179 | 13,237 / 3,927 | 5.13 h (12-22 to 12-22) |
| v2-s6-m4 | 123 | 9 | 170.1 | 161.0 | 2.4866–3.6812 | 2.4005 | 0.97 | 6 | 4.6312 | 7,725 / 1,936 | 4.20 h (12-23 to 12-23) |
| v2-s6-m5 | 55 | 3 | 117.0 | 111.7 | 1.6425–2.4188 | 1.5755 | 0.96 | 4 | 2.7603 | 4,912 / 1,792 | 2.01 h (12-24 to 12-24) |
| **stage 6** | **533** | **33** | **1,623.5** | **1,512.7** | **22.2729–33.6735** | **21.0196** | **0.94** | **26** | **34.2277** | 71,694 / 19,068 | |

Stage 6 cost 21.0196 USD computed, 0.81 of its cap of 26. m2, which ran the two ticks for every customer, is 56% of it (both derived). No milestone passed its realistic plan. The bill of the same days, with the storage, the images and the operations that no computed cost holds, is 27.04 USD at its rate (§9, Table 7).

**Table 24: every property, and where it was shown.** "Every customer" is a tick or a release for 1,371,980 customers (`states/s6m2-pipeline`), made by m2's code. "The smoke" is m2's, m3's or m5's code on the 68,984 buyers of T4 in 5 shards, the full-customer path at small size; a drill runs on a copy of m3's, drill 10 on a copy of m5's. "Buyers mode" is one shard with T4's buyers.

| Property | Every customer | The smoke, or a drill on its copy | Buyers mode | A test only |
|---|---|---|---|---|
| A tick runs from its schedule to a published release | m2: T4; K (cancelled at a limit, then one resume) | m2's and m3's smoke; m5's, started by hand | m1 (by hand) | |
| Its values equal stage 5's records | m2: `full-t4`, `full-k` | m2's and m3's smoke; m5's equals m3's | m1; drill 8 | |
| The closed week's buyers get the same tables as a buyers-mode rebuild (the check of §7 there) | m2 | m2's and m3's smoke | | |
| A failed task is resumed without computing a finished unit again | m2: the K tick | m2's smoke (one shard's task) | m1, drills 1 and 8 | |
| A tick that stops at its input check keeps nothing of the week | | | drill 1 | |
| An attempt that is given up is never used again (`--supersede`) | | | m1, three times | |
| A task killed at its time limit leaves its traces | m2: killed with the code before the fix, no trace of its own | | drill 8 | |
| `c3-samples` stays within its time limit | m3: timed as a job on the 18 kept shards, not in a tick | m3's smoke | | |
| R12's update is repeatable | | m3: the K week trained twice, and no list changed; drill 7; m5's smoke: every tensor equals m3's, and one list of 68,984 changed, by DCNv2's training (§10.7) | m3: V4, five updates | |
| A release that fails a check is not published | | drills 3, 4 and 9a: `rows`, `models`, `trace` | | the other checks |
| Every check of a release passes, the trace with them | m2: 13 checks (the trace is m3's) | m3's and m5's smoke; drills 2 and 9b, the check of `tick_cost`: 14 checks | drill 8: 12 checks | |
| A chain's checkpoint of another week stops the tick, and no release is made with it | | drill 10: R12's file, by the chain's task and at a shard's start | | a wrong file of R6, a wrong parent, a wrong file of the bootstrap, the check `chains` |
| An update that trained nothing is not committed | | (m5's smoke: every tensor of both updates changed) | | yes, both chains |
| A release without DCNv2 serves LightGBM alone, for everyone | | drill 2 (every shard, and one shard of five) | | |
| Rollback and roll forward while the service answers | drill 5, on a copy of the pipeline's state | | | |
| A withdrawn week, and its chains made again | | drill 7 | | |
| A closed week's labels are read through one door, each read recorded first | m2: the K tick | m2's, m3's and m5's smoke | m1 | the door's refusals |
| The service answers with the lists of the release it names | m2, m3 and m4: the live service | drill 2 (LightGBM alone) | | |
| The rules on last week's labels raise what they should | (not shown: no signal had 4 weeks of history) | drill 6 (a made-up history) | | |
| The score sources' limits flag a wrong source | | drill 9b; m3's and m5's smoke flag `psi:icf_pair_score` because of who their customers are | the limits come from kept buyers-mode weeks | |
| Every kind of alert opens its incident | drill 5 (`prediction_set_load_failed`) | drills 2, 3, 4, 6, 9a, 9b and 10, the check of `tick_cost` | drills 1 and 8 | |
| The retention command | m2: listed for T4's shards, nothing deleted | | | the deletion |
| Closing a week whose release was degraded | | | | yes (gap 3 of `docs/mlops_v2.md` §10) |

**The two full-customer ticks were not run again with m3's or m5's code** (the user's decisions of 2026-12-23 and 2026-12-24). So m3's fixes and m5's checks have been shown on 68,984 customers, and the one fix that depends on size, `c3-samples`, as a job of its own on all 18 shards.

**How the many models are managed as one, and what happens when their versions do not agree** (the user's question of 2026-12-15)

A week is served by five trained parts, the updates of R6 and of R12, the pre-ranker, the LightGBM ranker and DCNv2, and by two fits, R5's factors and R4's neighbour lists. None of them has a "current version" of its own.

1. **The unit is the release.** One tick makes all parts of a week from the same data and the same code. One manifest names them: each model file, the parent of each chain, the training weeks, the locks and configs, the two images and every shard's files, each by sha256. It is written once, after the checks. *Shown*: by every release that stage 6 made (m1's one, m2's four, m3's three, the drills' five, m5's two), and by the three that drills 3, 4 and 9a refused.
2. **The service reads one pointer, and the pointer names a release.** So a switch changes every part at once, forwards or backwards. *Shown*: drill 5, 485 of 485 answers from one release or the other, never a mixture.
3. **A chain starts from a release, not from the newest file.** The parent of an update is the checkpoint of the latest release that is not withdrawn. *Shown*: drill 7, where the chains started again from T4's release and came out equal in every tensor.

**When the versions do not agree:**

| What does not agree | What happens | Shown by |
|---|---|---|
| A shard was scored by another pre-ranker than the release names | The release is refused, the service stays on the release before, a person is told | drill 4, check `models` |
| A shard's features come from another checkpoint than the release names | The same | drill 9a, check `trace` |
| A shard's file does not hold what it should | The same | drill 3, check `rows` |
| Two attempts, or two versions of the code, would mix in one release | `guard` continues an attempt only with the commit and the images that opened it, and the check `one_tick` refuses a mixture | tests only: no drill mixed two |
| DCNv2 is missing, for one shard or for all | The release serves LightGBM alone for every customer, never half of each, and every answer says so | drill 2 (every shard, and one shard of five) |
| Every record agrees, but a chain's checkpoint is an old one, of any age | **From m5's images on, the tick stops.** The file itself names the week it was trained on, and every task that opens it asks (`docs/mlops_v2.md` §8.5) | drill 10, one update behind |
| The same, with the code before m5 | No check sees it, because the records are consistent. The monitoring of the update sees it from four weekly updates back on, and the release is published all the same | drill 9b and its scan |
| An update trained nothing: its model is its parent | The chain's task stops before it commits the checkpoint | tests only |
| An update trained on other rows than the closed week's and saved the right week | **No check sees it.** The counts of its rows and the signals of the update are what is left | not shown |
| A release turns out to be wrong after it was published | It is withdrawn whole, and its week is made again from the release before | drill 7 |

So a disagreement that a record shows, or that a chain's own file shows, does not reach a customer. One that every record and the file itself repeat still can.

**Designed, not built** (`docs/mlops_v2.md` §16.2): a check of the rows that an update trained on against the closed week's; a refusal by `guard` to continue an attempt that read a release withdrawn since; making more than one missed week again; a weekly schedule in production; policies on the service's error rate and latency; the online experiments of v1's design.

**What stage 6 has not shown**

- **Two full-customer ticks with m3's or m5's code**, as said above.
- **Four refusals of m5's checks**: a wrong file of R6, a wrong parent, a wrong file of the bootstrap, and an update that trained nothing. Tests hold them.
- **The close of a degraded week by the next tick**: it needs that week's labels, which m4 did not read. A test holds it.
- **A release refused inside a pipeline run.** Drills 3, 4 and 9a ran the publishing task alone, as a job. Drill 10's refusal happened inside a run, but before any release.
- **A DCNv2 or a machine that fails by itself.** The failures were injected, and the killed task was stopped by its limit.
- **Load.** The questions went one after another over one connection, to one instance; and two instances that see a new pointer at different moments were not tried.
- **A real loss of quality.** Drill 6's history is made up, and K has no labels. How a stale checkpoint shows in the strength of `seq_dot` a week later was not seen either.
- **A year of weeks.** The pipeline has run two. The limits of its monitoring come from 14 kept weeks.
- **The T4's charge.** The costs of this section are computed from run times and list prices. The bill matches them for the machines and the runs' fees, but it has no row for the T4 (§9, Table 7).

**What stage 7 starts from**: the documents, with the reorganisation recorded on 2026-12-14, on the user's task. Open for the user: every deletion, decided once, with the lists and the keep set of §10.7; and an alert for a run that is cancelled, which is a change of `infra/setup.sh`.

### 10.7 v2-s6-m5: a chain's checkpoint is checked by what it says of itself

In m4 a release was published whose R12 checkpoint was four weekly updates old, because every record named that checkpoint (drill 9b, §10.5). The update's signals showed it. For a checkpoint one, two or three updates behind they would have shown nothing. The user decided on 2026-12-24 that the two checks designed for this are built before stage 6 closes. Phase 1 was approved the same day as built (`docs/decisions.md`, 2026-12-24, "v2-s6-m5: phase 1 approved"), and phase 2 ran on the same day. The advisor accepted phase 2 as reported, also on 2026-12-24, after computing this section's numbers again from the tables and the branch's history.

**The two checks** (`docs/mlops_v2.md` §8.5), for both chains, R6 and R12:

1. **The week a file names itself.** A weekly update writes into its checkpoint the week it was trained on. Every task that opens a chain's checkpoint asks the file for that week first, and stops if it is not the week the tick expects. That holds after an update, after a first tick's copy of the bootstrap's file, for the parent that an update starts from, at the start of every shard, and when a finished chain's task is skipped by its record. The release's check `chains` asks both files again, and its row says which week each names.
2. **An update that trains nothing.** After an update every tensor of the new model is compared with its parent's, bit for bit. If all are equal, the task stops before it commits the checkpoint. Otherwise the update's record says how many differ.

A checkpoint that fails one of them **stops the tick, and no release is made with it** (the user's decision 3). It is not a signal that only alerts.

**What m5 changed.** Of the 278 project files that the tick's command can load, 14 differ from m3's final images: 11 changed, 3 new (derived: `git diff` of `44fdb3e` and `0f6f162`, over the imports of `scripts/v2_tick.py`). A task of a tick runs 11 of the 14; the other three hold comparisons that no task runs (`compare.py`, `compare_repeat.py`, `compare_smoke.py`).

| Files (in `src/hmrec/`) | What is different |
|---|---|
| `checkpoint_metadata.py`, new | reads what a checkpoint's file says of itself, without torch |
| `tick_v2/chain_weeks.py`, new | the week each file must name, and the refusal |
| `frozen_candidates/chains.py` | an update's tensors are compared with its parent's before the commit |
| `tick_v2/task.py`, `job.py`, `job_tasks.py`, `steps_torch.py`, `shards_torch.py`, `publish.py` | ask the file wherever one is opened |
| `tick_v2/settings.py`, `eval/s6_close_labels.py` | m5's two states, and stage 6's door for the K tick of m5's smoke |

`configs/v2/tick.yaml` declares m5's two states and nothing else new. No lock, no other frozen config, no kind of alert and nothing of the service changed. Neither did the pipeline: before each run was paid for, its compiled spec was compared with the one m3's K run was made from. Both ticks differ from it in 68 names and 68 image digests, and in nothing else (`spec_differences.csv`).

**The smoke** is m3's smoke again, from m5's images (`image-v2-s6-m5-1`, `0f6f162`), on a state and a bootstrap of its own (`states/s6m5-smoke`): the same 68,984 customers in 5 shards, the T4 tick and then the K tick, each started by hand, both releases rehearsals. The control is m3's smoke. The rows were committed before the first job (`configs/v2/drills_m5.yaml`).

**Table 25: the smoke's judged rows** (`acceptance_s6m5-smoke.csv`, the cloud comparison `state_records/s6m5-smoke/results/acceptance_repeat-smoke.csv`). A row that fails would have stopped m5.

| Row | Rule | Measured | Passed |
|---|---|---|---|
| `runs` | both runs ended `SUCCEEDED`, and none of their tasks failed | T4 in 2,293 s (m3: 2,532), K in 2,621 s (m3: 2,728); no failed task | yes |
| `releases` | both releases are published as rehearsals with every check passed; `chains` names each file's own week; the pointer names the K release | 14 of 14 checks for each. The T4 release: "r6's file names T3, expected T3; r12's file names T3, expected T3". The K release: the same with T4. The pointer names `2020-09-23-a1` | yes |
| `own_weeks` | read again with torch, the four checkpoint files name the weeks that the check said | T3 and T3, T4 and T4: the same | yes |
| `tensors` | both updates on T4 started from m3's parents on m3's rows, and every tensor equals m3's | R12: 201,022 new and 201,022 replayed rows, 18 of 18 tensors equal. R6: 215,083 and 215,083, 19 of 19 | yes |
| `label_reads` | exactly the reads that the user allowed, each recorded before it happened | in the K tick `c2-evaluate` 2, `c3-samples` 1, each chain's task 1 | yes |

**Table 26: what was reported, beside m3's own repeat** (`acceptance_s6m5-smoke.csv`, `folders_s6m5-smoke.csv`). The last column is how much two ticks of the K week by m3's one code already differed (§10.4).

| What | T4: m5 against m3 | K: m5 against m3 | K: m3 against its repeat |
|---|---|---|---|
| The files of the pre-ranker and of S2-f1 (sha256) | 2 of 2 equal | 2 of 2 equal | 2 of 2 equal |
| The LightGBM arm's Top-12 of the 68,984 customers | all identical | all identical | all identical |
| Every other folder that a CPU makes, 34 kinds (sha256) | 91 of 91 equal, 310 files | 106 of 106 equal, 520 files | 106 of 106 equal |
| DCNv2's 31 tensors (C, trained on the T4) | none equal; largest difference 1.7e-6 | none equal; 1.9e-6 | none equal; 1.7e-6 |
| DCNv2's scores, every row | largest difference 5.5e-6 | 7.4e-6 | 5.0e-6 |
| The blend's Top-12 of the 68,984 customers | 68,981 identical; in the other 3, two neighbours changed places | 68,983 identical; the other one has another 12th article | all identical |
| The purchases that the tick read | 31,548,013 rows, the same sha256 | 31,788,324 rows, the same sha256 | not compared |
| The evaluation of T4 (`c2-evaluate`) | – | 67 of 67 values equal | 67 of 67 equal |
| The monitoring rows | 183 of 202 equal; the others are run times, the cost and DCNv2's mean score | 202 of 224 equal; the same, and the share of new articles | 203 of 224 equal; run times, the cost and DCNv2's mean score |
| Tensors that an update changed, by its own record | no update | R12 18 of 18, R6 19 of 19 | not counted by m3's code |
| Alert lines | none | one, `psi:icf_pair_score` at 0.20531303291730746; its incident opened 33 s later | the same line |

**Everything that a CPU makes equals m3's, file by file**, R5's fit included, which was not promised. The 34 kinds of folder are, for every shard: the candidates of the six channels, R6's and R12's vectors, R5's factors, R4's source, the lookups, the pre-ranker's table and panel, the wide table, S2-f1's scores, and the Top-12 of the LightGBM arm alone, of the pre-ranker and of RRF; for each week R5's fit; and for the closed week its candidates, its two tables, its two sets of samples, its panel and its four Top-12s. `folders_s6m5-smoke.csv` names each kind with its task.

**What differs is DCNv2 and what is made from it.** Two trainings on the T4 are not equal bit for bit. m3's own repeat shows that too, with differences of the same size.

**One reported row differs where m3's repeat was equal: the blend's Top-12 of the K week, one customer's 12th article.** The cause is DCNv2's training. The blend has two inputs. S2-f1's scores have the same sha256 in both runs, and DCNv2's differ. This customer's articles in places 12 and 13 lay 1.6e-8 apart in m3's blended score and 3.3e-7 apart in m5's, while the blended score of that part moved by up to 3.1e-6 (derived: the two runs' scores of that part, read on the laptop and blended with the lock's weights). m3's repeat had differences of the same size and met no pair that close. In the T4 week three customers have two neighbours in the other order, for the same reason. The K tick's share of new articles moved with that one list, by one article of 827,808.

**Table 27: the two chain tasks, in seconds, beside m3's** (`jobs.csv` of both milestones; each try's row in `results/tasks/`; `chain_r6.csv`, `chain_r12.csv`). On the T4 tick both tasks copy the bootstrap's file; on the K tick they update it.

| Tick | Task | m3's smoke: the job / the task / the update | m3's repeat | m5's smoke |
|---|---|---|---|---|
| T4, a copy | `c4-chain-r6` | 30 / 35.7 / – | – | 48 / 37.4 / – |
| T4, a copy | `c4-chain-r12` | 33 / 35.4 / – | – | 53 / 41.5 / – |
| K, an update | `c4-chain-r6` | 103 / 106.6 / 29.4 | 113 / 104.5 / 27.9 | 125 / 110.0 / 29.4 |
| K, an update | `c4-chain-r12` | 104 / 81.2 / 37.3 | 88 / 80.8 / 37.2 | 106 / 87.6 / 38.3 |

The job's seconds are the platform's; the task's are its own clock. The platform noted a job's start up to 17 s after the task had begun and its end 6 to 25 s after the task had ended (derived from both records), so the task's clock is the one to compare. Without the update itself, the two tasks of the K tick took 3 to 6 s more than in m3's two K ticks (R6 80.6 s against 77.2 and 76.6; R12 49.3 s against 43.9 and 43.6; derived). By the tasks' log lines, 1 to 5 s of that lie before the training, where the parent's file is read and asked for its week, and about 1 s after it, where the tensors are compared: **from the end of the training to the commit 3 s passed for each chain, and 2 to 3 s in m3's ticks, which compare nothing.** Phase 1's estimate of about a second for the comparison holds. One tick cannot tell the rest from the machine.

**Drill 10: the parent's file under the update's name** (`states/s6m5-drill-10`; rows in `configs/v2/drills_m5.yaml`, committed before the run). It runs on a copy of m5's smoke after the K tick's close half. There, R12's update of T4 was replaced by the file it had started from, the checkpoint that predicts T4, and every record was made to name that file, as in drill 9b. m4's scan had read exactly 1 for both signals of the update on this file, so nothing in m3's images sees it. The run's compiled spec differed from the smoke's K run in 34 names and in the note, and in nothing else (`spec_differences.csv`).

**Table 28: drill 10's rows** (`acceptance_s6m5-drill-10.csv`)

| Row | Rule | Measured | Passed |
|---|---|---|---|
| `stopped` | the run ended `FAILED`; `c4-chain-r12` is its one failed task and `o8-publish` has no job; the failed try's record names r12, the file's week (T3) and the expected week (T4) | `FAILED`; one failed task, `c4-chain-r12`: "r12's checkpoint chains/r12/T4/T4.pt names the week T3, and the tick expects T4: nothing is computed from it" | yes |
| `nothing_published` | nothing lies below `releases/2020-09-23-a1/`, so no manifest and no serving form; the pointer is the copy's object, byte for byte, and names the T4 release | no object; the same pointer, `2020-09-16-a1` | yes |
| `nothing_computed` | no task of the open half has a job, and neither the work state nor the bootstrap holds a new object; every new object of the pipeline state is the record of a try or of a job | six tasks had a job: `guard` and the five of the close half. New objects: 14 job records, 6 rows of tries, 1 start record, 2 failed records | yes |
| `shard_alone` | an `o5-shard` task, run as a job of its own on the same state, fails before its first step, and its record names the same three things | one failed try, after 19.4 s, with the same words | yes |
| `untouched` | every copied object is unchanged; `guard`'s row is appended to `results/ticks.csv` | 418 objects unchanged, 23 new; appended to: `results/ticks.csv` | yes |
| `lines` | one `step_failed` line of `c4-chain-r12` and one of `o5-shard-s01`, each with the note, and no other line | 03:50:50 and 03:55:57 UTC, both with the note, no other | yes |
| `incidents` | "a tick stopped" opens an incident for the run's line, and the failed run's policy one for the run; the job's line may join the open one | 32 s after the line; 30 s after the run's own entry; the job's line joined the open one | yes |
| `guard_after` | reported: what `guard` answers afterwards | it would continue attempt 1 with 5 units finished, so a resumed run stops at the same check | reported |
| `cost` | reported: the run up to its stop | 7.1 minutes, 6 jobs, 0.0385 USD with the run's fee | reported |

It passed on its first try. **The tick stopped at the first place that opens the file.** `c4-chain-r12` was finished by its record, asked the file before it was skipped, and refused it 0.3 s after its start. The open half waits for the whole close half, so none of its tasks started, and nothing was written that could depend on R12's checkpoint. The second place on the way, a shard's start, was shown by a job of its own.

**What an operator has then**: the incident of "a tick stopped", whose line holds the words above, and the incident of the failed run. `guard` reads records, not files. It would continue the attempt, and a resumed run would stop at the same check. The runbook's row for this case says so (`docs/mlops_v2.md` §12.7): find what wrote the file, then supersede the attempt, a person's decision; the next run opens the next attempt and makes both updates again.

**Found on the way: an open incident does not keep the job that opened it.** At 03:54:41 UTC the Monitoring API named the job of `c4-chain-r12` for the incident of "a tick stopped". At 03:57:11 it named the shard's job, whose line had joined the incident at 03:55:57. The tool that matches lines with incidents (`hmrec.drills.evidence`) went by that job and found no opener for either line (`alerts_s6m5-drill-10.first-reading.csv`). It was corrected after the drill, with a test: it now also goes by what stays, the labels that the policy took from the line (the note, the run). The row's rule did not change, and the uncorrected tool gives the same rows from the earlier answer. m4's rows were judged without the correction, and they stand. The runbook now says which job an incident names.

**The labels m5 read.** T4's, by the K tick of the smoke only: `c2-evaluate` twice, `c3-samples` once, and T4's purchases once by each chain's update, each read recorded before it happened (Table 25). Drill 10's state read none. Nothing was selected from them.

**Table 29: the plan against what ran** (`job_plan.csv`, written before the first job; `jobs.csv`; computed, not the bill)

| Part | Jobs and runs, planned / actual | Minutes, planned / actual | USD, realistic – worst | USD, actual | Against realistic |
|---|---|---|---|---|---|
| The smoke's bootstrap | 1 job / the same | 4.5 / 4.0 | 0.0591 – 0.0887 | 0.0524 | 0.89 |
| The smoke's T4 tick | 23 jobs in 1 run / the same | 49.8 / 48.5 | 0.6915 – 1.0223 | 0.6749 | 0.98 |
| The smoke's K tick | 23 jobs in 1 run / the same | 59.1 / 57.1 | 0.8143 – 1.2065 | 0.7900 | 0.97 |
| The comparison with m3's smoke | 1 job / the same | 2.0 / 1.0 | 0.0265 – 0.0398 | 0.0133 | 0.50 |
| Drill 10, the run | 6 jobs in 1 run / the same | 0.6 / 0.6 | 0.0378 – 0.0416 | 0.0385 | 1.02 |
| Drill 10, the shard alone | 1 job / the same | 1.0 / 0.5 | 0.0133 – 0.0199 | 0.0065 | 0.49 |
| **All** | **55 jobs and 3 runs / the same** | **117.0 / 111.7** | **1.6425 – 2.4188** | **1.5755** | **0.96** |

The minutes are the jobs' own, the dollars hold the runs' fees (0.03 USD each). **Every part ran once**: nothing was superseded, resumed or made again. Counted from each job's creation, the waits for a machine included, the jobs cost 2.7603 USD. From the first job's creation to the last job's end 120.5 minutes passed, against 127 planned (`time_plan.csv`, parts 2 to 8). m5's states hold 30.658 GiB, as `storage_plan.csv` said.

**The lists after m5** (`results/v2_s6_m5/`, by the commands of `docs/mlops_v2.md` §13.5, 2026-12-24, after the last job). Nothing is deleted.

- **The bucket** holds 707.08 GiB in 105 folders, about 14.14 USD a month at the list price; after m4 it held 676.42 GiB in 98. The seven new folders are m5's states: the smoke's four with 23.13 GiB and drill 10's three with 7.53.
- **The proposed keep set is unchanged**: 12.84 GiB, about 0.26 USD a month, with every file that a rollback of the live service reads, and K's 18 shards (78.37 GiB) on a row of their own outside it. m5's states are not in it, because their records are in the repository.
- **The registry** holds 123 images. The three new ones are m5's, which the list proposes to keep as the current code of the tick. It proposes to keep 90 in all; no record names the other 33, the same as after m4.
- **The 29 other cloud resources** are the same and in the same state. m5 made none.
- **The live service** was read before the first job and after the last: the same pointer and the same answer about its health, with the K release. Its one check then asked 105 questions, and none failed (`service_check.csv`, `service_check_times.csv`).

**What m5 does not show**

- **Scale.** Its images ran on 68,984 customers and in one drill. No full-customer tick ran with m5's code, and v2's service still answers from releases that m2's code made. The nine drills of m4 are evidence for m3's images; m5's differ from them by the files of the table above.
- **Four refusals, shown by tests only**: a wrong file of R6, a wrong parent, a wrong file of the bootstrap, and an update that trained nothing (both chains).
- **What the file cannot know.** The check believes the week that the file names. An update that trained on other rows than the closed week's and saved the right week passes both checks; so does a file whose metadata were rewritten.
- **A withdrawal while the next week's attempt is open.** `guard` then continues that attempt, although its finished tasks read the withdrawn release. Two checks refuse the release at the end of the tick, so a whole tick is lost. The runbook orders the two steps; a refusal by `guard` is not built (`docs/mlops_v2.md` §16.2).

## 11. Stage 7: The clean-up and the documents

Stage 7 closes the project. Its first milestone removed what the cloud no longer needs. The documents follow on tasks of their own and read the repository only.

### 11.1 v2-s7-m0: the clean-up of the cloud

The user's decisions of 2026-12-25 and 2026-12-26 (`docs/decisions.md`). The rules are `configs/v2/stage7_cleanup.yaml`, the tables `results/v2_s7_m0/`. How an object comes back is `docs/mlops_v2.md` §13.6. No label was read.

**How it was decided.** Every object of the v2 bucket and every image of the registry was on exactly one of two committed lists, keep or delete. The user's word named the sha256 of the delete lists, and no command deletes from another file.

**Table 1: what stayed and what went** (`lists.csv`, `image_lists.csv`, `resources.csv`, `steps.csv`):

| What | Before | Stayed | Went |
|---|---|---|---|
| Objects of the v2 bucket | 60,385 (707.08 GiB) | 5,789 (13.29 GiB) | 54,596 (693.79 GiB) |
| Images of the registry | 123 | 15 | 108 |
| Services, jobs, schedules, policies and BigQuery tables | 29 | 21 | 8: the drill service, and seven tables that read a deleted file |

Phase 2 itself wrote six records into the bucket. Three went by a second small list, on a word of its own; three stay with the pipeline's records.

**Two proofs before anything was deleted**, both without the cloud:

- **A rollback on a mirror.** A folder that held only files of the keep list, 1,669 of them, carried the release command from the K release to the T4 release and back (`mirror.csv`, six rows of six).
- **The retention command on a copy.** It deleted exactly the files it lists, and nothing else (`retention_on_a_copy.csv`).

**Table 2: phase 2 as it ran** (UTC; `step_times.csv`, `deletions.csv`, `jobs.csv`). The minutes hold the listing after each step, and for retention the wait for a machine:

| Step | What it did | Minutes | Planned |
|---|---|---|---|
| The drill service (2026-12-25) | deleted; the other 28 resources described as before | 0.2 | with the tables |
| The restore test | one object deleted, seen as soft-deleted, brought back with its bytes and its hash, deleted again | 3.3 | 5 |
| Retention on `states/s6m5-smoke` | 355 files, 5,562,846,008 bytes; the job 31 s after a wait of 608 s | 13.4 | 7 |
| Retention on `states/s6m2-pipeline` | 3,852 files, 89,797,986,364 bytes; the job 271 s after a wait of 13 s | 8.4 | 12 |
| The list's first folder | 14 objects deleted, 1 already gone | 1.5 | 4 |
| The whole list | 50,374 objects deleted, 4,222 already gone, none failed; 429 s, 127 requests a second (derived) | 7.8 | 25 |
| The live service | the pointer, the health answer, 105 questions | 3.0 | 10 |
| The seven tables | deleted; then services, tables, policies and incidents looked at | 2.0 | 4 |
| The images (2026-12-26) | 108 deleted by the user's run of `infra/delete_images.sh`; 12 s an image where the plan had guessed 5 (derived) | 21.4 | 12 |
| The end | the second small list, then every listing and look once more | 10.5 | 10 |
| **All timed parts** | | **71.5** | **89** |

**Table 3: the rows of the checks**, committed before phase 2 and judged after the last deletion (`after.csv`; the two earlier looks are `after_the_bucket/` and `after_the_tables/`):

| Row | What was seen | Passed |
|---|---|---|
| the bucket | 5,792 objects: the 5,789 kept ones unchanged, 3 written by phase 2, no other | yes |
| the pointer | the same sha256, release (`2020-09-23-a1`) and health answer as before | yes |
| the answers | 105 of 105 as the release's serving form says | yes |
| a new instance | it loaded the release at 02:13:54 UTC; the last object went by 02:11:20 | yes |
| the restore | one object went, came back with the hash of the list, and went again | yes |
| the registry | exactly the 15 digests of the keep list | yes |
| services and jobs | 4 of 4 describe as before | yes |
| what is gone | the drill service and the seven tables, 8 of 8 | yes |
| the tables | 7 of 7 kept tables count the same rows as before | yes |
| the policies | 10 of 10 enabled, as before | yes |
| no incident | none opened between the first deletion and the last check | yes |

- **After every step a new listing held what the two lists still promised**, object for object (`steps.csv`).
- **The seven days**: every deleted object had a soft-deleted version with its bytes and its hash. The first goes for good on 2027-01-01 at 15:20 UTC, the last on 2027-01-02 at 02:11 (`soft_deleted_after.csv`). A deleted image has no way back but a build from its commit.
- **The registry's stored size followed some hours later** (**measured**, `registry_stored_size.csv`). On 2026-12-26 at 03:49 UTC, 1 h 43 min after the last image went, it was still 173.04 GiB; at 06:21 UTC it was 13,871,564,082 bytes, 12.92 GiB. The 15 images that stay add up to 11.67 GiB.
- **Two gaps in the clean-up's own checking code** were found and closed before the tables they concern were judged. The judge expected a table without its last column; and stage 6's commands, which should have made the last lists, stop once the folders and images they describe are gone, so the clean-up got two read-only commands of its own. No rule of a row changed, and no command that deletes was touched.

**Table 4: what can no longer be done, and what it would take** (`docs/mlops_v2.md` §13.6 has the details):

| What | Now | What it would take |
|---|---|---|
| A rollback of the live service, and back | still possible | nothing: both releases are whole |
| A tick after K | not possible, as before | data of a later week (the data end on 2020-09-22), and K's 18 shards computed again |
| Making K again after its release was withdrawn | gone; the service can still fall back to the T4 release | T4's shards computed again, from `inputs/` and the T4 release's six models |
| Reading a stage's candidates, tables, panels or scores | gone; the result tables stay in the repository | computing them again from `inputs/` with the code at its commit, at about the stage's computed cost: 2.62, 19.15, 11.67, 19.28, 12.43 and 21.02 USD for the stages 1 to 6 |
| Repeating a drill | gone; its tables, lines and verdict are in `results/` | the drill's plan again, on a new state |
| Running an older milestone's image | gone | a build from its commit: the same code, another digest |

**Overlooked** (a note of 2026-12-28): one object of the delete list, 485 bytes, is read by a further tick and should have been on the keep list. It is back (§11.5).

**Plan against actual**: two jobs as planned, 0.0656 USD computed against 0.1014 realistic and 0.2944 worst (0.65 and 0.22, derived), of a cap of 1 USD. The timed parts took 71.5 minutes against 89 planned (derived; the plan's first part, 8 minutes for the start, was not timed). The images took longer than planned, and the bucket's list took a third of its time.

### 11.2 v2-s7-m1: the documents move to their final places

The user's task of 2026-12-26, which carries out decision 5 of 2026-12-14 (`docs/v2/decisions_v2.md`). How it was done is `docs/v2/milestone_designs_v2.md` §5.25; the tables are `results/v2_s7_m1/`. No job ran and no label was read.

**The move.** Nine documents got their final names with `git mv`, in a commit that holds nothing else (`cc71139`). Git lists all nine as renames of 100% similarity, no line changed, and each file has the bytes it had (`checks.csv`). The table of `AGENTS.md` §1 names the nine.

**Table 1: the old paths, by where they stand** (`path_mentions.csv`; every text file in git at `9179f03`, the commit before the milestone):

| Where | Files | Mentions | Rewritten | Left to the rule |
|---|---|---|---|---|
| Code: `src/`, `scripts/`, `orchestration/` | 439 | 620 | 0 | 620 |
| `configs/` | 62 | 196 | 0 | 196 |
| `results/` | 77 | 193 | 0 | 193 |
| `tests/` | 75 | 103 | 0 | 103 |
| Infrastructure, build files and ci | 19 | 122 | 0 | 122 |
| `AGENTS.md`, the root `README.md`, the status page | 3 | 338 | 338 | 0 |
| v2's design, results and MLOps design | 3 | 404 | 0 | 404 |
| v2's decision log | 1 | 230 | 0 | 230 |
| v1's four closed documents | 4 | 211 | 0 | 211 |
| **All** | **683** | **2,417** | **338** | **2,079** |

- **More than the task estimated**, which was about 1,700 mentions in some 500 files. Its three counts of files are exact: 317, 232 and 90 (`old_paths.csv`, which has the counts by old path).
- **One command repeats the count**: `git grep -ohIE 'docs/(v1/)?(proposal|final_report|decisions|mlops)\.md|docs/(status|mlops_v2)\.md' 9179f03 | wc -l`.
- The milestone wrote 44 mentions of its own: the rule in its two places, the new test's examples, and the tables of this count.

**The rule was tried on every mention**, not only written down (`checks.csv`). Of the 2,417, all but one lead to a document that exists; the one is a row of v1's own table of the first move, which says itself what the path became. The 229 that name an entry of a decision log by its date all find an entry of that date.

**A test that stays** (`tests/unit/test_document_references.py`) holds four things, without a network:

- **Links**: every markdown link of `docs/`, `AGENTS.md` and the root `README.md` leads to a file of the repository, and to a heading of it where the link names one. There are 38, and none is dead. A web address is not opened.
- **The rule**: it is the same in its two places, its old paths are gone, and its new ones exist.
- **The pages that say what holds today** (`AGENTS.md` and the two README files) name no document that is not there.
- **Cited sections**: a document that is cited with a section, anywhere in the repository, has that section. 1,733 sections are cited in 551 files. The rule leads to all but five, and the test names the five: four of the reference repository's own design, and one of a plan that was merged into v1's MLOps design on 2026-12-01.

Three mistakes made on purpose in a copy of the repository were each caught: a link to an old path, a rule that differs in one place, a section with another number (`checks.csv`).

**What did not change** (`checks.csv`): `src/`, `scripts/`, `configs/`, `infra/`, the build files, both lock files of the packages, ci, and the results of earlier milestones, except the new table of the registry's size in `results/v2_s7_m0/`. The code of a tick is still that of m5's images.

**Where an old path still meets a reader**: the emails of v2's five alert policies name the runbook by its old path, as `infra/setup.sh` wrote it. The rule reads it, and the section is the same (`docs/v2/mlops_v2.md` §12.7). `infra/` and the cloud were not to be touched.

**Cost**: nothing. No job, no image, no package; the only cloud command was the reading of §11.1.

### 11.3 v2-s7-m2: the figures and the final report

The user's task and decisions of 2026-12-26 (`docs/v2/decisions_v2.md`). How the report is made is `docs/v2/milestone_designs_v2.md` §5.26. Nothing was measured again: the report shows what this record and the committed files already hold. No job ran, no image was built and no label was read.

**What was written**: [`docs/v2/final_report_v2.md`](final_report_v2.md), for a reader who builds recommender systems and has seen nothing else of this repository. It has 1,018 lines; its sections 1 to 10 take 838 of them, and section 11 is the table of its sources. This record stays the place for the detail, and every section of the report ends with a link into it.

**Table 1: its figures** (`docs/v2/figures/`; what each was drawn from is `figure_inputs.csv` there):

| Figure | File | What it shows |
|---|---|---|
| 1 | `system.png` | the served system, with the number of candidates and what they hold at each step |
| 2 | `weeks.png` | the weeks, and what each group of them was used for |
| 3 | `channels_alone.png` | what each of the twelve recall channels finds by itself, in a short and in a long list |
| 4 | `union_gain.png` | what the union of all twelve channels gains from each, at an equal number of candidates |
| 5 | `depth.png` | what a longer list holds, what the pre-ranker makes of it, and what it costs |
| 6 | `steps.png` | the way from v1's ranker to the locked one |
| 7 | `options.png` | every option of the search of the LightGBM ranker |
| 8 | `dcnv2.png` | every form of DCNv2 that was trained, each seed, against LightGBM |
| 9 | `test_weeks.png` | v2 against v1, week by week, on the validation weeks, the test weeks and Kaggle |
| 10 | `predictions.png` | what was expected before the results, and what came out |
| 11 | `tick.png` | one weekly run, task by task |
| 12 | `cost.png` | the computed cost by stage, and the two bills against it |

**Where its numbers come from** (`docs/v2/final_report_v2.numbers.csv`, one row a number):

- 665 numbers are declared, each with its file, row and column, or with the formula that computes it: 127 are formulas over others. The report and its figures show 581 of them; the others are what the formulas start from.
- They come from 185 committed files, 169 of them under `results/`.
- `tests/unit/test_report_v2_files.py` computes all of them again. It fails when the text, a table or a figure disagrees with its source, and when a number is typed by hand.
- **The check was tried**: eight mistakes were made on purpose in a copy of the repository, one at a time, and the test caught each: a cell of a result table with another value, a task of the weekly run that ended later, a number typed into the text as digits, one typed as a word, the written report edited by hand, a figure's title changed without drawing it again, a picture replaced by another, and a number typed into the drawing code. The unchanged copy passes.

**Two independent readings**: two subagents that had no part in writing the text read it against this record and were asked to refute it, one the opening and sections 1 to 6, the other sections 7 to 10. They named 35 and 32 points. Every one held at its source, and all were corrected. Some statements had been wrong (`docs/v2/decisions_v2.md`, 2026-12-27, lists them); most had said more than this record does, or had left open which weeks or which customers a value stands for.

**What the report leaves out on purpose** is listed in `docs/v2/decisions_v2.md` (2026-12-27, "v2-s7-m2: phase 2 built"), each with the section of this record that has it.

**What did not change**: every record under `results/` but one (phase 1 added the last reading of the registry's size to its table, §11.1), the lock files, the frozen configs, the code of a tick, `infra/`, the images and ci.

**Cost**: nothing. No job, no image, no label. matplotlib is in a dependency group that only the tools' environment installs; no package is new in the lock.

### 11.4 v2-s7-m3: the design document, the code map, the README and the Word version

The user's task and decisions of 2026-12-27, and the changes after the advisor's review of phase 1 on 2026-12-28 (`docs/v2/decisions_v2.md`). How the texts are made is `docs/v2/milestone_designs_v2.md` §5.27. Nothing was measured again: every number is one that a committed file already held. No job ran, no image was built and no label was read.

**Table 1: what was asked, and what exists**:

| Asked | Done |
|---|---|
| two corrections of the final report, first of all | done; a third one, of section 4 and its figure 4, came out of the independent reading (`docs/v2/decisions_v2.md`, 2026-12-28) |
| the design of v2 as it was built: fourteen sections, 600 to 900 lines, at most three new figures | [`docs/v2/proposal_v2.md`](proposal_v2.md): fourteen sections, 894 lines, five figures, two of them new |
| a code map, written by a script | [`docs/code_map.md`](../code_map.md): 792 code files and 85 configs, each once, in nineteen parts of the system |
| the root `README.md`, about 250 lines, at most two figures | [`README.md`](../../README.md): 196 lines, two figures |
| v1's instructions that still hold, in a document of their own outside `docs/v1/` | [`docs/running.md`](../running.md): 335 lines |
| the Word version of the final report, by one committed command, with a record and a test | [`docs/v2/final_report_v2.docx`](final_report_v2.docx), by `make report-word` |
| no number typed by hand in any of the three texts, one declaration for each | one registry for the final report, the design and the README: 873 numbers (665 before), 163 of them formulas over others, from 204 committed files |
| two independent readings of the finished texts | done, by three agents (below) |

**What a test holds now**, beyond the tests of v2-s7-m2:

- every file that a section of the design describes exists;
- the design and the final report give the same list of what a person chose after the results, and the README and the final report the same table of results;
- the parameters of DCNv2's parts, as the design's figure shows them, are those of the model itself;
- every tracked code file and every config stands in the map once, and the committed map is what the script writes;
- every command, script and document that the README, the index, the rules file and the page on running the code name exists, and every section that is cited in any document has that number;
- the Word file is the one that was made from the committed report and its figures, and it names no person and no path.

**The independent readings of the finished texts**: three agents were started for this and had no part in writing. One read the README and `docs/running.md`, two shared the design document. Each was asked to refute the text against the code, the configs, the locks and the records. They named 23 points on the first two texts and 43 on the design. Every one held at its source and was corrected; where the final report said the same, it was corrected too. (The outlines of phase 1 had a reading of their own, with 136 points.)

What had been wrong, and not only imprecise:

- **In the README and `docs/running.md`**: v2's weekly run cannot simply be started: for one of its past weeks, files that it begins from are deleted, and a later week is unknown to its code; not all scripts of v1 skip what exists; one of them runs only on a Mac with one version of libomp.
- **In the design**: the LightGBM ranker does not take all its settings from its lock; an older week cannot be made again after its release was withdrawn; no limit watches MAP@12; not every job compares its memory with the limit; the training rows of the rankers hold only keys, and their features lie in another folder.

**What they found that no document had named.** It stands in one now, and no code changed for it:

| Found | Stands in |
|---|---|
| The clean-up deleted one table of 485 bytes that a further weekly run reads. This repository holds the same bytes, and the file can be brought back until 2027-01-01, 15:20 UTC. (It was, in v2-s7-m4; its own last moment was 15:50 UTC: §11.5) | `docs/v2/mlops_v2.md` §13.6 |
| From that table, and not from the lock, the code takes the learning rate, the leaves, the rows in a leaf and the negatives of the LightGBM ranker. The two are equal today, but nothing compares them | `docs/v2/proposal_v2.md` §2 and §14 |
| If the publishing task stops after it wrote a release and before it moved the pointer, the week counts as made and is not served | `docs/v2/mlops_v2.md` §12.7 and §16.2 |
| Only the latest week can be made again after its release was withdrawn | `docs/v2/mlops_v2.md` §9.4 |
| The retention command accepts a week before the run that closed it has published, and that run still reads some of its files | `docs/v2/mlops_v2.md` §13.1 |

But for the deleted table, none of this has happened: it was read in the code.

**What a clone can do was tried**: on 2026-12-28 every command that `docs/running.md` gives for a clone without the data was run in a fresh clone on the laptop, without `artifacts/` and without the names of the cloud project. All ended without an error: the two environments, the linters, all tests, the documents with their figures, the map, the Word version into a folder of its own, v2's searches and v1's final evaluation from their tables, and the MLflow view. No file of the clone had changed afterwards.

**What is left out on purpose**:

- The design gives no result but the few that explain a choice. The final report has them.
- The Word version is of the final report only. The trial of phase 1 was looked at in macOS's preview and, by the advisor, in LibreOffice; the committed file in macOS's preview. Nobody has opened it in Word yet.
- `docs/running.md` names what was not run again: everything that needs the data or the cloud.
- **The deleted table was not brought back.** This milestone touches no cloud, and the restore is the user's to decide. (The user decided it the same day: §11.5.)

**What did not change**: every record under `results/`, the lock files, the frozen configs, the code of a tick, `infra/`, `orchestration/`, the images and ci.

**Cost**: nothing. No job, no image, no label. pandoc 3.15 was installed on the laptop with Homebrew; no package is new in the lock.

### 11.5 v2-s7-m4: the table that the clean-up should have kept

The user's decision of 2026-12-28 (`docs/v2/decisions_v2.md`). The clean-up of v2-s7-m0 had deleted `states/s4m1-lgb/results/search_parts_S2-f1.csv`, 485 bytes, the record of the LightGBM ranker's search, from which a further weekly run takes four of that ranker's settings (`docs/v2/mlops_v2.md` §13.6). The keep set of v2-s6-m4 and the lists of v2-s7-m0 had overlooked it, and so had the advisor's two reviews of them. An independent reading of v2-s7-m3 found it. The tables are `results/v2_s7_m4/`.

**Table 1: the restore** (`object_state.csv`, `restore.csv`; UTC, 2026-12-28):

| Step | When | What was seen |
|---|---|---|
| The object before | 09:04:24 | not live; one deleted version, of 2026-12-25 15:50:33, which could be restored until 2027-01-01 15:50:33 |
| `v2-restore-listed`, once | 09:05:34 to 09:05:51 | that version came back as a new live one |
| The object after | 09:06:10 | live, 485 bytes, crc32c `r9ODjg==` |

**Three comparisons, all equal**: the object is live; its bytes and crc32c are those of its row in the delete list (`results/v2_s7_m0/objects_delete.csv`); and they are those of the copy in this repository (`results/v2_s4_m1/search_parts_S2-f1.csv`).

**Its last moment was 15:50 UTC on 2027-01-01.** The documents of v2-s7-m3 had said 15:20, which is that of the first object that the clean-up deleted.

**Table 2: what a tick after K would read outside its own state** (`what_a_run_reads.csv`, 13 rows; the sums are derived):

| Outcome | Rows | Objects | Size | What |
|---|---|---|---|---|
| kept | 8 | 2,024 | 7.84 GiB | the inputs; the bootstrap's record; the training rows of T2, T3 and T4 for all three models; both chains' checkpoints after T4; the Top-12s of K's 18 shards |
| back since 2026-12-28 | 1 | 1 | 485 bytes | the table of this milestone |
| deleted by the user's decision of 2026-12-25 | 2 | 2,775 | 73.64 GiB | of K's 18 shards the candidates, tables, panels and wide tables, from which K would be closed; of the first shard the vectors, factors and neighbour lists, for the signals of an update |
| kept, and read by no task | 2 | 16 | 0.52 GiB | the base and the start of both chains, which the recall lock names; K's own four models, three of which a rollback to K reads (not R5's fit) |

- **How it was made**: v2-s7-m3 had searched the code of a tick for the calls that name another state, and had set what it found against the two lists of v2-s7-m0. The table is that comparison, written down, with the counts from the lists. No run was made.
- **What it corrects**: K's models stood among what a next tick starts from (`docs/v2/mlops_v2.md` §13.5). No task of a tick reads them.
- **What it does not say**: that a further tick could start. That needs data of a later week, K's shards computed again, and new code (`docs/v2/proposal_v2.md` §8, "The clock").

**What did not change**: the code. The ranker still takes its learning rate, leaves, rows in a leaf and negatives from the record of its search, and nothing compares them with its lock. That is a named limit (`docs/v2/proposal_v2.md` §2 and §14).

**Table 3: the task against what was done**:

| Asked | Done |
|---|---|
| the object's state before, the restore once, the state after | done (Table 1) |
| a record with three comparisons | `restore.csv`, and `object_state.csv` for the two looks |
| what a run reads outside its own state, as one table, and no further search | `what_a_run_reads.csv` (Table 2) |
| the texts that name the table | the final report, which takes its days from `restore.csv` (three new numbers, 876 in all); `docs/running.md`; `docs/v2/mlops_v2.md` §13.5 and §13.6; the status page; the milestone documents |
| nothing else restored, nothing deleted, no job, no image, no label, no code | held: the restore is the only write, and no code file changed |
| the Word version once more | made again from the changed report, as the last commit |

**Cost**: one request that writes and eight that only read; no job. At the last bill's price of the dearer kind of request, 2.27 AUD for 301,283 of them (`results/v2_s6_m5/billing_skus.csv`), the nine cost less than 0.0001 AUD (derived).
