# Analysis plan for the panel-review experiments

Written 2026-12-23, before any model with the new seeds was trained. Seeds 42-44 are exploratory from
now on: they suggested the hypotheses below and are not used to test them. Anything that deviates from
this plan is recorded at the end with its date and reason.

## Design

- Graphs: BitcoinOTC (265 audited users) and BitcoinAlpha (94). The audited users are those of the old
  design files; no user is added or dropped.
- One *split* divides the audited users of a graph at random into five groups of equal size (up to one
  user). For every group, one model is trained from scratch without the edges of that group. Every user is
  therefore absent from one of the five models and present in the other four.
- Every split has a fresh feature seed (1000 + split). Every model has its own initialisation seed
  (100000 + 10 split + group; the original model uses 9 as last digit), so the five models are independent
  given the input features. None of these seeds was used before.
- Training is unchanged: 4 clients, 50 rounds, 2 local epochs, Adam 5e-3, weight decay 1e-5, class-weighted
  loss. The code is a faster version that was checked against the original in double precision.

## Audited edges and centring

- An audited edge touches exactly one audited user. Edges between two audited users are left out, because
  they have two owners.
- *Trained* edges lie before the last snapshot of their client; *never-trained* edges lie in the last one.
- Fit of an edge: minus the cross-entropy of its label on the original input (all edges and their features).
- Centring: from every model, subtract its mean fit on audited trust edges from the trust edges and its mean
  fit on audited distrust edges from the distrust edges. The mean gives every user the same weight. This
  removes every shift that a model applies to all trust edges or to all distrust edges.
- A user's fit is the mean over the user's edges. The *trace* is the mean over users and splits of (mean fit
  of the four models that trained on the user) - (fit of the model that did not).

## Test

- Two-sided permutation test: within each split, reassign the five models to the five groups at random,
  10,000 draws, independent between splits. Alpha 5%.
- Interval: estimate +- 1.96 standard deviations of the permutation distribution (variation over training
  runs, for these users). A bootstrap over users is reported next to it for the primary test.
- Minimum detectable effect: 2.802 standard deviations of the permutation distribution.

## Primary test (one per graph, Holm over the two graphs)

P. The centred trace of all trained edges is zero. 96 splits per graph, natural training (arm N).

## Secondary tests (Holm within each graph)

S1. Randomised control (arm H, 96 splits). In every split, a random quarter of each audited user's trained
    edges stays in the graph and leaves the loss in all five models. Contrast: trace of the edges in the loss
    minus trace of the withheld edges, users with both kinds.
S2. Trained minus never-trained edges of the same user (arm N), users with both kinds.
S3. Trace of distrust edges (arm N).
S4. Trace of trust edges (arm N).
S5. Trace of distrust edges when training uses no class weights (arm U, 48 splits).
S6. Adversary who knows nothing: calibrated AUC of planted edges against 1/2 (arm N, 48 splits).
S7. Adversary who knows half of the user's neighbors: the known half is put back, the rest is ranked by
    planted edges, calibrated AUC against 1/2 (arm N, 48 splits).
S8. Adversary who knows all of the user's edges: probability that a model which trained on the user fits the
    user's edges better than one that did not, against 1/2 (arm N, 96 splits).

## Attacks (S6, S7)

- Candidates: the hidden former trust neighbors against 600 degree-stratified negatives. Neighbors that are
  audited themselves are dropped, in the graph and among the candidates.
- Score: trust logit of the planted edge under the released model minus the same under a reference model that
  never saw the user. Null value 1/2.
- Placebo: the same with the features of a user who never existed.
- Two stronger variants of S6 are reported without a test in the secondary family: planting in the three most
  active snapshots of the candidate and averaging, and the gradient norm of the head.

## Positive control (dose)

- Arms D3, D10, D30 (24 splits each): the edges of the audited users that are present count 3, 10 or 30 times
  in the loss. The dose is reported in nats, as the trace that the restored read-out measures, and as a
  multiple of the natural trace. For each adversary (S6-S8) we report the smallest dose that it detects.

## Longer training

- Arm L (16 splits): 150 rounds instead of 50. Reported as an estimate with interval, not in the family.

## Unlearning (24 splits of arm N, both graphs)

- One original model per split, trained on all edges. One request per group: delete the users of that group
  together, starting from the original model.
- Methods: fine-tuning; label flipping; gradient ascent on the label loss of the deleted edges with descent on
  the retained edges, stopped at the first epoch at which the deleted edges are fitted no better than the edges
  of the last snapshot, at most 30 epochs; the earlier bounded push of the predictions
  on the deleted edges away from 1/2; GNNDelete;
  influence function (GIF).
- No method may train on the last snapshot, so that never-trained edges stay a valid control. The earlier
  experiments violated this.
- Removal: the trace computed on the five unlearned models of a split. Left: trace of the retrains of the same
  splits minus removal. Intervals over splits (t distribution). A method "removes part of the trace" only if
  its removal is significant after Holm over the methods and its removal on never-trained edges is not.
- Leaks after unlearning: S6 and S7 with the unlearned model in place of the released model and the retrain of
  the same group as the reference. Contrast between the model that unlearned the user and the four that
  unlearned others, with placebo.
- Utility: Matthews correlation on the edges of the last snapshots that touch no audited user.

## Surveyed evaluations and published trust models

- TrustGuard, authors' code and data: Definition 3.1 on isolated users, attack on the original model and on
  retrains, crossed test.
- At least two evaluations from the survey with public code, on their own data: the published attack on a model
  that never unlearned and on retrains, and the crossed test on the same models.
- Whatever comes out is reported, including an attack that is not blind.

## Deviations

### 2026-12-23 03:03: details fixed in code before any new result was read

These points were open in the text above. They were settled while the first models were training; no
estimate from the new seeds had been computed.

- S6, S7. The positives are the partners of a user with trust edges only; a partner who also has a distrust edge
  with the user is neither a positive nor a negative. Partners who are audited themselves are left out. The 600
  negatives are 60 per degree decile and the same in every split. The known half (S7) is floor(half) of the
  partners who are not audited, drawn anew in every split. The edge is planted in the snapshot in which the
  candidate has most public edges, or in the largest snapshot if the candidate has none.
- Reported next to S6 and S7, outside the family: the score restricted to positives with a trained edge; the
  gradient norm of the head; the average over the three most active snapshots (S6 only); all with the placebo user.
- S8 uses the class-centred fit; the raw fit is reported next to it.
- S1 is centred with the class means over all trained edges, withheld or not. Never-trained edges (S2) are centred
  with their own class means. Trained edges are read on the input of the last training step (all snapshots of the
  client but the last), never-trained edges on all snapshots, so in both cases the edge is in the graph it is read on.
- Dose arms weight every edge that touches an audited user. Arm L continues the weights of arm N, which equals
  one run of 150 rounds because every local optimizer starts fresh in every round; rounds 100 and 150 are stored.
- Unlearning: 30 epochs of Adam (5e-3, weight decay 1e-5) on the input of the last training step; ascent clips the
  gradient norm at 10; GNNDelete trains one operator per structural layer on the 1-, 2- and 3-hop neighborhoods for
  300 epochs (Adam 1e-3, alpha 0.5, at most 20,000 remaining pairs per client) and keeps the lowest training loss; the
  influence update runs 100 steps with the Gauss-Newton matrix, because the exact Hessian is indefinite.
- Utility is read on the input without the last snapshot, so the scored edges are not in the graph.
- Leaks: the statistic is the AUC of (score under the model minus score under the retrain without the user's group).
  The model that unlearned the user is compared with the four models that unlearned others by the same crossed test.
- Robustness, outside the families: raw instead of centred fits; the logit margin instead of the cross-entropy;
  centring within class and degree tercile.

### 2026-12-23 03:15: design of the runs on published evaluations, fixed before any of them ran

Evaluations with public data, model and attack. Two are in the survey (GNNDelete, IDEA); Lethe (NeurIPS 2026) is newer
than the survey. Commits are in vendor/COMMITS.txt.

- GNNDelete (ICLR 2023): GCN link prediction on DBLP and PubMed, 2.5% of the training edges deleted from the 2-hop
  neighborhood of the test edges, 24 splits each. Scores: success rate of the membership attack (share of deleted edges
  called non-members) and the AUC of kept above deleted edges. The network of the attack is missing in the public
  code; we use the one of the code that the authors say they adapted (rebMIGraph: 100 and 50 hidden units).
- IDEA (KDD 2024): SGC node classification on Cora, CiteSeer and PubMed, 5% of the edges deleted, 48 splits each. Score:
  AUC of the link-stealing network that trains on half of the kept edges.
- Lethe (NeurIPS 2026): GCN node classification on Amazon Photo, 5% of the edges deleted, those with the lowest ("easy") and
  the highest ("hard") walk centrality, 24 splits each. Scores: link-stealing AUC and accuracy of the edge attack.
- In every split the forget set is divided at random into five groups; five models are trained, each without one
  group, and one on all edges. All are read on the graph without the whole forget set.
- Reported per score: its mean under the model that never unlearned, under the models that hold the group and under the
  retrains without it; the difference of the last two with the crossed test (groups as units, two-sided, 10,000 draws).
- Also the crossed test on single edges: share of the holders whose score for the edge exceeds the score of the retrain,
  after subtracting from every model its mean score over the forget set; null value 1/2.
- Reading: an evaluation is uninformative at the size we test if the difference is not significant and its interval
  excludes a tenth of the distance between the score and its ideal value. An evaluation that separates holders from
  retrains is reported as informative.

Published trust models with a linear head on concatenated embeddings (authors' code): TrustGuard on both Bitcoin graphs,
Guardian on Advogato, the signed GCN of PyTorch Geometric on both Bitcoin graphs. For users without edges: largest
difference between their rankings of candidates (Definition 3.1). For TrustGuard and the signed GCN also: AUC of the
conventional link attack under holders and retrains, trace of the trained edges, 24 splits with the audited users and the
groups of the main design.

### 2026-12-23 03:26: one more adversary (S9), added before any estimate from the new seeds was computed

Reason: the exploratory seeds put most of the trace on distrust ratings, but S6 and S7 only look for trust neighbors, and
the review asks what an adversary can learn. Payments on a public ledger can show with whom and when a user dealt while the
rating was private, so an adversary may know a deleted user's partners and lack the ratings.

S9. The adversary puts all edges of the user back, each with the rating "trust", and compares the trust logit of every edge
    under the released model with that under a reference model that never saw the user. Statistic: per user, AUC with which a
    lower calibrated logit marks the distrust ratings among the user's trained edges (users with both kinds; single-owner
    edges; input of the last training step), against 1/2, by the crossed test. The logits are centred per model and class as
    in the trace, so a shift of a model on all distrust edges does not count. Arm N, 96 splits. S9 joins the secondary
    family (Holm over S1-S9 within each graph).
- Reported next to S9, outside the family: the same without centring; the plain AUC of the released model and of the
  reference (what the public graph alone tells), and their difference.
- S9 is also read in the dose arms and, with the retrain of the user's own group as reference, on the original and the
  unlearned models of the 24 unlearning splits.
- The signed GCN of PyTorch Geometric gets the check of Definition 3.1 only: its spectral input features rotate between
  graphs, so models trained on different graphs are not comparable edge by edge.

### 2026-12-23 03:36: two descriptive runs added, outside the families, before any estimate from the new seeds was computed

- Usual link attack. Rank all candidates of S6 by the released model's own trust score for (user, candidate) on the graph
  after the request of the user's group; mean of the clients' logits (Proposition 3.2 then covers the averaged score too),
  with the average of the probabilities next to it. Models: the five retrains, the original and, in the 24 unlearning
  splits, the six unlearned models. Baseline: number of distinct neighbors of the candidate. 48 splits. Reported: AUC under
  the models that trained on the user, under the user's own retrain and under every unlearned model, and the AUC of the
  calibrated difference by the crossed test.
- One client against four (review point C8): 5 splits per graph, the same edges in the loss, the same input features and the
  same scored edges. Reported: MCC on the edges that the four-client evaluation scores, split into trained and held out.

### 2026-12-23 03:46: centring for S9 on unlearned models, fixed before any estimate from the new seeds was computed

When a released model is compared with the retrain without the user's group, the class means of the pair are taken over the
audited users that neither request concerns (outside the user's group and outside the group that the released model
unlearned). A check with made-up models showed why: means over all users shrink the difference by a fifth, because the
original model trained on all groups and the retrain on four of five. The crossed comparison of five retrains is not affected.

### 2026-12-23 04:25: retrains of the whole request for the published evaluations, added after the results of IDEA on Cora and CiteSeer were known

Reason: the five retrains of a split lack one fifth of the deleted edges each, which the crossed test needs. The published protocols
delete all of them in one request, so the literal exact retrain lacks all. For every split of every evaluation we train two more
models with the same forget set: one on all edges and one without the whole forget set (cases/whole_request.py). Reported: every
published score under both, and their paired difference over the splits with a t interval (the range of the evaluation). The crossed test
on groups and on single edges stays as planned. No other choice depends on the results that were known.

### 2026-12-23 05:20: scores of the published evaluations corrected, before any GNNDelete run had finished

A comparison with the papers showed that two of the scores named on 2026-12-23 03:15 are not the ones that the papers print.

- GNNDelete prints the AUC of remaining against deleted edges (its Table 1) and the membership ratio (its Table 2): the probability
  that the attack gives to "present" before the deletion, divided by the one after it, averaged over the deleted edges. The success rate
  of the attack is computed by the authors' code but not printed. Table 3 of the paper reports the AUC and the ratio. "Before" is the
  original model read on the graph after the request, as in the authors' code, so the ratio of the original model is 1.
  The success rate stays in cases.json. No result of a GNNDelete run was known when this was decided.
- Lethe prints link stealing only. The accuracy of its edge attack is in the public code but not in the paper. The appendix gives its values
  instead of a row of Table 3. These values were known: the accuracy is the same on the original model and on the retrain.
- The first GNNDelete runs were stopped after 25 minutes and started again. PyTorch Geometric draws negative samples from
  Python's own random generator, which the script had not seeded, so a rerun would not have returned the same numbers. All runs are now
  repeatable; tests/check_repeat.py runs each evaluation twice and compares the results.

### 2026-12-23 05:45: the first 32 models of arm N trained again, before any estimate from arm N was computed

A repeat of a stored training run gave other weights. The cause: the first task of each of the 32 workers (splits 0 to 2 of both graphs) had
started a few minutes before the last edit of fasttrain.py at 02:47:15. The edit did not change the arithmetic, but it changed the order in which
one gradient is summed. The rounding differences grow during training. Five stored models from later times were trained again and are
identical to the current code bit by bit. The 32 old models were set aside unread, and their tasks went back into the queue. No group, split or
seed changed. All stored models can now be reproduced. One model was also trained on the second type of processor that we use, with the same bits.

### 2026-12-23 05:55: Definition 3.1 checked on the published evaluations, a descriptive check added after the results of IDEA were known

The code of IDEA computes the edge weights of its GCN and SGC without self-loops, and the layers have no bias terms. The output of a node without
edges is then zero under any weights, so the attack of that evaluation is query-blind for such nodes. cases/blind_check.py confirms this: it trains the
original model and the attack as cases/evaluations.py does, removes all edges of 50 random nodes, and scores every node as a candidate for each of them.
The same is done for the link scores of GNNDelete and Lethe, whose GCNs have self-loops. Reported: the numbers of Table 2 for the three evaluations, and the
share of IDEA's deleted edges that leave an endpoint without edges, over the 48 forget sets of the main runs. No planned test depends on this check.

### 2026-12-23 10:51: the usual link attack at the higher weights, a descriptive run added after its results in arm N were known

In arm N the calibrated usual link attack (03:36) has an AUC of 0.509 on BitcoinOTC (p = 0.0001) and 0.503 on BitcoinAlpha (p = 0.07). It is the only
reading that does not know a partner of the user and still differs from one half. To see whether this grows with the trace, as for the four adversaries,
the same reading is computed for the weights 3, 10 and 30 (24 splits each, the models of these arms exist already). Reported: the calibrated AUC by the crossed
test per weight, outside the families, and named as added later. No other choice depends on it.

### 2026-12-23 10:58: three changes after a critical reading of the draft; the results of arm N and of the unlearning methods were known

- The adversaries' input. S6 to S9 remove the edges of one user at a time, so the input still holds the edges of the other users of the group. After
  the request of a whole group, the current graph lacks them. All four adversaries are therefore read again on the exact current graph (current.py):
  the graph without any edge of the group, plus what the adversary adds. Arm N, 48 splits; the original and the unlearned models in the 24 unlearning
  splits. The planned readings stay the ones in the families. Reported next to them: the four successes, and the contrast own against others for every method.
- Tests on unlearned models. The five released models of a split start from one original model, and four of the six methods are deterministic. The models
  are then not exchangeable under the hypothesis "removal = 0", so Theorem 4.1 gives no exact p-value for them. Their p-values and intervals now come from
  a t distribution over the 24 splits, whose values are independent draws (removal, left, adversaries on unlearned models). The permutation p-values stay in the
  result files. For the removal, both versions lead to the same decisions.
- Two checks of the trace in arm N, outside the families. (a) A t interval over the 96 independent splits next to the permutation interval, because the exact
  hypothesis also excludes effects of other users' edges on a user's fit. (b) The trace after the logits of every model were shifted, per class, to the mean over the five
  models, because class weights move logits and not losses.

### 2026-12-23 11:17: the insider on unlearned models, a descriptive reading added after all results of the unlearning methods except this one were known

S6, S7 and S9 are read on the released models, S8 is not. For completeness the insider is added from the stored scores (section "insiders" of analyze.py):
for a user, does the released model fit the user's edges better than the exact retrain without the user's group? The class means of the pair are taken over
the audited users that neither request concerns, as for S9. Reported: the share of comparisons won on the user's own request, on the requests of others, their
difference with a t interval over the 24 splits (Holm over the six methods), and the same share for the original model. No other choice depends on it.

### 2026-12-23 12:13: numbering

The entry of 10:58 speaks of Theorem 4.1. This is Theorem 4.2 of the paper, because Proposition 4.1 (what the trace estimates) was put before it.

### 2026-12-23 15:47: four sets of runs added after an independent reading of the draft; all results of the earlier runs were known, none of the new ones

1. What a method leaves (unlearn_other, 24 splits, both graphs, all six methods). So far "left" was the trace of the exact retrains minus the removal. The removal compares
   the model that unlearned u with models that unlearned others. If a method destroys the traces of all users, or adds to them, the difference does not show what is left of u.
   GNNDelete is such a case: the model is useless afterwards (MCC near 0) and its removal is near 0. New: a base that never saw u's group. For j = 0..4 the exact retrain without
   group j unlearns group j+1 (mod 5), with the same request and random numbers as the original model does in the runs that exist. F(b, g) is the centred fit of u's trained edges after
   the method deleted group g from base b, o the original model, r_j the retrain without j.
   - kept    = crossed contrast (own j minus the other j) of F(o, j+1) - F(r_j, j+1): the trace of u in models that unlearned others.
   - removed = mean of F(o, g) over the other groups minus F(o, g(u)), as before.
   - left    = kept - removed. It compares the model that unlearned u with a model of the same method that never saw u.
   For exact retraining kept and removed estimate the trace and left estimates 0. For a method that does nothing, kept and left are exactly the trace and removed is 0. If a method wipes everything, all three are 0.
   t intervals and t tests over the 24 splits; Holm over the six methods within a graph for left. The old difference, trace minus removal, is no longer called "left".
   - Observer (S9) and insider (S8) on unlearned models: reference is now r_g after the method unlearned group g+1, in place of the exact retrain r_g, so 1/2 is the value if nothing of u is left. Class means of
     a pair over the audited users of the three other groups. t intervals and t tests against 1/2, Holm over the six methods per adversary and graph. The earlier comparison with the exact retrain stays in the result files.
2. New audited users (graph names with "-new", arm N, splits 96 to 119, both graphs). The audited users of all runs so far are those of the exploratory runs. As many users as before (265 and 94) are drawn from the
   other users by the same rule (a trust rating; half with more than 20 edges, half with 4 to 20). New groups, feature draws and starting weights. One test per graph: the trace of the trained edges, crossed permutation test,
   two-sided, Holm over the two graphs. Descriptive: trust, distrust, later edges, trained minus later, insider, observer.
3. One client after fewer rounds (central_rounds, 5 splits per graph, 5, 9 and 20 rounds). In the runs above one client scored lower than four on held-out edges. One client takes 40 steps per round, each of the four clients 6 or 8, on average 7.
   After 9 rounds one client has taken about as many steps as one of the four in 50 rounds. If too many steps are the reason, the held-out MCC is higher after fewer rounds.
4. The original model in 48 splits instead of 24 for the observer and the insider (rating_original), because the draft gave these values without intervals.
Three short test runs of the new code on BitcoinAlpha (split 0, and one model with new users) were made before this entry; no result was read. Every outcome is reported.

### 2026-12-23 15:50: a control for the readings on the exact current graph, added after those readings were known

On the exact current graph (10:58) the calibrated success of the stranger is 0.505 on both graphs (p = 0.0001 and 0.003) and that of the acquaintance 0.505 on BitcoinOTC (p = 0.0004), while the planned
readings give 0.499 to 0.503 without significance. The trace, the observer and the insider are also larger than in the planned readings. Two things change at once on this input. The edges of the other users of the
group are missing, and the retrain without the group now reads exactly the graph that it was trained on, which none of the other four models does. The second change can move scores without any trace of the user. It also
adds a shift that the class means do not remove, because every model reads its own training graph for one fifth of the users only.

Control (current_control, arm N, the same 48 splits, both graphs): user u is read on the current graph of the next group h = g(u) + 1 (mod 5), without the edges of h and of u, plus what the adversary adds. The retrain without h
reads its own training graph here, but it did train on u. Statistic: the success (or trace) with the retrain without h as the reference and the three models that neither lack h nor u as released models. If reading the own
training graph explains the numbers, the control shows the same deviation. Reported: the current-graph values, the control values, and their difference with a t interval over the 48 splits. For the difference the
current-graph value uses the four holders as before. Decision fixed now: only the difference counts as evidence about the edges of u; both values are reported whatever they are.

### 2026-12-23 15:51: form of the adversaries' reading on unlearned models, fixed before any result of the new runs was read

The insider against the original model (11:17) has an interval of 0.36 to 0.50 on BitcoinOTC. The success in one pair of models depends on the skewness of the difference between the two models, which all users of the pair share.
Entry 15:47 (1) would inherit this. The observer and the insider on unlearned models are therefore reported as a crossed contrast as well. W(u, j) is the success for user u with the original model after request j as the released model and
r_j after request j+1 as the reference. Reported: 1/2 + mean of W(u, g(u)) minus the mean of W(u, j) over the three j for which u is in neither j nor j+1. Every pair then enters with total weight zero, so its own effect cancels. For the original model,
W(u, j) compares it with r_j, and the controls are the four j other than g(u). The class means of a pair are taken over the audited users of the groups that neither request concerns, as before.

### 2026-12-23 16:10: result for the new audited users, and what follows for the claims

All 240 models with new users (15:47, point 2) were finished and the test was computed once. The trace over all trained edges is 2.5 [-0.3, 5.2] mnat on BitcoinOTC (p = 0.079) and 1.3 [-3.3, 6.0] on
BitcoinAlpha (p = 0.57); after Holm's correction neither is significant. The trace on distrust edges is 63.9 [45.9, 81.9] and 83.5 [45.1, 121.9] (both p = 0.0001). The trace on trust edges is 0.1 and -4.1, not significant.
The primary result thus does not carry over to other users, the trace on distrust edges does. The first users had suggested the hypothesis, so the second set is the fairer test of it. The paper says this and claims a trace
for distrust ratings only. No further splits are added, because the intervals already exclude the values of the first users.
Checks made before this entry: the models lack exactly the edges of the left-out group, the two sets of users have the same quartiles of the degree and the same share of distrust, and packed scores give the same numbers.
Added now, descriptive: a bootstrap over users for the trace of every kind of edge, and distrust minus trust within the new users who have both kinds.

### 2026-12-23 17:05: a mistake in the runs of entry 15:47 (1), found after their results were read; corrected and repeated

The method was applied to the retrain without group g, but the edges of g were still among the remaining edges that the method reads. Fine-tuning, label flipping, gradient ascent, the confidence push, GNNDelete and the influence
update therefore used the edges of users whom the base "never saw", and the reference had seen the audited user after all. All 1,440 results are invalid, and so is every "kept" and "left" computed from them.
The values had been read by then. "Left", all trained edges, in mnat: BitcoinOTC fine-tuning -3.6, label flipping -2.1, ascent -53.0, push -72.8, GNNDelete -2.8, influence -2.7; BitcoinAlpha -7.1, -5.7, -6.9, -85.4, -1.2, 61.7.
Nearly every method seemed to go further than exact retraining, and this implausible result led to the check. "Removed", the traces and all runs of `unlearn` do not depend on the mistake.
Correction: the edges of g are now absent from the graph, the features, the hop masks and every loss of these runs (`absent` in unlearn.py). Definitions, seeds, tests and corrections of entries 15:47 and 15:51 stay as they are.
Test (tests/check_absent.py, all six methods): results of `unlearn` repeat bit for bit; exchanging the labels and the partners of all edges of g leaves the corrected result unchanged bit for bit; the old request does notice it.
The invalid outputs are kept outside the results in invalid/. The new results are reported whatever they are.

### 2026-12-23 17:45: results of the last runs, and what follows for the claims

1. Corrected rating (entries 15:47 (1), 15:51 and 17:05). On distrust edges, every method differs significantly from exact retraining on at least one graph. Left on distrust edges, mnat (trace 56.3 and 178.8): fine-tuning 60.9* and 213.1*,
   label flipping -21.3* and 80.6*, ascent -86.1* and -59.3, push -997.7* and -1739.4*, GNNDelete -938.2* and -829.0*, influence 60.7* and 111.0 (* p < 0.05 after Holm). Over all edges label flipping leaves 2.0 and 1.5, not significant.
   A second program that shares no code with analyze.py gives the same removed, kept and left for all six methods on both graphs.
   GNNDelete: its operators replace the states of 95% and 98% of the deleted users and of 0% of the users whom the base never saw, and its models predict trust for more than 99.9% of the deleted users' edges. Its values of left
   are therefore described as damage and not as a trace. The definition was not changed.
2. Exact current graph with control (entry 15:50). Difference between the current graph and the control: stranger -0.001 [-0.003, 0.002] and -0.001 [-0.005, 0.003], acquaintance 0.000 and -0.004, observer 0.031* and 0.035*, insider 0.014* and 0.027*.
   The success of the stranger on the exact current graph (0.505) is the same for a retrain that was trained on the user and is no evidence about the user's edges.
3. One client with fewer rounds: after 9 rounds the held-out MCC differs from 50 rounds by 0.023 [-0.033, 0.078] and -0.024 [-0.058, 0.010]. Too many steps are not the reason for its lower MCC.
4. Observer on the new users: 0.505 [0.497, 0.512] and 0.510 [0.496, 0.524], not significant. Insider 0.509 [0.501, 0.517] and 0.508 [0.496, 0.521].

### 2026-12-24 21:48: additions after a second round of review; all results above were known, no result of the new runs, except as stated in points 2 and 3

1. Search for distrust partners (`search`, `search_leak`, `search_current`). S6 and S7 search for trust partners, but the trace that repeats is the one on distrust edges. New: the stranger and the acquaintance plant a
   distrust edge and rank the candidates by the lowest trust logit after subtracting the logit under the reference. Positives are the partners who are linked to the user by distrust ratings only and are not audited. Candidates, places,
   features and the acquaintance's known half are those of S6 and S7. Four tests: stranger and acquaintance on both graphs, arm N, all 96 splits, crossed permutation test, two-sided, Holm over the four. Checks of
   the power, 24 splits each: weights 3, 10 and 30. On BitcoinAlpha the distrust trace does not grow with the weight, so longer training (16 splits, 100 and 150 rounds) is a second check on both graphs. Descriptive: the second set of users
   (24 splits), the exact current graph with its control (48 splits), and the released models of all methods (24 splits). The result goes into Table 4 and the abstract whatever it is.
2. Settings of the unlearning methods (`tuned`). So far every method had one setting. Now each of the five methods has four or five (SETTINGS in unlearn.py): fine-tuning and label flipping with learning rate 0.001 or 0.01, and with 10 or 100 epochs; gradient
   ascent with learning rate 0.001, with one tenth of the ascent, and with the stopping rule checked only after the first step (both learning rates); GIF with 10, 30 and 300 iterations; GNNDelete with the loss of the authors' code. That loss compares the node states after every
   layer. Our first version compared the predictions for edges. Four variants of it: operators that start at 1/1000 with learning rate 0.001 or 0.01, and operators that start at the identity (a line that is commented out in the authors' code) with alpha 0.5 or 0.1.
   Selection: per graph and method, the setting with the highest mean utility (MCC on the later edges that touch no audited user) over the 30 requests of splits 24 to 29, which no rating uses. Table 5 rates the selected setting on splits 0 to 23 with the definitions
   and tests of 15:47 and 15:51 (Holm over the six rows of the table). The confidence push is a control and stays as it is. Every setting is rated and reported in the appendix, the first ones included.
   Known when this was written: the utility of about 30 candidate settings after one request (split 24, group 0) on BitcoinOTC. GNNDelete had an MCC of 0.00 to 0.12 with the loss on predictions, whatever the learning rate, the start and alpha, and of 0.46 to 0.50 with the loss of the authors' code
   (original model 0.48). The collapse that we reported for GNNDelete is therefore a consequence of our first loss. The text on GNNDelete will be corrected.
3. IDEA's own method (cases/idea_method.py; 48 splits on Cora, CiteSeer and PubMed with SGC, 48 on Cora with GCN). IDEA's update is applied to the original model for the whole forget set, with and without the Gaussian noise of standard deviation 0.6 that the authors add, and goes through the same attack as the
   original model and the exact retrain. The public code does not store the posteriors that the attack reads. The attack therefore runs on four forms of them (probabilities, output of the last layer, log-softmax, softmax applied twice). Reported: the scores on probabilities next to the published ones, and the form
   whose score for the original model is closest to the 0.711 that the authors note, with its range. Known when this was written: split 0 on Cora and CiteSeer (0.858 and 0.774 for the released model on probabilities, 0.870 and 0.835 for the retrain).
4. Small requests (`tuned` with a size). GNNDelete with the first setting and with the selected one for requests of 1 and of 5 users with trained edges, drawn at random from each group (24 splits). Reported: utility, share of users reached, removed, kept and left on distrust edges.
5. Stored results, new readings. (a) The distrust trace per user of the first set, 96 splits: median, share of the sum that belongs to the top tenth (users ranked on the even splits and summed on the odd ones, and the reverse, averaged), rank correlation of the two halves, rank correlation with the number of
   distrust edges (interval by bootstrap over users), number of users whose own trace is significant. The test per user permutes the five models within every split, 100,000 draws, two-sided, Holm over the users with distrust edges. (b) Withheld edges: the trace in and out of the loss over the same users, that is
   users who have distrust edges of both kinds in that split, and over all users with an edge of the kind. (c) Gradient ascent: requests that stop before the first step apart from the others. (d) Success at a low false-positive rate for the insider (per user) and the observer
   (per edge): the threshold is the one that flags 1% of the negatives. For the insider the negatives are pairs of models that both hold the user, for the observer they are the user's trust edges. The rate of true positives is given for the user's own pair and for pairs that both hold the user.
   (e) An observer who may reverse the ranking and also uses the reference alone: the edges are ranked by the reference's trust logit plus lambda times the difference between the released model and the reference. Lambda is chosen on a grid from -4 to 4 for the best mean AUC on the other 23 splits. Reported: the gain over the
   reference alone on the pairs that concern the user, minus the gain on the pairs that do not. If a success below one half is a leak in reverse, this difference is positive.
6. One client with averaged weights (`central_average`, 24 splits per graph). The four clients' model is an average of weights in every round, that of one client is not. The mean of the single client's weights over the last 10 and the last 25 of 50 rounds is scored on the held-out edges next to its last
   weights and to the four clients. The five earlier splits are among the 24.

### 2026-12-24 22:02: a further reading of stored results, prompted by result 5(a) above

Known when this was written: a tenth of the users carries most of the distrust trace (split halves: 92% on BitcoinOTC, 65% on BitcoinAlpha), and the median trace of a user is about 2 and 14 mnat. No adversary has been read for these users apart from the others.
7. Success against the users with the largest traces. The users with distrust edges are ranked by their distrust trace on the even splits, and the success of the insider, of the observer and of both searches (trust partners, and distrust partners once those runs are done) is read for the top tenth on the odd
   splits, and the reverse. Reported: the mean of the two halves with a t interval over the 96 splits, and the same for the other users. The insider is read on all trained edges, as before, and on the distrust edges alone. The reading was not planned before the results of the first set were known, and the
   text will say so. The same is done for the second set (24 splits, 12 and 12).

### 2026-12-24 22:28: the selected settings, recorded before any rating of a new setting was read

8. Mean MCC over the 30 requests of splits 24 to 29. The best setting of each method, per graph, goes into Table 5 (point 2 above).
   bitcoinotc (original model 0.461):
     finetune: **finetune_short** (short 0.445, slow 0.439, fast 0.381, plan 0.357, long 0.356)
     flip: **flip_short** (short 0.476, slow 0.474, plan 0.473, fast 0.469, long 0.416)
     ascent: **ascent_slow** (slow 0.456, slowstep 0.455, plan 0.449, step 0.448, weak 0.393)
     gnndelete: **gnndelete_stateidkeep** (stateidkeep 0.435, state 0.334, statefast 0.315, stateid 0.292, plan 0.002)
     influence: **influence_10** (10 0.450, 30 0.406, plan 0.400, 300 0.339)
   bitcoinalpha (original model 0.300):
     finetune: **finetune_long** (long 0.312, plan 0.310, slow 0.308, short 0.300, fast 0.297)
     flip: **flip_slow** (slow 0.320, plan 0.319, long 0.318, fast 0.314, short 0.308)
     ascent: **ascent_step** (step 0.310, weak 0.309, plan 0.305, slowstep 0.304, slow 0.304)
     gnndelete: **gnndelete_state** (state 0.311, stateidkeep 0.298, stateid 0.297, statefast 0.294, plan 0.015)
     influence: **influence_10** (10 0.341, 30 0.340, plan 0.286, 300 0.174)
   Further runs on the selected settings, 24 splits (0 to 23): the stranger and the acquaintance in both searches (`leak ... 1 1` and `leak ... 0 1`), the usual link attack (`link ... 1 1`), and GNNDelete for requests of 1 and 5 users.
   The other readings of released models (observer, insider, their contrasts, removed, kept, left, later edges, MCC) come from `tuned` and `rating_tuned`. Tests and corrections are those of Tables 5, 8 and 9.

### 2026-12-24 22:51: a further reading of the search for distrust partners

Known when this was written: the results of the search on BitcoinAlpha (stranger 0.516 [0.509, 0.524], acquaintance 0.509 [0.500, 0.518]) and that a placebo user, who never existed, gets the same success as the deleted user there (0.516). The results on BitcoinOTC were not known.
9. The success of the stranger and of the acquaintance minus the success with an edge that starts at the placebo user, per split and user, with the crossed permutation test (null value 0). It says whether the attack reads anything about the deleted user beyond the reputation of the candidate. Both graphs, all
   arms and the second set. The placebo itself was one of the planned controls (Section 4.5), the direct comparison was not.

### 2026-12-24 23:26: runs that are left out

10. The search for distrust partners on models released by the first settings (144 runs of `leak`, point 1) is not run. Table 5 rates the selected settings, and this search is run on those. None of the 144 runs was started.

### 2026-12-25 02:35: results of point 6 (averaged weights), one more reading of these runs, and the processors

11. Point 6 on 24 splits. Held-out MCC of the single client: 0.215 (BitcoinOTC) and 0.299 (BitcoinAlpha) with its last weights, 0.212 and 0.302 with the mean of the last 10 rounds, 0.227 and 0.308 with the mean of the last 25; four clients 0.297 and 0.335.
   The mean over 25 rounds gains 0.012 [-0.002, 0.025] and 0.009 [0.003, 0.015], the gap to four clients is 0.082 and 0.035. Averaging over rounds explains a small part of the gap.
   Added after this result: the same table for the edges in the loss, so that the whole paragraph on one client uses 24 splits instead of five. Only the runs with fewer rounds stay at five splits.
12. Processors. We use two types of machine. The runs of point 6 repeat the last weights of the five earlier single-client splits per graph. Nine of the ten are identical bit by bit. Split 3 on BitcoinOTC is not (logits differ by 4.4 on average, held-out MCC 0.194 and 0.183): it ran on the other type of processor
   the first time. Rounding differs there and grows during training. Six stored models of arm N with four clients (three per graph) were therefore trained again on the other type of processor: all six are identical bit by bit, as was the one checked on 2026-12-23. The main analysis does not depend on the processor.
   The entry of 2026-12-23 05:45 ("All stored models can now be reproduced") holds for the four-client models. For the single client it holds on the same type of processor.

### 2026-12-25 03:26: the usual link attack with a reference, on the current graph of another group

Known when this was written: with a subtracted reference, the usual link attack reaches 0.509 [0.507, 0.512] on BitcoinOTC and 0.503 [0.500, 0.507] on BitcoinAlpha (48 splits), and 0.505 and 0.502 at weight 30. It runs on the exact current graph, where the exact retrain has the advantage for which
`current_control` was added. An independent reading of the draft asked whether the value on BitcoinOTC says anything about the deleted user. No result of the new runs was known. To check the code, the stored attack was repeated on the graph of the user's own group for some users of splits 3 and 40 (identical).
13. The same attack on the current graph of the next group, which also lacks the user's own edges. The reference is the retrain without that group, which was trained on the user, and the released models are the three that lack neither group. 48 splits per graph. Reported: the success on both graphs and their difference
   with a t interval over the splits and a single t test, as for `current_control`. Only the difference counts as evidence about the user.
14. Corrections of the text after the independent reading. Section 6.2 had described the later analysis on distrust edges as the planned test S1. The planned test compares the two kinds of edges over both labels, and its values are those of Table 4, which did not change. The other corrections concern wording. No stored
   result and no table changed.

### 2026-12-25 03:50: the placebo user for the users with the largest traces

Known when this was written: all results on the exposed users, and that the placebo user succeeds as often as the stranger over all users of BitcoinAlpha.
15. For the tenth of the users with the largest traces, the success of the stranger in the search for distrust partners is compared with that of an edge from the placebo user (stored scores, no new runs). Computed after the other results on these users, so it is descriptive. Result: 0.524 against 0.523 (BitcoinOTC) and
   0.615 against 0.614 (BitcoinAlpha) in the first set, 0.504 against 0.505 and 0.548 against 0.550 in the second. The differences are not significant. Section 6.3 says so.

### 2026-12-25 04:02: result of point 13

Known when this was written: all results named above.
16. The 96 runs of point 13 are complete (none failed). With a subtracted reference, the usual link attack reaches 0.507 [0.505, 0.510] on the current graph of another group on BitcoinOTC and 0.505 [0.501, 0.510] on BitcoinAlpha. The difference between the graph of the user's own group and this graph is
   0.002 [-0.001, 0.005] (p = 0.17) and -0.002 [-0.008, 0.003] (p = 0.42). The value of 0.509 on BitcoinOTC is therefore no evidence about the deleted user. Section 6.3 and Appendix G say so. Eleven of these runs (BitcoinAlpha split 7, BitcoinOTC splits 0 to 9)
   were done twice and agree bit by bit.

### 2026-12-25 04:41: results of the last runs of point 4 (small requests, first setting of GNNDelete)

Known when this was written: all results named above.
17. The runs of the first setting for requests of one and of five users are complete on 24 splits (960 runs, none failed). Point 4 planned them, and they ran last because the rating uses the chosen setting. MCC of the released models: 0.145 [0.129, 0.160] and 0.260 [0.239, 0.281] for one user,
   0.035 [0.027, 0.042] and 0.086 [0.071, 0.101] for five (BitcoinOTC, BitcoinAlpha); for whole groups it is 0.002 and 0.015 on the six splits that decide the choice. The loss on edge predictions therefore costs utility even for one user, and more with the size of the request. In the chosen settings the MCC is 0.430 and 0.305, 0.416 and 0.303.
   On distrust edges, nothing that the chosen settings remove is significant (p between 0.43 and 0.78). Appendix G says both. With these runs, every task of the plan has a result (23,391 of 23,391).

### 2026-12-25 06:32: further readings of stored scores after a third round of review; no new runs

Known when this was written: all results named above. Points (a) to (c) were first computed in a scratch script on this day, before this entry was written, so their values were known. Point (d) had not been computed.
18. Four comparisons that the text states without an interval, or leaves out. All use stored scores, the 24 splits of Table 5 and the chosen settings, and t intervals over the splits. None of them is part of a family.
   (a) Usual link attack: the paired differences of its AUC between the five methods, because the paper says that fine-tuning comes first.
   (b) What the methods leave: the paired differences between the methods, over all edges, trust edges and distrust edges.
   (c) Search for distrust partners on the released models: success on the model that unlearned the user minus the success on the models that unlearned others, next to the value that exact retraining gives on the same splits. (For exact retraining this value is 0.5 minus the success of the main analysis.) So far the text only said that the changes are not significant, which does not show that the search survives a method.
   (d) Insider with a reference that never saw the user: the success after each method minus the success on the original model, on the splits that both have.
   The text also gives an interval for the stranger's success after 150 rounds, which point 1 had already produced.
19. Words. The paper now says "node" where this plan says "user", "distrust edge" where it says "distrust rating", and "label" for the value of an edge. Nothing else about the design changes.


### 2026-12-25 07:22: two more readings of stored scores while the text was checked against the results; no new runs

Known when this was written: all results named above and both results below. They are descriptive and part of no family.
20. The first row of the lower part of Table 9: what exact retraining gives in the contrast of the released models, for all adversaries and both searches, on the same 24 splits. After the own request, the released model is then the reference itself, so its success is 0.5 and the entry is 0.5 minus the success of the main analysis.
   Section 6.4 uses it: only for GNNDelete and for the influence update does the stranger's success differ from exact retraining in a single test.
21. Longer training: the paired difference between the trace after 150 (and after 100) rounds and the trace after 50, on the 16 splits that both have (same groups, feature draws and starting weights), with t intervals. The reason was a sentence that said "longer training leaves more" next to the values for distrust edges only.
   After 150 rounds the trace over all edges is larger by 11.4 [4.3, 18.4] mnat on BitcoinOTC and 11.8 [2.5, 21.1] on BitcoinAlpha. On distrust edges the differences are 31.1 [-10.8, 72.9] and 59.9 [-53.9, 173.7], which is not significant. Section 6.2 gives the increase over all edges, and Appendix G says for which kinds of edges it is significant.

### 2026-12-25 08:25: the direction of the distrust edges in the search for distrust partners

Known when this was written: all results named above, and the numbers of partners below. No success by direction was known.
22. The search for distrust partners counts a partner whatever the direction of the distrust edge. On BitcoinOTC, 338 of the 637 partners were distrusted by the audited user and 299 only distrusted the user; on BitcoinAlpha the numbers are 89 and 31 of 120. An independent reading of the draft asked whether the text may then
   say that the stranger learns "who was distrusted". The stranger's search is therefore scored again on the stored models of arm N (splits 0 to 95, and 96 to 119 for the second set; no training) with (a) only the partners that the user distrusted and (b) only the partners that distrusted the user without being distrusted back
   as positives. Score, planted edge and negatives stay the same. Reported: both successes and their difference with the permutation test of the main analysis. This is descriptive and part of no family. The wording follows the result: "who was distrusted" stays only if (a) succeeds where the whole search succeeds. Otherwise the
   text says "who had a distrust edge with a deleted node".

### 2026-12-25 08:36: results of point 22

Known when this was written: all results named above.
23. All 240 scorings are complete (none failed), and the success over all partners equals the stored one exactly. On BitcoinAlpha (first set, 96 splits), the stranger finds the partners that the user distrusted with 0.511 [0.502, 0.519] (p = 0.011, 25 users) and those that only distrusted the user with 0.521 [0.509, 0.532] (p = 0.0002, 20 users).
   For the five users with both kinds, the difference is -0.006 [-0.033, 0.022] (p = 0.68). In the second set (24 splits), neither direction is significant alone: 0.508 [0.492, 0.524] and 0.517 [0.496, 0.537]. On BitcoinOTC, where the whole search fails, both directions fail as well: 0.502 [0.497, 0.506] and 0.503 [0.498, 0.509]
   in the first set, 0.498 [0.488, 0.508] and 0.492 [0.480, 0.504] in the second.
   Wording: by the rule of point 22, "who was distrusted" could stay, because (a) succeeds. The text says "who had a distrust edge with a deleted node" all the same, because (b) succeeds as well and the 1.6 points in the text cover both kinds. This is the weaker statement of the two.

### 2026-12-26 04:31: a figure instead of Table 5; no new runs, results or tests

24. The paper now shows what the methods leave as Figure 3 instead of Table 5. The figure draws the same stored results with the same tests and corrections. All later tables and the last figure therefore have new numbers: the old Tables 6 to 10 are Tables 5 to 9, and the old Figure 3 is Figure 4.
   The entries above keep the numbers of their time. Figure 1 now also shows results for BitcoinOTC that Figure 3 repeats: the usual link attack on the original model, after fine-tuning and on the exact retrain, and the trace on distrust edges before and after fine-tuning.

### 2026-12-26 06:58: what exact retraining leaves, measured instead of assumed; written before any of these models was trained

Known when this was written: all results named above. No model without two groups existed, and no value of b was known.
25. So far "left" was compared with 0 and the success of the observer and of the insider with 0.5, as if both held for exact retraining by definition. The definitions of 2026-12-23 15:47 do not guarantee this. For exact retraining, F(o, g) is a model without group g, and F(r_j, j+1) is a model without
   the groups j and j+1. Let T1 and T2 be the expected trace of a user in models that lack one and two random groups. Then removed = T1, kept = T1/4 + 3 T2/4, and left = b = (M-2)/(M-1) (T2 - T1) = 0.75 (T2 - T1) on average. This is 0 only if a second missing group does not change the trace.
   (a) Runs (`train_two`). In each of the 96 splits of arm N, both graphs, five more models are trained from scratch as in arm N. Model j lacks all edges of the groups j and j+1 (mod 5). Groups and feature draw are those of the split, and model j starts from the weights of the arm N model without group j. 480 models per graph,
       in the order of the splits, so that complete splits come first. If the time does not suffice, the first 48 or more complete splits are used. The number of splits is not chosen by looking at a result.
   (b) Estimate. With the centred fits of analyze.py (class means over the audited users, per model and kind of edge), for every user u and split:
       T1 = mean fit in the four models of arm N that were trained on u, minus the fit in the one that lacks u;
       T2 = mean fit in the three new models that were trained on u, minus the mean fit in the two that lack u;
       b = 0.75 (T2 - T1). Mean over the users that have such edges, then over the splits, with a t interval over the splits. Kinds of edges: all, trust and distrust edges (trained), and later edges.
   (c) Observer and insider (`rating_two`). Exact retraining goes through the code of 15:51 as one more method: W(u, j) has the arm N model without j as the released model and the new model without j and j+1 as the reference. The success over the 96 splits, with a t interval, replaces 0.5.
   (d) Comparisons. Each of the five methods in the selected setting, the confidence push and the original model are compared with (b) and (c) instead of 0 and 0.5. With r rating splits among n baseline splits (24 of 96, for the observer and the insider on the original model 48 of 96):
       D = mean over the rating splits of (value - (r/n) b) - (1 - r/n) mean of b over the other splits, which is the mean value minus the mean of b over all n splits. The two parts use different splits, so their squared standard errors are added. t test with r-1 degrees of freedom, interval from the same t distribution.
       Holm over the six methods per graph and column, as before. The original model and all comparisons in Tables 7 and 9 that are single tests stay single tests.
   (e) Decision rule. "No method matches exact retraining" stays only if each of the five methods differs from exact retraining in at least one of the four columns "Trace left" of Figure 3 (all edges and distrust edges, two graphs) after Holm's correction over all 24 tests (six methods times four columns). Otherwise the paper
       states how many methods differ, everywhere.
   (f) Checks. T1 on the 24 rating splits must be 9.3 and 56.3 mnat on BitcoinOTC and 18.3 and 178.8 on BitcoinAlpha (all, distrust edges). The definitions of kept, removed and left, applied literally to the new models, must agree with b: paired difference per split, t test over the splits, Holm over the eight combinations of
       graph and kind of edge. A complete enumeration of small designs with arbitrary fits checks the formula and the estimator (tests/check_theorem.py). The stored arrays must show that every new model was trained without the two groups.
   (g) Stop. The work stops for a report to the authors before the paper is changed if |b| is more than 15% of the trace T1 (96 splits) in any of the four columns "Trace left" of Figure 3, or if the decision rule (e) fails. For trust edges and later edges, b and T1 are reported next to each other. The later edges have a trace near 0, so a share of it means little.
   Every outcome is reported. The test does not change after the results are known.

### 2026-12-26 07:55: results of point 25

Known when this was written: all results named above and below. Point 25 was not changed after its results were known.
26. All 960 models and 192 readings are complete (none failed), 96 splits per graph. The runs took from 07:01 to 07:53 on this day. T1 on the 24 rating splits is 9.3, 56.3, 18.3 and 178.8 mnat as required. The literal definitions agree with b (all p = 0.58 or higher after Holm). A second program without shared code gives the same T1, b, D and p.
   (a) What exact retraining leaves, b in mnat with 95% interval: BitcoinOTC all edges -0.4 [-1.7, 0.9], trust 0.4 [-1.7, 2.4], distrust 1.3 [-6.5, 9.1], later -0.5 [-3.0, 1.9]; BitcoinAlpha all edges 1.9 [-0.8, 4.7], trust 4.0 [-0.2, 8.3], distrust 15.0 [-6.7, 36.6], later 1.0 [-4.0, 6.0].
       Observer 0.498 [0.492, 0.504] and 0.499 [0.488, 0.510], insider 0.495 [0.489, 0.502] and 0.498 [0.489, 0.508]. No value differs significantly from 0 or 0.5.
   (b) Stop rule: in the four columns "Trace left" of Figure 3, b is -4%, 2%, 11% and 9% of T1. For the trust edges of BitcoinAlpha it is 23%. Point 25 (g) limits the rule to the four columns, but the authors' instruction says "any column", so the work stops for a report before the paper is changed.
   (c) Decision rule: it holds. After Holm's correction over all 24 tests, fine-tuning differs in three of the four columns, label flipping only on the distrust edges of BitcoinAlpha (p = 0.024), gradient ascent and GNNDelete in three, the influence update in four.

### 2026-12-26 22:25: the measured baseline in the paper; no new runs or tests

Known when this was written: all results named above.
27. Figure 3 and Tables 7 and 9 now compare every method and setting with the measured value of exact retraining, with the tests of point 25 (d), instead of 0 and 0.5. Figure 1 (e) shows the measured 1.3 mnat. Statements that change:
   (a) Over all edges on BitcoinAlpha, fine-tuning (p = 0.081) and label flipping (p = 0.109) no longer differ after Holm's correction in the column. "All five methods, over all edges on both graphs" became a list of the methods and columns that differ.
   (b) "Every method leaves something significant on at least one of the graphs in every setting, except the influence update" does not hold against the measured value. Fine-tuning with the learning rate 0.01 differs on neither graph, over all edges and on distrust edges, in single tests. Section 6.4 says so.
   (c) After label flipping on BitcoinAlpha, the observer's success (0.476) is no longer significantly below that of exact retraining. The insider's success after gradient ascent on BitcoinAlpha still is.
   (d) For requests of one and five users, what exact retraining leaves was not measured, so those values are still compared with 0. Appendix G says so.

### 2026-12-27 04:21: the observer's logits are no longer centred; no new runs

Known when this was written: all results named above. The reading without centring was planned next to S9 on 2026-12-23 at 03:26, and its values for the planned test (0.512 and 0.522) were already in Table 8. The other values below were computed before this entry was written, so this change is not blind to its results.
28. Reason: the observer (S9) is defined as an adversary who does not know the labels. S9 centred the logits per model and class, so each attacked edge was shifted by the mean of its own hidden class. A real observer cannot do this. From now on the observer compares the logits as they are.
   (a) What changes: every result of the observer, computed again from the stored trust logits. This covers S9 in both sets of nodes, the doses, the exact current graph and its control, the original model, exact retraining, all methods and settings, the 1% rate, the tenth of the users with the largest traces and the reversed ranking.
       Splits, permutations, tests and corrections stay as they were, and S9 stays in its Holm family. Nothing was trained. The insider and the trace stay centred. The planned version of S9 stays in Table 8, in the row "Class centering switched", next to the insider without centring.
   (b) Theorem 4.2 covers this version only if a shift of a model is the same for both labels. The enumeration in tests/check_theorem.py has this case: the test is exact with such a shift, and it is not exact with a shift that differs between the labels. The planned version allows such a difference. Both versions give the same success in the planned test.
   (c) Results, planned version first, then the new one, BitcoinOTC and BitcoinAlpha. S9: 0.512 and 0.522, unchanged. Second set: 0.505 and 0.510, now 0.504 and 0.511, not significant in either version. Weight 30: 0.532 and 0.558, now 0.533 and 0.557. Exact current graph: 0.529 and 0.534, now 0.530 and 0.534; minus the control: 0.031 and 0.035, now 0.032 and 0.032.
       Original model: 0.514 and 0.522, now 0.516 and 0.518. Exact retraining: 0.498 and 0.499, now 0.498 and 0.498. Tenth of the users with the largest traces: 0.540 and 0.601, now 0.539 and 0.603. 1% rate: 0.9% and 0.6%, now 0.9% and 0.5%.
   (d) Decisions that change. Against exact retraining, none after Holm's correction. In the lower part of Table 8 (difference to the original model), exact retraining on BitcoinAlpha is now significant in a single test (p = 0.026, before 0.064), and gradient ascent on BitcoinOTC and the confidence push on BitcoinAlpha no longer are after Holm's correction
       (0.067 and 0.22, before 0.007 and 0.002). Reversed ranking: GNNDelete and the influence update are no longer significant on BitcoinOTC, and the influence update now is on BitcoinAlpha.
   (e) Statements that change: the adversaries who know the edges gain "one to three points" instead of "one to four", up to 3.2 instead of 3.5 on the current graph.
   All results that do not involve the observer are identical to the last digit (53,396 stored values compared).

### 2026-12-27 10:44: two more corrections for several tests, and claims no stronger than their tests; no new runs

Known when this was written: all results named above, and the corrected p-values below. The corrections are therefore not blind to the results. Both make the paper claim less.
29. A last reading asked where a claim of the paper is stronger than its test. Two groups of tests that belonged to no family are now corrected with Holm's method:
   (a) The search for distrust partners on released models against exact retraining (point 18 (c)): 12 comparisons per graph, for both adversaries, the five methods and the confidence push. On BitcoinAlpha, the stranger's result after GNNDelete goes from p = 0.012 to 0.120, after the influence update from 0.008 to 0.090 and after the confidence push from 0.005 to 0.062.
       None of the 12 differences is significant any more. The paper no longer says that this leak survives GNNDelete and the influence update, but that the data cannot tell. On BitcoinOTC, no difference is significant with or without the correction.
   (b) The observer who may reverse the ranking (point 5 (e)): the five methods and the confidence push on one graph. Only GNNDelete on BitcoinAlpha stays significant (p < 0.001). There, the influence update goes from 0.018 to 0.070 and the confidence push from 0.014 to 0.070. On BitcoinOTC, nothing is significant with or without the correction.
   (c) Other claims that rest on tests without a correction now say "in single tests", and Section 5 says that single tests are not corrected. The planned tests, their families, their results and all estimates and intervals stay as they were.
