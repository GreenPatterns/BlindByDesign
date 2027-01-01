# Reproducibility

**Contents:** [What repeats exactly](#what-repeats-exactly) · [How large may differences be](#how-large-may-differences-be) · [What we verified for this release](#what-we-verified-for-this-release) · [What is not verified](#what-is-not-verified) · [Details that the paper leaves out](#details-that-the-paper-leaves-out) · [Randomness](#randomness) · [Statistics](#statistics)

## What repeats exactly

| Step | Repeats | Checked by |
| --- | --- | --- |
| Archived scores → all numbers, tables and plots | exactly, digit by digit | `scripts/reproduce.py` |
| Archived models → archived scores | up to rounding in single precision (2e-6) | `tests/known_answers/check_stored_models.py` |
| Graph → models of four clients, unlearning methods | bit by bit with the pinned packages, also on the two types of processor that we used. The influence update can differ by rounding (6e-6) | `scripts/quick_experiment.py`, `scripts/retrain_model.py`, `check_repeat.py` |
| Graph → model of a single client (Appendix F) | bit by bit on the same type of processor only. On another one, a single model can differ clearly, so compare averages over splits | |
| Published evaluations | bit by bit on the same type of processor; small differences on another one | `check_repeat.py`, `scripts/run_published.py --compare` |
| Guardian in Table 2 | no: the training code of its authors sets no random seed | |

Sums of floating-point numbers depend on their order, and processors order them differently. Such differences start in the last digit and can grow during training.

## How large may differences be?

- **Levels 1 to 3, numbers of the paper:** no difference is acceptable. Nothing is random in these steps.
- **A retrained model against the archive:** we expect "the same, bit by bit". With other library versions or processors, trust logits may differ. Then compare averages, not single models.
- **A repeated experiment against the paper:** with our seeds, new estimates should be almost the same. With other seeds and all splits, the difference between your estimate and ours should be below 1.4 times the half-width of our 95% interval in 95% of the cases, because both estimates vary.
- **Small experiments:** with 2 to 4 splits, values and p-values vary strongly. They show that the code works and nothing else.
- **Published evaluations on another type of processor:** for one split each, we saw no difference for IDEA, AUCs within 1e-6 for Lethe, and for GNNDelete AUCs within 1e-4 and membership ratios within 0.005. The 95% interval of that ratio in Table 3 is ±0.0098.
- **Guardian:** the spread of its scores was 13.9 in the paper and 13.9 to 15.4 in four more runs. The finding, a score change of 0, did not vary.

## What we verified for this release

Environment: Linux (Red Hat-compatible, version 8, glibc 2.28), AMD EPYC 7000 series, Python 3.10.14 with the versions in `constraints.txt`.

| Check | Result |
| --- | --- |
| All numbers and plotted values from the archived scores, in a fresh installation | 4,180 of 4,180 numbers and all values in Figures 2 to 4 agree with the paper |
| The same numbers with Python 3.11 and 3.12 | 4,180 of 4,180 agree |
| The plots, drawn with the fonts of the paper | the markers, bars and texts of Figures 2 to 4 are at the same places as in the paper |
| Permutation and t tests side by side (`two_tests.md`) | the same file |
| The two main traces of Table 4 with `independent_check.py`, both graphs | agree with Table 4 |
| Known-answer tests (`scripts/run_tests.py`) | 39 of 39 pass, among them one training round with all four clients against the original loop, and the error rate in 100,000 simulated data sets |
| The 24 archived models give their archived scores | largest difference 2e-6 |
| One complete split of BitcoinAlpha again from scratch: 154 runs of all kinds, from training over unlearning to the attacks | 138 of 143 archived results come out identical, bit by bit. One influence update, and one result that reads it, differ by at most 8e-6. The three results of single-client models differ clearly, as explained above |
| Ten more models of BitcoinAlpha (splits 2 and 3) | identical, bit by bit |
| Published evaluations, one split each, run again | IDEA on Cora: identical. Lethe (easy) and GNNDelete on DBLP: differences as listed above |
| Our versions of the published evaluations against the code of their authors (`check_evaluations.py`) | agree up to 1e-6 |
| The four blind attacks of Table 2, one graph each, trained and run again | TrustGuard, Guardian, the signed GCN and IDEA: score change at most 1e-15 |
| TrustGuard on BitcoinAlpha, split 0, six models trained again | identical scores |
| Both graphs made again from the SNAP downloads | identical files |
| An unlearning method and a graph of our own, as in [EXTENDING.md](EXTENDING.md) | run from start to end |
| Steps of the Dockerfile inside its base image (Debian 12), without the image build itself | the installation, the smoke test, and Table 4 and Figure 4 pass (Python 3.10.22) |

## What is not verified

- We did not repeat the other runs of the paper (1,395 core-hours) for this release. Their scores are archived.
- The archived running times (Section 8 of the paper) were measured during the original runs. The single times are not archived, only their means.
- The entries of the survey (Table 5) come from reading the papers. Only the counts can be recomputed.
- We could not build the Docker image, because our machines have no container engine. We ran its steps one by one in the base image.
- macOS, Windows, ARM processors and GPUs are untested.

## Details that the paper leaves out

The code is the reference for these points. None of them changes a number of the paper.

**Input features**

- The features of a node are its random draw, averaged with the smoothed draws of `floor(5 / (degree + 1))` steps, at least one (`degree` counts the node itself). So only nodes without edges get a second step. The average then has three terms for *all* nodes as soon as the graph has one node without edges, and two terms otherwise. The original model is trained on a graph without such nodes, and every model after a deletion on a graph with
  some. Deleting a single node therefore changes the features of all nodes a little (on average by 0.08 standard deviations; the cosine between old and new features is 0.995). This does not affect the crossed test, because its five models are trained and read in the same way. It is part of the difference between the original model and a retrain.

**Adversaries**

- The placebo node gets a new row of features. For the acquaintance, who puts known edges back, the features of its known partners still contain the old row.
- The "gradient norm" in Table 8 is the negative logarithm of the norm.
- The snapshot of a planted edge is chosen on the input graph of the test. In the planned tests, this graph still has the edges of the other nodes of the group.
- The observer and the insider on the original model use 48 splits, and the methods 24.

**Unlearning methods**

- GNNDelete keeps the node states after layer 1, 2 and 3 for the nodes within one, two and three hops of a deleted edge, without the endpoints of the deleted edges. Only the first setting, with the loss on predictions, uses the edges within two hops, at most 20,000 per client and epoch. Its optimizer has no weight decay, and the operators with the lowest training loss are kept.
- The confidence push has the epochs (30) and the learning rate (0.005) of fine-tuning.
- The influence update divides by 1.1 times the largest eigenvalue, estimated with 12 power iterations.
- Small requests draw their nodes among those with at least one trained edge.

**Analysis**

- In Table 7, *left* of exact retraining is computed from the models without one and without two groups (Proposition D.1), and *kept* is removed plus left. The version that follows Equations 8 to 10 literally has the same expectation and is in the results as `literal`.
- The values of exact retraining use all 96 splits, also the six that choose the settings of the methods. No method is rated on these six.
- The first set of audited nodes was drawn for earlier exploratory runs, by the rule that [data/README.md](../data/README.md#preprocessing) describes.
- The archive also holds readings that the paper does not report: the second attack of the Lethe code, the usual link attack with averaged probabilities, and models after 100 rounds.

**The plan.** [PLAN.md](PLAN.md) is the complete record of the plan and of every later change, with dates and reasons. Appendix F of the paper summarizes the changes. The entries keep the words and file names of their time; [ARCHITECTURE.md](ARCHITECTURE.md#names-in-the-paper-the-code-and-the-plan) translates them. We left out the time zone because of
the anonymous review. The plan has no public time stamp.

## Randomness

All seeds are fixed in `configs/design.yaml`. In short, for split *s* and group *m*:

| Random choice | Seed |
| --- | --- |
| five groups of audited nodes | 2027, 12, 23, number of the graph, *s* |
| random draw behind the input features, shared by all models of a split | 1000 + *s* |
| starting weights | 100000 + 10 *s* + *m*; *m* = 9 for the original model |
| withheld edges | 77, number of the graph, *s* |
| known half of the acquaintance | 5, node, *s* |
| other candidates of an adversary | node; the same in every split |
| permutation test | 1 |

Every run uses one core and one thread, so the order of sums does not change between runs.

## Statistics

- **Permutation test.** 10,000 draws. Its interval is the estimate ±1.96 standard deviations of the permutation distribution. It describes the variation between training runs for the audited nodes.
- **t interval over the splits.** Used for released models, which are not exchangeable. `results/reference/two_tests.md` has both tests side by side for every value.
- **Bootstrap over nodes.** It describes the variation between nodes, which is much larger.
- **Minimum detectable effect.** 2.8 standard deviations of the permutation distribution: a trace of this size is found with a probability of 80%.
- **Holm's correction.** Over the two graphs for the primary test, within each graph for the nine secondary tests, over the four tests of the later search for distrust partners, and over the methods for released models. Tests that the paper calls *single* are not corrected.
