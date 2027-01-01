# Experiments

This page describes every experiment of the paper: its purpose, its place in the paper, the command, the parameters, the expected result and how to read it. The [matrix in the README](../README.md#6-reproducing-every-result) is the short version.

**Two ways to reproduce an experiment.**

1. *From the archived scores.* `scripts/reproduce.py "<place>"` computes the numbers again and compares each one with the paper. It trains nothing, needs one or two minutes, and every number must agree exactly.
2. *From scratch.* `scripts/queue_runs.py` and `scripts/run_queue.py` train the models and run the attacks again. Each experiment below names its runs. [REPRODUCIBILITY.md](REPRODUCIBILITY.md#what-repeats-exactly) says how close new runs must come.

**The same for all experiments.** Inputs are in `data/`, parameters in `configs/`. Results of way 1 go to `results/reproduced/` (`numbers.json`, `tables/`, `figures/`, `report.md`), those of way 2 to `runs/<name>/`. One process needs one core and at most 3 GB of memory. Nothing uses a GPU.

**Contents:** [E1 Trace](#e1-do-models-keep-a-trace-of-a-nodes-edges) · [E2 Few nodes](#e2-who-carries-the-trace) · [E3 Robustness](#e3-does-the-trace-depend-on-the-statistic-or-the-training) · [E4 Blind attacks](#e4-are-the-usual-attacks-blind) · [E5 Range](#e5-can-published-evaluations-tell-a-good-method-from-a-useless-one) ·
[E6 Adversaries](#e6-what-can-an-adversary-read) · [E7 Dose](#e7-does-a-larger-trace-help-the-adversaries) · [E8 Unlearning](#e8-what-do-unlearning-methods-leave) · [E9 Settings](#e9-do-other-settings-or-smaller-requests-change-the-picture) ·
[E10 Released models](#e10-what-do-adversaries-read-after-unlearning) · [E11 Cost](#e11-cost) · [E12 One client](#e12-one-client-or-four) · [E13 Theory](#e13-are-the-theorems-and-the-test-correct) · [E14 Survey](#e14-what-do-papers-report) · [All runs](#all-runs) · [Names of runs](#names-of-runs)

---

## E1 Do models keep a trace of a node's edges?

| Item | Details |
| --- | --- |
| Purpose | The main result. Do models that were trained on a node's edges fit them better than models that were not? |
| Paper | Section 6.2; Table 4, tests 1 to 6 |
| Command | `python scripts/reproduce.py "Table 4" "Section 6.2"` |
| Without our analysis code | `make independent-check` (tests 2 and 3, first set) |
| Parameters | `configs/design.yaml`: 5 groups, 96 splits (`N`, `H`), 48 splits (`U`), 10,000 permutations, second set with 24 splits |
| From scratch | `--matching train__<graph>__N__`, `train__<graph>__H__`, `train__<graph>__U__`, `train__<graph>-new__N__`. The 960 models of tests 1 to 3 took 65 core-hours |

Expected, in mnat per edge:

| | BitcoinOTC | second set | BitcoinAlpha | second set |
| --- | --- | --- | --- | --- |
| All trained edges | 9.7±1.6, p < 0.001 | 2.5±2.7 | 18.3±2.9, p < 0.001 | 1.3±4.6 |
| Trust edges | 10.3±2.5, p < 0.001 | 0.1±4.4 | 17.9±4.6, p < 0.001 | -4.1±7.4 |
| Distrust edges | 54.7±8.6, p < 0.001 | 63.9±18.0 | 159.4±23.0, p < 0.001 | 83.5±38.4 |

**How to read it.** A positive trace with an interval above 0 means that the models hold information about the node's edges. Only the trace on distrust edges appears again in the second set of nodes, which no earlier run had read. So the claim of the paper is about distrust edges only.

## E2 Who carries the trace?

| Item | Details |
| --- | --- |
| Purpose | Is the trace spread evenly, or do a few nodes carry it? |
| Paper | Section 6.2; Figure 4; Appendix G |
| Command | `python scripts/reproduce.py "Figure 4" "Section 6.2"` |
| Runs | none of its own; it reads the models of E1 |

**Expected.** The tenth of the nodes with the largest traces holds 92% (BitcoinOTC) and 65% (BitcoinAlpha) of the trace on distrust edges, measured on the other half of the splits. 10 and 8 nodes have a significant trace of their own (filled markers in Figure 4).

## E3 Does the trace depend on the statistic or the training?

| Item | Details |
| --- | --- |
| Purpose | Ablation: other statistics (no centering, centering by degree, aligned logits, margin) and other training (no class weights, 150 rounds) |
| Paper | Table 6, Appendix G; controls of Section 4.5 |
| Command | `python scripts/reproduce.py "Table 6"` |
| Parameters | `configs/design.yaml`, kinds `U` (48 splits) and `L` (16 splits) |
| From scratch | `--matching train__<graph>__U__`, `train__<graph>__L__` (the latter continues the models of E1) |

**Expected.** The trace on distrust edges is significant in every row, between 52.5 and 92.6 mnat on BitcoinOTC and between 143.5 and 255.3 on BitcoinAlpha.

## E4 Are the usual attacks blind?

| Item | Details |
| --- | --- |
| Purpose | Does a link attack rank the candidates in the same order for every deleted node? Then it cannot say anything about that node |
| Paper | Section 3.1; Table 2; Proposition 3.2 and Theorem 3.3 |
| Command | `python scripts/reproduce.py "Table 2"` |
| From scratch | `python scripts/fetch_third_party.py`, then for example `python scripts/run_published.py --output runs/published trust_models blindness trustguard bitcoinotc` (1 minute) or `... blindness idea Cora SGC` |

**Expected.** The score change is 0 up to rounding for TrustGuard, Guardian, the signed GCN and IDEA, and clearly above 0 for GNNDelete (30.0) and Lethe (1.3). "0 up to rounding" means at most 1e-14.

**Variation.** Guardian's training code sets no random seed. The spread of its scores changes from run to run (13.9 in the paper, 13.9 to 15.4 in four more runs). The score change stays 0.

## E5 Can published evaluations tell a good method from a useless one?

| Item | Details |
| --- | --- |
| Purpose | The range of three published evaluations: how far apart are a model that forgot nothing and an exact retrain? |
| Paper | Section 6.1; Table 3; Appendix E |
| Command | `python scripts/reproduce.py "Table 3" "Section 6.1" "Appendix E"` |
| Parameters | `configs/published.yaml`; everything else follows the code of the authors |
| From scratch | `python scripts/run_published.py --output runs/published --compare evaluations idea Cora 0` (3 minutes), `... lethe Photo 0 easy` (20 minutes), `... gnndelete DBLP 0` (45 minutes). 48 splits per graph for IDEA, 24 for the others |

**Expected.** The AUC of the original model and of the exact retrain differ by at most 1.7 points (GNNDelete on PubMed: 0.490 and 0.506). The crossed test on single edges still finds that GNNDelete's models remember the edges (0.565 and 0.568 against 0.5).

**Not reproduced by us.** Three values that the authors print: the two of IDEA on Cora (0.501 after unlearning, 0.711 for the original model) and the membership ratio of GNNDelete for the retrain on DBLP (1.255, we get 1.065). Appendix E of the paper discusses them.

## E6 What can an adversary read?

| Item | Details |
| --- | --- |
| Purpose | The success of four adversaries who know more and more about the deleted node, with a placebo and with a control on another group's graph |
| Paper | Section 6.3; Table 4, tests 7 to 10 and below; Table 8, upper part |
| Command | `python scripts/reproduce.py "Table 4" "Table 8" "Section 6.3"` |
| Parameters | `configs/design.yaml`, `adversaries`: 48 splits, 600 candidates, three pooled snapshots |
| From scratch | `--matching attack__`, `search__`, `search_direction__`, `rating__`, `current__`, `current_control__`, `search_current__`, after the models of E1 |

**Expected** (chance: 0.5). The stranger and the acquaintance do not find trust partners (0.499 to 0.503). The observer reaches 0.512 and 0.522, the insider 0.517 and 0.516, all with p < 0.001. In the search for distrust partners, only the stranger on BitcoinAlpha succeeds (0.516). The placebo node has the same success there,
so this attack shows who had a distrust edge with some deleted node, but not with which one. On the exact current graph, the observer gains 0.032 on both graphs over the control.

## E7 Does a larger trace help the adversaries?

| Item | Details |
| --- | --- |
| Purpose | Dose-response check: if the audited edges count 3, 10 or 30 times in the loss, do trace and success grow? |
| Paper | Figure 2; Section 6.3 |
| Command | `python scripts/reproduce.py "Figure 2"` |
| Parameters | `configs/design.yaml`, kinds `D3`, `D10`, `D30` with 24 splits each |
| From scratch | `--matching train__<graph>__D`, then `attack__<graph>__D`, `rating__<graph>__D`, `search__<graph>__D` |

**Expected.** The trace over all edges grows from 9.3 to 34 mnat and from 18.3 to 59 mnat. The success of the observer and the insider grows with it, up to 0.56. The stranger and the acquaintance still find no trust partners.

## E8 What do unlearning methods leave?

| Item | Details |
| --- | --- |
| Purpose | The rating of five methods and one control against exact retraining: what they keep, remove and leave of the trace, and what the usual evaluation says |
| Paper | Section 6.4; Figure 3; Table 7; Equations 8 to 10 |
| Command | `python scripts/reproduce.py "Figure 3" "Table 7" "Section 6.4"` |
| Parameters | `configs/unlearning.yaml`; 24 splits; exact retraining with 96 splits |
| From scratch | `--matching unlearn__`, `unlearn_other__`, `train_two__`, `rating_`, `link__`. Single methods: `python scripts/rate_method.py flip --splits 24` |

**Expected.** Exact retraining leaves -0.4 and 1.9 mnat over all edges, and 1.3 and 15.0 on distrust edges. No method matches these values on both graphs. Fine-tuning has the lowest AUC in the usual link attack (0.567 and 0.558), yet leaves 43.3 and 426.4 mnat on distrust edges. GNNDelete removes -0.5 mnat on both graphs, that is, nothing.

**How to read it.** *Left* above the value of exact retraining: something remains. Below it: the method changed more than a deletion should.

## E9 Do other settings or smaller requests change the picture?

| Item | Details |
| --- | --- |
| Purpose | Sensitivity: all 24 settings of the five methods, and requests of one and of five nodes |
| Paper | Table 9; Appendix G |
| Command | `python scripts/reproduce.py "Table 9" "Appendix G"` |
| Parameters | `configs/unlearning.yaml`, `settings` and `selection_splits` |
| From scratch | `--matching tuned__`, `rating_tuned__` (11,520 and 912 runs). The archive has the results per setting, but the scores only for the first and the chosen settings |

**Expected.** Of the 24 settings, two on BitcoinOTC and seven on BitcoinAlpha do not differ significantly from exact retraining in single tests. Settings with almost the same utility leave very different traces.

## E10 What do adversaries read after unlearning?

| Item | Details |
| --- | --- |
| Purpose | Do the four adversaries succeed less often on the model that unlearned a node? |
| Paper | Table 8, lower part; Figure 3, right columns; Section 6.4 |
| Command | `python scripts/reproduce.py "Table 8" "Figure 3"` |
| From scratch | after E8: `python scripts/queue_runs.py --output runs/full --selected` adds the runs on the chosen settings |

**Expected.** In the search for distrust partners on BitcoinAlpha, exact retraining would change the success of the stranger by -0.021. The methods change it by -0.011 to 0.001, none of them significantly.

## E11 Cost

| Item | Details |
| --- | --- |
| Purpose | Running time of the crossed test |
| Paper | Section 8 |
| Command | `python scripts/reproduce.py "Section 8"`. To measure on your machine: `python scripts/retrain_model.py bitcoinotc 0 0` |

**Expected.** One model takes about 288 seconds for BitcoinOTC and 201 for BitcoinAlpha on one core of an AMD EPYC processor. The 480 models per graph took 38 and 27 core-hours. These two times come from the running times that our workers wrote; the archive has only their means (`results/scores/packed/training_time.json`). The time on
your machine will differ. A test of the trace on distrust edges with 80% power needs 4 to 11 splits, which is 20 to 55 models.

## E12 One client or four

| Item | Details |
| --- | --- |
| Purpose | Does training with one client change the quality of the model? |
| Paper | Appendix F |
| Command | `python scripts/reproduce.py "Appendix F"` |
| From scratch | `--matching central` |

**Expected.** On the last snapshots, one client has an MCC of 0.215 and 0.299 and four clients 0.297 and 0.335. The paper mentions two more variants without numbers. They are in `results/reference/numbers.json`, in the names with `AvgTenRounds` and `AvgHalf` (mean weights of the last 10 and 25 of 50 rounds) and with `CentralFive`, `CentralNine`
and `CentralTwenty` (so many rounds).

**Variation.** One split of the single client gave other weights on a second type of processor (MCC 0.194 and 0.183).

## E13 Are the theorems and the test correct?

| Item | Details |
| --- | --- |
| Purpose | Known-answer tests: made-up data with a known answer, complete enumerations, and second implementations |
| Paper | Proposition 3.2, Theorem 3.3, Propositions 4.1 and D.1, Theorem 4.2; "Checks of the code and the proofs" in Appendix F |
| Command | `python scripts/run_tests.py` |

| Test in `tests/known_answers/` | What it checks |
| --- | --- |
| `check_blind.py` | Proposition 3.2 and Theorem 3.3 on random networks |
| `check_theorem.py real` | Theorem 4.2, Propositions 4.1 and D.1 in complete enumerations of small designs |
| `check_level.py 7 100000 null` | the test rejects in 5.0% of 100,000 data sets without a trace |
| `check_planned.py`, `check_sections.py`, `check_additions.py`, `check_left.py`, `check_published_report.py` | the analysis returns the traces that were put into made-up models |
| `check_shift.py` | with which shifts the test stays valid |
| `check_round.py` | one training round with all four clients against the original training loop, in double precision |
| `check_readout.py`, `check_observer.py`, `check_link_attack.py`, `check_current_graph.py` | what the adversaries read, against the original network |
| `check_absent.py` | a method that unlearns from a model without a node never reads an edge of that node |
| `check_states.py`, `check_hessian.py` | parts of GNNDelete; why the influence update uses the Gauss-Newton matrix (`check_hessian.py bitcoinalpha 1` takes 6 minutes and is not in the list of `run_tests.py`) |
| `check_stored_models.py`, `check_repeat.py` | archived models give the archived scores; two runs with the same seeds give the same arrays |
| `check_idea_update.py`, `check_evaluations.py` | our versions of the published methods against their formulas and the code of their authors |
| `check_package.py` | configuration, queue, tables and error messages |

## E14 What do papers report?

| Item | Details |
| --- | --- |
| Purpose | Which attacks do 16 papers on graph unlearning use as evidence, and do they report the original model and a retrain? |
| Paper | Table 5; Section 3.2; Appendix C |
| Command | `python scripts/reproduce.py "Table 5"`; `python literature/survey.py` prints the counts |
| Data | `literature/survey.json`, with the table or figure behind each entry. The entries come from reading the papers, so only the counts can be recomputed |

---

## All runs

```bash
python scripts/fetch_third_party.py                                   # code of other authors
python scripts/queue_runs.py --output runs/full                       # the first 23,487 runs
python scripts/run_queue.py --output runs/full --workers 32           # can be stopped and continued
python scripts/queue_runs.py --output runs/full --selected            # picks the setting of every method, adds the last 1,296 runs
python scripts/run_queue.py --output runs/full --workers 32
python scripts/analyze.py bitcoinotc --scores runs/full               # all sections; then the same for bitcoinalpha
```

All 24,783 runs took 1,395 core-hours on our machines, about 44 hours with 32 cores. Several machines can share the folder: start the command on the first one and add `--join 600` on the others.

## Names of runs

A run has the name `<task>__<argument>__...`. `<graph>` is `bitcoinotc` or `bitcoinalpha`, splits count from 0 and groups from 0 to 4. `python scripts/queue_runs.py --output runs/mine <name> <name> ...` queues single runs, and `--matching <start>` all runs of the paper that begin so.

| Name | What it does | Runs in the paper |
| --- | --- | --- |
| `train__<graph>__<kind>__<split>__<group>` | trains one model without the edges of a group; group 9 is the original model. The kinds are in `configs/design.yaml` | 3,616 |
| `train_two__<graph>__<split>__<group>` | trains one model without two groups, to measure exact retraining | 960 |
| `attack__<graph>__<kind>__<split>` | stranger and acquaintance search for trust partners | 240 |
| `search__...`, `search_direction__...` | the same for distrust partners | 688 |
| `rating__<graph>__<kind>__<split>` and other tasks that begin with `rating_` | the observer, on retrained, original and unlearned models | 1,632 |
| `current__...`, `current_control__...`, `search_current__...` | all adversaries on the exact current graph, and its control | 672 |
| `unlearn__<graph>__<split>__<group>__<method>` | a method unlearns a group from the original model | 1,440 |
| `unlearn_other__<graph>__<split>__<group>__<method>` | the same method on a model that never saw the group; *kept* and *left* need it | 1,440 |
| `tuned__<graph>__<split>__<group>__<setting>` | the methods in the other settings, and small requests | 12,480 |
| `leak__...` | stranger and acquaintance on the models after unlearning | 432 |
| `link__...`, `link_control__...`, `link_dose__...` | the usual link attack | 384 |
| `central__...`, `central_rounds__...`, `central_average__...` | one client instead of four | 68 |
| `case__<module>__<arguments>` | a module of `published/` | 731 |

The docstrings in `src/blindbydesign/runs/tasks.py` describe the remaining arguments.
