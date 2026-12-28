# Traces of deleted nodes in trust graph models: code, data and stored scores

This is the anonymous artifact of a paper under double-blind review. It has everything that the paper's section "Open Science"
(Appendix A) lists: the code, the two trust graphs, the scores that all trained models give to the audited edges, some of the
models themselves, the known-answer tests, the survey, and the plan that was written before the experiments.

With it you can

1. compute every number, table and plot of the paper from the stored scores, without training and without a GPU,
2. check the main result with a short script that imports none of our code,
3. train a stored model again and compare it bit by bit, and
4. run any or all of the experiments again.

**Contents:** [1 Quick start](#1-quick-start) · [2 What the paper promises](#2-what-the-paper-promises-and-where-it-is) ·
[3 Check the paper step by step](#3-check-the-paper-step-by-step) · [4 Evidence for each claim](#4-evidence-for-each-claim) ·
[5 What is where](#5-what-is-where) · [6 File formats](#6-format-of-the-stored-files) · [7 Run the experiments again](#7-run-the-experiments-again) ·
[8 What repeats exactly](#8-what-repeats-exactly) · [9 Problems](#9-if-something-does-not-work) · [10 Words](#10-words) · [11 Licences](#11-licences)

## 1. Quick start

You need Linux, Python 3.10 and about 4 GB of disk space. You do not need a GPU. Run all commands in the main folder of this artifact.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install torch==2.4.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu   # PyTorch without the GPU libraries
pip install -r requirements.txt

python show.py "Table 4"                 # the main table with the values of the paper
python reproduce.py --keep mine          # computes every number again from the stored scores: 2 to 3 minutes
python show.py "Table 4" --from mine     # the same table with your own values
```

If everything is right, `reproduce.py` ends with these lines:

```
numbers: 4180 compared, 0 differ
two_tests.md: the same
kept: mine
everything agrees
```

## 2. What the paper promises and where it is

The left column follows the section "Open Science" of the paper (Appendix A).

| The paper promises | Where it is |
| --- | --- |
| The code of the trust model and the training | `base/trustmodel/`; `base/fedlab/` and `base/experiments/` (original training loop); `code/fasttrain.py` (the faster version that we used); `code/central.py` (one client) |
| The crossed test | `code/crossed5.py` |
| The four adversaries | `code/attack.py` (stranger, acquaintance), `code/rating.py` (observer), `code/analysis/analyze.py` (insider), `code/current.py` (all four on the exact current graph) |
| The five unlearning methods with their control | `code/unlearn.py` |
| The runs of the three published evaluations | `code/cases/` |
| The two Bitcoin graphs | `base/data/graphs/`; `base/data/from_snap.py` makes them from the original downloads |
| Scripts that download the public code and data of other authors at the versions that we used | `fetch.py`, with addresses, versions and hashes in `vendor/FILES.txt` |
| The plan with its dated changes | `PLAN.md` |
| The survey with the table or figure behind each entry | `literature/survey.json`, made by `literature/survey.py` |
| The scores that every model gives to the audited edges and candidates | `out/` |
| All tables, figures and numbers computed from these scores without training | `reproduce.py`, `show.py`, `code/analysis/` |
| The original model and the five retrains of the first splits | `out/models/` (splits 0 and 1 of both graphs) |
| The known-answer tests | `code/tests/`, run by `python reproduce.py --tests` |
| The commands that train the remaining models | [Section 7](#7-run-the-experiments-again) |

TrustGuard and Guardian have no licence. Their code is therefore not in this artifact, and `fetch.py` downloads it from the repositories of the authors.

## 3. Check the paper step by step

Steps 4 and 5 use the folder `mine/` of step 3. All other steps after the installation are independent of each other. The times are for a
machine with at least eight cores.

### Step 1: are all files complete? (10 seconds)

```bash
sha256sum --quiet -c SHA256SUMS     # prints nothing if every file is complete
```

### Step 2: install the packages (1 minute)

See the quick start. `requirements.txt` has the versions that we used.

### Step 3: compute every number again (2 to 3 minutes)

```bash
python reproduce.py --keep mine
```

The script starts from the stored scores in `out/`, runs the whole analysis in a temporary folder, and compares each number with the one that
the paper uses (`expected/numbers.json`). It changes nothing in `out/` or `expected/`. With `--keep mine`, it stores your results in `mine/`.

It compares 4,180 numbers, which is more than the paper prints. The value `??` marks a number that does not exist for a result, for example a
minimum detectable effect that was not computed. 340 numbers have this value, and the paper uses none of them.

### Step 4: compare your results with the PDF

```bash
python show.py                                        # lists all tables, figures and sections that have numbers
python show.py "Table 3" --from mine                  # a table, with the rows in the order of the paper
python show.py "Section 6.2" --from mine              # the numbers in the text, in the order in which they appear
python show.py "Figure 1" --from mine                 # the values in a figure
python show.py otcTraceDis                            # one number by its name
```

In a table, `^` stands for the color that means *above*, `v` for *below* and `~` for *changed*. Without `--from mine`, the script prints the values
of the paper.

In the names of the numbers, `otc` is BitcoinOTC and `alp` is BitcoinAlpha, `Dis` means distrust edges, `Ci` at the end means the 95% interval, and `Mde`
at the end the minimum detectable effect. `code/analysis/write_macros.py` computes the value of every name.

### Step 5: draw the plots (1 minute)

This step needs `pdflatex` with the packages `libertine` and `newtxmath`.

```bash
python code/analysis/make_fig_dose.py  mine/results mine/figure2.pdf     # Figure 2
python code/analysis/make_fig_left.py  mine/results mine/figure3.pdf     # Figure 3
python code/analysis/make_fig_users.py mine/results mine/figure4.pdf     # Figure 4
```

Figure 1 is a drawing. `python show.py "Figure 1"` prints the values in it.

### Step 6: check the main result without our analysis code (10 seconds)

```bash
python code/analysis/export_scores.py bitcoinotc scores    # writes the stored scores as plain files; also: bitcoinalpha
python independent_check.py scores
```

`independent_check.py` needs only NumPy and imports none of our code. It computes the trace on trust and on distrust edges and the crossed permutation
test from the plain files. The output for BitcoinOTC is below, and Table 4 has the same two traces.

```
trust edges: trace 10.3 +- 2.5 mnat, p = 0.0005, 247 nodes
distrust edges: trace 54.7 +- 8.6 mnat, p = 0.0005, 120 nodes
```

For BitcoinAlpha, the traces are 17.9 and 159.4 mnat. The p-value is the smallest one that this script can give, because it draws fewer permutations than
the paper. The first lines of `export_scores.py` describe the plain files, so you can also write your own check.

### Step 7: run the known-answer tests (about 10 minutes)

```bash
python reproduce.py --tests         # step 3 again, and then the 37 tests; every test must say "passed"
```

The tests put known traces into made-up data and check that the analysis returns them. They also compare our faster code with the original training loop, and
check the theorems on small cases. You can run a single test, too:

```bash
python code/tests/check_theorem.py real                 # Theorem 4.2 and Propositions 4.1 and D.1 (20 seconds)
python code/tests/check_hessian.py bitcoinalpha 1       # why the influence update uses the Gauss-Newton matrix (Appendix F; one split, about 6 minutes)
```

### Step 8: from the graph to the scores (3 to 5 minutes)

```bash
python code/tests/check_stored_models.py bitcoinalpha   # the stored models give the stored scores
python code/retrain.py bitcoinalpha 0 0                 # trains the model of split 0 without group 0 again and compares it
```

On our machines, the second command ends with "the same as the stored model, bit by bit". Another processor or library version can give small
differences ([Section 8](#8-what-repeats-exactly)).

### Step 9: the code and data of other authors (5 minutes, needs the internet)

```bash
python fetch.py                                         # downloads 32 files and compares them with the recorded hashes
python code/tests/check_evaluations.py                  # our versions of the published evaluations against the code of their authors
python base/data/from_snap.py                           # makes the two graphs from the original downloads and compares them
PANEL_OUT=$PWD/new python code/cases/evaluations.py idea Cora 0    # one split of IDEA's evaluation; writes into new/
```

The last command also downloads the Cora graph into `data/`. Git ignores this folder and the others that the commands of this README write.

## 4. Evidence for each claim

`<graph>` is `bitcoinotc` or `bitcoinalpha`. `reproduce.py` runs all commands of `code/analysis/` in this table. `python show.py` prints the
numbers of every table and section named here.

| Claim | Code | Stored results |
| --- | --- | --- |
| Proposition 3.2 and Theorem 3.3 hold on random networks (Section 3.1) | `code/tests/check_blind.py` | |
| Three published trust models are blind (Table 2) | `code/cases/trust_models.py` | `out/cases/blindness_*` |
| The link attack in IDEA's evaluation is blind, those of GNNDelete and Lethe are not (Table 2) | `code/cases/blind_check.py` | `out/cases/blindness_*`, `out/cases/isolated_idea.json` |
| In three published evaluations the attack result depends little on the deletion (Section 6.1, Table 3) | `code/cases/evaluations.py`, `code/cases/whole_request.py`, `code/cases/idea_method.py`, `code/analysis/cases_report.py` | `out/cases/` |
| What the trace estimates (Proposition 4.1) and the exact test (Theorem 4.2) | `code/crossed5.py`, `code/tests/check_theorem.py`, `code/tests/check_level.py`, `code/tests/check_shift.py` | |
| The definition of what a method leaves gives the right value for made-up methods (Section 4.6) | `code/tests/check_left.py` | |
| A method that unlearns from a model without a node never reads an edge of that node (Section 4.6) | `code/tests/check_absent.py` | `out/models/` |
| Traces of the audited nodes (Section 6.2, Table 4) | `code/analysis/analyze.py <graph> trace`, `independent_check.py` | `out/packed/` |
| A few nodes carry most of the trace on distrust edges (Section 6.2, Figure 4) | `code/analysis/more.py <graph> per_user` | `out/packed/` |
| Longer training leaves more (Section 6.2, Appendix G) | `code/analysis/more.py <graph> longer` | `out/packed/` |
| The withheld edges by group of nodes (Section 6.2) | `code/analysis/more.py <graph> common` | `out/packed/` |
| The search for distrust partners (Section 6.3, Table 4) | `code/tasks.py` (`search`, `search_direction`, `search_current`), `code/analysis/more.py <graph> search` | `out/search/`, `out/search_direction/`, `out/search_current/`, `out/search_control/` |
| Success against the nodes with the largest traces, and at a low false-positive rate (Section 6.3) | `code/analysis/more.py <graph> exposed`, `low_rate` | `out/packed/`, `out/rating/`, `out/search/` |
| What each adversary learns (Section 6.3, Figure 2) | `code/attack.py`, `code/rating.py`, `code/analysis/analyze.py <graph> attacks`, `ratings`, `dose` | `out/attack/`, `out/rating/`, `out/packed/` |
| The observer does not know the labels, so its logits are not centered. The planned version centered them (Appendix F, Table 8, point 28 of `PLAN.md`) | the same commands. `calibrated` and `observer` in the results are the version of the paper, `calibrated_centred` and `observer_centred` the planned one; `code/tests/check_theorem.py` has the theorem for the observer | `out/packed/`, `out/rating/` |
| The same adversaries on the exact current graph and on that of another group (Section 6.3, Table 8) | `code/current.py`, `code/analysis/analyze.py <graph> current`, `current_control` | `out/current/`, `out/current_control/` |
| The trace of the second set of nodes (Section 6.2, Table 4) | `code/analysis/analyze.py <graph> newusers` | `out/packed/<graph>-new_N.npz`, `out/rating/<graph>-new/` |
| What exact retraining leaves, measured with models that lack two groups (Section 4.6, Proposition D.1, Figure 3) | `code/tasks.py` (`train_two`, `rating_two`), `code/analysis/more.py <graph> exact_left`, `code/tests/check_theorem.py` | `out/packed/<graph>_two*.npz`, `out/rating/<graph>/two/` |
| No method matches exact retraining: the comparisons and the decision rule (Section 6.4, Appendix F; the rule is point 25 of `PLAN.md`) | `code/analysis/more.py <graph> exact_left`, `code/analysis/exact_rule.py` | `out/packed/` |
| What the unlearning methods remove, keep and leave (Section 6.4, Figure 3, Table 7) | `code/unlearn.py`, `code/analysis/select_settings.py`, `code/analysis/more.py <graph> chosen`, `stops` | `out/packed/` |
| All settings of the methods and requests of one and five nodes (Appendix G, Table 9) | `code/analysis/more.py <graph> settings`, `small` | results only, `out/packed/*_more_*.json` |
| The adversaries on released models, and what exact retraining gives on the same splits (Section 6.4, Table 8) | `code/analysis/more.py <graph> chosen`, `exact`, `reverse` | `out/leak_selected/`, `out/search_leak_selected/`, `out/rating/`, `out/packed/` |
| Paired comparisons of the methods, with each other and with exact retraining (Section 6.4, Appendix G) | `code/analysis/more.py <graph> compare` | `out/link_selected/`, `out/search_leak_selected/`, `out/packed/` |
| The $t$ intervals of the permutation tests, and the decisions that change with the other test (Table 8, Appendix G) | `code/analysis/two_tests.py` | `expected/two_tests.md` |
| The usual link attack (Sections 6.1 and 6.4, Table 3, Figure 3, Appendix G) | `code/linkattack.py`, `code/analysis/analyze.py <graph> link` | `out/link/`, `out/link_control/` |
| One client instead of four, also with averaged weights and with fewer rounds (Appendix F). The paper prints no numbers for the last two. They are in `expected/numbers.json`, in the names that contain `AvgTenRounds`, `AvgHalf` (means over the last 10 and 25 of 50 rounds), `CentralFive`, `CentralNine` and `CentralTwenty` (rounds) | `code/central.py`, `code/analysis/analyze.py <graph> central`, `code/analysis/more.py <graph> average` | `out/central/`, `out/central_rounds/`, `out/central_average/` |
| Survey (Table 5) | `literature/survey.py` | `literature/survey.json` |
| Robustness (Table 6) | `code/analysis/analyze.py <graph> trace` | `out/packed/` |
| The exact Hessian has negative eigenvalues, so the influence update uses the Gauss-Newton matrix (Appendix F) | `code/tests/check_hessian.py <graph>` (splits 0 and 1) | `out/models/` |

`code/analysis/write_macros.py` turns the results into the numbers of the paper. It also makes two of Holm's corrections itself, because
`more.py` gives only the p-values of the single tests there (point 29 of `PLAN.md`). One is over the 12 comparisons of the search for distrust
partners with exact retraining, the other over the six results per graph of the observer who may reverse the ranking (both in Appendix G).

To run a single command of `code/analysis/`, use a copy of the stored scores, because the command writes into the folder `results/` next to them:

```bash
cp -r out copy && mkdir -p copy/results
PANEL_OUT=$PWD/copy python code/analysis/analyze.py bitcoinotc trace     # writes copy/results/bitcoinotc_trace.json
```

## 5. What is where

| Folder or file | Contents |
| --- | --- |
| `reproduce.py`, `show.py`, `independent_check.py`, `fetch.py` | the scripts of Section 3 |
| `code/` | the experiments: the crossed test (`crossed5.py`), training (`fasttrain.py`, `retrain.py`), unlearning (`unlearn.py`), the adversaries (`attack.py`, `rating.py`, `current.py`), the usual link attack (`linkattack.py`), centralized training (`central.py`), the list of all tasks (`tasks.py`) and the workers that run them (`pool.py`) |
| `code/cases/` | the three published evaluations (`evaluations.py`, `whole_request.py`, IDEA's own method `idea_method.py`), and the blindness of three published trust models (`trust_models.py`) and of these evaluations (`blind_check.py`) |
| `code/analysis/` | from scores to numbers, tables and plots. `analyze.py` has the planned analysis, `more.py` the later additions |
| `code/tests/` | known-answer tests; each file says in its first lines what it compares |
| `base/` | the trust model and its original training loop, the two graphs, and the list of the audited nodes (`audited_nodes/`) |
| `out/` | the stored scores, see Section 6 |
| `expected/` | the numbers of the paper (`numbers.json`), the names of the numbers in each table, figure and section (`places.json`), and the permutation test and the $t$ test side by side for every test of the tables (`two_tests.md`) |
| `literature/` | what other papers report: the survey, Table 3 of the Lethe paper as data (`lethe_table3.py`), and the scores that other authors print, with their source (`printed_scores.json`) |
| `PLAN.md` | the plan, with every later change, its date and its reason. The time zone is left out because of the double-blind review. The entries keep the words, the file names and the table numbers of their time. Where the plan says `vendor/COMMITS.txt`, see `vendor/FILES.txt` |

## 6. Format of the stored files

The scores are NumPy archives. Open one with `numpy.load(file)`. Each split has five retrained models with the numbers 0 to 4: model *m* was trained without the
edges of group *m*. Number 9 is the original model, which was trained on all nodes.

| Folder | One file | Main arrays |
| --- | --- | --- |
| `out/packed/` | up to 36 splits of one kind of model; `part2` and `part3` have the next ones | `logits` (splits, models, edges): the trust logit of each edge; `rows`: the number of each edge in the graph; `splits`, `groups` |
| `out/models/` | one model | `flat`: all weights; `logits` (2, edges): on the input of the last training step and on the full graph |
| `out/attack/`, `out/search/` | one split; the search for trust partners and for distrust partners | `none_logit` (stranger) and `half_logit` (acquaintance), shape (nodes, 6, 5). Row 0 has the plain AUC of each model. Entry (1 + *a*, *b*) is the AUC of the difference between model *a* and model *b*. Names with `placebo` belong to a node that never existed |
| `out/rating/` | one split; the edges with hidden labels | `logits` (models, edges), `rows`, `groups` |
| `out/leak*/`, `out/search_leak_selected/` | one split; the search on models after unlearning | the same names as in `out/attack/`, shape (nodes, 31): the original model, and then each of the six `methods` after the request of each of the five groups |
| `out/link*/` | one split; the usual link attack | for the nodes of group *g*: `logit_g`, `pairs_g`, `degree_g`. `out/link_control/` has only `pairs` |
| `out/current/`, `out/current_control/`, `out/search_current/`, `out/search_control/` | one split; the adversaries on the exact current graph, and on that of another group | `observer`, `insider`, `stranger_pairs`, `acquaintance_pairs` |
| `out/central*/` | one split; one client instead of four | `one`, `four` and the names of the variants: one logit per edge |
| `out/cases/` | one split of a published evaluation, or one check of blindness (`.json`) | names that begin with `stat_` are the scores of the evaluation |

The names in `out/packed/` say which models a file holds:

- `<graph>_N` has the models of the main analysis. In `D3`, `D10` and `D30`, the edges of the audited nodes have 3, 10 or 30 times the weight in the loss. `L` is training over 150 rounds, `U` is
  training without class weights, and `H` withholds a quarter of the edges.
- `<graph>_<method>` has the models that unlearned from the original model, and `<graph>_other_<method>` those that unlearned from a retrain.
- `<graph>_two` has the models that were trained without two groups, and `<graph>-new_N` the models for the second set of audited nodes.
- `<graph>_more_settings.json` and `<graph>_more_small.json` have the results for all settings and for small requests. The models behind them are not included.

Folders with `_selected` in their name have the attacks on the models of the selected settings.

## 7. Run the experiments again

All 24,783 runs took 1,395 core-hours on our machines, which is about 44 hours with 32 cores. They need no GPU.

```bash
export PANEL_OUT=$PWD/new                    # without this, the runs would write into out/
python fetch.py                              # code and data of other authors, compared with recorded hashes
python code/analysis/make_queue.py           # the first 23,487 runs, one empty file per run in queue/
python code/pool.py 32 45                    # 32 workers with one CPU core each, until the queue stays empty for 45 minutes
python code/analysis/select_settings.py bitcoinotc      # picks the setting of every unlearning method by utility
python code/analysis/select_settings.py bitcoinalpha
python code/analysis/make_queue.py --rest    # the last 1,296 runs, on the settings picked
python code/pool.py 32 45
python code/analysis/analyze.py bitcoinotc trace        # and the other sections and commands of reproduce.py
```

A worker takes the next file from `queue/`, moves it to `running/` and then to `done/`, or to `failed/` with the error. Several machines can share one folder.
An empty file `queue/STOP` ends the workers.

To run a part of the experiments, delete the other files from `queue/`. The names say what each run is. For example, `020__train__bitcoinotc__N__0__3` trains
the model of split 0 without group 3 for the main analysis on BitcoinOTC. The primary test needs only the 960 runs of the main analysis that leave out a group
(`*__train__<graph>__N__<split>__<0 to 4>`). They took 65 core-hours.

## 8. What repeats exactly

- All numbers of the paper from the stored scores, digit by digit.
- The stored scores from the stored models, up to rounding in single precision (`code/tests/check_stored_models.py`).
- The models themselves. All seeds are fixed, with one exception (last point). `code/tests/check_repeat.py` runs the training, the unlearning methods and the
  published evaluations twice with few epochs and compares the arrays. We also trained 13 stored models with four clients again in full, seven of them on a second type of
  processor, and got the same weights bit by bit. The single client of Appendix F is an exception. One of its splits ran on both types of processor
  and gave other weights there (held-out MCC 0.194 and 0.183). A stored run of the Lethe evaluation gave the same arrays again on the same type of processor, and AUCs that
  differ by less than 1e-6 on the second type. With other library versions or processors the weights can differ, because sums of floating-point numbers
  depend on their order and the differences grow during training. The averages in the paper should then agree within their intervals.
- One model has no fixed seed: the Guardian model of Table 2, because the training code of its authors sets none. The spread of its scores changes
  from run to run (13.9 in the paper, 14.5 to 15.4 in three more runs). The finding does not: the order of the candidates is the same for all deleted nodes.

## 9. If something does not work

| Problem | What to do |
| --- | --- |
| `sha256sum` names a file | This file is not complete or was changed. Download it again |
| `pip` downloads several gigabytes of `nvidia-...` packages | Run the first `pip` command of the quick start before the second one. The GPU version works too, but nothing here uses the GPU |
| `pip` finds no version of `torch` that fits | Use Python 3.10 |
| `reproduce.py` reports numbers that differ | Compare your versions with `requirements.txt` |
| `pdflatex` is not found | Only the three plots of step 5 need LaTeX. All other steps work without it |
| `torch-scatter` is missing | It is not needed. The code uses the replacement in `base/analysis/shim/` |
| `fetch.py` stops | The file of the other authors was moved or changed, or there is no internet. Steps 1 to 8 work without these files |

## 10. Words

The paper says *node*, *trust edge* and *distrust edge*. The code, the file names and the plan are older and say *user*, *trust rating* and *distrust rating* for
the same things. The adversaries and some methods have other names, too:

| Paper | In the code and the files | In the plan |
| --- | --- | --- |
| Stranger | `none_...`, `stranger` | S6 |
| Acquaintance | `half_...`, `acquaintance` | S7 |
| Insider | `insider` | S8 |
| Observer | `rating`, `observer` | S9 |
| Confidence push (the control) | `push` | bounded push |
| Influence update | `influence` | GIF |

*mnat* is a thousandth of a nat, the unit of the trace. The *paper folder* in `write_macros.py` and `two_tests.py` is a temporary folder that
`reproduce.py` makes.

## 11. Licences

Our code is under the MIT licence (`LICENSE`). `NOTICE` lists the work of others and its terms. The graphs contain numeric identifiers only.
