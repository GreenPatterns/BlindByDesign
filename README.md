# Traces of deleted nodes in trust graph models: code, data and manual

When a node is deleted from a graph, a model that was trained on the graph may still hold its edges. This repository measures how much of them is left (the *trace*), which adversary can read it, and how much of it an unlearning method removes. It is the anonymous artifact of a paper under double-blind review.

![Overview: a trust graph gives an original model and, for each random split, five models that each lack one group of nodes. Fit and adversaries go into the crossed test. Unlearning methods are rated against exact retraining.](docs/overview.png)

*Each split trains five models, and each model lacks one group of nodes. The crossed test compares the models that were trained on a node with the one that was not. The unlearning methods start from the original model and, for the rating, also from the five retrained ones (dashed).*

| You want to | Go to | Time |
| --- | --- | --- |
| see the numbers of a table or a figure | [Quick start](#2-quick-start) | 2 minutes |
| understand the method, the model and the adversaries | [How it works](#3-how-it-works) | |
| see the results | [Results](#4-results) | |
| check the numbers of the paper | [Check the paper step by step](#5-check-the-paper-step-by-step) | 3 minutes for all numbers, 30 minutes for all steps |
| train models and run the attacks | [Run the experiments](#6-run-the-experiments) | 6 minutes for a small version, 44 hours on 32 cores for everything |
| test your own model or unlearning method | [Use the code for your own work](#7-use-the-code-for-your-own-work) | |
| find a file, or the evidence for a claim | [Sections 8 to 10](#8-what-the-paper-promises-and-where-it-is) | |

**Contents:** [1 Setup](#1-setup) · [2 Quick start](#2-quick-start) · [3 How it works](#3-how-it-works) · [4 Results](#4-results) · [5 Check the paper step by step](#5-check-the-paper-step-by-step) · [6 Run the experiments](#6-run-the-experiments) · [7 Use the code for your own work](#7-use-the-code-for-your-own-work) · [8 What the paper promises](#8-what-the-paper-promises-and-where-it-is) · [9 Evidence for each claim](#9-evidence-for-each-claim) · [10 Files and formats](#10-files-and-formats) · [11 What repeats exactly](#11-what-repeats-exactly) · [12 Problems](#12-if-something-does-not-work) · [13 Words](#13-words) · [14 Licences](#14-licences)

## 1. Setup

### What you need

| Item | Needed |
| --- | --- |
| System | Linux with Python 3.10 |
| Hardware | any CPU, about 4 GB of disk space. Nothing here uses a GPU. Eight cores are enough for all checks |
| Internet | only for the installation and for the code of other authors |
| LaTeX | only to draw the three plots again: `pdflatex` with the packages `libertine` and `newtxmath` |

### Install

Download the repository, unpack it, and run all commands of this manual in its main folder.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
# PyTorch without the GPU libraries
pip install torch==2.4.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

This takes about one minute and 1.3 GB. If you work with conda, replace the first line by `conda create -n traces python=3.10 && conda activate traces`. In every new terminal, activate the environment again before you go on.

### Check the setup

```bash
sha256sum --quiet -c SHA256SUMS                          # prints nothing if every file is complete
python code/tests/check_theorem.py real                  # 20 seconds, no error if the packages work
```

### Optional: code and data of other authors

Only the three published evaluations and the published trust models need them. All stored results are already here.

```bash
python fetch.py            # downloads 32 files into vendor/ and compares them with recorded hashes
```

## 2. Quick start

```bash
python show.py                           # lists all tables, figures and sections that have numbers
python show.py "Table 4"                 # the main table with the values of the paper
python reproduce.py --keep mine          # computes every number again: 2 to 3 minutes
python show.py "Table 4" --from mine     # the same table with your own values
```

If everything is right, `reproduce.py` ends with these lines:

```
numbers: 4180 compared, 0 differ
two_tests.md: the same
kept: mine
everything agrees
```

## 3. How it works

### The crossed test

![The crossed test in three steps: train five models that each lack one group, compare the fit of the four models that saw a node with the one that did not, and shuffle which model counts as the reference.](docs/crossed-test.png)

*The trace compares the four models that were trained on a node with the one that was not. The shuffles show how large this difference becomes by chance.*

1. The audited nodes are split at random into five groups. Five models are trained from scratch, and each one lacks the edges of one group.
2. All edges of a node are put back into the input of all five models. The **trace** is the mean fit of the four models that were trained on the node minus the fit of the one that was not. Its unit is *mnat*, a thousandth of a nat of the training loss per edge.
3. The test shuffles which of the five models counts as the reference, separately in each split. The share of shuffles with an effect at least as large is the p-value, and its error rate is exact.

This is repeated for 96 random splits on each of the two graphs. The code is in `code/crossed5.py`, and `code/tests/check_theorem.py` checks it by complete enumeration of small cases.

### The trust model

![The network: random features, three message-passing layers per snapshot, a temporal layer and a head. Training: four clients, one per period, whose weights a server averages for 50 rounds.](docs/model.png)

*The network scores a pair of nodes as trust or distrust. The last snapshot of each client never enters the loss and serves as a control.*

The two graphs, BitcoinOTC (5,881 nodes, 35,592 edges) and BitcoinAlpha (3,783 nodes, 24,186 edges), say which traders trusted or distrusted each other, and when. `base/trustmodel/` has the network and its original training loop. `code/fasttrain.py` does the same training faster, and `code/tests/check_round.py` compares the two.

### The adversaries

All four have the released model, the current graph and the random draw behind the features. They differ in what they know about the deleted node.

| Adversary | Knows | Wants to know | Code |
| --- | --- | --- | --- |
| Stranger | that the node existed | its trust partners or its distrust partners | `code/attack.py` |
| Acquaintance | half of its partners | the other partners of the same kind | `code/attack.py` |
| Observer | all its edges, without the labels | which of them were distrust | `code/rating.py` |
| Insider | all its edges and labels | whether the model was trained on them | `code/analysis/analyze.py` |

### The unlearning methods

All are in `code/unlearn.py` and start from the original model. `SETTINGS` in the same file has the settings that we tried.

| Method | Name in the code | What it does |
| --- | --- | --- |
| Fine-tuning | `finetune` | continues the training on the remaining edges |
| Label flipping | `flip` | does the same and also trains on the deleted edges with the opposite label |
| Gradient ascent | `ascent` | raises the loss of the deleted edges and lowers that of the remaining ones |
| GNNDelete | `gnndelete` | freezes the model and learns a deletion operator for the nodes around the deleted edges |
| Influence update (GIF) | `influence` | takes one step that approximates retraining |
| Confidence push (the control) | `push` | moves the predictions for the deleted edges away from one half |

Three numbers rate a method. *Kept* is the trace of a node that the method was not asked to delete, *removed* is what the method takes away from the nodes that it was asked to delete, and *left* is kept minus removed. Exact retraining goes through the same comparison and is the target.

## 4. Results

Every number below comes from the stored scores, and `show.py` prints it with its table.

### Models keep a trace of distrust edges

| Trace in mnat per edge (no trace: 0) | BitcoinOTC | BitcoinOTC, second set | BitcoinAlpha | BitcoinAlpha, second set |
| --- | --- | --- | --- | --- |
| All trained edges (primary test) | **9.7±1.6** | 2.5±2.7 | **18.3±2.9** | 1.3±4.6 |
| Trust edges | **10.3±2.5** | 0.1±4.4 | **17.9±4.6** | -4.1±7.4 |
| Distrust edges | **54.7±8.6** | **63.9±18.0** | **159.4±23.0** | **83.5±38.4** |

Bold: significant at 5% after Holm's correction. ±: 95% interval. The second set has other audited nodes that no earlier run had read. It confirms the trace on distrust edges only. Source: `python show.py "Table 4"`.

![Two scatter plots, one per graph, with the trace of each node on its distrust edges against the number of these edges. A few nodes have a very large trace.](docs/results-nodes.png)

*A few nodes carry most of the trace on distrust edges, whatever the number of these edges. One marker is one audited node, and a filled marker is significant for this node. The vertical axis is linear between -10 and 10 and logarithmic outside. Source: Figure 4, `make_fig_users.py`.*

### Mostly adversaries who know all edges can read it

| Success of the adversary (chance: 0.5) | BitcoinOTC | BitcoinOTC, second set | BitcoinAlpha | BitcoinAlpha, second set |
| --- | --- | --- | --- | --- |
| Stranger finds trust partners | 0.499±0.002 | not run | 0.503±0.003 | not run |
| Acquaintance finds trust partners | 0.500±0.003 | not run | 0.499±0.004 | not run |
| Observer reads the labels | **0.512±0.004** | 0.504±0.008 | **0.522±0.007** | 0.511±0.014 |
| Insider detects the training | **0.517±0.004** | 0.509±0.008 | **0.516±0.006** | 0.508±0.012 |
| Stranger finds distrust partners | 0.502±0.004 | 0.496±0.009 | **0.516±0.007** | 0.514±0.014 |
| Acquaintance finds distrust partners | 0.504±0.004 | 0.498±0.010 | 0.509±0.009 | 0.504±0.018 |

On BitcoinAlpha, the stranger has the same success with a node that never existed. So this attack shows who had a distrust edge with some deleted node, but not with which one. Source: `python show.py "Table 4"`.

![Seven panels over the weight of the audited edges in the loss. The trace rises with the weight, and so does the success of the observer and the insider. The stranger and the acquaintance stay close to chance.](docs/results-adversaries.png)

*If the audited edges count more in the loss, the trace grows, and the success of the observer and the insider grows with it. Filled: the 95% interval excludes chance (trace: 0). Source: Figure 2, `make_fig_dose.py`.*

### No unlearning method matches exact retraining

![For each graph, a row per method with its utility, the AUC of the usual link attack, the trace that is left, and the success of the observer and the insider. No method has all values at those of exact retraining.](docs/results-unlearning.png)

*Exact retraining (diamonds) leaves a trace near zero. Orange: something is left. Blue: the method goes too far. By the usual link attack (bold), fine-tuning is the best of the five methods, although it leaves most of its trace on distrust edges. Bars: 95% intervals. Source: Figure 3, `make_fig_left.py`; `python show.py "Table 7"` prints the traces.*

### The usual attacks can show a success that is none

- **Blind attacks.** On three published trust models, the usual link attack ranks the candidates in the same order for every deleted node (`python show.py "Table 2"`).
- **Little range.** In three published evaluations, a model that forgot nothing and a model retrained without the deleted edges differ by at most 1.7 points of AUC (`python show.py "Table 3"`):

| Evaluation | Data | Original model | Exact retrain |
| --- | --- | --- | --- |
| IDEA, AUC of link stealing | Cora | 0.881 | 0.886 |
| | CiteSeer | 0.831 | 0.835 |
| | PubMed | 0.736 | 0.738 |
| GNNDelete, AUC of remaining against deleted edges | DBLP | 0.497 | 0.508 |
| | PubMed | 0.490 | 0.506 |
| Lethe, AUC of link stealing | Photo, easy | 0.913 | 0.913 |
| | Photo, hard | 0.645 | 0.649 |

### What the results do not show

- We study one architecture on two small graphs from the same kind of platform. Results may differ on larger graphs and with features that identify a node.
- Finding no trace does not prove a deletion. A smaller trace than the minimum detectable effect stays hidden.
- The unlearning methods are rated on the first set of nodes only.

## 5. Check the paper step by step

Steps 3 and 4 use the folder `mine/` of step 2. All other steps are independent of each other. The times are for a machine with at least eight cores.

### Step 1: are all files complete? (10 seconds)

```bash
sha256sum --quiet -c SHA256SUMS     # prints nothing if every file is complete
```

### Step 2: compute every number again (2 to 3 minutes)

```bash
python reproduce.py --keep mine
```

The script starts from the stored scores in `out/`, runs the whole analysis in a temporary folder, and compares each number with the one that the paper uses (`expected/numbers.json`). It changes nothing in `out/` or `expected/`. With `--keep mine`, it stores your results in `mine/`.

It compares 4,180 numbers, which is more than the paper prints. The value `??` marks a number that does not exist for a result, for example a minimum detectable effect that was not computed. 340 numbers have this value, and the paper uses none of them.

### Step 3: compare your results with the PDF

```bash
python show.py                                        # lists the tables, figures and sections
python show.py "Table 3" --from mine                  # a table, with the rows in the order of the paper
python show.py "Section 6.2" --from mine              # the numbers in the text, in their order
python show.py "Figure 1" --from mine                 # the values in a figure
python show.py otcTraceDis                            # one number by its name
```

In a table, `^` stands for the color that means *above*, `v` for *below* and `~` for *changed*. Without `--from mine`, the script prints the values of the paper.

In the names of the numbers, `otc` is BitcoinOTC and `alp` is BitcoinAlpha, `Dis` means distrust edges, `Ci` at the end means the 95% interval, and `Mde` at the end the minimum detectable effect. `code/analysis/write_macros.py` computes the value of every name.

### Step 4: draw the plots (1 minute, needs LaTeX)

```bash
python code/analysis/make_fig_dose.py  mine/results mine/figure2.pdf     # Figure 2
python code/analysis/make_fig_left.py  mine/results mine/figure3.pdf     # Figure 3
python code/analysis/make_fig_users.py mine/results mine/figure4.pdf     # Figure 4
```

The same plots are in [Section 4](#4-results). Figure 1 is a drawing, and `python show.py "Figure 1"` prints the values in it.

### Step 5: check the main result without our analysis code (10 seconds)

```bash
python code/analysis/export_scores.py bitcoinotc scores    # the scores as plain files; also: bitcoinalpha
python independent_check.py scores
```

`independent_check.py` needs only NumPy and imports none of our code. It computes the trace on trust and on distrust edges and the crossed permutation test from the plain files. The output for BitcoinOTC is below, and Table 4 has the same two traces.

```
trust edges: trace 10.3 +- 2.5 mnat, p = 0.0005, 247 nodes
distrust edges: trace 54.7 +- 8.6 mnat, p = 0.0005, 120 nodes
```

For BitcoinAlpha, the traces are 17.9 and 159.4 mnat. The p-value is the smallest one that this script can give, because it draws fewer permutations than the paper. The first lines of `export_scores.py` describe the plain files, so you can also write your own check.

### Step 6: run the known-answer tests (about 10 minutes)

```bash
python reproduce.py --tests         # step 2 again, and then the 37 tests; every test must say "passed"
```

The tests put known traces into made-up data and check that the analysis returns them. They also compare our faster code with the original training loop, and check the theorems on small cases. You can run a single test, too:

```bash
# Theorem 4.2 and Propositions 4.1 and D.1 (20 seconds)
python code/tests/check_theorem.py real
# why the influence update uses the Gauss-Newton matrix, Appendix F (one split, about 6 minutes)
python code/tests/check_hessian.py bitcoinalpha 1
```

### Step 7: from the graph to the scores (3 to 5 minutes)

```bash
python code/tests/check_stored_models.py bitcoinalpha   # the stored models give the stored scores
python code/retrain.py bitcoinalpha 0 0                 # trains one model again and compares it
```

On our machines, the second command ends with "the same as the stored model, bit by bit". Another processor or library version can give small differences ([Section 11](#11-what-repeats-exactly)).

### Step 8: the code and data of other authors (5 minutes, needs the internet)

```bash
python fetch.py                                         # downloads 32 files and compares their hashes
python code/tests/check_evaluations.py                  # our versions against the authors' code
python base/data/from_snap.py                           # the two graphs against the original downloads
PANEL_OUT=$PWD/new python code/cases/evaluations.py idea Cora 0     # one split of IDEA's evaluation
```

The last command also downloads the Cora graph into `data/`.

## 6. Run the experiments

![Data flow: make_queue.py lists the runs, pool.py executes them and writes scores to out. From the stored scores, reproduce.py computes all numbers, compares them with expected and writes mine, and show.py prints them.](docs/files.png)

*Top row: the runs, which need many hours. Orange: the way from the stored scores to the numbers of the paper, which needs three minutes.*

Every run is one empty file in `queue/`, and its name says what the run is. Workers take the files one by one and write the scores into the folder that `PANEL_OUT` names. **Always set `PANEL_OUT` first.** Without it, the runs write into `out/`, where the stored scores are.

### A small version first (6 minutes on 20 cores)

This trains the 20 models of four splits on BitcoinAlpha and tests them for a trace. Use as many workers as you have free cores.

```bash
export PANEL_OUT=$PWD/new
mkdir -p queue
for split in 2 3 4 5; do for group in 0 1 2 3 4; do
  touch queue/020__train__bitcoinalpha__N__${split}__${group}
done; done
python code/pool.py 20 1                              # 20 workers, stop after one minute without work
python code/analysis/analyze.py bitcoinalpha trace    # the crossed test on all complete splits
python -c "
import json
t = json.load(open('new/results/bitcoinalpha_trace.json'))
for kind, r in t['trained'].items():
    print(f\"{kind:9s} {1000 * r['estimate']:6.1f} mnat, p = {r['p']:.4f}, {r['splits']} splits\")"
```

It prints:

```
all         17.8 mnat, p = 0.0075, 4 splits
trust       19.8 mnat, p = 0.0743, 4 splits
distrust   121.1 mnat, p = 0.0241, 4 splits
```

Four splits already show a trace, with larger p-values than the 96 splits of the paper. On our machines, the scores of these 20 models are equal to the stored ones.

### All experiments (44 hours on 32 cores)

All 24,783 runs took 1,395 core-hours on our machines.

```bash
export PANEL_OUT=$PWD/new
python fetch.py                                        # code and data of other authors
python code/analysis/make_queue.py                     # the first 23,487 runs
python code/pool.py 32 45                              # 32 workers, stop after 45 minutes without work
python code/analysis/select_settings.py bitcoinotc     # picks the setting of every method by utility
python code/analysis/select_settings.py bitcoinalpha
python code/analysis/make_queue.py --rest              # the last 1,296 runs, on the settings picked
python code/pool.py 32 45
```

Then run the analysis. `reproduce.py` has the full list of these commands (`SECTIONS` and `MORE`), and each one writes a file into `new/results/`:

```bash
python code/analysis/analyze.py bitcoinotc trace attacks ratings dose    # the planned analysis
python code/analysis/more.py bitcoinotc exact_left chosen search         # the later additions
```

### Some of the experiments

Write the files for the runs that you want into `queue/`, or fill the queue with `make_queue.py` and delete the others. A file name has the form `<priority>__<task>__<arguments>`, and workers take the smallest priority first. `<graph>` is `bitcoinotc` or `bitcoinalpha`, splits count from 0 and groups from 0 to 4.

| Task and arguments | What it does | Runs in the paper |
| --- | --- | --- |
| `train__<graph>__<kind>__<split>__<group>` | trains one model without the edges of a group. Group 9 is the original model. `<kind>` is `N` for the main analysis, and [Section 10](#10-files-and-formats) lists the others | 3,616 |
| `train_two__<graph>__<split>__<group>` | trains one model without two groups, to measure exact retraining | 960 |
| `attack__<graph>__<kind>__<split>` | stranger and acquaintance search for trust partners | 240 |
| `search__...`, `search_direction__...` | the same for distrust partners | 688 |
| `rating__<graph>__<kind>__<split>` and the other tasks that begin with `rating_` | the observer, on retrained, original and unlearned models | 1,632 |
| `current__...`, `current_control__...`, `search_current__...` | all adversaries on the exact current graph, and its control | 672 |
| `unlearn__<graph>__<split>__<group>__<method>` | a method unlearns a group from the original model | 1,440 |
| `unlearn_other__<graph>__<split>__<group>__<method>` | the same method on a model that never saw the group. *Kept* and *left* need it | 1,440 |
| `tuned__<graph>__<split>__<group>__<setting>` | the methods in the other settings, and small requests | 12,480 |
| `leak__...` | stranger and acquaintance on the models after unlearning | 432 |
| `link__...`, `link_control__...`, `link_dose__...` | the usual link attack | 384 |
| `central__...`, `central_rounds__...`, `central_average__...` | one client instead of four | 68 |
| `case__<script>__<arguments>` | a script of `code/cases/`: the published evaluations and trust models | 731 |

The docstrings in `code/tasks.py` describe the remaining arguments. A task that needs the result of another one waits for it. Training one model takes about 290 seconds on BitcoinOTC and 200 seconds on BitcoinAlpha. The primary test needs only the 960 models of kind `N` without a group, which took 65 core-hours.

### Watch, stop and continue

| You want to | Do this |
| --- | --- |
| see the progress | `for d in queue running done failed; do echo $d $(ls $d \| wc -l); done` |
| stop | `touch queue/STOP`. The workers finish their current run. Delete the file before you start again |
| continue after a stop | start `pool.py` again. It puts unfinished runs back into the queue |
| see why a run failed | read its file in `failed/`. To repeat the run, move the file back to `queue/` |
| use several machines | let them share the folder. Start `python code/pool.py 32 45` on the first one and `python code/pool.py 32 45 600` on the others, which take no new run after 600 minutes |

### The published evaluations

After `python fetch.py`, each script runs one split and writes into `$PANEL_OUT/cases/`:

```bash
python code/cases/evaluations.py idea Cora 0             # IDEA: Cora, CiteSeer or PubMed
python code/cases/evaluations.py gnndelete DBLP 0        # GNNDelete: DBLP or PubMed
python code/cases/evaluations.py lethe Photo 0 easy      # Lethe: easy or hard
python code/cases/trust_models.py blindness trustguard bitcoinotc    # is the attack blind here?
```

## 7. Use the code for your own work

### Test your own models for a trace

The crossed test needs only two tables, so it works for any model and any kind of data. `fit[s, u, m]` says how well model *m* of split *s* fits the data of node *u*, and `own[s, u]` names the model of this split that never saw *u*.

```python
import sys
sys.path.insert(0, "code")
import numpy as np
from crossed5 import crossed, others_minus_own

splits, nodes, models = 40, 100, 5
rng = np.random.default_rng(0)
# five random groups per split
own = np.stack([rng.permutation(np.arange(nodes) % models) for _ in range(splits)])
# put your own fits here; in this example, the model without the node fits 0.2 worse
fit = rng.normal(size=(splits, nodes, models))
fit -= 0.2 * (own[..., None] == np.arange(models))

result = crossed(others_minus_own(fit), own)
low, high = result["ci"]
print(f"trace {result['estimate']:.3f}, 95% interval {low:.3f} to {high:.3f}, p = {result['p']:.4f}")
```

It prints `trace 0.217, 95% interval 0.178 to 0.255, p = 0.0001`. For the success of an adversary, pass a table of the success rates and `centre=0.5`. `class_centred` in the same file removes shifts that a model applies to all edges with one label.

### Rate a new unlearning method

1. Write a function in `code/unlearn.py`. It gets a `Request` and returns the new weights:

   ```python
   def noise(r: Request, scale: float = 0.05) -> dict:
       """Example: adds random noise to every weight of the model."""
       draw = torch.randn(len(r.base), generator=torch.Generator().manual_seed(r.seed))
       return {"flat": r.base + scale * draw}
   ```

   `r.base` has the weights before the request, `r.users` the nodes to delete, `r.before` and `r.after` the edges and features before and after the deletion. `finetune` and `flip` are short examples that train.
2. Add the function to `METHODS` in `code/unlearn.py` and its name to `METHODS` in `code/analysis/analyze.py`.
3. Run it on the stored models of splits 0 and 1 and rate it (1.5 minutes for this example):

   ```bash
   export PANEL_OUT=$PWD/new
   mkdir -p new queue && cp -r out/models new/
   for split in 0 1; do for group in 0 1 2 3 4; do
     touch queue/035__unlearn__bitcoinalpha__${split}__${group}__noise
     touch queue/036__unlearn_other__bitcoinalpha__${split}__${group}__noise
   done; done
   python code/pool.py 4 1
   python code/analysis/analyze.py bitcoinalpha unlearn
   python -c "
   import json
   r = json.load(open('new/results/bitcoinalpha_unlearn.json'))['methods']['noise']
   for kind in ('all', 'trust', 'distrust'):
       kept, removed, left = (1000 * r[f'trained_{kind}'][k]['estimate'] for k in ('kept', 'removal', 'left'))
       print(f\"{kind:9s} kept {kept:7.1f}  removed {removed:7.1f}  left {left:7.1f} mnat\")"
   ```

   Two splits only show that the method runs. The paper uses 24, and they need the models of these splits first (`train`, groups 0 to 4 and 9).

### Use another graph

We ran the code on the two Bitcoin graphs only. Another graph with trust and distrust edges needs four entries:

| Where | What |
| --- | --- |
| `base/data/graphs/<name>.csv` | the edges in the order of time: `source,target,rating,time` |
| `base/data/graphs/<name>-rating.txt` | the same edges in the same order, separated by tabs: source and target, numbered from 0, then `1 0` for trust or `0 1` for distrust. `convert` in `base/data/from_snap.py` makes both files |
| `DATASET_CFG` in `base/experiments/run_corrected.py` and `DATASETS` in `code/world.py` | the name and the number of nodes |
| `base/audited_nodes/design_<name>.json` | the nodes to audit, in the form of the two files that are there |

## 8. What the paper promises and where it is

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
| The commands that train the remaining models | [Section 6](#6-run-the-experiments) |

TrustGuard and Guardian have no licence. Their code is therefore not in this artifact, and `fetch.py` downloads it from the repositories of the authors.

## 9. Evidence for each claim

`reproduce.py` runs all commands of `code/analysis/` in this table. `python show.py` prints the numbers of every table and section named here.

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

`code/analysis/write_macros.py` turns the results into the numbers of the paper. It also makes two of Holm's corrections itself, because `more.py` gives only the p-values of the single tests there (point 29 of `PLAN.md`). One is over the 12 comparisons of the search for distrust partners with exact retraining, the other over the six results per graph of the observer who may reverse the ranking (both in Appendix G).

To run a single command of `code/analysis/`, use a copy of the stored scores, because the command writes into the folder `results/` next to them:

```bash
cp -r out copy && mkdir -p copy/results
PANEL_OUT=$PWD/copy python code/analysis/analyze.py bitcoinotc trace     # writes copy/results/bitcoinotc_trace.json
```

## 10. Files and formats

### What is where

| Folder or file | Contents |
| --- | --- |
| `reproduce.py`, `show.py`, `independent_check.py`, `fetch.py` | the scripts of [Section 5](#5-check-the-paper-step-by-step) |
| `code/` | the experiments: the crossed test (`crossed5.py`), training (`fasttrain.py`, `retrain.py`), unlearning (`unlearn.py`), the adversaries (`attack.py`, `rating.py`, `current.py`), the usual link attack (`linkattack.py`), centralized training (`central.py`), the list of all tasks (`tasks.py`) and the workers that run them (`pool.py`) |
| `code/cases/` | the three published evaluations (`evaluations.py`, `whole_request.py`, IDEA's own method `idea_method.py`), and the blindness of three published trust models (`trust_models.py`) and of these evaluations (`blind_check.py`) |
| `code/analysis/` | from scores to numbers, tables and plots. `analyze.py` has the planned analysis, `more.py` the later additions |
| `code/tests/` | known-answer tests; each file says in its first lines what it compares |
| `base/` | the trust model and its original training loop, the two graphs, and the list of the audited nodes (`audited_nodes/`) |
| `out/` | the stored scores, see below |
| `expected/` | the numbers of the paper (`numbers.json`), the names of the numbers in each table, figure and section (`places.json`), and the permutation test and the $t$ test side by side for every test of the tables (`two_tests.md`) |
| `docs/` | the diagrams and plots of this manual. The four diagrams are there as SVG, too |
| `literature/` | what other papers report: the survey, Table 3 of the Lethe paper as data (`lethe_table3.py`), and the scores that other authors print, with their source (`printed_scores.json`) |
| `PLAN.md` | the plan, with every later change, its date and its reason. The time zone is left out because of the double-blind review. The entries keep the words, the file names and the table numbers of their time. Where the plan says `vendor/COMMITS.txt`, see `vendor/FILES.txt` |

### Format of the stored files

The scores are NumPy archives. Open one with `numpy.load(file)`. Each split has five retrained models with the numbers 0 to 4: model *m* was trained without the edges of group *m*. Number 9 is the original model, which was trained on all nodes.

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

- `<graph>_N` has the models of the main analysis. In `D3`, `D10` and `D30`, the edges of the audited nodes have 3, 10 or 30 times the weight in the loss. `L` is training over 150 rounds, `U` is training without class weights, and `H` withholds a quarter of the edges.
- `<graph>_<method>` has the models that unlearned from the original model, and `<graph>_other_<method>` those that unlearned from a retrain.
- `<graph>_two` has the models that were trained without two groups, and `<graph>-new_N` the models for the second set of audited nodes.
- `<graph>_more_settings.json` and `<graph>_more_small.json` have the results for all settings and for small requests. The models behind them are not included.

Folders with `_selected` in their name have the attacks on the models of the selected settings.

## 11. What repeats exactly

- All numbers of the paper from the stored scores, digit by digit.
- The stored scores from the stored models, up to rounding in single precision (`code/tests/check_stored_models.py`).
- The models themselves. All seeds are fixed, with one exception (last point). `code/tests/check_repeat.py` runs the training, the unlearning methods and the published evaluations twice with few epochs and compares the arrays. We also trained 13 stored models with four clients again in full, seven of them on a second type of processor, and got the same weights bit by bit. The single client of Appendix F is an exception. One of its splits ran on both types of processor and gave other weights there (held-out MCC 0.194 and 0.183). A stored run of the Lethe evaluation gave the same arrays again on the same type of processor, and AUCs that differ by less than 1e-6 on the second type. With other library versions or processors the weights can differ, because sums of floating-point numbers depend on their order and the differences grow during training. The averages in the paper should then agree within their intervals.
- One model has no fixed seed: the Guardian model of Table 2, because the training code of its authors sets none. The spread of its scores changes from run to run (13.9 in the paper, 14.5 to 15.4 in three more runs). The finding does not: the order of the candidates is the same for all deleted nodes.

## 12. If something does not work

| Problem | What to do |
| --- | --- |
| `sha256sum` names a file | This file is not complete or was changed. Download it again |
| `pip` downloads several gigabytes of `nvidia-...` packages | Run the first `pip` command of [Section 1](#1-setup) before the second one. The GPU version works too, but nothing here uses the GPU |
| `pip` finds no version of `torch` that fits | Use Python 3.10 |
| `reproduce.py` reports numbers that differ | Compare your versions with `requirements.txt` |
| `pdflatex` is not found | Only the three plots need LaTeX. All other steps work without it, and the plots are in [Section 4](#4-results) |
| `torch-scatter` is missing | It is not needed. The code uses the replacement in `base/analysis/shim/` |
| `fetch.py` stops | The file of the other authors was moved or changed, or there is no internet. Only step 8 and the published evaluations need these files |
| A new run does not start | `PANEL_OUT` must be set, and `queue/` must hold the file of the run. Delete `queue/STOP` if it is there |
| The workers do not stop | They wait for new files as many minutes as the second number of `pool.py` says |
| `analyze.py` finds no splits | A split counts only if all its runs are complete. Look into `failed/` |

## 13. Words

The paper says *node*, *trust edge* and *distrust edge*. The code, the file names and the plan are older and say *user*, *trust rating* and *distrust rating* for the same things. The adversaries and some methods have other names, too:

| Paper | In the code and the files | In the plan |
| --- | --- | --- |
| Stranger | `none_...`, `stranger` | S6 |
| Acquaintance | `half_...`, `acquaintance` | S7 |
| Insider | `insider` | S8 |
| Observer | `rating`, `observer` | S9 |
| Confidence push (the control) | `push` | bounded push |
| Influence update | `influence` | GIF |

*mnat* is a thousandth of a nat, the unit of the trace. The *paper folder* in `write_macros.py` and `two_tests.py` is a temporary folder that `reproduce.py` makes.

## 14. Licences

Our code is under the MIT licence (`LICENSE`). `NOTICE` lists the work of others and its terms. The graphs contain numeric identifiers only.
