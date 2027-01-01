# Blind by Design: When Released-Model Attacks Cannot Evaluate Trust Graph Unlearning

Research artifact: code, data, archived scores and manual. The paper is under double-blind review, so this repository names no authors. Citation data will follow after the review.

**The problem.** A person leaves a platform and asks for deletion. The operator removes the person's edges from the trust graph, and a *graph unlearning* method changes the trained model so that it should forget them. The usual evidence that this worked is an attack that fails: nobody can steal the deleted edges from the
released model. We show that this evidence can be empty. An attack can be blind to the deleted person, or it can measure how predictable an edge is and not whether the model remembers it.

**What this artifact does.** It measures what a model still holds about a deleted node, which adversary can read it, and how much of it an unlearning method removes. The core idea is the **crossed test**: train five models that each lack one random group of nodes, and compare how well models trained with and without a node fit its edges. The
difference is the *trace*. A permutation test of it has a guaranteed error rate.

![Overview: a trust graph gives an original model and, for each random split, five models that each lack one group of nodes. Fit and adversaries go into the crossed test. Unlearning methods are rated against exact retraining.](assets/diagrams/overview.png)

*Figure A. Each split trains five models, and each model lacks one group of nodes. The crossed test (orange) compares the models that were trained on a node with the one that was not. Unlearning methods start from the original model and, for their rating, also from the five retrained ones (dashed).*

**Contributions of the paper**

1. Two failure modes of deletion evidence, blind attacks and a small range, with proofs and with measurements on published code (Tables 2 and 3).
2. The crossed test, a permutation test with a guaranteed error rate (Theorem 4.2, Table 4).
3. A comparison of four adversaries who know more and more about the deleted node (Table 4, Figure 2).
4. A rating of five unlearning methods against measured exact retraining (Figure 3, Table 7).

**Why it matters in practice.** Whoever develops or buys an unlearning method can use the crossed test to find out, before the method is used, what it leaves behind. The test also works for other models and other data: it needs only a table of fits ([example](docs/EXTENDING.md#the-crossed-test-on-your-own-models)).

**Scope.** The artifact supports every table, every figure and every number in the text of the paper. It covers one network on two Bitcoin trust graphs, plus the published code of six other papers. It is a research tool for evaluating unlearning methods, and not a deletion service or a certificate of deletion. [Limitations](#limitations) has the details.

## Contents

[1 Artifact evaluation at a glance](#1-artifact-evaluation-at-a-glance) ·
[2 Quick start](#2-quick-start) ·
[3 How the system works](#3-how-the-system-works) ·
[4 Repository structure](#4-repository-structure) ·
[5 Installation, data and configuration](#5-installation-data-and-configuration) ·
[6 Reproducing every result](#6-reproducing-every-result) ·
[7 Results](#7-results) ·
[8 From scratch](#8-from-scratch) ·
[9 What is verified, and what is not](#9-what-is-verified-and-what-is-not) ·
[10 Security, privacy and ethics](#10-security-privacy-and-ethics) ·
[11 Reuse](#11-reuse) ·
[12 Troubleshooting](#12-troubleshooting) ·
[13 Licences](#13-licences)

Detail pages: [Experiments](docs/EXPERIMENTS.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Architecture](docs/ARCHITECTURE.md) · [Extending](docs/EXTENDING.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Data](data/README.md) · [Results and file formats](results/README.md) · [Analysis plan](docs/PLAN.md)

## 1. Artifact evaluation at a glance

| Item | Details |
| --- | --- |
| Operating system | Linux on x86-64. Verified on a Red Hat-compatible distribution (version 8) and in a Debian 12 container image. macOS and Windows are not supported |
| Language | Python 3.10 (used for the paper). 3.11 and 3.12 give the same numbers |
| Hardware | any CPU; eight cores and 16 GB of memory are comfortable. One process needs one core and at most 3 GB of memory. **No GPU** |
| Disk space | 1.0 GB for the files, 0.7 GB for the Git history, 1.3 GB for the Python environment |
| Installation | 1 minute |
| Level 1, quick evaluation | 1 minute: installation check and the main table |
| Level 2, main evaluation | 2 minutes: the central claims, recomputed from the archived scores |
| Level 3, full evaluation | 20 minutes: all numbers, tables and plots, all tests, and eleven models trained from scratch |
| Everything from scratch | 1,395 core-hours (44 hours on 32 cores), optional |
| Data | both graphs are included; nothing to request |
| Internet | only for the installation, and for the published evaluations of other authors (optional) |
| Privileges | none. Nothing needs root or opens a port. Results stay in the repository; only temporary files and Matplotlib's list of fonts go elsewhere |
| Reproducible results | Tables 2 to 9, the values in Figures 1 to 4, and every computed number in the text |

**What must come out.** Each level computes its numbers again and compares them with the paper. It prints `0 differ` and `everything agrees with the paper`, or it names the numbers that differ and stops with an error.

## 2. Quick start

About ten minutes, of which five are training. Run all commands in the main folder of the repository.

```bash
# 1. Get the files: clone this repository, or download it as a ZIP and unpack it. Then:
cd BlindByDesign

# 2. Create an environment in .venv and install the pinned packages (1 minute)
make setup

# 3. Check the data, which is part of the repository, and the installation (20 seconds)
make prepare-data
make smoke-test

# 4. A small experiment from the graph to the plot: train ten models, compare them with
#    the archived ones, test them for a trace, draw the result (4 to 8 minutes on ten cores)
make experiment

# 5. The main table of the paper from the archived scores (1 minute)
make quick
```

Without `make`, or in an environment of your own (for example conda with Python 3.10):

```bash
pip install -r requirements.txt -c constraints.txt
python scripts/smoke_test.py
python scripts/quick_experiment.py
python scripts/reproduce.py "Table 4" "Figure 4"
```

**Expected output.** Every line of the smoke test begins with `ok`:

```
ok      packages       Python 3.10.14 (0 s)
ok      files          4867 files (0 s)
ok      configuration  bitcoinotc: 35,592 edges, bitcoinalpha: 24,186 edges (3 s)
ok      crossed test   effect 0.2 put in, 0.217 found (p = 0.0001); without an effect p = 0.35 (0 s)
ok      stored model   largest difference of a logit 0e+00 (2 s)
ok      training       loss 0.822 before, 0.408 after one round (4 s)
the installation works
```

The small experiment prints this (on our machine, after 4 minutes and 20 seconds with ten workers):

```
1. train 10 models of bitcoinalpha with 10 workers (folder runs/quick)
   done after 258 s
2. compare their scores with the archived ones
   the same, bit by bit
3. the crossed test on these splits
   trace on all edges:         28.2 mnat, 95% interval    5.9 to   50.5, p = 0.0124
   trace on trust edges:       33.5 mnat, 95% interval   -3.2 to   70.1, p = 0.0581
   trace on distrust edges:    67.7 mnat, 95% interval -104.1 to  239.6, p = 0.4536
4. plot: runs/quick/trace.png
```

![Trace on all trained edges, trust edges and distrust edges of BitcoinAlpha from two splits, with wide intervals.](assets/examples/quick_experiment.png)

*Figure B. Illustration only: the plot of the small experiment. It uses 2 splits and the paper 96, so the intervals are wide and the values are not those of the paper.*

**It worked if** the smoke test says `the installation works`, the small experiment finishes and prints `the same, bit by bit` or a difference below 0.01, and `make quick` prints `everything agrees with the paper`. On another type of processor, there can be a small difference ([why](docs/REPRODUCIBILITY.md#what-repeats-exactly)).

## 3. How the system works

**Words used here and in the code.** A *node* is a member of a trust graph, and the code also calls it a *user*. An *audited node* is one of the 265 (BitcoinOTC) or 94 (BitcoinAlpha) nodes whose deletion we simulate. The *fit* of an edge is minus its training loss. *Exact retraining* trains a new model without the deleted edges. It is the result that an unlearning method should reach.
A *snapshot* is one of 22 periods of equal length, and a *client* trains on the snapshots of one of four longer periods. *MCC* (Matthews correlation coefficient) measures the utility of a model. The *second set* has other audited nodes, drawn later to confirm the result.

### The crossed test

![The crossed test in three steps: train five models that each lack one group, compare the fit of the four models that saw a node with the one that did not, and shuffle which model counts as the reference.](assets/diagrams/crossed-test.png)

*Figure C. The trace compares the four models that were trained on a node with the one that was not. The shuffles show how large this difference becomes by chance.*

1. Split the audited nodes at random into five groups. Train five models from scratch, each without the edges of one group.
2. Put all edges of a node back into the input of all five models. The **trace** is the mean fit of the four models that were trained on the node minus the fit of the one that was not. Its unit is *mnat*, a thousandth of a nat of the training loss per edge.
3. Shuffle which of the five models counts as the reference, separately in each split. The share of shuffles with an effect at least as large is the p-value.

This is repeated for 96 random splits on each graph. The code is `src/blindbydesign/core/crossed_test.py`.

### Threat model

![Trust boundary between the operator, who holds the graph with all edges, the original model and the unlearning method, and the released objects: the current graph, the random draw behind the features and the model with its weights. Four adversaries know more and more about the deleted node.](assets/diagrams/threat-model.png)

*Figure D. The adversary joins after the deletion and sees only what is released (blue). Four adversaries differ in what they know about the deleted node u.*

The adversary never saw an earlier model or an earlier graph. Out of scope are attacks on the difference between the models before and after a deletion, and attacks on the updates that clients exchange during training.

| Adversary | Knows about the node | Wants to know | Code |
| --- | --- | --- | --- |
| Stranger | that it existed | its trust partners or its distrust partners | `attacks/partner_search.py` |
| Acquaintance | half of its partners, with the labels | the other partners of the same kind | `attacks/partner_search.py` |
| Observer | all its edges, without the labels | which of them were distrust | `attacks/observer.py` |
| Insider | all its edges and labels | whether the model was trained on them | `analysis/planned.py` |

### Trust model, data path and modules

![The network: random features, three message-passing layers per snapshot, a temporal layer and a head. Training: four clients, one per period, whose weights a server averages for 50 rounds.](assets/diagrams/model.png)

*Figure E. The network scores a pair of nodes as trust or distrust. The last snapshot of each client never enters the loss and serves as a control.*

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the data path from the download to the training input, a diagram of the modules, and a table that links every module to its section and equations in the paper.

### Unlearning methods

All are in `src/blindbydesign/unlearning/methods.py` and start from the original model. Exact retraining is the target.

| Method | Name in the code | What it does |
| --- | --- | --- |
| Fine-tuning | `finetune` | continues the training on the remaining edges |
| Label flipping | `flip` | does the same and also trains on the deleted edges with the opposite label |
| Gradient ascent | `ascent` | raises the loss of the deleted edges and lowers that of the remaining ones |
| GNNDelete | `gnndelete` | freezes the model and learns a deletion operator for the nodes around the deleted edges |
| Influence update (GIF) | `influence` | takes one step that approximates retraining |
| Confidence push (the control) | `push` | moves the predictions for the deleted edges away from one half |

Three numbers rate a method. *Kept* is the trace of a node that the method was not asked to delete. *Removed* is what the method takes away from the nodes that it was asked to delete. *Left* is kept minus removed.

### From the runs to the numbers

![Runs are listed by queue_runs.py and worked off by run_queue.py. From the archived scores, reproduce.py computes all numbers, compares them with the reference and writes them to results/reproduced, and show.py prints them.](assets/diagrams/pipeline.png)

*Figure F. The orange path starts at the archived scores and checks the paper in a few minutes. The top row trains the models again.*

## 4. Repository structure

```text
├── README.md, LICENSE, NOTICE, SHA256SUMS
├── Makefile                     the evaluation levels; `make help` lists all targets
├── requirements.txt, constraints.txt, Dockerfile, pyproject.toml
├── configs/                     all parameters of the experiments (YAML)
├── data/                        the two graphs and the audited nodes, with a data card
├── src/blindbydesign/           the package
│   ├── core/                    the crossed test; graphs, groups, features, seeds
│   ├── models/                  the trust model, its original and its fast training, the readout
│   ├── attacks/                 four adversaries and the usual link attack
│   ├── unlearning/              five unlearning methods and the control
│   ├── published/               evaluations and trust models of other authors
│   ├── analysis/                from scores to the numbers, tables and plots of the paper
│   └── runs/                    the queue of training runs and its workers
├── scripts/                     one script per step; each explains itself with --help
├── tests/known_answers/         tests with a known answer, and second implementations
├── examples/                    an unlearning method of your own in 25 lines
├── results/
│   ├── reference/               numbers, tables and plots as the paper has them
│   ├── scores/                  archived scores of all models (1 GB)
│   └── reproduced/              what you compute (created by the scripts)
├── literature/                  the survey, and values that other papers print
├── third_party/FILES.txt        addresses, versions and hashes of the code of other authors
├── docs/                        experiments, reproducibility, architecture, extending, troubleshooting, plan
└── assets/diagrams/             the diagrams, with their source
```

| Looking for | Go to |
| --- | --- |
| The proposed algorithm (Algorithm 1) | `src/blindbydesign/core/crossed_test.py` |
| The rating of unlearning methods (Equations 8 to 10) | `unlearn` in `src/blindbydesign/analysis/planned.py` |
| The adversaries | `src/blindbydesign/attacks/` |
| Baselines: exact retraining, other evaluations, other trust models | `train_two` in `src/blindbydesign/runs/tasks.py`; `src/blindbydesign/published/` |
| Preprocessing | `scripts/prepare_data.py`, `src/blindbydesign/core/world.py` |
| Parameters | `configs/` |
| Metrics | `core/crossed_test.py` (trace, success, intervals), `attacks/partner_search.py` (AUC), `analysis/planned.py` (MCC) |
| Tables and plots | `scripts/reproduce.py`, `scripts/make_figures.py` |
| Values of the paper | `results/reference/` |

**What the paper promises** in its section "Open Science" (Appendix A), and where it is:

| Promise | Place |
| --- | --- |
| trust model, training, crossed test, four adversaries, five unlearning methods with their control | `src/blindbydesign/` |
| runs of the three published evaluations | `src/blindbydesign/published/` |
| the two Bitcoin graphs; scripts that download code and data of other authors at the versions used | `data/`; `scripts/fetch_third_party.py`, `third_party/FILES.txt` |
| the plan with its dated changes | `docs/PLAN.md` |
| the survey with the table or figure behind each entry | `literature/survey.json` |
| the scores that every model gives to the audited edges and candidates | `results/scores/` |
| the original model and the five retrains of the first splits | `results/scores/models/` (splits 0 and 1 of both graphs) |
| the known-answer tests | `tests/known_answers/` |
| the commands that train the remaining models | [Section 8](#8-from-scratch) |

## 5. Installation, data and configuration

### Installation

`make setup` creates `.venv` with Python 3.10 and installs the packages. For another Python use `make setup BASE=python3.12`. By hand:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -c constraints.txt
python scripts/smoke_test.py
```

`requirements.txt` pins the packages that we use (among them PyTorch 2.4.0 without GPU libraries, NumPy 1.26.4 and SciPy 1.15.3), and `constraints.txt` pins everything that they need. The `make` targets use `.venv` if it exists, and otherwise the Python of your active environment.

<details>
<summary>In a container</summary>

```bash
docker build -t blindbydesign .
docker run --rm --network none blindbydesign                       # level 1, without internet access
docker run --rm --network none blindbydesign make reproduce-all    # all numbers, tables and plots
```

The image starts from Python 3.10 on Debian 12. We had no container engine to build it. Instead, we ran the steps of the `Dockerfile` one by one inside its base image, and they passed.

</details>

### Data

Both graphs are in `data/graphs/`: BitcoinOTC (5,881 nodes, 35,592 edges, 10% distrust) and BitcoinAlpha (3,783 nodes, 24,186 edges, 6% distrust). They come from the Stanford Network Analysis Project. `python scripts/prepare_data.py` checks them, and with `--download` it makes them again from the original files. The [data card](data/README.md) has the
source, statistics, licence terms, preprocessing and splits.

The published evaluations need code and data of other authors. We do not redistribute them, because two of the repositories have no licence. `python scripts/fetch_third_party.py` downloads them at the versions that we used and checks every file against its hash. Levels 1 to 3 do not need them.

### Configuration

All parameters are in `configs/`. The most important ones:

| Parameter | Value in the paper | Meaning | Place |
| --- | --- | --- | --- |
| `groups` | 5 | models per split | `configs/design.yaml` |
| `kinds.N.splits` | 96 | random splits of the main analysis; the other kinds have 16 to 96 | `configs/design.yaml` |
| `permutations` | 10,000 | draws of the permutation test | `configs/design.yaml` |
| `kinds.*.weight`, `withhold`, `rounds`, `class_weights` | 3, 10, 30; 0.25; 150; false | dose, withheld edges, longer training, no class weights | `configs/design.yaml` |
| `adversaries.candidates` | 600 | other nodes among which partners are ranked | `configs/design.yaml` |
| `seeds.*` | see file | random groups, withheld edges, feature draws, starting weights | `configs/design.yaml` |
| `training.rounds`, `clients`, `steps_per_prefix` | 50, 4, 2 | federated training | `configs/model.yaml` |
| `training.learning_rate`, `weight_decay` | 0.005, 0.00001 | Adam | `configs/model.yaml` |
| `network.layers` | 32, 64, 32 | width of the message-passing layers | `configs/model.yaml` |
| `defaults.*`, `settings.*` | see file | unlearning methods: 24 settings | `configs/unlearning.yaml` |
| `selection_splits` | 24 to 29 | splits that choose the setting of a method by utility | `configs/unlearning.yaml` |
| `gnndelete`, `idea`, `lethe` | see file | published evaluations: splits, share of deleted edges, epochs | `configs/published.yaml` |
| significance level | 5% | two-sided, Holm's correction within each family | `src/blindbydesign/analysis/` |

For an experiment with other parameters, copy the folder and name the copy. Every command then reads it:

```bash
cp -r configs my_configs                      # edit my_configs/model.yaml
BBD_CONFIGS=$PWD/my_configs python scripts/quick_experiment.py --output runs/mine
```

## 6. Reproducing every result

### Three levels

| Level | Command | What it shows | Time |
| --- | --- | --- | --- |
| 1 Quick | `make quick` | the installation works; the main table agrees | 1 minute |
| 2 Main | `make reproduce-main` | the central claims: Tables 2 to 4, Figures 1 to 3, Section 6.4, and the two main traces computed by 30 lines of NumPy that import none of our code | 2 minutes |
| 3 Full | `make full` | all numbers, tables and plots, all known-answer tests, and eleven models trained from scratch | 20 minutes |

Other useful targets: `make reproduce-ablations` (Tables 6 to 9, Figures 2 and 4), `make reproduce-all` (all numbers, 1 to 2 min), `make generate-tables`, `make generate-figures`, `make verify-results`, `make test`. Each is a thin layer over a script in `scripts/`. An interrupted `python scripts/reproduce.py` continues with `--resume`.

### Matrix: from the paper to the command

Every command begins with `python scripts/reproduce.py`. It computes only what the place needs, writes to `results/reproduced/`, and compares each number with the paper. The number must agree **exactly**, because nothing is random in this step. Parameters are files in `configs/`. Tables appear in `results/reproduced/tables/` as Markdown and CSV, plots in `results/reproduced/figures/` as PDF and PNG, and single numbers in `results/reproduced/numbers.json`.

| Place in the paper | Claim | Argument | Parameters | Output | Time (8 cores) |
| --- | --- | --- | --- | --- | --- |
| **Main results** | | | | | |
| Table 4, Section 6.2 | Models keep a trace of distrust edges: 54.7 and 159.4 mnat, again in the second set (63.9 and 83.5) | `"Table 4"` | `design`, kinds N, H, U | `table_4` | 40 s |
| Table 4, Section 6.3 | In the first set of nodes, only adversaries who know all edges succeed on both graphs (0.512 to 0.522) | `"Table 4" "Section 6.3"` | `design`, adversaries | `table_4` | 40 s |
| Figure 3, Section 6.4 | No method matches exact retraining; the usual attack prefers fine-tuning, which leaves most of the trace | `"Figure 3" "Section 6.4"` | `unlearning` | `figure_3` | 45 s |
| Figure 1 | Fine-tuning looks like a success, yet 43.3 of 56.3 mnat are left | `"Figure 1"` | `unlearning` | numbers | 40 s |
| **Other methods and evaluations** | | | | | |
| Table 2, Section 3.1 | The usual link attack is blind on three published trust models, and IDEA's own link stealing is blind for nodes that lose all their edges (score change 0) | `"Table 2"` | `published` | `table_2` | 10 s |
| Table 3, Section 6.1 | In three published evaluations, forgetting nothing and exact retraining differ by at most 1.7 points of AUC | `"Table 3"` | `published` | `table_3` | 10 s |
| Table 5, Section 3.2 | 11 of 15 papers use such attacks as evidence; 5 of them do not report both reference values | `"Table 5"` | `survey.json` | `table_5` | 5 s |
| Table 7 | What each method keeps, removes and leaves | `"Table 7"` | `unlearning` | `table_7` | 40 s |
| **Ablations, robustness, sensitivity** | | | | | |
| Table 6 | The trace on distrust edges stays significant under other statistics and other training | `"Table 6"` | `design`, kinds U, L | `table_6` | 10 s |
| Figure 2 | Trace and success grow with the weight of the edges in the loss | `"Figure 2"` | `design`, kinds D3, D10, D30 | `figure_2` | 40 s |
| Figure 4 | A few nodes carry most of the trace | `"Figure 4"` | `design`, kind N | `figure_4` | 30 s |
| Table 8 | Adversaries with other inputs and scores, and after unlearning | `"Table 8"` | `design`, `unlearning` | `table_8` | 45 s |
| Table 9 | All 24 settings of the methods | `"Table 9"` | `unlearning`, settings | `table_9` | 40 s |
| Appendix G | Withheld edges, single nodes, low false-positive rate, small requests, 150 rounds | `"Appendix G"` | `design` | numbers | 1 min |
| **Statistics, cost, theory** | | | | | |
| Section 5, Appendix G | Permutation and t tests lead to the same decision in all ten planned tests | none | `design` | `two_tests.md` | 1 to 2 min |
| Section 8 | One model takes 288 and 201 seconds; 4 to 11 splits suffice for distrust edges | `"Section 8"` | | numbers | 10 s |
| Theorems 3.3 and 4.2, Propositions 3.2, 4.1, D.1 | The statements hold in examples and complete enumerations; the error rate of the test | see below | | on the screen | 1 min |

*Kinds* are the kinds of training: N is the main analysis, H withholds a quarter of the edges, U has no class weights, L trains 150 rounds, and D3, D10 and D30 weigh the edges of the audited nodes 3, 10 and 30 times in the loss. For a plot, the command compares every plotted value, and writes the values as CSV next to the plot. Figure 1 is a drawing, so only
its numbers are computed.

The tests in the last row have commands of their own. `python tests/known_answers/check_level.py 7` repeats the 100,000 simulated data sets of the paper and takes ten minutes:

```bash
python tests/known_answers/check_theorem.py real      # Theorem 4.2, Propositions 4.1 and D.1
python tests/known_answers/check_blind.py             # Proposition 3.2 and Theorem 3.3
python tests/known_answers/check_level.py 7 500       # the error rate in 500 simulated data sets
```

Any other section works as well, for example `python scripts/reproduce.py "Section 6.2"`; `--list` shows all places. The paper studies no scalability beyond the cost in Section 8. [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) describes each experiment: purpose, inputs, runs behind it, expected values, and how to read them.

### Look at the results

```bash
python scripts/show.py                                # all places that have numbers
python scripts/show.py "Table 4" --from reproduced    # your numbers, in the layout of the paper
python scripts/show.py "Table 4"                      # the numbers of the paper
python scripts/show.py "Section 6.2"                  # the numbers in the text, in their order
python scripts/show.py otcTraceDis                    # one number by its name
python scripts/make_figures.py                        # draw the plots again; --latex uses the fonts of the paper
```

`results/reproduced/report.md` summarizes the comparison. In a table, `^` stands for the color that means *above*, `v` for *below*, `~` for *changed* and `*` for bold.

## 7. Results

The tables and plots in this section show **results of the paper**. Each one can be recomputed from the **archived scores** with the command below it. [Section 9](#9-what-is-verified-and-what-is-not) lists what was also **trained again**.

### Models keep a trace of distrust edges

| Trace in mnat per edge (no trace: 0) | BitcoinOTC | BitcoinOTC, second set | BitcoinAlpha | BitcoinAlpha, second set |
| --- | --- | --- | --- | --- |
| All trained edges (primary test) | **9.7±1.6** | 2.5±2.7 | **18.3±2.9** | 1.3±4.6 |
| Trust edges | **10.3±2.5** | 0.1±4.4 | **17.9±4.6** | -4.1±7.4 |
| Distrust edges | **54.7±8.6** | **63.9±18.0** | **159.4±23.0** | **83.5±38.4** |

Bold: significant at 5% after Holm's correction. ±: 95% interval. The second set has other audited nodes, which no earlier run had read. It confirms the trace on distrust edges only, so this is the claim of the paper. Source: `reproduce.py "Table 4"`.

![Two scatter plots, one per graph, with the trace of each node on its distrust edges against the number of these edges. A few nodes have a very large trace.](results/reference/figures/figure_4_nodes.png)

*Figure 4 of the paper. A few nodes carry most of the trace on distrust edges, whatever the number of these edges. One marker is one audited node (mean over 96 splits). Filled: p < 0.05 for this node after Holm's correction. The vertical axis is linear between -10 and 10 and logarithmic outside. Source: `reproduce.py "Figure 4"`.*

### Mostly adversaries who know all edges can read it

| Success of the adversary (chance: 0.5) | BitcoinOTC | BitcoinOTC, second set | BitcoinAlpha | BitcoinAlpha, second set |
| --- | --- | --- | --- | --- |
| Stranger finds trust partners | 0.499±0.002 | not run | 0.503±0.003 | not run |
| Acquaintance finds trust partners | 0.500±0.003 | not run | 0.499±0.004 | not run |
| Observer reads the labels | **0.512±0.004** | 0.504±0.008 | **0.522±0.007** | 0.511±0.014 |
| Insider detects the training | **0.517±0.004** | 0.509±0.008 | **0.516±0.006** | 0.508±0.012 |
| Stranger finds distrust partners | 0.502±0.004 | 0.496±0.009 | **0.516±0.007** | 0.514±0.014 |
| Acquaintance finds distrust partners | 0.504±0.004 | 0.498±0.010 | 0.509±0.009 | 0.504±0.018 |

On BitcoinAlpha, the stranger has the same success with a node that never existed. So this attack shows who had a distrust edge with some deleted node, but not with which one. In the second set, no adversary succeeds significantly. Source: `reproduce.py "Table 4"`.

![Seven panels over the weight of the audited edges in the loss. The trace rises with the weight, and so does the success of the observer and the insider. The stranger and the acquaintance stay close to chance.](results/reference/figures/figure_2_adversaries.png)

*Figure 2 of the paper. If the audited edges count more in the loss, the trace grows, and the success of the observer and the insider grows with it. Bars: 95% intervals. Filled: the interval excludes chance (trace: 0). 24 splits, and for the success at weight 1 all splits of Table 4. Source: `reproduce.py "Figure 2"`.*

### No unlearning method matches exact retraining

![For each graph, a row per method with its utility, the AUC of the usual link attack, the trace that is left, and the success of the observer and the insider. No method has all values at those of exact retraining.](results/reference/figures/figure_3_unlearning.png)

*Figure 3 of the paper. Exact retraining (diamonds) leaves a trace near zero. Orange: something is left. Blue: the method goes too far. By the usual link attack (bold), fine-tuning is the best of the five methods, although it leaves most of its trace on distrust edges. Bars: 95% intervals, 24 splits. Source: `reproduce.py "Figure 3"`; Table 7 has the numbers.*

### The usual attacks can show a success that is none

On three published trust models, the usual link attack ranks the candidates in the same order for every deleted node (Table 2). In three published evaluations, a model that forgot nothing and a model retrained without the deleted edges differ by at most 1.7 points of AUC (Table 3):

| Evaluation | Data | Original model | Exact retrain |
| --- | --- | --- | --- |
| IDEA, AUC of link stealing | Cora | 0.881 | 0.886 |
| | CiteSeer | 0.831 | 0.835 |
| | PubMed | 0.736 | 0.738 |
| GNNDelete, AUC of remaining against deleted edges | DBLP | 0.497 | 0.508 |
| | PubMed | 0.490 | 0.506 |
| Lethe, AUC of link stealing | Photo, easy | 0.913 | 0.913 |
| | Photo, hard | 0.645 | 0.649 |

### Robustness and settings

| Trace on distrust edges, mnat per edge | BitcoinOTC | BitcoinAlpha |
| --- | --- | --- |
| Main analysis | 54.7±8.6 | 159.4±23.0 |
| Without class centering | 55.3±8.6 | 165.3±23.1 |
| Centered by class and degree | 53.9±8.6 | 143.5±22.3 |
| Logits aligned per class | 52.5±8.7 | 156.8±22.2 |
| Margin instead of the loss | 69.2±25.5 | 255.3±46.8 |
| Without class weights (48 splits) | 87.6±18.5 | 178.0±36.3 |
| 150 rounds instead of 50 (16 splits) | 92.6±30.8 | 235.3±87.2 |

Every value is significant in a single test. Source: `reproduce.py "Table 6"`. Settings of an unlearning method with almost the same utility can leave very different traces (Table 9).

### Limitations

- We study one network on two small graphs from the same kind of platform. Results may differ on larger graphs, with features that identify a node, and for nodes with fewer than four edges.
- A trace is no leak. It says that the model holds information, and the adversaries show who can read it.
- Finding no trace does not prove a deletion. A trace below the minimum detectable effect stays hidden.
- The unlearning methods are rated on the first set of nodes only.
- The trace over all edges is a result about the first set. It does not appear again in the second one.

## 8. From scratch

The models behind the archived scores took 1,395 core-hours. You can repeat all runs or any part of them. Every experiment gets a folder of its own, and the archive is never overwritten.

```bash
# one archived model again, compared with the archive: 2 to 4 minutes on one core
python scripts/retrain_model.py bitcoinalpha 0 0

# all 528 models of one graph for Table 4: about one hour on 32 cores; you can stop it and continue
python scripts/queue_runs.py --output runs/trace --matching train__bitcoinalpha__N__
python scripts/run_queue.py --output runs/trace --workers 32
python scripts/run_queue.py --output runs/trace --status

# the crossed test on all splits that are complete
python scripts/analyze.py bitcoinalpha trace --scores runs/trace
```

[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md#all-runs) has the commands for all 24,783 runs, the runs behind each table, and how several machines share the work.

## 9. What is verified, and what is not

[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) has the evidence, the environment, what repeats exactly, and how large other differences may be.

| Kind of result | Where | State |
| --- | --- | --- |
| Results of the paper | `results/reference/` | all numbers, tables and plotted values recomputed from the archived scores: no difference |
| Archived scores of our runs | `results/scores/` | the 24 archived models give their archived scores |
| Trained again for this release | | one complete split of BitcoinAlpha (154 runs of all kinds), ten more models, and one split each of four published models or evaluations. Almost everything is identical bit by bit; [the exceptions](docs/REPRODUCIBILITY.md#what-we-verified-for-this-release) |
| Illustrations of reduced size | Figure B, `runs/` | not results of the paper |
| Not verified again for this release | | the other runs (1,395 core-hours); the entries of the survey, of which only the counts are computed |

**Use of AI.** As Section 5 of the paper states, an AI assistant wrote and ran the code, compiled the survey and prepared this artifact, and wrote and ran the checks.

## 10. Security, privacy and ethics

- **Intended use.** The artifact helps developers and evaluators to find out what an unlearning method leaves behind. It contains attacks on trained models. Use them on models and data that you may test.
- **No system was attacked.** All models were trained by us on public data, and all deletions are simulated.
- **People in the data.** The Bitcoin graphs contain ratings that real people gave each other under platform accounts. A distrust rating accuses somebody of bad conduct. The files have numbers and no names. Do not link them to people. The paper reports averages, and Figure 4 shows single nodes without identifiers.
- **Risk of misreading.** A null result of the crossed test is no proof of deletion, and the archive is no certificate for any method.
- **Execution.** All commands run as a normal user, need no network after the installation and write their results only into the repository. Levels 1 to 3 also run in a container without network. `scripts/run_published.py` executes code that other authors published. `scripts/fetch_third_party.py` checks every file against a recorded hash, but read the code or use a
  container if you do not trust it.
- **Review.** The repository contains no names, accounts, host names or trackers. Nothing in it contacts us.

Appendix B of the paper discusses risks and benefits in full.

## 11. Reuse

| You want to | Do this |
| --- | --- |
| test your own models for a trace | pass a table of fits to `crossed`; [example](docs/EXTENDING.md#the-crossed-test-on-your-own-models) |
| rate an unlearning method of your own | `python scripts/rate_method.py noise --plugin examples/noise_method.py` ([how](docs/EXTENDING.md#an-unlearning-method-of-your-own)) |
| use another trust graph | `python scripts/add_graph.py mygraph edges.csv` (`--remove` undoes it), then `python scripts/quick_experiment.py --graph mygraph` ([how](docs/EXTENDING.md#a-graph-of-your-own)) |
| add a baseline, an attack, a metric or a plot | [docs/EXTENDING.md](docs/EXTENDING.md) |
| change parameters | copy `configs/` and set `BBD_CONFIGS` ([Section 5](#configuration)) |

## 12. Troubleshooting

Run `python scripts/smoke_test.py` first. The most frequent problems:

| Problem | Solution |
| --- | --- |
| No package `torch==2.4.0+cpu` is found | use Python 3.10, 3.11 or 3.12 on Linux with an x86-64 processor |
| `python3.10: command not found` | `make setup BASE=python3.11` |
| The process is killed | too little memory: add `--workers 2`, or `WORKERS=2` after any `make` target |
| Numbers differ | check that `BBD_CONFIGS`, `BBD_OUT` and `BBD_RESULTS` are not set, and compare your packages with `constraints.txt` |
| A run was interrupted | start the same command again; `reproduce.py` needs `--resume` |
| `third_party/... is missing` | `python scripts/fetch_third_party.py` |

[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) has more.

## 13. Licences

Our code is under the MIT licence ([LICENSE](LICENSE)). [NOTICE](NOTICE) lists the work of others and its terms: FedLab (Apache-2.0), the deletion operator after GNNDelete (MIT), and the graphs of SNAP. TrustGuard and Guardian come without a licence, so this repository does not contain their code.
