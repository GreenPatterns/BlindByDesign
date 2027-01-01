# Architecture

![Five layers: commands; runs and analysis; attacks, unlearning and published evaluations; the crossed test and the trust model; and the inputs.](../assets/diagrams/modules.png)

*Each layer uses itself and the layers below it. The crossed test (orange) needs only two tables of numbers, so it also works for other models.*

## Modules

All modules lie in `src/blindbydesign/`.

| Module | What it does | Place in the paper |
| --- | --- | --- |
| `core/crossed_test.py` | class centering, the tables of trace and success, the permutation test, Holm's method, the bootstrap over nodes | Equations 3, 4 and 6, Algorithm 1 |
| `core/world.py` | graphs, snapshots, clients, audited nodes, groups, withheld edges, input features, seeds | Sections 2.1, 4.1, 4.5 and 5 |
| `models/trustmodel/`, `models/fedlab/` | the trust model and its original training loop | Section 2.1 |
| `models/fast_trainer.py` | the same training, several times faster; all experiments use it | Section 5 |
| `models/readout.py` | the trust logit of every edge, and of edges that an adversary plants | Sections 4.2 and 4.3 |
| `models/centralized.py` | one client instead of four | Appendix F |
| `attacks/partner_search.py` | the stranger and the acquaintance, and the placebo node | Sections 4.3 and 4.5 |
| `attacks/observer.py` | the observer | Section 4.3 |
| `attacks/current_graph.py` | all four adversaries on the exact current graph, and the control on another group's graph | Section 6.3, Table 8 |
| `attacks/link_attack.py` | the usual link attack | Sections 3 and 6.1 |
| `unlearning/methods.py` | five unlearning methods and the control | Section 5, Appendix F |
| `published/evaluations.py`, `whole_request.py`, `idea_method.py` | the evaluations of IDEA, GNNDelete and Lethe | Section 6.1, Appendix E |
| `published/trust_models.py`, `blindness.py` | TrustGuard, Guardian and the signed GCN; is an attack blind? | Section 3.1, Table 2 |
| `runs/tasks.py`, `schedule.py`, `runner.py` | every run of the paper, their list, and the workers | |
| `analysis/planned.py` | the planned estimates, among them the insider and Equations 8 to 10 | Sections 6.2 to 6.4 |
| `analysis/additions.py` | the estimates that were added to the plan later | Sections 6.2 to 6.4, Appendix G |
| `analysis/published_report.py` | the published evaluations | Table 3 |
| `analysis/paper_numbers.py` | every number of the paper by its name | all |
| `analysis/places.py`, `reproduction.py`, `figure*.py` | tables, steps behind each place, plots | all tables, Figures 2 to 4 |
| `config.py`, `paths.py` | parameters from `configs/`, and all folders | |

## The trust model and its training

![The network: random features, three message-passing layers per snapshot, a temporal layer and a head. Training: four clients, one per period, whose weights a server averages for 50 rounds.](../assets/diagrams/model.png)

*The network scores a pair of nodes as trust or distrust. The last snapshot of each client never enters the loss and serves as a control.*

`models/trustmodel/` has the network in its original form and `models/fedlab/` the original federated training. `models/fast_trainer.py` computes the same thing with less work: it embeds only the nodes that occur in a training edge, and only the
last time step of the temporal layer. `tests/known_answers/check_round.py` runs one round with all four clients in both versions, in double precision, and compares all weights.

## The data path

![From the SNAP download over snapshots, clients and random groups to the training input.](../assets/diagrams/data.png)

*Every model of a split gets the graph without one group of audited nodes. The input features are computed on that graph, so no deleted edge reaches a model through them.*

## How a run works

`scripts/queue_runs.py` writes one empty file per run into `runs/<name>/queue/`. Its name says everything: `020__train__bitcoinotc__N__0__3` has priority 20 and calls `train("bitcoinotc", "N", 0, 3)` in `runs/tasks.py`. `scripts/run_queue.py`
starts workers. Each worker moves a file to `running/`, calls the task on one core, and moves the file to `done/` or `failed/`. Moving a file is atomic, so several machines can share a folder. A task that needs the result of another one goes back to
the queue until that result exists. Each task writes one file under a temporary name and renames it at the end, so there are no half-written results.

## How a number gets into the paper

1. A section of `analysis/planned.py` or `analysis/additions.py` reads scores and writes one result file (`scripts/analyze.py --list`).
2. `analysis/paper_numbers.py` turns all results into 4,180 named numbers and table rows.
3. The paper inserts them by name. Nobody types a result by hand.

`results/reference/sources.json` has the way back: from a number to the result files that it comes from. To find the code of a number, search its name in `analysis/paper_numbers.py`.

## Names in the paper, the code and the plan

The code and the files are older than the last version of the paper and call nodes *users* and labels *ratings*.

| Paper | Code and files | Plan (`PLAN.md`) |
| --- | --- | --- |
| node, trust edge, distrust edge | user, trust rating, distrust rating | the same as in the code |
| Stranger | `none_...`, `stranger` | S6 |
| Acquaintance | `half_...`, `acquaintance` | S7 |
| Insider | `insider`, `membership` | S8 |
| Observer | `rating`, `observer`, `calibrated` | S9 |
| Confidence push (the control) | `push` | bounded push |
| Influence update | `influence` | GIF |
| later edges | `never` (never trained on) | never-trained edges |
| kind of model (main analysis, dose, ...) | arm: `N`, `H`, `U`, `L`, `D3`, `D10`, `D30` | arm |

The plan is copied word for word. Its *panel review* and *review points* are comments on earlier drafts of the paper. It also uses the file names of its time:

| In the plan | Now |
| --- | --- |
| `crossed5.py`, `world.py`, `fasttrain.py` | `core/crossed_test.py`, `core/world.py`, `models/fast_trainer.py` |
| `attack.py`, `rating.py`, `current.py`, `linkattack.py`, `unlearn.py` | `attacks/partner_search.py`, `observer.py`, `current_graph.py`, `link_attack.py`, `unlearning/methods.py` |
| `cases/` | `published/` |
| `analysis/analyze.py`, `more.py`, `write_macros.py`, `cases_report.py` | `analysis/planned.py`, `additions.py`, `paper_numbers.py`, `published_report.py` |
| `out/`, `vendor/COMMITS.txt` | `results/scores/`, `third_party/FILES.txt` |
