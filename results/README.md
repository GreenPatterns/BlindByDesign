# Results

| Folder | Content | Who writes it |
| --- | --- | --- |
| `reference/` | the values behind the paper: 4,180 named numbers and table rows (`numbers.json`), of which the paper prints 461 in its text and figures and the rest in tables or not at all; the eight tables with data as Markdown and CSV (`tables/`); Figures 2 to 4 and their plotted values (`figures/`) | we did; do not change it |
| `scores/` | the archived scores of all models of the paper (1 GB), from which everything in `reference/` is computed | we did; do not change it |
| `reproduced/` | what you compute on your machine. Git ignores this folder | `scripts/reproduce.py` |

Results of models that you train yourself go to `runs/<name>/`, never into this folder.

## reference/

| File | Content |
| --- | --- |
| `numbers.json` | every number by its name, in LaTeX. 340 numbers have the value `??`, because they do not exist for a result, for example a minimum detectable effect that was not computed. The paper uses none of these 340 |
| `places.json` | which numbers appear in which table, figure or section |
| `sources.json` | from which results of the analysis each number comes, so that `scripts/reproduce.py "Table 6"` runs only the steps that Table 6 needs |
| `two_tests.md` | the permutation test and the t test side by side for every test of the tables |
| `tables/`, `figures/` | the tables and plots. `scripts/reproduce.py` writes the same files into `reproduced/` |

In the names of numbers, `otc` is BitcoinOTC and `alp` BitcoinAlpha, `Dis` means distrust edges, `Ci` at the end a 95% interval and `Mde` the minimum detectable effect. `scripts/show.py <name>` prints one of them.

## scores/

The scores are NumPy archives. Open one with `numpy.load(file)`. Each split has five retrained models with the numbers 0 to 4: model *m* was trained without the edges of group *m*. Number 9 is the original model, which was
trained on all nodes. The archive calls nodes *users*.

| Folder | One file | Main arrays |
| --- | --- | --- |
| `packed/` | up to 36 splits of one kind of model; `part2` and `part3` have the next ones | `logits` (splits, models, edges): the trust logit of each edge; `rows`: the number of each edge in the graph; `view`: 0 if the edge was scored on the input of the last training step, 1 if on the full graph |
| `models/` | one model; only splits 0 and 1 | `flat`: all 59,904 weights; `logits` (2, edges): both views |
| `attack/`, `search/` | one split; stranger and acquaintance search for trust partners, and for distrust partners | `none_logit` (stranger) and `half_logit` (acquaintance), shape (nodes, 6, 5). Row 0 has the plain AUC of each model. Entry (1 + *a*, *b*) is the AUC of the difference between model *a* and model *b*. Names with `placebo` belong to a node that never existed |
| `rating/` | one split; the observer | `logits` (models, edges) with hidden labels, `rows`, `groups` |
| `leak*/`, `search_leak_selected/` | one split; the searches on models after unlearning | the same names as in `attack/`, shape (nodes, 31): the original model, and then each of the six `methods` after the request of each of the five groups |
| `link*/` | one split; the usual link attack | for the nodes of group *g*: `logit_g`, `pairs_g`, `degree_g`. `link_control/` has only `pairs` |
| `current/`, `current_control/`, `search_current/`, `search_control/` | one split; the adversaries on the exact current graph, and on that of another group | `observer`, `insider`, `stranger_pairs`, `acquaintance_pairs` |
| `central*/` | one split; one client instead of four | `one`, `four` and the names of the variants: one logit per edge |
| `cases/` | one split of a published evaluation, or one check of blindness (`.json`) | names that begin with `stat_` are the scores of the evaluation |

The names in `packed/` say which models a file holds:

- `<graph>_N` has the models of the main analysis. In `D3`, `D10` and `D30`, the edges of the audited nodes have 3, 10 or 30 times the weight in the loss. `L` is training over 150 rounds, `U` is training without class weights, and `H` withholds a quarter of the edges.
- `<graph>_<method>` has the models that unlearned from the original model, and `<graph>_other_<method>` those that unlearned from a retrain.
- `<graph>_two` has the models that were trained without two groups, and `<graph>-new_N` the models for the second set of audited nodes.
- `<graph>_more_settings.json` and `<graph>_more_small.json` have the results for all settings and for small requests. The models behind them are not included.

Folders with `_selected` in their name have the attacks on the models of the selected settings.
