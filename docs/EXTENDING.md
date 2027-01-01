# Extending the artifact

## The crossed test on your own models

The test needs two tables. `fit[s, u, m]` says how well model *m* of split *s* fits the data of unit *u* (a node, a record, a user). `own[s, u]` names the model of this split that never saw *u*. Any model and any kind of data will do.

```python
import sys
sys.path.insert(0, "src")          # or install the package once: pip install --no-deps -e .
import numpy as np
from blindbydesign import crossed, others_minus_own

splits, units, models = 40, 100, 5
rng = np.random.default_rng(0)
# five random groups per split; model m is trained without group m
own = np.stack([rng.permutation(np.arange(units) % models) for _ in range(splits)])
# put your own fits here; in this example, the model without the unit fits 0.2 worse
fit = rng.normal(size=(splits, units, models))
fit -= 0.2 * (own[..., None] == np.arange(models))

result = crossed(others_minus_own(fit), own)
low, high = result["ci"]
print(f"trace {result['estimate']:.3f}, 95% interval {low:.3f} to {high:.3f}, p = {result['p']:.4f}")
```

It prints `trace 0.217, 95% interval 0.178 to 0.255, p = 0.0001`.

- For the success of an attack, pass a table of success rates and `centre=0.5`. Entry *(s, u, m)* is the mean success of the other models of the split against model *m* as the reference (Equation 6).
- `class_centred` removes shifts that a model applies to all data with one label (Equation 3).
- `holm` corrects the p-values of several tests.
- `result["mde"]` is the minimum detectable effect, which says how small a trace the test would have missed.

## An unlearning method of your own

Write a function that gets a request and returns the new weights, and register it. `examples/noise_method.py` is a complete example:

```python
@register
def noise(r: Request, scale: float = 0.05) -> dict:
    draw = torch.randn(len(r.base), generator=torch.Generator().manual_seed(r.seed))
    return {"flat": r.base + scale * draw}
```

```bash
python scripts/rate_method.py noise --plugin examples/noise_method.py                         # two splits, 10 seconds
python scripts/rate_method.py noise --plugin examples/noise_method.py --splits 24 --workers 32    # as in the paper; trains 132 models first
```

The first command prints what the method keeps, removes and leaves. With two splits, the intervals are much too wide for a conclusion. `python scripts/show.py "Table 7"` has the values of the methods in the paper, and of exact retraining, which is the target.

## Another baseline or attack

- **A published evaluation.** Add a function to `published/evaluations.py` that returns arrays named `stat_...` (one score per group of deleted edges and model) and `edge_...` (one score per deleted edge and model), and put it into `EVALUATIONS`. `analysis/published_report.py` then computes its range and the crossed test on single edges.
- **An adversary.** Write a task in `runs/tasks.py` that stores the success of every audited node for every pair of models, shape (nodes, 1 + models, models), as `attack` does, and add it to `TASKS`. `analysis/planned.py` (`attack_table`, `crossed_success`) turns such a table into a test.

## A graph of your own

```bash
python scripts/add_graph.py mygraph edges.csv --title "My graph"     # columns: source,target,rating,time
python scripts/quick_experiment.py --graph mygraph                   # the crossed test with ten models
python scripts/queue_runs.py --output runs/mygraph train__mygraph__N__{0..23}__{0..4}
python scripts/run_queue.py --output runs/mygraph --workers 32
python scripts/analyze.py mygraph trace --scores runs/mygraph
```

`add_graph.py` converts the edges, draws the audited nodes by the rule of the paper, and adds the graph to `configs/graphs.yaml`. It also says if snapshots are empty. `python scripts/add_graph.py mygraph --remove` deletes the files and the entry again. Names of nodes may be any text. `rate_method.py --graph mygraph` rates unlearning methods on it, and the other attacks run by name ([names of runs](EXPERIMENTS.md#names-of-runs)). The list of the paper's runs and the comparison with the paper keep the two Bitcoin graphs only.

## Other parameters

All parameters are in `configs/*.yaml`. To keep the originals, work on a copy:

```bash
cp -r configs my_configs             # then edit my_configs/model.yaml, for example rounds: 100
export BBD_CONFIGS=$PWD/my_configs
python scripts/quick_experiment.py --output runs/rounds100
unset BBD_CONFIGS
```

Every command reads the folder that `BBD_CONFIGS` names. Use a new `--output` for every set of parameters, because finished runs are not repeated. The archived scores belong to the original parameters.

## Another metric

The fit of a node is computed in `Audit.tables` of `analysis/planned.py`. It is the negative cross-entropy per edge, and Table 6 has the trust logit as a second choice (`margin`). Add your metric there as another reading of the logits. No model has to be trained again,
because the archive has the logit of every audited edge.

## More plots

`analysis/figures.py` lists the plots with the results that they read. A new plot is a module with a function `draw(folder, target, style)`, where `style` is a `Style` from `analysis/figure_style.py`. The modules `figure_dose.py`, `figure_left.py` and `figure_nodes.py` are examples.

## Before you share a change

```bash
python scripts/run_tests.py --quick        # two minutes
python scripts/reproduce.py                # the numbers of the paper must not change
ruff check . && ruff format --check .      # style; the settings are in pyproject.toml
make checksums                             # after `git add`
```
