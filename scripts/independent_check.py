"""The main result of the paper in 30 lines that use none of our code: the trace on trust and on distrust edges (tests 2 and 3 of Table 4).

    python scripts/export_scores.py bitcoinotc scores     # writes the archived scores as plain files
    python scripts/independent_check.py scores

In every split, five models are trained, each without the edges of one group of nodes. The trace of a node is the mean fit of its edges under the
four models that were trained on them, minus the fit under the model that was not. The test reassigns the five models of every split at random.

Compare the traces with tests 2 and 3 of Table 4 (python scripts/show.py "Table 4"). They must be the same. The intervals may differ by a few tenths,
because this script draws 2,000 random reassignments with a seed of its own, and the paper 10,000.
"""

import csv
import sys

import numpy as np

folder, rng = sys.argv[1], np.random.default_rng(0)
edges = list(csv.DictReader(open(f"{folder}/edges.csv")))
node, label, kind = (np.array([e[k] for e in edges]) for k in ("node", "label", "kind"))
table = list(csv.reader(open(f"{folder}/groups.csv")))
column, groups = {n: i for i, n in enumerate(table[0])}, np.array(table[1:], int)  # (splits, nodes)
logits = np.load(f"{folder}/logits.npy").astype(float)  # (splits, 5 models, edges)

for name, value, sign in (("trust", "1", 1), ("distrust", "0", -1)):
    rows = np.flatnonzero((label == value) & (kind == "trained"))
    fit = -np.logaddexp(0, -sign * logits[..., rows])  # minus the cross-entropy of the true label
    nodes = sorted(set(node[rows]), key=column.get)
    fit = np.stack([fit[..., node[rows] == n].mean(-1) for n in nodes], -1)  # mean over the edges of a node
    fit -= fit.mean(-1, keepdims=True)  # class centering: every model has mean 0
    group = groups[:, [column[n] for n in nodes]]  # the model of a split that never saw the node

    def trace(order):  # order[s, m]: the model that plays the part of model m
        own = np.take_along_axis(fit, np.take_along_axis(order, group, 1)[:, None], 1)[:, 0]
        return ((fit.sum(1) - own) / 4 - own).mean()

    same = np.tile(np.arange(5), (len(fit), 1))
    observed, null = trace(same), [trace(rng.permuted(same, axis=1)) for _ in range(2000)]
    p = (1 + sum(abs(x) >= abs(observed) for x in null)) / 2001
    print(
        f"{name} edges: trace {1000 * observed:.1f} +- {1960 * np.std(null):.1f} mnat, p = {p:.4f}, {len(nodes)} nodes"
    )
