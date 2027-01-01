"""Definition 3.1 for the three published evaluations: is the order of the candidates the same for two nodes without edges?

    python scripts/run_published.py blindness <gnndelete|idea|lethe> <dataset> [SGC|GCN|easy|hard]
    python scripts/run_published.py blindness isolated            share of IDEA's deleted edges that leave an endpoint without edges

Trains the original model and the attack as evaluations.py does, removes all edges of 50 random nodes from the graph, and scores
every other node as a partner of each of them with the attack of the paper: IDEA's link-stealing network, the inner product of
GNNDelete, the similarity of the posteriors for Lethe. Writes the same summary as trust_models.py blindness.

IDEA's code computes the edge weights of GCN and SGC with gcn_norm(..., add_self_loops=False), and the layers have no bias. The
output of a node without edges is therefore zero for any weights.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import torch

from blindbydesign.paths import run_folder
from blindbydesign.published import evaluations as ev
from blindbydesign.published.trust_models import compare

reads, networks = [], []  # every reading of a trained model, every network that the evaluation builds


def original_model(name: str, dataset: str, rest: list[str]) -> tuple:
    """Weights, features and activation of the original model, and IDEA's attack network for it."""
    inner = ev.two_layers

    def recorded(w, x, p, act=ev.F.relu, drop=0.0):
        if drop == 0 and not torch.is_grad_enabled() or name == "idea" and drop == 0:
            reads.append(([None if v is None else v.detach().clone() for v in w], x, act))
        return inner(w, x, p, act, drop)

    class Recorded(torch.nn.Sequential):
        def __init__(self, *layers):
            super().__init__(*layers)
            networks.append(self)

    ev.GROUPS, ev.two_layers, ev.torch.nn.Sequential = (
        1,
        recorded,
        Recorded,
    )  # one group: the last model that is read is the original one
    ev.EVALUATIONS[name](dataset, 0, *rest, **({"probes": 0} if name == "lethe" else {}))
    ev.two_layers = inner
    return reads[-1]


def graph_of(name: str, dataset: str) -> np.ndarray:
    kind = {"gnndelete": "CitationFull", "idea": "Planetoid", "lethe": "Amazon"}[name]
    return ev.undirected_pairs(ev.public_graph(kind, dataset)[0].edge_index)


def isolated() -> dict:
    """Over the forget sets of evaluations.idea (same seeds): mean share of the edges with an endpoint that has no edge left."""
    share = {}
    for dataset in ("Cora", "CiteSeer", "PubMed"):
        pairs, values = graph_of("idea", dataset), []
        for split in range(48):
            forget = np.random.default_rng([32, split]).choice(len(pairs), int(0.05 * len(pairs)), replace=False)
            degree = np.bincount(np.delete(pairs, forget, 0).ravel(), minlength=pairs.max() + 1)
            values.append(float((degree[pairs[forget]] == 0).any(1).mean()))
        share[dataset] = {
            "mean": float(np.mean(values)),
            "smallest": min(values),
            "largest": max(values),
            "splits": len(values),
        }
    return share


def main() -> None:
    torch.set_num_threads(1)
    folder = run_folder() / "cases"
    folder.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "isolated":
        (folder / "isolated_idea.json").write_text(json.dumps(isolated(), indent=1))
        return
    name, dataset, *rest = sys.argv[1:]
    (w, x, act), pairs = original_model(name, dataset, rest), graph_of(name, dataset)
    n, rng = x.shape[0], np.random.default_rng(0)
    gone = rng.choice(np.unique(pairs), 50, replace=False)
    left = pairs[~np.isin(pairs, gone).any(1)]
    others = rng.choice(np.setdiff1d(np.unique(left), gone), 50, replace=False)
    with torch.no_grad():
        z = ev.two_layers(w, x, ev.propagation(ev.both_ways(left), n, self_loops=name != "idea"), act).double()
    if name == "gnndelete":
        score = lambda u: (z @ z[u]).numpy()
    elif name == "lethe":
        q = z.softmax(1)
        q = q / q.norm(dim=1, keepdim=True)
        score = lambda u: (q @ q[u]).numpy()
    else:
        q, net = (
            z.softmax(1).numpy(),
            networks[1].eval(),
        )  # attack networks: retrain, original model, original model on the original graph
        inputs = {int(u): ev.similarities(np.repeat(q[[u]], n, 0), q) for u in np.r_[gone, others]}
        every = np.concatenate(list(inputs.values()))
        mean, scale = every.mean(0), np.where(every.std(0) == 0, 1, every.std(0))

        def score(u: int) -> np.ndarray:
            with torch.no_grad():
                out = net.double()(torch.from_numpy((inputs[u] - mean) / scale))
            return (out[:, 1] - out[:, 0]).numpy()

    label = "_".join([name, *rest]) if name == "idea" else name
    out = {
        "network": label,
        "dataset": dataset,
        "deleted_users": compare(score, gone, n),
        "users_with_edges": compare(score, others, n),
        "largest_difference_of_deleted_embeddings": float((z[torch.from_numpy(gone)] - z[int(gone[0])]).abs().max()),
        "largest_difference_of_other_embeddings": float((z[torch.from_numpy(others)] - z[int(others[0])]).abs().max()),
    }
    for part, users in (("deleted_users", gone), ("users_with_edges", others)):
        table = np.stack([score(int(u)) for u in users])
        ranks = np.argsort(np.argsort(table, 1), 1)
        out[part]["median_rank_correlation"] = float(np.median(np.corrcoef(ranks)[np.triu_indices(len(users), 1)]))
    path = folder / f"blindness_{label}_{dataset}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
