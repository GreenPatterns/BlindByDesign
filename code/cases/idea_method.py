"""IDEA's own unlearning in IDEA's evaluation, and other inputs for its attack.

    python cases/idea_method.py <Cora|CiteSeer|PubMed> <split> [SGC|GCN]

The request is the whole forget set of evaluations.py, as in the published protocol. Four models: the exact retrain without the forget
set, the original model, the model after IDEA's update, and the same model after the Gaussian noise that IDEA adds to every weight for
its certificate (standard deviation 0.6), which is the model that the authors release. All are read on the graph after the request, the
original model also on the graph before it. The public code does not say in which form the posteriors enter the attack: it stores a
placeholder in their place, and the line that applied a softmax is commented out. The attack therefore runs on four forms: probabilities
(as in evaluations.py), the output of the last layer, its log-softmax, and the softmax of the probabilities.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluations import OUT, auc, both_ways, idea_parts, two_layers  # noqa: E402

NOISE = 0.6                                                                       # idea.py: gaussian_std for GCN and SGC
RECURSION = {"Cora": (100, 500.0), "CiteSeer": (100, 500.0), "PubMed": (10_000, 5e4)}  # idea.py: iteration and scale
FORMS = {"probability": lambda z: z.softmax(1), "output": lambda z: z, "log": lambda z: z.log_softmax(1), "twice": lambda z: z.softmax(1).softmax(1)}


def reached(pairs: np.ndarray, start: np.ndarray, n: int, hops: int = 2) -> np.ndarray:
    """Their find_k_hops: the endpoints of the deleted edges and all nodes within two hops, on the graph before the request."""
    inside = np.zeros(n, bool)
    inside[start] = True
    for _ in range(hops):
        step = inside[pairs[:, 0]] | inside[pairs[:, 1]]
        inside = inside.copy()
        inside[pairs[step].ravel()] = True
    return inside


def update(k, w: list, dataset: str, seed: int) -> list:
    """Their approxi(): v is the gradient on the graph before minus the gradient on the graph after the request, summed over the nodes that the
    request reaches; h <- v + h - H h / scale. The forward passes keep the dropout of the training mode, as their code does."""
    steps, scale = RECURSION[dataset]
    torch.manual_seed(seed)
    a, b = (v.clone().requires_grad_(True) for v in (w[0], w[2]))
    out = lambda graph: two_layers([a, None, b, None], k.x, graph, k.act, 0.5)
    near, y = torch.from_numpy(reached(k.pairs, np.unique(k.lost), k.n)), k.data.y
    before, after = out(k.whole), out(k.public)
    loss = lambda z, rows: F.cross_entropy(z[rows], y[rows], reduction="sum")
    slope = torch.autograd.grad(loss(before, k.train_nodes), (a, b), create_graph=True)
    v = [g1 - g2 for g1, g2 in zip(torch.autograd.grad(loss(before, near), (a, b), retain_graph=True), torch.autograd.grad(loss(after, near), (a, b)))]
    h = [x.clone() for x in v]
    for _ in range(steps):
        hv = torch.autograd.grad(sum((g * x).sum() for g, x in zip(slope, h)), (a, b), retain_graph=True)
        h = [v1 + h1 - hv1 / scale for v1, h1, hv1 in zip(v, h, hv)]
    return [w[0] + h[0] / scale, None, w[2] + h[1] / scale, None]


def run(dataset: str, split: int, model: str = "SGC") -> dict[str, np.ndarray]:
    k = idea_parts(dataset, split, model, 0.05, 3000)
    seed = 100_000 + 10 * split
    retrain, original = k.fit(both_ways(k.kept), seed), k.fit(both_ways(k.pairs), seed + 1)  # the models of whole_request.py
    idea = update(k, original, dataset, 400_000 + split)
    torch.manual_seed(500_000 + split)
    noisy = [None if v is None else v + NOISE * torch.randn(v.shape) for v in idea]
    names, out = ("retrain", "original", "idea", "idea_with_noise"), {}
    size = lambda w: float(torch.sqrt(sum((v ** 2).sum() for v in w if v is not None)))
    minus = lambda p, q: [None if a is None else a - b for a, b in zip(p, q)]
    for name, w in zip((*names, "original_before"), (retrain, original, idea, noisy, original)):
        with torch.no_grad():
            z = two_layers(w, k.x, k.whole if name == "original_before" else k.public, k.act)
        out[f"utility_{name}"] = np.array(float((z[k.test_nodes].argmax(1) == k.data.y[k.test_nodes]).float().mean()))
        for form, change in FORMS.items():
            gone, random = k.steal(change(z).double().numpy(), 600_000 + split)
            out[f"auc_{form}_{name}"] = np.array(auc(gone, random))
    out.update(change=np.array(size(minus(idea, original))), to_retrain=np.array(size(minus(retrain, original))), noise=np.array(size(minus(noisy, idea))), weights=np.array(size(original)))
    return out


def main() -> None:
    torch.set_num_threads(1)
    dataset, split, *rest = sys.argv[1:]
    path = OUT / "cases" / "_".join(["method", "idea", dataset, *rest]) / f"s{int(split):03d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **run(dataset, int(split), *rest))


if __name__ == "__main__":
    main()
