"""IDEA's update (published/idea_method.py) against its formula with an explicit Hessian, on a small random graph without dropout.

After T steps the recursion h <- v + h - H h / scale, started at v, gives h / scale = sum_{k=0..T} (I - H / scale)^k v / scale.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.published import idea_method  # noqa: E402
from blindbydesign.published.evaluations import both_ways, propagation, two_layers  # noqa: E402

torch.set_default_dtype(torch.float64)
worst = 0.0
for kind, act in (("SGC", lambda h: h), ("GCN", F.relu)):
    rng, n, classes = np.random.default_rng(5), 30, 3
    pairs = np.array(sorted({tuple(sorted(p)) for p in rng.integers(n, size=(70, 2)) if p[0] != p[1]}))
    lost, kept, y = pairs[:6], pairs[6:], torch.from_numpy(rng.integers(classes, size=n))
    x, train = torch.from_numpy(rng.normal(size=(n, 4))), torch.arange(0, n, 2)
    whole, public = (propagation(both_ways(e), n, self_loops=False).to(torch.float64) for e in (pairs, kept))
    k = SimpleNamespace(
        x=x,
        act=act,
        whole=whole,
        public=public,
        pairs=pairs,
        lost=lost,
        n=n,
        train_nodes=train,
        data=SimpleNamespace(y=y),
    )
    w = [torch.from_numpy(rng.normal(size=(5, 4))), None, torch.from_numpy(rng.normal(size=(classes, 5))), None]
    idea_method.two_layers = lambda w, x, p, act, drop=0.0: two_layers(w, x, p, act)  # the same passes without dropout
    idea_method.RECURSION["small"] = (100, 500.0)
    ours = idea_method.update(k, w, "small", 0)
    # two hops of the endpoints of the deleted edges, by matrix powers
    a = np.eye(n, dtype=int)
    for i, j in pairs:
        a[i, j] = a[j, i] = 1
    near = torch.from_numpy(np.flatnonzero((np.linalg.matrix_power(a, 2)[np.unique(lost)] > 0).any(0)))
    shapes = [w[0].shape, w[2].shape]
    split = lambda t: [t[: shapes[0].numel()].view(shapes[0]), None, t[shapes[0].numel() :].view(shapes[1]), None]
    flat = torch.cat([w[0].flatten(), w[2].flatten()])
    loss = lambda t, graph, rows: F.cross_entropy(two_layers(split(t), x, graph, act)[rows], y[rows], reduction="sum")
    gradient = lambda graph: torch.autograd.functional.jacobian(lambda t: loss(t, graph, near), flat)
    v, h = gradient(whole) - gradient(public), torch.autograd.functional.hessian(lambda t: loss(t, whole, train), flat)
    step, total, term = torch.eye(len(flat)) - h / 500, torch.zeros_like(v), v.clone()
    for _ in range(101):
        total, term = total + term, step @ term
    expected = flat + total / 500
    got = torch.cat([ours[0].flatten(), ours[2].flatten()])
    gap = float((got - expected).abs().max())
    worst = max(worst, gap)
    print(kind, "largest difference", gap, "largest change of a weight", float((expected - flat).abs().max()))
sys.exit(worst > 1e-9)
