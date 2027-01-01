"""published/evaluations.py against the authors' own classes and functions, on a random graph with random weights.

Also loads the two trust models whose code the artifact runs as it is."""

import ast
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import distance
from torch_geometric.nn.conv.gcn_conv import gcn_norm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.paths import THIRD_PARTY  # noqa: E402
from blindbydesign.published import evaluations as ev  # noqa: E402
from blindbydesign.published.trust_models import authors  # noqa: E402


def pick(path: str, names: list[str], scope: dict) -> dict:
    """The named functions of a file whose imports are not available here."""
    tree = ast.parse((THIRD_PARTY / path).read_text())
    body = [
        node
        for top in tree.body
        for node in ([top] if not isinstance(top, ast.ClassDef) else top.body)
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    exec(compile(ast.Module(body, []), path, "exec"), scope)
    return scope


torch.manual_seed(0)
rng, n = np.random.default_rng(0), 60
pairs = ev.random_pairs(n, 200, np.zeros((0, 2), int), rng)
graph, x = ev.both_ways(pairs), torch.randn(n, 12) * (torch.rand(n, 12) < 0.15)
bad = []


def report(text: str, what: str, worst: float, limit: float) -> None:
    print(text)
    if not worst <= limit:
        bad.append(what)


def compare(what: str, ours: torch.Tensor, theirs: torch.Tensor, w: list, net) -> None:
    grads = torch.autograd.grad(ours.pow(2).sum(), [v for v in w if v is not None], retain_graph=True)
    net.zero_grad()
    theirs.pow(2).sum().backward()
    d = max(
        float((g - v.grad).abs().max() / v.grad.abs().max()) for g, v in zip(grads, [v for v in w if v is not None])
    )
    o = float((ours - theirs).abs().max())
    report("%-34s output differs by %.1e, gradient by %.1e (relative)" % (what, o, d), what, max(o, d), 1e-6)


net = ev.vendor("GNNDelete/gcn.py").GCN(type("A", (), {"in_dim": 12, "hidden_dim": 16, "out_dim": 8}))
w = [net.conv1.lin.weight, net.conv1.bias, net.conv2.lin.weight, net.conv2.bias]
compare(
    "GNNDelete GCN, undirected graph", ev.two_layers(w, ev.features(x), ev.propagation(graph, n)), net(x, graph), w, net
)
one_way = torch.from_numpy(pairs.T.copy())
compare("GNNDelete GCN, one direction only", ev.two_layers(w, x, ev.propagation(one_way, n)), net(x, one_way), w, net)

zoo, data = ev.vendor("IDEA/gnn_zoo.py"), types.SimpleNamespace(x=x, edge_index=graph)
weight = gcn_norm(graph, None, n, add_self_loops=False)[1]
for name, cls, act in (("SGC", zoo.SGCNet, lambda h: h), ("GCN", zoo.GCNNet, F.relu)):
    net = cls(12, 5).eval()
    w = [net.convs[0].lin.weight, None, net.convs[1].lin.weight, None]
    ours = ev.two_layers(w, ev.features(x), ev.propagation(graph, n, self_loops=False), act).log_softmax(1)
    compare(f"IDEA {name}", ours, net.forward_once(data, weight), w, net)
    alone = ev.both_ways(pairs[(pairs >= 5).all(1)])  # nodes 0 to 4 lose all edges
    out = net.forward_once(
        types.SimpleNamespace(x=x, edge_index=alone), gcn_norm(alone, None, n, add_self_loops=False)[1]
    ).detach()
    report(
        "%-34s differs from the uniform one by %.1e; two other nodes differ by %.2f"
        % (
            f"IDEA {name}, output without edges",
            float((out[:5].exp() - 0.2).abs().max()),
            float((out[10] - out[11]).abs().max()),
        ),
        f"IDEA {name}, output without edges",
        float((out[:5].exp() - 0.2).abs().max()),
        1e-6,
    )

scope = pick("IDEA/attack_eraser.py", ["average", "hadamard", "weighted_l1", "weighted_l2", "concate_all"], {"np": np})
kl = pick("IDEA/utils.py", ["kl_divergence"], {"np": np})["kl_divergence"]
names = ("cosine", "euclidean", "correlation", "chebyshev", "braycurtis", "canberra", "cityblock", "sqeuclidean")
q = rng.dirichlet(np.ones(6), 40)
theirs = np.stack(
    [
        np.concatenate(
            (
                scope["concate_all"](a, b),
                [getattr(distance, k)(a, b) for k in names],
                scope["concate_all"](np.array([kl(a, b)]), np.array([kl(b, a)])),
            )
        )
        for a, b in zip(q[:20], q[20:])
    ]
)
gap = np.abs(ev.similarities(q[:20], q[20:]) - np.nan_to_num(theirs)).max()
report(
    "%-34s differs by %.1e, %d columns" % ("IDEA attack input", gap, theirs.shape[1]), "IDEA attack input", gap, 1e-9
)

net = ev.vendor("Lethe/GCN.py").GCN(12, [16], 5).eval()
w = [net.convs[0].lin.weight, net.convs[0].bias, net.convs[1].lin.weight, net.convs[1].bias]
compare("Lethe GCN", ev.two_layers(w, ev.features(x), ev.propagation(graph, n)), net(x, graph), w, net)
theirs = pick("Lethe/DataSplitterGraph.py", ["_compute_walk_centrality"], {"torch": torch})["_compute_walk_centrality"](
    types.SimpleNamespace(k=2), types.SimpleNamespace(x=x, edge_index=graph), pairs.tolist()
)
gap = np.abs(ev.walk_centrality(pairs, n) - np.array(theirs)).max()
report("%-34s differs by %.1e" % ("Lethe walk centrality", gap), "Lethe walk centrality", gap, 1e-6)

from sklearn.metrics import roc_auc_score  # noqa: E402

scope = pick(
    "Lethe/link_stealing_attack_0.py",
    ["compute_auc", "attack_0", "write_auc"],
    {"np": np, "roc_auc_score": roc_auc_score, **{k: getattr(distance, k) for k in names}, "print": lambda *a: None},
)
q = rng.dirichlet(np.ones(5), n)
some, never = pairs[:50], ev.random_pairs(n, 80, pairs, rng)
d = lambda e: 1 - (q[e[:, 0]] * q[e[:, 1]]).sum(1) / np.sqrt((q[e[:, 0]] ** 2).sum(1) * (q[e[:, 1]] ** 2).sum(1))
value = ev.auc(d(some), d(never))
gap = abs(max(value, 1 - value) - scope["compute_auc"](q, some.tolist(), never.tolist()))
report("%-34s differs by %.1e" % ("Lethe link-stealing AUC", gap), "Lethe link-stealing AUC", gap, 1e-9)
y = torch.from_numpy(rng.integers(5, size=n))
gap = float((ev.quick([v.detach() for v in w], ev.features(x))(x, graph) - net(x, graph)).abs().max())
report("%-34s output differs by %.1e" % ("Lethe GCN, short form", gap), "Lethe GCN, short form", gap, 1e-6)
print(
    "Lethe edge attack with their class: accuracy %.3f with their network, %.3f with the short form"
    % (
        ev.toggle_attack(net, x, y, graph, pairs[:40], 3, 30),
        ev.toggle_attack(ev.quick([v.detach() for v in w], ev.features(x)), x, y, graph, pairs[:40], 3, 30),
    )
)
for folder in ("TrustGuard/code", "Guardian/guardian_code"):
    print("%-34s loads: %s" % (folder, authors(folder, "gcn").GCNTrainer.__name__))
raise SystemExit("too far apart: " + ", ".join(bad) if bad else 0)
