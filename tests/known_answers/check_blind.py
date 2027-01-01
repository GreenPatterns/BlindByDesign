"""Proposition 3.2 and Theorem 3.3 of the paper (blind attacks) on random networks, and the exceptions that the text names.

Everything is made up. python tests/known_answers/check_blind.py
"""

import numpy as np

rng, bad = np.random.default_rng(0), 0
NODES, WIDTH, CLASSES, RUNS, EPS = 14, 5, 3, 200, 1e-9
LAYERS, HEADS = ("gcn", "mean", "sum", "attention"), ("linear", "bilinear", "mlp", "dot")
softmax = lambda x: np.exp(x - x.max(-1, keepdims=True)) / np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True)


def expect(name: str, ok: bool, detail: str = "") -> None:
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, detail)


def same_order(scores: np.ndarray) -> bool:
    """`scores` is (queries, candidates): does every query rank the candidates alike? Differences below EPS count as ties."""
    gap = scores[:, :, None] - scores[:, None]
    sign = np.where(np.abs(gap) < EPS, 0, np.sign(gap))
    return bool((sign == sign[0]).all())


def network(kind: str, last_loop: bool = True) -> dict:
    return {
        "kind": kind,
        "last_loop": last_loop,
        "W": rng.normal(size=(3, WIDTH, WIDTH)),
        "a": rng.normal(size=(3, 2 * WIDTH)),
        "head": rng.normal(size=(2 * WIDTH, CLASSES)),
        "bias": rng.normal(size=CLASSES),
        "B": rng.normal(size=(WIDTH, WIDTH)),
        "H": rng.normal(size=(2 * WIDTH, 7)),
        "h": rng.normal(size=7),
    }


def embed(net: dict, adj: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Three message-passing layers. Without a loop in the last one, a node's own state reaches the output only through its neighbors."""
    for i, (weight, a) in enumerate(zip(net["W"], net["a"])):
        link = adj + np.eye(len(adj)) * (i < 2 or net["last_loop"])
        h, degree = x @ weight, np.maximum(link.sum(1, keepdims=True), 1)
        if net["kind"] == "gcn":
            link = link / np.sqrt(degree * degree.T)
        elif net["kind"] == "mean":
            link = link / degree
        elif net["kind"] == "attention":
            e = np.tanh((h @ a[:WIDTH])[:, None] + (h @ a[WIDTH:])[None])
            link = link * np.exp(e) / np.maximum((link * np.exp(e)).sum(1, keepdims=True), 1e-300)
        x = np.tanh(link @ h) if i < 2 else link @ h
    return x


def score(net: dict, head: str, zu: np.ndarray, zv: np.ndarray) -> np.ndarray:
    """(queries, candidates)"""
    pair = np.concatenate(np.broadcast_arrays(zu[:, None], zv[None]), -1)
    if head == "linear":
        out = pair @ net["head"] + net["bias"]
        return out[..., 1] - out[..., 0]
    return {
        "bilinear": lambda: zu @ net["B"] @ zv.T,
        "mlp": lambda: np.tanh(pair @ net["H"]) @ net["h"],
        "dot": lambda: zu @ zv.T,
    }[head]()


def attack(
    net: dict, head: str, adj: np.ndarray, x: np.ndarray, users: list[int], candidates: np.ndarray, plant: bool
) -> np.ndarray:
    """Scores of the pairs (user, candidate). With `plant`, the pair is first joined by an edge."""
    if not plant:
        z = embed(net, adj, x)
        return score(net, head, z[users], z[candidates])
    out = np.zeros((len(users), len(candidates)))
    for i, u in enumerate(users):
        for j, v in enumerate(candidates):
            more = adj.copy()
            more[u, v] = more[v, u] = 1
            z = embed(net, more, x)
            out[i, j] = score(net, head, z[[u]], z[[v]])[0, 0]
    return out


# Proposition 3.2: the head of the paper on arbitrary fixed embeddings
orders = {
    k: 0
    for k in (
        "probability of two classes",
        "two of three logits",
        "weighted sum over clients",
        "difference of two models",
        "mean of probabilities",
        "probability of three classes",
    )
}
for _ in range(RUNS):
    q, z, z2 = rng.normal(size=(6, 2, WIDTH)), rng.normal(size=(9, WIDTH)), rng.normal(size=(9, WIDTH))
    W, beta, W2, beta2 = (
        rng.normal(size=(2 * WIDTH, 2)),
        rng.normal(size=2),
        rng.normal(size=(2 * WIDTH, 2)),
        rng.normal(size=2),
    )
    raw = (
        lambda weight, bias, queries, cands: np.concatenate(np.broadcast_arrays(queries[:, None], cands[None]), -1)
        @ weight
        + bias
    )
    one, two = raw(W, beta, q[:, 0], z), raw(W2, beta2, q[:, 1], z2)
    logit = lambda x: x[..., 1] - x[..., 0]
    three = raw(rng.normal(size=(2 * WIDTH, 3)), rng.normal(size=3), q[:, 0], z)
    orders["probability of two classes"] += (
        np.argsort(softmax(one)[..., 1], 1) == np.argsort(softmax(one)[0, :, 1])
    ).all()
    orders["two of three logits"] += same_order(three[..., 1] - three[..., 0])
    orders["weighted sum over clients"] += same_order(
        0.3 * logit(one) + 0.7 * logit(raw(W, beta, q[:, 1], z2))
    )  # one model, other embeddings per client
    orders["difference of two models"] += same_order(logit(one) - logit(two))
    orders["mean of probabilities"] += same_order(softmax(one)[..., 1] + softmax(two)[..., 1])
    orders["probability of three classes"] += same_order(softmax(three)[..., 1])
for name in list(orders)[:4]:
    expect(f"same order for every query, {name}", orders[name] == RUNS, f"{orders[name]} of {RUNS}")
for name in list(orders)[4:]:  # exceptions: the paper claims nothing here, and the check would notice a reordering
    expect(f"order can change, {name}", orders[name] < RUNS, f"same order in {orders[name]} of {RUNS}")

# Theorem 3.3: two nodes without edges, with equal features (u, u') or other ones (w)
u, twin, w, candidates = 0, 1, 2, np.arange(3, NODES)
for kind in LAYERS:
    equal, renamed, differs, reorders, no_loop = [], [], 0, 0, []
    for run in range(RUNS // 4):
        adj = np.triu(rng.random((NODES, NODES)) < 0.3, 1).astype(float)
        adj[[u, twin, w]], adj[:, [u, twin, w]] = 0, 0
        adj, x, net, order = adj + adj.T, rng.normal(size=(NODES, WIDTH)), network(kind), rng.permutation(NODES)
        x[twin] = x[u]
        place = np.argsort(order)  # node i of the graph is node place[i] of the renamed one
        for head in HEADS:
            for plant in (False, True) if run < 10 else (False,):
                s = attack(net, head, adj, x, [u, twin, w], candidates, plant)
                equal.append(np.abs(s[0] - s[1]).max())
                differs += np.abs(s[0] - s[2]).max() > 1e-6
                reorders += head != "linear" and not plant and not same_order(s[[0, 2]])
                there = attack(
                    net,
                    head,
                    adj[np.ix_(order, order)],
                    x[order],
                    place[[u, twin, w]].tolist(),
                    place[candidates],
                    plant,
                )
                renamed.append(np.abs(s - there).max())
        z = embed(network(kind, last_loop=False), adj, x)
        no_loop.append(np.abs(z[u] - z[w]).max())
    expect(
        f"{kind}: renaming the nodes only renames the scores",
        max(renamed) < EPS,
        f"largest difference {max(renamed):.1e}",
    )
    expect(
        f"{kind}: equal scores for nodes without edges and with equal features",
        max(equal) < EPS,
        f"largest difference {max(equal):.1e}, {len(equal)} attacks",
    )
    expect(f"{kind}: other features give other scores", differs == len(equal), f"{differs} of {len(equal)}")
    expect(f"{kind}: other features can give another order", reorders > 0, f"{reorders} attacks")
    expect(
        f"{kind}: no loop in the last layer, one embedding for all nodes without edges",
        max(no_loop) < EPS,
        f"largest difference {max(no_loop):.1e}",
    )
print("problems:", bad)
raise SystemExit(bad > 0)
