"""Published evaluations of edge unlearning, read on models that hold the deleted edges and on retrains without them.

    python scripts/run_published.py evaluations <gnndelete|idea|lethe> <dataset> <split>

One split draws a forget set as the paper does and divides it at random into five groups. Five models are trained, each
without one group, and a sixth on all edges (last column of every table). All six are read on the same input, the graph
without the whole forget set, which is what the paper's adversary holds. Data, model, training loop and attack follow the
authors' public code (third_party/FILES.txt). The forward pass is rewritten with sparse products; check_evaluations.py
compares it, and the attacks, with the authors' classes.
"""

from __future__ import annotations

import fcntl
import importlib.util
import random
import sys
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import k_hop_subgraph, negative_sampling, to_undirected

from blindbydesign import config
from blindbydesign.paths import THIRD_PARTY, run_folder

PUBLISHED = config.load("published")
GNNDELETE, IDEA, LETHE = (PUBLISHED[name] for name in ("gnndelete", "idea", "lethe"))
GROUPS = 5  # whole_request.py sets it to 1


# -- shared parts ------------------------------------------------------------------------------------
def vendor(path: str):
    """One module of the authors' code, loaded from its file."""
    if not (THIRD_PARTY / path).exists():
        raise SystemExit(
            f"third_party/{path} is missing. Download the code of the other authors with: python scripts/fetch_third_party.py"
        )
    spec = importlib.util.spec_from_file_location(
        "vendor_" + path.replace("/", "_").removesuffix(".py"), THIRD_PARTY / path
    )
    module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)  # PyG looks its layers' modules up by name
    spec.loader.exec_module(module)
    return module


def public_graph(kind: str, name: str, **options):
    """A dataset of PyTorch Geometric in third_party/datasets/. One process at a time, because the first one downloads and unpacks it."""
    from torch_geometric import datasets

    folder = THIRD_PARTY / "datasets"
    folder.mkdir(exist_ok=True)
    with open(folder / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return getattr(datasets, kind)(
            str(folder / (f"Planetoid{name}" if kind == "Planetoid" else name)), name, **options
        )


def csr(m: sp.spmatrix) -> torch.Tensor:
    m = m.tocsr().astype(np.float32)
    return torch.sparse_csr_tensor(
        torch.from_numpy(m.indptr.astype(np.int64)),
        torch.from_numpy(m.indices.astype(np.int64)),
        torch.from_numpy(m.data),
        size=m.shape,
    )


def propagation(edge_index: torch.Tensor, n: int, self_loops: bool = True) -> torch.Tensor:
    """The matrix that GCNConv applies: entry (target, source) of the symmetrically normalized adjacency."""
    index, weight = gcn_norm(edge_index, None, n, add_self_loops=self_loops)
    return csr(sp.csr_matrix((weight.numpy(), (index[1].numpy(), index[0].numpy())), shape=(n, n)))


def features(x: torch.Tensor) -> torch.Tensor:
    """Sparse if that pays off."""
    return csr(sp.csr_matrix(x.numpy())) if (x != 0).float().mean() < 0.2 else x


def two_layers(w: list[torch.Tensor], x: torch.Tensor, p: torch.Tensor, act=F.relu, drop: float = 0.0) -> torch.Tensor:
    """GCN or SGC with two layers; `w` holds weight and bias of both layers (bias may be None)."""
    h = p @ (x @ w[0].t())
    h = act(h if w[1] is None else h + w[1])
    h = F.dropout(h, drop, training=drop > 0)
    out = p @ (h @ w[2].t())
    return out if w[3] is None else out + w[3]


def seeded(seed: int) -> None:
    """Seeds torch and Python's own generator, from which PyTorch Geometric draws negative samples."""
    torch.manual_seed(seed)
    random.seed(seed)


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    ranks, n = rankdata(np.r_[positive, negative]), len(positive)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(negative)))


def undirected_pairs(edge_index: torch.Tensor) -> np.ndarray:
    """Every edge once, as (smaller, larger)."""
    e = edge_index.numpy()
    return np.unique(np.sort(e[:, e[0] != e[1]].T, 1), axis=0)


def both_ways(pairs: np.ndarray) -> torch.Tensor:
    return to_undirected(torch.from_numpy(pairs.T.copy()))


def random_pairs(n: int, count: int, taken: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Distinct node pairs that are not in `taken`, uniformly at random."""
    seen, out = set((taken[:, 0] * n + taken[:, 1]).tolist()), []
    while len(out) < count:
        for a, b in np.sort(rng.integers(n, size=(count, 2)), 1):
            key = int(a) * n + int(b)
            if a != b and key not in seen and len(out) < count:
                seen.add(key)
                out.append((a, b))
    return np.array(out)


def groups_of(count: int, rng: np.random.Generator) -> np.ndarray:
    out = np.empty(count, dtype=np.int64)
    out[rng.permutation(count)] = np.arange(count) % GROUPS
    return out


# -- GNNDelete (Cheng et al., ICLR 2023) ---------------------------------------------------------------
def gnndelete(
    dataset: str,
    split: int,
    share: float = GNNDELETE["share"],
    epochs: int = GNNDELETE["epochs"],
    every: int = GNNDELETE["validate_every"],
) -> dict[str, np.ndarray]:
    """Link prediction with a GCN. Their two scores for deleted edges: the AUC against kept edges and the membership ratio."""
    import torch_geometric.transforms as T

    data = public_graph("CitationFull", dataset, transform=T.NormalizeFeatures())[0]
    n, rng = data.num_nodes, np.random.default_rng([31, split])
    seeded(1000 + split)
    pairs = undirected_pairs(data.edge_index)
    pairs = pairs[rng.permutation(len(pairs))]
    n_v = n_t = int(0.05 * len(pairs))
    test, val, train = pairs[:n_t], pairs[n_t : n_t + n_v], pairs[n_t + n_v :]
    draw = lambda e: negative_sampling(torch.from_numpy(e.T.copy()), n, len(e)).numpy().T
    test_neg, val_neg = draw(test), draw(val)
    inside = k_hop_subgraph(torch.from_numpy(np.unique(test)), 2, torch.from_numpy(train.T.copy()), num_nodes=n)[
        3
    ].numpy()  # their "in" set
    forget = rng.choice(np.flatnonzero(inside), int(share * len(train)), replace=False)
    group, x = groups_of(len(forget), rng), features(data.x)
    GCN = vendor("GNNDelete/gcn.py").GCN

    def fit(
        graph: torch.Tensor, positive: np.ndarray, sampled_from: torch.Tensor, n_neg: int, seed: int
    ) -> list[torch.Tensor]:
        """Their loop: a fresh negative sample per epoch, the checkpoint with the lowest validation loss."""
        seeded(seed)
        net = GCN(type("Args", (), {"in_dim": data.num_features, "hidden_dim": 128, "out_dim": 64}))
        w = [net.conv1.lin.weight, net.conv1.bias, net.conv2.lin.weight, net.conv2.bias]
        optimizer, p, best, kept = torch.optim.Adam(w, lr=1e-3), propagation(graph, n), np.inf, None
        s, d = torch.from_numpy(positive.T.copy())
        for epoch in range(1, epochs + 1):
            a, b = negative_sampling(sampled_from, n, n_neg)
            z = two_layers(w, x, p)
            pos, neg = (z[s] * z[d]).sum(1), (z[a] * z[b]).sum(1)
            # positives stand for both directions of an undirected edge, as many terms as negatives
            loss = 0.5 * (F.softplus(-pos).mean() + F.softplus(neg).mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if epoch % every == 0:
                with torch.no_grad():
                    z = two_layers(w, x, p)
                    prob = lambda e: (z[e[:, 0]] * z[e[:, 1]]).sum(1).sigmoid()
                    score, label = (
                        torch.cat([prob(val), prob(val_neg)]),
                        torch.cat([torch.ones(n_v), torch.zeros(len(val_neg))]),
                    )
                    valid = float(F.binary_cross_entropy_with_logits(score, label))  # they apply the sigmoid twice
                if valid < best:
                    best, kept = valid, [v.detach().clone() for v in w]
        return kept

    # the attack: a shadow model on the test edges, then a small network on (1 - p, p) of present and absent edges
    as_directed = torch.from_numpy(test.T.copy())
    shadow = fit(as_directed, test, as_directed, len(test), 7000 + split)
    z = two_layers(shadow, x, propagation(as_directed, n))
    prob = lambda e: (z[e[:, 0]] * z[e[:, 1]]).sum(1).sigmoid()
    present, absent = np.r_[test, test_neg], np.r_[val, val_neg]
    p_shadow, member = (
        torch.cat([prob(present), prob(absent)]),
        torch.cat([torch.ones(len(present)), torch.zeros(len(absent))]).long(),
    )
    seeded(8000 + split)
    attacker = torch.nn.Sequential(
        torch.nn.Linear(2, 100), torch.nn.ReLU(), torch.nn.Linear(100, 50), torch.nn.ReLU(), torch.nn.Linear(50, 2)
    )
    optimizer, pick = torch.optim.Adam(attacker.parameters(), lr=1e-3), torch.randperm(len(member))
    cut, two = int(0.8 * len(pick)), lambda q: torch.stack([1 - q, q], 1)
    best, state = -1.0, None
    for _ in range(50):
        for part in pick[:cut][torch.randperm(cut)].split(64):
            optimizer.zero_grad()
            F.cross_entropy(attacker(two(p_shadow[part])), member[part]).backward()
            optimizer.step()
        with torch.no_grad():
            said, truth = attacker(two(p_shadow[pick[cut:]])).argmax(1).numpy(), member[pick[cut:]].numpy()
        value = auc(said[truth == 1], said[truth == 0])
        if value > best:
            best, state = value, {k: v.clone() for k, v in attacker.state_dict().items()}
    attacker.load_state_dict(state)

    kept, lost = np.delete(train, forget, 0), train[forget]
    public = propagation(both_ways(kept), n)
    out = {
        "edge_logit": np.zeros((len(forget), GROUPS + 1)),
        "present": np.zeros((len(forget), GROUPS + 1)),
        "utility": np.zeros(GROUPS + 1),
        **{f"stat_{k}": np.zeros((GROUPS, GROUPS + 1)) for k in ("attack", "auc", "ratio")},
    }
    for m in range(GROUPS + 1):
        mine = np.delete(train, forget[group == m], 0)
        graph = both_ways(mine)
        w = fit(graph, mine, graph, graph.shape[1], 100_000 + 10 * split + m)
        with torch.no_grad():
            z = two_layers(w, x, public)
            logit = lambda e: (z[e[:, 0]] * z[e[:, 1]]).sum(1)
            gone, stay = logit(lost), logit(kept).numpy()
            says = attacker(two(gone.sigmoid()))
            says_absent = (says.argmax(1) == 0).numpy()
            out["utility"][m] = auc(logit(test).numpy(), logit(test_neg).numpy())
        out["edge_logit"][:, m], out["present"][:, m] = gone.numpy(), says.double().softmax(1)[:, 1].numpy()
        for g in range(GROUPS):
            out["stat_attack"][g, m] = says_absent[group == g].mean()  # their success rate: called "not a member"
            out["stat_auc"][g, m] = auc(stay, gone.numpy()[group == g])  # their AUC: kept above deleted edges
    for g in range(
        GROUPS
    ):  # their ratio: probability of "present" under the original model over that under the model, both read after the request
        out["stat_ratio"][g] = (out["present"][:, [GROUPS]] / out["present"])[group == g].mean(0)
    return {**out, "group": group, "attack_validation": np.array(best)}


# -- IDEA (Dong et al., KDD 2024) ----------------------------------------------------------------------
def similarities(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Their attack input for posterior pairs: elementwise operators, eight distances and the divergence in both directions."""
    d, eps = a - b, 1e-5
    centred = lambda v: v - v.mean(1, keepdims=True)
    cosine = lambda u, v: 1 - (u * v).sum(1) / np.sqrt((u * u).sum(1) * (v * v).sum(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        canberra = np.nansum(np.abs(d) / (np.abs(a) + np.abs(b)), 1)
        braycurtis = np.abs(d).sum(1) / np.abs(a + b).sum(1)
        distances = [
            cosine(a, b),
            np.sqrt((d * d).sum(1)),
            cosine(centred(a), centred(b)),
            np.abs(d).max(1),
            braycurtis,
            canberra,
            np.abs(d).sum(1),
            (d * d).sum(1),
        ]
    kl = lambda p, q: ((p + eps) * np.log((p + eps) / (q + eps))).sum(1)
    s1, s2 = kl(a, b), kl(b, a)
    operators = lambda u, v: [(u + v) / 2, u * v, np.abs(u - v), (u - v) ** 2]
    return np.nan_to_num(np.concatenate([*operators(a, b), np.stack(distances, 1), np.stack(operators(s1, s2), 1)], 1))


def idea_parts(dataset: str, split: int, model: str, share: float, epochs: int) -> SimpleNamespace:
    """Data, forget set, training and attack of the evaluation, for idea() and for idea_method.py."""
    import torch_geometric.transforms as T
    from sklearn.model_selection import train_test_split

    data = public_graph("Planetoid", dataset, transform=T.NormalizeFeatures())[0]
    n, rng, x = data.num_nodes, np.random.default_rng([32, split]), features(data.x)
    train_nodes, test_nodes = (
        torch.from_numpy(np.sort(v)) for v in train_test_split(np.arange(n), test_size=0.1, random_state=100)
    )
    pairs = undirected_pairs(data.edge_index)
    forget = rng.choice(len(pairs), int(share * len(pairs)), replace=False)
    group, kept, lost = groups_of(len(forget), rng), np.delete(pairs, forget, 0), pairs[forget]
    never = random_pairs(n, len(kept) + len(lost), pairs, rng)
    known = rng.permutation(len(kept))[: len(kept) // 2]
    links, others, others_test = kept[known], never[: len(known)], never[len(kept) :]
    zoo, act = vendor("IDEA/gnn_zoo.py"), F.relu if model == "GCN" else (lambda h: h)

    def fit(graph: torch.Tensor, seed: int) -> list:
        torch.manual_seed(seed)
        net = {"SGC": zoo.SGCNet, "GCN": zoo.GCNNet}[model](data.num_features, int(data.y.max()) + 1)
        net.reset_parameters()
        w = [net.convs[0].lin.weight, None, net.convs[1].lin.weight, None]
        optimizer, p = (
            torch.optim.Adam([w[0], w[2]], lr=0.05, weight_decay=1e-4),
            propagation(graph, n, self_loops=False),
        )
        for _ in range(epochs):
            optimizer.zero_grad()
            F.cross_entropy(two_layers(w, x, p, act, 0.5)[train_nodes], data.y[train_nodes]).backward()
            optimizer.step()
        return [None if v is None else v.detach() for v in w]

    def steal(q: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """P(link) of the forgotten edges and of random pairs; trained on known kept edges against random pairs."""
        look = lambda e: similarities(q[e[:, 0]], q[e[:, 1]])
        known_x, test_x = look(np.r_[links, others]), look(np.r_[lost, others_test])
        scale = lambda v: torch.from_numpy(
            ((v - v.mean(0)) / np.where(v.std(0) == 0, 1, v.std(0))).astype(np.float32)
        )  # they fit a scaler on each set
        a, b, y = scale(known_x), scale(test_x), torch.cat([torch.ones(len(links)), torch.zeros(len(others))]).long()
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(a.shape[1], 32),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(32, 32),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(32, 2),
        )
        for layer in (net[0], net[3], net[6]):  # the initialization of Keras
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-7)
        for _ in range(50):
            for part in torch.randperm(len(y)).split(128):
                optimizer.zero_grad()
                F.cross_entropy(net(a[part]), y[part]).backward()
                optimizer.step()
        net.eval()
        with torch.no_grad():
            score = net(b).softmax(1)[:, 1].double().numpy()
        return score[: len(lost)], score[len(lost) :]

    public, whole = (propagation(both_ways(e), n, self_loops=False) for e in (kept, pairs))
    return SimpleNamespace(**locals())


def idea(
    dataset: str, split: int, model: str = "SGC", share: float = IDEA["share"], epochs: int = IDEA["epochs"]
) -> dict[str, np.ndarray]:
    """Node classification. Their score: a link-stealing network on posteriors that trains on half of the kept edges."""
    k = idea_parts(dataset, split, model, share, epochs)
    n, x, act, pairs, forget, group, lost, public, whole, fit, steal, data, test_nodes = (
        getattr(k, name)
        for name in (
            "n",
            "x",
            "act",
            "pairs",
            "forget",
            "group",
            "lost",
            "public",
            "whole",
            "fit",
            "steal",
            "data",
            "test_nodes",
        )
    )
    out = {
        "edge_attack": np.zeros((len(lost), GROUPS + 1)),
        "edge_cosine": np.zeros((len(lost), GROUPS + 1)),
        "stat_attack": np.zeros((GROUPS, GROUPS + 1)),
        "utility": np.zeros(GROUPS + 1),
    }
    for m in range(GROUPS + 1):
        w = fit(both_ways(np.delete(pairs, forget[group == m], 0)), 100_000 + 10 * split + m)
        q = two_layers(w, x, public, act).softmax(1).double().numpy()
        gone, random = steal(q, 200_000 + 10 * split + m)
        out["edge_attack"][:, m], out["edge_cosine"][:, m] = (
            gone,
            1 - similarities(q[lost[:, 0]], q[lost[:, 1]])[:, 4 * q.shape[1]],
        )
        out["stat_attack"][:, m] = [auc(gone[group == g], random) for g in range(GROUPS)]
        out["utility"][m] = float(
            (two_layers(w, x, public, act)[test_nodes].argmax(1) == data.y[test_nodes]).float().mean()
        )
        if m == GROUPS:  # the setting of their README: the original model on the original graph
            q = two_layers(w, x, whole, act).softmax(1).double().numpy()
            gone, random = steal(q, 300_000 + split)
            out["original_on_original_graph"] = np.array(auc(gone, random))
    return {**out, "group": group}


# -- Lethe (D'Angelo et al., NeurIPS 2026) ---------------------------------------------------------------
def walk_centrality(pairs: np.ndarray, n: int) -> np.ndarray:
    """Their difficulty of an edge: walks of two steps in the normalized adjacency with self-loops."""
    a = sp.csr_matrix(
        (np.ones(2 * len(pairs)), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])), shape=(n, n)
    ) + sp.eye(n)
    scale = sp.diags(1 / np.sqrt(np.asarray(a.sum(1)).ravel()))
    r = (scale @ a @ scale) @ np.ones(n)
    return r[pairs[:, 0]] + r[pairs[:, 1]]


def lethe(
    dataset: str,
    split: int,
    mode: str = "easy",
    share: float = LETHE["share"],
    epochs: int = LETHE["epochs"],
    probes: int = LETHE["probes"],
) -> dict[str, np.ndarray]:
    """Node classification with a GCN. Their two scores: similarity of posteriors, and an attack that toggles single edges."""

    data = public_graph("Amazon", dataset)[0]
    n, rng, x = data.num_nodes, np.random.default_rng([33, split]), features(data.x)
    order = rng.permutation(n)
    inner, test_nodes = order[: int(0.8 * n)], torch.from_numpy(order[int(0.8 * n) :])
    val_nodes, train_nodes = (
        torch.from_numpy(inner[: int(0.1 * len(inner))]),
        torch.from_numpy(inner[int(0.1 * len(inner)) :]),
    )
    pairs = undirected_pairs(data.edge_index)
    rank = np.argsort(walk_centrality(pairs, n), kind="stable")
    forget = (rank if mode == "easy" else rank[::-1])[: int(share * len(pairs))]
    group, kept, lost = groups_of(len(forget), rng), np.delete(pairs, forget, 0), pairs[forget]
    never = random_pairs(n, round(0.2 * len(pairs)), pairs, rng)
    GCN = vendor("Lethe/GCN.py").GCN

    def fit(graph: torch.Tensor, seed: int):
        """Their loop: linear decay of the step size to one half; stop after ten epochs without a gain of 0.01 in validation loss."""
        torch.manual_seed(seed)
        net = GCN(data.num_features, [64], int(data.y.max()) + 1)
        w = [net.convs[0].lin.weight, net.convs[0].bias, net.convs[1].lin.weight, net.convs[1].bias]
        optimizer, p = torch.optim.Adam(net.parameters(), lr=1e-3), propagation(graph, n)
        decay = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.5, epochs)
        best, state, idle = np.inf, None, 0
        for _ in range(epochs):
            optimizer.zero_grad()
            F.cross_entropy(two_layers(w, x, p, F.relu, 0.5)[train_nodes], data.y[train_nodes]).backward()
            optimizer.step()
            decay.step()
            with torch.no_grad():
                value = float(F.cross_entropy(two_layers(w, x, p)[val_nodes], data.y[val_nodes]))
            if value < best - 1e-2:
                best, state, idle = value, [v.detach().clone() for v in w], 0
            else:
                idle += 1
            if idle >= 10:
                with torch.no_grad():
                    for v, old in zip(w, state):
                        v.copy_(old)
                break
        return net.eval(), [v.detach() for v in w]

    public = propagation(both_ways(kept), n)
    out = {
        "edge_cosine": np.zeros((len(lost), GROUPS + 1)),
        "stat_steal": np.zeros((GROUPS, GROUPS + 1)),
        "stat_toggle": np.zeros((GROUPS, GROUPS + 1)),
        "utility": np.zeros(GROUPS + 1),
    }
    for m in range(GROUPS + 1):
        net, w = fit(both_ways(np.delete(pairs, forget[group == m], 0)), 100_000 + 10 * split + m)
        logits = two_layers(w, x, public)
        q = logits.softmax(1).double().numpy()
        distance = lambda e: 1 - (q[e[:, 0]] * q[e[:, 1]]).sum(1) / np.sqrt(
            (q[e[:, 0]] ** 2).sum(1) * (q[e[:, 1]] ** 2).sum(1)
        )
        gone, random = distance(lost), distance(never)
        out["edge_cosine"][:, m] = 1 - gone
        for g in range(GROUPS):
            value = auc(gone[group == g], random)
            out["stat_steal"][g, m] = max(value, 1 - value)  # they report the larger side
            out["stat_toggle"][g, m] = (
                toggle_attack(
                    quick(w, x),
                    data.x,
                    data.y,
                    both_ways(np.r_[kept, lost[group == g]]),
                    lost[group == g],
                    split,
                    probes,
                )
                if probes
                else np.nan
            )
        out["utility"][m] = float((logits[test_nodes].argmax(1) == data.y[test_nodes]).float().mean())
    return {**out, "group": group}


def quick(w: list[torch.Tensor], x: torch.Tensor):
    """The trained GCN as a function of (features, edges). The first product does not depend on the edges and is kept."""
    first = x @ w[0].t()

    def forward(_, edge_index: torch.Tensor) -> torch.Tensor:
        (row, col), weight = gcn_norm(edge_index, None, len(first))
        spread = lambda h: torch.zeros_like(h).index_add_(0, col, weight.unsqueeze(1) * h[row])
        return spread(F.relu(spread(first) + w[1]) @ w[2].t()) + w[3]

    return forward


def toggle_attack(
    net, x: torch.Tensor, y: torch.Tensor, graph: torch.Tensor, forgotten: np.ndarray, seed: int, probes: int
) -> float:
    """Their edge membership attack, run with their class; only the surrounding framework is replaced."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score

    attack = lethe_attack()
    attack.forget_part, attack.max_edges, attack.random_state = "forget", probes, seed
    attack.treat_as_undirected, attack.match_by_label, attack.loss_fn = (
        True,
        True,
        torch.nn.CrossEntropyLoss(reduction="none"),
    )
    everything = type("Graph", (), {"x": x, "edge_index": graph})
    dataset = type(
        "Data", (), {"partitions": {"all": [(everything, y)], "forget": [tuple(e) for e in forgotten.tolist()]}}
    )
    samples, labels = attack.get_attack_samples(
        type("Model", (), {"model": staticmethod(net), "dataset": dataset, "device": "cpu"})
    )
    folds = StratifiedShuffleSplit(n_splits=3, test_size=0.3, random_state=seed)
    order = np.random.default_rng(seed).permutation(len(labels))
    return float(
        cross_val_score(
            LogisticRegression(max_iter=1000, random_state=seed),
            torch.stack(samples).numpy()[order],
            np.array(labels)[order],
            cv=folds,
            scoring="accuracy",
        ).mean()
    )


def lethe_attack():
    """Their Attack class without its framework, which is only needed to read configuration files."""
    import types

    for name, attribute in (
        ("lethe", None),
        ("lethe.core", None),
        ("lethe.core.factory_base", "get_instance_config"),
        ("lethe.core.measure", "GraphMeasure"),
        ("lethe.evaluations", None),
        ("lethe.evaluations.evaluation", "Evaluation"),
        ("lethe.evaluations.utils", "compute_accuracy"),
        ("lethe.utils", None),
        ("lethe.utils.config", None),
        ("lethe.utils.config.local_ctx", "Local"),
    ):
        module = sys.modules.setdefault(name, types.ModuleType(name))
        if attribute:
            setattr(module, attribute, object)
    cls = vendor("Lethe/graph_edge_umia.py").Attack
    return cls.__new__(cls)


EVALUATIONS = {"gnndelete": gnndelete, "idea": idea, "lethe": lethe}


def main() -> None:
    torch.set_num_threads(1)
    name, dataset, split, *rest = sys.argv[1:]
    out = EVALUATIONS[name](dataset, int(split), *rest)
    path = run_folder() / "cases" / "_".join([name, dataset, *rest]) / f"s{int(split):03d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)


if __name__ == "__main__":
    main()
