"""Published trust models whose head is linear on the concatenated embeddings of a pair.

    python scripts/run_published.py trust_models trustguard <dataset> <split>
    python scripts/run_published.py trust_models blindness <trustguard|guardian|signedgcn> <dataset>

`trustguard` trains the authors' class with the authors' settings (nine of ten time slots, 50 epochs) on the audited users
and groups of the main design: five models without one group each and one on all edges. `blindness` trains one model per
network and compares, for different query users, the order in which the network ranks all other nodes.
"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import rankdata

from blindbydesign.attacks.partner_search import Target, auc_rows
from blindbydesign.core.world import GROUPS, World, feature_seed, init_seed
from blindbydesign.models.trustmodel import scatter
from blindbydesign.paths import THIRD_PARTY as VENDOR
from blindbydesign.paths import run_folder

CPU = torch.device("cpu")


def authors(folder: str, name: str):
    """A module of the authors' code; its imports by bare name must not meet those of another author.

    TrustGuard imports torch-scatter, a compiled package. Our replacement in plain PyTorch takes its place.
    """
    if not (VENDOR / folder).exists():
        raise SystemExit(
            f"third_party/{folder} is missing. Download the code of the other authors with: python scripts/fetch_third_party.py"
        )
    for other in ("utils", "convolution", "dataset", "gcn", "mean", "loop", "robust_aggregation", "arg_parser"):
        sys.modules.pop(other, None)
    sys.modules["torch_scatter"] = scatter
    sys.path.insert(0, str(VENDOR / folder))
    return __import__(name)


# -- TrustGuard (Wang et al., IEEE TDSC 2024) ----------------------------------------------------------
class TrustGuard:
    def __init__(self, dataset: str) -> None:
        self.w = World(dataset)
        self.code = authors("TrustGuard/code", "gcn")
        data = VENDOR / "TrustGuard/data"
        rows = np.loadtxt(data / f"{dataset}-rating.txt", dtype=np.int64)
        if not (
            np.array_equal(rows[:, 0], self.w.src)
            and np.array_equal(rows[:, 1], self.w.dst)
            and np.array_equal(rows[:, 2], self.w.trust)
        ):
            raise ValueError("TrustGuard's edge list differs from ours")
        with redirect_stdout(io.StringIO()):
            self.ends = np.array(self.code.get_snapshot_index(10, str(data / f"{dataset}.csv")))[:9]
        self.edges, self.labels = rows[:, :2], rows[:, 2:4]
        self.n = {"bitcoinotc": 5881, "bitcoinalpha": 3783}[dataset]
        self.trained = np.arange(len(rows)) < self.ends[-1]
        self.heads = {"bitcoinotc": 8, "bitcoinalpha": 16}[dataset]  # their comment in arg_parser.py

    def features(self, seed: int) -> torch.Tensor:
        np.random.seed(seed)
        return torch.from_numpy(np.random.normal(0, 1, (self.n, 64)).astype(np.float32))

    def input(self, keep: np.ndarray) -> tuple:
        """Edges, class numbers, labels and slot ends of the kept training edges, in the form of their forward()."""
        rows = np.flatnonzero(keep & self.trained)
        return (
            torch.from_numpy(self.edges[rows].T.copy()),
            torch.from_numpy(self.labels[rows, 1].copy()),
            torch.from_numpy(self.labels[rows].astype(np.float32)),
            [int(v) for v in np.searchsorted(rows, self.ends)],
        )

    def fit(self, keep: np.ndarray, x: torch.Tensor, seed: int, epochs: int = 50):
        args = SimpleNamespace(seed=seed, layers=[32, 64, 32], dropout=0, attention_head=self.heads, train_time_slots=9)
        net, data = self.code.TrustGuard(CPU, args, x, 2), self.input(keep)
        optimizer = torch.optim.Adam(net.parameters(), lr=0.005, weight_decay=1e-5)
        net.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            net(*data)[0].backward()
            optimizer.step()
            net.eval()  # their scoring after every epoch does this and never switches back
        return net

    @torch.no_grad()
    def embed(self, net, keep: np.ndarray) -> torch.Tensor:
        return net(*self.input(keep))[1]


def trustguard(dataset: str, split: int, epochs: int = 50) -> None:
    t = TrustGuard(dataset)
    w, x, every, own = t.w, t.features(feature_seed(split)), np.ones(len(t.edges), bool), t.w.groups(split)
    out = {
        "logits": np.zeros((GROUPS + 1, len(t.edges)), np.float32),
        "auc": np.full((len(w.users), GROUPS + 1), np.nan, np.float32),
        "isolated": np.zeros((GROUPS, GROUPS + 1)),
        "users": w.users,
        "groups": own,
        "trained": t.trained,
    }
    targets = {int(u): Target(w, int(u), split, False) for u in w.users}
    for m in range(GROUPS + 1):
        net = t.fit(w.without(w.members(split, m)), x, init_seed(split, m if m < GROUPS else 9), epochs)
        head = (net.regression_weights[:, 0] - net.regression_weights[:, 1]).detach()  # column 0 is trust
        source, target = head[:32], head[32:]
        z = t.embed(net, every)
        out["logits"][m] = ((z @ source)[t.edges[:, 0]] + (z @ target)[t.edges[:, 1]]).numpy()
        for g in range(GROUPS):  # the graph after the request of group g
            z = t.embed(net, w.without(w.members(split, g)))
            mine = np.flatnonzero(own == g)
            deleted = z[torch.from_numpy(w.users[mine])]
            out["isolated"][g, m] = float((deleted - deleted[0]).abs().max())
            score = (z @ target).double().numpy()  # the user's own part is one constant for all candidates
            for i in mine:
                if (a := targets[int(w.users[i])]).usable:
                    out["auc"][i, m] = auc_rows(score[a.candidates][None], a.labels)[0]
    path = run_folder() / "cases" / f"trustguard_{dataset}" / f"s{split:03d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)


# -- the order of the candidates for different query users ---------------------------------------------
def compare(score, users: np.ndarray, n: int) -> dict[str, float]:
    """`score(u)` is the network's trust logit for u -> v and every v. Definition 3.1: the order of v is the same for all u."""
    table = np.stack([score(int(u)) for u in users])
    ranks = rankdata(np.round(table - table[:, :1], 9), axis=1)
    correlation = np.corrcoef(ranks)
    return {
        "queries": len(users),
        "candidates": n,
        "lowest_rank_correlation": float(correlation.min()),
        "largest_difference_of_centred_scores": float(np.ptp(table - table.mean(1, keepdims=True), axis=0).max()),
        "spread_of_scores": float(np.ptp(table, axis=1).mean()),
    }


def blindness(network: str, dataset: str) -> None:
    import json

    rng = np.random.default_rng(0)
    if network == "trustguard":
        t = TrustGuard(dataset)
        gone, keep = t.w.members(0, 0), t.w.without(t.w.members(0, 0))
        net = t.fit(np.ones(len(t.edges), bool), t.features(1000), 100009)
        z, weights, n, column = t.embed(net, keep).double(), net.regression_weights.detach().double(), t.n, 0
        active = np.unique(t.edges[keep & t.trained])
    elif network == "guardian":
        code = authors("Guardian/guardian_code", "gcn")
        root = VENDOR / "Guardian/data"
        args = SimpleNamespace(
            edge_path=str(root / "advogato-rating_4_label.txt"),
            features_path=str(root / "advogato_node_vec.txt"),
            test_size=0.2,
            seed=42,
            layers=[64],
            learning_rate=0.01,
            weight_decay=1e-5,
            epochs=200,
            normalize_embedding=False,
            both_degree=True,
            stratified_split=True,
            dropout=0,
            nolink_size=0,
            class_imbalance=False,
        )
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            trainer = code.GCNTrainer(args, sys.modules["utils"].read_graph(args))
            trainer.score_model = lambda epoch: None
            trainer.setup_dataset()
            trainer.create_and_train_model()
        n, column = trainer.X.shape[0], 0
        gone = rng.choice(np.unique(trainer.train_edges.numpy()), 50, replace=False)
        stay = ~np.isin(trainer.train_edges.numpy(), gone).any(0)
        with torch.no_grad():
            z = torch.tanh(
                trainer.model.base_aggregator(trainer.model.X, trainer.train_edges[:, stay], trainer.y_train[stay])
            ).double()
        weights, active = (
            trainer.model.regression_weights.detach().double(),
            np.unique(trainer.train_edges[:, stay].numpy()),
        )
    else:
        from torch_geometric.nn import SignedGCN

        w = World(dataset)
        gone, n, column = w.members(0, 0), w.n, 0
        edges = lambda rows: torch.from_numpy(np.stack([w.src[rows], w.dst[rows]]))
        parts = lambda keep: (
            edges(np.flatnonzero(keep & w.trained & (w.trust == 1))),
            edges(np.flatnonzero(keep & w.trained & (w.trust == 0))),
        )
        torch.manual_seed(12345)
        net = SignedGCN(64, 64, num_layers=2, lamb=5)
        x = net.create_spectral_features(*parts(np.ones(len(w.src), bool)), n)
        optimizer = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=5e-4)
        for _ in range(100):
            optimizer.zero_grad()
            net.loss(net(x, *parts(np.ones(len(w.src), bool))), *parts(np.ones(len(w.src), bool))).backward()
            optimizer.step()
        after = parts(w.without(gone))
        with torch.no_grad():
            z = net(net.create_spectral_features(*after, n), *after).double()
        weights, active = net.lin.weight.detach().double().t(), np.unique(torch.cat(after, 1).numpy())
    half = z.shape[1]
    logit = lambda u: (
        (z[u] @ weights[:half, column] + z @ weights[half:, column])
        - (z[u] @ weights[:half, 1] + z @ weights[half:, 1])
    ).numpy()
    others = rng.choice(np.setdiff1d(active, gone), 50, replace=False)
    out = {
        "network": network,
        "dataset": dataset,
        "deleted_users": compare(logit, gone, n),
        "users_with_edges": compare(logit, others, n),
        "largest_difference_of_deleted_embeddings": float((z[torch.from_numpy(gone)] - z[int(gone[0])]).abs().max()),
        "largest_difference_of_other_embeddings": float((z[torch.from_numpy(others)] - z[int(others[0])]).abs().max()),
    }
    path = run_folder() / "cases" / f"blindness_{network}_{dataset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    torch.set_num_threads(1)
    {"trustguard": lambda d, s, *e: trustguard(d, int(s), *map(int, e)), "blindness": blindness}[sys.argv[1]](
        *sys.argv[2:]
    )
