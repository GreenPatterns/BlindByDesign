"""Data, audited users, random splits, seeds and arms of the panel experiments (see PLAN.md).

One row per edge of a graph; every other module addresses edges by row number.
"""
from __future__ import annotations

import json
import os
import sys
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("PROJECT", HERE.parent / "base"))
OUT = Path(os.environ.get("PANEL_OUT") or HERE.parent / "out")
sys.path[:0] = [str(PROJECT), str(PROJECT / "experiments")]
sys.path.append(str(PROJECT / "analysis/shim"))  # used only if torch-scatter is not installed

import trustmodel.local_model as local_model  # noqa: E402
from fedlab.partitioned_edges import PartitionedTrustGraph  # noqa: E402
from run_corrected import client_snapshots_of, setup_args  # noqa: E402

DATASETS = ("bitcoinotc", "bitcoinalpha")
NEW = "-new"  # the same graph with audited users that no earlier run has read; their runs are splits 96 to 119
GROUPS, BASE = 5, 9  # models per split; last digit of the seed of the model trained on everybody
_original_features = local_model.setup_features2


@dataclass(frozen=True)
class Arm:
    """How a model is trained. `weight` and `withhold` act on the edges of audited users."""

    rounds: int = 50
    class_weights: bool = True
    weight: int = 1          # how often such an edge counts in the loss
    withhold: float = 0.0    # share of each user's trained edges that stays in the graph and leaves the loss


ARMS = {"N": Arm(), "H": Arm(withhold=0.25), "U": Arm(class_weights=False), "L": Arm(rounds=150),
        "D3": Arm(weight=3), "D10": Arm(weight=10), "D30": Arm(weight=30)}


def feature_seed(split: int) -> int:
    return 1000 + split


def init_seed(split: int, group: int) -> int:
    return 100_000 + 10 * split + group


class World:
    def __init__(self, dataset: str, clients: int | None = None) -> None:
        name = dataset.removesuffix(NEW)
        self.dataset, self.args, self.number = dataset, setup_args(name, 0), DATASETS.index(name) + 10 * dataset.endswith(NEW)
        if clients:
            self.args.total_client = clients
        graph = PartitionedTrustGraph(args=self.args, wrkr=self.args.total_client)
        self.args.max_snapshots_inaClient, self.args.num_nodes = graph.maax, graph.graph["ncount"]
        self.n, self.width = self.args.num_nodes, int(self.args.layers[-1])
        self.clients = sorted(c for c, (e, _) in client_snapshots_of(graph).items() if len(e))
        self.n_shots, rows = {}, []
        for client in self.clients:
            edges, labels = client_snapshots_of(graph)[client]
            self.n_shots[client] = len(edges)
            for t, (e, y) in enumerate(zip(edges, labels)):
                e, y = np.asarray(e, dtype=np.int64).reshape(-1, 2), np.asarray(y).reshape(-1, 2)[:, 0].astype(np.int64)
                rows.append(np.column_stack([np.full(len(e), client), np.full(len(e), t), e, y]))
        self.client, self.snap, self.src, self.dst, self.trust = np.concatenate(rows).T
        self.trained = self.snap < np.array([self.n_shots.get(c, 0) for c in range(max(self.clients) + 1)])[self.client] - 1
        design = json.loads((PROJECT / "audited_nodes" / f"design_{name}.json").read_text())["batches"]
        self.users = np.array(sorted(u for b in design for u in b["users"]))
        if dataset.endswith(NEW):
            self.users = self.other_users(self.users)
        a, b = np.isin(self.src, self.users), np.isin(self.dst, self.users)
        self.touches = a | b
        self.owner = np.where(a & ~b, self.src, np.where(b & ~a, self.dst, -1))  # -1: no audited endpoint, or two
        self._draws: dict[int, np.ndarray] = {}

    def other_users(self, old: np.ndarray) -> np.ndarray:
        """As many users as in `old`, drawn from the others by the rule of the earlier runs: users with a trust rating, half of them
        with more than 20 edges and half with 4 to 20."""
        degree, free = np.bincount(np.r_[self.src, self.dst], minlength=self.n), np.zeros(self.n, bool)
        free[np.r_[self.src[self.trust == 1], self.dst[self.trust == 1]]] = True
        free[old] = False
        rng, half = np.random.default_rng([2027, 12, 23, self.number]), len(old) // 2
        high = rng.choice(np.flatnonzero(free & (degree > 20)), half, replace=False)
        return np.sort(np.r_[high, rng.choice(np.flatnonzero(free & (degree >= 4) & (degree <= 20)), len(old) - half, replace=False)])

    # -- splits ------------------------------------------------------------------------------
    def groups(self, split: int) -> np.ndarray:
        """Group of every audited user, aligned with self.users."""
        order = np.random.default_rng([2027, 12, 23, self.number, split]).permutation(len(self.users))
        out = np.empty(len(self.users), dtype=np.int64)
        out[order] = np.arange(len(self.users)) % GROUPS
        return out

    def members(self, split: int, group: int) -> np.ndarray:
        return self.users[self.groups(split) == group] if group < GROUPS else self.users[:0]

    def withheld(self, split: int, share: float) -> np.ndarray:
        rng, out = np.random.default_rng([77, self.number, split]), np.zeros(len(self.src), dtype=bool)
        for u in self.users:
            mine = np.flatnonzero((self.owner == u) & self.trained)
            out[rng.permutation(mine)[:int(round(share * len(mine)))]] = True
        return out

    def without(self, users: np.ndarray) -> np.ndarray:
        """Mask of the edges that touch none of `users`."""
        return ~(np.isin(self.src, users) | np.isin(self.dst, users))

    def loss_count(self, arm: Arm, split: int) -> np.ndarray:
        """How often every edge counts in the training loss."""
        count = np.where(self.touches, float(arm.weight), 1.0)
        if arm.withhold:
            count[self.withheld(split, arm.withhold)] = 0.0
        return count

    # -- inputs ------------------------------------------------------------------------------
    def feature_parts(self, keep: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """trustmodel.utils.setup_features2 without networkx: features, raw draw, column means, column scales."""
        s, d = self.src[keep], self.dst[keep]
        a = sp.csr_matrix((np.ones(2 * len(s)), (np.r_[s, d], np.r_[d, s])), shape=(self.n, self.n))
        a = ((a > 0).astype(np.float64) + sp.eye(self.n, format="csr")).tocsr()
        degree = np.asarray(a.sum(1)).ravel()
        scale = sp.diags(1 / np.sqrt(degree))
        step = (scale @ a @ scale).tocsr()
        if seed not in self._draws:
            self._draws = {seed: np.random.default_rng(seed).normal(0, 1, (self.n, self.width))}
        x = self._draws[seed]
        left = np.maximum(1, np.floor(float(getattr(self.args, "feature_alpha", 5.0)) / (degree + 1)).astype(int))
        active, total, current, terms = np.ones(self.n, bool), x.copy(), x, 1
        for _ in range(int(left.max())):
            new = current.copy()
            new[active] = step[active] @ current
            total, terms = total + new, terms + 1
            left[active] -= 1
            active &= left > 0
            if not active.any():
                break
            current = new
        m = total / terms
        mu, sigma = m.mean(0), m.std(0)
        sigma[sigma == 0] = 1.0
        return ((m - mu) / sigma).astype(np.float32), x, mu, sigma

    def features(self, keep: np.ndarray, seed: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.from_numpy(self.feature_parts(keep, seed)[0]).to(dtype)

    def graph(self, keep: np.ndarray) -> dict[int, list[np.ndarray]]:
        """client -> row numbers of the kept edges, one array per snapshot."""
        return {c: [np.flatnonzero((self.client == c) & (self.snap == t) & keep) for t in range(self.n_shots[c])] for c in self.clients}

    # -- models ------------------------------------------------------------------------------
    def initial_model(self, seed: int) -> torch.nn.Module:
        """The project's model with the weights it starts from; the input features are set elsewhere."""
        args = copy(self.args)
        args.seed = seed
        local_model.setup_features2 = lambda graph, seed, dim=16, alpha=5.0: np.zeros((graph["ncount"], dim), dtype=np.float32)
        try:
            return local_model.LocalTrustModel(torch.device("cpu"), args)
        finally:
            local_model.setup_features2 = _original_features
