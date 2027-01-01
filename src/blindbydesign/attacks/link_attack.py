"""The usual link attack on a pair scorer: rank all candidates by the released model's own trust score for (user, candidate).

It reads the graph after the deletion, in which the user has no edge. The score of a candidate is the mean over the clients
of the trust logit; the project's earlier attack averaged the probabilities instead, so that version is kept next to it.
"""

from __future__ import annotations

import numpy as np
import torch

from blindbydesign.attacks.partner_search import Target, auc_rows
from blindbydesign.core.world import GROUPS, World, feature_seed
from blindbydesign.models.fast_trainer import Backbone, make_shot


class DeletedGraph:
    """The graph and the features after the request of one group, or after that of the users in `gone`."""

    def __init__(self, world: World, split: int, group: int | None = None, gone: np.ndarray | None = None) -> None:
        w, keep = world, world.without(world.members(split, group) if gone is None else gone)
        pairs = np.column_stack([w.src, w.dst])
        self.n, self.features = w.n, torch.from_numpy(w.feature_parts(keep, feature_seed(split))[0])
        self.degree = np.bincount(np.r_[w.src[keep], w.dst[keep]], minlength=w.n)
        neighbors = np.unique(np.concatenate([pairs[keep], pairs[keep][:, ::-1]]), axis=0)
        self.distinct = np.bincount(neighbors[:, 0], minlength=w.n)
        self.parts = []
        for rows in w.graph(keep).values():
            shots = [make_shot(pairs[r], w.trust[r]) for r in rows]
            nodes = np.unique(pairs[np.concatenate(rows)])
            self.parts.append(
                (
                    torch.from_numpy(nodes),
                    [torch.from_numpy(np.searchsorted(nodes, s.nodes.numpy())) for s in shots],
                    shots,
                )
            )

    @torch.no_grad()
    def scores(self, b: Backbone, p: dict, user: int) -> tuple[np.ndarray, np.ndarray]:
        """(clients, nodes): trust logit of (user, v) for every node v; and the user's own part of it per client."""
        head = p["regression_weights"][:, 1] - p["regression_weights"][:, 0]
        half, out, own = len(head) // 2, [], []
        everyone = torch.arange(self.n)
        for nodes, place, shots in self.parts:
            z = (
                b.final(p, b.isolated(p, everyone)[:, None].expand(-1, len(shots), -1))
                if "operators" in p
                else b.final(p, b.isolated(p, everyone[:1])[:, None].expand(-1, len(shots), -1))
                .expand(self.n, -1)
                .clone()
            )
            z[nodes] = b.embed(p, self.features, nodes, place, shots)
            u = z[user] @ head[:half]
            out.append((z @ head[half:] + u).double().numpy())
            own.append(float(u))
        return np.stack(out), np.array(own)


def audit_shifted(world: World, b: Backbone, split: int, models: list[dict], shift: int = 1) -> np.ndarray:
    """The attack with a reference on the current graph of group own + `shift`, which also lacks the user's own edges.

    Entry (user, a, b) is the AUC of the difference of mean logits for model a minus reference b, as `pairs` in `audit`. With
    `shift` 1, the retrain that fits this graph was trained on the user, so its advantage cannot come from the user's edges.
    """
    groups, out = world.groups(split), np.full((len(world.users), len(models), len(models)), np.nan, np.float32)
    for i, u in enumerate(world.users):
        t = Target(world, int(u), split, False)
        if not t.usable:
            continue
        graph = DeletedGraph(
            world, split, gone=world.users[(groups == (groups[i] + shift) % GROUPS) | (world.users == u)]
        )
        s = np.stack([graph.scores(b, p, int(u))[0].mean(0) for p in models])[:, t.candidates]
        for ref in range(len(models)):
            out[i, :, ref] = auc_rows(s - s[ref], t.labels)
    return out


def audit(world: World, b: Backbone, split: int, group: int, models: list[dict]) -> dict[str, np.ndarray]:
    """For every user of the group: scores of the user's candidates under all models, reduced to AUCs.

    `logit` and `probability`: AUC of the mean over clients; `pairs`: AUC of the calibrated difference of mean logits,
    entry (a, b) for model a minus reference b; `degree`: AUC of the number of distinct neighbors; `spread`: largest
    difference between the users' rankings, as the largest change of a centred mean logit.
    """
    graph, users = DeletedGraph(world, split, group), world.members(split, group)
    tables = [graph.scores(b, p, int(users[0]))[0] for p in models]
    logit = np.stack([t.mean(0) for t in tables])
    probability = np.stack([(1 / (1 + np.exp(-t))).mean(0) for t in tables])
    out = {k: np.full((len(users), len(models)), np.nan, np.float32) for k in ("logit", "probability")}
    out["pairs"], out["degree"] = (
        np.full((len(users), len(models), len(models)), np.nan, np.float32),
        np.full(len(users), np.nan, np.float32),
    )
    for i, u in enumerate(users):
        t = Target(world, int(u), split, False)
        if not t.usable:
            continue
        s = logit[:, t.candidates]
        out["logit"][i], out["probability"][i] = auc_rows(s, t.labels), auc_rows(probability[:, t.candidates], t.labels)
        out["degree"][i] = auc_rows(graph.distinct[t.candidates][None].astype(float), t.labels)[0]
        for ref in range(len(models)):
            out["pairs"][i, :, ref] = auc_rows(s - s[ref], t.labels)
    other = graph.scores(b, models[0], int(users[-1]))[0].mean(
        0
    )  # Definition 3.1 on our own model: a second deleted user
    out["query_change"] = np.array([np.ptp(other - logit[0]), np.ptp(logit[0])])
    out["users"] = users
    return out
