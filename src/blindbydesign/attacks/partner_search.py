"""Adversaries who look for the deleted trust or distrust neighbors of one audited user (stranger and acquaintance; S6 and S7 in docs/PLAN.md)."""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import rankdata

from blindbydesign.core.world import DESIGN, World, feature_seed
from blindbydesign.models.fast_trainer import Backbone
from blindbydesign.models.readout import Planter

N_NEGATIVES, SITES = DESIGN["adversaries"]["candidates"], DESIGN["adversaries"]["snapshots_pooled"]


def auc_rows(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """AUC of every row of `scores` against binary `labels`; ties count one half."""
    ranks, pos = rankdata(scores, axis=1), int(labels.sum())
    return (ranks[:, labels == 1].sum(1) - pos * (pos + 1) / 2) / (pos * (len(labels) - pos))


def pair_auc(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Entry (a, b): AUC of the score difference between model a and reference model b."""
    n = len(scores)
    out = np.full((n, n), 0.5)
    for b in range(n - 1):
        out[b + 1 :, b] = auc_rows(scores[b + 1 :] - scores[b], labels)
        out[b, b + 1 :] = 1 - out[b + 1 :, b]
    return out


class Target:
    """One audited user as the adversary sees them, for one split. Partners who are audited too are left out."""

    def __init__(
        self, world: World, user: int, split: int, known: bool, gone: np.ndarray | None = None, wanted: int = 1
    ) -> None:
        """`gone`: users whose edges the graph lacks, by default the user alone. `wanted`: search for partners linked by trust (1) or distrust (0) only."""
        self.world, self.user, self.split, self.wanted = world, user, split, wanted
        mine = (world.src == user) | (world.dst == user)
        partner = np.where(world.src == user, world.dst, world.src)
        near = np.setdiff1d(np.unique(partner[mine]), world.users)
        other_kind = np.unique(partner[mine & (world.trust != wanted)])
        trained = np.unique(partner[mine & (world.trust == wanted) & world.trained])
        back = near[:0]
        if known:
            back = np.random.default_rng([5, user, split]).permutation(near)[: len(near) // 2]
        self.n_known = len(back)
        self.positives = np.setdiff1d(near, np.union1d(other_kind, back))
        self.given = np.isin(
            self.positives, world.dst[(world.src == user) & (world.trust == wanted)]
        )  # labelled by the user; the others only labelled the user
        self.usable = len(self.positives) > 0 and (not known or len(back) > 0)
        if not self.usable:
            return
        self.keep = (~mine if gone is None else world.without(gone)) | (mine & np.isin(partner, back))
        degree = np.bincount(np.r_[world.src[~mine], world.dst[~mine]], minlength=world.n)
        others = np.setdiff1d(np.arange(world.n), np.r_[world.users, np.unique(partner[mine]), user])
        strata = np.array_split(others[np.argsort(-degree[others], kind="stable")], 10)
        rng = np.random.RandomState(user)  # the same negatives in every split
        negatives = np.concatenate([rng.choice(s, N_NEGATIVES // 10, replace=False) for s in strata])
        self.candidates = np.r_[self.positives, negatives]
        self.labels = np.r_[np.ones(len(self.positives), int), np.zeros(len(negatives), int)]
        self.in_loss = np.r_[
            np.isin(self.positives, trained), np.ones(len(negatives), bool)
        ]  # drops never-trained positives
        self.sites = self._sites()

    def _sites(self) -> np.ndarray:
        """(SITES, candidates, 2): client and snapshot where a candidate is most active; repeats if it has fewer."""
        w = self.world
        width = max(w.n_shots.values())
        slot = w.client * width + w.snap
        size = (max(w.clients) + 1) * width
        count = np.zeros((w.n, size), dtype=np.int32)
        for end in (w.src, w.dst):
            np.add.at(count, (end[self.keep], slot[self.keep]), 1)
        mine = count[self.candidates]
        mine[mine.sum(1) == 0] = np.bincount(slot[self.keep], minlength=size)  # no public edge: the largest snapshots
        order = np.argsort(-mine, axis=1, kind="stable")[:, :SITES]
        value = np.take_along_axis(mine, order, 1)
        order = np.where(value > 0, order, order[:, :1])
        return np.stack([order.T // width, order.T % width], -1)

    def scores(self, b: Backbone, models: list[dict], placebo: bool, pooled: bool) -> dict[str, np.ndarray]:
        """Name -> (models, candidates) for models given by name. A higher score: more likely a former neighbor of the wanted kind.

        The planted edge has the wanted label. The score is its trust logit, for distrust neighbors with the opposite sign.
        """
        w, trust, sign = self.world, self.wanted == 1, 1 if self.wanted else -1
        features, draw, mu, sigma = w.feature_parts(self.keep, feature_seed(self.split))
        features = torch.from_numpy(features)
        inputs = {"": features}
        if placebo:  # a user who never existed: a fresh draw on the scale of the feature table
            fresh = np.random.default_rng([6, self.user, self.split]).normal(0, 1, w.width)
            other = features.clone()
            other[self.user] = torch.from_numpy(((fresh - mu) / sigma).astype(np.float32))
            inputs["placebo_"] = other
        planters = [
            Planter(w, self.keep, self.user, self.candidates, self.sites[k]) for k in range(SITES if pooled else 1)
        ]
        out = {
            f"{kind}{name}": np.zeros((len(models), len(self.candidates)))
            for kind in inputs
            for name in (("logit", "grad", "pool") if pooled else ("logit", "grad"))
        }
        states = []
        for i, p in enumerate(models):
            for kind, x in inputs.items():
                for k, planter in enumerate(planters):
                    if kind and not self.n_known:  # an isolated user: only the user's own row differs
                        logit, square, _ = planter.read(b, p, states[k], x[self.user], trust)
                    else:
                        fresh_states = planter.states(b, p, x)
                        if k == 0 and not kind:
                            states = []
                        if not kind:
                            states.append(fresh_states)
                        logit, square, _ = planter.read(b, p, fresh_states, trust=trust)
                    logit = sign * logit
                    if k == 0:
                        out[f"{kind}logit"][i] = logit
                        # log norm of the head's gradient for the planted label, negated: a memorized edge has a small one
                        out[f"{kind}grad"][i] = np.logaddexp(0, logit) - 0.5 * np.log(square)
                    if pooled:
                        out[f"{kind}pool"][i] += logit / SITES
        return out


def all_aucs(scores: np.ndarray, labels: np.ndarray, keep: np.ndarray | slice = slice(None)) -> np.ndarray:
    """(models + 1, models) = plain AUC in row 0, then AUC of every calibrated difference."""
    return np.vstack([auc_rows(scores[:, keep], labels[keep]), pair_auc(scores[:, keep], labels[keep])])


def reduce(target: Target, scores: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The AUCs of every score, and those of the logit without the partners that were never trained."""
    out = {name: all_aucs(s, target.labels) for name, s in scores.items()}
    if (target.in_loss & (target.labels == 1)).any():
        out["trained"] = all_aucs(scores["logit"], target.labels, target.in_loss)
    return out


def by_direction(target: Target, logit: np.ndarray) -> dict[str, np.ndarray]:
    """The AUCs for all partners, for those whom the user labelled ("given") and for those who only labelled the user ("received")."""
    negatives, out = np.ones(len(target.labels) - len(target.given), bool), {"all": all_aucs(logit, target.labels)}
    for name, chosen in (("given", target.given), ("received", ~target.given)):
        if chosen.any():
            out[name] = all_aucs(logit, target.labels, np.r_[chosen, negatives])
    return out
