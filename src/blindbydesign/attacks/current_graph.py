"""The four adversaries on the exact current graph, that is, after the request of the user's whole group.

The planned readings (partner_search.py, observer.py and the stored logits) take out the edges of one user at a time, so the input still
holds the edges of the other users of the group. An adversary does not have them. Here every user gets an input of its own:
the graph without any edge of the group, plus what the adversary adds (Table 1 of the paper).

On this input, the retrain without the group reads the graph that it was trained on, and the other four models do not. With `shift`
the user is read on the current graph of another group, whose retrain did train on the user. An effect that is as large there comes
from reading the own training graph and is no trace of the user.
"""

from __future__ import annotations

from copy import copy

import numpy as np

from blindbydesign.attacks.partner_search import Target
from blindbydesign.core.world import GROUPS, World, feature_seed
from blindbydesign.models.fast_trainer import Backbone
from blindbydesign.models.readout import EdgeReader


def audited_rows(world: World) -> np.ndarray:
    """The trained edges with exactly one audited endpoint."""
    return np.flatnonzero((world.owner >= 0) & world.trained)


def restored(
    world: World, b: Backbone, models: list[dict], user: int, gone: np.ndarray, split: int, hidden: bool
) -> np.ndarray:
    """(models, edges of the user): trust logits of the user's trained edges after all edges of the user were put back.

    `gone` are the users whose edges the current graph lacks. With `hidden`, the edges are put back as trust (observer),
    otherwise with their ratings (insider).
    """
    mine = (world.src == user) | (world.dst == user)
    keep, view = world.without(gone) | mine, copy(world)
    if hidden:
        view.trust = np.where(mine, 1, world.trust)
    features, reader = world.features(keep, feature_seed(split)), EdgeReader(view, keep)
    rows = np.flatnonzero((world.owner == user) & world.trained)
    return np.stack([reader(b, p, features)[0, rows] for p in models])


def audit(
    world: World,
    b: Backbone,
    split: int,
    models: list[dict],
    users: list[int],
    alone: bool = False,
    shift: int = 0,
    wanted: int = 1,
) -> dict[str, np.ndarray]:
    """Scores of the four adversaries for the users at the given positions, under all models.

    `observer`, `insider`: (models, edges), the edges in the order of `audited_rows`, NaN for other users. `stranger`,
    `acquaintance`: lists of (models, candidates) with their labels, one per user. With `alone`, only the user's own edges
    are missing, which is the planned reading. With `shift`, the edges of the group `shift` places further are missing, and the user's own.
    With `wanted` = 0, the stranger and the acquaintance search for distrust partners, and the other two adversaries are not read again.
    """
    w, rows, groups = world, audited_rows(world), world.groups(split)
    out = {k: np.full((len(models), len(rows)), np.nan) for k in ("observer", "insider")}
    planted: dict[str, dict[int, tuple]] = {"stranger": {}, "acquaintance": {}}
    for i in users:
        user = int(w.users[i])
        gone = w.users[i : i + 1] if alone else w.users[(groups == (groups[i] + shift) % GROUPS) | (w.users == user)]
        at = np.flatnonzero(w.owner[rows] == user) if wanted else rows[:0]
        if len(at):
            out["insider"][:, at] = restored(w, b, models, user, gone, split, False)
        if len(set(w.trust[rows[at]])) == 2:  # the observer needs trust and distrust ratings
            out["observer"][:, at] = restored(w, b, models, user, gone, split, True)
        for name, known in (("stranger", False), ("acquaintance", True)):
            target = Target(w, user, split, known, gone, wanted)
            if target.usable:
                planted[name][i] = (target.scores(b, models, placebo=False, pooled=False)["logit"], target.labels)
    return {**out, **planted}
