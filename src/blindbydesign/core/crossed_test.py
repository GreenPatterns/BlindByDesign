"""The crossed permutation test for random splits: every user is absent from one of the models of a split.

A table has the axes splits x users x models and may hold NaN for users that a split cannot use. `own[s, u]` is the
model of split s that was trained without user u. All models of a split are exchangeable when no user-specific trace
exists, so the statistic is compared with its values under random reassignments of the models within each split.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from blindbydesign import config

DESIGN = config.load("design")
DRAWS = DESIGN["permutations"]
POWER = DESIGN["power_factor"]  # z(0.975) + z(0.80)


def others_minus_own(table: np.ndarray) -> np.ndarray:
    """Along the last axis: mean of the other models minus model m."""
    m = table.shape[-1]
    return (table.sum(-1, keepdims=True) - table) / (m - 1) - table


def two_group_traces(one: np.ndarray, two: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """T1, T2 and what exact retraining leaves, (splits, users).

    Tables (splits, users, models): model m of `one` lacks group m, model j of `two` lacks the groups j and j + 1. T1 and T2 are the trace of a
    user when one and when two groups are missing. Exact retraining leaves (M - 2) / (M - 1) (T2 - T1) in the sense of `left` in planned.unlearn.
    """
    m, at = one.shape[-1], np.arange(one.shape[-1])
    lacks_one, lacks_two = own[..., None] == at, (own[..., None] == at) | (own[..., None] == (at + 1) % m)
    trace = lambda table, lacks: np.where(lacks, 0, table).sum(-1) / (~lacks).sum(-1) - np.where(lacks, table, 0).sum(
        -1
    ) / lacks.sum(-1)
    t1, t2 = trace(one, lacks_one), trace(two, lacks_two)
    return t1, t2, (m - 2) / (m - 1) * (t2 - t1)


def class_centred(means: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Subtract, per model and class, the mean over the users that have edges of the class.

    `means` has the axes splits x users x classes x models, `present` splits x users x classes.
    """
    weight = present[..., None].astype(float)
    average = np.where(present[..., None], means, 0).sum(1, keepdims=True) / np.maximum(weight.sum(1, keepdims=True), 1)
    return np.where(present[..., None], means - average, np.nan)


def combine(means: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Mean over a user's edges from the user's class means; NaN for a user without edges."""
    total = count.sum(-1, keepdims=True)
    share = np.divide(count, total, out=np.zeros(count.shape), where=total > 0)
    out = (np.where(count[..., None] > 0, means, 0) * share[..., None]).sum(2)
    return np.where(total > 0, out, np.nan)


def block_sums(table: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, int]:
    """Per split, entry (g, m): sum over the users of group g of their value in column m; and the number of terms."""
    n_models = table.shape[2]
    usable = ~np.isnan(table).any(2)
    out = np.zeros((len(table), n_models, n_models))
    for s in range(len(table)):
        np.add.at(out[s], own[s][usable[s]], table[s][usable[s]])
    return out, int(usable.sum())


def crossed(table: np.ndarray, own: np.ndarray, centre: float = 0.0, draws: int = DRAWS, seed: int = 1) -> dict:
    """Estimate, interval, two-sided permutation p-value and minimum detectable effect of mean(table[s, u, own])."""
    blocks, terms = block_sums(table, own)
    m = table.shape[2]
    every = np.array(list(permutations(range(m))))
    reach = np.stack([b[np.arange(m), every].sum(1) for b in blocks])  # splits x all reassignments
    pick = np.random.default_rng(seed).integers(len(every), size=(draws, len(blocks)))
    null = reach[np.arange(len(blocks)), pick].sum(1) / terms
    estimate = float(blocks[:, np.arange(m), np.arange(m)].sum() / terms)
    sd = float(np.sqrt((reach.var(1)).sum()) / terms)  # exact standard deviation of the null
    per_split = blocks[:, np.arange(m), np.arange(m)].sum(1) / np.maximum((~np.isnan(table).any(2)).sum(1), 1)
    extreme = np.abs(null - centre) >= abs(estimate - centre) - 1e-12
    usable = (~np.isnan(table).any(2)).any(0)
    return {
        "estimate": estimate,
        "ci": [estimate - 1.96 * sd, estimate + 1.96 * sd],
        "p": float((1 + extreme.sum()) / (draws + 1)),
        "centre": centre,
        "sd": sd,
        "mde": POWER * sd,
        "users": int(usable.sum()),
        "splits": len(table),
        "per_split": per_split.tolist(),
    }


def user_bootstrap(table: np.ndarray, own: np.ndarray, draws: int = DRAWS) -> list[float]:
    """95% interval over users: each user's value is the mean over the splits that can use the user."""
    value = np.take_along_axis(table, own[..., None], 2)[..., 0]
    keep = (~np.isnan(value)).any(0)
    x = np.nanmean(value[:, keep], 0)
    pick = np.random.default_rng(2).integers(len(x), size=(draws, len(x)))
    return np.percentile(x[pick].mean(1), [2.5, 97.5]).tolist()


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values."""
    out, running = {}, 0.0
    for i, (name, value) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(p) - i) * value))
        out[name] = running
    return out
