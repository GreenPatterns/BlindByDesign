"""Numerical check of the theorem and of the proposition in the paper (exactness, row means, estimand, centring) on small designs.

Everything is made up; the only data used are the real splits, for the shrinkage by centring. python tests/known_answers/check_theorem.py
"""

import sys
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.attacks.partner_search import auc_rows  # noqa: E402
from blindbydesign.core.crossed_test import (  # noqa: E402
    class_centred,
    combine,
    crossed,
    others_minus_own,
    two_group_traces,
)

rng = np.random.default_rng(0)
M, USERS, S, RUNS = 5, 20, 2, 4000
bad = 0


def fits(kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One data set under the hypothesis: f = a + e with e exchangeable over models and a chosen by an adversary."""
    own = np.stack([rng.permutation(USERS) % M for _ in range(S)])
    count = np.broadcast_to(np.stack([1 + np.arange(USERS) % 4, 3 + np.arange(USERS) % 6], 1), (S, USERS, 2)).copy()
    count[:, ::3, 0] = 0  # some users without edges of class 0
    e = (
        rng.standard_t(2, (S, USERS, 2, 1))
        + rng.standard_t(3, (S, 1, 2, M)) * rng.normal(size=(S, USERS, 2, 1))
        + rng.exponential(1, (S, USERS, 2, M))
    )
    if kind == "none":
        return e, count, own
    # the shift of a model depends on the users that it left out and on the noise itself
    left_out = np.stack(
        [[[(count[s, own[s] == m, y] > 0).sum() for m in range(M)] for y in (0, 1)] for s in range(S)]
    ).astype(float)
    return e + 5 * left_out[:, None] + 3 * e.max(1, keepdims=True), count, own


for kind in ("none", "adversarial"):
    for centred in (True, False):
        reject = {0.05: 0, 0.2: 0}
        for _ in range(RUNS):
            f, count, own = fits(kind)
            x = np.nan_to_num(class_centred(f, count > 0)) if centred else f
            table = others_minus_own(combine(x, count))
            assert abs(table.sum(-1)).max() < 1e-9 * max(1, abs(table).max())  # (i): every row sums to zero
            p = crossed(table, own, draws=99, seed=int(rng.integers(1 << 30)))["p"]
            for a in reject:
                reject[a] += p <= a
        print(
            f"shift {kind:12s} centred {centred!s:5s} rejections at 5%: {reject[0.05] / RUNS:.4f}  at 20%: {reject[0.2] / RUNS:.4f}  (simulation error {np.sqrt(.05 * .95 / RUNS):.4f})"
        )
        bad += (centred or kind == "none") and any(
            k / RUNS > a + 4 * np.sqrt(a * (1 - a) / RUNS) for a, k in reject.items()
        )

# complete enumeration: over all M! relabelings of fixed noise, the exact permutation p-value is at most alpha that often
f, count, own = fits("none")
base = others_minus_own(combine(np.nan_to_num(class_centred(f, count > 0)), count))[:1]
every = [np.array(q) for q in permutations(range(M))]
stat = np.array([base[0][np.arange(USERS), q[own[0]]].mean() for q in every])
p = np.array([(abs(stat) >= abs(t) - 1e-12).mean() for t in stat])
excess = max((p <= a).mean() - a for a in np.linspace(0.01, 0.99, 99))
bad += excess > 1e-9
print("enumeration: largest Pr[p <= a] - a over a grid:", excess)

# the observer: complete enumeration over all M! relabelings of fixed noise, from the edges' logits, which are not centred. One shift per model, the same for both
# labels, may depend on the group that is left out, on the noise and on the relabeling. A shift that differs between the labels can break the test.
draw = np.random.default_rng(1)


def observer_table(logits: np.ndarray, trust: np.ndarray) -> np.ndarray:
    """The table D of the observer for logits (users, edges, M), as in analyze.ratings: a lower difference marks a distrust edge."""
    pairs = np.stack(
        [
            auc_rows(-(x[:, :, None] - x[:, None]).reshape(x.shape[0], -1).T, 1 - y).reshape(M, M)
            for x, y in zip(logits, trust)
        ]
    )  # users, model, reference
    return (pairs.sum(1) - 0.5) / (M - 1)


def enumerated(shift: str) -> tuple[float, float, float]:
    """Largest Pr[p <= a] - a over a grid of a, the gap between the mean of T and 1/2, and the largest gap between a row's sum and M/2."""
    own = np.repeat(np.arange(M), USERS // M)
    sharp = np.arange(USERS) % (USERS // M) >= own  # 4, 3, 2, 1 and 0 users per group whose logits hardly vary
    trust = np.stack(
        [
            draw.permutation(np.r_[np.zeros(2 + u % 3, int), np.ones(4, int), draw.integers(0, 2, 2 - u % 3)])
            for u in range(USERS)
        ]
    )
    noise = (
        draw.normal(size=(USERS, trust.shape[1], 1))
        + draw.standard_t(3, (USERS, trust.shape[1], M)) * np.where(sharp, 0.05, 20)[:, None, None]
    )
    left_out = np.array([sharp[own == m].sum() for m in range(M)], float)
    p, means, sums = [], [], 0.0
    for q in every:
        e = noise[..., q]
        if shift == "same":
            x = e + 5 * left_out + 3 * e.max((0, 1)) + draw.standard_cauchy(M)
        else:  # distrust edges look better to a model that lacks many sharp users
            x = e + left_out * (trust == 0)[..., None]
        table = observer_table(x, trust)
        sums = max(sums, abs(table.sum(1) - M / 2).max())
        stat = np.array([table[np.arange(USERS), r[own]].mean() for r in every])  # every[0] is the identity
        p.append((abs(stat - 0.5) >= abs(stat[0] - 0.5) - 1e-12).mean()), means.append(stat[0])
    return max((np.array(p) <= a).mean() - a for a in np.linspace(0.01, 0.99, 99)), abs(np.mean(means) - 0.5), sums


found = np.array([enumerated("same") for _ in range(12)])
print(
    f"observer, one shift for both labels, 12 designs: largest Pr[p <= a] - a {found[:, 0].max():.1e}, mean of T minus 1/2 {found[:, 1].max():.1e}, row sums minus M/2 {found[:, 2].max():.1e}"
)
bad += found[:, 0].max() > 1e-9 or found[:, 1:].max() > 1e-9
broken = np.array([enumerated("by label") for _ in range(3)])
print(
    f"observer, a shift that differs between the labels, 3 designs: largest Pr[p <= a] - a {broken[:, 0].min():.2f} to {broken[:, 0].max():.2f}, mean of T minus 1/2 at least {broken[:, 1].min():.2f}: the test is not valid, as the theorem says"
)
bad += broken[:, 0].min() < 0.1 or broken[:, 1].min() < 0.01 or broken[:, 2].max() > 1e-9


# the estimand: mean of the trace over ALL splits into groups of k users, against the proposition; phi is arbitrary
def ordered_splits(users: tuple, sizes: tuple):
    """Every way to divide the users into labelled groups of the given sizes."""
    if not sizes:
        yield ()
        return
    for g in combinations(users, sizes[0]):
        for rest in ordered_splits(tuple(u for u in users if u not in g), sizes[1:]):
            yield (g, *rest)


def mean_trace(n: int, sizes: tuple, phi) -> np.ndarray:
    """Per user, the mean of L_{u g(u)} over all splits, by the code of the analysis."""
    total, count = np.zeros(n), 0
    for split in ordered_splits(tuple(range(n)), sizes):
        table = np.array([[phi(u, frozenset(g)) for g in split] for u in range(n)])[None]
        own = np.array([next(m for m, g in enumerate(split) if u in g) for u in range(n)])
        total, count = total + others_minus_own(table)[0][np.arange(n), own], count + 1
    return total / count


for n, k in ((6, 2), (6, 3), (8, 2)):
    table = {(u, frozenset(g)): rng.standard_cauchy() for u in range(n) for g in combinations(range(n), k)}
    got = mean_trace(n, (k,) * (n // k), lambda u, g: table[u, g])
    want = np.array(
        [
            np.mean(
                [
                    table[u, frozenset({*r, w})] - table[u, frozenset({*r, u})]
                    for r in combinations([v for v in range(n) if v != u], k - 1)
                    for w in range(n)
                    if w != u and w not in r
                ]
            )
            for u in range(n)
        ]
    )
    effect, start = rng.normal(size=(n, n)), rng.normal(size=n)
    added = mean_trace(n, (k,) * (n // k), lambda u, g: start[u] - sum(effect[u, v] for v in g))
    simple = effect.diagonal() - (effect.sum(1) - effect.diagonal()) / (n - 1)
    print(
        f"estimand, {n} users in groups of {k}: gap to the proposition {abs(got - want).max():.1e}, with additive effects {abs(added - simple).max():.1e}"
    )
    bad += abs(got - want).max() > 1e-9 * max(1, abs(want).max()) or abs(added - simple).max() > 1e-9
# groups that differ by one user: the weight of the others is close to 1/(n - 1), exactly (E[s] - 1 - (n - E[s]) / (M - 1)) / (n - 1)
sizes, n = (3, 2, 2), 7
effect = rng.normal(size=(n, n))
got = mean_trace(n, sizes, lambda u, g: -sum(effect[u, v] for v in g))
mean_size = sum(s * s for s in sizes) / n
weight = (mean_size - 1 - (n - mean_size) / (len(sizes) - 1)) / (n - 1)
want = effect.diagonal() + weight * (effect.sum(1) - effect.diagonal())
bad += abs(got - want).max() > 1e-9
for n, sizes in ((94, (19, 19, 19, 19, 18)), (265, (53,) * 5)):
    mean_size = sum(s * s for s in sizes) / n
    print(
        f"estimand, groups {sizes}: weight of the others is {-(mean_size - 1 - (n - mean_size) / 4):.4f} / (n - 1); formula checked on unequal groups to {abs(got - want).max():.1e}"
    )

# what exact retraining leaves: Eqs. (8) to (10) and the estimator with two missing groups, over ALL splits, against (M - 2) / (M - 1) (T2 - T1); phi is arbitrary
for n, k in ((6, 2), (8, 2), (5, 1), (6, 1)):
    m, users = n // k, range(n)
    phi = {
        (u, frozenset(g)): rng.standard_cauchy()
        for u in users
        for size in (k, 2 * k)
        for g in combinations(users, size)
    }
    sums, count = np.zeros((6, n)), 0
    for split in ordered_splits(tuple(users), (k,) * m):
        own = np.array([next(j for j, g in enumerate(split) if u in g) for u in users])
        one = np.array([[phi[u, frozenset(g)] for g in split] for u in users])  # F_u^0(g): without group g
        two = np.array(
            [[phi[u, frozenset((*split[j], *split[(j + 1) % m]))] for j in range(m)] for u in users]
        )  # F_u^j(j + 1): without j and j + 1
        removed, delta = np.empty(n), np.array([[one[u, (j + 1) % m] - two[u, j] for j in range(m)] for u in users])
        for u in users:
            g = own[u]
            removed[u] = sum(one[u, j] for j in range(m) if j != g) / (m - 1) - one[u, g]  # Eq. (8)
        kept = np.array(
            [delta[u, own[u]] - sum(delta[u, j] for j in range(m) if j != own[u]) / (m - 1) for u in users]
        )  # Eq. (9)
        sums[:3] += removed, kept, kept - removed  # Eq. (10)
        sums[3:] += np.stack(two_group_traces(one[None], two[None], own[None]))[:, 0]
        count += 1
    removed, kept, left, t1, t2, b = sums / count
    expected = lambda u, r: np.mean([phi[u, frozenset(g)] for g in combinations(users, r * k) if u not in g]) - np.mean(
        [phi[u, frozenset(g)] for g in combinations(users, r * k) if u in g]
    )
    want1, want2 = (np.array([expected(u, r) for u in users]) for r in (1, 2))
    scale = max(1, abs(np.array(list(phi.values()))).max())
    gaps = [
        abs(x - y).max() / scale
        for x, y in (
            (removed, want1),
            (t1, want1),
            (t2, want2),
            (left, (m - 2) / (m - 1) * (want2 - want1)),
            (b, left),
            (kept, removed + left),
        )
    ]
    print(
        f"exact retraining, {n} users in {m} groups of {k}, {count} splits: largest gap to T1, T2 and the formula {max(gaps):.1e}; largest |left| {abs(left).max():.2f}"
    )
    bad += max(gaps) > 1e-9 or abs(left).max() < 1e-3  # and it is not 0 by definition

# a constant trace after centring: formula M/(M-1) (1 - sum p^2) against the code, and its value on the real splits
if len(sys.argv) > 1:
    from blindbydesign.core.world import World  # noqa: E402

    for ds in ("bitcoinotc", "bitcoinalpha"):
        w = World(ds)
        single = w.owner >= 0
        for y, name in ((0, "distrust"), (1, "trust")):
            has = np.isin(w.users, np.unique(w.owner[single & w.trained & (w.trust == y)]))
            code, formula = [], []
            for s in range(96):
                g = w.groups(s)
                f = (g[:, None] != np.arange(M)).astype(float)[None, :, None, :]  # trace one, no noise
                c = class_centred(f, has[None, :, None])
                got = others_minus_own(c[:, :, 0])[0][np.arange(len(g)), g]
                share = np.bincount(g[has], minlength=M) / has.sum()
                code.append(np.nanmean(got)), formula.append(M / (M - 1) * (1 - (share**2).sum()))
            print(
                ds,
                name,
                "users",
                has.sum(),
                "mean share kept by centring",
                round(float(np.mean(code)), 4),
                "largest gap to the formula",
                f"{np.abs(np.array(code) - formula).max():.1e}",
                "expected",
                round(1 - (len(has) - has.sum()) / ((len(has) - 1) * has.sum()), 4),
            )
            bad += np.abs(np.array(code) - formula).max() > 1e-9
raise SystemExit(int(bad > 0))
