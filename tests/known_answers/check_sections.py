"""The sections `ratings`, `link`, `current` and `central` of analysis/planned.py on made-up files whose answers are known.

BBD_OUT=<empty folder> python tests/known_answers/check_sections.py <dataset> [<seed>]
"""

import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.analysis import planned as analyze  # noqa: E402
from blindbydesign.core.world import GROUPS, World  # noqa: E402
from blindbydesign.paths import OUT  # noqa: E402

if not os.environ.get("BBD_OUT"):
    raise SystemExit("set BBD_OUT, or the check would write among the real results")
w, S, METHODS = World(sys.argv[1]), 12, analyze.METHODS
analyze.SPLITS = dict.fromkeys(analyze.SPLITS, S)
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
rng, extra = (
    np.random.default_rng(seed),
    np.random.default_rng([seed, 1]),
)  # `extra`: draws that must not change the older ones
TRACE, LEFT, NOISE = 0.10, 0.04, 0.10  # how far a model that saw a user lowers the user's distrust logits
both = [u for u in w.users if len(set(w.trust[(w.owner == u) & w.trained])) == 2]
rows = np.flatnonzero(np.isin(w.owner, both) & w.trained)
base = rng.normal(0, 1, len(rows)) + w.trust[rows]  # what every model says without any memory
place = np.searchsorted(w.users, w.owner[rows])


def model(effect: np.ndarray) -> np.ndarray:
    """Trust logits of one model; `effect` is its memory of every edge's user. The shift must not matter: it is the same for both labels, as the theorem asks for the observer."""
    shift = rng.normal(0, 0.3, 2)[0]
    return base + shift - effect * (w.trust[rows] == 0) + rng.normal(0, NOISE, len(rows))


def store(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


plain_own = []
for s in range(S):
    own = w.groups(s)
    mine = own[place]
    logits = np.stack([model(TRACE * (mine != g)) for g in range(GROUPS)])
    for arm in ("N", "D3"):
        store(OUT / "rating" / w.dataset / arm / f"s{s:03d}.npz", rows=rows, groups=own, logits=logits)
    plain_own.append(
        np.mean([roc_auc_score(1 - w.trust[rows[place == p]], -logits[own[p], place == p]) for p in np.unique(place)])
    )
    unlearned = [model(np.full(len(rows), TRACE))] + [
        model(np.where(mine == g, LEFT, TRACE)) for _ in METHODS for g in range(GROUPS)
    ]
    store(
        OUT / "rating" / w.dataset / "unlearned" / f"s{s:03d}.npz",
        rows=rows,
        groups=own,
        methods=np.array(METHODS),
        logits=np.stack(unlearned),
    )

    first = s < 9  # the exact current graph: unlearned models in the first splits only
    trained = np.flatnonzero((w.owner >= 0) & w.trained)
    hidden, shown = (
        np.full((36 if first else GROUPS, len(trained)), np.nan),
        np.zeros((36 if first else GROUPS, len(trained))),
    )
    hidden[:, np.searchsorted(trained, rows)] = np.concatenate([logits, *([np.stack(unlearned)] if first else [])])
    owner = own[np.searchsorted(w.users, w.owner[trained])]
    for m in range(len(shown)):  # margin 1 for every edge, 0.2 more in a model that saw the user
        shown[m] = (1 + 0.2 * (owner != m) + 0.05 * extra.normal(size=len(trained))) * np.where(
            w.trust[trained] == 1, 1, -1
        )
    planted = {}
    for name, gain in (("stranger", 0.03), ("acquaintance", 0.02)):
        saw = (own[:, None] != np.arange(GROUPS)).astype(float)
        planted[f"{name}_pairs"] = 0.5 + gain * (saw[:, :, None] - saw[:, None])
        planted[f"{name}_released"] = np.full((len(w.users), 31 if first else 0), 0.51) + 0.001 * extra.normal(
            size=(len(w.users), 31 if first else 0)
        )
        for i in range(6 if first else 0):
            planted[f"{name}_released"][np.arange(len(own)), 1 + 5 * i + own] -= gain
    for part in range(3):
        mine_too = np.arange(len(w.users)) % 3 == part
        edges = mine_too[np.searchsorted(w.users, w.owner[trained])]
        store(
            OUT / "current" / w.dataset / f"s{s:03d}_{part}of3.npz",
            users=w.users,
            groups=own,
            methods=np.array(METHODS if first else []),
            observer=np.where(edges, hidden, np.nan),
            insider=np.where(edges, shown, np.nan),
            **{k: np.where(mine_too.reshape(-1, *[1] * (v.ndim - 1)), v, np.nan) for k, v in planted.items()},
        )

    asked = METHODS if s < 5 else ()  # only the first splits hold unlearned models
    out, names = {}, [f"without_{g}" for g in range(GROUPS)] + ["original", *asked]
    for g in range(GROUPS):
        users = rng.permutation(w.members(s, g))  # any order of the users must do
        level = 0.1 * (users % 7) / 7
        table = np.stack(
            [
                level
                + (0.70 if m == g else 0.72 if m < GROUPS else 0.73 if m == GROUPS else 0.74 + 0.01 * (m - GROUPS))
                for m in range(len(names))
            ],
            1,
        )
        seen = (np.arange(len(names)) != g).astype(float)
        pairs = np.broadcast_to(0.5 + 0.03 * (seen[:, None] - seen[None]), (len(users), len(names), len(names))).copy()
        table[0], pairs[0] = np.nan, np.nan  # a user without usable partners
        out |= {
            f"logit_{g}": table,
            f"probability_{g}": table - 0.05,
            f"pairs_{g}": pairs,
            f"degree_{g}": np.where(np.arange(len(users)) == 0, np.nan, 0.9),
            f"query_change_{g}": np.array([1e-15 * g, 20.0]),
            f"users_{g}": users,
        }
    store(OUT / "link" / w.dataset / f"s{s:03d}.npz", models=np.array(names), **out)
    fits = (
        np.arange(GROUPS) == (own[:, None] + 1) % GROUPS
    )  # on the graph of the next group, its retrain is worse by 0.01 for a user whom it was trained on
    store(
        OUT / "link_control" / w.dataset / f"s{s:03d}.npz",
        pairs=np.where(
            (own == own[0])[:, None, None] & (w.users == w.users[0])[:, None, None],
            np.nan,
            0.5 + 0.01 * (fits[:, None].astype(float) - fits[:, :, None]),
        ),
    )
    for arm in ("D3", "D30"):
        store(
            OUT / "link" / w.dataset / arm / f"s{s:03d}.npz",
            models=np.array(names[:GROUPS]),
            **{
                k: (v[:, :GROUPS, :GROUPS] if v.ndim == 3 else v[:, :GROUPS] if v.ndim == 2 else v)
                for k, v in out.items()
            },
        )

seen_four = rng.random(len(w.src)) < 0.5
seen_one = seen_four | (rng.random(len(w.src)) < 0.3)


def with_errors(rate: float) -> np.ndarray:
    return np.where(rng.random(len(w.src)) < rate, -1.0, 1.0) * np.where(w.trust == 1, 2.0, -2.0)


def mcc(rate: float, select: np.ndarray) -> float:
    """Expected MCC when every sign is flipped with probability `rate`."""
    p = (w.trust[select] == 1).mean()
    tp, fn, fp, tn = p * (1 - rate), p * rate, (1 - p) * rate, (1 - p) * (1 - rate)
    return (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))


for s in range(5):
    four = np.where(seen_four, with_errors(0.10), np.nan)
    store(
        OUT / "central" / w.dataset / f"s{s:03d}.npz",
        one=with_errors(0.05),
        four=four,
        seen_four=seen_four,
        seen_one=seen_one,
        trained=w.trained,
        trust=w.trust,
    )

r, k, c, x = analyze.ratings(w), analyze.link(w), analyze.central(w), analyze.current(w)
few = 0.3 / np.sqrt(
    r["N"]["calibrated"]["users"]
)  # five splits of unlearned models: three standard deviations between seeds (0.016 with 40 users)
level = np.mean([(0.1 * (u % 7) / 7) for s in range(S) for u in w.users])
want_holder, want_left = norm.cdf(TRACE / (2 * NOISE)), norm.cdf(LEFT / (2 * NOISE))
held = seen_four & ~w.trained
got = [
    ("ratings, calibrated", r["N"]["calibrated"]["estimate"], want_holder, 0.012),
    ("ratings, centred as planned", r["N"]["calibrated_centred"]["estimate"], want_holder, 0.012),
    ("ratings, own model alone", r["N"]["plain_own"]["estimate"], np.mean(plain_own), 1e-9),
    ("ratings, original", r["unlearned"]["original"]["estimate"], want_holder, few),
    ("ratings, own request", r["unlearned"]["flip"]["own"]["estimate"], want_left, few),
    ("ratings, others' requests", r["unlearned"]["flip"]["others"]["estimate"], want_holder, few),
    ("ratings, own minus others", r["unlearned"]["flip"]["own_minus_others"]["estimate"], want_left - want_holder, few),
    ("link, retrain", k["logit"]["retrain"]["estimate"], 0.70 + level, 0.004),
    ("link, trained", k["logit"]["trained"]["estimate"], 0.72 + level, 0.004),
    ("link, trained minus retrain", k["logit"]["trained_minus_retrain"]["estimate"], 0.02, 1e-9),
    ("link, original minus retrain", k["logit"]["original_minus_retrain"]["estimate"], 0.03, 1e-9),
    ("link, first method", k["logit"][METHODS[0]]["minus_retrain"]["estimate"], 0.05, 1e-9),
    ("link, last method", k["logit"][METHODS[-1]]["minus_retrain"]["estimate"], 0.10, 1e-9),
    (
        "link, retrain, first splits",
        k["logit"]["with_methods"]["retrain"]["estimate"],
        0.70 + np.mean([(0.1 * (u % 7) / 7) for u in w.users]),
        0.004,
    ),
    ("link, probability", k["probability"]["retrain"]["estimate"], 0.65 + level, 0.004),
    ("link, calibrated", k["calibrated"]["estimate"], 0.53, 1e-7),
    ("link, degree", k["degree"], 0.9, 1e-9),
    ("central, one, all", c["all"]["one"]["estimate"], mcc(0.05, seen_four), 0.02),
    ("central, four, all", c["all"]["four"]["estimate"], mcc(0.10, seen_four), 0.02),
    ("central, four, held out", c["held_out"]["four"]["estimate"], mcc(0.10, held), 0.05),
    ("central, one, its own edges", c["earlier_one"]["one"]["estimate"], mcc(0.05, seen_one), 0.02),
]
got += [
    ("link, on its own graph", k["next_group"]["current"]["estimate"], 0.53, 1e-7),
    ("link, on the next graph", k["next_group"]["control"]["estimate"], 0.51, 1e-7),
    ("link, difference of the graphs", k["next_group"]["difference"]["estimate"], 0.02, 1e-7),
    ("link, weight 30, calibrated", k["dose"]["D30"]["calibrated"]["estimate"], 0.53, 1e-7),
    ("link, weight 30, difference", k["dose"]["D30"]["trained_minus_retrain"]["estimate"], 0.02, 1e-9),
    ("current, stranger", x["stranger"]["estimate"], 0.53, 1e-7),
    ("current, acquaintance", x["acquaintance"]["estimate"], 0.52, 1e-7),
    ("current, observer", x["observer"]["estimate"], r["N"]["calibrated"]["estimate"], 1e-6),
    ("current, observer, centred", x["observer_centred"]["estimate"], r["N"]["calibrated_centred"]["estimate"], 1e-6),
    ("current, insider", x["insider"]["estimate"], norm.cdf(0.2 / (0.05 * np.sqrt(2) * 1.0)), 0.02),
    ("current, insider, uncentred", x["insider_raw"]["estimate"], norm.cdf(0.2 / (0.05 * np.sqrt(2) * 1.0)), 0.02),
    ("current, original", x["unlearned"]["stranger"]["original"]["estimate"], 0.51, 0.001),
    (
        "current, stranger, own request",
        x["unlearned"]["stranger"]["push"]["own_minus_others"]["estimate"],
        -0.03,
        0.001,
    ),
    ("current, observer, own request", x["unlearned"]["observer"]["flip"]["own"]["estimate"], want_left, few),
    ("current, observer, others", x["unlearned"]["observer"]["flip"]["others"]["estimate"], want_holder, few),
]
bad = int(
    x["splits"] != S
    or x["unlearned"]["splits"] != 9
    or set(x["unlearned"]["holm"]) != {f"{a}:{m}" for a in ("stranger", "acquaintance", "observer") for m in METHODS}
)
for name, value, want, tolerance in got:
    wrong = not abs(value - want) <= tolerance
    bad += wrong
    print("%-30s got %.4f, expected %.4f%s" % (name, value, want, "   WRONG" if wrong else ""))
print(
    "users in the ratings test %d; the centred statistic gives %.4f; `four` on the edges of the one-client evaluation: %s"
    % (r["N"]["calibrated"]["users"], r["N"]["calibrated_centred"]["estimate"], c["earlier_one"].get("four"))
)
raise SystemExit(int(bad > 0))
