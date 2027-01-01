"""The estimates that were added to the plan later (docs/PLAN.md, from 2026-12-24 on). scripts/analyze.py runs them.

Sections on the runs of the plan: per_user common stops low_rate reverse exposed longer. Sections on later runs: search settings chosen small
average compare exact setting_values exact_left. Each one writes <dataset>_more_<section>.json into the folder of the results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from scipy.stats import t as student
from sklearn.metrics import matthews_corrcoef

from blindbydesign import config
from blindbydesign.analysis.planned import (
    METHODS,
    SPLITS,
    Audit,
    arm,
    attack_table,
    complete,
    control_success,
    crossed_success,
    fits_better,
    higher_share,
    insider_left,
    insider_splits,
    insiders,
    interval,
    leak_tables,
    leaks,
    link,
    link_table,
    logits,
    observer_contrast,
    owner_table,
    pair_auc_raw,
    pair_wins,
    per_split_trace,
    rating_auc,
    rating_files,
    split_level,
    success_per_split,
    test,
    tidy,
    unlearn,
)
from blindbydesign.core.crossed_test import crossed, holm, others_minus_own, two_group_traces
from blindbydesign.core.world import BASE, GROUPS, NEW, RATED, SECOND_SPLITS, WITH_ORIGINAL, World
from blindbydesign.paths import OUT, RESULTS
from blindbydesign.unlearning.methods import SETTINGS

FIVE = tuple(m for m in METHODS if m != "push")
SELECTION = config.load("unlearning")["selection_splits"]
GRID = np.round(np.arange(-4, 4.01, 0.25), 2)


def own_value(table: np.ndarray, own: np.ndarray) -> np.ndarray:
    """(splits, users): the entry of the model that lacks the user."""
    return np.take_along_axis(table, own[..., None], 2)[..., 0]


def split_means(value: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean over the masked users of every split that has some."""
    n = mask.sum(1)
    return np.where(mask, value, 0).sum(1)[n > 0] / n[n > 0]


def kept_result(w: World, name: str) -> dict | None:
    """A result that analysis/pack.py stores as it is, because it needs more than the packed scores."""
    path = OUT / "packed" / f"{w.dataset}_{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def epochs_of(w: World, method: str, splits: list[int]) -> np.ndarray:
    """(splits, groups): the number of epochs that a run of an unlearning method took."""
    stored = kept_result(w, "runs")
    if stored:
        return np.array([stored["epochs"][method][str(s)] for s in splits])
    folder = OUT / "unlearned" / w.dataset / method
    return np.array([[int(np.load(folder / f"s{s:03d}_g{g}.npz")["epochs"]) for g in range(GROUPS)] for s in splits])


# -- readings of stored results ----------------------------------------------------------------------
def user_level(x: np.ndarray, own: np.ndarray, count: np.ndarray, draws: int) -> dict:
    """The traces of single users. `x` is others_minus_own of a fit, (splits, users, models), without NaN; `count` their number of edges."""
    value, n = own_value(x, own), x.shape[1]
    mean, halves, top = value.mean(0), (value[::2].mean(0), value[1::2].mean(0)), int(np.ceil(n / 10))
    pick = np.random.default_rng(3).integers(GROUPS, size=(draws, len(x)))
    p = {}
    for u in range(n):
        null = x[np.arange(len(x)), u][np.arange(len(x)), pick].mean(1)
        p[str(u)] = float((1 + (np.abs(null) >= abs(mean[u]) - 1e-12).sum()) / (draws + 1))
    adjusted, boot = (
        np.array(list(dict(sorted(holm(p).items(), key=lambda kv: int(kv[0]))).values())),
        np.random.default_rng(4).integers(n, size=(10_000, n)),
    )
    share = np.mean([b[np.argsort(-a)[:top]].sum() / b.sum() for a, b in (halves, halves[::-1])])
    rho = np.array([spearmanr(count[i], mean[i]).statistic for i in boot[:2000]])
    bins = {
        name: (count >= a) & (count <= b) for name, a, b in (("one", 1, 1), ("two_three", 2, 3), ("four_up", 4, 10**6))
    }
    return {
        "users": n,
        "splits": len(x),
        "mean": float(mean.mean()),
        "median": float(np.median(mean)),
        "median_ci": np.percentile(np.median(mean[boot], 1), [2.5, 97.5]).tolist(),
        "positive": int((mean > 0).sum()),
        "top_users": top,
        "top_share": float(share),
        "top_share_same_splits": float(np.sort(mean)[-top:].sum() / mean.sum()),
        "without_top": float(np.mean([b[np.argsort(-a)[top:]].mean() for a, b in (halves, halves[::-1])])),
        "halves": float(spearmanr(*halves).statistic),
        "with_count": float(spearmanr(count, mean).statistic),
        "with_count_ci": np.nanpercentile(rho, [2.5, 97.5]).tolist(),
        "significant": int((adjusted < 0.05).sum()),
        "significant_positive": int(((adjusted < 0.05) & (mean > 0)).sum()),
        "unadjusted": int((np.array(list(p.values())) < 0.05).sum()),
        "by_count": {
            k: {"users": int(m.sum()), "mean": float(mean[m].mean()), "median": float(np.median(mean[m]))}
            for k, m in bins.items()
            if m.any()
        },
        "values": mean.tolist(),
        "counts": count.tolist(),
        "adjusted": adjusted.tolist(),
    }


def per_user(w: World, draws: int = 100_000) -> dict:
    """The distrust trace of every user of the first set (96 splits) and of the second set (24 splits)."""
    out = {}
    for name, world, splits in (("first", w, SPLITS["N"]), ("second", World(w.dataset + NEW), SECOND_SPLITS.stop)):
        audit = arm(world, "N", splits=splits)
        if audit is None:
            continue
        for kind, c in (("distrust", 0), ("trust", 1)) if name == "first" else (("distrust", 0),):
            x, count = others_minus_own(audit.tables(world.trained, 0)[kind]), audit.means(world.trained, 0)[1][0][:, c]
            keep = count > 0
            out[f"{name}_{kind}"] = user_level(x[:, keep], audit.own[:, keep], count[keep], draws)
    return out


def common(w: World) -> dict:
    """The control on withheld edges, over the users who have edges of a kind both in and out of the loss, and apart from the others."""
    held, ready = arm(w, "H"), complete(OUT / "models" / w.dataset / "H", SPLITS["H"], range(GROUPS))
    withheld = np.stack([w.withheld(s, 0.25) for s in ready])
    inside, outside = (held.tables(m, 0, reference=w.trained) for m in (w.trained & ~withheld, withheld))
    out = {"splits": len(ready)}
    for k in ("all", "trust", "distrust"):
        a, b = inside[k], outside[k]
        both = ~np.isnan(a).any(2) & ~np.isnan(b).any(2)
        only = ~both & ~np.isnan(b).any(2)
        entry = {"in_loss": test(held, a), "withheld": test(held, b)}
        for name, table, mask in (("in_loss_both", a, both), ("withheld_both", b, both), ("withheld_only", b, only)):
            entry[name] = {**test(held, np.where(mask[..., None], table, np.nan)), "pairs": int(mask.sum())}
        entry["difference"] = crossed(
            np.where(both[..., None], others_minus_own(a) - others_minus_own(b), np.nan), held.own
        )
        out[k] = entry
    return out


def parts_of_request(
    w: World, method: str, splits: int = RATED
) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]], list[int]]:
    """Per split and user the values whose means are `removed` and `kept` in planned.unlearn, for the trained edges of each kind."""
    folder, other = (OUT / name / w.dataset / method for name in ("unlearned", "unlearned_other"))
    ready = [s for s in complete(folder, splits, range(GROUPS)) if s in complete(other, splits, range(GROUPS))]
    own, asked, out = owner_table(w, ready), [(g + 1) % GROUPS for g in range(GROUPS)], {}
    ours, base = (Audit(w, own, logits(f, ready, range(GROUPS))).tables(w.trained, 0) for f in (folder, other))
    for k in ours:
        removed = own_value(others_minus_own(ours[k]), own)
        kept = -own_value(others_minus_own(ours[k][:, :, asked] - base[k]), own)
        out[k] = {"removed": removed, "kept": kept, "left": kept - removed}
    return own, out, ready


def mcc_of(w: World, folder: Path, splits: list[int]) -> np.ndarray:
    """(splits, groups): utility of the released models, as in analyze.utility."""
    rows = ~w.trained & ~w.touches
    raw = logits(folder, splits, range(GROUPS))
    return np.array(
        [[matthews_corrcoef(w.trust[rows], raw[s, m, 0, rows] > 0) for m in range(GROUPS)] for s in range(len(splits))]
    )


def stops(w: World, method: str = "ascent") -> dict:
    """Gradient ascent: the requests that end before the first step, and those that change the model."""
    own, parts, ready = parts_of_request(w, method)
    folder = OUT / "unlearned" / w.dataset / method
    steps = epochs_of(w, method, ready)
    quality, out = mcc_of(w, folder, ready), {"requests": int(steps.size)}
    for name, which in (("untouched", steps == 0), ("changed", steps > 0)):
        if not which.any():
            continue
        entry = {
            "requests": int(which.sum()),
            "splits": int(which.any(1).sum()),
            "mcc": float(quality[which].mean()),
            "steps": float(np.median(steps[which])),
        }
        mine = np.take_along_axis(which, own, 1)
        for k, p in parts.items():
            entry[k] = {part: interval(split_means(v, mine & ~np.isnan(v)), 0.0) for part, v in p.items()}
        out[name] = entry
    return out


def rate_at(positive: np.ndarray, negative: np.ndarray, share: float = 0.01) -> float:
    """Share of the positives above the threshold that `share` of the negatives exceed."""
    return float((positive > np.quantile(negative, 1 - share)).mean())


def low_rate(w: World, share: float = 0.01) -> dict:
    """True positives at 1% false positives, original recipe without unlearning (arm N).

    Insider, per user: the statistic is the gain in fit of the released model over the reference. Negatives are pairs of models that both hold the user.
    Observer, per edge: the statistic is the loss of trust logit. Negatives are the user's trust edges, positives the distrust edges.
    """
    audit = arm(w, "N")
    own, fit = audit.own, audit.tables(w.trained, 0)["all"]
    keep, models = ~np.isnan(fit).any((0, 2)), np.arange(GROUPS)
    fit, group = fit[:, keep], own[:, keep]
    d = fit[..., :, None] - fit[..., None, :]  # splits, users, released, reference
    lacks = group[..., None] == models
    with_user = (
        ~lacks[..., :, None] & lacks[..., None, :]
    )  # the reference lacks the user, the released model holds the user
    both = ~lacks[..., :, None] & ~lacks[..., None, :] & ~np.eye(GROUPS, dtype=bool)
    per_split = lambda level: np.array([(d[s][with_user[s]] > level(s)).mean() for s in range(len(d))])
    pooled = np.quantile(d[both], 1 - share)
    out = {"insider": {"own": interval(per_split(lambda s: pooled)), "pooled": rate_at(d[with_user], d[both], share)}}
    scale = np.stack([np.quantile(d[:, u][both[:, u]], 1 - share) for u in range(d.shape[1])])
    out["insider"]["threshold_per_user"] = interval(
        np.array([(d[s] > scale[:, None, None])[with_user[s]].mean() for s in range(len(d))])
    )

    ready, rows, raw = rating_files(w, "N", SPLITS["N"])
    user, trust, own = w.owner[rows], w.trust[rows], owner_table(w, ready)
    at, result = np.searchsorted(w.users, user), {"own": [], "both": [], "reference": []}
    score = raw.astype(float)
    for s in range(len(ready)):
        g, x = own[s][at], score[s]
        found = {"own": ([], []), "both": ([], []), "reference": ([], [])}
        for m in models:
            for r in models:
                if m == r:
                    continue
                fall = x[r] - x[m]
                for name, mask in (("own", g == r), ("both", (g != r) & (g != m))):
                    found[name][0].append(fall[mask & (trust == 0)])
                    found[name][1].append(fall[mask & (trust == 1)])
            found["reference"][0].append(-x[m][(g == m) & (trust == 0)])
            found["reference"][1].append(-x[m][(g == m) & (trust == 1)])
        for name, (a, b) in found.items():
            result[name].append(rate_at(np.concatenate(a), np.concatenate(b), share))
    result = {k: np.array(v) for k, v in result.items()}
    out["observer"] = {
        **{k: interval(v) for k, v in result.items()},
        "own_minus_both": interval(result["own"] - result["both"], 0.0),
    }
    return out


def pairs_of(w: World, name: str) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Ready splits, rows, released models and references that never saw group j, (splits, groups, edges), and the group that both unlearned."""
    if name == "original":
        ready_n, rows, gold = rating_files(w, "N", WITH_ORIGINAL)
        first, _, released = rating_files(w, "unlearned", RATED)
        more, _, alone = rating_files(w, "original", WITH_ORIGINAL)
        model = {**{s: released[i][0] for i, s in enumerate(first)}, **{s: alone[i][0] for i, s in enumerate(more)}}
        ready = [s for s in sorted(model) if s in ready_n]
        return (
            ready,
            rows,
            np.stack([np.repeat(model[s][None], GROUPS, 0) for s in ready]),
            np.stack([gold[ready_n.index(s)] for s in ready]),
            list(range(GROUPS)),
        )
    asked = [(g + 1) % GROUPS for g in range(GROUPS)]
    if name in METHODS:
        five = slice(METHODS.index(name) * GROUPS, (METHODS.index(name) + 1) * GROUPS)
        first, rows, released = rating_files(w, "unlearned", RATED)
        done, _, other = rating_files(w, "other", RATED)
        ready = [s for s in first if s in done]
        return (
            ready,
            rows,
            np.stack([released[first.index(s)][1:][five] for s in ready]),
            np.stack([other[done.index(s)][five] for s in ready]),
            asked,
        )
    ready, rows, x = rating_files(w, f"tuned/{name}", RATED)
    if not ready:
        return [], np.array([], int), x, x, asked
    return ready, rows, x[:, :GROUPS], x[:, GROUPS:], asked


def observer_with_reference(w: World, name: str) -> dict:
    """The observer ranks a user's edges by the reference plus lambda times the difference; lambda is chosen on the other splits."""
    ready, rows, ours, gold, asked = pairs_of(w, name)
    auc = np.empty((len(ready), len(w.users), GROUPS, len(GRID) + 1))
    for i in range(len(ready)):
        d = ours[i].astype(float) - gold[i]
        score = gold[i].astype(float)[:, None] + GRID[None, :, None] * d[:, None]
        auc[i] = rating_auc(w, rows, np.concatenate([score, d[:, None]], 1))
    own, j = owner_table(w, ready), np.arange(GROUPS)
    usable = ~np.isnan(auc).any((2, 3))
    concerns = own[..., None] == j
    free = ~concerns & (own[..., None] != np.array(asked))
    mean = lambda mask: np.stack(
        [auc[i][usable[i][:, None] & mask[i]].reshape(-1, len(GRID) + 1).mean(0) for i in range(len(ready))]
    )
    mine, others = mean(concerns), mean(free)  # splits x (grid, difference alone)
    zero, x = int(np.flatnonzero(GRID == 0)[0]), slice(0, len(GRID))
    best = [int(np.argmax(np.delete(mine, i, 0)[:, x].mean(0))) for i in range(len(ready))]
    line = np.arange(len(ready))
    gain, control = mine[line, best] - mine[:, zero], others[line, best] - others[:, zero]
    return {
        "splits": len(ready),
        "lambda": float(np.median(GRID[best])),
        "reference": interval(mine[:, zero]),
        "reference_others": interval(others[:, zero]),
        "gain": interval(gain, 0.0),
        "gain_others": interval(control, 0.0),
        "gain_difference": interval(gain - control, 0.0),
        "success": interval(0.5 + mine[:, -1] - others[:, -1], 0.5),
        "reversed": interval(0.5 - mine[:, -1] + others[:, -1], 0.5),
        "difference_alone": interval(mine[:, -1], 0.5),
        "difference_alone_others": interval(others[:, -1], 0.5),
    }


def reverse(w: World) -> dict:
    """An observer who may reverse the ranking, for the original model and for every method and setting whose ratings are stored."""
    names = ["original", *METHODS, *[s for s in SETTINGS if len(rating_files(w, f"tuned/{s}", RATED)[0]) > 1]]
    return {name: observer_with_reference(w, name) for name in names}


def exposed(w: World) -> dict:
    """Success of the adversaries against the tenth of the users with the largest distrust trace, ranked on the other half of the splits."""
    out = {}
    for name, world, splits in (("first", w, SPLITS["N"]), ("second", World(w.dataset + NEW), SECOND_SPLITS.stop)):
        audit = arm(world, "N", splits=splits)
        if audit is None:
            continue
        ready, own, fit = (
            complete(OUT / "models" / world.dataset / "N", splits, range(GROUPS)),
            audit.own,
            audit.tables(world.trained, 0),
        )
        trace_of_user = own_value(others_minus_own(fit["distrust"]), own)
        usable = np.flatnonzero(~np.isnan(trace_of_user).any(0))
        top = int(np.ceil(len(usable) / 10))
        success = {
            "trace": trace_of_user,
            "insider": own_value(higher_share(fit["all"]), own),
            "insider_distrust": own_value(higher_share(fit["distrust"]), own),
        }
        done, rows, raw = rating_files(world, "N", splits)
        if done == ready:
            pairs = np.stack([rating_auc(world, rows, m[:, None] - m[None]) for m in raw.astype(float)])
            success["observer"] = own_value((pairs.sum(2) - 0.5) / (GROUPS - 1), own)
        for source in ("attack", "search"):
            folder = OUT / source / world.dataset / "N"
            done = [s for s in ready if (folder / f"s{s:03d}.npz").exists()]
            if len(done) == len(ready):
                files = [np.load(folder / f"s{s:03d}.npz") for s in ready]
                for key, who in (
                    ("none_logit", "stranger"),
                    ("half_logit", "acquaintance"),
                    ("none_placebo_logit", "placebo"),
                ):
                    success[f"{who}_{source}"] = own_value(
                        attack_table(np.stack([f[key] for f in files]).astype(float)), own
                    )
                success[f"stranger_minus_placebo_{source}"] = (
                    success[f"stranger_{source}"] - success[f"placebo_{source}"]
                )  # an edge from a user who never existed
        entry = {"splits": len(ready), "top_users": top, "other_users": len(usable) - top}
        for key, value in success.items():
            values = {"top": np.full(len(ready), np.nan), "others": np.full(len(ready), np.nan)}
            for half in (0, 1):
                order = usable[np.argsort(-trace_of_user[1 - half :: 2][:, usable].mean(0))]
                for group, users in (("top", order[:top]), ("others", order[top:])):
                    x = value[half::2][:, users]
                    if (~np.isnan(x)).any(1).all():
                        values[group][half::2] = np.nanmean(x, 1)
            entry[key] = {
                g: interval(v, 0.0 if key == "trace" or "_minus_" in key else 0.5)
                for g, v in values.items()
                if not np.isnan(v).any()
            }
        out[name] = entry
    return out


# -- new runs ----------------------------------------------------------------------------------------
def crossed_search(w: World, folder: Path, splits: range) -> dict:
    ready = [s for s in splits if (folder / f"s{s:03d}.npz").exists()]
    if not ready:
        return {}
    files, own = [dict(np.load(folder / f"s{s:03d}.npz")) for s in ready], owner_table(w, ready)
    if not all((f["groups"] == g).all() for f, g in zip(files, own)):
        raise ValueError("the files belong to other splits")
    out, seen = {"splits": len(ready)}, own[..., None] != np.arange(GROUPS)
    for key in (k for k in files[0] if k not in ("users", "groups")):
        pair = np.stack([f[key] for f in files]).astype(float)
        plain = pair[:, :, 0]
        out[key] = {
            **crossed(attack_table(pair), own, centre=0.5),
            "plain_trained": float(np.nanmean(np.where(seen, plain, np.nan))),
            "plain_own": float(np.nanmean(np.where(seen, np.nan, plain))),
        }
    table = lambda key: attack_table(np.stack([f[key] for f in files]).astype(float))
    for who in ("none", "half"):  # does it matter for the success that the planted edge starts at the deleted user?
        out[f"{who}_minus_placebo"] = crossed(table(f"{who}_logit") - table(f"{who}_placebo_logit"), own, centre=0.0)
    return out


def directions(w: World, splits: range) -> dict:
    """The stranger's search for distrust partners: partners whom the user distrusted ("given") and partners who only distrusted the user ("received"); PLAN.md, point 22."""
    files = {s: f for s in splits if (f := OUT / "search_direction" / w.dataset / f"s{s:03d}.npz").exists()}
    if not files:
        return {}
    data, own = [dict(np.load(f)) for f in files.values()], owner_table(w, list(files))
    if not all((f["groups"] == g).all() for f, g in zip(data, own)):
        raise ValueError("the files belong to other splits")
    table = {k: attack_table(np.stack([f[k] for f in data]).astype(float)) for k in ("all", "given", "received")}
    return {
        **{k: crossed(x, own, centre=0.5) for k, x in table.items()},
        "given_minus_received": crossed(table["given"] - table["received"], own, centre=0.0),
    }


def search(w: World) -> dict:
    """The stranger and the acquaintance who search for distrust partners."""
    folder, new = OUT / "search" / w.dataset, World(w.dataset + NEW)
    out = {
        name: crossed_search(w, folder / name, range(n))
        for name, n in (
            *((d, SPLITS[d]) for d in ("N", "D3", "D10", "D30")),
            ("L_r100", SPLITS["L"]),
            ("L_r150", SPLITS["L"]),
        )
    }
    p = {k: out["N"][f"{who}_logit"]["p"] for k, who in (("stranger", "none"), ("acquaintance", "half")) if out["N"]}
    out["p"] = p
    out["second"] = crossed_search(new, OUT / "search" / new.dataset / "N", SECOND_SPLITS)
    out["direction"] = {"first": directions(w, range(SPLITS["N"])), "second": directions(new, SECOND_SPLITS)}
    tables = {}
    for name, shift in (("search_current", 0), ("search_control", 1)):
        files = {int(f.name[1:4]): np.load(f) for f in sorted((OUT / name / w.dataset).glob("s*.npz"))}
        if len(files) > 1:
            own = owner_table(w, list(files))
            tables[name] = {
                k: dict(zip(files, control_success(np.stack([z[f"{k}_pairs"] for z in files.values()]), own, shift)))
                for k in ("stranger", "acquaintance")
            }
    if len(tables) == 2:
        out["current"] = {}
        for k in ("stranger", "acquaintance"):
            a, b = tables["search_current"][k], tables["search_control"][k]
            both = [s for s in a if s in b]
            x, y = np.array([a[s] for s in both]), np.array([b[s] for s in both])
            out["current"][k] = {
                "splits": len(both),
                "current": interval(x, 0.5),
                "control": interval(y, 0.5),
                "difference": interval(x - y, 0.0),
            }
    return out


def names_of(method: str) -> list[str]:
    """The settings of a method, the first one under the name that the selection splits use."""
    return [s for s, (m, _) in SETTINGS.items() if m == method]


def selection(w: World) -> dict:
    """Mean utility of every setting over the 30 requests of splits 24 to 29, and the best setting per method."""
    models, out = OUT / "unlearned" / w.dataset, {}
    original = logits(OUT / "models" / w.dataset / "N", list(SELECTION), [BASE])[:, 0, 0]
    rows = ~w.trained & ~w.touches
    result = {
        "original": float(np.mean([matthews_corrcoef(w.trust[rows], x[rows] > 0) for x in original])),
        "methods": out,
    }
    for method in FIVE:
        score = {}
        for name in names_of(method):
            if all((models / name / f"s{s:03d}_g{g}.npz").exists() for s in SELECTION for g in range(GROUPS)):
                score[name] = float(mcc_of(w, models / name, list(SELECTION)).mean())
        if score:
            out[method] = {
                "mcc": score,
                "complete": len(score) == len(names_of(method)),
                "best": max(score, key=score.get),
            }
    return result


def rated_as(name: str) -> str:
    """The folder with the runs of a setting on splits 0 to 23: the first settings are those of METHODS."""
    return name[:-5] if name.endswith("_plan") else name


def settings(w: World, splits: int = RATED) -> dict:
    """Every setting, rated like the chosen ones: utility, removed, kept and left, and the two adversaries who can succeed."""
    stored = kept_result(w, "more_settings")
    if stored:
        return stored
    chosen = selection(w)
    names = tuple(rated_as(s) for m in FIVE for s in names_of(m)) + ("push",)
    folder = lambda kind, name: OUT / kind / w.dataset / name
    names = tuple(
        n
        for n in names
        if len(complete(folder("unlearned_other", n), splits, range(GROUPS))) > 1
        and len(complete(folder("unlearned", n), splits, range(GROUPS))) > 1
    )
    trace, inside, out = unlearn(w, splits, names)["methods"], insider_left(w, splits, names), {}
    for name in names:
        ready, rows, ours, gold, asked = pairs_of(w, name)
        observer = {}
        if len(ready) > 1:
            wins = [pair_auc_raw(w, rows, ours[i], gold[i]) for i in range(len(ready))]
            observer = {"splits": len(ready), **crossed_success(np.stack(wins), owner_table(w, ready), asked)}
        done = complete(folder("unlearned", name), splits, range(GROUPS))
        steps = {}
        if name.startswith("ascent"):
            values = epochs_of(w, name, done).ravel().tolist()
            steps = {"steps": {str(n): values.count(n) for n in sorted(set(values))}}
        out[name] = {
            "splits": len(done),
            "mcc": interval(mcc_of(w, folder("unlearned", name), done).mean(1)),
            "trace": trace[name],
            "insider": inside[name],
            "observer": observer,
            **steps,
        }
    result = {"selection": chosen, "rated": out}
    best = {
        m: rated_as(e["best"]) for m, e in chosen["methods"].items() if e["complete"] and rated_as(e["best"]) in out
    }
    if len(best) == len(FIVE):
        table = {**best, "push": "push"}
        family = lambda get: holm({m: get(out[n]) for m, n in table.items()})
        result["table"] = {
            "names": table,
            "holm_removal": family(lambda e: e["trace"]["trained_all"]["removal"]["p"]),
            "holm_left": family(lambda e: e["trace"]["trained_all"]["left"]["p_t"]),
            "holm_left_distrust": family(lambda e: e["trace"]["trained_distrust"]["left"]["p_t"]),
            "holm_insider": family(lambda e: e["insider"]["p_t"]),
            "holm_observer": family(lambda e: e["observer"]["p_t"])
            if all(out[n]["observer"] for n in table.values())
            else {},
        }
    return result


def renamed(x: object, names: dict[str, str]) -> object:
    """The names of the settings replaced by those of their methods, in every dictionary and also in keys such as "adversary:setting"."""
    return (
        {":".join(names.get(part, part) for part in k.split(":")): renamed(v, names) for k, v in x.items()}
        if isinstance(x, dict)
        else x
    )


def selected(w: World) -> dict[str, str]:
    """Method -> name of the setting that select_settings.py picked."""
    path = RESULTS / f"{w.dataset}_selected.json"
    return (json.loads(path.read_text()) if path.exists() else kept_result(w, "selected") or {}).get("folders", {})


def chosen(w: World, splits: int = RATED) -> dict:
    """All readings of released models for the setting that select_settings.py picked for each method, in the form of the sections of planned.py."""
    folders = selected(w)
    if not folders:
        return {}
    names, back = tuple(folders.values()), {v: k for k, v in folders.items()}
    models, out = OUT / "models" / w.dataset / "N", {"settings": folders}
    out["unlearn"], out["insiders"] = unlearn(w, splits, names), insiders(w, splits, names)
    first, _, released = rating_files(w, "unlearned", splits)
    parts = {n: pairs_of(w, n) for n in names}
    ready = [s for s in first if all(s in p[0] for p in parts.values())]
    if len(ready) > 1:
        rows = parts[names[0]][1]
        raw = np.stack(
            [
                np.concatenate([released[first.index(s)][:1], *(p[2][p[0].index(s)] for p in parts.values())])
                for s in ready
            ]
        )
        out["observer"] = observer_contrast(w, ready, rows, raw, names)
        left = {}
        for n, (_, _, ours, gold, asked) in parts.items():
            index = [parts[n][0].index(s) for s in ready]
            wins = [pair_auc_raw(w, rows, ours[i], gold[i]) for i in index]
            left[n] = {"splits": len(ready), **crossed_success(np.stack(wins), owner_table(w, ready), asked)}
        out["observer"]["left"] = {**left, "holm": holm({n: e["p_t"] for n, e in left.items()})}
    for key, source in (("leaks", "leak_selected"), ("leaks_distrust", "search_leak_selected")):
        if (OUT / source / w.dataset).exists():
            out[key] = leaks(w, splits, source, names)
    if (OUT / "link_selected" / w.dataset).exists():
        out["link"] = link(w, splits, "link_selected", names)
    done = [s for s in complete(models, splits, range(GROUPS)) if s in complete(models, splits, [BASE])]
    rows = ~w.trained & ~w.touches
    score = lambda groups: np.array(
        [[matthews_corrcoef(w.trust[rows], x[0, rows] > 0) for x in s] for s in logits(models, done, groups)]
    ).mean(1)
    out["utility"] = {"original": interval(score([BASE])), "retrain": interval(score(range(GROUPS)))}
    for n in names:
        folder = OUT / "unlearned" / w.dataset / n
        out["utility"][n] = interval(mcc_of(w, folder, complete(folder, splits, range(GROUPS))).mean(1))
    steps = (
        epochs_of(
            w, folders["ascent"], complete(OUT / "unlearned" / w.dataset / folders["ascent"], splits, range(GROUPS))
        )
        .ravel()
        .tolist()
    )
    out["ascent_steps"] = {str(n): steps.count(n) for n in sorted(set(steps))}
    out["reach"] = reach_of(w, folders["gnndelete"], splits)
    return renamed(out, back)


def reach_of(w: World, name: str, splits: int) -> dict:
    """Users whose state GNNDelete's last operator replaces, and the share of the deleted users' trained edges that its model predicts as trust."""
    stored = kept_result(w, "runs")
    if stored:
        return stored["reach"][name]
    active, reach, deleted, trusting = np.unique(np.r_[w.src, w.dst]), [], [], []
    for s in complete(OUT / "unlearned" / w.dataset / name, splits, range(GROUPS)):
        for g in range(GROUPS):
            with np.load(OUT / "unlearned" / w.dataset / name / f"s{s:03d}_g{g}.npz") as z:
                mask, gone = z["masks"][-1], w.members(s, g)
                reach.append(float(mask[active].mean()))
                deleted.append(float(mask[gone].mean()))
                trusting.append(float((z["logits"][0, w.trained & np.isin(w.owner, gone)] > 0).mean()))
    return (
        {"mean": float(np.mean(reach)), "deleted": float(np.mean(deleted)), "trust": float(np.mean(trusting))}
        if reach
        else {}
    )


def small(w: World, splits: int = RATED) -> dict:
    """GNNDelete for requests of one and of five users: utility, share of users reached, and the trace of the users of the request."""
    stored = kept_result(w, "more_small")
    if stored:
        return stored
    from blindbydesign.runs.tasks import chosen

    out, active = {}, np.unique(np.r_[w.src, w.dst])
    for folder in sorted((OUT / "unlearned" / w.dataset).glob("gnndelete*_[15]")):
        name, size = folder.name.rsplit("_", 1)
        if (
            len(
                [
                    s
                    for s in complete(folder, splits, range(GROUPS))
                    if s in complete(OUT / "unlearned_other" / w.dataset / folder.name, splits, range(GROUPS))
                ]
            )
            < 2
        ):
            continue
        own, parts, ready = parts_of_request(w, folder.name, splits)
        asked = np.stack(
            [
                np.isin(w.users, np.concatenate([chosen(w.dataset, s, g, int(size)) for g in range(GROUPS)]))
                for s in ready
            ]
        )
        reach = [
            float(np.load(folder / f"s{s:03d}_g{g}.npz")["masks"][-1][active].mean())
            for s in ready
            for g in range(GROUPS)
        ]
        out[folder.name] = {
            "setting": name,
            "size": int(size),
            "splits": len(ready),
            "mcc": interval(mcc_of(w, folder, ready).mean(1)),
            "reach": float(np.mean(reach)),
            **{
                k: {part: interval(split_means(v, asked & ~np.isnan(v)), 0.0) for part, v in p.items()}
                for k, p in parts.items()
            },
        }
    return out


def average(w: World) -> dict:
    """One client with averaged weights next to its last weights and to the four clients, on the edges in the loss and on held-out edges that both score."""
    files = {int(f.name[1:4]): dict(np.load(f)) for f in sorted((OUT / "central_average" / w.dataset).glob("s*.npz"))}
    if len(files) < 2:
        return {}
    earlier = {int(f.name[1:4]): dict(np.load(f)) for f in sorted((OUT / "central" / w.dataset).glob("s*.npz"))}
    first = next(iter(earlier.values()))
    seen, trained, trust = (first[k].astype(bool) for k in ("seen_four", "trained", "trust"))
    # zero if a split was trained on the same type of processor both times; otherwise rounding differs and grows during training
    out = {
        "splits": len(files),
        "largest_difference_to_earlier_runs": {
            str(s): float(np.abs(files[s]["one"][seen] - earlier[s]["one"][seen]).max()) for s in earlier if s in files
        },
    }
    for name, rows in (("trained", seen & trained), ("held_out", seen & ~trained)):
        score = {
            k: np.array([matthews_corrcoef(trust[rows], d[k][rows] > 0) for d in files.values()])
            for k in ("one", "last10", "last25", "four")
        }
        out[name] = {
            "edges": int(rows.sum()),
            **{
                k: {
                    **interval(v),
                    "minus_four": interval(v - score["four"], 0.0),
                    "minus_last_weights": interval(v - score["one"]),
                }
                for k, v in score.items()
            },
        }
    return out


def left_per_split(w: World, name: str, splits: int = RATED) -> tuple[list[int], dict[str, np.ndarray]]:
    """Splits and, per kind of edge, what a method leaves in every split, as in planned.unlearn."""
    folder, other = (OUT / kind / w.dataset / name for kind in ("unlearned", "unlearned_other"))
    ready = [s for s in complete(folder, splits, range(GROUPS)) if s in complete(other, splits, range(GROUPS))]
    own, asked = owner_table(w, ready), [(g + 1) % GROUPS for g in range(GROUPS)]
    ours, base = (Audit(w, own, logits(f, ready, range(GROUPS))).tables(w.trained, 0) for f in (folder, other))
    return ready, {
        k: -per_split_trace(ours[k][:, :, asked] - base[k], own) - per_split_trace(ours[k], own) for k in ours
    }


def paired(values: dict[str, tuple[list[int], np.ndarray]]) -> dict:
    """The difference of every two entries, over the splits that both have."""
    out = {}
    for i, a in enumerate(values):
        for b in list(values)[i + 1 :]:
            x, y = (dict(zip(*values[k])) for k in (a, b))
            both = [s for s in x if s in y]
            out[f"{a}_minus_{b}"] = {"splits": len(both), **interval(np.array([x[s] - y[s] for s in both]), 0.0)}
    return out


def compare(w: World, splits: int = RATED) -> dict:
    """Paired comparisons on the chosen settings (docs/PLAN.md, point 18)."""
    folders = selected(w)
    names, five, out = tuple(folders.values()), [m for m in folders if m != "push"], {}

    # (a) the usual link attack after each method
    folder = OUT / "link_selected" / w.dataset
    ready = [s for s in range(splits) if (folder / f"s{s:03d}.npz").exists()]
    files = [np.load(folder / f"s{s:03d}.npz") for s in ready]
    if any(tuple(f["models"][GROUPS + 1 :].tolist()) != names for f in files):
        raise ValueError("the files hold other settings")
    table = np.stack([link_table(w, f, "logit", GROUPS + 1 + len(names)) for f in files])
    auc = {m: np.nanmean(table[:, :, GROUPS + 1 + k], 1) for k, m in enumerate(folders)}
    order = sorted(five, key=lambda m: auc[m].mean())
    lowest = np.array(five)[np.argmin(np.stack([auc[m] for m in five]), 0)]
    out["usual"] = {
        "splits": len(ready),
        "order": order,
        "first_minus_second": interval(auc[order[0]] - auc[order[1]], 0.0),
        "lowest": {m: float((lowest == m).mean()) for m in five},
        "pairs": paired({m: (ready, auc[m]) for m in five}),
    }

    # (b) what the methods leave
    left = {m: left_per_split(w, folders[m], splits) for m in folders}
    out["left"] = {}
    for kind in ("all", "trust", "distrust"):
        by_size = sorted(five, key=lambda m: abs(left[m][1][kind].mean()))
        out["left"][kind] = {
            "closest_to_zero": by_size,
            "pairs": paired({m: (left[m][0], left[m][1][kind]) for m in five}),
        }

    # (c) the search for distrust partners, next to exact retraining on the same splits
    ready, tables = leak_tables(w, splits, "search_leak_selected", names)
    own, out["search"] = owner_table(w, ready), {"splits": len(ready)}
    main = [np.load(OUT / "search" / w.dataset / "N" / f"s{s:03d}.npz") for s in ready]
    for key, who in (("none_logit", "stranger"), ("half_logit", "acquaintance")):
        success = np.array(
            crossed(attack_table(np.stack([f[key] for f in main]).astype(float)), own, centre=0.5, draws=1)["per_split"]
        )
        entry = {"exact": interval(0.5 - success, 0.0)}  # the model of the own request is then the reference itself
        for k, m in enumerate(folders):
            change = np.array(
                crossed(-others_minus_own(tables[key][:, :, 1 + k * GROUPS : 1 + (k + 1) * GROUPS]), own, draws=1)[
                    "per_split"
                ]
            )
            entry[m] = {"change": interval(change, 0.0), "minus_exact": interval(change - (0.5 - success), 0.0)}
        out["search"][who] = entry

    # (d) the insider after a method and before the request
    inside = insider_splits(w, splits, names)
    before = {s: x for s, x in zip(*inside["original"])}
    out["insider"] = {}
    for m, name in folders.items():
        pair = [(x, before[s]) for s, x in zip(*inside[name]) if s in before]
        x, y = np.array(pair).T
        out["insider"][m] = {
            "splits": len(pair),
            "after": interval(x, 0.5),
            "before": interval(y, 0.5),
            "difference": interval(x - y, 0.0),
        }
    return out


def exact(w: World, splits: int = RATED) -> dict:
    """Exact retraining in the contrast of the released models: success after the own request minus success after the requests of others.

    After the own request, the released model is the reference itself, so an attack that compares the two has a success of one half.
    """
    base, out = OUT / "models" / w.dataset / "N", {}
    for kind, folder in (("trust", "attack"), ("distrust", "search")):
        files = [np.load(OUT / folder / w.dataset / "N" / f"s{s:03d}.npz") for s in range(splits)]
        for key, who in (("none_logit", "stranger"), ("half_logit", "acquaintance")):
            success = np.array(
                crossed(
                    attack_table(np.stack([f[key] for f in files]).astype(float)),
                    owner_table(w, range(splits)),
                    centre=0.5,
                    draws=1,
                )["per_split"]
            )
            out[f"{kind}_{who}"] = {"splits": splits, **interval(0.5 - success, 0.0)}
    ready, rows, gold = rating_files(w, "N", splits)
    as_released = lambda x, axis: np.concatenate(
        [x.take([0], axis), x], axis
    )  # the first model stands for the original one and is not used
    out["observer"] = {
        "splits": len(ready),
        **observer_contrast(w, ready, rows, as_released(gold, 1), ("exact",))["exact"]["own_minus_others"],
    }
    ready = complete(base, splits, range(GROUPS))
    own = owner_table(w, ready)
    fit, count = Audit(w, own, logits(base, ready, range(GROUPS))).means(w.trained, 0)
    wins = np.stack([fits_better(own[i], as_released(fit[i], 2), fit[i], count[i]) for i in range(len(ready))])[
        :, :, 1:
    ]
    out["insider"] = {"splits": len(ready), **split_level(crossed(-others_minus_own(wins), own))}
    return out


def longer(w: World) -> dict:
    """The trace after more rounds minus the trace after 50, on the splits that both have (same groups, feature draws and starting weights)."""
    main = arm(w, "N", splits=SPLITS["L"])
    base, out = main.tables(w.trained, 0), {"splits": len(main.own)}
    for name, tail in (("rounds_100", "_r100"), ("rounds_150", "")):
        run = arm(w, "L", tail=tail)
        if not np.array_equal(run.own, main.own):
            raise ValueError("the two runs have other splits")
        table = run.tables(w.trained, 0)
        out[name] = {
            k: interval(per_split_trace(table[k], main.own) - per_split_trace(base[k], main.own), 0.0) for k in base
        }
    return out


# -- what exact retraining leaves (docs/PLAN.md, point 25) --------------------------------------------------
EDGES = {
    "all": ("trained", "all"),
    "trust": ("trained", "trust"),
    "distrust": ("trained", "distrust"),
    "later": ("never", "all"),
}


def four_kinds(w: World, audit: Audit) -> dict[str, np.ndarray]:
    """Centred fits (splits, users, models) of the four kinds of edges in the tables of the paper."""
    tables = {"trained": audit.tables(w.trained, 0), "never": audit.tables(~w.trained, 1)}
    return {k: tables[edges][kind] for k, (edges, kind) in EDGES.items()}


def by_split(ready: list[int], x: np.ndarray) -> dict[int, float]:
    return {int(s): float(v) for s, v in zip(ready, x)}


def left_values(w: World, name: str, splits: int = RATED) -> dict[str, dict[int, float]]:
    """Per split, what a method leaves of every kind of edge (Eq. 10) and the success of the observer on its models."""
    folder, other = (OUT / kind / w.dataset / name for kind in ("unlearned", "unlearned_other"))
    ready = [s for s in complete(folder, splits, range(GROUPS)) if s in complete(other, splits, range(GROUPS))]
    own, asked = owner_table(w, ready), [(g + 1) % GROUPS for g in range(GROUPS)]
    ours, base = (four_kinds(w, Audit(w, own, logits(f, ready, range(GROUPS)))) for f in (folder, other))
    out = {
        k: by_split(ready, -per_split_trace(ours[k][:, :, asked] - base[k], own) - per_split_trace(ours[k], own))
        for k in EDGES
    }
    out["observer"] = observer_values(w, *pairs_of(w, name))
    return out


def observer_values(
    w: World, ready: list[int], rows: np.ndarray, ours: np.ndarray, gold: np.ndarray, asked: list[int]
) -> dict[int, float]:
    if not ready:
        return {}
    wins = np.stack([pair_auc_raw(w, rows, ours[i], gold[i]) for i in range(len(ready))])
    return by_split(ready, success_per_split(wins, owner_table(w, ready), asked))


def setting_values(w: World) -> dict:
    """`left_values` and the success of the insider for every setting of every method; analysis/pack.py keeps the result, because most of the models are not in the repository."""
    stored = kept_result(w, "more_setting_values")
    if stored:
        return stored
    names = [rated_as(s) for m in FIVE for s in names_of(m)] + ["push"]
    inside = insider_splits(w, RATED, tuple(names))
    return {n: {**left_values(w, n), "insider": by_split(*inside[n])} for n in names}


def exact_values(w: World, splits: int = SPLITS["N"]) -> dict[str, dict[str, dict[int, float]]]:
    """Per split: T1, T2 and what exact retraining leaves, by the average over all models (b) and by Eqs. 8 to 10 (literal), and the success of the two adversaries."""
    folders = [OUT / "models" / w.dataset / k for k in ("N", "two")]
    ready = [s for s in complete(folders[1], splits, range(GROUPS)) if s in complete(folders[0], splits, range(GROUPS))]
    own, asked = owner_table(w, ready), [(g + 1) % GROUPS for g in range(GROUPS)]
    audits = [Audit(w, own, logits(f, ready, range(GROUPS))) for f in folders]
    one, two = (four_kinds(w, a) for a in audits)
    out = {}
    for k in EDGES:
        t1, t2, b = (by_split(ready, np.nanmean(x, 1)) for x in two_group_traces(one[k], two[k], own))
        literal = -per_split_trace(one[k][:, :, asked] - two[k], own) - per_split_trace(one[k], own)
        out[k] = {"T1": t1, "T2": t2, "b": b, "literal": by_split(ready, literal)}
    (a, count), (b, _) = (x.means(w.trained, 0) for x in audits)
    wins = np.stack([pair_wins(own[i], a[i], b[i], asked, count[i]) for i in range(len(ready))])
    out["insider"] = {"b": by_split(ready, success_per_split(wins, own, asked))}
    first, rows, x = rating_files(w, "N", splits)
    second, _, y = rating_files(w, "two", splits)
    both = [s for s in ready if s in first and s in second]
    out["observer"] = {
        "b": observer_values(
            w, both, rows, x[[first.index(s) for s in both]], y[[second.index(s) for s in both]], asked
        )
    }
    return out


def against_exact(value: dict, exact: dict) -> dict:
    """D of docs/PLAN.md, point 25 (d): the mean of `value` over its splits minus the mean of `exact` over all splits, of which the former are a part."""
    value, exact = ({int(s): v for s, v in d.items()} for d in (value, exact))
    if not set(value) < set(exact):
        raise ValueError("the rating splits are not a part of the baseline splits")
    r, n = len(value), len(exact)
    mine = np.array([v - r / n * exact[s] for s, v in value.items()])
    rest = (1 - r / n) * np.array([v for s, v in exact.items() if s not in value])
    d, se = mine.mean() - rest.mean(), float(np.sqrt(mine.var(ddof=1) / r + rest.var(ddof=1) / (n - r)))
    half = float(student.ppf(0.975, r - 1) * se)
    return {
        "splits": r,
        "baseline_splits": n,
        "value": float(np.mean(list(value.values()))),
        "exact": float(np.mean(list(exact.values()))),
        "D": float(d),
        "ci": [float(d - half), float(d + half)],
        "se": se,
        "p": float(2 * student.sf(abs(d) / se, r - 1)),
    }


def exact_left(w: World) -> dict:
    """What exact retraining leaves, and every method, setting and the original model against it."""
    exact, folders, values = exact_values(w), selected(w), setting_values(w)
    n = len(exact["all"]["b"])
    array = lambda d: np.array(list(d.values()))
    out = {"splits": n, "exact": {}, "values": exact}
    for k in EDGES:
        t1, t2, b, literal = (array(exact[k][x]) for x in ("T1", "T2", "b", "literal"))
        rating = np.array([v for s, v in exact[k]["T1"].items() if s < RATED])
        out["exact"][k] = {
            "T1": interval(t1, 0.0),
            "T2": interval(t2, 0.0),
            "left": interval(b, 0.0),
            "kept": interval(t1 + b, 0.0),
            "T1_rating_splits": interval(rating, 0.0),
            "share_of_trace": float(b.mean() / t1.mean()),
            "literal": interval(literal, 0.0),
            "literal_minus_b": interval(literal - b, 0.0),
        }
    for k in ("observer", "insider"):
        out["exact"][k] = {"splits": len(exact[k]["b"]), **interval(array(exact[k]["b"]), 0.5)}
    before = {
        **{k: {s: v for s, v in exact[k]["T1"].items() if s < RATED} for k in EDGES},
        "insider": by_split(*insider_splits(w, RATED, ())["original"]),
        "observer": observer_values(w, *pairs_of(w, "original")),
    }
    columns = (*EDGES, "observer", "insider")
    out["original"] = {k: against_exact(before[k], exact[k]["b"]) for k in columns}
    out["methods"] = {
        m: {k: against_exact(values[name][k], exact[k]["b"]) for k in columns} for m, name in folders.items()
    }
    out["holm"] = {k: holm({m: e[k]["p"] for m, e in out["methods"].items()}) for k in columns}
    out["settings"] = {
        name: {k: against_exact(v[k], exact[k]["b"]) for k in columns if v[k]} for name, v in values.items()
    }
    return out


SECTIONS = {
    f.__name__: f
    for f in (
        setting_values,
        exact_left,
        per_user,
        common,
        stops,
        low_rate,
        reverse,
        exposed,
        search,
        settings,
        chosen,
        small,
        average,
        compare,
        exact,
        longer,
    )
}


def run(graph: str, sections: list[str]) -> None:
    """Compute the sections (default: all) for one graph and write one file for each."""
    w = World(graph)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in sections or SECTIONS:
        if name not in SECTIONS:
            raise SystemExit(f"there is no section {name!r}; the sections are: {' '.join(SECTIONS)}")
        (RESULTS / f"{w.dataset}_more_{name}.json").write_text(json.dumps(tidy(SECTIONS[name](w)), indent=1))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
